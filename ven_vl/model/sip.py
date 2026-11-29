"""Training-time Structure Information Preservation (SIP)."""

import torch
from torch.nn import functional as F

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def upgrad_BVRM(x, y, w, iteration=5, topk=14):
    latent_z = F.softmax(torch.einsum('nkd,ntd->nkt', [y, x]) * 5.0, 1)
    norm_latent_z = latent_z / (latent_z.sum(dim=-1, keepdim=True) + 1e-9)
    norm_latent_z_t = norm_latent_z.transpose(1, 2)
    affinity_mat = torch.einsum('ntk,nkd->ntd', [norm_latent_z_t, norm_latent_z])
    affinity_mat = affinity_mat / (affinity_mat.sum(-1,keepdim=True)+1e-9)
    idx = affinity_mat.topk(topk, dim=-1).indices
    mask = torch.zeros_like(affinity_mat)
    mask.scatter_(-1, idx, 1.0)
    affinity_mat = affinity_mat*mask
    affinity_mat /= (affinity_mat.sum(-1,keepdim=True)+1e-9)
    y2x = torch.einsum('nkt,nkd->ntd', latent_z, y)
    base = x + w * y2x
    X = base.clone()
    for _ in range(iteration):
        X = X + w**2 * torch.einsum('ntt,ntd->ntd', affinity_mat, X)

    refined = (1-w) * X
    return refined

def FSQ(x, quantize_number=8, use_ste=True):
    dimension = x.shape[1]
    levels = [quantize_number for _ in range(dimension)]
    levels = torch.tensor(levels).to(x.device)
    def round_ste(z: torch.Tensor) -> torch.Tensor:
        """Round with straight through gradients."""
        zhat = z.round()
        return z + (zhat - z).detach()

    def bound(z: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        """Bound `z`, an array of shape (..., d)."""
        half_l = (levels - 1) * (1 + eps) / 2
        offset = torch.where(levels % 2 == 0, 0.5, 0.0)
        shift = (offset / half_l).atanh()
        return (z + shift).tanh() * half_l - offset

    quantized_x = bound(x, eps=1e-3)
    if use_ste:
        quantized_x = round_ste(quantized_x)
    else:
        quantized_x = quantized_x.round()

    return quantized_x


def reconstruction_loss(hidden, inputs, visual_mask, active_mask, rotary_cos):
    """Compute the final recipe's parameter-free FSQ reconstruction loss.

    The original position initialization uses the cosine component for both
    terms. The propagation uses a weight of 0.8, five iterations and top-14
    affinity, followed by 8-level FSQ and MSE in the original feature space.
    """
    losses = []
    head_width = rotary_cos.shape[-1]
    heads = hidden.shape[-1] // head_width
    for index in range(hidden.shape[0]):
        kept = visual_mask[index] & active_mask[index]
        dropped = visual_mask[index] & ~active_mask[index]
        if not kept.any() or not dropped.any():
            continue
        kept_features = hidden[index, kept].reshape(-1, heads, head_width).transpose(0, 1)
        init = torch.ones_like(hidden[index, dropped]).reshape(-1, heads, head_width)
        cosine = rotary_cos[index, dropped, None, :]
        initial_features = (init * cosine + rotate_half(init) * cosine).transpose(0, 1)
        reconstructed = upgrad_BVRM(
            initial_features, kept_features, 0.8, topk=min(14, initial_features.shape[1])
        ).transpose(0, 1).reshape(-1, hidden.shape[-1])
        target = inputs[index, dropped]
        losses.append(F.mse_loss(FSQ(reconstructed), FSQ(target, use_ste=False)))
    return torch.stack(losses).mean() if losses else hidden.new_zeros(())
