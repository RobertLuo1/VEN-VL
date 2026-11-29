# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# Adapted from ToMe for protected newline tokens and cross-encoder merging.
# Source: https://github.com/facebookresearch/ToMe
# ToMe license: CC BY-NC 4.0, https://github.com/facebookresearch/ToMe/blob/main/LICENSE
# --------------------------------------------------------

import math
from typing import Tuple, Callable, Optional, Union

import torch

def do_nothing(x, mode=None):
    return x

def merge_wavg(
    merge: Callable, x: torch.Tensor, size: torch.Tensor = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies the merge function by taking a weighted average based on token size.
    Returns the merged tensor and the new token sizes.
    """
    if size is None:
        size = torch.ones_like(x[..., 0, None])

    x = merge(x * size, mode="sum")
    size = merge(size, mode="sum")

    x = x / size
    return x, size

def bipartite_soft_matching_with_protected(
    metric: torch.Tensor,
    r: int,
    protected_idx: torch.Tensor,
) -> Tuple[Callable, Callable]:
    """
    扩展版 bipartite soft matching：
    - 支持任意 index 的 protected token（如 image_newline）
    """

    B, T, C = metric.shape

    if protected_idx.ndim == 1:
        protected_idx = protected_idx[None].expand(B, -1)

    protected_cnt = protected_idx.shape[1]

    r = min(r, (T - protected_cnt) // 2)
    if r <= 0:
        return lambda x: x, lambda x: x

    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)

        a = metric[..., ::2, :]
        b = metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)

        for i in range(protected_cnt):
            idx = protected_idx[:, i]

            a_mask = (idx % 2 == 0)
            if a_mask.any():
                scores[a_mask, idx[a_mask] // 2, :] = -math.inf

            b_mask = (idx % 2 == 1)
            if b_mask.any():
                scores[b_mask, :, idx[b_mask] // 2] = -math.inf

        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]
        src_idx = edge_idx[..., :r, :]
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape

        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)

        return torch.cat([unm, dst], dim=1)

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        unm_len = unm_idx.shape[1]
        unm, dst = x[..., :unm_len, :], x[..., unm_len:, :]
        n, _, c = unm.shape

        src = dst.gather(dim=-2, index=dst_idx.expand(n, r, c))
        out = torch.zeros(n, T, c, device=x.device, dtype=x.dtype)

        out[..., 1::2, :] = dst
        out.scatter_(dim=-2, index=(2 * unm_idx).expand(n, unm_len, c), src=unm)
        out.scatter_(dim=-2, index=(2 * src_idx).expand(n, r, c), src=src)

        return out

    return merge, unmerge

def twofeature_soft_matching_with_protected(
    x: torch.Tensor,
    y: torch.Tensor,
    r: int,
    protected_x: torch.Tensor = None,
    protected_y: torch.Tensor = None,
):
    B, Tx, C = x.shape
    Ty = y.shape[1]
    r = min(r, Ty)

    if r <= 0:
        return lambda x, y, mode="mean": (x, y)

    x_norm = x / x.norm(dim=-1, keepdim=True)
    y_norm = y / y.norm(dim=-1, keepdim=True)

    with torch.no_grad():
        scores = y_norm @ x_norm.transpose(-1, -2)

        if protected_y is not None:
            if protected_y.ndim == 1:
                protected_y = protected_y[None].expand(B, -1)
            scores.scatter_(1, protected_y[..., None].expand(B, -1, Tx), -torch.inf)

        if protected_x is not None:
            if protected_x.ndim == 1:
                protected_x = protected_x[None].expand(B, -1)
            scores.scatter_(2, protected_x[:, None, :].expand(B, Ty, -1), -torch.inf)

        node_max, node_idx = scores.max(dim=-1)

        edge_idx = node_max.argsort(dim=-1, descending=True)[..., :r]
        dst_idx = node_idx.gather(dim=-1, index=edge_idx)

        keep_mask = torch.ones(B, Ty, dtype=torch.bool, device=y.device)
        keep_mask.scatter_(1, edge_idx, False)

    def merge(x: torch.Tensor, y: torch.Tensor, mode: str = "mean"):
        """
        mode: mean | sum | drop
        """
        B, Ty, C = y.shape

        y_remain = []
        for b in range(B):
            y_remain.append(y[b, keep_mask[b]])
        y_remain = torch.stack(y_remain, dim=0)

        if mode == "drop":
            return x, y_remain

        src = y.gather(1, edge_idx[..., None].expand(B, r, C))

        x_new = x.scatter_reduce(
            1,
            dst_idx[..., None].expand(B, r, C),
            src,
            reduce=mode,
        )

        return x_new, y_remain

    return merge

def self_tome(
    x: torch.Tensor,
    image_newline: torch.Tensor,
    reduction_ratios: list[float],
) -> torch.Tensor:
    """Carry the first pass's integer budget across the original merge schedule."""
    batch, length, _ = x.shape
    reduction = int(reduction_ratios[0] * length)
    merge_size = None
    for _ in reduction_ratios:
        protected = (x == image_newline).all(dim=-1).nonzero()[:, 1].reshape(batch, -1)
        merge, _ = bipartite_soft_matching_with_protected(x, reduction, protected_idx=protected)
        x, merge_size = merge_wavg(merge, x, merge_size)
    return x


def cross_tome(
    x: torch.Tensor,
    y: torch.Tensor,
    image_newline: torch.Tensor,
    r: Union[int, float],
    mode: str = "mean",
):
    B, Ty, C = y.shape
    if isinstance(r, float):
        assert r > 0 and r < 1
        r = int(r * Ty)

    protected_x = torch.where((x == image_newline).all(dim=-1))[1]
    protected_y = torch.where((y == image_newline).all(dim=-1))[1]
    protected_x = protected_x.reshape(B, -1)
    protected_y = protected_y.reshape(B, -1)

    merge = twofeature_soft_matching_with_protected(
        x, y, r,
        protected_x=protected_x,
        protected_y=protected_y,
    )

    return merge(x, y, mode=mode)
