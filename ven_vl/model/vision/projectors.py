import math
import torch
from torch import nn

class PixelShuffleProjector(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_dim: int,
        merge_kernel_size: tuple[int, int] = (2, 2),
        ln_eps: float = 1e-5,
    ):
        super().__init__()
        self.merge_kernel_size = merge_kernel_size
        self.hidden_size = in_channels * merge_kernel_size[0] * merge_kernel_size[1]

        self.pre_norm = nn.LayerNorm(self.hidden_size, eps=ln_eps)
        self.linear_1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(self.hidden_size, out_dim, bias=True)

    def pixel_shuffle(self, x):
        scale_factor = 1 / self.merge_kernel_size[0]
        n, h, w, c = x.size()

        x = x.view(n, h, int(w * scale_factor), int(c / scale_factor))

        x = x.permute(0, 2, 1, 3).contiguous()

        x = x.view(n, int(w * scale_factor), int(h * scale_factor),
                   int(c / (scale_factor * scale_factor)))

        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, l, d = hidden_states.shape
        hw = int(math.sqrt(l))
        assert hw * hw == l, f"input length {l} is not a square number"

        hidden_states = hidden_states.view(b, hw, hw, d)
        hidden_states = self.pixel_shuffle(hidden_states)
        hidden_states = hidden_states.view(b, -1, self.hidden_size)

        hidden_states = self.pre_norm(hidden_states)
        hidden_states = self.linear_1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states

class SimpleMultiProjector(nn.Module):
    """Keep the two trained projectors in checkpoint order."""
    def __init__(self, projectors: list):
        super().__init__()
        self.projectors = nn.ModuleList(projectors)

    def forward(self, x, x_extra):
        features = self.projectors[0](x)
        features_extra = self.projectors[1](x_extra)
        return features, features_extra
