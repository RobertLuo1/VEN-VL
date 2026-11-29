"""Hierarchical Token Ensemble (HTE) for the multimodal decoder."""

import torch
from torch import nn

from .visual_moe import RoutedVisualExperts


class VisualMoE(nn.Module):
    def __init__(self, config, shared_expert, num_experts):
        super().__init__()
        self.shared_expert = shared_expert
        self.routed_moe = RoutedVisualExperts(config, num_experts)

    def forward(self, states, visual):
        output = self.shared_expert(states)
        keep = torch.ones_like(visual)
        if visual.any():
            routed, visual_keep = self.routed_moe(states[:, visual])
            output[:, visual] += routed
            keep[visual] = visual_keep
        return output, keep


def decoder_forward(model, embeddings, visual, position_ids, cache):
    """Compact each layer's input while preserving original RoPE positions."""
    indices = torch.arange(embeddings.shape[1], device=embeddings.device)
    positions = model.rotary_emb(embeddings, position_ids)
    states = embeddings
    for layer in model.layers:
        residual = states
        rope = tuple(component[:, indices] for component in positions)
        attended, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(states),
            position_embeddings=rope,
            attention_mask=None,
            past_key_value=cache,
        )
        states = residual + attended
        normalized = layer.post_attention_layernorm(states)
        if isinstance(layer.mlp, VisualMoE):
            output, keep = layer.mlp(normalized, visual[0, indices])
            states = (states + output)[:, keep]
            indices = indices[keep]
        else:
            states = states + layer.mlp(normalized)
    return model.norm(states[:, -1:])
