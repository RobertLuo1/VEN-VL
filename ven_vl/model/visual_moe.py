"""Visual expert routing and keep decisions for HTE."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN


class VisualExpert(nn.Module):
    def __init__(self, hidden_size, expert_width, activation):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, expert_width, bias=False)
        self.up_proj = nn.Linear(hidden_size, expert_width, bias=False)
        self.down_proj = nn.Linear(expert_width, hidden_size, bias=False)
        self.act_fn = ACT2FN[activation]

    def forward(self, states):
        return self.down_proj(self.act_fn(self.gate_proj(states)) * self.up_proj(states))


class RoutedVisualExperts(nn.Module):
    def __init__(self, config, num_experts):
        super().__init__()
        moe = config.moe
        self.top_k = moe["top_k_experts"]
        self.drop_tokens = moe["token_drop"]
        self.keep_ratio = 1.0 - moe["token_drop_rate"]
        expert_width = config.intermediate_size // (num_experts // moe["copy_n"])
        self.gate = nn.Linear(config.hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList([
            VisualExpert(config.hidden_size, expert_width, config.hidden_act)
            for _ in range(num_experts)
        ])

    def forward(self, states):
        """Process all input tokens and select the active subset for the next layer."""
        states = states[0]
        router_logits = self.gate(states)
        probabilities = F.softmax(router_logits, dim=-1, dtype=torch.float)
        weights, experts = probabilities.topk(self.top_k, dim=-1)

        keep = torch.ones(states.shape[0], dtype=torch.bool, device=states.device)
        if self.drop_tokens and states.shape[0] > 1:
            with torch.no_grad():
                importance = weights[:, 0]
                num_keep = max(1, int(self.keep_ratio * states.shape[0]))
                threshold = importance.sort(descending=True).values[num_keep - 1]
                keep = importance >= threshold

        weights = (weights / weights.sum(dim=-1, keepdim=True)).to(states.dtype)
        output = torch.zeros_like(states)
        assignment = F.one_hot(experts, num_classes=len(self.experts)).permute(2, 1, 0)
        for expert_index, expert in enumerate(self.experts):
            route, token = torch.where(assignment[expert_index])
            contribution = expert(states[token]) * weights[token, route, None]
            output.index_add_(0, token, contribution.to(states.dtype))
        return output.unsqueeze(0), keep
