# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for GrugMoE CPU tests that build real projection modules without a
GPU platform (see conftest.py for the single-rank CPU fixture), with a GQA
stand-in for vLLM's Attention layer."""

from dataclasses import replace

import torch

from vllm.model_executor.models.grugmoe import GrugMoeRuntimeConfig


def mochi_like_config(**overrides) -> GrugMoeRuntimeConfig:
    """A tiny Hero config whose global layers, as Mochi's, have fewer logical
    KV heads than the local ones (2 vs 4 here, 6 vs 12 in Mochi)."""
    cfg = GrugMoeRuntimeConfig(
        vocab_size=32,
        artifact_schema_version=2,
        hidden_dim=32,
        intermediate_dim=6,
        shared_expert_intermediate_dim=20,
        num_shared_experts=2,
        num_experts=6,
        num_experts_per_token=2,
        latent_dim=12,
        num_layers=4,
        num_heads=8,
        num_kv_heads=4,
        local_kv_heads=4,
        global_kv_heads=2,
        head_dim=8,
        max_seq_len=64,
        sliding_window=8,
        global_every=2,
        rope_fused=True,
    )
    return replace(cfg, **overrides).validate()


class GQAStub(torch.nn.Module):
    """Causal GQA over one sequence, standing in for vLLM's Attention layer.

    The KV head count comes from K's shape, so a caller that changes the cache
    layout gets the same output only if every query head reads the same
    logical head."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads=None, **kwargs):
        super().__init__()
        self.num_heads, self.head_size = num_heads, head_size
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = "auto"
        self.layer_name = kwargs.get("prefix", "")
        self.seen_kv_heads: int | None = None

    def forward(self, q, k, v):
        t, h, d = q.shape[0], self.num_heads, self.head_size
        q, k, v = q.view(t, h, d), k.view(t, -1, d), v.view(t, -1, d)
        self.seen_kv_heads = k.shape[1]
        rep = h // k.shape[1]
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = torch.einsum("thd,shd->hts", q, k) / d**0.5
        s = s.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), float("-inf"))
        return torch.einsum("hts,shd->thd", s.softmax(-1), v).reshape(t, h * d)


class ExpertsStub(torch.nn.Module):
    """Stands in for FusedMoE: every router column reaches the output."""

    def __init__(self, router, **kwargs):
        super().__init__()
        self.router = router
        self.last_logits: torch.Tensor | None = None

    def forward(self, hidden_states, router_logits):
        self.last_logits = router_logits
        w = torch.sigmoid(router_logits + self.router.bias)
        out = hidden_states * w.mean(-1, keepdim=True) + w[:, 1:2] * w[:, -1:]
        return out.to(hidden_states.dtype)
