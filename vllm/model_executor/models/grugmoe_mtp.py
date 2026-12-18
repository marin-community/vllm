# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused multi-token-prediction head for GrugMoE.

A DeepSeek-style MTP head: one dense block whose attention is query-only over
the KV cache of one target layer (``kv_layer``, a sliding-window layer),
through cross-layer KV sharing. The head writes no KV, so a sequence costs no
extra KV, and every draft depth keeps the query at the last verified position.
It shares the target's embedding, final norms (``norm`` and
``final_gated_norm``) and LM head::

    u  = w_in [e_norm(embed(x_{t+1})); h_norm(h_t)]
    a  = a_norm(u)
    u += o_proj(2 sigmoid(gate(a)) * Attn(gain * rope(rms(q_proj(a))), K_L, V_L))
    m  = m_norm(u)
    u += down(silu(g) * up), [g; up] = gate_up(m)
    y  = final_gated_norm(norm(u))  -> logits (LM head) and the next depth's h

Served by ``GrugMoeMTPSpeculator`` with speculative method ``mtp`` when the
draft checkpoint's architecture is ``GrugMoeMTPModel``. ``"quantization":
"fp8"`` in the speculative config drafts in FP8; verification stays in the
target's precision.
"""

import gc
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm import _custom_ops as ops
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from .grugmoe import _rms_norm
from .utils import maybe_prefix

LAYER_PREFIX = "grugmoe_mtp"
# vLLM orders bound KV caches by the single integer in each attention layer's
# name. The head's layer sits after GrugMoE's 48 decoder layers, as DeepSeek's
# MTP layers do.
ATTN_LAYER_INDEX = 48
# The head's weight-bound GEMMs. The 48-output attention gate stays BF16.
FP8_PROJ = ("w_in", "q_proj", "o_proj", "gate_up", "down")


def attn_layer_name(prefix: str) -> str:
    return f"{prefix}.layers.{ATTN_LAYER_INDEX}.attn"


def _linear(input_size: int, output_size: int, prefix: str) -> ReplicatedLinear:
    return ReplicatedLinear(
        input_size,
        output_size,
        bias=False,
        params_dtype=torch.get_default_dtype(),
        disable_tp=True,
        prefix=prefix,
    )


def fp8_rows(
    w: torch.Tensor, chunk_elems: int = 1 << 24
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel FP8 E4M3 of an [N, K] weight.

    Returns (q [N, K], scale [N, 1] f32) with w ~ q * scale. Rows are converted
    in chunks so the f32 temporary of a large LM head stays small.
    """
    fmax = torch.finfo(torch.float8_e4m3fn).max
    n, k = w.shape
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w.device)
    scale = torch.empty((n, 1), dtype=torch.float32, device=w.device)
    step = max(1, chunk_elems // k)
    for i in range(0, n, step):
        rows = w[i : i + step].float()
        s = (rows.abs().amax(dim=1, keepdim=True) / fmax).clamp_min(1.0 / (fmax * 512))
        q[i : i + step] = (rows / s).clamp_(-fmax, fmax).to(q.dtype)
        scale[i : i + step] = s
    return q, scale


def check_fp8_weight(shape: Iterable[int]) -> None:
    shape = tuple(shape)
    if len(shape) != 2 or shape[0] % 16 or shape[1] % 16:
        raise ValueError(
            "FP8 drafting: cutlass scaled_mm needs a 2-D weight with both dims "
            f"multiples of 16, got {shape}"
        )


class Fp8Linear(nn.Module):
    """y = x W^T with W in per-channel FP8 and x quantized per token.

    Built from a loaded weight; holds buffers only. Returns (y, None) like
    vLLM's linear layers.
    """

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        check_fp8_weight(weight.shape)
        q, scale = fp8_rows(weight)
        # [K, N] column-major, as cutlass_scaled_mm wants.
        self.register_buffer("weight_t", q.t(), persistent=False)
        self.register_buffer("weight_scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        xq, xs = ops.scaled_fp8_quant(
            x.reshape(-1, x.shape[-1]), use_per_token_if_dynamic=True
        )
        y = ops.cutlass_scaled_mm(
            xq,
            self.weight_t,
            scale_a=xs,
            scale_b=self.weight_scale,
            out_dtype=x.dtype,
        )
        return y.view(*x.shape[:-1], y.shape[-1]), None


def drafting_precision(quantization: str | None) -> str:
    """Drafting precision from the speculative config's ``quantization``."""
    if quantization in (None, ""):
        return "bf16"
    if quantization == "fp8":
        return "fp8"
    raise ValueError(
        f"GrugMoE MTP head drafting precision {quantization!r}: only 'fp8' "
        "(or none, for BF16) is supported"
    )


def fp8_drafting(draft: nn.Module) -> None:
    """Put the head's projections and a drafting copy of the LM head in FP8.

    Verification keeps the target's LM head, so served tokens are unchanged;
    only the drafts, and so the acceptance, can change. Every check runs
    before the first swap, so a refusal leaves the head intact.
    """
    w, lp, m = draft.lm_head.weight, draft.logits_processor, draft.model
    if w.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"FP8 drafting needs a BF16/FP16 target LM head, got {w.dtype}"
        )
    if lp.soft_cap is not None or lp.scale != 1.0:
        raise ValueError(
            "FP8 drafting assumes a plain LM head (no logit soft cap or scale)"
        )
    if lp.head_dtype not in (None, w.dtype):
        raise ValueError(
            f"FP8 drafting assumes logits in the LM head's dtype {w.dtype}, "
            f"not head_dtype {lp.head_dtype}"
        )
    if w.shape[0] < lp.org_vocab_size:
        raise ValueError(
            f"FP8 drafting needs the whole LM head on each rank ({w.shape[0]} of "
            f"{lp.org_vocab_size} rows here; tensor-parallel vocab shards are "
            "not supported)"
        )
    for shape in [getattr(m, name).weight.shape for name in FP8_PROJ] + [
        (lp.org_vocab_size, w.shape[1])
    ]:
        check_fp8_weight(shape)
    for name in FP8_PROJ:
        setattr(m, name, Fp8Linear(getattr(m, name).weight.data))
    draft.lm_head8 = Fp8Linear(w.data[: lp.org_vocab_size])
    # The replaced layers sit in reference cycles (param -> weight_loader).
    gc.collect()
    torch.cuda.empty_cache()


def apply_drafting_precision(draft: nn.Module, quantization: str | None) -> str:
    precision = drafting_precision(quantization)
    if precision == "fp8":
        fp8_drafting(draft)
    return precision


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class GrugMoeMTPBlock(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        spec_config = vllm_config.speculative_config
        assert spec_config is not None and spec_config.draft_model_config is not None
        cfg = spec_config.draft_model_config.hf_config
        hidden = cfg.hidden_size
        num_heads, head_dim = cfg.num_attention_heads, cfg.head_dim
        eps = cfg.rms_norm_eps
        self.num_heads, self.head_dim = num_heads, head_dim
        self.e_norm = RMSNorm(hidden, eps=eps)
        self.h_norm = RMSNorm(hidden, eps=eps)
        self.w_in = _linear(2 * hidden, hidden, f"{prefix}.w_in")
        self.a_norm = RMSNorm(hidden, eps=eps)
        self.q_proj = _linear(hidden, num_heads * head_dim, f"{prefix}.q_proj")
        self.gate = _linear(hidden, num_heads, f"{prefix}.gate")
        self.q_gain = nn.Parameter(
            torch.ones(num_heads, dtype=torch.float32), requires_grad=False
        )
        self.o_proj = _linear(num_heads * head_dim, hidden, f"{prefix}.o_proj")
        self.m_norm = RMSNorm(hidden, eps=eps)
        self.gate_up = _linear(hidden, 2 * cfg.intermediate_size, f"{prefix}.gate_up")
        self.down = _linear(cfg.intermediate_size, hidden, f"{prefix}.down")
        # The target's half RoPE as GrugMoeAttention builds it. The settings
        # come from the head checkpoint; the speculator checks them against
        # the target layer's rotary embedding.
        self.rotary_emb = get_rope(
            head_dim,
            max_position=cfg.max_position_embeddings,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": cfg.rope_theta,
                "partial_rotary_factor": 0.5,
            },
            is_neox_style=not cfg.rope_fused,
        )
        # Query only: K/V come from the target layer's cache through
        # kv_sharing_target_layer_name, which the speculator sets.
        self.attn = Attention(
            num_heads,
            head_dim,
            head_dim**-0.5,
            num_kv_heads=cfg.num_key_value_heads,
            cache_config=vllm_config.cache_config,
            per_layer_sliding_window=cfg.sliding_window,
            prefix=attn_layer_name(prefix),
        )
        # Shared from the target by the speculator.
        self.embed_tokens: nn.Module | None = None
        self.norm: nn.Module | None = None
        self.final_gated_norm: nn.Module | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        e = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        x = torch.cat([self.e_norm(e), self.h_norm(hidden_states)], dim=-1)
        u, _ = self.w_in(x)
        a = self.a_norm(u)
        num_tokens = a.shape[0]
        heads = (num_tokens, self.num_heads, self.head_dim)
        q, _ = self.q_proj(a)
        q = _rms_norm(q.view(heads)).reshape(num_tokens, -1)
        q, _ = self.rotary_emb(positions, q, None)
        q = (q.view(heads) * self.q_gain.to(q.dtype)[None, :, None]).reshape(
            num_tokens, -1
        )
        o = self.attn(q, None, None)
        g, _ = self.gate(a)
        o = (o.view(heads) * (2 * torch.sigmoid(g)).to(o.dtype)[..., None]).reshape(
            num_tokens, -1
        )
        du, _ = self.o_proj(o)
        u = u + du
        gu, _ = self.gate_up(self.m_norm(u))
        gg, uu = gu.chunk(2, dim=-1)
        dm, _ = self.down(F.silu(gg) * uu)
        u = u + dm
        return self.final_gated_norm(self.norm(u))


class GrugMoeMTP(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.model = GrugMoeMTPBlock(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, LAYER_PREFIX)
        )
        # The target's, set by the speculator.
        self.lm_head: nn.Module | None = None
        self.logits_processor: nn.Module | None = None
        # FP8 drafting copy of the target's LM head (fp8_drafting).
        self.lm_head8: Fp8Linear | None = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self.lm_head8 is not None:
            return self.lm_head8(hidden_states)[0]
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        for name, w in weights:
            key = name if name in params else f"model.{name}"
            if key not in params:
                raise ValueError(f"Unexpected GrugMoE MTP head weight {name!r}")
            param = params[key]
            getattr(param, "weight_loader", default_weight_loader)(param, w)
            loaded.add(key)
        missing = set(params) - loaded
        if missing:
            raise ValueError(f"GrugMoE MTP head checkpoint lacks {sorted(missing)}")
        return loaded
