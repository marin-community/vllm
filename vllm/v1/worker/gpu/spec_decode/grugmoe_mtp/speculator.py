# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculator for the fused GrugMoE MTP head (``GrugMoeMTPModel``).

The head is query-only over one target layer's KV cache, so it writes no KV
and every draft depth keeps the position of the last verified token. The
first draft pass runs on the target's batch; later depths run in the
autoregressive speculator's CUDA graphs.
"""

import torch.nn as nn

from vllm.compilation.backends import set_model_tag
from vllm.config import SpeculativeConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.models.grugmoe import _apply_kv_scales
from vllm.model_executor.models.grugmoe_mtp import apply_drafting_precision
from vllm.model_executor.models.grugmoe_serving import QKVScales
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)

logger = init_logger(__name__)

_ROPE_FIELDS = ("head_size", "rotary_dim", "base", "is_neox_style")


class GrugMoeMTPSpeculator(AutoRegressiveSpeculator):
    @property
    def advance_draft_positions(self) -> bool:
        # No draft KV slots: positions and seq_lens stay at the last verified
        # token for every depth, as the head was trained.
        return False

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        warn_on_block_drop(self.speculative_config)
        cfg = self.draft_model_config.hf_config
        # The target's VllmConfig with the draft's model config passed
        # separately, as the EAGLE speculators do: a VllmConfig rebuilt around
        # the expert-free head config fails validation under expert
        # parallelism.
        with set_model_tag("eagle_head"):
            draft = get_model(
                vllm_config=self.vllm_config,
                model_config=self.draft_model_config,
                load_config=self.speculative_config.draft_load_config,
            )
        target_inner = target_model.model
        target_layer = f"model.layers.{cfg.kv_layer}.self_attn.attn"
        if target_layer not in target_attn_layer_names:
            raise ValueError(
                f"GrugMoE MTP head reads {target_layer}, which the target lacks"
            )
        target_self_attn = target_inner.layers[cfg.kv_layer].self_attn
        check_target_layer(
            draft.model,
            target_self_attn,
            target_layer,
            sliding_window=cfg.sliding_window,
            num_kv_heads=cfg.num_key_value_heads,
            max_model_len=self.vllm_config.model_config.max_model_len,
        )
        target_attn = target_self_attn.attn
        draft.model.attn.kv_sharing_target_layer_name = target_layer
        # The target's post-load hook has applied its kv_scales by now.
        copy_kv_scales(draft.model.attn, target_attn, float(cfg.q_scale))
        draft.model.embed_tokens = target_inner.embed_tokens
        draft.model.norm = target_inner.norm
        draft.model.final_gated_norm = target_inner.final_gated_norm
        draft.lm_head = target_model.lm_head
        draft.logits_processor = target_model.logits_processor
        precision = apply_drafting_precision(
            draft, self.draft_model_config.quantization
        )
        logger.info(
            "GrugMoE MTP head: query-only over %s, sharing the embedding, final "
            "norms and LM head; drafting in %s",
            target_layer,
            precision.upper(),
        )
        return draft


def warn_on_block_drop(speculative_config: SpeculativeConfig) -> None:
    """Warn when the EAGLE trailing-block drop is left on for this head.

    vLLM drops the last block of each prefix hit on the KV cache groups that
    hold drafter KV, and on every group when none does. The head owns no KV
    group, so the drop reaches the target's groups, ShortConv state
    checkpoints included, and protects nothing."""
    if speculative_config.use_eagle_block_drop():
        logger.warning(
            "GrugMoE MTP head: set disable_eagle_block_drop in the speculative "
            "config. The head writes no KV, and the trailing-block drop "
            "discards the last block of every prefix hit in every KV cache group."
        )


def check_target_layer(
    head: nn.Module,
    target_self_attn: nn.Module,
    target_layer: str,
    *,
    sliding_window: int,
    num_kv_heads: int,
    max_model_len: int,
) -> None:
    """Refuse a target layer the head was not trained to read."""
    target_attn = target_self_attn.attn
    if (
        target_attn.sliding_window != sliding_window
        or target_attn.num_kv_heads != num_kv_heads
    ):
        raise ValueError(
            f"GrugMoE MTP head expects a sliding-window ({sliding_window}) layer "
            f"with {num_kv_heads} KV heads at {target_layer}"
        )
    target_rope, head_rope = target_self_attn.rotary_emb, head.rotary_emb
    # e.g. a scaled (YaRN, llama3, ...) target RoPE vs the head's default one
    if type(target_rope) is not type(head_rope):
        raise ValueError(
            f"GrugMoE MTP head RoPE {type(head_rope).__name__} != target "
            f"{type(target_rope).__name__}"
        )
    for field in _ROPE_FIELDS:
        head_value = getattr(head_rope, field)
        target_value = getattr(target_rope, field)
        if head_value != target_value:
            raise ValueError(
                f"GrugMoE MTP head RoPE {field} {head_value} != target {target_value}"
            )
    if head_rope.max_position_embeddings < max_model_len:
        raise ValueError(
            f"GrugMoE MTP head RoPE covers {head_rope.max_position_embeddings} "
            f"positions < max_model_len {max_model_len}"
        )
    # The head reads the target layer's cache in place, so it must read it in
    # that layer's cache dtype.
    if head.attn.kv_cache_dtype != target_attn.kv_cache_dtype:
        raise ValueError(
            f"GrugMoE MTP head attention cache dtype {head.attn.kv_cache_dtype} "
            f"!= {target_layer}'s {target_attn.kv_cache_dtype}"
        )


def copy_kv_scales(draft_attn: nn.Module, target_attn: nn.Module, q_scale: float):
    """Give the head the K/V dequant scales of the cache it reads.

    Applied as the grugmoe kv_scales option applies a target layer's, so an E4M3
    cache gets the target layer's calibrated K and V scales and the same
    FlashInfer check, and any other cache keeps unit scales. The query gets the
    head's own scale only when the layer quantizes its query (an FP8 query
    input); FlashInfer folds the query scale into the logit scale whatever the
    query dtype, so a BF16 query keeps 1.0.
    """
    q = q_scale if draft_attn.query_quant is not None else 1.0
    scales = QKVScales(q=q, k=target_attn._k_scale_float, v=target_attn._v_scale_float)
    _apply_kv_scales(draft_attn, {draft_attn.layer_name: scales})
