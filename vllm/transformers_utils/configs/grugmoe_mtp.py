# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config of the fused GrugMoE MTP head (``GrugMoeMTPModel``).

See ``vllm/model_executor/models/grugmoe_mtp.py`` for the head and
``docs/features/speculative_decoding/grugmoe_mtp.md`` for the checkpoint format.
"""

from transformers.configuration_utils import PretrainedConfig


class GrugMoeMTPConfig(PretrainedConfig):
    model_type = "grug_moe_mtp"

    def __init__(
        self,
        hidden_size: int = 6144,
        num_attention_heads: int = 48,
        num_key_value_heads: int = 12,
        head_dim: int = 128,
        intermediate_size: int = 12288,
        sliding_window: int = 2048,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-5,
        vocab_size: int = 128256,
        kv_layer: int = 46,
        q_scale: float = 1.0,
        max_position_embeddings: int = 262144,
        rope_fused: bool = True,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.sliding_window = sliding_window
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.vocab_size = vocab_size
        # Target decoder layer whose KV cache the head attends over.
        self.kv_layer = kv_layer
        # Query scale used when the shared cache is FP8 and the query is
        # quantized too.
        self.q_scale = q_scale
        self.max_position_embeddings = max_position_embeddings
        # Interleaved-pair RoPE, as GrugMoE's attention builds it.
        self.rope_fused = rope_fused
        kwargs.setdefault("num_hidden_layers", 1)
        kwargs.setdefault("num_nextn_predict_layers", 1)
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)
