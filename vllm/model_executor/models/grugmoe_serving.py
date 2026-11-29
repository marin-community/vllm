# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GrugMoE serving levers, set with ``--additional-config '{"grugmoe": {...}}'``.

Every lever defaults to the stock behavior. VllmConfig.compute_hash hashes
additional_config as JSON, so each lever enters the compile cache key.
"""

from pydantic import StrictBool, model_validator

from vllm.config import VllmConfig
from vllm.config.utils import config

ADDITIONAL_CONFIG_KEY = "grugmoe"


@config(frozen=True)
class GrugMoeServingConfig:
    """Opt-in GrugMoE serving levers. Unknown keys are rejected."""

    global_kv_native: StrictBool = False
    """Store each layer's logical KV heads in the KV cache instead of
    repeating them to num_kv_heads (global layers of checkpoints with
    global_kv_heads < local_kv_heads). Exact."""

    fuse_dense: StrictBool = False
    """On CUDA, after loading: fuse q|k|v|attn_gate into one weight,
    latent_down | each shared expert's gate, up into another, the shared
    experts' down projections into one K-concatenated weight, and lay the
    ShortConv weights out for causal_conv1d once. The projections' weights
    become slices of the fused ones. Quantized projections are not fused.
    Same math in fewer GEMMs; the reduction order differs."""

    router_bf16: StrictBool = False
    """With fuse_dense: compute Hero checkpoints' router as a dot in the
    hidden dtype (BF16), as Hero training does, instead of an FP32 x FP32 dot
    rounded to BF16 after. The QB bias and top-k stay in FP32. Changes the
    router dot's numerics."""

    fuse_route: StrictBool = False
    """On CUDA: run the QB router (biased top-k, normalized sigmoid weights)
    in one Triton kernel. Exact ties at the top-k cutoff go to the lowest
    expert index, where torch.topk may pick another tied expert."""

    fuse_sconv: StrictBool = False
    """On CUDA: ShortConv decode without speculative decoding lets
    causal_conv1d_update write padded rows through instead of copying the
    whole input into the output first. Exact."""

    @model_validator(mode="after")
    def _check_dependencies(self) -> "GrugMoeServingConfig":
        if self.router_bf16 and not self.fuse_dense:
            raise ValueError("GrugMoE router_bf16 requires fuse_dense")
        return self

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> "GrugMoeServingConfig":
        return cls(**vllm_config.additional_config.get(ADDITIONAL_CONFIG_KEY, {}))
