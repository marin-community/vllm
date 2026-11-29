# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GrugMoE serving levers, set with ``--additional-config '{"grugmoe": {...}}'``.

Every lever defaults to the stock behavior. VllmConfig.compute_hash hashes
additional_config as JSON, so each lever enters the compile cache key. The
calibrated KV scales are named by path and SHA-256: the hash covers the
digest, and the model refuses a file whose contents do not match it.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from pydantic import StrictBool, StrictStr, model_validator

from vllm.config import VllmConfig
from vllm.config.utils import config

ADDITIONAL_CONFIG_KEY = "grugmoe"
_KV_SCALE_KINDS = ("q", "k", "v")


@config(frozen=True)
class GrugMoeKVScalesFile:
    """A calibration file from tools/grugmoe_kv_scales.py and its digest."""

    path: StrictStr
    sha256: StrictStr
    """Hex SHA-256 of the file (``sha256sum``)."""


@dataclass(frozen=True)
class QKVScales:
    """One attention layer's E4M3 Q, K and V scales."""

    q: float
    k: float
    v: float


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

    kv_scales: GrugMoeKVScalesFile | None = None
    """With --kv-cache-dtype fp8: calibrated per-layer E4M3 Q/K/V scales,
    ``{"<attention layer name>": {"q": .., "k": .., "v": ..}}``. Every E4M3
    layer needs an entry; layers with a BF16 cache keep unit scales. Changes
    numerics."""

    match_xsa_v: StrictBool = False
    """In layers with an E4M3 KV cache, XSA projects the attention output off
    the current token's value as the cache stores it (rounded with the
    layer's V scale), the value attention itself reads. Changes numerics."""

    kv_stats_dir: StrictStr | None = None
    """Record each attention layer's Q/K/V absolute maxima for calibrating
    kv_scales, dumped per worker to this directory. Reads values back on
    every call, so it needs --enforce-eager."""

    @model_validator(mode="after")
    def _check_dependencies(self) -> "GrugMoeServingConfig":
        if self.router_bf16 and not self.fuse_dense:
            raise ValueError("GrugMoE router_bf16 requires fuse_dense")
        return self

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> "GrugMoeServingConfig":
        serving = cls(**vllm_config.additional_config.get(ADDITIONAL_CONFIG_KEY, {}))
        if (
            serving.kv_stats_dir is not None
            and not vllm_config.model_config.enforce_eager
        ):
            raise ValueError(
                "GrugMoE kv_stats_dir reads values back to the host on every "
                "call and needs --enforce-eager"
            )
        return serving


def read_kv_scales(file: GrugMoeKVScalesFile) -> dict[str, QKVScales]:
    """Read a calibration file, check its digest and its scales."""
    contents = Path(file.path).read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != file.sha256.lower():
        raise ValueError(
            f"{file.path} has SHA-256 {digest}, but kv_scales.sha256 is "
            f"{file.sha256}"
        )
    layers = json.loads(contents)
    if not isinstance(layers, dict):
        raise ValueError(f"{file.path}: expected an object of per-layer scales")
    scales = {}
    for name, layer in layers.items():
        if not isinstance(layer, dict) or set(layer) != set(_KV_SCALE_KINDS):
            raise ValueError(f"{file.path}: {name} needs exactly q, k and v scales")
        for kind, value in layer.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Invalid {kind} scale for {name}: {value!r}")
        scales[name] = QKVScales(*(float(layer[kind]) for kind in _KV_SCALE_KINDS))
    return scales
