# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GrugMoE serving levers, set with ``--additional-config '{"grugmoe": {...}}'``.

Every lever defaults to the stock behavior. VllmConfig.compute_hash hashes
additional_config as JSON, so each lever enters the compile cache key.
"""

from pydantic import StrictBool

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

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> "GrugMoeServingConfig":
        return cls(**vllm_config.additional_config.get(ADDITIONAL_CONFIG_KEY, {}))
