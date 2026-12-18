# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `grugmoe` block of --additional-config: parsing, validation and the
compile hash."""

import pytest
from pydantic import ValidationError

from vllm.config import DeviceConfig, VllmConfig
from vllm.model_executor.models.grugmoe_serving import GrugMoeServingConfig

# Each lever that changes the graph or the numerics, turned on, with the
# levers it needs.
LEVERS = {
    "global_kv_native": {"global_kv_native": True},
    "fuse_dense": {"fuse_dense": True},
    "router_bf16": {"fuse_dense": True, "router_bf16": True},
    "fuse_route": {"fuse_route": True},
    "fuse_sconv": {"fuse_sconv": True},
    "kv_scales": {"kv_scales": {"path": "scales.json", "sha256": "0" * 64}},
    "kv_scales_contents": {"kv_scales": {"path": "scales.json", "sha256": "1" * 64}},
    "match_xsa_v": {"match_xsa_v": True},
}


def _vllm_config(grugmoe: dict | None) -> VllmConfig:
    additional = {} if grugmoe is None else {"grugmoe": grugmoe}
    return VllmConfig(
        device_config=DeviceConfig(device="cpu"), additional_config=additional
    )


def test_absent_block_is_stock():
    assert GrugMoeServingConfig.from_vllm_config(_vllm_config(None)) == (
        GrugMoeServingConfig()
    )


def test_each_lever_changes_the_compile_hash():
    hashes = {name: _vllm_config(on).compute_hash() for name, on in LEVERS.items()}
    hashes["stock"] = _vllm_config({}).compute_hash()
    assert len(set(hashes.values())) == len(hashes)
    for block in LEVERS.values():
        parsed = GrugMoeServingConfig.from_vllm_config(_vllm_config(block))
        assert all(getattr(parsed, key) for key in block)


@pytest.mark.parametrize(
    "block",
    [{"global_kv_natve": True}, {"global_kv_native": 1}, {"global_kv_native": "1"}],
)
def test_unknown_keys_and_loose_types_fail(block):
    with pytest.raises(ValidationError):
        GrugMoeServingConfig.from_vllm_config(_vllm_config(block))


def test_router_bf16_requires_fuse_dense():
    with pytest.raises(ValidationError, match="router_bf16 requires fuse_dense"):
        GrugMoeServingConfig(router_bf16=True)
