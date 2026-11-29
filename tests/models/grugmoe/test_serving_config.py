# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `grugmoe` block of --additional-config: parsing, validation and the
compile hash."""

import pytest
from pydantic import ValidationError

from vllm.config import DeviceConfig, VllmConfig
from vllm.model_executor.models.grugmoe_serving import GrugMoeServingConfig

# A non-default value of every lever that changes the graph or the numerics.
LEVERS = {
    "global_kv_native": True,
    "fuse_dense": True,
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


@pytest.mark.parametrize("name", sorted(LEVERS))
def test_each_lever_changes_the_compile_hash(name):
    stock = _vllm_config({}).compute_hash()
    config = _vllm_config({name: LEVERS[name]})
    assert config.compute_hash() != stock
    parsed = GrugMoeServingConfig.from_vllm_config(config)
    assert parsed != GrugMoeServingConfig()


@pytest.mark.parametrize(
    "block",
    [{"global_kv_natve": True}, {"global_kv_native": 1}, {"global_kv_native": "1"}],
)
def test_unknown_keys_and_loose_types_fail(block):
    with pytest.raises(ValidationError):
        GrugMoeServingConfig.from_vllm_config(_vllm_config(block))
