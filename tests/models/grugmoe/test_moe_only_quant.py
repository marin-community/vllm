# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GrugMoE admits online quantization of the routed experts alone."""

from types import SimpleNamespace

import pytest

from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.models import grugmoe as gm


def _check(quant_config, monkeypatch, is_tpu=False):
    monkeypatch.setattr(gm, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(gm.current_platform, "is_tpu", lambda: is_tpu)
    gm._raise_for_unsupported_modes(
        SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=None,
            lora_config=None,
            quant_config=quant_config,
        )
    )


def _online(**args):
    return OnlineQuantizationConfig(QuantizationConfigArgs(**args))


@pytest.mark.parametrize("moe", ["mxfp8", "nvfp4_per_token", "fp8_per_block"])
def test_moe_only_online_quantization_is_admitted(moe, monkeypatch):
    config = _online(moe=moe)
    assert gm._is_moe_only_online_quantization(config)
    _check(config, monkeypatch)


@pytest.mark.parametrize(
    "args",
    [
        dict(linear="fp8_per_block"),
        dict(linear="mxfp8", moe="mxfp8"),
        dict(moe="mxfp8", ignore=["model.layers.0.mlp.experts"]),
        dict(targets={"model.layers.*.mlp.experts": "mxfp8"}),
    ],
)
def test_online_quantization_of_dense_layers_is_refused(args, monkeypatch):
    config = _online(**args)
    assert not gm._is_moe_only_online_quantization(config)
    with pytest.raises(NotImplementedError, match="supports only online FP8"):
        _check(config, monkeypatch)


def test_other_modes_are_unchanged(monkeypatch):
    _check(None, monkeypatch)
    _check(Fp8Config(is_checkpoint_fp8_serialized=False), monkeypatch)
    with pytest.raises(NotImplementedError):
        _check(Fp8Config(is_checkpoint_fp8_serialized=True), monkeypatch)
    # TPU still runs unquantized only.
    with pytest.raises(NotImplementedError):
        _check(_online(moe="mxfp8"), monkeypatch, is_tpu=True)
    assert not gm._is_moe_only_online_quantization(Fp8Config())
