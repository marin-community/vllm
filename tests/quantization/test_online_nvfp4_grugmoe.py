# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in numerics of the online NVFP4 routed experts served for GrugMoE.

The CPU tests check the QuantSpec fields, their compile hash and which encoder
or kernel option each one selects; the kernels themselves need a Blackwell
(SM100) GPU and skip elsewhere.
"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

from vllm.config import ModelConfig
from vllm.config.quantization import (
    QuantizationConfigArgs,
    QuantSpec,
    resolve_quantization_config,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsModular,
)
from vllm.model_executor.layers.quantization.online import nvfp4
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.nvfp4_weight_scales import (
    scaled_fp4_quant_4over6,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms import current_platform

_ON_SM100 = current_platform.is_cuda() and current_platform.is_device_capability_family(
    100
)
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_4OVER6 = {"weight": "nvfp4", "weight_scale_rule": "4over6_mse"}
NVFP4_STATIC_ACT = {"weight": "nvfp4", "activation": "nvfp4_static_global"}


def test_weight_scale_rule_parses_from_quantization_config_json():
    args = resolve_quantization_config("online", {"moe": NVFP4_4OVER6})
    assert args.moe == QuantSpec(weight=kNvfp4Static, weight_scale_rule="4over6_mse")
    # The shorthands keep the stock encoder.
    shorthand = resolve_quantization_config("nvfp4_per_token", None)
    assert shorthand.moe == QuantSpec(weight=kNvfp4Static)
    assert shorthand.moe.weight_scale_rule == "absmax"
    with pytest.raises(ValidationError):
        QuantSpec(weight="nvfp4", weight_scale_rule="4over6")


def _grug_model_config(tmp_path, quantization_config) -> ModelConfig:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GrugMoeForCausalLM"],
                "model_type": "grug_moe",
                "vocab_size": 128,
                "hidden_dim": 16,
                "intermediate_dim": 32,
                "shared_expert_intermediate_dim": 24,
                "num_experts": 6,
                "num_experts_per_token": 2,
                "num_layers": 4,
                "num_heads": 4,
                "num_kv_heads": 2,
                "head_dim": 4,
                "max_seq_len": 64,
                "sliding_window": 16,
            }
        )
    )
    return ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        quantization="online",
        quantization_config=quantization_config,
    )


@pytest.mark.parametrize("as_dict", [False, True])
def test_quant_spec_fields_enter_the_compile_hash(tmp_path, as_dict):
    """VllmConfig.compute_hash takes the quantization config through
    ModelConfig.compute_hash, which hashes every QuantSpec field."""

    def model_hash(**spec) -> str:
        config = {"moe": {"weight": "nvfp4", **spec}}
        if not as_dict:
            config = resolve_quantization_config("online", config)
        return _grug_model_config(tmp_path, config).compute_hash()

    hashes = {
        model_hash(),
        model_hash(weight_scale_rule="4over6_mse"),
        model_hash(activation="nvfp4_static_global"),
    }
    assert len(hashes) == 3


def _method(
    monkeypatch, spec: QuantSpec, experts_cls: type = TrtLlmNvFp4ExpertsModular
) -> nvfp4.Nvfp4OnlineMoEMethod:
    """The method as OnlineQuantizationConfig builds it, off Blackwell."""
    monkeypatch.setattr(
        nvfp4.current_platform, "is_device_capability_family", lambda family: True
    )
    monkeypatch.setattr(
        nvfp4,
        "select_nvfp4_moe_backend",
        lambda **kwargs: (object(), experts_cls),
    )
    layer = object.__new__(RoutedExperts)
    layer.moe_config = SimpleNamespace()
    config = OnlineQuantizationConfig(QuantizationConfigArgs(moe=spec))
    method = config.get_quant_method(layer, prefix="model.layers.0.mlp.experts")
    assert isinstance(method, nvfp4.Nvfp4OnlineMoEMethod)
    return method


def test_rule_reaches_the_online_nvfp4_method(monkeypatch):
    rule = _method(monkeypatch, QuantSpec(**NVFP4_4OVER6)).weight_scale_rule
    assert rule == "4over6_mse"
    assert _method(monkeypatch, QuantSpec(weight="nvfp4")).weight_scale_rule == (
        "absmax"
    )


def _kernel_activation_options(monkeypatch, method) -> list[dict]:
    """Run `_setup_kernel` with stub weights; return the kernel options it built."""
    built: list[dict] = []
    method.moe = SimpleNamespace(is_act_and_mul=True)
    method.get_fused_moe_quant_config = Mock(return_value=object())
    monkeypatch.setattr(
        nvfp4,
        "convert_to_nvfp4_moe_kernel_format",
        Mock(return_value=tuple(object() for _ in range(8))),
    )
    monkeypatch.setattr(nvfp4, "replace_parameter", Mock())

    def make_kernel(**kwargs):
        built.append(kwargs)
        return SimpleNamespace(
            fused_experts=SimpleNamespace(process_weights_after_loading=Mock())
        )

    monkeypatch.setattr(nvfp4, "make_nvfp4_moe_kernel", make_kernel)
    method._setup_kernel(Mock())
    return built


@pytest.mark.parametrize("static", [False, True])
def test_static_activation_sets_the_trtllm_activation_scaling(monkeypatch, static):
    spec = QuantSpec(**NVFP4_STATIC_ACT) if static else QuantSpec(weight="nvfp4")
    assert (spec.activation == kNvfp4Dynamic) == static
    (built,) = _kernel_activation_options(monkeypatch, _method(monkeypatch, spec))
    assert built["experts_cls"] is TrtLlmNvFp4ExpertsModular
    assert built["per_token_activation"] is not static


def test_static_activation_requires_the_modular_trtllm_experts(monkeypatch):
    with pytest.raises(ValueError, match="modular FlashInfer TRTLLM"):
        _method(monkeypatch, QuantSpec(**NVFP4_STATIC_ACT), experts_cls=object)
    method = _method(monkeypatch, QuantSpec(weight="nvfp4"), experts_cls=object)
    (built,) = _kernel_activation_options(monkeypatch, method)
    assert built["per_token_activation"]


def test_online_nvfp4_refuses_other_activation_keys(monkeypatch):
    with pytest.raises(ValueError, match="nvfp4_static_global"):
        _method(monkeypatch, QuantSpec(weight="nvfp4", activation="mxfp8"))


def test_other_methods_refuse_a_weight_scale_rule():
    config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            moe=QuantSpec(weight="mxfp8", weight_scale_rule="4over6_mse")
        )
    )
    layer = object.__new__(RoutedExperts)
    with pytest.raises(ValueError, match="only for online NVFP4 MoE"):
        config.get_quant_method(layer, prefix="model.layers.0.mlp.experts")


def _record_encoder(calls: list, tag: str):
    def encode(weight, global_scale, is_sf_swizzled_layout=True):
        calls.append((tag, weight.shape, float(global_scale), is_sf_swizzled_layout))
        rows, width = weight.shape
        return (
            torch.zeros(rows, width // 2, dtype=torch.uint8),
            torch.zeros(rows, width // 16, dtype=torch.uint8),
        )

    return encode


@pytest.mark.parametrize("rule", ["absmax", "4over6_mse"])
def test_weight_scale_rule_selects_the_encoder(monkeypatch, rule):
    calls: list = []
    monkeypatch.setattr(nvfp4, "scaled_fp4_quant", _record_encoder(calls, "absmax"))
    monkeypatch.setattr(
        nvfp4, "scaled_fp4_quant_4over6", _record_encoder(calls, "4over6_mse")
    )
    weight = torch.randn(3, 8, 32, dtype=torch.bfloat16)
    weight[1] *= 4

    packed, block_scale, weight_scale_2 = nvfp4._quantize_moe_weight_to_nvfp4(
        weight, weight_scale_rule=rule
    )

    amax = weight.float().abs().amax(dim=(1, 2))
    # One call per expert, linear scales, each expert's own global encode scale.
    assert [call[0] for call in calls] == [rule] * 3
    assert all(call[1] == (8, 32) and call[3] is False for call in calls)
    torch.testing.assert_close(
        torch.tensor([call[2] for call in calls]), 448.0 * 6.0 / amax
    )
    torch.testing.assert_close(weight_scale_2, amax / (448.0 * 6.0))
    assert packed.shape == (3, 8, 16) and block_scale.shape == (3, 8, 2)


def _dequantize(packed, block_scale, global_scale):
    """Decode linear-layout NVFP4 rows (low nibble first) to FP32."""
    values = torch.tensor(_E2M1_VALUES, device=packed.device)
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    decoded = values[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    scales = block_scale.view(torch.float8_e4m3fn).float()
    decoded = decoded.unflatten(-1, (-1, 16)) * scales.unsqueeze(-1)
    return decoded.flatten(-2) / global_scale


@pytest.mark.skipif(not _ON_SM100, reason="NVFP4 encoders need a Blackwell GPU.")
def test_4over6_lowers_the_reconstruction_error() -> None:
    torch.manual_seed(0)
    weight = torch.randn(256, 3072, device="cuda", dtype=torch.bfloat16)
    global_scale = (448.0 * 6.0 / weight.float().abs().amax()).reshape(())

    stock = nvfp4.scaled_fp4_quant(weight, global_scale, is_sf_swizzled_layout=False)
    encoded = scaled_fp4_quant_4over6(weight, global_scale)

    assert encoded[0].shape == stock[0].shape and encoded[0].dtype == torch.uint8
    assert encoded[1].shape == stock[1].shape
    assert encoded[1].dtype == torch.float8_e4m3fn

    def error(packed, scale):
        decoded = _dequantize(packed, scale, global_scale)
        return (decoded - weight.float()).square().mean().item()

    assert error(*encoded) < error(*stock)
