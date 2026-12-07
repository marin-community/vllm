# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fuse_dense: fused dense GEMMs against the stock forwards.

Real GrugMoE modules with a GQA stand-in for vLLM's Attention and a stub for
the routed experts, in FP32 on CPU. The stock MLP forward calls the experts as
on GPU (the platform reports TPU, which takes that branch)."""

import types
from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.models.grugmoe.cpu_model import mochi_like_config
from vllm.model_executor.model_loader.reload import layerwise
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models import grugmoe as gm
from vllm.model_executor.models.grugmoe_serving import GrugMoeServingConfig

T = 5


def _randomize(module, seed=0):
    torch.manual_seed(seed)
    for param in module.parameters():
        param.data.normal_(std=0.5)


def _attention(cfg, is_global, dtype=torch.float32):
    module = gm.GrugMoeAttention(
        cfg,
        cache_config=None,
        params_dtype=dtype,
        sliding_window=None if is_global else cfg.sliding_window,
        use_rope=True,
        qk_mult_scale=0.7,
        is_global=is_global,
        prefix=f"attn.{is_global}",
    )
    _randomize(module)
    return module


def _layer(cfg, dtype=torch.float32, index=1):
    layer = gm.GrugMoeDecoderLayer(
        cfg, None, dtype, layer_index=index, prefix=f"model.layers.{index}"
    )
    _randomize(layer, seed=index)
    return layer


def _shares_storage(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("is_global", [True, False])
def test_fused_attention_matches_stock(is_global, native, stub_kernels):
    cfg = mochi_like_config(
        serving=GrugMoeServingConfig(global_kv_native=native),
        sconv=False,
        artifact_schema_version=3,
        log_scaling_n_floor=2,
        log_scaling_alpha=0.1,
        log_scaling_power=2.0,
    )
    attn = _attention(cfg, is_global)
    scale = torch.randn(cfg.num_kv_heads * cfg.inferred_head_dim)

    def sconv_k(k):
        assert k.is_contiguous()  # the ShortConv op needs whole rows
        return k * scale

    attn.sconv_k = sconv_k
    positions, x = torch.arange(T) * 3, torch.randn(T, cfg.hidden_dim)
    want = attn(positions, x)
    assert attn.fuse_dense_weights(torch.float32)
    assert attn.qkvg_sizes == [
        attn.q_size,
        attn.kv_size,
        attn.kv_size,
        cfg.num_heads,
    ]
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.attn_gate):
        assert _shares_storage(proj.weight, attn.qkvg_weight)  # no copy kept
    torch.testing.assert_close(attn(positions, x), want, rtol=1e-5, atol=1e-5)
    assert attn.fuse_dense_weights(torch.float32)  # idempotent


def test_fused_layer_matches_stock(stub_kernels):
    cfg = mochi_like_config(sconv=False)
    layer = _layer(cfg)
    positions, x = torch.arange(T), torch.randn(T, cfg.hidden_dim)
    want = layer(positions, x)
    assert layer.mlp_in_weight is None  # stock until fused
    assert layer.fuse_dense_weights(torch.float32)
    assert layer.self_attn.fuse_dense_weights(torch.float32)
    inter = cfg.shared_expert_intermediate_dim
    assert layer.mlp_in_sizes == [cfg.latent_dim] + [inter] * 4
    down = layer.shared_experts[1].down_proj.weight
    assert down.data_ptr() == layer.shared_down_weight.data_ptr() + inter * 4
    torch.testing.assert_close(layer(positions, x), want, rtol=1e-5, atol=1e-5)


def test_quantized_projections_are_not_fused(stub_kernels):
    cfg = mochi_like_config(sconv=False)
    layer = _layer(cfg)
    layer.mlp.latent_up_proj.quant_method = object()
    layer.self_attn.k_proj.quant_method = object()
    assert not layer.fuse_dense_weights(torch.float32)
    assert not layer.self_attn.fuse_dense_weights(torch.float32)
    assert layer.mlp_in_weight is None and layer.self_attn.qkvg_weight is None
    # A layer whose weights have another dtype is not fused either.
    assert not _layer(cfg).fuse_dense_weights(torch.bfloat16)


def _fused_config(sconv, fuse_dense=True, **serving):
    return replace(
        mochi_like_config(sconv=sconv),
        serving=GrugMoeServingConfig(fuse_dense=fuse_dense, **serving),
    )


class _Model(nn.Module):
    """GrugMoeForCausalLM's post-load hook on a model of real layers."""

    process_weights_after_loading = gm.GrugMoeForCausalLM.process_weights_after_loading
    fuse_dense_weights = gm.GrugMoeForCausalLM.fuse_dense_weights

    def __init__(self, cfg, dtype):
        super().__init__()
        self.config = cfg
        self.kv_scales = None
        self.model = nn.Module()
        self.model.params_dtype = dtype
        self.model.layers = nn.ModuleList([_layer(cfg, dtype, index=1)])

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        for name, value in weights.items():
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, value)
        return set(weights)


@pytest.mark.parametrize("enabled", [False, True])
def test_post_load_hook(enabled, stub_kernels):
    model = _Model(_fused_config(sconv=True, fuse_dense=enabled), torch.float32)
    model.process_weights_after_loading()
    layer = model.model.layers[0]
    conv = layer.sconv_mlp
    # Lever off: no fused tensors, the stock projections and conv layout.
    assert (layer.mlp_in_weight is not None) == enabled
    assert (layer.self_attn.qkvg_weight is not None) == enabled
    assert (conv.conv_weight_kernel is not None) == enabled
    torch.testing.assert_close(conv._conv_weight(), conv._kernel_layout_weight())


def test_fusion_needs_cuda(monkeypatch, stub_kernels):
    monkeypatch.setattr(gm.current_platform, "is_cuda_alike", lambda: False)
    model = _Model(_fused_config(sconv=False), torch.float32)
    model.process_weights_after_loading()
    assert model.model.layers[0].mlp_in_weight is None


def test_reload_writes_through_fused_weights(stub_kernels):
    """Full and partial checkpoint reloads through the fork's layerwise reload
    update the fused weights in place: same addresses, new values."""
    dtype = torch.bfloat16
    model = _Model(_fused_config(sconv=True), dtype)
    layerwise.record_metadata_for_reloading(model)  # as at model creation
    template = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.load_weights({name: torch.ones_like(p) for name, p in template.items()})
    model.process_weights_after_loading()
    layer = model.model.layers[0]
    attn, conv = layer.self_attn, layer.sconv_mlp
    addresses = (
        attn.qkvg_weight.data_ptr(),
        layer.mlp_in_weight.data_ptr(),
        layer.shared_down_weight.data_ptr(),
        conv.conv_weight_kernel.data_ptr(),
    )
    for value in (2, 3):
        partial = ("gate_proj.weight", "k_proj.weight", "sconv_mlp.weight")
        weights = {
            name: torch.full_like(p, value)
            for name, p in template.items()
            if value == 2 or name.endswith(partial)
        }
        layerwise.initialize_layerwise_reload(model)
        model.load_weights(weights)
        layerwise.finalize_layerwise_reload(model, types.SimpleNamespace(dtype=dtype))
        assert (
            attn.qkvg_weight.data_ptr(),
            layer.mlp_in_weight.data_ptr(),
            layer.shared_down_weight.data_ptr(),
            conv.conv_weight_kernel.data_ptr(),
        ) == addresses
        assert _shares_storage(
            layer.shared_experts[0].gate_proj.weight, layer.mlp_in_weight
        )
        assert (layer.shared_experts[0].gate_proj.weight == value).all()
        assert (attn.k_proj.weight == value).all()
        assert (conv.conv_weight_kernel == value).all()
        expected_q = 2  # the partial reload leaves q_proj at the full load's value
        assert (attn.q_proj.weight == expected_q).all()
        sizes = attn.qkvg_sizes
        assert (attn.qkvg_weight[sizes[0] : sizes[0] + sizes[1]] == value).all()
