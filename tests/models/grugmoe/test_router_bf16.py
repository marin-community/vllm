# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""router_bf16: Hero's router as a dot in the hidden dtype."""

import types

import pytest
import torch
import torch.nn.functional as F

from tests.models.grugmoe.cpu_model import mochi_like_config
from tests.models.grugmoe.test_fuse_dense import _fused_config, _layer, _Model
from vllm.model_executor.model_loader.reload import layerwise

T = 5


class _NoAttention(torch.nn.Module):
    def forward(self, positions, hidden_states):
        return torch.zeros_like(hidden_states)


def _identity_blocks(layer):
    """Make the MLP input equal the layer input, to check the router dot."""
    for name in (
        "input_layernorm",
        "attn_gated_norm",
        "post_attention_layernorm",
        "mlp_gated_norm",
    ):
        setattr(layer, name, torch.nn.Identity())
    layer.self_attn = _NoAttention()


def test_router_rows_are_the_rounded_fp32_router(stub_kernels):
    torch.manual_seed(3)
    cfg = mochi_like_config(sconv=False)
    layer = _layer(cfg, torch.bfloat16)
    _identity_blocks(layer)
    assert layer.fuse_dense_weights(torch.bfloat16, router_bf16=True)
    router = layer.mlp.router.weight
    assert router.dtype == torch.float32  # the router keeps its own weight
    assert layer.mlp_in_has_router and layer.mlp_in_sizes[-1] == cfg.num_experts
    rows = layer.mlp_in_weight[-cfg.num_experts :]
    torch.testing.assert_close(rows, router.to(torch.bfloat16), rtol=0, atol=0)
    x = torch.randn(T, cfg.hidden_dim, dtype=torch.bfloat16)
    layer(torch.arange(T), x)
    got = layer.mlp.experts.last_logits
    assert got.dtype == torch.float32
    want = F.linear(x, router.to(torch.bfloat16)).float()
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_lever_off_keeps_the_fp32_router(stub_kernels):
    torch.manual_seed(4)
    cfg = mochi_like_config(sconv=False)
    layer = _layer(cfg, torch.bfloat16)
    _identity_blocks(layer)
    x = torch.randn(T, cfg.hidden_dim, dtype=torch.bfloat16)
    layer(torch.arange(T), x)
    stock = layer.mlp.experts.last_logits.clone()
    assert layer.fuse_dense_weights(torch.bfloat16)
    assert not layer.mlp_in_has_router
    assert layer.mlp_in_sizes[-1] == cfg.shared_expert_intermediate_dim
    layer(torch.arange(T), x)
    # The fork's Hero router: an FP32 dot rounded to the hidden dtype.
    want = F.linear(x.float(), layer.mlp.router.weight).to(torch.bfloat16).float()
    torch.testing.assert_close(layer.mlp.experts.last_logits, stock, rtol=0, atol=0)
    torch.testing.assert_close(stock, want, rtol=0, atol=0)


def test_non_hero_layers_keep_the_fp32_router(stub_kernels, monkeypatch):
    cfg = mochi_like_config(sconv=False)
    layer = _layer(cfg, torch.bfloat16)
    monkeypatch.setattr(layer.mlp, "cfg", types.SimpleNamespace(is_hero=False))
    assert layer.fuse_dense_weights(torch.bfloat16, router_bf16=True)
    assert not layer.mlp_in_has_router and layer.router_weight_bf16 is None


def test_quantized_dense_layers_get_the_router_alone(stub_kernels):
    torch.manual_seed(5)
    cfg = mochi_like_config(sconv=False)
    layer = _layer(cfg, torch.bfloat16)
    _identity_blocks(layer)
    layer.mlp.latent_down_proj.quant_method = object()  # e.g. online FP8
    # Stand-in for the quantized GEMM, so the stock MLP path still runs.
    weight = layer.mlp.latent_down_proj.weight
    layer.mlp.latent_down_proj.forward = lambda t: (F.linear(t, weight) + 0.5, None)
    x = torch.randn(T, cfg.hidden_dim, dtype=torch.bfloat16)
    assert not layer.fuse_dense_weights(torch.bfloat16, router_bf16=True)
    assert layer.mlp_in_weight is None
    torch.testing.assert_close(
        layer.router_weight_bf16,
        layer.mlp.router.weight.to(torch.bfloat16),
        rtol=0,
        atol=0,
    )
    out = layer(torch.arange(T), x)
    want_logits = F.linear(x, layer.router_weight_bf16).float()
    torch.testing.assert_close(
        layer.mlp.experts.last_logits, want_logits, rtol=0, atol=0
    )
    # Everything but the router dot is the stock MLP block.
    layer.router_weight_bf16 = None
    stock_logits = layer.mlp._router_logits
    layer.mlp._router_logits = lambda t: want_logits
    torch.testing.assert_close(layer(torch.arange(T), x), out, rtol=0, atol=0)
    layer.mlp._router_logits = stock_logits


@pytest.mark.parametrize("quantized_latent", [False, True])
def test_reload_refreshes_the_router_copy(quantized_latent, stub_kernels):
    dtype = torch.bfloat16
    model = _Model(_fused_config(sconv=False, router_bf16=True), dtype)
    layer = model.model.layers[0]
    if quantized_latent:
        layer.mlp.latent_up_proj.quant_method = object()
    layerwise.record_metadata_for_reloading(model)
    template = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.load_weights({name: torch.ones_like(p) for name, p in template.items()})
    model.process_weights_after_loading()
    experts = layer.mlp.router.weight.shape[0]

    def router_copy():
        if quantized_latent:
            return layer.router_weight_bf16
        return layer.mlp_in_weight[-experts:]

    address = router_copy().data_ptr()
    for value in (2, 3):
        weights = {
            name: torch.full_like(p, value)
            for name, p in template.items()
            if value == 2 or name.endswith("router.weight")
        }
        layerwise.initialize_layerwise_reload(model)
        model.load_weights(weights)
        layerwise.finalize_layerwise_reload(model, types.SimpleNamespace(dtype=dtype))
        assert router_copy().data_ptr() == address
        assert (router_copy() == value).all()
        assert (layer.mlp.router.weight == value).all()
