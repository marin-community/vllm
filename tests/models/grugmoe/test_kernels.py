# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fuse_route and fuse_sconv serving levers.

The CPU tests check the fused router's torch reference (its semantics,
including cutoff ties) against the fork's router, and the ShortConv decode
dispatch. The Triton kernels themselves need CUDA; those tests skip without
it."""

import types

import pytest
import torch

from tests.models.grugmoe.cpu_model import mochi_like_config
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.model_executor.models import grugmoe as gm
from vllm.model_executor.models import grugmoe_kernels as gk
from vllm.model_executor.models.grugmoe_serving import GrugMoeServingConfig
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata

cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="the Triton kernels need CUDA",
)
E, K, W_SUM, EPS = 384, 8, gm._ROUTER_COMBINE_WEIGHT_SUM, gm._ROUTER_COMBINE_WEIGHT_EPS


def _router(bias, fused=False, top_k=K):
    return gm.GrugMoeRouter(
        top_k=top_k, global_num_experts=bias.shape[0], bias=bias, fuse_route=fused
    )


def _stock_routing(router, logits, padding, monkeypatch):
    monkeypatch.setattr(gm, "_get_padding_mask", lambda n: padding)
    hidden = torch.ones(logits.shape[0], 4, device=logits.device)
    weights, ids = router._compute_routing(hidden, logits, None)
    return weights, ids, hidden


@pytest.mark.parametrize("with_padding", [False, True])
@pytest.mark.parametrize("m", [1, 7, 64])
def test_reference_matches_the_fork_router(m, with_padding, monkeypatch):
    torch.manual_seed(m)
    logits = torch.randn(m, E) * 3
    bias = torch.randn(E) * 0.5
    padding = (torch.rand(m) < 0.25) if with_padding else None
    router = _router(bias)
    w_stock, ids_stock, _ = _stock_routing(router, logits, padding, monkeypatch)
    w_ref, ids_ref = gk.grug_moe_route_reference(logits, bias, padding, K, W_SUM, EPS)
    assert ids_ref.dtype == ids_stock.dtype == torch.int32
    assert torch.equal(ids_ref, ids_stock)
    torch.testing.assert_close(w_ref, w_stock, rtol=1e-6, atol=1e-6)


def test_cutoff_ties_go_to_the_lowest_expert_index():
    m = 14
    logits = torch.zeros(m, E)
    logits[:, : K + 1] = 2  # nine experts tie for eight slots
    bias = torch.zeros(E)
    weights, ids = gk.grug_moe_route_reference(logits, bias, None, K, W_SUM, EPS)
    assert torch.equal(ids, torch.arange(K, dtype=torch.int32).expand(m, -1))
    torch.testing.assert_close(weights, torch.full((m, K), W_SUM / K))


def test_fused_routing_dispatch(monkeypatch):
    torch.manual_seed(1)
    bias = torch.randn(E)
    assert not _router(bias).fused  # lever off: the stock code
    assert _router(bias, fused=True).fused
    assert not _router(torch.zeros(2048), fused=True).fused
    # The fused path (the op runs its reference off CUDA) masks the padded
    # hidden rows as the stock path does.
    router = _router(bias, fused=True)
    logits = torch.randn(9, E)
    padding = torch.zeros(9, dtype=torch.bool)
    padding[-2:] = True
    monkeypatch.setattr(gm, "_get_padding_mask", lambda n: padding)
    hidden = torch.ones(9, 4)
    weights, ids = router._compute_routing_fused(hidden, logits, torch.int64)
    assert ids.dtype == torch.int64
    assert (hidden[-2:] == 0).all() and (hidden[:-2] == 1).all()
    stock = _router(bias)
    w_stock, ids_stock, _ = _stock_routing(stock, logits, padding, monkeypatch)
    assert torch.equal(ids, ids_stock.long())
    torch.testing.assert_close(weights, w_stock)
    # CPU tensors take the stock path even with the lever on.
    calls = []
    monkeypatch.setattr(router, "_compute_routing_fused", lambda *a: calls.append(a))
    router._compute_routing(torch.ones(9, 4), logits, None)
    assert not calls


@cuda
@pytest.mark.parametrize("m", [1, 7, 14, 64, 2048])
@pytest.mark.parametrize("with_padding", [False, True])
def test_grug_route_kernel_matches_reference(m, with_padding, monkeypatch):
    torch.manual_seed(m)
    logits = torch.randn(m, E, device="cuda") * 3
    bias = torch.randn(E, device="cuda") * 0.5
    padding = (torch.rand(m, device="cuda") < 0.25) if with_padding else None
    w_ref, ids_ref = gk.grug_moe_route_reference(logits, bias, padding, K, W_SUM, EPS)
    weights, ids = torch.ops.vllm.grug_moe_route(logits, bias, padding, K, W_SUM, EPS)
    assert torch.equal(ids, ids_ref)
    torch.testing.assert_close(weights, w_ref, rtol=1e-6, atol=1e-6)
    router = _router(bias)
    w_stock, ids_stock, _ = _stock_routing(router, logits, padding, monkeypatch)
    assert torch.equal(ids, ids_stock)
    torch.testing.assert_close(weights, w_stock, rtol=1e-6, atol=1e-6)


@cuda
@pytest.mark.parametrize("m", [1, 14, 2048])
def test_grug_route_kernel_cutoff_ties(m):
    logits = torch.zeros(m, E, device="cuda")
    logits[:, : K + 1] = 2
    bias = torch.zeros(E, device="cuda")
    weights, ids = torch.ops.vllm.grug_moe_route(logits, bias, None, K, W_SUM, EPS)
    assert torch.equal(ids, torch.arange(K, device="cuda").int().expand(m, -1))
    torch.testing.assert_close(weights, torch.full_like(weights, W_SUM / K))


@cuda
@pytest.mark.parametrize("m", [1, 8, 14, 64])
def test_conv1d_null_block_passthrough_matches_stock(m):
    """Stock ShortConv decode (copy x into out, then causal_conv1d_update)
    equals the passthrough kernel without the copy, in outputs and states,
    with null-block (padded) rows."""
    torch.manual_seed(m)
    dim, width, lines = 6144, 4, 160
    x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(dim, width, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(lines, dim, width - 1, device="cuda", dtype=torch.bfloat16)
    idx = torch.randperm(lines - 1, device="cuda")[:m].to(torch.int32) + 1
    idx[::3] = 0  # the null block
    s_ref, s_new = state.clone(), state.clone()
    out_ref = x.clone()
    causal_conv1d_update(
        x, s_ref, w, None, activation=None, conv_state_indices=idx, out=out_ref
    )
    out_new = torch.full_like(x, float("nan"))
    causal_conv1d_update(
        x,
        s_new,
        w,
        None,
        activation=None,
        conv_state_indices=idx,
        out=out_new,
        null_block_passthrough=True,
    )
    assert torch.equal(out_new, out_ref)
    assert torch.equal(s_new, s_ref)


def test_passthrough_rejects_varlen_inputs():
    x = torch.zeros(2, 4)
    with pytest.raises(ValueError, match="non-varlen"):
        causal_conv1d_update(
            x,
            torch.zeros(3, 4, 3),
            torch.zeros(4, 4),
            conv_state_indices=torch.zeros(2, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2]),
            null_block_passthrough=True,
        )


def _decode_metadata(num_decodes, num_accepted_tokens=None):
    md = object.__new__(ShortConvAttentionMetadata)
    md.num_decode_tokens = md.num_decodes = num_decodes
    md.num_prefill_tokens = md.num_prefills = 0
    md.state_indices_tensor_d = torch.zeros(num_decodes, dtype=torch.int32)
    md.num_accepted_tokens = num_accepted_tokens
    md.query_start_loc_d = None
    return md


@pytest.mark.parametrize(
    "lever,spec,passthrough",
    [(False, False, False), (True, False, True), (True, True, False)],
)
def test_short_conv_decode_dispatch(
    lever, spec, passthrough, monkeypatch, cpu_model_parallel
):
    monkeypatch.setattr(gm.current_platform, "is_cuda_alike", lambda: True)
    conv = gm.GrugMoeShortConv(
        8,
        4,
        torch.float32,
        None,
        prefix=f"sc.{lever}{spec}",
        null_block_passthrough=lever,
    )
    conv.weight.data.normal_()
    conv.kv_cache = (torch.zeros(3, 8, 3),)
    md = _decode_metadata(4, torch.ones(4, dtype=torch.int32) if spec else None)
    monkeypatch.setattr(
        gm,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata={conv.prefix: md}),
    )
    calls = []

    def update(x, *args, out, **kwargs):
        calls.append((out.clone(), kwargs))

    monkeypatch.setattr(gm, "causal_conv1d_update", update)
    x = torch.randn(6, 8)
    output = torch.full_like(x, float("nan"))
    conv.forward_impl(x, output)
    ((out_at_call, kwargs),) = calls
    assert kwargs.get("null_block_passthrough", False) == passthrough
    # The stock path pre-copies x; the passthrough leaves it to the kernel.
    assert out_at_call.isnan().all() == passthrough
    if not passthrough:
        torch.testing.assert_close(out_at_call, x[:4])
    assert (output[4:] == 0).all()


@pytest.mark.parametrize("enabled", [False, True])
def test_levers_reach_the_router_and_short_convs(enabled, stub_kernels):
    serving = GrugMoeServingConfig(fuse_route=enabled, fuse_sconv=enabled)
    cfg = mochi_like_config(sconv=True, num_experts=E, serving=serving)
    layer = gm.GrugMoeDecoderLayer(
        cfg, None, torch.float32, layer_index=1, prefix=f"levers.{enabled}"
    )
    assert layer.mlp.experts.router.fused == enabled
    convs = (layer.self_attn.sconv_k, layer.sconv_attn, layer.sconv_mlp)
    assert all(conv.null_block_passthrough == enabled for conv in convs)
