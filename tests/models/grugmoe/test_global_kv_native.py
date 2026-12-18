# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""global_kv_native: layers keep their logical KV heads in the cache instead
of repeating them to num_kv_heads."""

from dataclasses import replace

import pytest
import torch

from tests.models.grugmoe.cpu_model import GQAStub, mochi_like_config
from vllm.model_executor.models import grugmoe as gm
from vllm.model_executor.models.grugmoe_serving import GrugMoeServingConfig
from vllm.v1.core.kv_cache_utils import unify_kv_cache_spec_page_size
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec


def _attention(cfg, is_global, monkeypatch, native, prefix):
    monkeypatch.setattr(gm, "Attention", GQAStub)
    module = gm.GrugMoeAttention(
        replace(cfg, serving=GrugMoeServingConfig(global_kv_native=native)),
        cache_config=None,
        params_dtype=torch.float32,
        sliding_window=None if is_global else cfg.sliding_window,
        use_rope=True,
        qk_mult_scale=0.7,
        is_global=is_global,
        prefix=prefix,
    )
    return module


@pytest.mark.parametrize("log_scaling", [False, True])
@pytest.mark.parametrize("is_global", [True, False])
def test_native_kv_heads_match_stock_forward(
    is_global, log_scaling, monkeypatch, cpu_model_parallel
):
    fields = (
        dict(
            artifact_schema_version=3,
            log_scaling_n_floor=2,
            log_scaling_alpha=0.1,
            log_scaling_power=2.0,
        )
        if log_scaling
        else {}
    )
    cfg = mochi_like_config(**fields)
    stock = _attention(cfg, is_global, monkeypatch, False, "stock")
    native = _attention(cfg, is_global, monkeypatch, True, "native")
    torch.manual_seed(0)
    for param in stock.parameters():
        param.data.normal_()
    native.load_state_dict(stock.state_dict())
    logical = cfg.logical_kv_heads(is_global=is_global)
    # Lever off: the stock cache layout with num_kv_heads per layer.
    assert stock.cache_kv_heads == stock.attn.num_kv_heads == cfg.num_kv_heads
    assert native.cache_kv_heads == native.attn.num_kv_heads == logical

    positions = torch.arange(6) * 3
    hidden = torch.randn(6, cfg.hidden_dim)
    want = stock(positions, hidden)
    got = native(positions, hidden)
    assert stock.attn.seen_kv_heads == cfg.num_kv_heads
    assert native.attn.seen_kv_heads == logical
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_native_global_group_gets_a_larger_block():
    """unify_kv_cache_spec_page_size doubles the block of the half-size page."""
    common = dict(block_size=16, head_size=128, dtype=torch.bfloat16)
    specs = {
        "local": SlidingWindowSpec(num_kv_heads=12, sliding_window=4096, **common),
        "global": FullAttentionSpec(num_kv_heads=6, **common),
    }
    unified = unify_kv_cache_spec_page_size(specs)
    assert unified["local"].block_size == 16
    assert unified["global"].block_size == 32
    assert unified["global"].page_size_bytes == unified["local"].page_size_bytes
