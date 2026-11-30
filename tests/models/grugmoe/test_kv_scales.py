# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrated E4M3 KV scales: the kv_scales, match_xsa_v and kv_stats_dir
levers and tools/grugmoe_kv_scales.py."""

import glob
import hashlib
import json
import math
import types
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from tests.models.grugmoe.cpu_model import GQAStub, mochi_like_config
from tools.grugmoe_kv_scales import calibrate
from vllm.model_executor.layers.attention import attention
from vllm.model_executor.models import grugmoe as gm
from vllm.model_executor.models.grugmoe_serving import (
    GrugMoeKVScalesFile,
    GrugMoeServingConfig,
    QKVScales,
    read_kv_scales,
)
from vllm.v1.attention.backends.flashinfer import FlashInferImpl

T = 5
EXAMPLE_SCALES = (
    Path(__file__).parents[3]
    / "examples/grugmoe/kv_scales_mochi_sft_fullab_v2_step_400407.json"
)


# ---------------------------------------------------------------- calibration
def test_calibrate_max_across_ranks():
    layer = "model.layers.3.self_attn.attn"
    assert calibrate(
        [
            {layer: {"q_absmax": 7.0, "k_absmax": 3.5, "v_absmax": 0.4375}},
            {
                "_calls": 1,
                layer: {"q_absmax": 14.0, "k_absmax": 1.0, "v_absmax": 0.875},
            },
            {},
        ]
    ) == {layer: {"q": 0.0625, "k": 0.015625, "v": 0.00390625}}


def test_calibrate_rejects_invalid_max():
    with pytest.raises(ValueError, match="Invalid v absolute maximum"):
        calibrate([{"attn": {"q_absmax": 7.0, "k_absmax": 3.5, "v_absmax": math.nan}}])


def test_calibrate_requires_complete_worker_dumps():
    stats = {"q_absmax": 7.0, "k_absmax": 3.5, "v_absmax": 1.0}
    with pytest.raises(ValueError, match="Expected 2 nonempty"):
        calibrate([{"a": stats}, {"_calls": 0}], expected_ranks=2)
    with pytest.raises(ValueError, match="Incomplete"):
        calibrate([{"a": stats, "b": stats}, {"a": stats}], expected_ranks=2)
    assert "a" in calibrate([{"a": stats}, {}, {"a": stats}], expected_ranks=2)


# ------------------------------------------------------------- loading scales
class _ScaledAttention(nn.Module):
    """vLLM Attention's scale state, with a chosen impl and cache dtype."""

    def __init__(self, name, cache_dtype, impl=None):
        super().__init__()
        self.layer_name = name
        self.kv_cache_dtype = cache_dtype
        self.impl = impl if impl is not None else types.SimpleNamespace()
        attention.set_default_quant_scales(self, register_buffer=True)


def _flashinfer_impl(quant_query: bool):
    impl = object.__new__(FlashInferImpl)
    impl.supports_quant_query_input = quant_query
    return impl


def test_scales_apply_to_e4m3_layers_only():
    values = {"q": 0.25, "k": 0.125, "v": 0.0625}
    scales = {"attn": QKVScales(**values)}
    quant = _ScaledAttention("attn", "fp8", _flashinfer_impl(True))
    assert gm._apply_kv_scales(quant, scales)
    for kind, value in values.items():
        assert getattr(quant, f"_{kind}_scale").item() == value
        assert getattr(quant, f"_{kind}_scale_float") == value
    assert quant._k_scale_cpu.item() == 0.125 and quant._v_scale_cpu.item() == 0.0625
    # A BF16 cache layer keeps unit scales and needs no entry.
    bf16 = _ScaledAttention("other", "auto")
    assert not gm._apply_kv_scales(bf16, scales)
    assert bf16._v_scale.item() == 1


def test_e4m3_layers_need_scales():
    with pytest.raises(ValueError, match="no FP8 KV scales for attn2"):
        gm._apply_kv_scales(_ScaledAttention("attn2", "fp8"), {})
    with pytest.raises(ValueError, match="BF16 queries"):
        gm._apply_kv_scales(
            _ScaledAttention("attn", "fp8", _flashinfer_impl(False)),
            {"attn": QKVScales(q=1, k=0.5, v=1)},
        )


def _scales_file(tmp_path, scales) -> GrugMoeKVScalesFile:
    path = tmp_path / "scales.json"
    path.write_text(json.dumps(scales))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return GrugMoeKVScalesFile(path=str(path), sha256=digest)


def test_read_kv_scales_checks_the_digest(tmp_path):
    file = _scales_file(tmp_path, {"attn": {"q": 1, "k": 0.5, "v": 0.25}})
    assert read_kv_scales(file) == {"attn": QKVScales(q=1.0, k=0.5, v=0.25)}
    with open(file.path, "a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="SHA-256"):
        read_kv_scales(file)


@pytest.mark.parametrize(
    "layer, match",
    [
        ({"q": 1, "k": -1, "v": 1}, "Invalid k scale"),
        ({"q": 1, "k": math.inf, "v": 1}, "Invalid k scale"),
        ({"q": 1, "k": "0.5", "v": 1}, "Invalid k scale"),
        ({"q": 1, "k": 1}, "exactly q, k and v"),
    ],
)
def test_read_kv_scales_validates_every_layer(tmp_path, layer, match):
    with pytest.raises(ValueError, match=match):
        read_kv_scales(_scales_file(tmp_path, {"attn": layer}))


class _ScaledGQA(GQAStub):
    """GQA over an E4M3-like cache: attention reads V rounded with _v_scale."""

    cache_dtype = "fp8"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kv_cache_dtype = self.cache_dtype
        self.impl = types.SimpleNamespace()
        attention.set_default_quant_scales(self, register_buffer=True)

    def forward(self, q, k, v):
        if self.kv_cache_dtype == "fp8":
            v = gm._round_like_e4m3_cache(v, self._v_scale)
        return super().forward(q, k, v)


class _Model(nn.Module):
    process_weights_after_loading = gm.GrugMoeForCausalLM.process_weights_after_loading
    apply_kv_scales = gm.GrugMoeForCausalLM.apply_kv_scales

    def __init__(self, cfg, kv_scales):
        super().__init__()
        self.config = cfg
        self.kv_scales = kv_scales
        self.layers = nn.ModuleList(
            gm.GrugMoeAttention(
                cfg, None, torch.float32, None, True, 1.0, True, prefix=f"l{i}"
            )
            for i in range(2)
        )


def test_post_load_hook_applies_the_scales(monkeypatch, stub_kernels):
    monkeypatch.setattr(gm, "Attention", _ScaledGQA)
    cfg = mochi_like_config(sconv=False)
    model = _Model(cfg, kv_scales=None)
    model.process_weights_after_loading()  # lever off: unit scales
    assert all(layer.attn._v_scale.item() == 1 for layer in model.layers)
    scales = {
        f"l{i}.attn": QKVScales(q=2.0**-i, k=2.0**-3, v=2.0 ** (-4 - i))
        for i in range(2)
    }
    model = _Model(cfg, kv_scales=scales)
    model.process_weights_after_loading()
    for i, layer in enumerate(model.layers):
        assert layer.attn._v_scale.item() == 2.0 ** (-4 - i)
        assert layer.attn._q_scale_float == 2.0**-i


# ------------------------------------------------------------------- XSA's V
def _xsa_attention(cache_dtype, monkeypatch, match):
    monkeypatch.setattr(_ScaledGQA, "cache_dtype", cache_dtype)
    monkeypatch.setattr(gm, "Attention", _ScaledGQA)
    torch.manual_seed(7)
    module = gm.GrugMoeAttention(
        mochi_like_config(
            sconv=False, serving=GrugMoeServingConfig(match_xsa_v=match)
        ),
        None,
        torch.float32,
        None,
        use_rope=True,
        qk_mult_scale=1.0,
        is_global=True,
        prefix=f"xsa.{cache_dtype}.{match}",
    )
    for param in module.parameters():
        param.data.normal_()
    module.attn._v_scale.fill_(0.125)
    return module


@pytest.mark.parametrize("cache_dtype", ["fp8", "auto"])
def test_xsa_uses_the_cached_current_value(cache_dtype, monkeypatch, stub_kernels):
    attn = _xsa_attention(cache_dtype, monkeypatch, match=True)
    assert attn.match_xsa_v == (cache_dtype == "fp8")
    positions, x = torch.arange(T), torch.randn(T, attn.cfg.hidden_dim)
    output = attn(positions, x)
    attn.match_xsa_v = False  # the stock forward
    unpaired = attn(positions, x)
    if cache_dtype == "fp8":
        assert (unpaired - output).abs().max() > 1e-3
        # Rounding the projection itself gives attention and XSA the same V.
        v_proj = attn.v_proj.forward
        monkeypatch.setattr(
            attn.v_proj,
            "forward",
            lambda h: (
                gm._round_like_e4m3_cache(v_proj(h)[0], attn.attn._v_scale),
                None,
            ),
        )
        unpaired = attn(positions, x)
    torch.testing.assert_close(output, unpaired, rtol=1e-5, atol=1e-5)


def test_match_xsa_v_is_off_by_default(monkeypatch, stub_kernels):
    assert not _xsa_attention("fp8", monkeypatch, match=False).match_xsa_v


def test_round_like_e4m3_cache_saturates_and_rounds():
    scale = torch.tensor(0.5)
    v = torch.tensor([1000.0, -1000.0, 0.3, 1.0])
    out = gm._round_like_e4m3_cache(v, scale)
    assert out[0] == 224 and out[1] == -224 and out[3] == 1.0
    assert out[2] != 0.3 and abs(out[2] - 0.3) < 0.02


# ------------------------------------------------------------------ KV stats
def test_kv_stats_dump_feeds_calibration(tmp_path, monkeypatch, stub_kernels):
    monkeypatch.setattr(gm, "_KV_STATS", None)
    monkeypatch.setattr(gm.atexit, "register", lambda fn: None)
    monkeypatch.setattr(gm, "Attention", _ScaledGQA)
    serving = GrugMoeServingConfig(kv_stats_dir=str(tmp_path))
    module = gm.GrugMoeAttention(
        mochi_like_config(sconv=False, serving=serving),
        None,
        torch.float32,
        None,
        True,
        1.0,
        True,
        prefix="stats",
    )
    for param in module.parameters():
        param.data.normal_()
    captured = {}

    def attend(q, k, v):
        captured.update(q=q, k=k, v=v)
        return torch.zeros_like(q)

    module.attn.forward = attend
    for _ in range(2):
        module(torch.arange(T), torch.randn(T, module.cfg.hidden_dim))
    gm._KV_STATS.dump()
    (path,) = glob.glob(str(tmp_path / "kvstats.*.json"))
    with open(path) as stream:
        stats = json.load(stream)
    layer = stats["stats.attn"]
    assert stats["_calls"] == 2 and layer["n"] == 2
    assert layer["v_absmax"] >= captured["v"].abs().max().item()
    assert layer["k_count"] == 2 * captured["k"].numel()
    scales = calibrate([stats], expected_ranks=1)
    assert set(scales) == {"stats.attn"}
    assert scales["stats.attn"]["v"] * 224 >= layer["v_absmax"]


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_kv_stats_needs_eager(enforce_eager, tmp_path):
    config = types.SimpleNamespace(
        additional_config={"grugmoe": {"kv_stats_dir": str(tmp_path)}},
        model_config=types.SimpleNamespace(enforce_eager=enforce_eager),
    )
    if enforce_eager:
        assert GrugMoeServingConfig.from_vllm_config(config).kv_stats_dir
        return
    with pytest.raises(ValueError, match="enforce-eager"):
        GrugMoeServingConfig.from_vllm_config(config)


def test_kv_scales_need_a_digest():
    with pytest.raises(ValidationError, match="sha256"):
        GrugMoeServingConfig(kv_scales={"path": "scales.json"})


def test_example_scales_load():
    path = EXAMPLE_SCALES
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    scales = read_kv_scales(GrugMoeKVScalesFile(path=str(path), sha256=digest))
    assert len(scales) == 48
    # Power-of-two scales, as the calibration tool writes them.
    values = [value for layer in scales.values() for value in vars(layer).values()]
    assert all(math.log2(value).is_integer() for value in values)
