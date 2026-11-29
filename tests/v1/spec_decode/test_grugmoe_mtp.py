# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the fused GrugMoE MTP head and its speculator wiring.

The served path (shared-KV attention, CUDA graphs, cutlass FP8 GEMMs) needs a
GPU. Here vLLM's attention, linear layers and FP8 ops are replaced by small
torch stand-ins with the same contracts, and everything else is the real code.
"""

import json
import pickle
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

import vllm._custom_ops as ops
import vllm.config.vllm as vllm_config_module
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.attention import attention
from vllm.model_executor.models import grugmoe_mtp as gm
from vllm.model_executor.models.utils import extract_layer_index
from vllm.transformers_utils.configs.grugmoe import GrugMoeConfig
from vllm.transformers_utils.configs.grugmoe_mtp import GrugMoeMTPConfig
from vllm.v1.attention.backends.flashinfer import FlashInferImpl
from vllm.v1.worker.gpu.spec_decode.grugmoe_mtp import speculator as sp

D, H, HK, HD, FF, VOCAB = 64, 4, 2, 16, 96, 100


def test_the_config_survives_pickling():
    # Spawned workers unpickle the draft config.
    cfg = pickle.loads(pickle.dumps(GrugMoeMTPConfig(kv_layer=46, q_scale=0.0625)))
    assert (cfg.kv_layer, cfg.q_scale, cfg.num_hidden_layers) == (46, 0.0625, 1)
    assert (cfg.num_nextn_predict_layers, cfg.tie_word_embeddings) == (1, False)


def test_attention_layer_sorts_after_the_target_layers():
    name = gm.attn_layer_name(gm.LAYER_PREFIX)
    assert name == "grugmoe_mtp.layers.48.attn"
    assert extract_layer_index(name, 1) == gm.ATTN_LAYER_INDEX
    names = [name, "model.layers.46.self_attn.attn", "model.layers.0.self_attn.attn"]
    assert sorted(names, key=lambda n: extract_layer_index(n, 1))[-1] == name


# Speculative configs built from checkpoint directories.


def _write_config(directory, config) -> str:
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config.to_dict()))
    return str(directory)


@pytest.fixture
def target_config(tmp_path) -> ModelConfig:
    target = GrugMoeConfig(
        vocab_size=VOCAB,
        hidden_dim=D,
        num_layers=4,
        num_heads=H,
        num_kv_heads=HK,
        head_dim=HD,
        architectures=["GrugMoeForCausalLM"],
    )
    path = _write_config(tmp_path / "target", target)
    return ModelConfig(model=path, skip_tokenizer_init=True)


@pytest.fixture
def head_path(tmp_path) -> str:
    return _write_config(
        tmp_path / "head", _head_config(architectures=["GrugMoeMTPModel"])
    )


def speculative_config(
    head_path: str, target_config: ModelConfig, **kwargs
) -> SpeculativeConfig:
    return SpeculativeConfig(
        model=head_path,
        num_speculative_tokens=3,
        target_model_config=target_config,
        target_parallel_config=ParallelConfig(),
        **kwargs,
    )


def v2_vllm_config(monkeypatch, spec: SpeculativeConfig) -> VllmConfig:
    # The V2 model runner needs Triton, which a CPU test host may lack.
    monkeypatch.setattr(vllm_config_module, "HAS_TRITON", True)
    config = VllmConfig(
        model_config=spec.target_model_config,
        speculative_config=spec,
        device_config=DeviceConfig(device="cpu"),
    )
    assert config.use_v2_model_runner
    return config


def test_the_head_checkpoint_selects_mtp(head_path, target_config):
    spec = speculative_config(head_path, target_config)
    assert spec.method == "mtp"
    assert spec.draft_model_config.hf_config.model_type == "grug_moe_mtp"
    assert spec.draft_model_config.architectures == ["GrugMoeMTPModel"]


def test_fp8_drafting_changes_the_compile_hash(monkeypatch, head_path, target_config):
    hashes = {
        quantization: v2_vllm_config(
            monkeypatch,
            speculative_config(head_path, target_config, quantization=quantization),
        ).compute_hash()
        for quantization in (None, "fp8")
    }
    assert hashes[None] != hashes["fp8"]


# Head construction and forward on CPU.

_K = torch.randn(7, HK, HD, generator=torch.Generator().manual_seed(2))
_V = torch.randn(7, HK, HD, generator=torch.Generator().manual_seed(3))


class _SharedKVAttention(nn.Module):
    """Query-only attention over a fixed K/V, standing in for the shared cache."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, prefix="", **kw):
        super().__init__()
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.num_kv_heads, self.prefix = num_kv_heads, prefix
        self.sliding_window = kw.get("per_layer_sliding_window")

    def forward(self, q, k, v):
        assert k is None and v is None
        return _attend(q, self.num_heads, self.head_size, self.scale)


def _attend(q: torch.Tensor, num_heads: int, head_dim: int, scale: float):
    q = q.view(-1, num_heads, head_dim)
    rep = num_heads // _K.shape[1]
    k, v = _K.repeat_interleave(rep, 1), _V.repeat_interleave(rep, 1)
    p = torch.einsum("thd,shd->ths", q, k).mul(scale).softmax(-1)
    return torch.einsum("ths,shd->thd", p, v).reshape(q.shape[0], -1)


class _Linear(nn.Linear):
    def __init__(self, input_size: int, output_size: int):
        super().__init__(input_size, output_size, bias=False)

    def forward(self, x):
        return super().forward(x), None


def _head_config(**overrides) -> GrugMoeMTPConfig:
    kwargs = dict(
        hidden_size=D,
        num_attention_heads=H,
        num_key_value_heads=HK,
        head_dim=HD,
        intermediate_size=FF,
        vocab_size=VOCAB,
        max_position_embeddings=4096,
    )
    return GrugMoeMTPConfig(**(kwargs | overrides))


@pytest.fixture
def cpu_head(monkeypatch):
    monkeypatch.setattr(gm, "Attention", _SharedKVAttention)
    monkeypatch.setattr(gm, "_linear", lambda i, o, prefix: _Linear(i, o))
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=_head_config())
        ),
        cache_config=None,
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, custom_ops=["none"]
        ),
    )
    with set_current_vllm_config(cast(Any, vllm_config)):
        head = gm.GrugMoeMTP(vllm_config=cast(Any, vllm_config))
        yield head


_EXPORT_SHAPES = {
    "e_norm.weight": (D,),
    "h_norm.weight": (D,),
    "w_in.weight": (D, 2 * D),
    "a_norm.weight": (D,),
    "q_proj.weight": (H * HD, D),
    "q_gain": (H,),
    "gate.weight": (H, D),
    "o_proj.weight": (D, H * HD),
    "m_norm.weight": (D,),
    "gate_up.weight": (2 * FF, D),
    "down.weight": (D, FF),
}


def _export(tmp_path) -> dict[str, torch.Tensor]:
    """A head checkpoint in the documented format."""
    g = torch.Generator().manual_seed(0)
    weights = {
        name: (torch.randn(shape, generator=g) * 0.3).to(
            torch.float32 if name == "q_gain" else torch.bfloat16
        )
        for name, shape in _EXPORT_SHAPES.items()
    }
    save_file(weights, str(tmp_path / "model.safetensors"))
    config = _head_config(architectures=["GrugMoeMTPModel"], q_scale=0.0625)
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    return weights


def test_exported_checkpoint_loads(cpu_head, tmp_path):
    _export(tmp_path)
    cfg = GrugMoeMTPConfig.from_pretrained(str(tmp_path))
    assert cfg.model_type == "grug_moe_mtp"
    assert cfg.architectures == ["GrugMoeMTPModel"]
    assert (cfg.hidden_size, cfg.kv_layer, cfg.sliding_window) == (D, 46, 2048)
    exported = load_file(str(tmp_path / "model.safetensors"))
    loaded = cpu_head.load_weights(exported.items())
    assert loaded == {f"model.{name}" for name in _EXPORT_SHAPES}
    params = dict(cpu_head.named_parameters())
    assert all(params[f"model.{n}"].shape == s for n, s in _EXPORT_SHAPES.items())
    assert cpu_head.model.attn.prefix == "grugmoe_mtp.layers.48.attn"


def test_load_weights_refuses_unknown_and_missing(cpu_head, tmp_path):
    weights = _export(tmp_path)
    with pytest.raises(ValueError, match="Unexpected"):
        cpu_head.load_weights(list(weights.items()) + [("extra", torch.zeros(1))])
    del weights["q_gain"]
    with pytest.raises(ValueError, match="lacks"):
        cpu_head.load_weights(weights.items())


def test_forward_matches_the_head_equations(cpu_head, tmp_path):
    weights = {k: v.float() for k, v in _export(tmp_path).items()}
    cpu_head.load_weights(weights.items())
    head = cpu_head.float()
    g = torch.Generator().manual_seed(4)
    embed, norm, gated = nn.Embedding(VOCAB, D), nn.LayerNorm(D), nn.Linear(D, D)
    m = head.model
    m.embed_tokens, m.norm, m.final_gated_norm = embed, norm, gated
    ids = torch.tensor([1, 5, 7, 9])
    positions = torch.tensor([3, 9, 100, 2000])
    hidden = torch.randn(4, D, generator=g)

    def rms(x, w=None, eps=1e-5):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return y if w is None else y * w

    W = weights
    u = torch.cat(
        [rms(embed(ids), W["e_norm.weight"]), rms(hidden, W["h_norm.weight"])], -1
    )
    u = u @ W["w_in.weight"].T
    a = rms(u, W["a_norm.weight"])
    q = rms((a @ W["q_proj.weight"].T).view(4, H, HD), eps=1e-6).reshape(4, -1)
    q, _ = m.rotary_emb(positions, q, None)
    q = (q.view(4, H, HD) * W["q_gain"][None, :, None]).reshape(4, -1)
    o = _attend(q, H, HD, HD**-0.5).view(4, H, HD)
    o = (o * 2 * torch.sigmoid(a @ W["gate.weight"].T)[..., None]).reshape(4, -1)
    u = u + o @ W["o_proj.weight"].T
    gu = rms(u, W["m_norm.weight"]) @ W["gate_up.weight"].T
    u = u + (torch.nn.functional.silu(gu[:, :FF]) * gu[:, FF:]) @ W["down.weight"].T
    want = gated(norm(u))

    with torch.no_grad():
        got = head(ids, positions, hidden)
    torch.testing.assert_close(got, want.detach(), rtol=1e-4, atol=1e-4)


# FP8 drafting.


def test_fp8_rows_is_per_channel_e4m3_and_chunking_does_not_change_it():
    g = torch.Generator().manual_seed(0)
    scale_rows = torch.logspace(-3, 1, 300).unsqueeze(1)
    w = (torch.randn(300, 64, generator=g) * scale_rows).to(torch.bfloat16)
    q, s = gm.fp8_rows(w, chunk_elems=64 * 7)
    q1, s1 = gm.fp8_rows(w)
    assert q.dtype == torch.float8_e4m3fn
    assert s.shape == (300, 1) and s.dtype == torch.float32
    assert torch.equal(q.view(torch.uint8), q1.view(torch.uint8))
    assert torch.equal(s, s1)
    fmax = torch.finfo(torch.float8_e4m3fn).max
    assert torch.equal(q.float().abs().amax(dim=1), torch.full((300,), fmax))
    err = (q.float() * s - w.float()).abs()
    assert bool((err <= w.float().abs() * 2**-4 + s * 2**-9).all())


def test_fp8_linear_needs_cutlass_aligned_weights():
    lin = gm.Fp8Linear(torch.randn(32, 48, dtype=torch.bfloat16))
    assert lin.weight_t.shape == (48, 32) and lin.weight_t.stride() == (1, 48)
    assert lin.weight_scale.shape == (32, 1)
    assert not lin.state_dict()
    for shape in ((24, 48), (32, 40), (32,)):
        with pytest.raises(ValueError, match="multiples of 16"):
            gm.Fp8Linear(torch.randn(*shape, dtype=torch.bfloat16))


@pytest.fixture
def reference_fp8_ops(monkeypatch):
    """CPU stand-ins for the two FP8 ops, asserting the fork's contract."""
    fmax = torch.finfo(torch.float8_e4m3fn).max

    def scaled_fp8_quant(x, scale=None, use_per_token_if_dynamic=False, **kw):
        assert scale is None and use_per_token_if_dynamic and x.dim() == 2
        s = (x.float().abs().amax(dim=1, keepdim=True) / fmax).clamp_min(1e-12)
        return (x.float() / s).clamp(-fmax, fmax).to(torch.float8_e4m3fn), s

    def cutlass_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
        m, k = a.shape
        n = b.shape[1]
        assert a.dtype == b.dtype == torch.float8_e4m3fn
        assert b.shape[0] == k and a.stride() == (k, 1)
        assert b.stride() == (1, k), "b must be column-major"
        assert scale_a.shape == (m, 1) and scale_b.shape == (n, 1) and bias is None
        return ((a.float() * scale_a) @ (b.float() * scale_b.t())).to(out_dtype)

    monkeypatch.setattr(ops, "scaled_fp8_quant", scaled_fp8_quant)
    monkeypatch.setattr(ops, "cutlass_scaled_mm", cutlass_scaled_mm)


@pytest.mark.usefixtures("reference_fp8_ops")
def test_fp8_linear_forward_matches_the_bf16_product():
    g = torch.Generator().manual_seed(1)
    scale_rows = torch.logspace(-2, 0, 64).unsqueeze(1)
    w = (torch.randn(64, 96, generator=g) * scale_rows).to(torch.bfloat16)
    x = torch.randn(2, 5, 96, generator=g).to(torch.bfloat16)
    y, extra = gm.Fp8Linear(w)(x)
    ref = x.float() @ w.float().t()
    assert extra is None and y.shape == (2, 5, 64) and y.dtype == torch.bfloat16
    assert float((y.float() - ref).norm() / ref.norm()) < 0.05


def _draft(
    vocab=80,
    org=64,
    dtype=torch.bfloat16,
    soft_cap=None,
    scale=1.0,
    head_dtype=None,
    proj_rows=32,
):
    """A loaded head as fp8_drafting sees it."""
    d = nn.Module()
    d.model = nn.Module()
    for name in gm.FP8_PROJ:
        rows = proj_rows if name == "down" else 32
        setattr(d.model, name, nn.Linear(48, rows, bias=False, dtype=torch.bfloat16))
    d.model.gate = nn.Linear(48, 48, bias=False, dtype=torch.bfloat16)
    d.lm_head = nn.Linear(48, vocab, bias=False, dtype=dtype)
    d.lm_head8 = None
    d.logits_processor = SimpleNamespace(
        soft_cap=soft_cap, scale=scale, org_vocab_size=org, head_dtype=head_dtype
    )
    return d


def test_fp8_drafting_swaps_the_drafting_gemms_and_keeps_the_verifying_head():
    d = _draft()
    head, gate = d.lm_head, d.model.gate
    assert gm.apply_drafting_precision(d, "fp8") == "fp8"
    assert all(isinstance(getattr(d.model, n), gm.Fp8Linear) for n in gm.FP8_PROJ)
    assert d.model.gate is gate
    assert d.lm_head is head
    # The drafting copy drops the padded vocab rows.
    assert d.lm_head8.weight_t.shape == (48, 64)


def test_bf16_drafting_leaves_the_head_alone():
    d = _draft()
    proj = {n: getattr(d.model, n) for n in gm.FP8_PROJ}
    assert gm.apply_drafting_precision(d, None) == "bf16"
    assert all(getattr(d.model, n) is proj[n] for n in proj) and d.lm_head8 is None
    with pytest.raises(ValueError, match="drafting precision"):
        gm.apply_drafting_precision(d, "awq")
    assert all(getattr(d.model, n) is proj[n] for n in proj) and d.lm_head8 is None


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (dict(dtype=torch.float32), "BF16/FP16"),
        (dict(soft_cap=30.0), "soft cap"),
        (dict(scale=0.5), "soft cap or scale"),
        (dict(head_dtype=torch.float32), "head_dtype"),
        (dict(vocab=32), "whole LM head"),
        (dict(org=72), "multiples of 16"),
        (dict(proj_rows=24), "multiples of 16"),
    ],
)
def test_fp8_drafting_refuses_a_head_it_would_draft_wrong_with(bad, match):
    d = _draft(**bad)
    proj = {n: getattr(d.model, n) for n in gm.FP8_PROJ}
    with pytest.raises(ValueError, match=match):
        gm.fp8_drafting(d)
    assert all(getattr(d.model, n) is proj[n] for n in proj) and d.lm_head8 is None


def test_compute_logits_drafts_through_the_fp8_copy_when_set():
    m = gm.GrugMoeMTP.__new__(gm.GrugMoeMTP)
    nn.Module.__init__(m)
    h = torch.randn(3, 8)
    m.lm_head, m.lm_head8 = cast(Any, object()), None
    m.logits_processor = cast(Any, lambda head, hidden: ("bf16", head, hidden))
    assert m.compute_logits(h)[:2] == ("bf16", m.lm_head)
    m.lm_head8 = cast(Any, lambda hidden: (hidden * 2, None))
    assert torch.equal(m.compute_logits(h), h * 2)


def test_drafting_precision_is_bf16_or_fp8_only():
    assert gm.drafting_precision(None) == gm.drafting_precision("") == "bf16"
    assert gm.drafting_precision("fp8") == "fp8"
    for other in ("modelopt_fp4", "awq", "fp8_e5m2"):
        with pytest.raises(ValueError, match="drafting precision"):
            gm.drafting_precision(other)


# The V2 speculator.


def test_v1_model_runner_refuses_the_head(monkeypatch, head_path, target_config):
    monkeypatch.setattr(vllm_config_module, "HAS_TRITON", False)
    with pytest.raises(ValueError, match="V1 does not support: the GrugMoE MTP head"):
        VllmConfig(
            model_config=target_config,
            speculative_config=speculative_config(head_path, target_config),
            device_config=DeviceConfig(device="cpu"),
        )


def test_target_layer_checks(cpu_head):
    def target(sliding_window=2048, num_kv_heads=HK, rope=None, kv="auto"):
        attn = SimpleNamespace(
            sliding_window=sliding_window, num_kv_heads=num_kv_heads, kv_cache_dtype=kv
        )
        return SimpleNamespace(attn=attn, rotary_emb=rope or cpu_head.model.rotary_emb)

    m = cpu_head.model
    m.attn.kv_cache_dtype = "auto"
    check = dict(sliding_window=2048, num_kv_heads=HK, max_model_len=4096)
    layer = "model.layers.46.self_attn.attn"
    sp.check_target_layer(m, target(), layer, **check)
    for bad, match in [
        (dict(sliding_window=4096), "sliding-window"),
        (dict(num_kv_heads=4), "KV heads"),
        (dict(rope=nn.Identity()), "RoPE"),
        (dict(kv="fp8"), "cache dtype"),
    ]:
        with pytest.raises(ValueError, match=match):
            sp.check_target_layer(m, target(**bad), layer, **check)
    with pytest.raises(ValueError, match="max_model_len"):
        sp.check_target_layer(m, target(), layer, **(check | {"max_model_len": 8192}))


class _ScaledAttention(nn.Module):
    """vLLM Attention's scale state, with a chosen cache dtype and impl."""

    def __init__(self, name, cache_dtype, impl=None, query_quant=None):
        super().__init__()
        self.layer_name = name
        self.kv_cache_dtype = cache_dtype
        self.impl = impl if impl is not None else SimpleNamespace()
        self.query_quant = query_quant
        attention.set_default_quant_scales(self, register_buffer=True)


def _flashinfer_impl(quant_query: bool):
    impl = object.__new__(FlashInferImpl)
    impl.supports_quant_query_input = quant_query
    return impl


def _scaled_target(cache_dtype: str) -> _ScaledAttention:
    target = _ScaledAttention("model.layers.46.self_attn.attn", cache_dtype)
    for kind, value in {"q": 2.0, "k": 0.5, "v": 0.25}.items():
        getattr(target, f"_{kind}_scale").fill_(value)
        setattr(target, f"_{kind}_scale_float", value)
    return target


@pytest.mark.parametrize(
    ("kv", "query_quant", "want"),
    [
        ("fp8", object(), (0.5, 0.25, 0.0625)),
        ("fp8", None, (0.5, 0.25, 1.0)),
        ("auto", None, (1.0, 1.0, 1.0)),
    ],
)
def test_the_head_reads_the_cache_with_its_scales(kv, query_quant, want):
    draft = _ScaledAttention("grugmoe_mtp.layers.48.attn", kv, query_quant=query_quant)
    sp.copy_kv_scales(draft, _scaled_target(kv), 0.0625)
    floats = (draft._k_scale_float, draft._v_scale_float, draft._q_scale_float)
    tensors = (draft._k_scale.item(), draft._v_scale.item(), draft._q_scale.item())
    assert floats == tensors == want
    assert (draft._k_scale_cpu.item(), draft._v_scale_cpu.item()) == want[:2]


def test_the_head_refuses_scales_flashinfer_would_apply_twice():
    draft = _ScaledAttention(
        "grugmoe_mtp.layers.48.attn", "fp8", impl=_flashinfer_impl(False)
    )
    with pytest.raises(ValueError, match="BF16 queries"):
        sp.copy_kv_scales(draft, _scaled_target("fp8"), 0.0625)
