# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused MTP head with the grugmoe kv_scales option: the head reads the
target layer's cache with that layer's calibrated K/V scales, and the option
itself never asks for an entry for the head's own attention layer."""

import types

import torch
from torch import nn

from tests.models.grugmoe.cpu_model import GQAStub, mochi_like_config
from vllm.model_executor.layers.attention import attention
from vllm.model_executor.models import grugmoe as gm
from vllm.model_executor.models.grugmoe_mtp import attn_layer_name
from vllm.model_executor.models.grugmoe_serving import QKVScales
from vllm.v1.worker.gpu.spec_decode.grugmoe_mtp.speculator import copy_kv_scales

TARGET_LAYER = "model.layers.46.self_attn"
HEAD_LAYER = attn_layer_name("grugmoe_mtp")
HEAD_Q_SCALE = 0.0625


class _FP8Attention(GQAStub):
    """Attention scale state over an E4M3 cache with FP8 query input."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kv_cache_dtype = "fp8"
        self.impl = types.SimpleNamespace()
        self.query_quant = object()
        attention.set_default_quant_scales(self, register_buffer=True)


class _Target(nn.Module):
    apply_kv_scales = gm.GrugMoeForCausalLM.apply_kv_scales

    def __init__(self, cfg):
        super().__init__()
        self.layer = gm.GrugMoeAttention(
            cfg, None, torch.float32, None, True, 1.0, False, prefix=TARGET_LAYER
        )


def test_the_head_reads_the_calibrated_target_cache(monkeypatch, stub_kernels):
    monkeypatch.setattr(gm, "Attention", _FP8Attention)
    target = _Target(mochi_like_config(sconv=False))
    head_attn = _FP8Attention(8, 8, 8**-0.5, num_kv_heads=4, prefix=HEAD_LAYER)
    # The calibration names target layers only.
    calibrated = QKVScales(q=2.0**-3, k=2.0**-5, v=2.0**-7)
    target.apply_kv_scales({f"{TARGET_LAYER}.attn": calibrated})
    target_attn = target.layer.attn
    assert (target_attn._k_scale_float, target_attn._v_scale_float) == (2**-5, 2**-7)
    assert head_attn._k_scale.item() == 1.0

    copy_kv_scales(head_attn, target_attn, HEAD_Q_SCALE)
    assert (head_attn._k_scale.item(), head_attn._v_scale.item()) == (2**-5, 2**-7)
    assert (head_attn._k_scale_cpu.item(), head_attn._v_scale_cpu.item()) == (
        2**-5,
        2**-7,
    )
    # The head's query is its own, not the target layer's.
    assert head_attn._q_scale_float == head_attn._q_scale.item() == HEAD_Q_SCALE
