# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import tempfile
import types

import pytest

from tests.models.grugmoe.cpu_model import ExpertsStub, GQAStub
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models import grugmoe as gm


@pytest.fixture
def cpu_model_parallel():
    """A single-rank gloo group under a CPU vLLM config, enough to build
    GrugMoE projection modules without a GPU platform."""
    fd, path = tempfile.mkstemp()
    os.close(fd)
    try:
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with set_current_vllm_config(config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{path}",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(1, 1)
            yield config
        destroy_model_parallel()
        destroy_distributed_environment()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


@pytest.fixture
def stub_kernels(monkeypatch, cpu_model_parallel):
    """GrugMoE layers with a GQA stand-in for Attention and a stub for the
    routed experts. The platform reports TPU, which makes the stock MLP
    forward call the experts as on GPU, and CUDA-alike for the fused paths."""
    monkeypatch.setattr(gm, "Attention", GQAStub)
    monkeypatch.setattr(gm, "FusedMoEFactory", ExpertsStub)
    monkeypatch.setattr(
        gm,
        "current_platform",
        types.SimpleNamespace(is_tpu=lambda: True, is_cuda_alike=lambda: True),
    )
