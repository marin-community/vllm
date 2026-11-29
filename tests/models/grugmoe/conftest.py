# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import tempfile

import pytest

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)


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
