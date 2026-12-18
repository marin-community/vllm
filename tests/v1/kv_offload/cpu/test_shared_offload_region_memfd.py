# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The memfd-backed CPU KV tier (``CacheConfig.kv_offloading_memory``)."""

import io
import mmap
import os
import sys
import uuid
from types import SimpleNamespace

import pytest

from vllm.config import CacheConfig
from vllm.v1.kv_offload.cpu import memfd_region
from vllm.v1.kv_offload.cpu import shared_offload_region as region_module
from vllm.v1.kv_offload.cpu import spec as spec_module
from vllm.v1.kv_offload.cpu.memfd_region import (
    cgroup_memory_headroom,
    check_memfd_free_space,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

PAGE_SIZE = mmap.PAGESIZE
GIB = 1 << 30

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="memfd_create is Linux-only"
)


def make_region(engine_id, use_memfd, barrier=None, num_chunks=4):
    return SharedOffloadRegion(
        engine_id=engine_id,
        num_chunks=num_chunks,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        barrier=barrier,
        use_memfd=use_memfd,
    )


def test_memory_defaults_to_shm_and_stays_out_of_the_compile_hash():
    assert CacheConfig().kv_offloading_memory == "shm"
    shm = CacheConfig(kv_offloading_size=1.0)
    memfd = CacheConfig(kv_offloading_size=1.0, kv_offloading_memory="memfd")
    assert memfd.compute_hash() == shm.compute_hash()


def test_memfd_requires_the_native_cpu_tier():
    with pytest.raises(ValueError, match="kv_offloading_size"):
        CacheConfig(kv_offloading_memory="memfd")


def test_memfd_region_has_no_shm_file():
    def barrier():
        assert not os.path.exists(region_path)
        barriers.append(True)

    barriers = []
    engine_id = f"test-memfd-{uuid.uuid4().hex}"
    region_path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    region = make_region(engine_id, use_memfd=True, barrier=barrier)
    try:
        assert barriers == [True]
        assert not os.path.exists(region.mmap_path)
        assert os.readlink(f"/proc/self/fd/{region.fd}").startswith("/memfd:")
        view = region.create_next_worker_view(PAGE_SIZE)
        view[:, :] = 7
        assert region.base_tensor.sum().item() == 7 * 4 * PAGE_SIZE
        del view
    finally:
        region.cleanup()
    assert region.fd is None and not os.path.exists(region_path)


def test_default_region_is_a_shm_file():
    engine_id = f"test-memfd-off-{uuid.uuid4().hex}"
    region = make_region(engine_id, use_memfd=False)
    try:
        assert os.path.exists(region.mmap_path)
        assert os.readlink(f"/proc/self/fd/{region.fd}") == region.mmap_path
    finally:
        region.cleanup()
    assert not os.path.exists(region.mmap_path)


def test_memfd_region_checks_memory_not_dev_shm(monkeypatch):
    def no_shm_check(required_bytes):
        raise AssertionError("the memfd tier is not bounded by /dev/shm")

    monkeypatch.setattr(region_module, "check_shm_free_space", no_shm_check)
    monkeypatch.setattr(memfd_region, "cgroup_memory_headroom", lambda: 0)
    engine_id = f"test-memfd-full-{uuid.uuid4().hex}"
    with pytest.raises(RuntimeError, match="cgroup headroom"):
        make_region(engine_id, use_memfd=True)


def fake_proc_files(monkeypatch, files):
    real_open = open

    def fake_open(path, *args, **kwargs):
        if path in files:
            return io.StringIO(files[path])
        if path.startswith(("/proc/", "/sys/fs/cgroup")):
            raise FileNotFoundError(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(memfd_region, "open", fake_open, raising=False)


CGROUP = "/sys/fs/cgroup/job"
MEMINFO = {"/proc/meminfo": f"MemTotal: 1 kB\nMemAvailable: {100 * GIB // 1024} kB\n"}


def test_memfd_free_space_is_the_smaller_of_memavailable_and_cgroup(monkeypatch):
    fake_proc_files(
        monkeypatch,
        {
            **MEMINFO,
            "/proc/self/cgroup": "0::/job\n",
            f"{CGROUP}/memory.max": f"{80 * GIB}\n",
            f"{CGROUP}/memory.current": f"{50 * GIB}\n",
            # 10 GiB of page cache is reclaimable, pinned shmem is not.
            f"{CGROUP}/memory.stat": f"file {14 * GIB}\nshmem {4 * GIB}\n",
        },
    )
    assert cgroup_memory_headroom() == 40 * GIB
    check_memfd_free_space(40 * GIB)
    with pytest.raises(RuntimeError, match="40.0 GiB available"):
        check_memfd_free_space(40 * GIB + 1)


@pytest.mark.parametrize(
    "files",
    [
        # cgroup v1: no unified hierarchy entry.
        {"/proc/self/cgroup": "4:memory:/job\n"},
        # Unlimited cgroup.
        {"/proc/self/cgroup": "0::/job\n", f"{CGROUP}/memory.max": "max\n"},
    ],
)
def test_memfd_free_space_falls_back_to_memavailable(monkeypatch, files):
    fake_proc_files(monkeypatch, {**MEMINFO, **files})
    assert cgroup_memory_headroom() is None
    check_memfd_free_space(100 * GIB)
    with pytest.raises(RuntimeError, match="100.0 GiB available"):
        check_memfd_free_space(100 * GIB + 1)


def fake_cpu_spec(world_size, use_memfd):
    return SimpleNamespace(
        _uses_shared_region=lambda: True,
        num_chunks=4,
        replicated_layout=False,
        config=SimpleNamespace(
            parallel=SimpleNamespace(world_size=world_size),
            cache=SimpleNamespace(use_memfd=use_memfd),
            engine_id="e",
        ),
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size_per_worker=PAGE_SIZE,
    )


@pytest.mark.parametrize("use_memfd", [False, True])
def test_cpu_spec_passes_the_memory_to_its_region(monkeypatch, use_memfd):
    regions = []

    class Recorder:
        def __init__(self, **kwargs):
            regions.append(kwargs)
            raise StopIteration  # stop before building the worker

    monkeypatch.setattr(spec_module, "SharedOffloadRegion", Recorder)
    monkeypatch.setattr(
        spec_module.torch.accelerator, "current_device_index", lambda: 0
    )
    with pytest.raises(StopIteration):
        CPUOffloadingSpec.create_worker(fake_cpu_spec(1, use_memfd), None)
    assert regions[0]["use_memfd"] is use_memfd


def test_memfd_refuses_engines_with_several_workers():
    """Each worker would map its own private region."""
    with pytest.raises(ValueError, match="one worker"):
        CPUOffloadingSpec.create_worker(fake_cpu_spec(2, use_memfd=True), None)


def test_memfd_refuses_the_tiering_spec():
    """The tiering scheduler and workers open the region separately."""
    config = SimpleNamespace(cache=SimpleNamespace(use_memfd=True))
    with pytest.raises(ValueError, match="CPU offloading spec only"):
        TieringOffloadingSpec(config=config)
