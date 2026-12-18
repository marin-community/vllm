# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""memfd backing for the CPU KV offload region
(``CacheConfig.kv_offloading_memory="memfd"``).

The default region is a file in /dev/shm, a tmpfs whose size is set
independently of the memory the process may use; container and batch-job
wrappers commonly mount it at half the job's RAM. A ``memfd_create(2)`` file is
the same shared memory, charged to the process's memory cgroup and pinned the
same way, but not bounded by the mount. It has no name, so no other process can
open it: it backs only a region that one worker creates and maps.
"""

import ctypes
import os

_MFD_CLOEXEC = 1
_GIB = 1 << 30


def memfd_create(name: str) -> int:
    """memfd_create(2) through libc: Python builds linked against an old glibc
    lack ``os.memfd_create``."""
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(name.encode(), _MFD_CLOEXEC)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"memfd_create failed: {os.strerror(err)}")
    return fd


def cgroup_memory_headroom() -> int | None:
    """What this process's cgroup (v2) can still take: memory.max minus
    memory.current, plus its reclaimable page cache (file minus shmem: clean
    file pages count in memory.current until they are dropped, while pinned
    shared memory does not shrink). None when unlimited, without a unified (v2)
    hierarchy entry, or when the cgroup exposes no memory controller (e.g.
    cgroup v1), where MemAvailable is the only bound. Only the process's own
    cgroup is read, not its ancestors."""
    with open("/proc/self/cgroup") as f:
        rel = next(
            (line.split(":", 2)[2].strip() for line in f if line.startswith("0::")),
            None,
        )
    if rel is None:
        return None
    base = "/sys/fs/cgroup" + rel
    try:
        with open(base + "/memory.max") as f:
            limit = f.read().strip()
    except FileNotFoundError:
        return None
    if limit == "max":
        return None
    with open(base + "/memory.current") as f:
        current = int(f.read())
    with open(base + "/memory.stat") as f:
        stat = {k: int(v) for k, v in (line.split() for line in f)}
    return int(limit) - current + max(0, stat.get("file", 0) - stat.get("shmem", 0))


def check_memfd_free_space(required_bytes: int) -> None:
    """Raise if a ``required_bytes`` memfd region does not fit the smaller of
    MemAvailable and the process's cgroup headroom."""
    with open("/proc/meminfo") as f:
        available = next(
            int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable")
        )
    headroom = cgroup_memory_headroom()
    if headroom is not None:
        available = min(available, headroom)
    if required_bytes > available:
        raise RuntimeError(
            f"The CPU KV tier needs {required_bytes / _GIB:.1f} GiB of memory, "
            f"{available / _GIB:.1f} GiB available (MemAvailable and the cgroup "
            "headroom)."
        )
