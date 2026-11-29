# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session-affine routing in the internal DP load balancer (CPU only)."""

from collections import Counter
from types import SimpleNamespace
from typing import Any, cast

import pytest

from vllm.config import ParallelConfig
from vllm.v1.engine.core_client import DPLBAsyncMPClient
from vllm.v1.engine.dp_session_affinity import SessionEngines


def _client(
    affinity: bool, num_engines: int = 4, max_sessions: int = 65536
) -> DPLBAsyncMPClient:
    client = object.__new__(DPLBAsyncMPClient)
    client.client_count = 1
    client.reqs_in_flight = {}
    client.engine_inflight = Counter()
    client.session_engines = SessionEngines(max_sessions) if affinity else None
    client.core_engines = [bytes([i, 0]) for i in range(num_engines)]
    client.lb_engines = [[0, 0, 0.0] for _ in range(num_engines)]
    client.eng_start_index = 0
    return client


_counter = 0


def _route(
    client: DPLBAsyncMPClient,
    session_id: str | None,
    data_parallel_rank: int | None = None,
) -> int:
    global _counter
    _counter += 1
    request = SimpleNamespace(
        request_id=f"req-{_counter}",
        data_parallel_rank=data_parallel_rank,
        pooling_params=None,
        session_id=session_id,
    )
    engine = client.get_core_engine_for_request(cast(Any, request))
    return client.core_engines.index(engine)


def _set_load(client: DPLBAsyncMPClient, running: list[int]) -> None:
    client.lb_engines = [[0, r, 0.0] for r in running]
    client.engine_inflight = Counter()


def _sessions(client: DPLBAsyncMPClient) -> dict[str, int]:
    assert client.session_engines is not None
    return dict(client.session_engines._engines)


def test_affinity_defaults_off_and_stays_out_of_the_hash():
    assert not ParallelConfig().data_parallel_session_affinity
    affine = ParallelConfig(data_parallel_session_affinity=True)
    assert affine.compute_hash() == ParallelConfig().compute_hash()


def test_off_routes_each_turn_by_load():
    client = _client(affinity=False)
    _set_load(client, [0, 5, 5, 5])
    assert _route(client, "agent-a") == 0
    _set_load(client, [5, 5, 0, 5])
    assert _route(client, "agent-a") == 2


def test_new_session_least_loaded_then_sticky():
    client = _client(affinity=True)
    _set_load(client, [3, 1, 2, 4])
    assert _route(client, "agent-a") == 1
    # Rank 1 is now the busiest; the session stays there.
    _set_load(client, [0, 9, 0, 0])
    assert [_route(client, "agent-a") for _ in range(3)] == [1, 1, 1]
    # A new session still goes to the least-loaded rank.
    _set_load(client, [2, 9, 0, 3])
    assert _route(client, "agent-b") == 2
    assert _sessions(client) == {"agent-a": 1, "agent-b": 2}


def test_requests_without_session_are_not_remembered():
    client = _client(affinity=True)
    _route(client, None)
    assert _sessions(client) == {}


def test_explicit_rank_wins_and_keeps_mapping():
    client = _client(affinity=True)
    _set_load(client, [0, 1, 1, 1])
    assert _route(client, "agent-a") == 0
    assert _route(client, "agent-a", data_parallel_rank=3) == 3
    assert _route(client, "agent-a") == 0


def test_lru_bound():
    client = _client(affinity=True, max_sessions=2)
    _set_load(client, [0, 1, 1, 1])
    _route(client, "a")
    _set_load(client, [1, 0, 1, 1])
    _route(client, "b")
    _route(client, "a")  # refresh "a"; "b" is now least recently used
    _set_load(client, [1, 1, 0, 1])
    _route(client, "c")
    assert list(_sessions(client)) == ["a", "c"]
    assert _sessions(client) == {"a": 0, "c": 2}


def test_session_on_removed_engine_is_rerouted():
    client = _client(affinity=True)
    _set_load(client, [1, 1, 1, 0])
    assert _route(client, "agent-a") == 3
    # Elastic EP scale-down to two engines.
    client.core_engines = client.core_engines[:2]
    client.lb_engines = [[0, 2, 0.0], [0, 0, 0.0]]
    assert _route(client, "agent-a") == 1
    assert _sessions(client) == {"agent-a": 1}


@pytest.mark.parametrize("affinity", [False, True])
def test_inflight_accounting_unchanged(affinity: bool):
    client = _client(affinity=affinity)
    _route(client, "agent-a")
    _route(client, "agent-a")
    assert sum(client.engine_inflight.values()) == 2
    assert len(client.reqs_in_flight) == 2
