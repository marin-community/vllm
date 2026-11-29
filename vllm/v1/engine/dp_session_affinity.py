# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session-affine routing for the internal DP load balancer
(``ParallelConfig.data_parallel_session_affinity``)."""

from collections import OrderedDict

# Sessions remembered per front-end process.
DP_SESSION_AFFINITY_MAX_SESSIONS = 65536


class SessionEngines:
    """Session id -> engine index of the session's first request, a bounded
    LRU map."""

    def __init__(self, max_sessions: int = DP_SESSION_AFFINITY_MAX_SESSIONS):
        self.max_sessions = max_sessions
        self._engines: OrderedDict[str, int] = OrderedDict()

    def engine_index(self, session_id: str | None, num_engines: int) -> int | None:
        """The engine the session was first routed to, or None for a request
        without a session, a new session, or one whose engine is gone after an
        elastic EP scale-down."""
        if session_id is None:
            return None
        eng_index = self._engines.get(session_id)
        if eng_index is None or eng_index >= num_engines:
            return None
        self._engines.move_to_end(session_id)
        return eng_index

    def remember(self, session_id: str | None, eng_index: int) -> None:
        if session_id is None:
            return
        self._engines[session_id] = eng_index
        self._engines.move_to_end(session_id)
        if len(self._engines) > self.max_sessions:
            self._engines.popitem(last=False)
