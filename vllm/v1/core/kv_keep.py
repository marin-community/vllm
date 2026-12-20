# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in KV cache retention for multi-turn traffic.

An agent's next turn resends its previous prompt, and its previous reply when
the client resends the reply as the same token ids, so the blocks worth keeping
are the ones a hit at the previous prompt end or reply end needs. Stock vLLM
frees some of them while the request still decodes, and a freed block keeps its
hash only until the free queue cycles past it, which under load is much shorter
than a long reply's decode.

- ``CacheConfig.keep_sliding_window_prompt_end``: a sliding-window layer frees
  blocks as soon as they leave the window. Keep the blocks of the window that
  ends at the prompt end (one block of slack on each side) until the request
  finishes; they are then freed, hashed, with the rest of the request.
- ``CacheConfig.mamba_keep_prompt_end``: Mamba "align" mode keeps one running
  state per request and frees every earlier state block as decode advances.
  Hold the hashed states in the last ``MAMBA_KEEP_SLACK`` tokens of the prompt
  (at least the prompt's last full block) until the request finishes. Only the
  entries near the prompt end are scanned, so the cost per scheduled request
  and step does not grow with the context.
- ``CacheConfig.keep_reply_end``: Mamba states and sliding-window tails are
  hashed only at the prompt end, so the next turn recomputes the whole reply.
  Keep one extra position per request, hashed once when the request's blocks
  are freed (finish, abort or preemption): B, the last multiple of the
  cache-hit alignment strictly below the last committed token. Nothing is
  hashed during decode.

  - Mamba "align" mode: when decode crosses a block boundary, the state after
    that many tokens is copied into the boundary's block, and the stock code
    frees that block one step later. The latest aligned boundary's block past
    the prompt end is held (one block per decoding request) until the next
    boundary is reached.
  - Sliding window: in decode, blocks are freed ``SWA_DELAY_ALIGNMENTS``
    alignments later than stock, so the window ending at B is still allocated
    when the request is freed.
  - At free time (:meth:`KVCacheKeep.before_free`), the Mamba block at B and the
    sliding-window tail ending at B (``reachable_block_mask`` with B as the
    only boundary) are hashed. The free then returns them to the pool, hashed,
    and they are evicted under the usual LRU policy.
  - Full attention: blocks are hashed as they fill, up to the tokens known at
    the last allocation. When the final step's accepted drafts cross a block
    boundary, the last written blocks below B are not hashed yet; they are
    hashed here too (at most ``FULL_LAG_ALIGNMENTS`` alignments of them).

  These blocks are hashed with ``BlockPool.cache_full_blocks`` directly, so no
  CPU-tier offload is queued for them.

Every keep changes which blocks are reused, not the computation: it is exact.
When ``KVCacheManager`` enables one, the coordinator's ``remove_skipped_blocks``
defers to :class:`KVCacheKeep`, which frees like the stock managers except for
the kept blocks, and ``KVCacheManager`` calls :meth:`KVCacheKeep.before_free`
before it frees a request's blocks.
"""

import math
import time
from collections import Counter
from collections.abc import Sequence

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.request import Request

logger = init_logger(__name__)

# The Mamba keep holds the hashed states in the last MAMBA_KEEP_SLACK tokens of
# the prompt; it looks for them in MAMBA_KEEP_WINDOW blocks on each side of the
# prompt end's block index (speculative and checkpoint slots shift the index).
MAMBA_KEEP_SLACK = 128
MAMBA_KEEP_WINDOW = 16
# With the reply-end keep, sliding-window blocks are freed this many alignments
# later than stock in decode, so the window ending at the reply-end boundary is
# intact at free time.
SWA_DELAY_ALIGNMENTS = 2
# Unhashed full-attention blocks below the reply-end boundary hashed at free
# time, at most this many alignments of them.
FULL_LAG_ALIGNMENTS = 2
# Seconds between two debug logs of the reply-end keep's counters.
STATS_INTERVAL = 30.0


def swa_kept_block_range(
    num_prompt_tokens: int, sliding_window: int, block_size: int
) -> tuple[int, int]:
    """Block indices ``[lo, hi)`` kept until the request finishes: the window
    that ends at the prompt end, with one block of slack on each side."""
    lo = max(0, (num_prompt_tokens - sliding_window) // block_size - 1)
    return lo, cdiv(num_prompt_tokens, block_size) + 1


def mamba_kept_block_range(
    num_prompt_tokens: int, block_size: int, slack: int = MAMBA_KEEP_SLACK
) -> tuple[int, int]:
    """Block indices ``[lo, hi)`` of the "align" mode states held until the
    request finishes: the boundary states in the last ``slack`` tokens of the
    prompt, and at least the prompt's last full block (block i holds the state
    after ``(i + 1) * block_size`` tokens)."""
    hi = num_prompt_tokens // block_size
    return max(0, hi - max(1, slack // block_size)), hi


def reply_boundary(num_committed: int, num_prompt_tokens: int, align: int) -> int:
    """The reply-end hit position kept for a request with ``num_committed``
    committed tokens: the last multiple of ``align`` strictly below
    ``num_committed`` (its state block must not be the running one that an
    in-flight step may still advance), or 0 when that position is not past the
    prompt end."""
    if num_committed <= 1 or align <= 0:
        return 0
    boundary = (num_committed - 1) // align * align
    return boundary if boundary > num_prompt_tokens else 0


def reply_keep_alignment(managers: Sequence[SingleTypeKVCacheManager]) -> int:
    """Reply-end positions are multiples of the cache-hit alignment and of every
    group's block size, so the Mamba block ``B // block_size - 1`` holds exactly
    the state after B tokens."""
    align = 1
    for manager in managers:
        align = math.lcm(
            align,
            manager.cache_hit_alignment_tokens or manager.block_size,
            manager.block_size,
        )
    return align


class KVCacheKeep:
    """Frees a request's skipped blocks, except for those the keeps retain, and
    hashes the reply-end hit position before a request's blocks are freed.

    The reply-end keep counts, per engine, what it did at each free and logs
    the counters at debug level every ``STATS_INTERVAL`` seconds:

    - freed: requests with blocks at free time;
    - kept: reply ends hashed at a finish or abort;
    - kept_preempted: at a preemption (the resumed request hits its own reply);
    - full_lag: of the keeps, those that also hashed the last full-attention
      blocks below the boundary;
    - short: the reply did not reach an aligned position past the prompt end;
    - no_state: the Mamba state after the boundary was not intact;
    - no_window: the sliding window or the full-attention blocks below the
      boundary were not intact;
    - unsupported: a Mamba group not in "align" mode.

    Nothing is hashed in any of the cases after full_lag.
    """

    def __init__(
        self,
        managers: Sequence[SingleTypeKVCacheManager],
        *,
        sliding_window_prompt_end: bool,
        mamba_prompt_end: bool,
        reply_end: bool,
    ) -> None:
        self.managers = managers
        self.sliding_window_prompt_end = sliding_window_prompt_end
        self.mamba_prompt_end = mamba_prompt_end
        # The reply-end alignment, None when the reply-end keep is off.
        self.reply_alignment = reply_keep_alignment(managers) if reply_end else None
        # Per Mamba group and decoding request, (index, block) of the state at
        # the latest aligned boundary past the prompt end.
        self.reply_end_holds: dict[int, dict[str, tuple[int, KVCacheBlock]]] = {
            m.kv_cache_group_id: {} for m in managers if isinstance(m, MambaManager)
        }
        self.reply_stats: Counter[str] = Counter()
        self._last_report = time.monotonic()

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None,
    ) -> None:
        for manager in self.managers:
            if isinstance(manager, SlidingWindowManager):
                self._remove_skipped_window(
                    manager, request_id, processed_computed_tokens, num_prompt_tokens
                )
            elif isinstance(manager, MambaManager):
                self._remove_skipped_states(
                    manager, request_id, processed_computed_tokens, num_prompt_tokens
                )
            else:
                manager.remove_skipped_blocks(
                    request_id, processed_computed_tokens, num_prompt_tokens
                )

    def before_free(self, request: Request) -> None:
        """Hash the request's reply-end hit position before its blocks are
        freed, and drop its Mamba holds."""
        if self.reply_alignment is None:
            return
        self._keep_reply_end(request)
        for holds in self.reply_end_holds.values():
            holds.pop(request.request_id, None)
        now = time.monotonic()
        if now - self._last_report > STATS_INTERVAL:
            self._last_report = now
            logger.debug("Reply-end keep counters: %s", dict(self.reply_stats))

    def _remove_skipped_window(
        self,
        manager: SlidingWindowManager,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None,
    ) -> None:
        num_tokens = processed_computed_tokens
        if (
            self.reply_alignment is not None
            and num_prompt_tokens
            and num_tokens > num_prompt_tokens
        ):
            # In decode, free the window later than stock, so the window ending
            # at the reply-end boundary is still allocated when the request is
            # freed.
            num_tokens = max(
                num_prompt_tokens,
                num_tokens - SWA_DELAY_ALIGNMENTS * self.reply_alignment,
            )
        if self.sliding_window_prompt_end and num_prompt_tokens:
            _remove_skipped_outside_prompt_window(
                manager, request_id, num_tokens, num_prompt_tokens
            )
        else:
            manager.remove_skipped_blocks(request_id, num_tokens, num_prompt_tokens)

    def _remove_skipped_states(
        self,
        manager: MambaManager,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None,
    ) -> None:
        """``MambaManager.remove_skipped_blocks`` without freeing the held
        states."""
        blocks = manager.req_to_blocks.get(request_id)
        align_mode = manager.mamba_cache_mode == "align"
        keep_prompt_end = self.mamba_prompt_end and align_mode
        keep_reply_end = self.reply_alignment is not None and align_mode
        if not ((keep_prompt_end or keep_reply_end) and num_prompt_tokens and blocks):
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
            return
        held = (
            _prompt_end_states(manager, blocks, num_prompt_tokens)
            if keep_prompt_end
            else {}
        )
        reply_end = (
            self._reply_end_state(
                manager, blocks, processed_computed_tokens, num_prompt_tokens
            )
            if keep_reply_end
            else None
        )
        if reply_end is not None:
            held[reply_end[0]] = reply_end[1]
        # Hide the held states from the stock pass, which skips null entries.
        for i in held:
            blocks[i] = manager._null_block
        try:
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
        finally:
            for i, block in held.items():
                blocks[i] = block
        if reply_end is None:
            return
        holds = self.reply_end_holds[manager.kv_cache_group_id]
        previous = holds.get(request_id)
        holds[request_id] = reply_end
        if previous is not None and previous[0] != reply_end[0]:
            # Release the previous boundary's state: the stock pass above already
            # retired its index range.
            i, block = previous
            if i < len(blocks) and blocks[i] is block:
                blocks[i] = manager._null_block
                manager.block_pool.free_blocks([block])

    def _reply_end_state(
        self,
        manager: MambaManager,
        blocks: list[KVCacheBlock],
        processed_computed_tokens: int,
        num_prompt_tokens: int,
    ) -> tuple[int, KVCacheBlock] | None:
        """The unhashed state at the latest reply-end boundary, if allocated.
        Hashed states are left to the prompt-end keep."""
        assert self.reply_alignment is not None
        boundary = reply_boundary(
            processed_computed_tokens, num_prompt_tokens, self.reply_alignment
        )
        idx = boundary // manager.block_size - 1
        if (
            not boundary
            or idx >= len(blocks)
            or blocks[idx].is_null
            or blocks[idx].block_hash is not None
        ):
            return None
        return idx, blocks[idx]

    def _keep_reply_end(self, request: Request) -> None:
        """Hash the Mamba state, the sliding-window tail and the lagging
        full-attention blocks at the request's reply-end boundary."""
        assert self.reply_alignment is not None
        align = self.reply_alignment
        rid = request.request_id
        if not any(rid in m.req_to_blocks for m in self.managers):
            return
        self.reply_stats["freed"] += 1
        b = reply_boundary(
            _num_committed_tokens(request), request.num_prompt_tokens, align
        )
        if not b:
            self.reply_stats["short"] += 1
            return
        plan: list[tuple[SingleTypeKVCacheManager, int]] = []  # (manager, index)
        lag = False
        for manager in self.managers:
            blocks = manager.req_to_blocks.get(rid) or []
            if isinstance(manager, MambaManager):
                if manager.mamba_cache_mode != "align":
                    self.reply_stats["unsupported"] += 1
                    return
                idx = b // manager.block_size - 1
                block = blocks[idx] if idx < len(blocks) else None
                held = self.reply_end_holds[manager.kv_cache_group_id].get(rid)
                # Only a block known to hold the exact state after b tokens: the
                # held boundary block, or the previous running block that the
                # stock code frees on the next pass (last_state_block_idx).
                if (
                    block is None
                    or block.is_null
                    or not (
                        (held is not None and held[0] == idx and held[1] is block)
                        or manager.last_state_block_idx.get(rid) == idx
                    )
                ):
                    self.reply_stats["no_state"] += 1
                    return
                if block.block_hash is None:
                    plan.append((manager, idx))
            elif isinstance(manager, SlidingWindowManager):
                bs = manager.block_size
                need = manager._contiguous_blocks_for_hit(
                    manager.sliding_window, bs, manager.use_eagle
                )
                end = b // bs
                start = max(0, end - need - 2)
                mask = type(manager).reachable_block_mask(
                    start_block=start,
                    end_block=end,
                    alignment_tokens=align,
                    kv_cache_spec=manager.kv_cache_spec,
                    use_eagle=manager.use_eagle,
                    retention_interval=0,
                    reachable_boundaries=[b],
                    dcp_world_size=manager.dcp_world_size,
                )
                if mask is None or end > len(blocks):
                    self.reply_stats["no_window"] += 1
                    return
                for j, on in enumerate(mask):
                    if not on:
                        continue
                    if blocks[start + j].is_null:
                        self.reply_stats["no_window"] += 1
                        return
                    if blocks[start + j].block_hash is None:
                        plan.append((manager, start + j))
            else:
                # Full attention (and anything else): every block below b is
                # hashed. Blocks are hashed up to the tokens known at the last
                # allocation, so the final step's accepted drafts can leave the
                # last written blocks below b unhashed; their KV is committed
                # (b <= committed).
                bs = manager.block_size
                end = b // bs
                num_hashed_tokens = (
                    len(request.block_hashes) * manager.block_pool.hash_block_size
                )
                if end > len(blocks) or num_hashed_tokens < b:
                    self.reply_stats["no_window"] += 1
                    return
                i = end
                while i > 0 and blocks[i - 1].block_hash is None:
                    i -= 1
                if end - i > FULL_LAG_ALIGNMENTS * align // bs or any(
                    blk.is_null for blk in blocks[i:end]
                ):
                    self.reply_stats["no_window"] += 1
                    return
                lag = lag or i < end
                plan.extend((manager, j) for j in range(i, end))
        for manager, i in plan:
            manager.block_pool.cache_full_blocks(
                request,
                manager.req_to_blocks[rid],
                i,
                i + 1,
                manager.block_size,
                manager.kv_cache_group_id,
                [True],
            )
        self.reply_stats["kept" if request.is_finished() else "kept_preempted"] += 1
        self.reply_stats["full_lag"] += lag


def kv_cache_keep(
    managers: Sequence[SingleTypeKVCacheManager],
    *,
    enable_caching: bool,
    sliding_window_prompt_end: bool,
    mamba_prompt_end: bool,
    reply_end: bool,
) -> KVCacheKeep | None:
    """The retention for these managers, or None when no keep applies."""
    if not (
        enable_caching and (sliding_window_prompt_end or mamba_prompt_end or reply_end)
    ):
        return None
    return KVCacheKeep(
        managers,
        sliding_window_prompt_end=sliding_window_prompt_end,
        mamba_prompt_end=mamba_prompt_end,
        reply_end=reply_end,
    )


def _num_committed_tokens(request: Request) -> int:
    """Tokens whose KV (and Mamba boundary states) are written: the last sampled
    token never ran, and in-flight steps' tokens are not committed."""
    computed = request.num_computed_tokens - request.num_in_flight_tokens
    return min(request.num_tokens - 1, computed)


def _remove_skipped_outside_prompt_window(
    manager: SlidingWindowManager,
    request_id: str,
    processed_computed_tokens: int,
    num_prompt_tokens: int,
) -> None:
    """``SlidingWindowManager.remove_skipped_blocks`` without freeing the
    window that ends at the prompt end."""
    num_skipped_tokens = manager.get_num_skipped_tokens(processed_computed_tokens)
    if num_skipped_tokens <= 0:
        return
    num_skipped_blocks = min(
        num_skipped_tokens // manager.block_size,
        len(manager.req_to_blocks.get(request_id, ())),
    )
    lo, hi = swa_kept_block_range(
        num_prompt_tokens, manager.sliding_window, manager.block_size
    )
    # _remove_blocks_in_range walks backwards and stops at the first null entry,
    # so each side frees down to the previous call's boundary.
    manager._remove_blocks_in_range(request_id, hi, num_skipped_blocks)
    manager._remove_blocks_in_range(request_id, 0, min(lo, num_skipped_blocks))


def _prompt_end_states(
    manager: MambaManager, blocks: list[KVCacheBlock], num_prompt_tokens: int
) -> dict[int, KVCacheBlock]:
    """The hashed prompt-end states the Mamba keep holds, by block index."""
    lo, hi = mamba_kept_block_range(num_prompt_tokens, manager.block_size)
    first = min(num_prompt_tokens - MAMBA_KEEP_SLACK, hi * manager.block_size)
    held: dict[int, KVCacheBlock] = {}
    # Scan only near the prompt end: the whole table would cost O(context) per
    # scheduled request and step.
    for i in range(
        max(0, lo - MAMBA_KEEP_WINDOW), min(len(blocks), hi + MAMBA_KEEP_WINDOW)
    ):
        block = blocks[i]
        if block.is_null or block.block_hash is None:
            continue
        # By the token count its hash covers, else by index.
        tokens = block.block_hash_num_tokens
        if first <= tokens <= num_prompt_tokens if tokens is not None else lo <= i < hi:
            held[i] = block
    return held
