# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in KV cache retention for multi-turn traffic.

An agent's next turn resends its previous prompt, so the blocks worth keeping
are the ones a hit at the previous prompt end needs. Stock vLLM frees some of
them while the request still decodes, and a freed block keeps its hash only
until the free queue cycles past it, which under load is much shorter than a
long reply's decode.

- ``CacheConfig.keep_sliding_window_prompt_end``: a sliding-window layer frees
  blocks as soon as they leave the window. Keep the blocks of the window that
  ends at the prompt end (one block of slack on each side) until the request
  finishes; they are then freed, hashed, with the rest of the request.

Every keep changes which blocks are reused, not the computation: it is exact.
When ``KVCacheManager`` enables one, the coordinator's ``remove_skipped_blocks``
defers to :class:`KVCacheKeep`, which frees like the stock managers except for
the kept blocks.
"""

from collections.abc import Sequence

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)


def swa_kept_block_range(
    num_prompt_tokens: int, sliding_window: int, block_size: int
) -> tuple[int, int]:
    """Block indices ``[lo, hi)`` kept until the request finishes: the window
    that ends at the prompt end, with one block of slack on each side."""
    lo = max(0, (num_prompt_tokens - sliding_window) // block_size - 1)
    return lo, cdiv(num_prompt_tokens, block_size) + 1


class KVCacheKeep:
    """Frees a request's skipped blocks, except for those the keeps retain."""

    def __init__(
        self,
        managers: Sequence[SingleTypeKVCacheManager],
        *,
        sliding_window_prompt_end: bool,
    ) -> None:
        self.managers = managers
        self.sliding_window_prompt_end = sliding_window_prompt_end

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None,
    ) -> None:
        for manager in self.managers:
            if (
                isinstance(manager, SlidingWindowManager)
                and self.sliding_window_prompt_end
                and num_prompt_tokens
            ):
                _remove_skipped_outside_prompt_window(
                    manager, request_id, processed_computed_tokens, num_prompt_tokens
                )
            else:
                manager.remove_skipped_blocks(
                    request_id, processed_computed_tokens, num_prompt_tokens
                )


def kv_cache_keep(
    managers: Sequence[SingleTypeKVCacheManager],
    *,
    enable_caching: bool,
    sliding_window_prompt_end: bool,
) -> KVCacheKeep | None:
    """The retention for these managers, or None when no keep applies."""
    if not (enable_caching and sliding_window_prompt_end):
        return None
    return KVCacheKeep(managers, sliding_window_prompt_end=sliding_window_prompt_end)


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
