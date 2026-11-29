# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache retention for multi-turn traffic on hybrid models.

A real ``KVCacheManager`` with a hybrid model's cache groups (full attention,
a 2048-token sliding window and a Mamba state in "align" mode) runs one agent
turn: prefill in scheduler-aligned chunks, decode, optional churn from other
requests that cycles the free queue, then free. The next turn resends the
previous prompt (and reply) and asks the prefix cache for its hit.
"""

import functools
import random
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_manager as km
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.kv_keep import (
    mamba_kept_block_range,
    reply_boundary,
    swa_kept_block_range,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request, RequestStatus

BLOCK_SIZE = 32
SLIDING_WINDOW = 2048
SWA = {"keep_sliding_window_prompt_end": True}
MAMBA = {"mamba_keep_prompt_end": True}
PROMPT_END = SWA | MAMBA
REPLY = PROMPT_END | {"keep_reply_end": True}


class Sim:
    """One KVCacheManager driven like the scheduler drives it.

    ``groups`` picks the cache groups: f (full attention), s (sliding window),
    m (Mamba "align" with ``align``-token blocks, which also sets the scheduler
    block size). Attention blocks and hashes have ``block_size`` tokens.
    ``step`` is the most tokens a decode step commits (accepted drafts),
    ``spec`` the speculative lookahead. ``keeps`` are the ``KVCacheManager``
    keep arguments.
    """

    def __init__(
        self,
        groups="fsm",
        align=BLOCK_SIZE,
        block_size=BLOCK_SIZE,
        num_blocks=1600,
        spec=0,
        step=1,
        seed=0,
        keeps=None,
    ):
        init_none_hash(sha256)
        attn = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
        specs = {
            "f": FullAttentionSpec(block_size=block_size, **attn),
            "s": SlidingWindowSpec(
                block_size=block_size, sliding_window=SLIDING_WINDOW, **attn
            ),
            "m": MambaSpec(
                block_size=align,
                shapes=((1, 1),),
                dtypes=(torch.float32,),
                mamba_cache_mode="align",
                num_speculative_blocks=spec,
            ),
        }
        config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            prefix_cache_retention_interval=0,
            kv_cache_groups=[KVCacheGroupSpec([g], specs[g]) for g in groups],
        )
        # Align every hit to the scheduler block, as a served hybrid engine
        # without fine-grained partial hash hits does.
        stock = km.get_kv_cache_coordinator
        km.get_kv_cache_coordinator = functools.partial(
            stock, allow_partial_hash_hits=False
        )
        try:
            self.manager = KVCacheManager(
                config,
                max_model_len=262144,
                scheduler_block_size=align,
                hash_block_size=block_size,
                enable_caching=True,
                **(keeps or {}),
            )
        finally:
            km.get_kv_cache_coordinator = stock
        self.scheduler = SimpleNamespace(
            block_size=align,
            cache_config=SimpleNamespace(block_size=align),
            use_eagle_block_drop=False,
            max_num_scheduled_tokens=2048,
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
            mamba_partial_cache_hit=False,
            mamba_fine_grained_prefix_cache=False,
            hash_block_size=block_size,
            mamba_has_prefill_checkpoint_blocks=False,
            mamba_prefill_checkpoint_alignment=None,
        )
        self.rng = random.Random(seed)
        self.hasher = get_request_block_hasher(block_size, sha256)
        self.spec, self.step, self.num_requests = spec, step, 0

    @property
    def managers(self):
        return self.manager.coordinator.single_type_managers

    @property
    def keep(self):
        return self.manager.coordinator.kv_keep

    def manager_of(self, cls):
        (manager,) = [m for m in self.managers if type(m) is cls]
        return manager

    def request(self, tokens, max_tokens=4096):
        params = SamplingParams(max_tokens=max_tokens)
        params.update_from_generation_config({}, eos_token_id=1)
        self.num_requests += 1
        return Request(
            request_id=f"r{self.num_requests}",
            prompt_token_ids=list(tokens),
            mm_features=None,
            sampling_params=params,
            pooling_params=None,
            block_hasher=self.hasher,
        )

    def tokens(self, n):
        return [self.rng.randrange(2, 30000) for _ in range(n)]

    def prefill(self, req):
        blocks, hit, _ = self.manager.get_computed_blocks(req)
        first = True
        while req.num_computed_tokens < req.num_prompt_tokens:
            computed = hit if first else req.num_computed_tokens
            want = min(req.num_prompt_tokens - computed, 2048)
            if first:
                n = Scheduler._mamba_block_aligned_split(
                    self.scheduler, req, want, num_new_local_computed_tokens=hit
                )
                assert self.manager.allocate_slots(req, n, hit, blocks) is not None
                req.num_computed_tokens = hit + n
                first = False
            else:
                n = Scheduler._mamba_block_aligned_split(self.scheduler, req, want)
                assert self.manager.allocate_slots(req, n) is not None
                req.num_computed_tokens += n
        # The last prompt token's forward samples the first output token.
        req.append_output_token_ids(self.rng.randrange(2, 30000))

    def decode(self, req, num_outputs, churn_every=0):
        """Decode until ``num_outputs`` outputs exist. Every ``churn_every``
        steps another 2048-token request is prefilled and freed."""
        steps = 0
        while len(req.output_token_ids) < num_outputs:
            k = min(
                self.rng.randint(1, self.step),
                num_outputs - len(req.output_token_ids),
            )
            assert (
                self.manager.allocate_slots(req, k, num_lookahead_tokens=self.spec)
                is not None
            )
            req.num_computed_tokens += k
            for _ in range(k):
                req.append_output_token_ids(self.rng.randrange(2, 30000))
            steps += 1
            if churn_every and steps % churn_every == 0:
                other = self.request(self.tokens(2048), 1)
                self.prefill(other)
                self.manager.free(other)

    def turn(self, prompt_len=6000, reply=300, churn_every=0, finish=True):
        prompt = self.tokens(prompt_len)
        req = self.request(prompt)
        self.prefill(req)
        self.decode(req, reply, churn_every)
        if finish:
            req.status = RequestStatus.FINISHED_STOPPED
            self.manager.free(req)
        return prompt, list(req.output_token_ids), req

    def hit(self, tokens):
        return self.manager.get_computed_blocks(self.request(tokens, 16))[1]


def live_block_indices(manager, request_id):
    return [i for i, b in enumerate(manager.req_to_blocks[request_id]) if not b.is_null]


def test_keeps_default_off_and_stay_out_of_the_compile_hash():
    config = CacheConfig()
    assert not config.keep_sliding_window_prompt_end
    assert not config.mamba_keep_prompt_end
    assert not config.keep_reply_end
    for field in PROMPT_END:
        keep = CacheConfig(**{field: True})
        assert keep.compute_hash() == config.compute_hash()
    assert CacheConfig(**REPLY).compute_hash() == config.compute_hash()


@pytest.mark.parametrize(
    "fields",
    [
        {"keep_reply_end": True},
        SWA | {"keep_reply_end": True},
        MAMBA | {"keep_reply_end": True},
        REPLY | {"enable_prefix_caching": False},
    ],
)
def test_reply_keep_config_needs_prefix_caching_and_the_prompt_end_keeps(fields):
    with pytest.raises(ValueError, match="keep_reply_end requires"):
        CacheConfig(**fields)


def test_keeps_off_take_the_stock_path():
    assert Sim().keep is None
    # Without prefix caching no keep applies.
    manager = KVCacheManager(
        KVCacheConfig(num_blocks=10, kv_cache_tensors=[], kv_cache_groups=[]),
        max_model_len=1024,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=False,
        **REPLY,
    )
    assert manager.coordinator.kv_keep is None


def test_swa_kept_block_range():
    # The window before token 6000 starts in block 123; one block of slack on
    # each side.
    assert swa_kept_block_range(6000, SLIDING_WINDOW, BLOCK_SIZE) == (122, 189)
    assert swa_kept_block_range(100, SLIDING_WINDOW, BLOCK_SIZE) == (0, 5)


@pytest.mark.parametrize("keeps,expected_hit", [({}, 0), (SWA, 5984)])
def test_swa_keep_next_turn_hits_its_prompt_after_a_long_reply(keeps, expected_hit):
    """A reply longer than the window under churn: without the keep, the
    window at the prompt end was freed during decode and evicted, so the next
    turn recomputes its whole prompt."""
    sim = Sim(groups="fs", num_blocks=1200, keeps=keeps)
    prompt, _, _ = sim.turn(prompt_len=6000, reply=3000, churn_every=40)
    assert sim.hit(prompt + sim.tokens(300)) == expected_hit


def test_swa_keep_holds_only_the_prompt_end_window():
    def decode_blocks(keeps):
        sim = Sim(groups="fs", keeps=keeps)
        pool = sim.manager.block_pool
        free_before = pool.get_num_free_blocks()
        _, _, req = sim.turn(prompt_len=6000, reply=3000, finish=False)
        swa = sim.manager_of(SlidingWindowManager)
        live = live_block_indices(swa, req.request_id)
        sim.manager.free(req)
        assert pool.get_num_free_blocks() == free_before
        return swa, live, req.num_computed_tokens

    swa, stock, num_computed = decode_blocks({})
    # The stock path: every block before the current window is freed.
    first_in_window = swa.get_num_skipped_tokens(num_computed) // BLOCK_SIZE
    assert stock == list(range(first_in_window, stock[-1] + 1))

    _, kept, _ = decode_blocks(SWA)
    lo, hi = swa_kept_block_range(6000, SLIDING_WINDOW, BLOCK_SIZE)
    assert kept == list(range(lo, hi)) + stock


def test_mamba_kept_block_range():
    # States after 5888..5984 tokens; token 6000 is in the middle of block 187.
    assert mamba_kept_block_range(6000, 32) == (183, 187)
    assert mamba_kept_block_range(64, 32) == (0, 2)
    assert mamba_kept_block_range(31, 32) == (0, 0)
    assert mamba_kept_block_range(4096, 64, slack=64) == (63, 64)


@pytest.mark.parametrize("keeps,expected_hit", [(SWA, 0), (PROMPT_END, 5984)])
def test_mamba_keep_next_turn_hits_its_prompt_after_a_long_reply(keeps, expected_hit):
    """Under churn, "align" mode's freed prompt-end state is evicted during a
    long reply; the next turn then finds its prompt in the attention groups
    (the sliding window kept by its own keep) but no Mamba state."""
    sim = Sim(num_blocks=1200, keeps=keeps)
    prompt, _, _ = sim.turn(prompt_len=6000, reply=3000, churn_every=40)
    assert sim.hit(prompt + sim.tokens(300)) == expected_hit


def test_mamba_keep_blocks_longer_than_the_slack_hold_the_last_full_block():
    sim = Sim(align=256, block_size=256, num_blocks=300, keeps=PROMPT_END)
    prompt, _, _ = sim.turn(prompt_len=6100, reply=3000, churn_every=40)
    assert sim.hit(prompt + sim.tokens(300)) == 5888


def test_mamba_keep_holds_only_the_prompt_end_states():
    def decode_blocks(keeps):
        sim = Sim(keeps=keeps)
        pool = sim.manager.block_pool
        free_before = pool.get_num_free_blocks()
        _, _, req = sim.turn(prompt_len=6000, reply=1000, finish=False)
        live = live_block_indices(sim.manager_of(MambaManager), req.request_id)
        sim.manager.free(req)
        assert pool.get_num_free_blocks() == free_before
        return live

    stock = decode_blocks({})
    # The stock path: only the running state is left.
    assert len(stock) == 1
    kept = decode_blocks(MAMBA)
    # Retention interval 0 hashes only the state at the replay boundary (5984
    # tokens, block 186) among the prompt's last states.
    assert kept == [5984 // BLOCK_SIZE - 1] + stock


def last_boundary(num_committed, align):
    return (num_committed - 1) // align * align


def test_reply_boundary():
    assert reply_boundary(6299, 6000, 64) == 6272
    assert reply_boundary(6400, 6000, 64) == 6336
    assert reply_boundary(6010, 6000, 64) == 0  # not past the prompt end
    assert reply_boundary(1, 0, 64) == 0


@pytest.mark.parametrize("align,spec,step", [(32, 0, 1), (64, 0, 1), (64, 3, 4)])
def test_reply_keep_next_turn_hits_the_reply_end(align, spec, step):
    sim = Sim(align=align, spec=spec, step=step, keeps=PROMPT_END)
    prompt, out, _ = sim.turn(reply=300)
    # Off: the reply-end keep stays out of the free path; the prompt end hits.
    assert sim.keep.reply_alignment is None
    assert sim.hit(prompt + out + sim.tokens(500)) == (6000 - 1) // align * align
    assert not sim.keep.reply_stats

    sim = Sim(align=align, spec=spec, step=step, keeps=REPLY)
    prompt, out, req = sim.turn(reply=300)
    assert req.num_computed_tokens == 6000 + 300 - 1
    hit = sim.hit(prompt + out + sim.tokens(500))
    assert hit == last_boundary(req.num_computed_tokens, align) and hit > 6000
    assert sim.keep.reply_stats["kept"] == 1


def test_reply_keep_survives_churn_and_a_reply_past_the_window():
    sim = Sim(align=64, spec=3, step=4, num_blocks=1400, keeps=REPLY)
    prompt, out, req = sim.turn(reply=3000, churn_every=40)
    assert sim.hit(prompt + out + sim.tokens(500)) == last_boundary(
        req.num_computed_tokens, 64
    )
    assert sim.keep.reply_stats["kept"] == 1
    assert sim.keep.reply_stats["no_window"] == 0


def test_reply_keep_leaves_the_prompt_end_intact():
    sim = Sim(align=64, spec=3, step=4, num_blocks=1400, keeps=REPLY)
    prompt, out, req = sim.turn(reply=1500, churn_every=40)
    assert sim.hit(prompt + out + sim.tokens(500)) == last_boundary(
        req.num_computed_tokens, 64
    )
    # A turn that resends only the prompt still hits the prompt end.
    assert sim.hit(prompt + sim.tokens(300)) == (6000 - 1) // 64 * 64


def test_reply_keep_short_reply_keeps_the_prompt_end():
    sim = Sim(align=64, keeps=REPLY)
    prompt, out, _ = sim.turn(reply=10)
    assert sim.hit(prompt + out + sim.tokens(500)) == (6000 - 1) // 64 * 64
    assert sim.keep.reply_stats["short"] == 1
    assert sim.keep.reply_stats["kept"] == 0


def test_reply_keep_reply_ending_on_a_boundary():
    """The committed count is a multiple of the alignment: the running state
    block is not hashed, the boundary below it is."""
    sim = Sim(align=64, keeps=REPLY)
    prompt, out, req = sim.turn(reply=6400 - 6000 + 1)
    assert req.num_computed_tokens == 6400
    assert sim.hit(prompt + out + sim.tokens(500)) == 6336


def test_reply_keep_preempted_request_keeps_its_reply():
    sim = Sim(align=64, spec=3, step=4, keeps=REPLY)
    prompt, out, req = sim.turn(reply=500, finish=False)
    sim.manager.free(req)  # a preemption frees a running request the same way
    assert sim.hit(prompt + out + sim.tokens(500)) == last_boundary(
        req.num_computed_tokens, 64
    )
    assert sim.keep.reply_stats["kept_preempted"] == 1
    assert sim.keep.reply_stats["kept"] == 0


def test_reply_keep_final_step_drafts_crossing_a_block():
    """The last step's accepted drafts cross the boundary B: full-attention
    blocks were hashed only up to the tokens known when that step was
    allocated, so the block below B is hashed at free time."""
    sim = Sim(align=64, spec=3, step=1, keeps=REPLY)
    req = sim.request(sim.tokens(6000))
    sim.prefill(req)
    sim.decode(req, 334)
    assert req.num_computed_tokens == 6333
    assert sim.manager.allocate_slots(req, 4, num_lookahead_tokens=3) is not None
    req.num_computed_tokens += 4
    for _ in range(4):
        req.append_output_token_ids(sim.rng.randrange(2, 30000))
    full = sim.manager_of(FullAttentionManager)
    assert full.req_to_blocks[req.request_id][6336 // BLOCK_SIZE - 1].block_hash is None
    prompt, out = list(req.prompt_token_ids), list(req.output_token_ids)
    req.status = RequestStatus.FINISHED_STOPPED
    sim.manager.free(req)
    assert sim.hit(prompt + out + sim.tokens(500)) == 6336
    assert sim.keep.reply_stats["kept"] == 1
    assert sim.keep.reply_stats["full_lag"] == 1


def test_reply_keep_pop_blocks_for_free_keeps_the_reply_end():
    """The free path that hands the blocks to the caller hashes the reply end
    too."""
    sim = Sim(align=64, keeps=REPLY)
    prompt, out, req = sim.turn(reply=300, finish=False)
    req.status = RequestStatus.FINISHED_STOPPED
    sim.manager.block_pool.free_blocks(reversed(sim.manager.pop_blocks_for_free(req)))
    assert sim.hit(prompt + out + sim.tokens(500)) == last_boundary(
        req.num_computed_tokens, 64
    )
    assert not any(sim.keep.reply_end_holds.values())


def decode_usage(keeps):
    """Live blocks per group while a 5000-token prompt decodes 3000 tokens
    (past the window, so the sliding window frees during decode), whether the
    free returns every block, and the Mamba holds left after it."""
    sim = Sim(align=64, spec=3, step=4, num_blocks=2000, keeps=keeps)
    pool = sim.manager.block_pool
    free_before = pool.get_num_free_blocks()
    req = sim.request(sim.tokens(5000))
    sim.prefill(req)
    usage = []
    for num_outputs in (1000, 2000, 2600, 3000):
        sim.decode(req, num_outputs)
        usage.append(
            {type(m): len(live_block_indices(m, req.request_id)) for m in sim.managers}
        )
    sim.manager.free(req)
    holds = any(sim.keep.reply_end_holds.values())
    return usage, pool.get_num_free_blocks() == free_before, holds


def test_reply_keep_holds_at_most_one_state_and_two_alignments():
    stock, stock_freed, _ = decode_usage(PROMPT_END)
    kept, kept_freed, holds = decode_usage(REPLY)
    assert stock_freed and kept_freed and not holds
    for a, b in zip(stock, kept):
        # One Mamba boundary block and at most 2 alignments (128 tokens) of
        # sliding-window blocks more than without the reply-end keep.
        assert b[FullAttentionManager] == a[FullAttentionManager]
        assert a[MambaManager] <= b[MambaManager] <= a[MambaManager] + 1
        assert (
            a[SlidingWindowManager]
            <= b[SlidingWindowManager]
            <= a[SlidingWindowManager] + 4
        )
