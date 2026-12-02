"""ConvTailManager: against a brute-force model of what the short convolution writes and reads, and against vLLM's
own sliding-window manager on the served cache layout (helpers in test_inkling2_conv_state.py)."""
import dataclasses
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.core.kv_cache_coordinator import replay_boundaries  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager  # noqa: E402
from vllm.v1.kv_cache_interface import SlidingWindowSpec  # noqa: E402
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry  # noqa: E402

from paiton_vllm_plugin.inkling2.amd import conv_state  # noqa: E402
from paiton_vllm_plugin.inkling2.amd.conv_state import REACH, ConvTailManager, ConvTailSpec  # noqa: E402
from paiton_vllm_plugin.inkling2.cache_plan import KEEP_TOKENS, conv_blocks  # noqa: E402
from test_inkling2_conv_state import (  # noqa: E402
    BS, KW, SAME_STEP, W, hits_case, request, same_step_case, served, tokens)

conv_state.TIER_TAIL = 1  # the launcher's RAM-tier setting (PAITON_INK2_TIER_TAIL=1); 16, the disk tier's, below
ALIGN, POOL = 64, 8192  # ALIGN: the hit alignment with the kv4 cache (full visits in 64-token blocks)
SPEC = ConvTailSpec(block_size=BS, sliding_window=W, **KW)  # retention 0: vLLM's default
RETENTIONS = [0, None, 256]


def manager(cls=ConvTailManager, eagle=False, align=ALIGN, chunk=2048, retention=0):
    pool, spec = BlockPool(POOL, True, BS), dataclasses.replace(SPEC, retention_interval=retention)
    m = cls(spec, block_pool=pool, enable_caching=True, kv_cache_group_id=0, scheduler_block_size=align,
            max_admission_blocks_per_request=spec.max_admission_blocks_per_request(2 * chunk, 10 ** 9))
    m.use_eagle = eagle
    return m, pool


def boundaries(prompt, align, eagle, seed):
    """What vLLM's cache_blocks passes for a prompt: its replay boundaries and, mostly, a shared-prefix junction."""
    junction = random.Random(seed).randrange(0, prompt + 1) // align * align
    return [*replay_boundaries(prompt, align, eagle), *([junction] if junction else [])]


def serve(m, pool, prompt, chunk, drafts, steps, seed=0):
    """One request: prompt steps of `chunk` tokens, then check steps with `drafts` drafts of which a random number is
    kept. Returns the most blocks the request held. Asserts: the count asked for is the count taken, the row stays
    one entry per block of the tokens with a slot, every tap a step reads from the cache is in the block that was
    written (also while the step is still in flight), nothing is left when the request ends."""
    rng, rid, free0 = random.Random(seed), "r", pool.get_num_free_blocks()
    REACH[rid] = boundaries(prompt, m.cache_hit_alignment_tokens, m.use_eagle, seed)  # the hook's part
    if m.use_eagle or conv_state.TIER_TAIL > 1:
        conv_state.PLAIN[rid] = prompt - 1  # the hook's part with a drafter on, or with the disk tier
    written, peak, starts = {}, 0, [0, 0]  # starts: first token of the two latest steps

    def taps_ok(start):
        row = m.req_to_blocks[rid]
        for p in range(max(0, start - (W - 1)), start):
            assert not row[p // BS].is_null and written.get(p) is row[p // BS], (prompt, chunk, start, p)

    def step(start, end, slots):
        nonlocal peak
        m.remove_skipped_blocks(rid, starts[-1])  # processed: all before the step in flight
        taps_ok(starts[-1])  # the step in flight still reads these
        want = m.get_num_blocks_to_allocate(rid, slots, [], start, start, end)
        before, have = pool.get_num_free_blocks(), len(m.req_to_blocks[rid])
        new = m.allocate_new_blocks(rid, slots, end)
        assert before - pool.get_num_free_blocks() == want == sum(not b.is_null for b in new)
        row = m.req_to_blocks[rid]
        assert len(row) == -(-slots // BS) and row[have:] == new
        m.num_cached_block.setdefault(rid, 0)  # what cache_blocks does: the request is running from now on
        taps_ok(start)
        for p in range(start, end):  # the forward: a row in the null block is lost
            if not row[p // BS].is_null:
                written[p] = row[p // BS]
        starts.append(start)
        peak = max(peak, free0 - pool.get_num_free_blocks())

    if isinstance(m, ConvTailManager):  # admission of the whole prompt: its blocks, at most the request's bound
        whole = m.get_num_blocks_to_allocate(rid, prompt, [], 0, 0, prompt, True)
        first = m._first_dense(prompt)
        assert whole == min(sum(m._real(rid, 0, -(-prompt // BS), first)), m.max_admission_blocks_per_request)
        asked = SlidingWindowManager.reachable_block_mask(  # every block vLLM will hash is one this manager backs
            0, -(-prompt // BS), m.cache_hit_alignment_tokens, m.kv_cache_spec, m.use_eagle,
            m.kv_cache_spec.retention_interval, REACH[rid])
        if m.cache_hit_alignment_tokens == KEEP_TOKENS or m.kv_cache_spec.retention_interval is not None:
            assert all(r for r, a in zip(m._real(rid, 0, -(-prompt // BS), first), asked or ()) if a)
        if conv_state.TIER_TAIL and m.kv_cache_spec.retention_interval is not None:  # what the tier stores
            stored = SlidingWindowManager.reachable_block_mask(
                0, -(-prompt // BS), m.cache_hit_alignment_tokens * conv_state.TIER_TAIL, m.kv_cache_spec, False,
                m.kv_cache_spec.retention_interval, (prompt - 1,))
            assert all(r for r, a in zip(m._real(rid, 0, -(-prompt // BS), first), stored or ()) if a), (prompt, chunk)
    done = 0
    while done < prompt:
        end = min(done + chunk, prompt)
        step(done, end, end + (drafts if end == prompt else 0))
        done = end
    for _ in range(steps):
        end = done + 1 + drafts
        step(done, end, end + drafts)
        done += rng.randint(1, 1 + drafts)
    m.free(rid)
    assert pool.get_num_free_blocks() == free0 and rid not in getattr(m, '_freed_to', ())
    assert rid not in REACH and rid not in conv_state.PLAIN or not isinstance(m, ConvTailManager)
    REACH.pop(rid, None)
    conv_state.PLAIN.pop(rid, None)
    return peak


@pytest.mark.parametrize("retention", RETENTIONS)
@pytest.mark.parametrize("align", [16, 64])
@pytest.mark.parametrize("eagle", [False, True])
@pytest.mark.parametrize("chunk", [37, 256, 512, 2048, 6144])
def test_taps_blocks_and_no_leak(chunk, eagle, align, retention):
    for prompt in (1, 3, 4, 5, 17, 255, 256, 257, 1000, 2048, 2049, 6145, 13001):
        for drafts in (0, 5):
            m, pool = manager(eagle=eagle, align=align, chunk=chunk, retention=retention)
            peak = serve(m, pool, prompt, chunk, drafts, steps=40, seed=prompt)
            assert peak <= m.max_admission_blocks_per_request, (prompt, chunk, drafts, peak)


@pytest.mark.parametrize("retention", [0, 1024])
@pytest.mark.parametrize("align", [16, 64])
@pytest.mark.parametrize("eagle", [False, True])
def test_disk_tier_tail_is_the_last_block_of_the_chunk_the_tier_stores(monkeypatch, eagle, align, retention):
    # the disk tier: 16 blocks per chunk, a hit aligned to 16 full-attention blocks (1,024 tokens with the kv4 cache).
    # The offload scheduler stores a conv chunk (16 conv blocks) only when its last block is real on the card.
    monkeypatch.setattr(conv_state, "TIER_TAIL", 16)
    hit, per = align * 16, 16
    for prompt in (31755, 146186, 146192, hit, hit + 1, hit + 2, 2 * hit - 1, 5 * hit + align, 5 * hit + align + 1, 77):
        for chunk in (512, 1280, 2048):
            m, pool = manager(eagle=eagle, align=align, chunk=chunk, retention=retention)
            if prompt < 8192:
                serve(m, pool, prompt, chunk, 5, steps=3, seed=prompt)  # taps, counts and the store mask, as above
            REACH["q"], conv_state.PLAIN["q"] = [*replay_boundaries(prompt, align, eagle)], prompt - 1
            real = m._real("q", 0, -(-prompt // BS), 10 ** 9)  # the resume points alone
            boundary = (prompt - 1) // hit * hit  # where the tier's hit ends
            assert boundary == 0 or real[boundary // BS - 1], (prompt, chunk)
            if retention == 0 and boundary:  # one block more than without a tier, in that chunk's last slot
                monkeypatch.setattr(conv_state, "TIER_TAIL", 0)
                bare = m._real("q", 0, -(-prompt // BS), 10 ** 9)
                monkeypatch.setattr(conv_state, "TIER_TAIL", 16)
                extra = [i for i, (a, b) in enumerate(zip(real, bare)) if a != b]
                assert extra in ([], [boundary // BS - 1]) and (boundary // BS - 1) % per == per - 1
            REACH.pop("q"), conv_state.PLAIN.pop("q")
    # the cuts of the gate (kv4): 31,755 -> block 7,935 (tokens 31,740..31,743), 146,186 -> block 36,351
    assert [((p - 1) // 1024 * 1024) // BS - 1 for p in (31755, 146186)] == [7935, 36351]


def test_holds_far_less_than_the_dense_manager():
    kept = serve(*manager(eagle=True, retention=None), 13001, 2048, 5, 8)  # a resume point per 64 tokens
    tail = serve(*manager(eagle=True), 13001, 2048, 5, 8)  # vLLM's default: only where a request can resume
    dense = serve(*manager(SlidingWindowManager, eagle=True), 13001, 2048, 5, 8)
    assert tail * 4 < kept and kept * 5 < dense and dense <= 2 * 2048 // BS + 16


@pytest.mark.parametrize("align", [16, 64])
@pytest.mark.parametrize("eagle", [False, True])
def test_real_blocks_are_the_ones_vllm_can_hash(eagle, align):
    # every retention interval and every boundary (resend, shared-prefix junction) is a multiple of the alignment
    m, _ = manager(eagle=eagle, align=align, retention=None)  # dense: a tail per KEEP_TOKENS
    mask = SlidingWindowManager.reachable_block_mask(0, 1000, KEEP_TOKENS, SPEC, eagle)
    assert mask == m._real('r', 0, 1000, 10 ** 9) and any(mask)
    for n in (0, 1, 15, 16, 17, 63, 64, 65, 128, 999, 1000):
        assert m._points_below(n) == sum(mask[:n])
    for interval, reach in ((0, (640, 1280, 3968)), (0, ()), (256, ()), (256, (624,)), (1024, (640, 2000))):
        m, _ = manager(eagle=eagle, align=align, retention=interval)  # sparse: exactly vLLM's mask
        REACH['r'] = list(reach)
        asked = SlidingWindowManager.reachable_block_mask(0, 1000, align, m.kv_cache_spec, eagle, interval, reach)
        assert m._real('r', 0, 1000, 10 ** 9) == asked and any(asked) == bool(interval or reach)
        del REACH['r']


def test_registered_and_sized():
    assert KVCacheSpecRegistry.get_manager_class(SPEC) is ConvTailManager
    assert KVCacheSpecRegistry.get_uniform_type_base_spec(SPEC) is ConvTailSpec
    assert conv_state.SPARSE and KVCacheManager.allocate_slots._paiton_conv_tail  # the launcher's plan counts on it
    for flight in (512, 1024, 4096, 12288):
        assert SPEC.max_admission_blocks_per_request(flight, 10 ** 9) == conv_blocks(flight) < flight // BS
        for retention in (None, 256):
            spec = dataclasses.replace(SPEC, retention_interval=retention)
            assert conv_blocks(flight) < spec.max_admission_blocks_per_request(flight, 10 ** 9) \
                == conv_blocks(flight, retention=retention) < flight // BS
    assert (conv_blocks(4096), conv_blocks(4096, retention=None)) == (30, 156)  # chunk 2,048: 0.09 against 0.47 GiB
    assert SPEC.max_admission_blocks_per_request(4096, 8) == 3  # a short context keeps vLLM's own bound


def test_the_expert_pool_profile_keeps_vllms_window_rule(monkeypatch):
    # the expert-pool path without PAITON_INK2_POOL_TAIL=1 (=0, or vLLM started without the launcher): vLLM's window rule
    from types import SimpleNamespace
    from paiton_vllm_plugin.inkling2.cache_plan import fixed_bytes
    layer = SimpleNamespace(block_size=BS, num_kv_heads=8, head_size=1024, _dtype=torch.bfloat16, sliding_window=W)
    config = SimpleNamespace(cache_config=SimpleNamespace(prefix_cache_retention_interval=0))
    spec = conv_state.InklingConvState.get_kv_cache_spec
    assert conv_state.TAIL and type(spec(layer, config)) is ConvTailSpec
    monkeypatch.setattr(conv_state, 'TAIL', False)
    dense = spec(layer, config)
    assert type(dense) is conv_state.ConvStateSpec
    assert KVCacheSpecRegistry.get_manager_class(dense) is conv_state.ConvStateManager
    blocks = dense.max_admission_blocks_per_request(512, 10 ** 9)  # vLLM's window rule, 512 tokens in flight
    assert blocks == 130 > conv_blocks(512)
    # the plan counts the same blocks for the 48 conv states (6 groups of 8, 65,536 bytes a block)
    assert fixed_bytes(256) - fixed_bytes(256, conv_tail=True) == 6 * 8 * 65536 * (blocks - conv_blocks(512))


@pytest.mark.parametrize("retention", RETENTIONS)
def test_cache_hits_are_those_of_vllms_manager(retention):
    REACH.clear()  # the hook also notes requests of managers that are not ours (other tests' ConvStateSpec)
    hits_case(ConvTailSpec, retention)
    assert not REACH  # every request's entry left with its blocks


@pytest.mark.parametrize("prompt, same_step", SAME_STEP)
def test_a_hit_on_blocks_of_the_same_step_waits(prompt, same_step):
    same_step_case(ConvTailSpec, prompt, same_step)


def test_large_steps_and_long_prompts_fit():
    doc = tokens(16399, 1)
    with pytest.raises(AssertionError):  # vLLM's manager: no blocks left for the second 6,144-token step
        request(served(SlidingWindowSpec, 0, pool=11856, chunk=6144), 'old', doc, chunk=6144)
    m = served(ConvTailSpec, 0, pool=11856, chunk=6144)
    assert request(m, 'cold', doc, chunk=6144) == 0 and request(m, 'again', doc, chunk=6144) == 16320
    # full-sequence admission counts what the request holds at a time, not its whole row: 12,500 blocks of 400K
    # tokens over 6 groups would never fit the pool
    assert request(served(ConvTailSpec, 0), 'long', tokens(400000, 6), out=2) == 0
