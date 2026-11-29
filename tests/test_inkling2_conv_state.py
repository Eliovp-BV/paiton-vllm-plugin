"""ConvStateManager on vLLM's own KVCacheManager with the served cache layout (vLLM 0.32's scheduler calls in
allocate_slots order): a cache hit on blocks that the current step's forward fills waits one step, everything else
is vLLM's sliding-window manager."""
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, SlidingWindowSpec)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry  # noqa: E402
from vllm.v1.request import Request  # noqa: E402

from paiton_vllm_plugin.inkling2.amd.conv_state import ConvStateManager, ConvStateSpec  # noqa: E402

W, BS = 4, 4  # the short convolutions: 4 taps, 4-token blocks
KW = dict(num_kv_heads=8, head_size=1024, head_size_v=0, dtype=torch.bfloat16)
init_none_hash(sha256)
HASHER = get_request_block_hasher(BS, sha256)


def served(conv, retention, pool=17257, chunk=2048):
    """The served layout (kv4, DFlash2 drafter) with the conv groups under the spec class `conv`: 1 group of full
    visits in 64-token blocks, 5 window groups, 6 conv groups, the drafter's window; 17,257 pool blocks is the
    8.69 GiB of the 131K arms."""
    kw = dict(num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
    ckw = dict(retention_interval=retention) if hasattr(conv, 'retention_interval') else {}  # as the model's spec has it
    specs = [FullAttentionSpec(block_size=64, **kw)] + [SlidingWindowSpec(block_size=16, sliding_window=1024, **kw)] * 5 \
        + [conv(block_size=BS, sliding_window=W, **KW, **ckw)] * 6 + [SlidingWindowSpec(block_size=16, sliding_window=2048, **kw)]
    cfg = KVCacheConfig(num_blocks=pool, kv_cache_tensors=[], prefix_cache_retention_interval=retention,
                        kv_cache_groups=[KVCacheGroupSpec([f'l{i}'], s) for i, s in enumerate(specs)])
    return KVCacheManager(cfg, max_model_len=1 << 20, scheduler_block_size=64, hash_block_size=BS,
                          max_in_flight_tokens=2 * chunk, enable_caching=True, use_eagle=True)


def request(m, rid, prompt, chunk=2048, out=8, drafts=5):
    """Serves one request the way the scheduler does with async scheduling (one step in flight while the next is
    scheduled); returns its cache-hit tokens."""
    r = Request(rid, list(prompt), SamplingParams(max_tokens=out), None, block_hasher=HASHER)
    blocks, hit, r.shared_prefix_boundary = m.get_computed_blocks(r)
    r.num_computed_tokens, flight = hit, []

    def step(n, look):
        m.new_step_starts()  # the scheduler's first call of a step
        if len(flight) == 2:  # the older step's output arrives before the next one is scheduled
            r.num_in_flight_tokens -= flight.pop(0)
        first = not flight and r.num_computed_tokens == hit
        got = m.allocate_slots(r, n, num_new_computed_tokens=hit if first else 0,
                               new_computed_blocks=blocks if first else None, num_lookahead_tokens=look,
                               full_sequence_must_fit=first)
        assert got is not None, (rid, r.num_computed_tokens, m.block_pool.get_num_free_blocks())
        r.num_computed_tokens += n
        r.num_in_flight_tokens += n
        flight.append(n)

    while r.num_computed_tokens < len(prompt):
        n = min(chunk, len(prompt) - r.num_computed_tokens)
        step(n, drafts if r.num_computed_tokens + n == len(prompt) else 0)
    for i in range(out):
        r.append_output_token_ids(1000 + i)
        step(1, drafts)
    m.free(r)
    return hit


def tokens(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(5, 30000) for _ in range(n)]


def hits_case(conv, retention):
    """One after another, a manager under `conv` gives vLLM's cache hits and leaves no block behind."""
    doc, other, tails = tokens(16399, 1), tokens(8207, 2), [tokens(3000, s) for s in (3, 4, 5)]
    cut = len(doc) * 6 // 10
    plan = [doc, doc, doc + [9] * 6, doc[:cut] + [7] * 10 + doc[cut:], other, doc,  # resend, next turn, edit, back
            other[:5000] + tails[0], other[:5000] + tails[1], other[:5000] + tails[2]]  # a shared prefix seen again
    hits = []
    for spec in (SlidingWindowSpec, conv):
        m = served(spec, retention)
        free0 = m.block_pool.get_num_free_blocks()
        hits.append([request(m, f'r{i}', p) for i, p in enumerate(plan)])
        assert m.block_pool.get_num_free_blocks() == free0
    assert hits[0] == hits[1], hits
    assert hits[0][1] == 16320 and hits[0][8] > 0  # a resend resumes at the prompt's end, a junction on third sight


def same_step_case(conv, prompt, same_step):
    """Two requests with one prompt, the second scheduled in the step of the first one's last prompt tokens. If its
    cache hit ends on a block that this step's forward fills (the hit ends 64 to 128 tokens before the prompt's
    end, so nearly always), short_conv would read its taps before or after they are stored: vLLM's manager
    schedules it at once, a manager under `conv` makes it wait one step and it keeps its hit. With 16,399 tokens
    the last step has 15 tokens and the hit's blocks are a step older: nobody waits."""
    doc = tokens(prompt, 7)
    for spec in (SlidingWindowSpec, conv):
        m = served(spec, 0, chunk=512)
        free0 = m.block_pool.get_num_free_blocks()
        a, b = (Request(rid, list(doc), SamplingParams(max_tokens=8), None, block_hasher=HASHER) for rid in 'ab')

        def schedule(r):
            blocks, hit, r.shared_prefix_boundary = m.get_computed_blocks(r)
            return hit, m.allocate_slots(r, len(doc) - hit, num_new_computed_tokens=hit, new_computed_blocks=blocks,
                                         num_lookahead_tokens=5, full_sequence_must_fit=True)

        while a.num_computed_tokens < len(doc):
            m.new_step_starts()
            first, n = a.num_computed_tokens == 0, min(512, len(doc) - a.num_computed_tokens)
            last = a.num_computed_tokens + n == len(doc)
            assert m.allocate_slots(a, n, new_computed_blocks=m.get_computed_blocks(a)[0] if first else None,
                                    num_lookahead_tokens=5 if last else 0, full_sequence_must_fit=first) is not None
            if last:  # the same step: the first request's forward has not run
                hit, got = schedule(b)
                waits = spec is not SlidingWindowSpec and same_step
                assert hit > len(doc) - 512 * same_step - 128 and (got is None) == waits, (spec.__name__, hit)
            a.num_computed_tokens += n
        m.new_step_starts()  # the next step: its forward runs after the one that stored the taps
        if got is None:
            again, got = schedule(b)
            assert again == hit and got is not None
        m.free(a), m.free(b)
        assert m.block_pool.get_num_free_blocks() == free0


SAME_STEP = [(4000, True), (16200, True), (16399, False)]


@pytest.mark.parametrize("prompt, same_step", SAME_STEP)
def test_a_hit_on_blocks_of_the_same_step_waits(prompt, same_step):
    same_step_case(ConvStateSpec, prompt, same_step)


@pytest.mark.parametrize("retention", [0, None, 256])
def test_cache_hits_are_those_of_vllms_manager(retention):
    hits_case(ConvStateSpec, retention)


def test_registered():
    spec = ConvStateSpec(block_size=BS, sliding_window=W, **KW)
    assert KVCacheSpecRegistry.get_manager_class(spec) is ConvStateManager
    assert KVCacheSpecRegistry.get_uniform_type_base_spec(spec) is ConvStateSpec
    # the pool is sized as for vLLM's own spec
    plain = SlidingWindowSpec(block_size=BS, sliding_window=W, **KW)
    assert spec.max_admission_blocks_per_request(4096, 10 ** 9) == plain.max_admission_blocks_per_request(4096, 10 ** 9)
    assert spec.page_size_bytes == plain.page_size_bytes
