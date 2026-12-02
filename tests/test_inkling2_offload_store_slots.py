"""vLLM overlay (models/Inkling-2-Mini/vllm-overlays, offloading/scheduler.py): Paiton's change to the store of a chunk
with null blocks. The offload worker packs the blocks a store sends one after the other, from the first block's slot
on (gpu_worker.py: skip = block_idx % blocks_per_chunk). vLLM leaves every null block out, so a real block behind a
null one lands in an earlier slot: with the disk tier's 16-block chunks and ConvTail's single conv blocks the restored
conv state was not the stored one (2 Dec 2026). chunk_src_block_ids sends such a null as block 0."""
import importlib.util
import random
from pathlib import Path

import pytest

pytest.importorskip("vllm")
PATH = (Path(__file__).parents[1] / "models/Inkling-2-Mini/vllm-overlays/vllm/distributed/kv_transfer/kv_connector/v1"
        / "offloading/scheduler.py")
spec = importlib.util.spec_from_file_location("paiton_inkling2_offload_scheduler", PATH)
scheduler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scheduler)
PER = 16


def store(block_ids, chunks, window=True):
    """The scheduler's loop over the chunks of one group, then the worker's packing: {block id: (stored chunk, slot)}."""
    sent, start = [], None
    for chunk in chunks:
        ids = scheduler.chunk_src_block_ids(block_ids, chunk, PER, window, start is not None)
        if ids and start is None:
            start = next(i for i in range(chunk * PER, chunk * PER + PER) if block_ids[i])
        sent += ids
    skip = (start or 0) % PER
    assert -(-(len(sent) + skip) // PER) == len(chunks)  # the worker's count of tier chunks is the count of keys
    return {b: divmod(skip + n, PER) for n, b in enumerate(sent) if b}, sent


def test_the_chunk_of_2_dec_keeps_its_last_slot():
    # prompt 31,755: chunk 495 of the conv group (blocks 7,920..7,935) with the EAGLE tail in slot 0, the tier tail in 15
    ids = [0] * (496 * PER)
    ids[7920], ids[7935] = 41, 42
    placed, sent = store(ids, [495])
    assert placed == {41: (0, 0), 42: (0, 15)} and sent == [41, *[0] * 14, 42]
    ids[7920] = 0  # the usual case, the tail alone: one block, as vLLM sends it
    assert store(ids, [495]) == ({42: (0, 15)}, [42])


def test_every_real_block_keeps_its_slot():
    rng = random.Random(0)
    for _ in range(2000):
        chunks = sorted(rng.sample(range(40), rng.randint(1, 4)))
        ids, fresh = [0] * (40 * PER), iter(range(1, 10 ** 6))
        for c in range(40):
            for i in range(PER):  # a stored chunk's last block is real (the scheduler's rule); the rest at random
                if rng.random() < (0.3 if c in chunks else 0.5) or (c in chunks and i == PER - 1):
                    ids[c * PER + i] = next(fresh)
        placed, _ = store(ids, chunks)
        want = {ids[c * PER + i]: (n, i) for n, c in enumerate(chunks) for i in range(PER) if ids[c * PER + i]}
        assert placed == want


def test_same_blocks_as_vllm_where_no_null_follows_a_real_block():
    ids = [0] * 7 + list(range(1, 42))  # a window's run: nulls, then real blocks to the end
    _, sent = store(ids, [0, 1, 2])
    assert sent == list(range(1, 42))
    # a group without a window: nulls are left out, as in vLLM
    assert scheduler.chunk_src_block_ids([5, 0, 6, 7], 0, 4, False, True) == [5, 6, 7]


def test_one_block_chunks_send_what_vllm_sends():
    # the RAM tier (blocks_per_chunk 1): a chunk reaches a store only when its block is real, so the job is vLLM's
    rng = random.Random(1)
    for _ in range(500):
        ids = [rng.choice((0, n + 1)) for n in range(64)]
        chunks = [c for c in range(64) if ids[c]]  # the scheduler's rule: the chunk's last block is not null
        sent, started = [], False
        for c in chunks:
            sent += scheduler.chunk_src_block_ids(ids, c, 1, True, started)
            started = True
        assert sent == [b for b in ids if b]
