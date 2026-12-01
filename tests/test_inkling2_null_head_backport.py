"""vLLM overlay (models/Inkling-2-Mini/vllm-overlays/vllm/v1/core): backport of vLLM PR #61724 (merged 15 Oct 2026,
19b0efce), "Skip the null head of sliding-window block tables". A finished request's leading null blocks are no longer
walked in Python when it is freed (Inkling: 7 ms per finished 64K request). The four overlay
files replace vLLM 0.32's own in a subprocess; the PR's two tests plus a random-layout check that the blocks reaching
the free queue, and their order, equal the base vLLM's. Drop the overlay at the next vLLM bump that carries #61724."""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("vllm")
CORE = Path(__file__).parents[1] / "models/Inkling-2-Mini/vllm-overlays/vllm/v1/core"

CODE = r'''
import importlib.machinery, importlib.util, random, sys
CORE = sys.argv[1]
NAMES = ("block_pool", "kv_cache_manager", "kv_cache_utils", "single_type_kv_cache_manager")


class Overlay:  # vllm.v1.core.<name> from the overlay folder, as the image's COPY would put it
    def find_spec(self, name, path, target=None):
        short = name.rpartition(".")[2]
        if name.startswith("vllm.v1.core.") and short in NAMES:
            return importlib.util.spec_from_file_location(name, f"{CORE}/{short}.py")


sys.dont_write_bytecode = True
sys.meta_path.insert(0, Overlay())
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock, null_head_len
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec
assert null_head_len.__code__.co_filename.startswith(CORE)

# PR test_null_head_len
null = KVCacheBlock(0, is_null=True)
real = [KVCacheBlock(i) for i in range(1, 4)]
for table in ([], real, [null] * 5, [null] * 5 + real, [null] * 2 + real[:1] + [null] * 3 + real[1:]):
    assert null_head_len(table) == next((i for i, b in enumerate(table) if not b.is_null), len(table))
assert KVCacheBlocks(([null] * 4 + real, [null] + real[:1] + [null])).get_unhashed_block_ids_all_groups() == [[1, 2, 3], [1]]

# PR test_pop_blocks_for_free_trims_null_head
spec = SlidingWindowSpec(block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=4)
pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=2)
mgr = SlidingWindowManager(spec, block_pool=pool, enable_caching=True, kv_cache_group_id=0, scheduler_block_size=2)
pn = pool.null_block
real = pool.get_new_blocks(2)
mgr.req_to_blocks["swa"] = [pn] * 3 + real
mgr.req_to_blocks["dense"] = dense = pool.get_new_blocks(2)
assert mgr.pop_blocks_for_free("swa") == real
assert mgr.pop_blocks_for_free("dense") is dense
assert "swa" not in mgr.req_to_blocks and all(b.ref_cnt == 1 for b in real + dense)
ref, free = pn.ref_cnt, pool.get_num_free_blocks()
pool.touch([pn])
pool.free_blocks([pn])
assert pn.ref_cnt == ref and pool.get_num_free_blocks() == free
pool.free_blocks(real + dense)

# random layouts through free(): the free queue gets the same blocks in the same order as the base loop would give it
rng = random.Random(0)
for case in range(300):
    n = rng.randrange(0, 30)
    blocks = pool.get_new_blocks(n)
    lead = rng.randrange(0, 40)
    table = [pn] * lead + [b if rng.random() < 0.7 else pn for b in blocks]
    used = [b for b in table if b is not pn]
    for b in blocks:
        if b not in used:
            pool.free_blocks([b])
    mgr.req_to_blocks["r"] = table
    before = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    mgr.free("r")
    after = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    want = [b.block_id for b in reversed(used)]  # no hashes: base free_blocks prepends them in this order
    assert after == want + before, case
print("BACKPORT OK")
'''


def test_backport_matches_base_vllm():
    out = subprocess.run([sys.executable, "-c", CODE, str(CORE)], capture_output=True, text=True, timeout=300)
    assert "BACKPORT OK" in out.stdout, out.stdout[-2000:] + out.stderr[-4000:]
