# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Short-convolution state as a sliding-window cache, without a Triton import.

vLLM 0.32's `vllm/models/inkling/amd/sconv_swa_attn.py` holds the same classes,
but it imports `.ops.sconv` (Triton kernels) at its top and its metadata
builder launches a Triton kernel. This module keeps the pure Python parts of
that file (cache spec, stream ranges, metadata record, backend) and builds the
per-token metadata with Paiton's native operator library (`native_ops`).

Layout of the cache tensor vLLM binds to `kv_cache`: bf16
`(blocks, 8 heads, 4 tokens, 1024)`; every head packs the K, V, attention-output
and MLP-output streams at `stream_ranges`.

`ConvTailSpec` and `ConvTailManager` (ours, registered with vLLM's
`KVCacheSpecRegistry`) keep the layout and change which blocks of a prompt
step are backed by memory.
"""

import logging
import os
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, SlidingWindowSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

from ..cache_plan import KEEP_TOKENS, conv_blocks
from . import native_ops


@dataclass(frozen=True, kw_only=True)
class ConvStateSpec(SlidingWindowSpec):
    """The conv-state cache. A type of its own, so that vLLM gives it ConvStateManager."""


class ConvStateManager(SlidingWindowManager):
    """vLLM's sliding-window manager with one more rule: a request waits one step when its cache hit ends on a
    block hashed in the current step.

    vLLM hashes a block when it is allocated, so a request scheduled later in the same step can hit it. short_conv
    (native/inkling2_ops) stores and reads the state in one launch: that request would read its 3 taps before or
    after they are stored. vLLM's Mamba manager has this rule; its sliding-window manager has none. Copies of one
    prompt that ran together gave different replies from run to run (28 Nov 2026).
    """

    def __init__(self, kv_cache_spec: SlidingWindowSpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self._hashed_this_step: set = set()  # hashes of the blocks this step's forward fills

    def _waits(self, new_computed_blocks) -> bool:
        return bool(new_computed_blocks) and new_computed_blocks[-1].block_hash in self._hashed_this_step

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks, *args, **kwargs) -> int:
        if self._waits(new_computed_blocks):
            return self.block_pool.num_gpu_blocks + 1  # more than there is: the scheduler tries again next step
        return super().get_num_blocks_to_allocate(request_id, num_tokens, new_computed_blocks, *args, **kwargs)

    def cache_blocks(self, request, num_tokens, *args, **kwargs) -> None:
        start = self.num_cached_block.get(request.request_id, 0)
        super().cache_blocks(request, num_tokens, *args, **kwargs)
        row = self.req_to_blocks.get(request.request_id, ())
        self._hashed_this_step.update(
            b.block_hash for b in row[start:self.num_cached_block.get(request.request_id, 0)] if b.block_hash is not None)

    def new_step_starts(self) -> None:
        self._hashed_this_step.clear()


# The built-in specs first: the registry fills itself only while it is empty. At import, so a process that only
# receives the spec has the manager too.
KVCacheSpecRegistry._ensure_registered()
KVCacheSpecRegistry.register(ConvStateSpec, ConvStateManager)


@dataclass(frozen=True, kw_only=True)
class ConvTailSpec(ConvStateSpec):
    """The conv-state cache under ConvTailManager: the pool is sized for the blocks that manager holds, not for
    every token in flight (786 KB a token over the 48 states). `retention_interval` is vLLM's
    `prefix_cache_retention_interval` (0, its default: checkpoints only at the replay boundaries and a shared-prefix
    junction; None: dense): the manager keeps a resume point only where vLLM can hash one, and this bound counts them."""

    retention_interval: int | None = 0

    def max_admission_blocks_per_request(self, max_in_flight_tokens: int, max_model_len: int) -> int:
        return min(conv_blocks(max_in_flight_tokens, self.sliding_window, self.block_size, self.extra_retained_tokens,
                               self.retention_interval if SPARSE else None),
                   super().max_admission_blocks_per_request(max_in_flight_tokens, max_model_len))


# The expert-pool path (the 16 GB profile; its launcher sets the pool) serves ConvTailManager when its launcher plans
# the cache with conv_tail and says so with PAITON_INK2_POOL_TAIL=1 (the default since 1 Dec 2026). Without it, as
# v1.3.0 shipped and as a vLLM start without the launcher: ConvStateSpec, vLLM's window rule for the conv blocks.
TAIL = os.environ.get("PAITON_INK2_POOL_TAIL") == "1" or not float(os.environ.get("PAITON_INK2_EXPERT_POOL_GIB") or 0)

# request -> the positions vLLM keeps a tail at whatever the retention interval: what its cache_blocks passes to
# reachable_block_mask as reachable_boundaries (the replay boundaries of the prompt and a shared-prefix junction)
REACH: dict[str, list[int]] = {}
# request -> num_prompt_tokens - 1 while a tier needs a tail of its own: with a drafter on (EAGLE-style replay
# boundaries above; vLLM's offloading connector annotates no group as the drafter's, so it stores and looks up the conv
# state at this unshifted boundary, its scheduler's reachable_boundaries), or with chunks of more than one block (a hit
# boundary the card's own tails do not sit on). Without that tail the RAM and disk tiers never restored a prompt with
# the drafter on (v1.3.0, found 2 Dec 2026), and the disk tier restored one without a drafter only where a prefill
# step or the prompt happened to end at its boundary. One more block per request.
PLAIN: dict[str, int] = {}
# Blocks per chunk of the tier, 0 without one: the launcher sets PAITON_INK2_TIER_TAIL to the value it gives the
# connector (1 for the RAM tier, 16 for the disk tier). The connector aligns a hit to that many full-attention blocks,
# so the tail sits before that boundary, in the last block of the conv chunk the connector stores. Not read from
# vLLM's config: the engine builds the cache managers with no config in context (get_current_vllm_config() gives a
# default one there, chunk 1).
TIER_TAIL = int(os.environ.get("PAITON_INK2_TIER_TAIL") or 0)


def _note_reach() -> bool:
    """Wraps KVCacheManager.allocate_slots so that ConvTailManager knows a request's boundaries when it allocates: a
    single-type manager is handed no request there, only in cache_blocks, which runs after the step's blocks are
    placed. False when this vLLM has no such entry: the manager then keeps a tail at every KEEP_TOKENS boundary, as
    under dense retention, and the spec sizes the pool for that."""
    try:
        from vllm.v1.core.kv_cache_coordinator import replay_boundaries
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        original = KVCacheManager.allocate_slots
    except (ImportError, AttributeError):
        return False
    if getattr(original, "_paiton_conv_tail", False):
        return True

    def allocate_slots(self, request, *args, **kwargs):
        c = self.coordinator
        if len(REACH) > 65536:  # nothing pops an entry when no conv-tail cache is served: lost hits at worst
            REACH.clear()
            PLAIN.clear()
        eagle = bool(getattr(c, "eagle_group_ids", ()))
        REACH[request.request_id] = [
            *replay_boundaries(request.num_prompt_tokens, c.scheduler_block_size, use_eagle=eagle),
            *([request.shared_prefix_boundary] if request.shared_prefix_boundary else [])]
        if eagle or TIER_TAIL > 1:
            PLAIN[request.request_id] = request.num_prompt_tokens - 1
        return original(self, request, *args, **kwargs)

    allocate_slots._paiton_conv_tail = True
    KVCacheManager.allocate_slots = allocate_slots
    return True


SPARSE = TAIL and _note_reach()


class ConvTailManager(ConvStateManager):
    """ConvStateManager that leaves the null block where nothing can read the conv state.

    A step takes the taps of its own tokens from its input (short_conv in native/inkling2_ops reads the cache only
    for tokens before the step's first row), and remove_skipped_blocks frees every block below the window once the
    step is done. So most blocks of a prompt step are written and never read. This manager gives a step real blocks
    only (a) from its last tokens on: the next step's taps, and the draft slots, where a rejected draft moves the
    end back, and (b) where vLLM can hash a block: the tail before every boundary a cache hit can end on. With a
    retention interval (0 is vLLM's default) that is vLLM's own reachable_block_mask with the arguments its
    cache_blocks passes: one tail per interval, and one at the replay boundaries and a shared-prefix junction
    (REACH). With dense retention (None) it is a tail at each KEEP_TOKENS boundary: with the kv4 cache a later
    request resumes where it does with vLLM's own manager, with a 16-token hit alignment (bf16 and fp8 caches) up
    to 48 tokens earlier. The other tokens' rows land in the null block, as they do for blocks that left the window.
    """

    def __init__(self, kv_cache_spec: SlidingWindowSpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self._freed_to: dict[str, int] = {}  # request -> block index below which remove_skipped_blocks is done
        if TIER_TAIL and kwargs.get("kv_cache_group_id") == 0:
            logging.getLogger("vllm.paiton.inkling2.conv_tail").info(
                "[paiton.conv_tail] prompt-cache tier, %d blocks per chunk: with a drafter the conv tail before the "
                "tier's hit boundary is kept too", TIER_TAIL)

    def _point(self) -> tuple[int, int, int]:
        """(blocks between resume points, blocks one point holds, its shift): reachable_block_mask's dense tails."""
        need = self._contiguous_blocks_for_hit(self.sliding_window, self.block_size, self.use_eagle)
        align = self.cache_hit_alignment_tokens or 1
        return cdiv(KEEP_TOKENS, align) * align // self.block_size, need, 1 if self.use_eagle else 0

    def _points_below(self, n: int) -> int:
        """Blocks with an index below n that hold a resume point."""
        per, need, shift = self._point()
        if need >= per:  # vLLM hashes every block then
            return n
        m = max(n - shift, 0)
        return m // per * need + max(0, m % per - (per - need))

    def _first_dense(self, num_tokens_main_model: int) -> int:
        """First block index from which a step holds every block: what the step after it can read as taps."""
        return self.get_num_skipped_tokens(num_tokens_main_model) // self.block_size

    def _points(self, request_id: str, start: int, end: int) -> list[bool]:
        """Which of the blocks start..end hold a resume point of this request."""
        retention = self.kv_cache_spec.retention_interval if SPARSE else None
        if retention is None:
            return [self._points_below(i + 1) > self._points_below(i) for i in range(start, end)]
        mask = self.reachable_block_mask(
            start_block=start, end_block=end, alignment_tokens=self.cache_hit_alignment_tokens,
            kv_cache_spec=self.kv_cache_spec, use_eagle=self.use_eagle, retention_interval=retention,
            reachable_boundaries=REACH.get(request_id, ()), dcp_world_size=self.dcp_world_size)
        if TIER_TAIL and mask is not None and request_id in PLAIN:  # the tier's boundary
            plain = self.reachable_block_mask(  # the call the connector's scheduler makes for its store mask
                start_block=start, end_block=end, alignment_tokens=self.cache_hit_alignment_tokens * TIER_TAIL,
                kv_cache_spec=self.kv_cache_spec, use_eagle=False, retention_interval=retention,
                reachable_boundaries=(PLAIN[request_id],), dcp_world_size=self.dcp_world_size)
            mask = mask if plain is None else [a or b for a, b in zip(mask, plain)]
        # None: vLLM hashes every block (no hit alignment). The bound counts no such case, so no point is kept.
        return [False] * (end - start) if mask is None else mask

    def _real(self, request_id: str, start: int, end: int, first_dense: int) -> list[bool]:
        return [i >= first_dense or point for i, point in zip(range(start, end), self._points(request_id, start, end))]

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens,
                                   num_local_computed_tokens, num_tokens_main_model, apply_admission_cap=False,
                                   prefill_end=0) -> int:
        # The dense count without the cap, less the null blocks allocate_new_blocks places from the index the base
        # class starts at. The cap (full-sequence admission) is this manager's own bound: blocks are freed as the
        # prompt advances, so a long prompt never holds its whole count.
        if self._waits(new_computed_blocks):
            return self.block_pool.num_gpu_blocks + 1
        n = super().get_num_blocks_to_allocate(request_id, num_tokens, new_computed_blocks, total_computed_tokens,
                                               num_local_computed_tokens, num_tokens_main_model, False, prefill_end)
        have = len(self.req_to_blocks.get(request_id, ()))
        if request_id in self.num_cached_block:
            start = have
        else:
            start = max(self.get_num_skipped_tokens(total_computed_tokens) // self.block_size,
                        have + len(new_computed_blocks))
        end = min(cdiv(num_tokens, self.block_size), self._first_dense(num_tokens_main_model))
        if end > start:
            n -= (end - start) - sum(self._points(request_id, start, end))
        if apply_admission_cap and self.max_admission_blocks_per_request is not None:
            n = min(n, self.max_admission_blocks_per_request)
        return n

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        blocks = self.req_to_blocks[request_id]
        required = cdiv(num_tokens, self.block_size)
        first_dense = self._first_dense(num_tokens_main_model)
        if len(blocks) >= min(required, first_dense):  # no null block to place: check steps, short steps
            return super().allocate_new_blocks(request_id, num_tokens, num_tokens_main_model)
        assert request_id not in self._partial_hit_reqs, "the conv state has no partial hits"
        real = self._real(request_id, len(blocks), required, first_dense)
        fresh = iter(self.block_pool.get_new_blocks(sum(real)))
        # The null blocks are returned too: the worker appends what it gets to the request's row.
        new = [next(fresh) if r else self._null_block for r in real]
        blocks.extend(new)
        if self._record_new_block_ids:
            self.new_block_ids.extend(b.block_id for b in new if not b.is_null)
        return new

    def remove_skipped_blocks(self, request_id, processed_computed_tokens, num_prompt_tokens=None) -> None:
        # The base class walks down from the window and stops at the first null block; here null blocks lie between
        # real ones, so every index is visited once, from where the last call stopped.
        blocks = self.req_to_blocks.get(request_id)
        if not blocks:
            return
        end = min(self.get_num_skipped_tokens(processed_computed_tokens) // self.block_size, len(blocks))
        start = self._freed_to.get(request_id, 0)
        if end <= start:
            return
        freed = [b for b in reversed(blocks[start:end]) if not b.is_null]
        blocks[start:end] = [self._null_block] * (end - start)
        self._freed_to[request_id] = end
        if freed:
            self.block_pool.free_blocks(freed)

    def pop_blocks_for_free(self, request_id):
        self._freed_to.pop(request_id, None)
        REACH.pop(request_id, None)
        PLAIN.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)


KVCacheSpecRegistry.register(ConvTailSpec, ConvTailManager)


@dataclass
class InklingSconvMetadata(AttentionMetadata):
    block_table: torch.Tensor  # [num_reqs, max_blocks] physical blocks per request
    slot_mapping: torch.Tensor  # [T] int64 flat slot of each token (-1: skip)
    seq_idx: torch.Tensor  # [T] int32 token -> request
    query_start: torch.Tensor  # [T] int32 first x-row of each token's request


class NativeSconvMetadataBuilder(AttentionMetadataBuilder[InklingSconvMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        assert isinstance(kv_cache_spec, SlidingWindowSpec)
        # Persistent per-token buffers, so a captured graph keeps its pointers.
        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.seq_idx_buffer = torch.empty(max_num_tokens, dtype=torch.int32, device=device)
        self.query_start_buffer = torch.empty(max_num_tokens, dtype=torch.int32, device=device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InklingSconvMetadata:
        num_actual_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
        num_padded_tokens = common_attn_metadata.slot_mapping.shape[0]
        assert num_padded_tokens >= num_actual_tokens
        native_ops.seq_metadata(
            common_attn_metadata.query_start_loc,
            common_attn_metadata.num_reqs,
            num_actual_tokens,
            self.seq_idx_buffer,
            self.query_start_buffer,
            num_padded_tokens,
        )
        return InklingSconvMetadata(
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping[:num_padded_tokens],
            seq_idx=self.seq_idx_buffer[:num_padded_tokens],
            query_start=self.query_start_buffer[:num_padded_tokens],
        )


class NativeSconvBackend(AttentionBackend):
    """Backend of the conv-state cache: it only manages the cache; the
    convolution runs out-of-band."""

    @staticmethod
    def get_name() -> str:
        return "INKLING_SCONV_SWA"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError("the conv-state backend has no attention implementation")

    @staticmethod
    def get_builder_cls() -> type[NativeSconvMetadataBuilder]:
        return NativeSconvMetadataBuilder

    @classmethod
    def supported_kv_cache_layouts(cls):
        # The native short convolution addresses a block as [head][slot][1024];
        # vLLM's default preference puts the slots before the heads.
        from vllm.v1.kv_cache_layout import KVCacheLayout

        return (KVCacheLayout.LBHNC,)


class InklingConvState(nn.Module, AttentionLayerBase):
    """Per-decoder-layer owner of one sliding-window conv-state cache (the
    layout of vLLM's class of the same name)."""

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        kernel_size: int,
        prefix: str,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        # Bound to the manager's paged cache by bind_kv_cache.
        self.kv_cache = torch.tensor([])
        tp_size = get_tensor_model_parallel_world_size()
        assert tp_size <= num_kv_heads
        self.num_kv_heads = num_kv_heads // tp_size
        hidden_per_head = hidden_size // num_kv_heads
        # Per-head width: K + V + attention-output chunk + MLP-output chunk,
        # padded to a power of two so the conv page is a multiple of the
        # attention page.
        raw_head_size = 2 * head_dim + 2 * hidden_per_head
        self.head_size = 1 << (raw_head_size - 1).bit_length()
        self.sliding_window = kernel_size
        self.block_size = kernel_size
        # (offset, width) of each stream within a head: K, V, attention, MLP.
        self.stream_ranges: tuple[tuple[int, int], ...] = (
            (0, head_dim),
            (head_dim, head_dim),
            (2 * head_dim, hidden_per_head),
            (2 * head_dim + hidden_per_head, hidden_per_head),
        )
        vllm_config = get_current_vllm_config()
        self._dtype = vllm_config.model_config.dtype
        assert self._dtype == torch.bfloat16, "the conv-state cache is bf16 only"
        # The runner finds attention-like layers in the static forward context.
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def forward(self): ...

    @property
    def cache_block_size(self) -> int:
        if self.kv_cache.numel() > 0:
            return self.kv_cache.shape[2]
        return self.block_size

    def get_attn_backend(self) -> type[AttentionBackend]:
        return NativeSconvBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        kw = dict(
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=0,  # all four streams are packed into head_size
            dtype=self._dtype,
            sliding_window=self.sliding_window,
        )
        if not TAIL:
            return ConvStateSpec(**kw)
        return ConvTailSpec(**kw, retention_interval=vllm_config.cache_config.prefix_cache_retention_interval)
