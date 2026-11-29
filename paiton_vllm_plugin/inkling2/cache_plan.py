# SPDX-License-Identifier: Apache-2.0
"""Cache budget of Inkling 2 Mini under vLLM 0.32, for the launcher.

Only the 8 full-attention visits (layers 5, 11, 17, 23; 11 and 17 run three
times) keep keys and values for the whole context. The 40 window visits stop at
1,024 tokens plus the tokens in flight. The 48 conv states hold the last tokens
of a step and the resume points vLLM can hash (`conv_blocks`).
The drafter adds two window layers and one full layer (whole context, or a
window with PAITON_INK2_DRAFT_WINDOW). A DFlash2 draft (`drafter="dflash2"`)
adds a bucket of its own: five layers with a 2,048-token window and three
unused caches of the same spec, eight like the full visits, so that vLLM pads
no group. vLLM's own "GPU KV cache size" line is
concurrency times max_model_len and must not be read as a cost per token.

This follows vLLM 0.32's hybrid allocator (`kv_cache_utils.
_get_kv_cache_groups_uniform_page_size`): layers of one spec form a bucket;
pages are raised to the largest page (packed full visits get larger blocks);
every bucket is cut into groups of the smallest bucket's layer count (padding
the last group); one pool block backs one page of every layer of a group. The
window admission rule is `SlidingWindowSpec.max_admission_blocks_per_request`.
Checked against vLLM's own numbers: 32.49 GiB for 1,000,000 tokens at 2,048
tokens in flight (a refused start without drafter), 206,637 tokens in 8.3 GiB
with the drafter (image c6).
"""

FULL_VISITS, WINDOW_VISITS, CONV_STATES = 8, 40, 48
KV_BYTES = 2 * 8 * 128 * 2  # K and V, 8 heads x 128, bf16: one visit, one token
CONV_BYTES = 8 * 1024 * 2  # conv state of one visit and token (832 values padded to 1,024 per head group)
# Bytes per token of one full visit by cache format (native_attention.KV_FORMATS; kv4 = notes/KV-LAYOUT.md format 4).
FULL_BYTES = {"bf16": KV_BYTES, "fp8": 2048, "kv4": 1056}
PER_CONTEXT_TOKEN = FULL_VISITS * KV_BYTES  # 32,768 (bf16, no drafter)
WINDOW, CONV_WINDOW, BLOCK = 1024, 4, 16
KEEP_TOKENS = 64  # the conv states keep a resume point at every multiple of this: vLLM's hit alignment with the kv4 cache
CHECK_FLIGHT = 64  # shortcut: tokens of check steps in flight that the pool size counts (two steps of 31 drafts); raise it with longer drafts


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def conv_blocks(flight: int, window: int = CONV_WINDOW, block: int = CONV_WINDOW, extra: int = 0,
                retention: int | None = 0) -> int:
    """Pool blocks the conv state of one running request holds at most (`amd/conv_state.ConvTailManager`): its resume
    points among the tokens in flight (two blocks each with a draft model), the last tokens of three steps (two in
    flight; the one before them is freed a step late), and every block of check steps and draft slots. Resume
    points by vLLM's `prefix_cache_retention_interval`: 0 (its default, what the launcher starts) = the two replay
    boundaries and a shared-prefix junction; an interval = one more per interval; None (dense) = one per KEEP_TOKENS.
    Never more than vLLM's rule for a window."""
    reach = window - 1 + extra
    point = _cdiv(reach, block) + 1
    segment = KEEP_TOKENS if retention is None else retention
    points = ((_cdiv(reach + flight, segment) + 1) * point if segment else 0) + (0 if retention is None else 3 * point)
    check = _cdiv(reach + min(flight, CHECK_FLIGHT), block) + 1
    return min(points + 3 * point + check, _cdiv(reach + flight, block) + 1)


def _buckets(kv: str, drafter: bool, draft_window: int | None):
    """(layers, page bytes at the spec's own block size, block size, window or None) per bucket."""
    full = [FULL_VISITS, FULL_BYTES[kv] * BLOCK, BLOCK, None]
    window = [WINDOW_VISITS, KV_BYTES * BLOCK, BLOCK, WINDOW]
    out = [full, window, [CONV_STATES, CONV_BYTES * CONV_WINDOW, CONV_WINDOW, CONV_WINDOW]]
    if drafter == "dflash2":
        out.append([FULL_VISITS, KV_BYTES * BLOCK, BLOCK, 2048])
    elif drafter:
        window[0] += 2  # the draft's local layers 0 and 2
        if draft_window == WINDOW:
            window[0] += 1
        elif kv == "bf16" and draft_window is None:
            full[0] += 1  # same spec as the target's full visits
        else:
            out.append([1, KV_BYTES * BLOCK, BLOCK, draft_window])
    return out


def plan(kv: str = "bf16", drafter: bool | str = False, draft_window: int | None = None, batched_tokens: int = 512,
         concurrent_batches: int = 2, conv_tail: bool = False) -> tuple[float, int, int, int]:
    """(bytes per context token, fixed bytes per running request, number of cache groups, bytes of one pool block).
    `concurrent_batches` is 2 with vLLM's async scheduling. vLLM 0.32 holds one pool block back (the block pool's null
    block) from both its capacity check and its auto-fit. `conv_tail`: the conv groups under ConvTailManager (what a
    launch without the expert pool serves). Without it: vLLM's window rule, the plan the 16 GB profile shipped with
    (the launcher's small_card sizes its cache and its expert pool from it; amd/conv_state.TAIL)."""
    buckets = _buckets(kv, drafter, draft_window)
    # The plugin declares whole 16-slot pages of the full visits that cover the largest page (format 4: 4 pages,
    # 67,584 bytes); vLLM pads the smaller pages (window and conv, 65,536) to it.
    page = _cdiv(max(b[1] for b in buckets), buckets[0][1]) * buckets[0][1]
    sizes = [b[0] for b in buckets]
    group = max(sizes) if max(sizes) < 1.5 * min(sizes) else min(sizes)
    flight = concurrent_batches * batched_tokens
    per_token, fixed_blocks, groups = 0.0, 0, 0
    for layers, own_page, block, window in buckets:
        block = block * (page // own_page)
        n = _cdiv(layers, group)
        groups += n
        if window is None:
            per_token += n * group * page / block
        elif window == CONV_WINDOW and conv_tail:
            fixed_blocks += n * conv_blocks(flight, window, block)
        else:
            fixed_blocks += n * (_cdiv(window - 1 + flight, block) + 1)
    return per_token, fixed_blocks * group * page, groups, group * page


def fixed_bytes(batched_tokens: int, concurrent_batches: int = 2, **kw) -> int:
    """Bytes one running request needs whatever its context: window caches including the tokens in flight, and
    conv states."""
    return plan(batched_tokens=batched_tokens, concurrent_batches=concurrent_batches, **kw)[1]


def cache_bytes(context_tokens: int, requests: int, batched_tokens: int, **kw) -> int:
    """Cache bytes for `context_tokens` in total over `requests` running requests."""
    per_token, fixed, _, null = plan(batched_tokens=batched_tokens, **kw)
    return int(per_token * context_tokens) + requests * fixed + null


def max_context_tokens(budget_bytes: int, requests: int, batched_tokens: int, **kw) -> int:
    """Context tokens (all requests together, whole blocks of 16) that fit `budget_bytes`."""
    per_token, fixed, _, null = plan(batched_tokens=batched_tokens, **kw)
    return max(0, int((budget_bytes - requests * fixed - null) // per_token) // 16 * 16)
