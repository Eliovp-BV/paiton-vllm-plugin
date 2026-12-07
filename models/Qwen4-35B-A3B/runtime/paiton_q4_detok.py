# SPDX-License-Identifier: Apache-2.0
"""Detokenizer stream primed with a prompt tail (Qwen4-35B-A3B r2.1): a runtime backport of vLLM PR #67153 (merged
19 Nov 2026, da7acd6f), "Seed the fast detokenizer with a prompt tail, not the full prompt".

The image's vLLM primes tokenizers' DecodeStream with the whole prompt, and the stream's first step then decodes the
whole prompt to find where the new text starts: about 0.8 ms at 2K prompt tokens and 12-13 ms at 32K in the API server,
between the first sampled token and the first chunk the client gets. `get_decode_stream_seed` is the PR's rule, as the
Inkling-2-Mini overlay already ships it (models/Inkling-2-Mini/vllm-overlays/vllm/v1/engine/detokenizer.py). Here it
patches `FastIncrementalDetokenizer.__init__` from a vLLM general plugin (`paiton_q4_detok` in VLLM_PLUGINS): the API
server process loads general plugins in EngineArgs, before its output processor builds a detokenizer. Text identity
with the Qwen4 tokenizer: tests/test_q4_detok_seed.py. Drop when the image's vLLM has #67153.
"""

import logging

logger = logging.getLogger("vllm.paiton.q4.detok")

INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET = 5  # vllm.tokenizers.detokenizer_utils (the PR reads it there)
# A UTF-8 character spans at most 4 bytes and byte-level / byte-fallback tokens carry at least one byte each, so a
# window starting inside a character reaches the character's first byte within 3 more tokens.
_MAX_UTF8_SEED_EXTENSION = 3
# Bounds the walk over prompt tokens that decode to no text (e.g. long runs of skipped special tokens); such prompts
# are seeded with the full prompt.
_MAX_SEED_WINDOW = 256


def get_decode_stream_seed(tokenizer, prompt_token_ids, skip_special_tokens):
    """The prompt suffix that primes a DecodeStream (vLLM PR #67153). A tail reproduces the first delta exactly if it
    holds INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET tokens that decode to text on their own and its text does not end
    in U+FFFD; if the prompt itself ends in U+FFFD the full prompt is used."""
    if not prompt_token_ids:
        return prompt_token_ids
    start = len(prompt_token_ids)
    min_start = max(0, start - _MAX_SEED_WINDOW)
    needed = INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET
    for _ in range(_MAX_UTF8_SEED_EXTENSION + 1):
        while start > min_start and needed > 0:
            start -= 1
            if tokenizer.decode([prompt_token_ids[start]], skip_special_tokens=skip_special_tokens):
                needed -= 1
        if needed > 0:
            break
        window = prompt_token_ids[start:]
        text = tokenizer.decode(window, skip_special_tokens=skip_special_tokens)
        if not text.endswith("�"):
            return window
        needed = 1
    return prompt_token_ids


def register():
    try:
        import msgspec
        from vllm.v1.engine import detokenizer as d
    except Exception as e:  # no vLLM in this process: nothing to patch
        logger.debug("paiton_q4_detok: not installed (%s)", e)
        return
    cls = d.FastIncrementalDetokenizer
    if getattr(cls, "_paiton_q4_detok", False):
        return
    orig_init = cls.__init__

    def __init__(self, tokenizer, request):
        params, ids = request.sampling_params, request.prompt_token_ids
        seed = get_decode_stream_seed(tokenizer._tokenizer, ids, params.skip_special_tokens) if params else ids
        orig_init(self, tokenizer, request if seed is ids else msgspec.structs.replace(request, prompt_token_ids=seed))

    cls.__init__ = __init__
    cls._paiton_q4_detok = True
    logger.info("paiton_q4_detok: detokenizer streams primed with a prompt tail (vLLM PR #67153 rule)")
