"""vLLM overlay (models/Inkling-2-Mini/vllm-overlays/vllm/v1/engine/detokenizer.py): backport of vLLM PR #67153 (merged
19 Nov 2026, da7acd6f), "Seed the fast detokenizer with a prompt tail, not the full prompt". The first output token no
longer decodes the whole prompt in the API process (Inkling: 95 ms per turn at 248K prompt ids, 377 ms at 1.24M).
With the Inkling tokenizer: the text streamed for the next tokens is the same with the seed as with the full prompt,
at many cut points of a text with multi-byte characters, with and without special tokens skipped. The tokenizer comes
from PAITON_TEST_INK2_TOKENIZER (a tokenizer.json); the test is skipped without it. Drop with the overlay."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("vllm")
tokenizers = pytest.importorskip("tokenizers")
PATH = Path(__file__).parents[1] / "models/Inkling-2-Mini/vllm-overlays/vllm/v1/engine/detokenizer.py"
TOKENIZER = os.environ.get("PAITON_TEST_INK2_TOKENIZER")
pytestmark = pytest.mark.skipif(not TOKENIZER or not Path(TOKENIZER).is_file(), reason="no Inkling tokenizer.json")

TEXT = ("def déjà_vu(x):\n    return f'{x} → ünïcödé 日本語 테스트 🙂🚀 ' * 3  # naïve café\n" * 40
        + "Ελληνικά, русский, עברית, العربية, हिन्दी, 中文。 Emoji 👩‍💻 and ZWJ.\n" * 40
        + "Rare: 𓀀𓁐 𒀭 𐎀 ꙮ ༀ ᚠᛇ 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 🫠🫨🪿 鿿 㐀 𠀀 𪛖.\n" * 20)  # split into byte tokens


def overlay():
    spec = importlib.util.spec_from_file_location("paiton_detok_overlay", PATH)
    module = importlib.util.module_from_spec(spec)
    was, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in the overlay folder
    spec.loader.exec_module(module)
    sys.dont_write_bytecode = was
    return module


def streamed(tok, seed, rest, skip):
    stream = tokenizers.decoders.DecodeStream(ids=seed, skip_special_tokens=skip)
    return [stream.step(tok, t) for t in rest]


def test_seed_streams_like_the_full_prompt():
    seed_of = overlay().get_decode_stream_seed
    tok = tokenizers.Tokenizer.from_file(TOKENIZER)
    ids = tok.encode(TEXT, add_special_tokens=False).ids
    special = tok.token_to_id("<|im_start|>") or 0
    cuts = range(1, len(ids) - 12)  # every cut, so prompts that end inside a multi-byte character are in
    checked = 0
    for skip in (True, False):
        for cut in cuts:
            prompt, rest = ids[:cut] + ([special] if cut % 7 == 0 else []), ids[cut:cut + 12]
            seed = seed_of(tok, prompt, skip)
            assert seed == prompt[len(prompt) - len(seed):]  # a tail of the prompt
            assert streamed(tok, seed, rest, skip) == streamed(tok, prompt, rest, skip), (skip, cut)
            checked += 1
    assert checked >= 400
    long = ids * 8
    assert len(seed_of(tok, long, True)) <= 256 + 3  # a long prompt gets a short seed
