"""Qwen4-35B-A3B runtime plugin paiton_q4_detok (models/Qwen4-35B-A3B/runtime/paiton_q4_detok.py): the detokenizer
stream primed with vLLM PR #67153's prompt tail streams the same text as the stream primed with the whole prompt.
Prompts: multilingual text in a chat-like frame, random words, uniform random ids, text cut inside multi-byte
characters; continuations: text tokens, random ids, emoji / CJK pieces; skip_special_tokens on and off; vLLM's
reset on an invalid prefix included. The tokenizer comes from PAITON_TEST_Q4_TOKENIZER (a tokenizer.json); skipped
without it. Drop with the plugin once the image's vLLM has #67153."""
import importlib.util
import os
import random
from pathlib import Path

import pytest

tokenizers = pytest.importorskip("tokenizers")
PATH = Path(__file__).parents[1] / "models/Qwen4-35B-A3B/runtime/paiton_q4_detok.py"
TOKENIZER = os.environ.get("PAITON_TEST_Q4_TOKENIZER")
pytestmark = pytest.mark.skipif(not TOKENIZER or not Path(TOKENIZER).is_file(), reason="no Qwen4 tokenizer.json")
TEXTS = ["The quick brown fox jumps over the lazy dog. ", "def f(x):\n    return {k: v for k, v in x.items() if v}\n",
         "机器学习是人工智能的一个分支。", "東京は日本の首都です。ラーメンが好き！", "한국어 텍스트와 숫자 12345 ", "مرحبا بالعالم، كيف حالك؟ ",
         "Emoji 👩‍👩‍👧‍👦 🇧🇪 🧑🏽‍💻 ✨🔥 ", "Ünïcödé àccents ñ ß ø œ ", "数学 ∑∫√π≈≠ ∀x∈ℝ ", "\t\n  spaces   and\ttabs\n\n",
         "<think>\n\n</think>\n\n", "JSON {\"a\": [1, 2.5, null], \"b\": \"x\\u00e9\"} "]
WORDS = ("alpha", "river", "stone", "seven", "green", "window", "paper", "north", "engine", "cloud", "market", "silver")


def plugin():
    spec = importlib.util.spec_from_file_location("paiton_q4_detok_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def streamed(tok, prime, cont, skip):  # FastIncrementalDetokenizer._protected_step
    ds = tokenizers.decoders.DecodeStream(ids=prime, skip_special_tokens=skip)
    out = []
    for n in cont:
        try:
            out.append(ds.step(tok, n))
        except (OverflowError, TypeError):
            out.append("<none>")
        except Exception as e:
            assert str(e).startswith("Invalid prefix encountered"), e
            ds = tokenizers.decoders.DecodeStream(skip_special_tokens=skip)
            out.append("<reset>" + str(ds.step(tok, n)))
    return out


def test_tail_seed_streams_like_the_whole_prompt():
    seed_of = plugin().get_decode_stream_seed
    tok = tokenizers.Tokenizer.from_file(TOKENIZER)
    vocab = tok.get_vocab_size(with_added_tokens=True)
    special = sorted(tok.get_added_tokens_decoder())
    r = random.Random(20261207)
    used = 0
    for _ in range(1500):
        k = r.randrange(4)
        if k == 0:
            p = tok.encode("<|im_start|>user\n" + "".join(r.choice(TEXTS) for _ in range(r.randrange(1, 60)))
                           + r.choice(["<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", ""])).ids
        elif k == 1:
            p = tok.encode(" ".join(r.choice(WORDS) + str(r.randrange(1000)) for _ in range(r.randrange(1, 900)))).ids
        elif k == 2:
            p = [r.randrange(vocab) for _ in range(r.randrange(1, 400))]
        else:
            ids = tok.encode("".join(r.choice(TEXTS) for _ in range(r.randrange(1, 30)))).ids
            p = ids[:r.randrange(1, len(ids) + 1)] + ([r.choice(special)] if r.random() < 0.3 else [])
        c = r.randrange(3)
        cont = (tok.encode("".join(r.choice(TEXTS) for _ in range(8))).ids[:64] if c == 0 else
                [r.randrange(vocab) for _ in range(64)] if c == 1 else
                tok.encode("".join(r.choice(["👩‍👩‍👧‍👦", "🇧🇪", "机器", "学习", "ラーメン", "🧑🏽‍💻", "ß", "∑∫"]) for _ in range(40))).ids[:64])
        skip = r.random() < 0.5
        seed = seed_of(tok, p, skip)
        used += seed is not p
        assert seed == p[len(p) - len(seed):]
        assert streamed(tok, seed, cont, skip) == streamed(tok, p, cont, skip), (len(p), len(seed), skip)
    assert used > 1000  # the tail is taken for most prompts
