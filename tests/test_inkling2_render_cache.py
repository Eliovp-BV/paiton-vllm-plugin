"""render_cache.py: the Inkling renderer's encode_text memo for long message parts. Same ids as the plain encode, a new
list on every call, short parts not kept, the bound on held characters, and the patch on vLLM's renderer class."""
import os
import random
from unittest import mock

import pytest

from paiton_vllm_plugin.inkling2 import render_cache


def encode(text):
    return [ord(c) for c in text]  # a stand-in tokenizer: one id per character


def test_same_ids_new_lists_and_the_bound():
    calls = []
    cache = render_cache.PartCache(lambda t: calls.append(t) or encode(t), limit_chars=3 * 5000)
    rng = random.Random(0)
    texts = ["".join(rng.choice("abcdé日🙂") for _ in range(5000 + i)) for i in range(5)]
    short = "x" * (render_cache.MIN_CHARS - 1)
    for text in texts[:2] * 3 + [short, short]:
        ids = cache(text)
        assert ids == encode(text)
        ids.append(-1)  # a caller that changes its list does not change the cache
    assert calls.count(texts[0]) == 1 and calls.count(short) == 2  # long kept, short never
    for text in texts:
        assert cache(text) == encode(text)
    assert cache.chars <= cache.limit and len(cache.parts) == 2  # least recently used dropped
    assert list(cache.parts) == texts[3:]


def test_install_patches_the_renderer_once():
    inkling = pytest.importorskip("vllm.renderers.inkling")
    cls = inkling._HfBackedTmlTokenizer
    plain = cls.encode_text
    try:
        with mock.patch.dict(os.environ, PAITON_INK2_RENDER_CACHE_MCHARS="0"):
            render_cache.install()
            assert cls.encode_text is plain  # 0 = off
        render_cache.install()
        render_cache.install()
        tok = object.__new__(cls)
        tok._tokenizer = mock.Mock()
        tok._tokenizer.encode = mock.Mock(side_effect=lambda text, add_special_tokens: encode(text))
        long = "lorem ipsum " * 1000
        assert tok.encode_text(long) == tok.encode_text(long) == encode(long)
        assert tok._tokenizer.encode.call_count == 1
        assert tok.encode_text("short") == encode("short")
    finally:
        cls.encode_text = plain
        cls.__dict__.get("_paiton_part_cache") and delattr(cls, "_paiton_part_cache")
