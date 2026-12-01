# SPDX-License-Identifier: Apache-2.0
"""Token ids of long message parts, kept between turns (API process).

vLLM's Inkling renderer encodes every part of the conversation again on each turn: 1.95-2.29 s per turn at 1.25M
tokens (CPU, v1.3.0 image, 1 Dec 2026). It encodes each part on its own (`encode_text(text)` = the tokenizer's encode
without special tokens), so the ids of a part depend on its text only, and a memo keyed by the text is exact. Parts of
MIN_CHARS or more are kept, least recently used dropped first once the texts held pass PAITON_INK2_RENDER_CACHE_MCHARS
million characters (default 64, about 0.1 GiB of host memory with their ids; 0 = off).
"""

import os
import threading
from array import array
from collections import OrderedDict

MIN_CHARS = 4096


class PartCache:
    def __init__(self, encode, limit_chars: int) -> None:
        self.encode, self.limit = encode, limit_chars
        self.parts: OrderedDict[str, array] = OrderedDict()
        self.chars = self.hits = self.misses = 0
        self.lock = threading.Lock()

    def __call__(self, text: str) -> list[int]:
        if len(text) < MIN_CHARS or len(text) > self.limit:
            return self.encode(text)
        with self.lock:
            ids = self.parts.get(text)
            if ids is not None:
                self.parts.move_to_end(text)
                self.hits += 1
                return ids.tolist()  # a new list each time: callers may change theirs
        ids = self.encode(text)
        with self.lock:
            if text not in self.parts:
                self.parts[text] = array("i", ids)
                self.chars += len(text)
                self.misses += 1
                while self.chars > self.limit:
                    old, _ = self.parts.popitem(last=False)
                    self.chars -= len(old)
        return ids


def install() -> None:
    limit = int(float(os.environ.get("PAITON_INK2_RENDER_CACHE_MCHARS", "64")) * 1_000_000)
    if limit <= 0:
        return
    try:
        from vllm.renderers import inkling
    except ImportError:  # a vLLM without the Inkling renderer
        return
    cls = inkling._HfBackedTmlTokenizer
    if getattr(cls, "_paiton_part_cache", False):
        return
    plain = cls.encode_text

    def encode_text(self, text: str) -> list[int]:
        cache = self.__dict__.get("_paiton_parts")
        if cache is None:  # one cache per tokenizer object
            cache = self.__dict__["_paiton_parts"] = PartCache(lambda t: plain(self, t), limit)
        return cache(text)

    cls.encode_text, cls._paiton_part_cache = encode_text, True
