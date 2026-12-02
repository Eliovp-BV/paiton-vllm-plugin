"""Images larger than vLLM's encoder budget (the profile run's 2,048-pixel square: 2,704 tokens) are scaled down to fit
instead of refused with HTTP 400; images that fit pass unchanged, so their tokens stay as in v1.3.0."""
import math

import unittest

import numpy as np
import pytest

pytest.importorskip("vllm")
from paiton_vllm_plugin.inkling2 import processing as P  # noqa: E402


def assert_logs():
    return unittest.TestCase().assertLogs("vllm.paiton.inkling2.image", "INFO")


def cells(a):
    return math.prod(P.Inkling2ImageProcessor.get_grid(a.shape[1], a.shape[0]))


def test_budget_is_the_profile_image():
    side = P.MAX_DUMMY_IMAGE_SIDE
    assert P.MAX_IMAGE_CELLS == math.prod(P.Inkling2ImageProcessor.get_grid(side, side)) == 2704


@pytest.mark.parametrize("w,h", [(840, 1280), (1680, 2560), (2048, 2048), (2080, 2080), (40, 108_160), (1, 1)])
def test_images_that_fit_pass_unchanged(w, h):
    a = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    assert cells(a) <= P.MAX_IMAGE_CELLS
    assert P.fit_image(a) is a


@pytest.mark.parametrize("w,h", [(4000, 3000), (3000, 4000), (3360, 5120), (2100, 2100), (16000, 400), (200_000, 3)])
def test_larger_images_are_scaled_down_to_fit(w, h):
    a = np.zeros((h, w, 3), dtype=np.uint8)
    a[: h // 2, : w // 2] = 255  # a corner, to see the content kept its place
    with assert_logs() as log:
        b = P.fit_image(a)
    assert log.output == [f"INFO:vllm.paiton.inkling2.image:[paiton.image] {w} x {h} image scaled to {b.shape[1]} x "
                          f"{b.shape[0]} to fit the 2704-token image budget"]
    assert b.dtype == np.uint8 and b.shape[2] == 3 and b.flags.c_contiguous
    assert cells(b) <= P.MAX_IMAGE_CELLS
    if min(w, h) >= 1000:  # ordinary photos: close to the budget, aspect ratio kept
        assert cells(b) >= 0.95 * P.MAX_IMAGE_CELLS
        assert abs(b.shape[1] / b.shape[0] - w / h) / (w / h) < 0.02
        assert b[: b.shape[0] // 4, : b.shape[1] // 4].min() > 200 and b[-5:, -5:].max() < 50
    out = P.Inkling2ImageProcessor().preprocess([a])
    assert out["vision_pixels"].shape[0] == cells(b) == int(out["vision_grid_thw"].prod())
