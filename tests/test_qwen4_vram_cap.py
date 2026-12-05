import importlib.util
import os
import unittest
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / 'models/Qwen4-35B-A3B/runtime/paiton_q4_vram_cap.py'
_s = importlib.util.spec_from_file_location('paiton_q4_vram_cap', _p)
cap = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cap)
GIB = 1 << 30


class VramCap(unittest.TestCase):
    def test_fraction_leaves_headroom(self):
        self.assertAlmostEqual(cap.cap_fraction(GIB, 20 * GIB, 10 * GIB, 32 * GIB), 29 / 32)

    def test_off_or_too_little_free(self):
        self.assertIsNone(cap.cap_fraction(0, 20 * GIB, 10 * GIB, 32 * GIB))
        self.assertIsNone(cap.cap_fraction(GIB, 20 * GIB, GIB, 32 * GIB))

    def test_never_raises_the_launcher_fraction(self):
        self.assertEqual(cap.lower_only(0.97, 0.95), 0.95)
        self.assertEqual(cap.lower_only(0.90, 0.95), 0.90)

    def test_reads_launcher_fraction(self):
        os.environ['PYTORCH_ALLOC_CONF'] = 'max_split_size_mb:64,per_process_memory_fraction:0.95'
        self.assertEqual(cap.launcher_fraction(), 0.95)


if __name__ == '__main__':
    unittest.main()
