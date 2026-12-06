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


class PromptLogprobRows(unittest.TestCase):
    def test_slices_match_one_call(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch not installed')
        import types
        calls = []

        def original(ids, hs, logits_fn, k, mode='raw_logprobs'):
            calls.append(ids.shape[0])
            logits = logits_fn(hs)
            top = torch.topk(logits, k, dim=-1)
            return ids.unsqueeze(-1), top.values, (logits > logits.gather(-1, ids.unsqueeze(-1))).sum(-1)

        mod = types.SimpleNamespace(compute_prompt_logprobs_with_chunking=original)
        os.environ['PAITON_PROMPT_LOGPROB_ROWS'] = '4'
        try:
            cap.install_prompt_logprob_rows(mod)
            cap.install_prompt_logprob_rows(mod)  # second install is a no-op
        finally:
            del os.environ['PAITON_PROMPT_LOGPROB_ROWS']
        w = torch.randint(-3, 4, (8, 16)).float()  # small integers: exact sums, so only the slicing is tested
        ids, hs = torch.randint(0, 16, (10,)), torch.randint(-3, 4, (10, 8)).float()
        got = mod.compute_prompt_logprobs_with_chunking(ids, hs, lambda h: h @ w, 3)
        calls.clear()
        want = original(ids, hs, lambda h: h @ w, 3)
        for g, x in zip(got, want):
            self.assertTrue(torch.equal(g, x))
        self.assertEqual(mod.compute_prompt_logprobs_with_chunking._paiton_rows, 4)

    def test_off(self):
        import types
        mod = types.SimpleNamespace(compute_prompt_logprobs_with_chunking=print)
        os.environ['PAITON_PROMPT_LOGPROB_ROWS'] = '0'
        try:
            cap.install_prompt_logprob_rows(mod)
        finally:
            del os.environ['PAITON_PROMPT_LOGPROB_ROWS']
        self.assertIs(mod.compute_prompt_logprobs_with_chunking, print)


if __name__ == '__main__':
    unittest.main()
