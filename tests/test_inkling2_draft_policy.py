import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'draft_policy', Path(__file__).parents[1] / 'paiton_vllm_plugin' / 'inkling2' / 'draft_policy.py')
dp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp)  # runs the module's own self-check


class DraftPolicyTest(unittest.TestCase):
    def test_history_moves_the_length(self):
        p = dp.Policy(7)
        start = p.lengths(['r'])[0]
        for _ in range(30):
            p.observe('r', 7, 7)  # every draft accepted: code being copied
        self.assertEqual(p.lengths(['r']), [7])
        for _ in range(30):
            p.observe('r', 7, 0)  # nothing accepted
        self.assertLessEqual(p.lengths(['r'])[0], 2)
        self.assertEqual(p.lengths(['new']), p.lengths(['other']))  # unseen requests start from the shared prior
        self.assertGreaterEqual(start, 4)

    def test_more_requests_fewer_drafts_and_bounds(self):
        p = dp.Policy(7)
        for n in range(1, 9):
            k = p.lengths([str(i) for i in range(n)])
            self.assertTrue(all(1 <= x <= 7 for x in k))
        self.assertGreaterEqual(p.lengths(['a'])[0], max(p.lengths(['a', 'b', 'c', 'd'])))
        self.assertEqual(dp.Policy(1).lengths(['a', 'b']), [1, 1])

    def test_censored_counts(self):
        p = dp.Policy(7)
        p.observe('r', 3, 3)  # all offered accepted: 3 reached, no failure seen
        self.assertEqual(p.stats['r'], [3.0, 3.0])
        p.observe('q', 3, 1)  # one accepted, the second tried and rejected
        self.assertEqual(p.stats['q'], [1.0, 2.0])
        p.forget({'q'})
        self.assertNotIn('r', p.stats)


if __name__ == '__main__':
    unittest.main()
