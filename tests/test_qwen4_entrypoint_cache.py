import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / 'models/Qwen4-35B-A3B/container_entrypoint.py'
_s = importlib.util.spec_from_file_location('qwen4_entrypoint', _p)
ep = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ep)


class RuntimeCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.seed, self.cache = t / 'seed', t / 'cache'
        (self.seed / '3bit' / 'vllm').mkdir(parents=True)
        (self.seed / '3bit' / 'vllm' / 'graph').write_text('r2 graph')
        (self.seed / 'MANIFEST.sha256').write_text('aa  3bit/vllm/graph\nbb  4bit/vllm/graph\n')
        (self.cache / 'weights').mkdir(parents=True)
        (self.cache / 'weights' / 'w.safetensors').write_text('weights')
        self.folder = self.cache / 'runtime' / '3bit-fp8'
        os.environ['PAITON_CACHE_SEED'] = str(self.seed)

    def tearDown(self):
        os.environ.pop('PAITON_CACHE_SEED', None)
        self.tmp.cleanup()

    def run_cache(self, kv='fp8', dry_run=False):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ep.runtime_cache(self.cache, '3bit', kv, 'fp8', dry_run)
        return out.getvalue().rsplit(': ', 1)[-1].strip()

    def r1_folder(self):
        (self.folder / 'vllm').mkdir(parents=True)
        (self.folder / 'vllm' / 'old').write_text('r1 graph')
        (self.folder / '.paiton-seed').write_text('/opt/paiton/cache-seed/3bit\n')  # r1 / r2 marker: no id

    def test_new_folder_is_seeded_with_id(self):
        self.assertEqual(self.run_cache(), 'seeded')
        self.assertEqual((self.folder / 'vllm' / 'graph').read_text(), 'r2 graph')
        self.assertEqual((self.folder / '.paiton-seed-id').read_text().strip(), ep.seed_id(self.seed, '3bit'))

    def test_same_seed_is_left_alone(self):
        self.run_cache()
        (self.folder / 'vllm' / 'own').write_text('compiled later')
        self.assertEqual(self.run_cache(), 'warm')
        self.assertTrue((self.folder / 'vllm' / 'own').exists())

    def test_folder_of_another_image_is_reseeded(self):
        self.r1_folder()
        self.assertEqual(self.run_cache(), 'reseeded')
        self.assertFalse((self.folder / 'vllm' / 'old').exists())
        self.assertEqual((self.folder / 'vllm' / 'graph').read_text(), 'r2 graph')
        self.assertEqual((self.cache / 'weights' / 'w.safetensors').read_text(), 'weights')
        self.assertEqual(sorted(p.name for p in self.folder.parent.iterdir()), ['3bit-fp8'])
        self.assertEqual(self.run_cache(), 'warm')

    def test_seed_change_reseeds(self):
        self.run_cache()
        (self.seed / 'MANIFEST.sha256').write_text('cc  3bit/vllm/graph\nbb  4bit/vllm/graph\n')
        self.assertEqual(self.run_cache(), 'reseeded')

    def test_other_weight_set_change_keeps_folder(self):
        self.run_cache()
        (self.seed / 'MANIFEST.sha256').write_text('aa  3bit/vllm/graph\ndd  4bit/vllm/graph\n')
        self.assertEqual(self.run_cache(), 'warm')

    def test_dry_run_changes_nothing(self):
        self.r1_folder()
        self.assertEqual(self.run_cache(dry_run=True), 'reseeded')
        self.assertTrue((self.folder / 'vllm' / 'old').exists())

    def test_seed_off_and_other_kv_keep_folder(self):
        self.r1_folder()
        self.assertEqual(self.run_cache(kv='bf16'), 'empty')  # another folder (3bit-bf16), never seeded
        os.environ['PAITON_CACHE_SEED'] = 'off'
        self.assertEqual(self.run_cache(), 'warm')
        self.assertTrue((self.folder / 'vllm' / 'old').exists())


if __name__ == '__main__':
    unittest.main()
