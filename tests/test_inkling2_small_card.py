import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from paiton_vllm_plugin.inkling2.cache_plan import cache_bytes

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('inkling2_server_small', ROOT / 'models/Inkling-2-Mini/server.py')
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
GIB = 2 ** 30


class Inkling2SmallCard(unittest.TestCase):
    def setUp(self):  # the main image's start, also inside the 3-bit image (its ENV sets PAITON_INK2_IMAGE=w3)
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop('PAITON_INK2_IMAGE', None)

    def host(self, avail_gib, gtt_total_gib, gtt_used_gib=0.0):
        """A fake host: /proc/meminfo and one AMD card's GTT counters."""
        folder = Path(tempfile.mkdtemp())
        (folder / 'meminfo').write_text(f'MemTotal: 32000000 kB\nMemAvailable: {int(avail_gib * 2 ** 20)} kB\n')
        (folder / 'mem_info_gtt_total').write_text(str(int(gtt_total_gib * GIB)))
        (folder / 'mem_info_gtt_used').write_text(str(int(gtt_used_gib * GIB)))
        return [mock.patch.object(server, 'MEMINFO', folder / 'meminfo'),
                mock.patch.object(server, 'amd_cards', lambda: [folder]), mock.patch.object(server, 'EXPERT_POOL', True)]

    def run_small(self, patches, *args):
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return server.small_card(*args)

    def test_free_vram_skips_integrated_gpus(self):
        sysfs, dri = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        cards = []
        for node, total, used in (('renderD128', 0.5, 0.2), ('renderD129', 31.86, 0.06), ('renderD130', 15.9, 0.3)):
            dev = sysfs / node / 'device'
            dev.mkdir(parents=True)
            (dev / 'mem_info_vram_total').write_text(str(int(total * GIB)))
            (dev / 'mem_info_vram_used').write_text(str(int(used * GIB)))
            cards.append(dev)
        (dri / 'renderD128').touch()
        (dri / 'renderD129').touch()
        with mock.patch.object(server, 'amd_cards', lambda: cards):
            self.assertAlmostEqual(server.card_free_gib(dri), 31.8, places=2)  # the iGPU and the unmapped card ignored
            (dri / 'renderD130').touch()
            self.assertAlmostEqual(server.card_free_gib(dri), 15.6, places=2)

    def test_without_the_pool_it_stops_with_the_plan(self):
        with self.assertRaises(SystemExit) as stop, mock.patch.object(server, 'EXPERT_POOL', False):
            server.small_card(15.9, 32768, True, False, 'bf16')
        self.assertIn('16 GB profile', str(stop.exception))
        self.assertIn('not released yet', str(stop.exception))

    @mock.patch.object(server, 'V130_CHUNK', 256)  # the plan table's 256 prompt tokens per forward (the step without ConvTail)
    @mock.patch.dict(os.environ, {'PAITON_INK2_POOL_TAIL': '0'})  # the shipped conv rule: these numbers are from it
    def test_dflash2_drafter_takes_its_size_and_its_cache_from_the_pool(self):
        own = float(self.run_small(self.host(28, 15.6), 15.9, 32768, True, False, 'bf16')[1]['PAITON_INK2_EXPERT_POOL_GIB'])
        other = float(self.run_small(self.host(28, 15.6), 15.9, 32768, 'dflash2', False, 'bf16')[1]['PAITON_INK2_EXPERT_POOL_GIB'])
        self.assertAlmostEqual(own - other, server.DFLASH2_GIB - server.DRAFTER_GIB
                               + (cache_bytes(32768, 1, 256, drafter='dflash2') - cache_bytes(32768, 1, 256, drafter=True)) / GIB,
                               delta=0.011)

    @mock.patch.object(server, 'V130_CHUNK', 256)  # the plan table's 256 prompt tokens per forward (the step without ConvTail)
    @mock.patch.dict(os.environ, {'PAITON_INK2_POOL_TAIL': '0'})  # the shipped conv rule: these numbers are from it
    def test_pool_matches_the_plan_table(self):
        # PLAN.md section 1: a 15.9 GiB card keeps 9.39 GiB of experts at 32K and 8.26 at 64K with the drafter; since
        # 1 Dec 2026 the plan also hands the pool what the step workspace of 256 rows and the free target leave
        for context, pool in ((32768, 9.39), (65536, 8.26)):
            pool += server.SMALL_UNCLAIMED_GIB - server.step_ws_gib(256) - server.SMALL_FREE_GIB
            args, env, note = self.run_small(self.host(28, 15.6), 15.9, context, True, False, 'bf16')
            self.assertAlmostEqual(float(env['PAITON_INK2_EXPERT_POOL_GIB']), pool, delta=0.02)
            self.assertEqual(env['PAITON_INK2_KV'], 'bf16')  # its own format, not the 32 GB default
            self.assertEqual(args[args.index('--max-model-len') + 1], str(context))
        self.assertIn('hit rate 0.9', self.run_small(self.host(28, 15.6), 15.9, 32768, True, False, 'bf16')[2])

    @mock.patch.object(server, 'V130_CHUNK', 256)  # the plan table's 256 prompt tokens per forward (the step without ConvTail)
    @mock.patch.dict(os.environ, {'PAITON_INK2_POOL_TAIL': '0'})  # the shipped conv rule: these numbers are from it
    def test_arguments_and_environment(self):
        args, env, _ = self.run_small(self.host(28, 15.6), 15.9, 32768, True, False, 'bf16')
        self.assertEqual(args[args.index('--max-num-seqs') + 1], '1')
        self.assertEqual(args[args.index('--max-num-batched-tokens') + 1], '256')
        self.assertEqual(json.loads(args[args.index('--limit-mm-per-prompt') + 1]), {'image': 0})
        self.assertGreater(int(args[args.index('--kv-cache-memory-bytes') + 1]), 1.8 * GIB)
        self.assertEqual((env['HSA_USERPTR_FOR_PAGED_MEM'], env['PAITON_INK2_HOST_EMBED'], env['PAITON_INK2_POOL_TAIL']), ('0', '1', '0'))
        vision, venv, _ = self.run_small(self.host(28, 15.6), 15.9, 32768, True, True, 'bf16')
        self.assertNotIn('--limit-mm-per-prompt', vision)
        self.assertAlmostEqual(float(env['PAITON_INK2_EXPERT_POOL_GIB']) - float(venv['PAITON_INK2_EXPERT_POOL_GIB']),
                               server.VISION_GIB, delta=0.011)

    def test_dry_run_prints_the_plan_on_any_host(self):
        import contextlib
        import io
        import os
        import sys
        patches = self.host(28, 15.6)[:2]  # the pool flag stays False: a dry run plans without it
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        out = io.StringIO()
        with mock.patch.object(sys, 'argv', ['server.py', '--dry-run', '15.9']), mock.patch.dict(os.environ), \
                contextlib.redirect_stdout(out):
            server.main()
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertIn('16 GB profile: 15.9 GiB free VRAM', lines[0]['card_profile'])
        argv = lines[1]['command']
        self.assertEqual(argv[len(argv) - argv[::-1].index('--max-model-len')], '65536')  # the profile's, last wins
        self.assertEqual(lines[2]['environment']['PAITON_INK2_HOST_EMBED'], '1')

    def test_refuses_a_host_that_cannot_pin_the_copies(self):
        for avail, gtt in ((16, 15.6), (28, 9.0)):  # 16 GB host; GTT already in use: short even with 10 layers whole
            with self.assertRaises(SystemExit) as stop:
                self.run_small(self.host(avail, gtt), 15.9, 32768, True, False, 'bf16')
            self.assertIn('pinned host memory', str(stop.exception))

    def test_a_short_host_keeps_whole_layers_on_the_card(self):
        cases = ((64, 32.0, None), (28, 15.6, '13'), (28, 15.0, '13,10'), (28, 13.0, '13,10,15,6,7,11'))
        for avail, gtt, layers in cases:  # a 64 GB host pins all; 32 GB hosts (GTT = half the RAM) keep 1 to 6 whole
            args, env, note = self.run_small(self.host(avail, gtt), 15.9, 32768, True, False, 'bf16')
            self.assertEqual(env.get('PAITON_INK2_POOL_RESIDENT'), layers)
            pinned = server.EXPERTS_GIB + server.EMBED_GIB - (len(layers.split(',')) if layers else 0) * server.LAYER_GIB
            self.assertLessEqual(pinned, min(avail - server.SERVER_HOST_GIB, gtt) - server.PIN_MARGIN_GIB)
            self.assertEqual('kept whole' in note, layers is not None)
        planned = server.small_card(15.9, 32768, True, False, 'bf16', need_pool=False, host=(26, 15.5))[1]
        self.assertEqual(planned['PAITON_INK2_POOL_RESIDENT'], '13')  # --plan-host: a 32 GB host, this host unread

    def dry_run(self, *argv):
        import contextlib
        import io
        import os
        import sys
        out = io.StringIO()
        with mock.patch.object(sys, 'argv', ['server.py', '--dry-run', *argv, '--plan-host', '64,32']), \
                mock.patch.dict(os.environ), contextlib.redirect_stdout(out):
            os.environ.pop('PAITON_INK2_KV', None)
            server.main()
        return {k: v for line in out.getvalue().splitlines() for k, v in json.loads(line).items()}

    def test_the_profile_follows_the_free_vram(self):
        edge = server.pool_gib(0.0, 32768, server.FULL_CHUNK, 'dflash2', True, 'kv4')[0]
        # the free VRAM at which every expert fits the 32 GB path's setting (2,048-token steps) under its 1 GiB cap
        edge = server.EXPERTS_GIB - edge + server.VRAM_HEADROOM_MIB / 1024
        self.assertTrue(25.0 < edge < 26.0)
        for free, pool in ((11.5, True), (15.9, True), (19.5, True), (23.5, True), (edge - 0.05, True),
                           (edge + 0.05, False), (31.8, False)):
            plan = self.dry_run(str(free))
            self.assertEqual('card_profile' in plan, pool, free)
            env, argv = plan['environment'], plan['command']
            self.assertEqual(env['PAITON_INK2_KV'], 'kv4')  # format 4 on both paths unless --kv-cache picks another
            last = argv[len(argv) - argv[::-1].index('--max-num-batched-tokens')]
            self.assertEqual(last, str(server.SMALL_CHUNK if pool else server.FULL_CHUNK))
            self.assertEqual('PAITON_INK2_EXPERT_POOL_GIB' in env, pool)
            self.assertEqual(env['PAITON_VRAM_HEADROOM_MIB'], str(server.SMALL_HEADROOM_MIB if pool else server.VRAM_HEADROOM_MIB))
        self.assertEqual(self.dry_run('15.9', '--kv-cache', 'bf16')['environment']['PAITON_INK2_KV'], 'bf16')
        # --fast counts its own 4,096-token steps: a 32 GB card keeps it, a card with 28 GiB free stops before the download
        self.assertNotIn('card_profile', self.dry_run('31.8', '--fast'))
        with self.assertRaises(SystemExit):
            self.dry_run('28.0', '--fast')

    def test_the_pool_path_keeps_its_libraries(self):
        import os
        names = {n: f'/opt/paiton/inkling2/lib/{n.lower()}.so' for n in server.POOL_LIBS}
        with mock.patch.dict(os.environ, names):
            small, full = self.dry_run('15.9')['environment'], self.dry_run('31.8')['environment']
            with mock.patch.dict(os.environ, PAITON_INK2_MOE_SO='/mine/moe.so'):
                own = self.dry_run('15.9')['environment']
        for name, path in names.items():
            self.assertEqual(small[name], path.replace('/lib/', '/lib-16gb/'))
            self.assertEqual(full[name], path)
        self.assertEqual(own['PAITON_INK2_MOE_SO'], '/mine/moe.so')  # `docker run -e` wins

    def test_prefill_chunk_option(self):
        default = self.dry_run('15.9')
        long = self.dry_run('15.9', '--prefill-chunk', '1024')
        pools = [float(p['environment']['PAITON_INK2_EXPERT_POOL_GIB']) for p in (default, long)]
        self.assertAlmostEqual(pools[1] - pools[0], 0.22, delta=0.02)  # 1,280 rows: 0.12 GiB more workspace, 0.10 more cache
        argv = long['command']
        self.assertEqual(argv[len(argv) - argv[::-1].index('--max-num-batched-tokens')], '1024')

    def test_the_pool_counts_the_chunk_window_cache(self):
        a, ca = server.pool_gib(15.9, 32768, 256, 'dflash2', False, 'bf16')
        b, cb = server.pool_gib(15.9, 32768, 512, 'dflash2', False, 'bf16')
        self.assertAlmostEqual(ca, 1.70, delta=0.01)  # vLLM asked for 1.70 / 2.17 GiB at chunk 256 / 512 (c14, 26 Nov)
        self.assertAlmostEqual(cb, 2.17, delta=0.01)
        self.assertAlmostEqual(a - b, cb - ca, places=6)

    def test_refuses_a_context_that_leaves_no_pool(self):
        with self.assertRaises(SystemExit) as stop:
            self.run_small(self.host(28, 15.6), 15.9, 327680, True, False, 'bf16')
        self.assertIn('shorter --max-model-len', str(stop.exception))


if __name__ == '__main__':
    unittest.main()
