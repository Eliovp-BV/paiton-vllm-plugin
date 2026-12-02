from collections import namedtuple
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest import mock

Usage = namedtuple('Usage', 'total used free')

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'models/Inkling-2-Mini'
spec = importlib.util.spec_from_file_location('inkling2_server', FOLDER / 'server.py')
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


def w3x_folder(root, w3=range(24)):
    """A fake W3X folder (or snapshot of the 3-bit download): manifest.json and empty layer files."""
    head = dict(format='W3X', version=1, group=64, shapes=dict(w13=[2304, 2304], w2=[2304, 1152]))
    entries = [dict(layer=i, format='w3', file=f'layer_{i:02d}.safetensors', factor_stride=0) for i in w3]
    (Path(root) / 'manifest.json').write_text(json.dumps({**head, 'layers': entries}))
    for entry in entries:
        (Path(root) / entry['file']).write_bytes(b'')


class Inkling2Launcher(unittest.TestCase):
    def setUp(self):  # the main image's start, also inside the 3-bit image (its ENV sets PAITON_INK2_IMAGE=w3)
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop('PAITON_INK2_IMAGE', None)

    def test_lock_pins_one_revision_and_the_weights(self):
        lock = json.loads((FOLDER / 'checkpoint.lock.json').read_text())
        self.assertEqual(len(lock['revision']), 40)
        names = {item['name'] for item in lock['files']}
        self.assertLessEqual({'config.json', 'model-00001-of-00001.safetensors', 'mtp.safetensors'}, names)
        self.assertTrue(all(len(item['sha256']) == 64 and item['bytes'] > 0 for item in lock['files']))

    def test_user_arguments_come_last_so_they_override(self):
        argv = server.command('/checkpoint', '127.0.0.1', ['--max-num-seqs', '1'])
        self.assertEqual(argv[-2:], ['--max-num-seqs', '1'])
        self.assertEqual(argv[argv.index('--host') + 1], '127.0.0.1')
        self.assertIn('--enforce-eager', argv)
        self.assertEqual(argv[argv.index('--quantization') + 1], 'inkling2')

    def test_drafter_is_on_unless_switched_off(self):
        argv = server.command('/checkpoint')
        config = json.loads(argv[argv.index('--speculative-config') + 1])
        self.assertEqual((config['method'], config['num_speculative_tokens']), ('dspark', 7))
        self.assertEqual(config['num_speculative_tokens_per_batch_size'], [[1, 1, 5], [2, 4, 4]])
        self.assertNotIn('--speculative-config', server.command('/checkpoint', drafter=False))

    def test_launcher_and_image_agree(self):
        script, docker = (FOLDER / 'serve-docker.sh').read_text(), (FOLDER / 'Dockerfile').read_text()
        port = server.command('/checkpoint')[server.command('/checkpoint').index('--port') + 1]
        self.assertIn(f':{port}"', script)
        self.assertIn(f'EXPOSE {port}', docker)
        self.assertIn('GPU_MAX_HW_QUEUES=1', script)
        self.assertIn(json.loads((FOLDER / 'checkpoint.lock.json').read_text())['revision'], docker)

    def served(self, *arguments, library=True, prepare=None):
        """(speculative config or None, mocked prepare) of a launcher start with `arguments`."""
        prepare = prepare or mock.Mock(side_effect=lambda offline=False, verify=False, lock=server.LOCK:
                                       '/draft' if lock is not server.LOCK else '/checkpoint')
        with mock.patch.dict(os.environ, {server.DFLASH2_SO: __file__} if library else {}), \
                mock.patch.object(server, 'prepare', prepare), mock.patch.object(server, 'card_free_gib', return_value=None), \
                mock.patch.object(server, 'gpu_problem', return_value=None), \
                mock.patch.object(server.os, 'execv') as execv, mock.patch.object(server.sys, 'argv', ['server.py', *arguments]):
            if not library:
                os.environ.pop(server.DFLASH2_SO, None)
            server.main()
        if not execv.called:
            return None, prepare
        argv = execv.call_args.args[1]
        return (json.loads(argv[argv.index('--speculative-config') + 1]) if '--speculative-config' in argv else None), prepare

    def test_both_drafters_can_be_served_and_dflash2_is_the_default(self):
        entry = json.loads((FOLDER / 'checkpoint.lock.json').read_text())['drafters']['dflash2']
        self.assertEqual(len(entry['revision']), 40)
        self.assertTrue(all(len(item['sha256']) == 64 and item['bytes'] > 0 for item in entry['files']))
        self.assertEqual(server.DEFAULT_DRAFTER, 'dflash2')
        for arguments in ((), ('--drafter', 'dflash2')):
            config, prepare = self.served(*arguments)
            self.assertEqual((config['method'], config['model'], config['num_speculative_tokens']), ('dspark', '/draft', 7))
            self.assertEqual(config['num_speculative_tokens_per_batch_size'], [[1, 1, 7]])  # the draft policy's slots
            self.assertEqual(config['draft_sample_method'], 'probabilistic')  # sampled drafts at temperature above 0
            self.assertEqual([call.args[2:] for call in prepare.call_args_list], [(), (entry,)])
        config, prepare = self.served('--drafter', 'dspark')
        self.assertNotIn('draft_sample_method', config)  # the model's own drafter drafts greedily
        self.assertEqual(config, server.DRAFTER)
        self.assertNotIn('model', config)
        self.assertEqual(prepare.call_count, 1)  # the model's own drafter is in the checkpoint
        config, prepare = self.served('--no-drafter')
        self.assertIsNone(config)
        self.assertEqual(prepare.call_count, 1)

    def test_offline_verify_and_download_only_reach_the_drafter_files(self):
        entry = server.LOCK['drafters']['dflash2']
        config, prepare = self.served('--offline', '--verify')
        self.assertEqual([call.args for call in prepare.call_args_list], [(True, True), (True, True, entry)])
        config, prepare = self.served('--download-only')
        self.assertIsNone(config)  # nothing served
        self.assertEqual([call.args for call in prepare.call_args_list], [(False, False), (False, False, entry)])
        config, prepare = self.served('--download-only', '--drafter', 'dspark')
        self.assertEqual(prepare.call_count, 1)

    def test_offline_start_without_the_drafter_files_stops_with_the_way_out(self):
        def missing(offline=False, verify=False, lock=server.LOCK):
            if lock is not server.LOCK:
                raise FileNotFoundError('no snapshot')  # what huggingface_hub raises for a repository not in the cache
            return '/checkpoint'
        with self.assertRaises(SystemExit) as stop:
            self.served('--offline', prepare=mock.Mock(side_effect=missing))
        for part in ('--offline', 'DFlash2', '--drafter dspark', server.LOCK['drafters']['dflash2']['revision']):
            self.assertIn(part, str(stop.exception))
        with self.assertRaises(FileNotFoundError):  # online, the download's own error stays
            self.served(prepare=mock.Mock(side_effect=missing))

    def test_image_without_the_drafter_library_stops_before_vllm(self):
        with self.assertRaises(SystemExit) as stop:
            self.served(library=False)
        self.assertIn(server.DFLASH2_SO, str(stop.exception))
        self.assertEqual(self.served('--drafter', 'dspark', library=False)[0], server.DRAFTER)

    def test_prepare_checks_the_files_of_the_entry_it_is_given(self):
        entry = dict(model='someone/draft', revision='r' * 40, files=[dict(name='a.bin', bytes=3, sha256=hashlib.sha256(b'abc').hexdigest())])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'a.bin').write_bytes(b'abc')
            hub = mock.Mock(snapshot_download=mock.Mock(return_value=folder))
            with mock.patch.dict(sys.modules, {'huggingface_hub': hub}), mock.patch.dict(os.environ, {'XDG_CACHE_HOME': folder}):
                self.assertEqual(server.prepare(True, True, entry), Path(folder))
                self.assertEqual(hub.snapshot_download.call_args.args, ('someone/draft',))
                self.assertEqual(hub.snapshot_download.call_args.kwargs['revision'], 'r' * 40)
                self.assertTrue(hub.snapshot_download.call_args.kwargs['local_files_only'])
                (Path(folder) / 'a.bin').write_bytes(b'abd')
                with self.assertRaises(ValueError):
                    server.prepare(True, True, entry)

    def environment(self, *arguments, **preset):
        """The environment the launcher hands to vLLM for `arguments`, with `preset` already set by the user."""
        # no card: the profile of the host that runs the tests (a busy card looks like a 16 GB one) stays out
        preset = {server.DFLASH2_SO: __file__, **preset}  # the default drafter's library, as the image sets it
        with mock.patch.dict(os.environ, preset), mock.patch.object(server, 'prepare', return_value='/checkpoint'), \
                mock.patch.object(server, 'card_free_gib', return_value=None), \
                mock.patch.object(server, 'gpu_problem', return_value=None), \
                mock.patch.object(server.os, 'execv') as execv, \
                mock.patch.object(server.sys, 'argv', ['server.py', *arguments]):
            if 'PAITON_INK2_KV' not in preset:
                os.environ.pop('PAITON_INK2_KV', None)
            server.main()
            execv.assert_called_once()
            return dict(os.environ)

    def test_one_constant_sets_the_cache_format(self):
        self.assertEqual(server.KV_CACHE, 'kv4')  # the release default of the 32 GB build (25 Nov 2026)
        self.assertEqual(self.environment()['PAITON_INK2_KV'], server.KV_CACHE)
        for other in ('bf16', 'fp8', 'kv4'):
            with mock.patch.object(server, 'KV_CACHE', other):
                self.assertEqual(self.environment()['PAITON_INK2_KV'], other)

    def test_vram_cap_on_by_default_and_zero_switches_it_off(self):
        sys.path.insert(0, str(ROOT / 'paiton_vllm_plugin/inkling2'))
        try:
            import vram_cap  # the helpers alone: no vllm or torch on the host
        finally:
            sys.path.pop(0)
        self.assertEqual(self.environment()['PAITON_VRAM_HEADROOM_MIB'], '1024')
        gib, mib = 1 << 30, 1 << 20
        with mock.patch.dict(os.environ, PAITON_VRAM_HEADROOM_MIB='1024'):
            headroom = vram_cap.headroom_bytes()
        fraction = vram_cap.cap_fraction(headroom, reserved=28 * gib, free=2 * gib, total=32 * gib)
        self.assertEqual(round(fraction * 32 * gib), 29 * gib)
        self.assertIsNone(vram_cap.cap_fraction(headroom, reserved=31 * gib, free=512 * mib, total=32 * gib))
        self.assertEqual(vram_cap.lower_only(fraction, 0.5), 0.5)
        self.assertEqual(vram_cap.lower_only(fraction, 0.99), fraction)
        self.assertIsNone(vram_cap.physical_free_bytes(0, 3, 0, root='/nonexistent'))  # unreadable card: no cap
        with mock.patch.dict(os.environ, PAITON_VRAM_HEADROOM_MIB='0'):
            self.assertEqual(vram_cap.headroom_bytes(), 0)
            vram_cap.apply(None)  # off: returns before touching torch
        self.assertIsNone(vram_cap.cap_fraction(0, reserved=28 * gib, free=2 * gib, total=32 * gib))

    def test_every_cache_format_can_be_asked_for(self):
        for name in ('bf16', 'fp8', 'kv4'):
            self.assertEqual(self.environment('--kv-cache', name)['PAITON_INK2_KV'], name)
            self.assertEqual(self.environment(PAITON_INK2_KV=name)['PAITON_INK2_KV'], name)
            # the option wins over the environment
            self.assertEqual(self.environment('--kv-cache', name, PAITON_INK2_KV='bf16')['PAITON_INK2_KV'], name)
        with self.assertRaises(SystemExit), mock.patch.object(server.sys, 'stderr'):
            self.environment('--kv-cache', 'int4')

    def started(self, *arguments, prepare=None, **preset):
        """(vLLM argv, printed lines) of a launcher start; `preset` as `docker run -e`."""
        lines = []
        with mock.patch.dict(os.environ, {server.DFLASH2_SO: __file__, **preset}), \
                mock.patch.object(server, 'prepare', prepare or mock.Mock(return_value='/checkpoint')), \
                mock.patch.object(server, 'card_free_gib', return_value=None), \
                mock.patch.object(server, 'gpu_problem', return_value=None), \
                mock.patch.object(server.os, 'execv') as execv, \
                mock.patch('builtins.print', side_effect=lambda line, **_: lines.append(json.loads(line))), \
                mock.patch.object(server.sys, 'argv', ['server.py', *arguments]):
            for name in {*server.W3_FAST, *server.FAST_PATHS, 'PAITON_INK2_IMAGE'} - set(preset):
                os.environ.pop(name, None)  # the host's own environment stays out
            server.main()
        return next(line['command'] for line in lines if 'command' in line), lines  # also for --dry-run

    def test_draft_policy_leaves_seven_slots(self):
        def table(argv):
            return json.loads(argv[argv.index('--speculative-config') + 1])['num_speculative_tokens_per_batch_size']
        self.assertEqual(table(self.started(PAITON_INK2_DRAFT_POLICY='1')[0]), [[1, 1, 7]])
        self.assertEqual(table(self.started('--fast', PAITON_INK2_DRAFT_POLICY='1')[0]), [[1, 1, 7]])
        self.assertEqual(table(self.started(PAITON_INK2_DRAFT_POLICY='0')[0]), [[1, 1, 5], [2, 4, 4]])
        # --fast under the policy sets only its prefill chunk: the policy sizes the drafts (v1.3.0 named DRAFTS_1=4)
        _, lines = self.started('--fast', PAITON_INK2_DRAFT_POLICY='1')
        self.assertEqual(next(line['fast_profile'] for line in lines if 'fast_profile' in line),
                         {'PAITON_INK2_PREFILL_CHUNK': server.FAST['PAITON_INK2_PREFILL_CHUNK']})
        self.assertFalse([line for line in lines if 'note' in line])
        _, lines = self.started(PAITON_INK2_DRAFT_POLICY='1', PAITON_INK2_DRAFTS_1='4')  # set by hand: said, not used
        self.assertTrue([line for line in lines if 'DRAFTS_1' in line.get('note', '')])

    def test_gpu_problem_names_what_is_missing(self):
        with tempfile.TemporaryDirectory() as root:
            kfd, dri, sysfs = Path(root, 'kfd'), Path(root, 'dri'), Path(root, 'sys')
            dri.mkdir()
            dev = sysfs / 'renderD128' / 'device'
            dev.mkdir(parents=True)
            (dev / 'vendor').write_text('0x1002')
            with mock.patch.dict(os.environ, clear=False), mock.patch.object(server, 'amd_cards', lambda: [dev]):
                for name in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES'):
                    os.environ.pop(name, None)
                self.assertIn('kfd is missing', server.gpu_problem(dri, str(kfd)))
                kfd.touch()
                self.assertIn('no AMD render node', server.gpu_problem(dri, str(kfd)))
                (dri / 'renderD128').touch()
                self.assertIsNone(server.gpu_problem(dri, str(kfd)))
                os.environ['ROCR_VISIBLE_DEVICES'] = ''
                self.assertIn('ROCR_VISIBLE_DEVICES', server.gpu_problem(dri, str(kfd)))
        with mock.patch.object(server, 'gpu_problem', return_value='no GPU visible: test'), \
                mock.patch.object(server, 'prepare') as prepare, mock.patch.object(server.sys, 'argv', ['server.py']):
            with self.assertRaises(SystemExit) as stop:
                server.main()
        self.assertIn('no GPU visible', str(stop.exception))
        prepare.assert_not_called()  # before the download

    def test_fp8_prefill_needs_its_libraries(self):
        with tempfile.TemporaryDirectory() as lib:
            libs = {k: f'{lib}/{n}_gfx1201.so' for k, n in (('PAITON_INK2_OPS_SO', 'inkling2_ops'),
                                                             ('PAITON_INK2_MOE_SO', 'inkling2_moe'),
                                                             ('PAITON_INK2_ATTN_SO', 'inkling2_attn'))}
            with self.assertRaises(SystemExit) as stop:  # the 3-bit image: refused before the download
                self.started('--fp8-prefill', PAITON_INK2_IMAGE='w3', **libs)
            self.assertIn('3-bit image', str(stop.exception))
            with self.assertRaises(SystemExit) as stop:  # main image without the 8-bit files
                self.started('--fp8-prefill', **libs)
            self.assertIn('inkling2_moe_fp8_gfx1201.so', str(stop.exception))
            for path in libs.values():
                Path(path.replace('_gfx1201.so', '_fp8_gfx1201.so')).touch()
            argv, _ = self.started('--fp8-prefill', **libs)
            self.assertIn('--model', argv)

    def test_fast_is_one_switch_over_separate_variables(self):
        def parts(argv):
            config = json.loads(argv[argv.index('--speculative-config') + 1])
            return argv[argv.index('--max-num-batched-tokens') + 1], config['num_speculative_tokens_per_batch_size']
        started = lambda *a, **k: self.started(*a, **{'PAITON_INK2_DRAFT_POLICY': '0', **k})  # the tables without the policy
        argv, lines = started()
        self.assertEqual(parts(argv), ('2048', [[1, 1, 5], [2, 4, 4]]))  # the release default
        self.assertFalse([line for line in lines if 'fast_profile' in line])  # nothing printed without a fast setting
        argv, lines = started('--fast')
        self.assertEqual(parts(argv), ('4096', [[1, 1, 4], [2, 4, 4]]))
        self.assertIn({'fast_profile': server.FAST}, lines)
        environment = next(line['environment'] for line in lines if 'environment' in line)
        self.assertNotIn('PAITON_RUNNER_GLUE_ACCEPT', environment)  # exact: relaxed acceptance is the 3-bit image's
        self.assertNotIn('PAITON_INK2_PROJ', environment)
        argv, lines = started(PAITON_RUNNER_GLUE_ACCEPT='0.3,0.6')  # alone: command unchanged, line names it
        self.assertEqual(parts(argv), ('2048', [[1, 1, 5], [2, 4, 4]]))
        self.assertIn({'fast_profile': {'PAITON_RUNNER_GLUE_ACCEPT': '0.3,0.6'}}, lines)
        for name, value, want in (('PAITON_INK2_PREFILL_CHUNK', '512', ('512', [[1, 1, 5], [2, 4, 4]])),
                                  ('PAITON_INK2_DRAFTS_1', '4', ('2048', [[1, 1, 4], [2, 4, 4]]))):
            argv, lines = started(**{name: value})  # one alone, without --fast
            self.assertEqual(parts(argv), want)
            self.assertIn({'fast_profile': {name: value}}, lines)
        argv, lines = started('--fast', PAITON_INK2_DRAFTS_1='5')  # `docker run -e` wins over --fast
        self.assertEqual(parts(argv), ('4096', [[1, 1, 5], [2, 4, 4]]))
        argv, _ = started('--fast', '--drafter', 'dspark')
        self.assertEqual(parts(argv), ('4096', [[1, 1, 4], [2, 4, 4]]))
        self.assertEqual(server.DRAFTER['num_speculative_tokens_per_batch_size'], [[1, 1, 5], [2, 4, 4]])  # not changed in place
        self.assertNotIn('--speculative-config', started('--fast', '--no-drafter')[0])
        for bad in ('0', '8', 'four'):
            with self.assertRaises(SystemExit):
                started(PAITON_INK2_DRAFTS_1=bad)
        with self.assertRaises(SystemExit) as stop:  # the 16 GB profile has its own chunk and one request
            started('--fast', '--dry-run', '15.9')
        self.assertIn('32 GB', str(stop.exception))

    def test_release_defaults_and_fp8_prefill(self):
        def env(lines):
            return next(line['environment'] for line in lines if 'environment' in line)
        argv, lines = self.started()  # 32 GB: draft policy and prompt lookup on, exact, no fp8
        self.assertEqual((env(lines).get('PAITON_INK2_DRAFT_POLICY'), env(lines).get('PAITON_INK2_LOOKUP')), ('1', '1'))
        self.assertNotIn('PAITON_INK2_FP8_PREFILL', env(lines))
        self.assertEqual(env(self.started(PAITON_INK2_LOOKUP='0')[1])['PAITON_INK2_LOOKUP'], '0')  # -e turns one off
        self.assertNotIn('PAITON_INK2_LOOKUP', env(self.started('--drafter', 'dspark')[1]))  # DFlash2 only
        for arguments, chunk in ((('--fp8-prefill',), '2048'), (('--fp8-prefill', '--fast'), '4096')):
            argv, lines = self.started(*arguments)  # alone or with --fast
            self.assertEqual(env(lines)['PAITON_INK2_FP8_PREFILL'], '1')
            self.assertEqual(argv[argv.index('--max-num-batched-tokens') + 1], chunk)
        argv, lines = self.started('--dry-run', '15.9')  # the 16 GB profile keeps what it shipped with
        self.assertNotIn('PAITON_INK2_DRAFT_POLICY', env(lines))
        self.assertNotIn('PAITON_INK2_LOOKUP', env(lines))
        with self.assertRaises(SystemExit) as stop:
            self.started('--fp8-prefill', '--dry-run', '15.9')
        self.assertIn('32 GB', str(stop.exception))

    def test_16gb_plan_serves_one_request(self):
        for seqs in (('--max-num-seqs', '4'), ('--max-num-seqs=2',), ('--max_num_seqs', '8')):
            with self.subTest(seqs=seqs), self.assertRaises(SystemExit) as stop:
                self.started('--dry-run', '15.6', *seqs)
            self.assertIn('one request at a time', str(stop.exception))
        argv, _ = self.started('--dry-run', '15.6', '--max-num-seqs', '1')
        self.assertEqual(argv[len(argv) - 1 - argv[::-1].index('--max-num-seqs') + 1], '1')
        argv, _ = self.started('--dry-run', '31.8', '--max-num-seqs', '8')  # the 32 GB start takes it
        self.assertEqual(argv[-1], '8')

    def test_16gb_disk_tier_serves_conv_tail_and_its_step(self):
        # v1.4.0 kept vLLM's window rule and v1.3.0's 512-token step here: ConvTail's tier tail was RAM-only
        def tail(*arguments, limit='64'):
            with tempfile.TemporaryDirectory() as root, mock.patch.object(server, 'DISK_ROOT', Path(root) / 'kv-disk'):
                lines = self.started('--dry-run', '15.9', *arguments, PAITON_HOST_PIN_LIMIT_GIB=limit)[1]
            return next(line['environment'] for line in lines if 'environment' in line).get('PAITON_INK2_POOL_TAIL')
        self.assertEqual(tail(), '1')
        self.assertEqual(tail('--extend-cache', 'disk'), '1')
        self.assertEqual(tail('--extend-cache', 'auto', limit='12'), '1')  # auto picks disk under 1.25 x the card pool
        self.assertEqual(tail('--extend-cache', 'auto'), '1')  # auto picks ram
        self.assertEqual(tail('--host-cache-gib', '8'), '1')
        with mock.patch.dict(os.environ, {'PAITON_INK2_POOL_TAIL': '0'}):  # docker run -e wins
            self.assertEqual(tail('--extend-cache', 'disk'), '0')
        with tempfile.TemporaryDirectory() as root, mock.patch.object(server, 'DISK_ROOT', Path(root) / 'kv-disk'):
            argv = self.started('--dry-run', '15.9', '--extend-cache', 'disk', PAITON_HOST_PIN_LIMIT_GIB='64')[0]
        self.assertEqual(argv[len(argv) - argv[::-1].index('--max-num-batched-tokens')], str(server.SMALL_CHUNK))  # the last one wins
        argv = self.started('--dry-run', '15.9')[0]
        self.assertEqual(argv[len(argv) - argv[::-1].index('--max-num-batched-tokens')], str(server.SMALL_CHUNK))  # the last one wins

    def test_16gb_plan_counts_tail_and_step_workspace(self):
        def plan(chunk=1280, vision=False, **preset):
            with mock.patch.dict(os.environ, preset):
                args, env_, _ = server.small_card(15.6, 65536, 'dflash2', vision, 'kv4', need_pool=False, chunk=chunk)
            return (float(env_['PAITON_INK2_EXPERT_POOL_GIB']), int(args[args.index('--kv-cache-memory-bytes') + 1]),
                    env_['PAITON_INK2_POOL_TAIL'])
        (p0, c0, t0), (p1, c1, t1) = plan(PAITON_INK2_POOL_TAIL='0'), plan()
        self.assertEqual((t0, t1), ('0', '1'))  # ConvTail by default; conv_state.TAIL serves what was planned
        self.assertLess(c1, c0)  # ConvTail blocks: a smaller cache, a larger pool
        self.assertAlmostEqual(p1 - p0, (c0 - c1) / 2 ** 30, delta=0.011)
        self.assertAlmostEqual(plan(PAITON_INK2_POOL_FREE='0.45')[0] - p1, server.SMALL_FREE_GIB - 0.45, delta=0.011)
        base = server.pool_gib(15.6, 65536, 1280, 'dflash2', False, 'kv4', tail=True)[0]
        self.assertAlmostEqual(p1, base + server.SMALL_UNCLAIMED_GIB - 0.883 - server.SMALL_FREE_GIB, delta=0.011)  # as served
        self.assertGreater(plan(1024)[0], p1)  # a smaller workspace
        self.assertAlmostEqual(p1 - plan(vision=True)[0], server.VISION_GIB, delta=0.011)

    def test_w3_image_starts_with_its_settings(self):
        from paiton_vllm_plugin.inkling2 import w3x
        w3x._layers.cache_clear()
        with tempfile.TemporaryDirectory() as root:
            w3x_folder(root)
            argv, lines = self.started('--w3x', root, PAITON_INK2_IMAGE='w3')  # no flag: the whole set
            config = json.loads(argv[argv.index('--speculative-config') + 1])
            self.assertEqual((argv[argv.index('--max-num-batched-tokens') + 1], config['num_speculative_tokens_per_batch_size']),
                             ('2048', [[1, 1, 4], [2, 4, 4]]))
            line = next(line for line in lines if 'fast_profile' in line)
            self.assertEqual(line['fast_profile'], {**server.W3_FAST, 'PAITON_INK2_W3X': root})
            self.assertIn('not exact', line['image'])
            environment = next(line['environment'] for line in lines if 'environment' in line)
            self.assertEqual((environment['PAITON_RUNNER_GLUE_ACCEPT'], environment['PAITON_INK2_PROJ']), ('0.1,0.3', 'int8'))
            # vLLM's auto: the model's 1,048,576 whenever the cache holds it (F1 at chunk 2,048: 1,218,579 tokens), less
            # only where it does not, so a smaller card or W3X folder still starts
            self.assertEqual(argv[argv.index('--max-model-len') + 1], 'auto')
            self.assertNotIn('--max-model-len', argv[argv.index('--max-model-len') + 2:])  # nothing narrows it
            _, lines = self.started(PAITON_INK2_IMAGE='w3', PAITON_INK2_W3X=root, PAITON_INK2_PROJ='bf16')  # -e wins
            environment = next(line['environment'] for line in lines if 'environment' in line)
            self.assertEqual(environment['PAITON_INK2_PROJ'], 'bf16')

    def test_w3_image_downloads_its_experts_without_a_folder(self):
        from paiton_vllm_plugin.inkling2 import w3x
        lock = server.W3X_LOCK
        self.assertRegex(lock['revision'], '^[0-9a-f]{40}$')
        names = {item['name'] for item in lock['files']}
        self.assertLessEqual({'manifest.json', *(f'layer_{i:02d}.safetensors' for i in lock['w3_layers'])}, names)
        self.assertTrue(all(len(item['sha256']) == 64 and item['bytes'] > 0 for item in lock['files']))
        self.assertIn('models/Inkling-2-Mini/w3x.lock.json', (FOLDER / 'Dockerfile').read_text())
        w3x._layers.cache_clear()
        with tempfile.TemporaryDirectory() as snapshot, tempfile.TemporaryDirectory() as other:
            w3x_folder(snapshot, lock['w3_layers'])

            def fetch(offline=False, verify=False, lock=server.LOCK):
                return snapshot if lock is server.W3X_LOCK else '/checkpoint'
            calls = mock.Mock(side_effect=fetch)
            argv, lines = self.started(PAITON_INK2_IMAGE='w3', prepare=calls)
            self.assertIn(mock.call(False, False, server.W3X_LOCK), calls.call_args_list)
            self.assertEqual(next(line['fast_profile'] for line in lines if 'fast_profile' in line)['PAITON_INK2_W3X'], snapshot)
            self.assertIn(lock['model'], next(line['w3x'] for line in lines if 'w3x' in line))
            calls = mock.Mock(side_effect=fetch)
            self.started('--offline', '--verify', PAITON_INK2_IMAGE='w3', prepare=calls)
            self.assertIn(mock.call(True, True, server.W3X_LOCK), calls.call_args_list)
            calls = mock.Mock(side_effect=fetch)
            with mock.patch.dict(os.environ, {'PAITON_INK2_IMAGE': 'w3'}):
                self.assertIsNone(self.served('--download-only', prepare=calls)[0])  # fetched, nothing served
            self.assertIn(mock.call(False, False, server.W3X_LOCK), calls.call_args_list)
            calls = mock.Mock(side_effect=fetch)  # a folder of the user's wins: no download
            w3x_folder(other)
            self.started('--w3x', other, PAITON_INK2_IMAGE='w3', prepare=calls)
            self.assertNotIn(mock.call(False, False, server.W3X_LOCK), calls.call_args_list)

            def missing(offline=False, verify=False, lock=server.LOCK):
                if lock is server.W3X_LOCK:
                    raise FileNotFoundError('no snapshot')  # what huggingface_hub raises for a repository not in the cache
                return '/checkpoint'
            with self.assertRaises(SystemExit) as stop:
                self.started('--offline', PAITON_INK2_IMAGE='w3', prepare=mock.Mock(side_effect=missing))
            for part in ('--offline', lock['model'], lock['revision'], '--w3x'):
                self.assertIn(part, str(stop.exception))
            with self.assertRaises(FileNotFoundError):  # online, the download's own error stays
                self.started(PAITON_INK2_IMAGE='w3', prepare=mock.Mock(side_effect=missing))
            w3x._layers.cache_clear()
            w3x_folder(snapshot, [0])  # a snapshot whose manifest does not match the lock stops before vLLM
            with self.assertRaises(SystemExit) as stop:
                self.started(PAITON_INK2_IMAGE='w3', prepare=mock.Mock(side_effect=fetch))
            self.assertIn('w3x.lock.json', str(stop.exception))
        w3x._layers.cache_clear()

    def test_serve_docker_picks_the_image(self):
        with tempfile.TemporaryDirectory() as root:
            fake = Path(root) / 'bin'
            fake.mkdir()
            (fake / 'docker').write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')  # prints its arguments
            (fake / 'docker').chmod(0o755)
            folder = Path(root) / 'w3x' / 'F1'
            folder.mkdir(parents=True)

            def run(*arguments, **env):
                out = subprocess.run(['bash', str(FOLDER / 'serve-docker.sh'), *arguments], capture_output=True, text=True,
                                     check=True, env={'PATH': f'{fake}:/usr/bin:/bin', 'HOME': root,
                                                      'PAITON_CACHE': f'{root}/cache', **env}).stdout.splitlines()
                image = next(a for a in out if 'paiton-vllm-plugin:' in a or a == env.get('PAITON_IMAGE'))
                return image, out[out.index(image) + 1:], out
            main, w3 = 'paiton-vllm-plugin:inkling-2-mini-rdna4-', 'paiton-vllm-plugin:inkling-2-mini-w3-rdna4-'
            image, rest, _ = run('--max-model-len', '8192')
            self.assertIn(main, image)
            self.assertEqual(rest, ['--max-model-len', '8192'])
            for arguments, env in ((('--w3', '--fast'), {}), (('--fast',), {'PAITON_W3': '1'})):
                image, rest, out = run(*arguments, **env)
                self.assertIn(w3, image)
                self.assertEqual(rest, ['--fast'])  # --w3 is serve-docker's own, the image does not see it
                self.assertFalse([a for a in out if '/models/w3x' in a])  # nothing mounted: the image downloads them
            self.assertIn(main, run(PAITON_W3='0')[0])
            image, rest, out = run(PAITON_W3X=str(folder))  # a folder of the user's: the 3-bit image, its parent mounted
            self.assertIn(w3, image)
            self.assertEqual(rest, ['--w3x', '/models/w3x/F1'])
            self.assertIn(f'{folder.parent}:/models/w3x:ro', out)
            self.assertEqual(run('--w3', PAITON_IMAGE='local/inkling:test')[0], 'local/inkling:test')  # the image wins
            devices = lambda out: [out[i + 1] for i, a in enumerate(out) if a == '--device']
            self.assertEqual(devices(run()[2]), ['/dev/kfd', '/dev/dri'])  # unset: every card
            node = Path(root) / 'renderD129'
            node.symlink_to('/dev/null')  # a character device, as a render node is
            self.assertEqual(devices(run(PAITON_GPU=str(node))[2]), ['/dev/kfd', str(node)])  # PAITON_GPU: that card only
            card = Path(root) / 'card1'
            card.symlink_to('/dev/null')  # a character device, but a card node: ROCm finds no GPU in it
            for bad, path in (('renderD199', '/dev/dri/renderD199'), (str(fake), str(fake)), (str(card), str(card))):
                out = subprocess.run(['bash', str(FOLDER / 'serve-docker.sh')], capture_output=True, text=True,
                                     env={'PATH': f'{fake}:/usr/bin:/bin', 'HOME': root, 'PAITON_CACHE': f'{root}/cache',
                                          'PAITON_GPU': bad})
                self.assertEqual((out.returncode, out.stdout), (1, ''))  # docker never runs
                self.assertIn(f'{path} is not a GPU render node', out.stderr)

    def test_free_vram_counts_only_the_cards_the_container_sees(self):
        sysfs, dri = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        cards = []
        for node, used in (('renderD128', 26.26), ('renderD129', 0.06)):  # a busy 32 GB card and a free one
            dev = sysfs / node / 'device'
            dev.mkdir(parents=True)
            (dev / 'mem_info_vram_total').write_text(str(int(31.86 * 2 ** 30)))
            (dev / 'mem_info_vram_used').write_text(str(int(used * 2 ** 30)))
            cards.append(dev)
        (dri / 'renderD129').touch()  # PAITON_GPU=renderD129: the container has only that node
        with mock.patch.object(server, 'amd_cards', lambda: cards):
            self.assertAlmostEqual(server.card_free_gib(dri), 31.8, places=2)
            (dri / 'renderD128').touch()  # both cards: the plan follows the busy one
            self.assertAlmostEqual(server.card_free_gib(dri), 5.6, places=2)

    def test_w3x_folder_counts_its_real_expert_bytes(self):
        from paiton_vllm_plugin.inkling2 import w3x
        w3x._layers.cache_clear()
        with tempfile.TemporaryDirectory() as root:
            head = dict(format='W3X', version=1, group=64, shapes=dict(w13=[2304, 2304], w2=[2304, 1152]))
            entries = [dict(layer=i, format='w3', file=f'layer_{i:02d}.safetensors', factor_stride=0) for i in range(24)]
            (Path(root) / 'manifest.json').write_text(json.dumps({**head, 'layers': entries}))
            for entry in entries:
                (Path(root) / entry['file']).write_bytes(b'')
            argv, lines = self.started('--w3x', root, '--fast')
            self.assertEqual(os.environ.get('PAITON_INK2_W3X'), None)  # the test's own environment is restored
            self.assertIn('8.90 GiB of experts', next(line['w3x'] for line in lines if 'w3x' in line))
            self.assertEqual(next(line['fast_profile'] for line in lines if 'fast_profile' in line),
                             {'PAITON_INK2_PREFILL_CHUNK': server.FAST['PAITON_INK2_PREFILL_CHUNK'], 'PAITON_INK2_W3X': root})  # policy on
            # all 3-bit: 5.69 GiB less of experts, so a card with 20 GiB free holds them all beside the 32 GB path's
            # 2,048-token steps and 1 GiB cap (no 16 GB profile)
            argv, lines = self.started('--w3x', root, '--dry-run', '20.0')
            self.assertFalse([line for line in lines if 'card_profile' in line])
            self.assertEqual(argv[argv.index('--max-num-seqs') + 1], '4')
            for free in ('16.5', '15.7', '13.0'):  # a 16 GB card and less: the expert pool would be needed, not built for 3 bits
                with self.assertRaises(SystemExit) as stop:
                    self.started('--w3x', root, '--dry-run', free)
                self.assertIn('3-bit experts need 19.8 GiB', str(stop.exception))
            # the 3-bit image starts with the fast set under the 1 GiB cap: a headless 16 GB card stops too
            for free in ('15.95', '19.0'):
                with self.assertRaises(SystemExit) as stop:
                    self.started('--w3x', root, '--dry-run', free, PAITON_INK2_IMAGE='w3')
                self.assertIn('3-bit experts need 19.8 GiB', str(stop.exception))
            argv, lines = self.started('--w3x', root, '--dry-run', '20.0', PAITON_INK2_IMAGE='w3')
            self.assertEqual(argv[argv.index('--max-num-batched-tokens') + 1], '2048')
            (Path(root) / 'manifest.json').write_text('{}')
            w3x._layers.cache_clear()
            with self.assertRaises(SystemExit) as stop:
                self.started('--w3x', root)
            self.assertIn('--w3x', str(stop.exception))
        w3x._layers.cache_clear()
        script = (FOLDER / 'serve-docker.sh').read_text()
        self.assertIn('extra+=(-v "$(dirname "$w3x_dir"):/models/w3x:ro")', script)  # links into a sibling folder resolve
        self.assertIn('w3x=(--w3x "/models/w3x/$(basename "$w3x_dir")")', script)


class Inkling2CacheTier(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patches = [mock.patch.dict(os.environ, {'PAITON_HOST_PIN_LIMIT_GIB': '64', 'PAITON_INK2_KV': 'bf16'}),
                   mock.patch.object(server, 'DISK_ROOT', Path(self.tmp.name) / 'kv-disk'),
                   mock.patch.object(server.shutil, 'disk_usage', lambda p: Usage(2 ** 40, 0, 2 ** 40))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)
        os.environ.pop('PAITON_HOST_KV_PRIVATE', None)

    def test_ram_tier_is_private_pinned_memory(self):
        args, _ = server.tier_settings(16.0, None)
        self.assertEqual(os.environ.get('PAITON_INK2_TIER_TAIL'), '1')
        self.assertEqual(args, ['--kv-offloading-size', '16', '--kv-offloading-backend', 'native'])
        self.assertEqual(os.environ['PAITON_HOST_KV_PRIVATE'], '1')
        self.assertEqual(server.tier_settings(None, 'auto')[0][1], '64')   # auto: all the host can pin

    def test_server_pins_come_off_the_limit(self):
        with mock.patch.dict(os.environ, {'PAITON_HOST_PIN_LIMIT_GIB': ''}), \
                mock.patch.object(server, 'pin_limit_gib', lambda: 40.0):
            self.assertEqual(server.tier_settings(None, 'auto', 15.45)[0][1], '24.5')   # floor to 0.5 GiB
            with self.assertRaises(SystemExit):
                server.tier_settings(30.0, None, 15.45)
        self.assertEqual(server.tier_settings(None, 'auto', 15.45)[0][1], '64')   # an explicit limit stays as given

    def test_refusals(self):
        for host, extend in ((65.0, None), (8.0, 'ram'), (2.0, None)):
            with self.subTest(host=host, extend=extend), self.assertRaises(SystemExit):
                server.tier_settings(host, extend)

    def test_disk_tier_and_its_folder_key(self):
        os.environ.pop('PAITON_INK2_TIER_TAIL', None)
        args, _ = server.tier_settings(None, 'disk')
        self.assertEqual(os.environ['PAITON_INK2_TIER_TAIL'], '16')  # conv_state: the conv tail before a 16-block chunk end
        self.assertEqual(args[:4], ['--kv-offloading-size', f'{server.STAGING_GIB:g}', '--kv-offloading-backend', 'native'])
        self.assertEqual(args[args.index('--prefix-caching-hash-algo') + 1], 'sha256')
        config = json.loads(args[args.index('--kv-transfer-config') + 1])
        self.assertEqual(config['kv_connector_extra_config']['spec_name'], 'TieringOffloadingSpec')
        self.assertEqual(config['kv_connector_extra_config']['blocks_per_chunk'], 16)   # 9 MiB files: 4x faster restores
        self.assertEqual(server.DISK_BLOCKS_PER_CHUNK, 16)
        folder = config['kv_connector_extra_config']['secondary_tiers'][0]['root_dir']
        self.assertEqual(folder, str(server.disk_folder()))
        with mock.patch.dict(os.environ, {'PAITON_INK2_PROJ': 'int8'}):   # other cached values, other folder
            self.assertNotEqual(server.disk_folder(), Path(folder))
        with mock.patch.dict(os.environ, {'PAITON_HOST_PIN_LIMIT_GIB': '12'}):  # auto: under 1.25 x the pool
            self.assertIn('--kv-transfer-config', server.tier_settings(None, 'auto')[0])
        self.assertNotIn('PAITON_HOST_KV_PRIVATE', os.environ)

    def test_over_full_disk_tier_drops_other_configurations_first(self):
        os.environ['PAITON_INK2_TIER_TAIL'] = '16'  # part of the folder key: the disk start sets it before it takes the key
        mine, other = server.disk_folder(), server.DISK_ROOT / 'other'
        for folder in (mine, other):
            folder.mkdir(parents=True)
            (folder / 'block.bin').write_bytes(b'x' * 1000)
        with mock.patch.object(server, 'DISK_MAX_GIB', 1500 / 2 ** 30), \
                mock.patch.object(server, 'CARD_POOL_GIB', 0.0):
            server.tier_settings(None, 'disk')
        self.assertTrue(mine.is_dir())
        self.assertFalse(other.exists())

    def test_start_line_suggests_a_tier_on_a_host_with_room(self):
        card = Path(self.tmp.name) / 'card'
        card.mkdir()
        (card / 'mem_info_vram_total').write_text(str(32 * 2 ** 30))
        for limit, cards, want in (('40', [card], True), ('9', [card], False), ('40', [card, card], False)):
            with self.subTest(limit=limit, cards=len(cards)), mock.patch.object(server, 'amd_cards', lambda: cards), \
                    mock.patch.dict(os.environ, {'PAITON_HOST_PIN_LIMIT_GIB': limit}):
                self.assertEqual('--host-cache-gib 20' in (server.tier_hint(0.86) or ''), want)

    def test_image_and_script_carry_what_the_disk_tier_needs(self):
        docker, script = (FOLDER / 'Dockerfile').read_text(), (FOLDER / 'serve-docker.sh').read_text()
        site = '/usr/local/lib/python3.14/dist-packages/'
        self.assertIn('COPY models/Inkling-2-Mini/vllm-overlays/ ' + site + '\n', docker)
        overlays = FOLDER / 'vllm-overlays'
        files = sorted(p.relative_to(overlays).as_posix() for p in overlays.rglob('*') if p.is_file())
        self.assertEqual(len(files), 10)
        for rel in files:  # every file the folder replaces is checked against vLLM 0.32's own
            self.assertIn('  ' + site + rel + '"', docker)
        shm = int(script.split('--shm-size=')[1].split('g')[0])
        self.assertGreaterEqual(shm, server.STAGING_GIB + 0.5)


if __name__ == '__main__':
    unittest.main()
