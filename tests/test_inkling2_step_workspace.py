"""Inkling-2-Mini native sequencer: the workspace of the largest step exists before vLLM sizes the cache (no GPU).
A --fast build died at a 2,030-row step: the workspace grew lazily after the cache had taken the room (26 Nov 2026)."""
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import torch

from paiton_vllm_plugin.inkling2.amd import native_step

ROW_BYTES = 640_000  # the fake library's workspace per row


def size(tokens):  # not monotone: a bump at 1,039 rows above the 2,048-row size (the worst case is not the largest step)
    return tokens * ROW_BYTES + (2_000 * ROW_BYTES if tokens == 1039 else 0)


WORST = 3_039 * ROW_BYTES + native_step.WORKSPACE_MARGIN


class Cache:
    def __init__(self, bound):
        self.kv_cache = torch.empty(4 if bound else 0)


def model(bound, max_step_rows=2048):
    attn = SimpleNamespace(_pass_cache=lambda p: ("layer", torch.empty(4 if bound else 0)))
    return SimpleNamespace(loop_core=range(6, 18), aux_hidden_state_layers=(), max_step_rows=max_step_rows,
                           layers=[SimpleNamespace(attn=attn, conv_states=[Cache(bound)])])


class StepWorkspace(unittest.TestCase):
    def setUp(self):
        lib = SimpleNamespace(PaitonInkling2StepWorkspaceBytes=lambda handle, tokens, flags: size(tokens))

        def init(step, m):
            step.handle, step.moe_flags, step.visits, step.worst_rows = None, 0, None, 0
            step.workspace = torch.empty(0, dtype=torch.uint8)
        self.context = SimpleNamespace(attn_metadata=None)
        vllm = ModuleType('vllm.forward_context')
        vllm.get_forward_context = lambda: self.context
        self.patches = [mock.patch.dict(sys.modules, {'vllm.forward_context': vllm}),
                        mock.patch.object(native_step, '_library', return_value=lib),
                        mock.patch.object(native_step.NativeStep, '__init__', init)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def run_forward(self, m, rows):
        out = native_step.forward(m, torch.zeros(rows, dtype=torch.int64), torch.arange(rows), None)
        if out is None:  # model.py: the Python loop runs the step, then the reservation
            self.assertEqual(m._native_step.workspace.numel(), self.loop_sees)  # nothing new held during the loop
            native_step.reserve_after_loop(m, torch.arange(rows))
        return out

    loop_sees = 0

    def test_profile_run_reserves_the_largest_step(self):
        m = model(bound=False)
        self.assertIsNone(self.run_forward(m, 2048))  # vLLM's profile run: no metadata, the Python loop runs it
        step = m._native_step
        self.assertEqual(step.workspace.numel(), WORST)  # the worst size of 1 to 2,048 rows, allocated now: the peak counts it
        before, self.loop_sees = step.workspace, WORST
        self.assertIsNone(self.run_forward(m, 512))  # a smaller dummy run neither shrinks nor reallocates
        self.assertIs(step.workspace, before)
        self.context.attn_metadata = {'layer': object()}  # metadata but no caches yet: still the Python loop
        self.assertIsNone(self.run_forward(m, 2030))
        self.assertIs(step.workspace, before)

    def test_bound_caches_bind_once_and_serve_without_growing(self):
        m = model(bound=True)
        self.assertIsNone(self.run_forward(m, 2048))  # profile run with caches already there (no metadata)
        step = m._native_step
        before = step.workspace
        self.context.attn_metadata = {'layer': object()}
        with mock.patch.object(native_step.NativeStep, 'bind', autospec=True,
                               side_effect=lambda s, _: setattr(s, 'visits', ())) as bind, \
                mock.patch.object(native_step.NativeStep, 'forward', autospec=True, return_value='out') as fwd:
            self.assertEqual(self.run_forward(m, 2030), 'out')
            self.assertEqual(self.run_forward(m, 7), 'out')
        self.assertEqual(bind.call_count, 1)
        self.assertEqual(fwd.call_count, 2)
        self.assertIs(step.workspace, before)  # the 2,030-row step found its workspace in place

    def test_scheduler_maximum_wins_over_a_smaller_dummy_run(self):
        m = model(bound=False)
        self.assertIsNone(self.run_forward(m, 16))  # a dummy run of 16 rows still reserves the scheduler's largest step
        self.assertEqual(m._native_step.workspace.numel(), WORST)

    def test_default_chunk_grows_lazily(self):
        m = model(bound=False, max_step_rows=native_step.LAZY_STEP_ROWS)  # the launcher's default: as before
        self.assertIsNone(self.run_forward(m, 512))
        self.assertEqual(m._native_step.workspace.numel(), 0)  # nothing counted in the profile run
        m = model(bound=False, max_step_rows=native_step.LAZY_STEP_ROWS + 1)
        self.assertIsNone(self.run_forward(m, 513))
        self.assertEqual(m._native_step.workspace.numel(), 513 * ROW_BYTES + native_step.WORKSPACE_MARGIN)

    def test_profile_run_frees_the_loops_workspaces(self):
        loop = (native_step.experts_native._workspace, native_step.native_attention._workspace)
        for w in loop:
            w['cpu'] = torch.empty(8, dtype=torch.uint8)  # what the Python loop leaves behind
        self.addCleanup(lambda: [w.clear() for w in loop])
        self.assertIsNone(self.run_forward(model(bound=False, max_step_rows=native_step.LAZY_STEP_ROWS), 512))
        self.assertTrue(all(loop))  # the default chunk: as before
        self.assertIsNone(self.run_forward(model(bound=False), 2048))
        self.assertFalse(any(loop))  # dead once the sequencer serves: not under its workspace in the peak

    def test_profile_run_sends_the_loop_a_default_sized_step(self):
        lazy = native_step.LAZY_STEP_ROWS
        m = model(bound=False)
        self.assertIsNone(native_step.loop_rows(m, torch.arange(2048)))  # no sequencer (yet): the loop serves
        self.assertIsNone(self.run_forward(m, 2048))
        self.assertEqual(native_step.loop_rows(m, torch.arange(2048)), lazy)
        self.assertIsNone(native_step.loop_rows(m, torch.arange(lazy)))  # the default launch: as before
        self.context.attn_metadata = {}  # a served forward that fell to the loop keeps every row
        self.assertIsNone(native_step.loop_rows(m, torch.arange(2048)))
        m.tap = []
        self.context.attn_metadata = None
        self.assertIsNone(native_step.loop_rows(m, torch.arange(2048)))  # bring-up taps want the whole forward
        hidden, aux = torch.ones(lazy, 3), [torch.ones(lazy, 2)]
        padded = native_step.pad_rows((hidden, aux), 2048)
        self.assertEqual((padded[0].shape, padded[1][0].shape), ((2048, 3), (2048, 2)))
        self.assertEqual((float(padded[0][:lazy].sum()), float(padded[0][lazy:].sum())), (3.0 * lazy, 0.0))
        self.assertIs(native_step.pad_rows(hidden, lazy), hidden)

    def test_profile_run_hands_the_image_encoder_the_steps_workspace(self):
        from paiton_vllm_plugin.inkling2.amd.native_vision import Inkling2NativeVision

        scratch, cpu = Inkling2NativeVision._scratch, torch.device('cpu')
        own = torch.empty(8, dtype=torch.uint8)
        visual = SimpleNamespace(_workspace=own, _step=None)  # after the image of vLLM's profile run
        m = model(bound=False, max_step_rows=native_step.LAZY_STEP_ROWS)
        self.assertIsNone(native_step.forward(m, torch.zeros(512, dtype=torch.int64), torch.arange(512), None))
        native_step.reserve_after_loop(m, torch.arange(512), visual)
        self.assertIs(scratch(visual, 8, cpu), own)  # the default chunk: as before
        m = model(bound=False)
        self.assertIsNone(native_step.forward(m, torch.zeros(2048, dtype=torch.int64), torch.arange(2048), None))
        native_step.reserve_after_loop(m, torch.arange(2048), visual)
        step = m._native_step.workspace
        self.assertIsNone(visual._workspace)  # one buffer in the peak, not two
        self.assertIs(scratch(visual, 8, cpu), step)
        self.assertIsNone(visual._workspace)
        with self.assertLogs(native_step.logger, 'INFO') as log:  # its own buffer: one line, then none
            larger = scratch(visual, step.numel() + 1, cpu)  # an image that needs more than the step: its own, kept
            self.assertIs(scratch(visual, 8, cpu), larger)
        self.assertEqual(log.output, [f'INFO:vllm.paiton.inkling2.workspace:[paiton.workspace] image scratch 0 -> '
                                      f'{step.numel() + 1} bytes of its own (step workspace {step.numel()} bytes)'])
        self.assertEqual((larger.numel(), visual._workspace is larger), (step.numel() + 1, True))
        self.assertIs(scratch(visual, 8, cpu), larger)
        native_step.reserve_after_loop(m, torch.arange(2048), None)  # no images served: nothing to hand over
        m._native_step.moe_flags, kept = 2048, SimpleNamespace(_workspace=own, _step=None)
        native_step.reserve_after_loop(m, torch.arange(2048), kept)  # the MoE chain keeps state in the workspace
        self.assertIs(scratch(kept, 8, cpu), own)

    def test_hand_over_frees_the_encoders_own_hip_buffer(self):
        freed = []
        own = SimpleNamespace(free=lambda: freed.append(1), numel=lambda: 8)  # native_vision._DeviceBuffer's surface
        visual = SimpleNamespace(_workspace=own, _step=None)
        m = model(bound=False)
        self.assertIsNone(native_step.forward(m, torch.zeros(2048, dtype=torch.int64), torch.arange(2048), None))
        native_step.reserve_after_loop(m, torch.arange(2048), visual)
        self.assertEqual((freed, visual._workspace, visual._step), ([1], None, m._native_step))

    def test_startup_hip_scratch_is_refused_once_serving(self):
        from paiton_vllm_plugin.inkling2.amd.native_vision import _DeviceBuffer

        was = _DeviceBuffer.serving
        try:
            _DeviceBuffer.serving = False
            _DeviceBuffer.check("allocation")  # startup, no capture: allowed
            _DeviceBuffer.serving = True
            with self.assertRaisesRegex(RuntimeError, "during serving or a graph capture"):
                _DeviceBuffer.check("free")
        finally:
            _DeviceBuffer.serving = was

    def test_request_limit_goes_to_a_library_that_takes_it(self):
        seen = []
        entry = lambda handle, requests: seen.append((handle, requests)) or 0
        native_step.limit_requests(SimpleNamespace(), 7, 4)  # pf2's library: no entry, no call
        native_step.limit_requests(SimpleNamespace(PaitonInkling2StepMaxRequests=entry), 7, 0)  # no limit known
        self.assertEqual(seen, [])
        native_step.limit_requests(SimpleNamespace(PaitonInkling2StepMaxRequests=entry), 7, 4)
        self.assertEqual(seen, [(7, 4)])
        with self.assertRaises(RuntimeError):
            native_step.limit_requests(SimpleNamespace(PaitonInkling2StepMaxRequests=lambda handle, requests: 1), 7, 4)

    def test_forward_grows_through_reserve(self):
        step = native_step.NativeStep(None)
        with self.assertLogs(native_step.logger, 'INFO') as log:  # one line per growth, none for a step that fits
            step.reserve(100, 'cpu')  # a step's own size (forward), no margin
            self.assertEqual(step.workspace.numel(), 100 * ROW_BYTES)
            step.reserve(50, 'cpu')
            self.assertEqual(step.workspace.numel(), 100 * ROW_BYTES)
            step.reserve(1039, 'cpu', worst=True)
            self.assertEqual(step.workspace.numel(), 3_039 * ROW_BYTES + native_step.WORKSPACE_MARGIN)
            step.reserve(1039, 'cpu', worst=True)
        self.assertEqual([line.split('] ', 1)[1] for line in log.output], [
            f'step workspace 0 -> {100 * ROW_BYTES} bytes for 100 rows',
            f'step workspace {100 * ROW_BYTES} -> {WORST} bytes for 1039 rows (the largest step)'])


if __name__ == '__main__':
    unittest.main()
