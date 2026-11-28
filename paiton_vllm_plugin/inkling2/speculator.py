# SPDX-License-Identifier: Apache-2.0
"""DSpark speculator for the Inkling 2 draft on vLLM 0.32 (vLLM main: `vllm/models/inkling2/speculator.py`).

It stores the raw target features (each draft layer mixes them itself) and runs the draft's recurrent Markov head.
vLLM 0.32's DSpark base does the rest: the block layout (anchor plus seven masks), the context keys, the verify step.
Chosen by `drafter.install()` for `--speculative-config '{"method": "dspark", "num_speculative_tokens": 7}'`.
"""

import ctypes
import json
import os
import time

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model


# PAITON_INK2_DRAFT_CUT=<p> (needs --no-async-scheduling and a DSpark library of ABI 2): verify only the drafts
# whose chance that the target accepts them all (the product of the draft probabilities up to there) is at least p,
# and at least one. The scheduler must know the count before it sizes the verify step, so the probabilities are
# read back from the card after every draft step; the product is taken on the host.
CUT = float(os.environ.get("PAITON_INK2_DRAFT_CUT", "0"))
_kept: list[int] | None = None  # drafts to verify per request of the last draft step, in batch order


def _kept_of(probabilities: list[float], cut: float) -> int:
    product, kept = 1.0, 0
    for p in probabilities:
        product *= p
        if product < cut:
            break
        kept += 1
    return max(kept, 1)


assert [_kept_of(row, 0.3) for row in ([0.9, 0.8, 0.1, 0.9], [0.05, 0.9], [0.9] * 7, [0.6, 0.6, 0.6])] == [2, 1, 7, 2]


def _cut_draft_lists() -> None:
    from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

    original = DraftTokensHandler.get_draft_tokens

    def get_draft_tokens(handler):
        out = original(handler)
        if out is not None and _kept is not None and len(_kept) == len(out.draft_token_ids):
            for ids, kept in zip(out.draft_token_ids, _kept):
                del ids[kept:]
        return out

    DraftTokensHandler.get_draft_tokens = get_draft_tokens


def _timed(label: str, fn, rows_of, max_rows: int):
    """PAITON_INK2_DRAFT_TIME: mean ms of `fn` over calls of at most `max_rows` rows (the decode steps), printed
    every 100 calls. Synchronizes around each call, so not for serving."""
    stat = [0, 0.0]

    def wrapper(*args, **kwargs):
        if rows_of(*args, **kwargs) > max_rows:
            return fn(*args, **kwargs)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        torch.cuda.synchronize()
        stat[0] += 1
        stat[1] += time.perf_counter() - start
        if stat[0] % 100 == 0:
            print(f"INK2 DRAFT TIME {label}: {10 * stat[1]:.2f} ms (mean of 100, calls of at most {max_rows} rows)",
                  flush=True)
            stat[1] = 0.0
        return out

    return wrapper


def _period(label: str, fn):
    """Mean ms between two calls of `fn` (pauses above half a second are left out), printed every 100 calls."""
    stat = [0, 0.0, None]

    def wrapper(*args, **kwargs):
        now = time.perf_counter()
        if stat[2] is not None and now - stat[2] < 0.5:
            stat[0] += 1
            stat[1] += now - stat[2]
            if stat[0] % 100 == 0:
                print(f"INK2 DRAFT TIME {label}: {10 * stat[1]:.2f} ms (mean of 100)", flush=True)
                stat[1] = 0.0
        stat[2] = now
        return fn(*args, **kwargs)

    return wrapper


def _time_runner(max_rows: int, parts: bool) -> None:
    """PAITON_INK2_DRAFT_TIME=2: the parts of vLLM's step around the two forwards, each synchronized, and the
    time from step to step. =3: only the time from step to step, nothing synchronized (the served period)."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as Runner

    for name in ("update_requests", "gather_batch_req_state", "prepare_inputs", "prepare_attn", "sample",
                 "postprocess_sampled", "execute_model", "sample_tokens") if parts else ():
        setattr(Runner, name, _timed(f"runner {name}", getattr(Runner, name), lambda *a, **k: 0, max_rows))
    Runner.execute_model = _period("step period (execute_model to execute_model)", Runner.execute_model)


class Inkling2DSparkSpeculator(DSparkSpeculator):
    _speculator_name = "Inkling2 DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device, req_states=None):
        super().__init__(vllm_config, device)
        config = self.draft_model_config.hf_config
        assert not self.sample_from_anchor
        assert self._draft_topk is None and not self.enable_adaptive_verification
        if self.draft_logits is not None:
            # shortcut: the native Markov step returns the argmax only; wire its logits output for sampled drafts
            raise ValueError("the Inkling 2 drafter drafts greedily: leave draft_sample_method at its default")
        # Target features of every row, as the target hands them over (combine_hidden_states is the identity).
        self.hidden_states = torch.zeros(
            self.max_num_tokens, len(config.target_layer_ids) * config.hidden_size, dtype=self.dtype, device=device)
        self._lookup = _Lookup(self, req_states, device) if LOOKUP else None
        self.f_rnn = torch.zeros(self.max_num_reqs, config.hidden_size, dtype=self.dtype, device=device)
        # PAITON_INK2_DRAFT_CONF=<file.json>: per verified block, the draft probabilities of its 7 tokens and how
        # many the target accepted (an experiment: it reads back from the card every step).
        self._conf_path = os.environ.get("PAITON_INK2_DRAFT_CONF")
        self._conf: dict[int, list[float]] = {}  # request slot -> probabilities of its last drafts
        self._conf_log: list = []
        self._slots: torch.Tensor | None = None
        if CUT:
            if vllm_config.scheduler_config.async_scheduling:
                raise ValueError("PAITON_INK2_DRAFT_CUT needs --no-async-scheduling")
            _cut_draft_lists()

    def load_draft_model(self, target_model: nn.Module, target_attn_layer_names: set[str]) -> nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        model.attach_target(target_model.get_language_model())
        if os.environ.get("PAITON_INK2_DRAFT_TIME") == "3":
            _time_runner(0, False)
        elif os.environ.get("PAITON_INK2_DRAFT_TIME"):
            rows = self.max_num_reqs * self.num_query_per_req
            target_model.forward = _timed("verify forward", target_model.forward,
                                          lambda *a, **k: (k["positions"] if "positions" in k else a[1]).shape[0], rows)
            self.propose = _timed("draft step", self.propose,
                                  lambda *a, **k: (k["input_batch"] if "input_batch" in k else a[0]).num_tokens, rows)
        if os.environ.get("PAITON_INK2_DRAFT_TIME") == "2":
            # Parts of a draft step (each synchronizes; the Markov head's figure contains the base logits).
            for label, name, rows_of in (
                ("draft step: context keys", "precompute_and_store_context_kv", lambda *a, **k: a[0].shape[0]),
                ("draft step: three layers", "forward", lambda *a, **k: 0),
                ("draft step: base logits", "compute_logits", lambda *a, **k: 0),
                ("draft step: Markov head with base logits", "markov_tokens", lambda *a, **k: 0),
            ):
                setattr(model, name, _timed(label, getattr(model, name), rows_of, rows))
            self.prepare_context_anchor = _timed("draft step: Markov features", self.prepare_context_anchor,
                                                 lambda *a, **k: 0, rows)
            target_model.compute_logits = _timed("verify logits", target_model.compute_logits,
                                                 lambda *a, **k: a[0].shape[0], rows)
            _time_runner(rows, True)
        return model

    def prepare_context_anchor(self, input_batch: InputBatch, num_rejected: torch.Tensor) -> None:
        # The Markov head reads the features of each request's last committed row.
        num_reqs = input_batch.num_reqs
        self._slots = input_batch.idx_mapping[:num_reqs]
        ends = input_batch.query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        rows = self.hidden_states[(ends - 1).clamp_min(0).long()]
        self.f_rnn[:num_reqs] = self.model.compute_f_rnn(rows)

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        hidden = head_hidden[self.sample_indices[: num_reqs * self.num_speculative_steps]]
        anchors = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        if not (self._conf_path or CUT):
            self.draft_tokens[:num_reqs] = self.model.markov_tokens(hidden, self.f_rnn[:num_reqs], anchors).T
            return
        tokens, probabilities = self.model.markov_tokens(hidden, self.f_rnn[:num_reqs], anchors, True)
        self.draft_tokens[:num_reqs] = tokens.T
        rows = probabilities.T.tolist()  # per request, on the host
        if CUT:
            global _kept
            _kept = [_kept_of(row, CUT) for row in rows]
        if self._conf_path:
            self._conf.update(zip(self._slots.tolist(), rows))

    def observe_verification(self, idx_mapping: torch.Tensor, num_sampled: torch.Tensor,
                             num_rejected: torch.Tensor) -> None:
        super().observe_verification(idx_mapping, num_sampled, num_rejected)
        if self._conf_path:
            n = idx_mapping.shape[0]
            none = [0.0] * self.num_speculative_steps
            self._conf_log.append([num_sampled[:n].tolist(), num_rejected[:n].tolist(),
                                   [self._conf.get(slot, none) for slot in idx_mapping.tolist()]])
            if len(self._conf_log) % 50 == 0:
                json.dump(self._conf_log, open(self._conf_path, "w"))


class Inkling2DFlash2Speculator(DSparkSpeculator):
    """A DFlash2 draft checkpoint for Inkling 2 (`amd/dflash2.py`) on vLLM 0.32's DSpark base: the base lays out
    the block (bonus token plus seven masks), stores the context keys and runs the verify step; the draft step is
    one call of the native library, which returns the seven tokens of every request."""

    _speculator_name = "Inkling2 DFlash2"

    def __init__(self, vllm_config: VllmConfig, device: torch.device, req_states=None):
        super().__init__(vllm_config, device)
        config = self.draft_model_config.hf_config
        assert not self.sample_from_anchor
        assert self._draft_topk is None and not self.enable_adaptive_verification
        # draft_sample_method "probabilistic": the library draws the drafts of requests at a temperature above 0
        # from the selector's 16 scores and writes them to vLLM's draft_logits, so the check accepts with p / q.
        self._sample: tuple | None = None
        if self.draft_logits is not None:
            self._sample = (self.sample_idx_mapping, self.temperature, self.seeds, self.sample_pos, self.draft_logits,
                            torch.zeros(self.max_num_reqs, self.num_speculative_steps, 16, dtype=torch.int32,
                                        device=device))
        # Target features of every row, as the target hands them over (combine_hidden_states is the identity).
        self.hidden_states = torch.zeros(
            self.max_num_tokens, len(config.target_layer_ids) * config.hidden_size, dtype=self.dtype, device=device)
        self._lookup = _Lookup(self, req_states, device) if LOOKUP else None

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        return torch.float32, -float("inf")  # the library writes 16 scores per row, as vLLM's own DFlash2 path

    def load_draft_model(self, target_model: nn.Module, target_attn_layer_names: set[str]) -> nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        model.attach_target(target_model.get_language_model())
        if self._sample is not None and model.abi < 2:
            raise ValueError("sampled DFlash2 drafts (draft_sample_method probabilistic) need a drafter library of ABI 2")
        time_mode = os.environ.get("PAITON_INK2_DRAFT_TIME")
        if time_mode == "3":
            _time_runner(0, False)
        elif time_mode:
            rows = self.max_num_reqs * self.num_query_per_req
            target_model.forward = _timed("verify forward", target_model.forward,
                                          lambda *a, **k: (k["positions"] if "positions" in k else a[1]).shape[0], rows)
            self.propose = _timed("draft step", self.propose,
                                  lambda *a, **k: (k["input_batch"] if "input_batch" in k else a[0]).num_tokens, rows)
        if time_mode == "2":  # parts of a draft step, each synchronized
            model.precompute_and_store_context_kv = _timed(
                "draft step: context keys", model.precompute_and_store_context_kv, lambda *a, **k: a[0].shape[0], rows)
            model.draft = _timed("draft step: block, head and selector", model.draft, lambda *a, **k: 0, rows)
            _time_runner(rows, True)
        return model

    def _generate_draft(self, num_reqs: int, num_tokens_padded: int, attn_metadata: dict | None,
                        slot_mappings: dict[str, torch.Tensor] | None, num_tokens_across_dp: torch.Tensor | None,
                        cudagraph_runtime_mode=None) -> None:
        if attn_metadata is None:  # memory profiling run: no cache yet
            self.draft_tokens[:num_reqs] = 0
            return
        tokens = num_reqs * self.num_query_per_req
        self.draft_tokens[:num_reqs] = self.model.draft(
            self.input_buffers.input_ids[:tokens], self.input_buffers.positions[:tokens], num_reqs, attn_metadata,
            self._sample)

    def propose(self, input_batch: InputBatch, *args, **kwargs) -> torch.Tensor:
        drafts = super().propose(input_batch, *args, **kwargs)
        if self._lookup is not None and not kwargs.get("dummy_run") and not kwargs.get("is_profile"):
            self._lookup.step(input_batch, args[5] if len(args) > 5 else kwargs["num_sampled"], drafts)
        return drafts


# PAITON_INK2_LOOKUP=1 (opt-in, DFlash2 draft only): prompt-lookup drafts from the native library
# `inkling2_lookup` (PAITON_INK2_LOOKUP_SO). After each DFlash2 draft step it looks up the last 6 tokens of every
# request in a per-request table of its earlier 6-token runs and, when the request keeps more from such copies than
# from DFlash2, puts the tokens that followed the match in place of the drafts (q = 1 for a sampled request: exact).
LOOKUP = os.environ.get("PAITON_INK2_LOOKUP") == "1"
LOOKUP_SO = os.environ.get("PAITON_INK2_LOOKUP_SO", "/opt/paiton/inkling2/lib/inkling2_lookup_gfx1201.so")
LOOKUP_KEY, LOOKUP_BITS = 6, 21  # 2^21 entries (8 MiB) per request state


class _LookupCall(ctypes.Structure):  # PaitonInkling2LookupCall
    _P = ctypes.c_void_p
    _fields_ = [("tokens", _P), ("tokens_stride", ctypes.c_int64), ("total_len", _P), ("idx_mapping", _P),
                ("num_sampled", _P), ("requests", ctypes.c_int32), ("table", _P), ("table_bits", ctypes.c_int32),
                ("state", _P), ("drafts", _P), ("steps", ctypes.c_int32), ("sample_state", _P),
                ("draft_logits", _P), ("stride_state", ctypes.c_int64), ("stride_step", ctypes.c_int64),
                ("cached_ids", _P), ("key", ctypes.c_int32), ("max_insert", ctypes.c_int32)]


assert ctypes.sizeof(_LookupCall) == 136  # the library's static_assert


class _Lookup:
    def __init__(self, spec: "Inkling2DFlash2Speculator", req_states, device: torch.device):
        assert req_states is not None, "PAITON_INK2_LOOKUP needs the runner's request states"
        self.lib = ctypes.CDLL(LOOKUP_SO)
        if self.lib.PaitonInkling2LookupAbiVersion() != 1:
            raise ValueError(f"{LOOKUP_SO}: lookup library ABI {self.lib.PaitonInkling2LookupAbiVersion()}, need 1")
        n = spec.max_num_reqs
        self.spec, self.req_states, self.device = spec, req_states, device
        self.table = torch.zeros(n << LOOKUP_BITS, dtype=torch.int32, device=device)
        self.state = torch.zeros(n * self.lib.PaitonInkling2LookupStateBytes(), dtype=torch.uint8, device=device)
        self.fresh: list[int] = list(range(n))
        self.fresh_dev = torch.zeros(n, dtype=torch.int32, device=device)
        add = req_states.add_request

        def add_request(req_id, *a, **k):  # a state given to a new (or resumed) request starts empty
            add(req_id, *a, **k)
            self.fresh.append(req_states.req_id_to_index[req_id])
        req_states.add_request = add_request
        self.steps = spec.num_speculative_steps
        self.calls, self.host_s = 0, 0.0
        print(f"[paiton.lookup] armed: key {LOOKUP_KEY}, table 2^{LOOKUP_BITS} per state, {n} states, {LOOKUP_SO}",
              flush=True)

    def _stream(self):
        return torch.cuda.current_stream(self.device).cuda_stream

    def step(self, input_batch: InputBatch, num_sampled: torch.Tensor, drafts: torch.Tensor) -> None:
        t0 = time.perf_counter()
        self._step(input_batch, num_sampled, drafts)
        self.host_s += time.perf_counter() - t0

    def _step(self, input_batch: InputBatch, num_sampled: torch.Tensor, drafts: torch.Tensor) -> None:
        if self.fresh:
            states = sorted(set(self.fresh))
            self.fresh.clear()
            self.fresh_dev[: len(states)].copy_(torch.tensor(states, dtype=torch.int32), non_blocking=False)
            rc = self.lib.PaitonInkling2LookupReset(ctypes.c_void_p(self.state.data_ptr()),
                                                     ctypes.c_void_p(self.table.data_ptr()), LOOKUP_BITS,
                                                     ctypes.c_void_p(self.fresh_dev.data_ptr()), len(states),
                                                     self.steps, ctypes.c_void_p(self._stream()))
            assert rc == 0, f"PaitonInkling2LookupReset {rc}"
        rs, spec = self.req_states, self.spec
        tokens, total = rs.all_token_ids.gpu, rs.total_len.gpu
        idx = input_batch.idx_mapping
        assert tokens.dtype == torch.int32 and total.dtype == torch.int32 and idx.dtype == torch.int64
        assert drafts.dtype == torch.int64 and drafts.is_contiguous() and drafts.shape[1] == self.steps
        ns = num_sampled if num_sampled.dtype == torch.int32 else num_sampled.to(torch.int32)
        call = _LookupCall(tokens=tokens.data_ptr(), tokens_stride=tokens.stride(0), total_len=total.data_ptr(),
                           idx_mapping=idx.data_ptr(), num_sampled=ns.data_ptr(), requests=input_batch.num_reqs,
                           table=self.table.data_ptr(), table_bits=LOOKUP_BITS, state=self.state.data_ptr(),
                           drafts=drafts.data_ptr(), steps=self.steps, key=LOOKUP_KEY, max_insert=1 << 17)
        if spec._sample is not None:
            sample_state, _, _, _, logits, cached = spec._sample
            call.sample_state, call.draft_logits, call.cached_ids = (sample_state.data_ptr(), logits.data_ptr(),
                                                                     cached.data_ptr())
            call.stride_state, call.stride_step = logits.stride(0), logits.stride(1)
        rc = self.lib.PaitonInkling2LookupStep(ctypes.byref(call), ctypes.c_void_p(self._stream()))
        assert rc == 0, f"PaitonInkling2LookupStep {rc}"
        self.calls += 1
        if LOOKUP_LOG and self.calls % 500 == 0:  # lookup and DFlash2 steps per state (synchronizes: tests only)
            words = self.state.view(torch.int32).view(spec.max_num_reqs, -1).cpu()
            print(f"[paiton.lookup] calls {self.calls}: host {1e6 * self.host_s / self.calls:.1f} us per call; "
                  f"lookup/DFlash2 steps per state {[(int(w[-2]), int(w[-1])) for w in words]}", flush=True)


LOOKUP_LOG = os.environ.get("PAITON_INK2_LOOKUP_LOG") == "1"
