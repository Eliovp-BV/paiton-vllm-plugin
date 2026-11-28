# SPDX-License-Identifier: Apache-2.0
"""Draft length per request from its own acceptance history (opt-in, `PAITON_INK2_DRAFT_POLICY=1`).

The scheduler sizes each verify step before the drafts of the step before exist (async scheduling), so the length
can only come from history. That keeps the output exact: the length is fixed before the step's random draws, and the
check is the standard one for any length.

Model: a request accepts each further draft with one chance `a` (the per-position rates we measured are flat, 0.70 to
0.80), estimated from the positions it reached in recent steps. A step costs T0 + REQ_MS per further request + ROW_MS per row. Drafts of all running
requests are added in falling a^i order while one more row brings more tokens per ms than the step has. At one request
that is 4 drafts at a = 0.6, 5 at 0.7 (today's default) and 7 at 0.8.

The launcher sets the batch table to 7 drafts (`[[1, 1, 7]]`), so the scheduler leaves 7 slots per request and this
hook trims them. Runs in the scheduler process; `install()` is a no-op unless the switch is set.
"""

import heapq
import os

ENABLED = os.environ.get("PAITON_INK2_DRAFT_POLICY") == "1"
# Step cost without rows at 1 request, and per further request: from the 28 Nov mirror's step rates on the v1.2.0 default
# (1 request, 6 rows: 26.9 ms; 4 requests, 20 rows: 70 ms; with ROW_MS 1.15).
# T0 18 is the one-request cost the first mirror ran with (T 1.0 +6.4 %); 20 gave +4.3 % there (second mirror).
T0_MS = float(os.environ.get("PAITON_INK2_DRAFT_T0_MS", "18"))
ROW_MS = float(os.environ.get("PAITON_INK2_DRAFT_ROW_MS", "1.15"))  # per verified row: 4 vs 5 drafts = +4.6-4.8 % steps/s
REQ_MS = float(os.environ.get("PAITON_INK2_DRAFT_REQ_MS", "9"))
# PAITON_INK2_DRAFT_POLICY_MAX=<n>: the policy chooses only while at most n requests decode; with more, every request
# gets REST drafts (today's table: 4 from two requests on). 0 = no limit.
# Default 1 (28 Nov mirrors): with the policy at 4 requests, T 1.0 came out 0.3 % under the old arms (264.8 / 265.0 against
# 265.5 / 265.8 tok/s), so above one request today's table counts stay.
MAX_REQS = int(os.environ.get("PAITON_INK2_DRAFT_POLICY_MAX", "1"))
REST = int(os.environ.get("PAITON_INK2_DRAFT_POLICY_REST", "4"))
DECAY = 0.92  # per step: about 12 steps of memory
PRIOR_TRIALS = 4.0


class Policy:
    def __init__(self, kmax: int, t0: float = T0_MS, row: float = ROW_MS, req: float = REQ_MS):
        self.kmax, self.t0, self.row, self.req = kmax, t0, row, req
        self.stats: dict[str, list[float]] = {}  # request id -> [accepted, reached] (decayed counts)
        self.prior = 0.7  # running mean over all requests, the start of a new request
        self.steps = 0
        self.hist: dict[int, int] = {}  # draft count -> request steps (for the log)

    def observe(self, req_id: str, offered: int, accepted: int) -> None:
        if offered <= 0:
            return
        reached = accepted + (accepted < offered)  # positions 1..accepted passed, the next one was tried and failed
        s = self.stats.setdefault(req_id, [0.0, 0.0])
        s[0] = DECAY * s[0] + accepted
        s[1] = DECAY * s[1] + reached
        self.prior = 0.99 * self.prior + 0.01 * (accepted / reached)

    def chance(self, req_id: str) -> float:
        acc, reached = self.stats.get(req_id, (0.0, 0.0))
        return min((acc + PRIOR_TRIALS * self.prior) / (reached + PRIOR_TRIALS), 0.99)

    def lengths(self, req_ids: list[str]) -> list[int]:
        """Draft count per request for one step (at least 1 each)."""
        a = [self.chance(r) for r in req_ids]
        k = [1] * len(a)
        tokens = sum(1 + x for x in a)
        ms = self.t0 + self.req * (len(a) - 1) + self.row * 2 * len(a)
        heap = [(-x * x, j) for j, x in enumerate(a) if self.kmax > 1]
        heapq.heapify(heap)
        while heap:
            gain, j = heap[0]
            gain = -gain
            if gain * ms <= tokens * self.row:  # one more row lowers tokens per ms
                break
            heapq.heappop(heap)
            k[j] += 1
            tokens += gain
            ms += self.row
            if k[j] < self.kmax:
                heapq.heappush(heap, (-gain * a[j], j))
        return k

    def forget(self, live: set[str]) -> None:
        for r in [r for r in self.stats if r not in live]:
            del self.stats[r]


def _self_check() -> None:
    p = Policy(7)
    for a, want in ((0.6, 4), (0.7, 5), (0.8, 7)):
        p.prior = a
        assert p.lengths(["x"]) == [want], (a, p.lengths(["x"]))
    p.prior = 0.7
    assert p.lengths(["a", "b", "c", "d"]) == [4, 4, 4, 4]  # the table's count at 4 requests
    p.observe("y", 5, 5)
    p.observe("y", 5, 5)
    assert p.chance("y") > 0.7 and p.chance("z") == p.chance("never seen")


_self_check()


def install() -> None:
    if not ENABLED:
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler, "_paiton_draft_policy", False):
        return
    schedule, stats = Scheduler.schedule, Scheduler.make_spec_decoding_stats

    def make_spec_decoding_stats(self, spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                                 num_invalid_spec_tokens, request_id):
        policy = getattr(self, "_paiton_policy", None)
        if policy is not None:
            invalid = (num_invalid_spec_tokens or {}).get(request_id, 0)
            policy.observe(request_id, num_draft_tokens - invalid, num_accepted_tokens)
        return stats(self, spec_decoding_stats, num_draft_tokens, num_accepted_tokens, num_invalid_spec_tokens,
                     request_id)

    def scheduled(self, *args, **kwargs):
        policy = getattr(self, "_paiton_policy", None)
        if policy is None and self.num_spec_tokens:
            policy = self._paiton_policy = Policy(self.num_spec_tokens)
            # print, not the logger: the plugin's module loggers are below vLLM's level (lesson 23: an opt-in says it armed)
            print(f"[paiton.draft_policy] armed: kmax {self.num_spec_tokens}, T0 {policy.t0:.2f} ms, row "
                  f"{policy.row:.2f} ms, request {policy.req:.2f} ms, policy up to {MAX_REQS or 'any'} requests "
                  f"(else {REST} drafts)", flush=True)
        if policy is not None:
            reqs = [r for r in self.running if r.spec_token_ids and not r.is_prefill_chunk]
            if reqs:
                ks = (policy.lengths([r.request_id for r in reqs]) if not MAX_REQS or len(reqs) <= MAX_REQS
                      else [min(REST, policy.kmax)] * len(reqs))
                for r, k in zip(reqs, ks):
                    if len(r.spec_token_ids) > k:
                        r.spec_token_ids = r.spec_token_ids[:k]
                    policy.hist[k] = policy.hist.get(k, 0) + 1
            policy.steps += 1
            if policy.steps % 2000 == 0:
                print(f"[paiton.draft_policy] {policy.steps} steps: drafts per request step {dict(sorted(policy.hist.items()))}",
                      flush=True)
            if policy.steps % 1000 == 0:
                policy.forget({r.request_id for r in self.running})
        return schedule(self, *args, **kwargs)

    Scheduler.schedule = scheduled
    Scheduler.make_spec_decoding_stats = make_spec_decoding_stats
    Scheduler._paiton_draft_policy = True
