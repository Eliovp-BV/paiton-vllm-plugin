# Qwen3.8 Flash Next on two R9700

[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) on two AMD Radeon AI PRO R9700 (32 GB each), served
by vLLM 0.29 on ROCm 10 with tensor parallel 2 and the Paiton plugin. It is regular vLLM with the Paiton plugin and our
own kernels, not a custom engine.

There are two weight sets and one launcher. The 3-bit set is the fastest and sits entirely in VRAM: **287.2 tok/s** for
one request and 712.2 tok/s for eight. The 4-bit set has the 16-bit model's task scores and keeps part of the experts
in system RAM: 245.3 tok/s for one request. The 16-bit model itself (about 360 GB) does not fit on two R9700.

From a checkout of this repository, the fastest mode starts with:

```bash
bash models/Qwen3.8-Flash-Next/run-flashnext.sh --fn-worker native
```

It needs 128 GB or more of host RAM; the table below has the command for other hosts and uses. Add `--dry-run` to any
command to check RAM, GTT limit, GPU links and disk first: it prints what is missing.

[Which command](#which-command-do-i-run) · [Requirements](#requirements) · [Use the server](#use-the-server) ·
[Native worker](#native-worker-opt-in) · [Prefix caching](#prefix-caching-on-the-native-worker) ·
[Session hibernation](#session-hibernation-extend-cache) · [Speed](#speed) · [Accuracy](#accuracy) ·
[Troubleshooting](#troubleshooting) · [Options](#options)

Pages per weight set: [3-bit](README-3bit.md) · [4-bit](README-4bit.md) · [release notes](RELEASE-NOTES.md) ·
[all measurements](BENCHMARKS.md).

## Which command do I run?

Every command starts with `bash models/Qwen3.8-Flash-Next/`.

| I want … | Run | What I get | Host RAM |
|---|---|---|---|
| The fastest chat and code | `run-flashnext.sh --fn-worker native` | 3-bit, 287.2 tok/s for one request, 712.2 tok/s for 8, 98K-token window | 128 GB+ |
| The most accurate answers | `run-flashnext-4bit.sh --fn-worker native` | 4-bit, 245.3 tok/s for one request, 566.7 tok/s for 8, 98K-token window | 196 GB+ |
| Agents and coding tools (long conversations resent every turn) | `run-flashnext-4bit.sh --fn-worker native --prefix-caching` | 4-bit, 262K-token window; a repeated 200K-token prompt starts answering in 0.85 s instead of 33.62 s; 206.9 tok/s for one request | 196 GB+ |
| Agents and coding tools on the 3-bit | `run-flashnext.sh --fn-worker native --prefix-caching` | 3-bit, 262K-token window with speculative decoding; a repeated 200K-token prompt in 0.68 s instead of 25.84 s; 252.6 tok/s for one request | 128 GB+ |
| Agents and coding tools on a host below 120 GB | the same command | with 63 GiB of RAM available the launcher keeps speculative decoding and the 262K-token window: 252.4 tok/s for one request under a 96 GiB memory limit. Below that (a 64 GB machine) it serves the 3-bit without speculative decoding, 98K-token window, 101 tok/s | 64 GB+ |
| The 4-bit on a 64-128 GB host | `run-flashnext-4bit.sh` | 4-bit on the torch worker, about 190 tok/s for one request; the launcher picks the memory layout | 64 GB+ ([layouts](README-4bit.md#system-ram)) |
| Image input | `run-flashnext-4bit.sh --vision` | 4-bit with images up to 4K (torch worker) | as above |
| 200K-token prompts on the 3-bit | `run-flashnext-200k.sh` | 3-bit, 200,000-token window, speculative decoding off, about 100 tok/s | 128 GB+ |

Without `--fn-worker native` every command serves the torch worker, as in the earlier releases.

<a id="prerequisites"></a>

## Requirements

| Need | Detail |
|---|---|
| GPUs | Two AMD Radeon AI PRO R9700 (32 GiB each) on a ROCm 10 host driver |
| Docker | GPU device access: `/dev/kfd`, `/dev/dri`; groups `video`, `render` |
| Python | `python3` 3.10 or newer and `pip install huggingface_hub`. The launcher downloads the weights and the base model's tokenizer files through it. |
| Disk | 116 GB (3-bit) or 133 GB (4-bit) of weights, plus the image: 41 GB for the 3-bit torch modes, about 56 GB for the 4-bit and every native mode (the 3-bit `--fn-worker native` image adds one layer of about 7.6 GB) |

Host RAM per mode. The launcher checks it and stops with the reason; `--dry-run` prints it.

| Mode | Host RAM |
|---|---|
| 3-bit `--fn-worker native` (also `--mode 3bit-long-cache-mtp-native`) | about 60 GiB of free GTT: 128 GB+ at the default GTT limit (half the RAM) |
| 3-bit `--fn-worker native --prefix-caching` | speculative decoding (`3bit-long-cache-mtp-native`) with about 60 GiB of free GTT (128 GB+ at the default GTT limit), or on user-pointer host pools with at least 63 GiB of RAM available; below that the launcher says why and serves `3bit-cache-native` (speculative decoding off) from about 64 GB |
| `--mode 3bit-cache-native`, `3bit-long-cache-native` | from about 64 GB (RAM prefix tier from about 79 GiB) |
| 4-bit `--fn-worker native`, with or without `--prefix-caching` | a GTT limit of about 98 GiB: 196 GB+ at the default GTT limit; smaller hosts are refused and pointed at the modes that fit |
| 3-bit torch default | 128 GB+ |
| 4-bit torch default | 256 GB as benchmarked; 128, 96 and 64 GB with automatic layouts ([4-bit page](README-4bit.md#system-ram)) |

## Use the server

The first start of a mode downloads and verifies the weights, then takes about five to six minutes. Wait for
`launcher: READY on port …`. Add `--detach` to run in the background (`docker logs -f <name>` follows the log).

| Setting | Value |
|---|---|
| API | `http://127.0.0.1:18982/v1`, or `http://<this-machine-ip>:18982/v1` |
| Model name | `Qwen3.8-Flash-Next` |
| API key | none unless you set one: `PAITON_API_KEY=<key> bash models/Qwen3.8-Flash-Next/run-flashnext.sh`. Clients send it as the bearer token. `--api-key KEY` works too but shows in the process list. |

The server listens on all interfaces; `--host 127.0.0.1` keeps it local. Use a key or a firewall if the machine is
reachable from untrusted networks.

```bash
curl --fail http://127.0.0.1:18982/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Write a Python function to remove duplicates from a list."}],"max_tokens":256,"stream":true}'
```

The model thinks before it answers unless the request sets `"chat_template_kwargs": {"enable_thinking": false}`. The
thinking comes back in `reasoning`, the answer in `content`, tool calls as `tool_calls`.

Send prompts of 100K+ tokens from a file (`-d @request.json`) with a client timeout of a few minutes.

Stop the server with `docker stop paiton-flashnext` (or the name you started it with) before switching mode.

## Native worker (opt-in)

`--fn-worker native` runs the model in the native Paiton worker instead of the torch worker. vLLM keeps the API
server, the scheduler and the KV cache manager. It is the fastest path.

There is no automatic fallback: on a host that does not fit, the launcher stops and says why. There is no image input
(`--vision` is torch-only).

The images are pinned and pulled by digest. The 3-bit native mode (`run-flashnext.sh --fn-worker native`) runs its own
image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261129-k5-v1` @
`sha256:1dbfaba0c47c7795b0569eb9510bf767366b891237eaee475f5bb908096c4ae2`. It is the 7 November image plus one layer of about 7.6 GB, and a host that has the
7 November image pulls only that layer. The 3-bit with `--prefix-caching` (`3bit-long-cache-mtp-native`) runs
`ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261203-kvc-v1` @
`sha256:a1f821def6da49b4556b6a1790f64ab20825500f2758c3d784541d5d1cc7a61b`: the 7 November image plus one layer of about
14 MB (with `--extend-cache` it stays on the 7 November image). Every other native mode keeps the
7 November image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261107-hib-v1` @
`sha256:4c952985709a7c8feccdda9ca68db087f83b3b24ab75a547e7167a32c618f93c`. That one is the 26 October image plus
[session hibernation](#session-hibernation-extend-cache); without `--extend-cache` its modes keep the 26 October
limits and sizing. KV profiles, drafters, repeatability and the opt-in decode interleave are in
[BENCHMARKS.md](BENCHMARKS.md#native-worker-details).

In the 3-bit native mode a single request drafts more tokens per step (host-picked draft depth). At temperature 0 it
drafts 4 per step (it was 3). Above temperature 0 it drafts 3 to 5: the host reads the drafter's probabilities while
the step runs and asks for a 4th or 5th draft when the earlier ones are likely enough. With two or more requests in the
batch a step drafts 3, as before. The model checks every draft before it is sent: a wrong draft costs time, never a
wrong token. `--native-env PAITON_FN_SPEC_HOST=0` switches the host-picked depth off (4 drafts at any temperature).

### Request-API limits

The native worker answers these request fields with HTTP 400 and a message that names the field. The torch worker
serves them.

| Area | Refused on the native worker |
|---|---|
| Log probabilities | `logprobs`, `top_logprobs`, `prompt_logprobs` |
| Structured output | `response_format`, structured outputs, guided JSON |
| Tool calls | `strict: true` tools, and `tool_choice` `"required"` or a named tool. Plain `auto` tool calling works. |
| Penalties | `presence_penalty`, `frequency_penalty`, `repetition_penalty` |
| Sampling | `top_k` outside 1..32 at temperature > 0 (the server default 20 is fine) |
| Other | `min_tokens`, `allowed_token_ids`, `bad_words`, `thinking_token_budget` |

`min_p` and `logit_bias` are refused by vLLM itself with speculative decoding, on both workers. We are working on these
limits for a next release.

### Prefix caching on the native worker

An agent or coding tool resends the whole conversation every turn; with `--prefix-caching` the shared part is reused instead of
read again, with the same tokens as a cold start. Blocks evicted from VRAM go to a RAM prefix tier sized from the host (up to
16 GiB per GPU on the 4-bit: 1,089 blocks of 2,048 tokens, of which every session also keeps 14 for its recurrent state, so
about (1,089 - 14 x sessions) x 2,048 tokens: 1.9M for 11 sessions). Sessions that do not fit come back cold (correct output,
cold speed). When sessions taking turns need more than that, the tier keeps whole sessions and drops the most recently served
other one: in our 11-session test (2.05M tokens) 9 of 11 resumed from the tier in about 1 s
([details](BENCHMARKS.md#native-prefix-caching-details)).

| Repeated prompt, time to first token (cold → hit) | 4-bit `--fn-worker native --prefix-caching` | 3-bit `--fn-worker native --prefix-caching` |
|---|---:|---:|
| 32K tokens | 5.25 → 0.69 s | 3.93 → 0.54 s |
| 90K tokens | 14.68 → 0.78 s | 11.07 → 0.60 s |
| 200K-token prompt | 33.62 → 0.85 s | 25.84 → 0.68 s |
| Idle session resumed from the RAM tier | 145K-200K: 0.98-1.17 s (cold 21-30 s) | 200K: 0.88-0.94 s (cold 25.6-25.8 s) |

On a host with less than 63 GiB of RAM available the 3-bit runs without speculative decoding (98K window): 32K 3.69 → 0.27 s, 90K 10.51 → 0.32 s.

On the 4-bit, `--native-kv-tier off` is faster for single requests (232.6 instead of 206.9 tok/s, 24 Oct) when your sessions fit in
VRAM (about 311K tokens). On the 3-bit the tier costs no decode speed since the 3 December release (252.6 tok/s with it, 252.4 without). Modes, tier sizing, tested host sizes and limits:
[BENCHMARKS.md](BENCHMARKS.md#native-prefix-caching-details).

<a id="session-hibernation-extend-cache"></a>

<a id="session-hibernation-with---extend-cache-opt-in-new-7-november"></a>

### Session hibernation with `--extend-cache` (opt-in)

Add `--extend-cache` to a `--fn-worker native --prefix-caching` command. The launcher then sizes the cache tiers behind VRAM
from your host, and it can keep sessions on an NVMe/SSD, where they survive a server restart:

```bash
bash models/Qwen3.8-Flash-Next/run-flashnext-4bit.sh --fn-worker native --prefix-caching --extend-cache
```

With `--extend-cache` (or `--extend-cache auto`) the launcher uses system RAM when the RAM tier would hold at least 1.25x the
GPU pool. Otherwise it puts the tier on NVMe/SSD, behind a small RAM staging tier that holds one session.
`--extend-cache ram` and `--extend-cache disk` force one or the other.

The disk tier lives in `--disk-cache-dir` (default `~/.cache/paiton/flashnext/kv-disk`), one folder per configuration. Its
cap is `--disk-cache-gib`, by default 64 GiB or a quarter of the free space, whichever is smaller; past the cap the oldest
blocks are removed. The launcher refuses a spinning disk unless you pass `--disk-cache-allow-hdd`.

The disk files are derived from your prompts and stay on that disk until you remove them. The folder is readable by your
user only (mode 0700), and the files are not encrypted. `--wipe-disk-cache` removes every disk-tier folder and exits.

We measured on two R9700 in a PCIe 4.0 x16 host with an NVMe SSD. Restore times from RAM and disk depend on the PCIe
generation and the drive, so a PCIe 3.0 or 5.0 host will give different numbers.

| Test | Result |
|---|---|
| Resume after a full server restart, 33K-90K-token sessions | 4-bit: 0.7-1.3 s from NVMe instead of 5.4-15.1 s cold. 3-bit with the server limited to 64 GB: 0.29-0.39 s instead of 3.8-6.9 s |
| Output after a resume | the same tokens as a cold start in every test |
| 11 sessions taking turns, 2.05M tokens, 1.5x the RAM tier | 11 of 11 resumed from RAM or disk, median 1.33 s (RAM tier only: 9 of 11) |
| `kill -9` during a store, then a restart | no damaged hit: the session resumes, or reads its prompt again, with the same tokens |
| Decode, one request, 4-bit | 205.7 tok/s with the disk tier, 232.5 tok/s with no tier: the same cost as the RAM tier (about 11 %) |
| 64 GB host (3-bit without speculative decoding) | session resume works there (the RAM tier is off at this host size) |

There is no image input, and the disk tier works only in the native prefix-caching modes. If your sessions fit in VRAM,
`--native-kv-tier off` is faster for single requests on the 4-bit (see above).

Known issue: after a server restart with `--extend-cache disk`, the GPU driver can evict the GPU queues for 6-13 ms in total
shortly after the server is ready. We saw it in 2 of 8 restart tests (3 of 24 resumes). Outputs were identical every time and
resume times were not affected. We have not found the cause yet.

### Host requirements

See the host RAM table under [Requirements](#requirements). `--memory GIB` caps the server container's RAM and sizes the
checks and the RAM tier as on a host with GIB of RAM.

## Speed

BetterBench 0.6.0 standard profile on two R9700 through this launcher, unique prompts (no prefix-cache hits). Decode is
weighted over eight prompt categories. The 3-bit `--fn-worker native` row: 29 Nov 2026, mean of two runs
([against the previous release](BENCHMARKS.md#release-20261129)). The other native rows: 24 Oct 2026, one run each.

| Command | Decode, 1 request | 8 requests | Prefill, 64K prompt | Time to first token (p50) | Window |
|---|---:|---:|---:|---:|---:|
| 3-bit `--fn-worker native` | **287.2 tok/s** | **712.2 tok/s** | 8,392 tok/s | 56 ms | 98,304 |
| 4-bit `--fn-worker native` | **245.3 tok/s** | **566.7 tok/s** | 7,788 tok/s | 65 ms | 98,304 |
| 4-bit `--fn-worker native --prefix-caching` | 206.9 tok/s | 477.6 tok/s | 7,226 tok/s | 107 ms | 262,144 |
| 3-bit `--fn-worker native --prefix-caching` | 252.6 tok/s | 651.9 tok/s | 8,358 tok/s | 82 ms | 262,144 |
| 3-bit `--fn-worker native --prefix-caching`, 96 GiB memory limit | 252.4 tok/s | 636.7 tok/s | | 81 ms | 262,144 |
| 3-bit `--fn-worker native --prefix-caching`, less than 63 GiB of RAM available | 101.0 tok/s | 403.4 tok/s | 8,731 tok/s | 73 ms | 98,304 |
| 3-bit default (torch worker) | 216.3 tok/s | 565.1 tok/s | 8,161 tok/s ¹ | 117 ms | 98,304 |
| 4-bit default (torch worker) | 189.8 tok/s | 420.7 tok/s | 6,991 tok/s ¹ | 121 ms | 98,304 |

¹ measured in the 200K modes (`run-flashnext-200k.sh`, `run-flashnext-4bit-200k.sh`). The torch rows are from 10-11 Oct, the
3-bit cache row from 23 Oct. A second benchmark (LocalMaxxing) and all details: [BENCHMARKS.md](BENCHMARKS.md). How we
tested: [below](#how-we-tested).

## Accuracy

Task scores, with the same questions for every model ([how we tested](#how-we-tested)):

| Task | 16-bit model | 3-bit | 4-bit |
|---|---:|---:|---:|
| GSM8K (grade-school math, 1,319 questions) | 96.9 % | 97.4 % | 96.8 % |
| HumanEval (Python coding, 164 problems) | 96.3 % | 94.5 % | 96.3 % |
| MMLU-Pro (knowledge and reasoning, 1,400 questions) | 84.7 % | 83.6 % | 83.7 % |

GSM8K asks school math word problems, HumanEval asks for Python functions that must pass tests, MMLU-Pro asks hard
multiple-choice questions across 14 subjects. No difference to the 16-bit model is statistically significant ("within noise");
for scale, the 16-bit model itself moves by up to 1.2 points between two runs with different random seeds.

Closeness to the 16-bit model:

| Measure | 3-bit | 4-bit |
|---|---:|---:|
| KL to the 16-bit model, free / routing locked (0 = identical; lower is better) | 0.0550 / 0.0367 | 0.0306 / 0.0166 |
| Same most likely next token as the 16-bit model | 91.18 % | 93.36 % |
| Long documents (8K-32K tokens): extra uncertainty against the 16-bit model | +0.35 % | +0.16 % |
| Needles found in a 131K-token prompt | 40 of 40 | 40 of 40 |
| AI2D science diagrams with images (16-bit: 85.3 %) | 81.8 % ² | – |

KL measures how far the model's next-word probabilities are from the 16-bit model's; two correct 16-bit implementations already
differ by about 0.008. "Routing locked" gives both models the same experts and isolates the rounding error. AI2D asks multiple-choice
questions about science diagrams.
² measured through an emulation of the 3-bit arithmetic; the 3-bit modes take text only.

The 3-bit weights of this release are Hugging Face revision `a100b3ae`, the default 3-bit download. On a host with older 3-bit
weights, the launcher downloads them into a fresh folder (`~/paiton-models/Qwen3.8-Flash-Next-W3A8-a100b3ae`) and says once
that the old folder can be deleted; an explicit `--weights DIR` with other weights is served as is, with a warning. Full
tables and intervals: the model cards ([W3A8](https://huggingface.co/EliovpAI/Qwen3.8-Flash-Next-W3A8-Paiton-RDNA4),
[W4A8](https://huggingface.co/EliovpAI/Qwen3.8-Flash-Next-W4A8-Paiton-RDNA4)).

## Troubleshooting

| What you see | What it means |
|---|---|
| "It is slow" during a long prompt | Every 10 s the server log prints `Avg prompt throughput … Avg generation throughput …`. Before the first token of a long request the server is reading the prompt (a 64K-token prompt takes about 8 s on the 3-bit and 9 s on the 4-bit). Generation throughput is near zero then by design. |
| An agent reads the whole conversation again every turn | Use `--prefix-caching` ([above](#prefix-caching-on-the-native-worker)). The log's *Prefix cache hit rate* shows the reuse. |
| `Waiting: N reqs` above 0 | The server is at its concurrency (8 requests) or its KV cache is full. |
| Pauses right after start | After `/health` answers, the launcher drops the checkpoint from the page cache and waits (at most 30 s) until the kernel has finished compacting host memory, which can pause the GPUs. `--settle-s 0` and `--keep-page-cache` turn this off. |

## Options

| Group | Flags |
|---|---|
| Mode | `--mode decode\|prefill-long\|decode-nopf\|prefill-long-nopf\|4bit\|4bit-200k\|4bit-cache\|4bit-long\|4bit-xl\|3bit-cache-native\|3bit-long-cache-native\|4bit-long-cache-native\|4bit-long-cache-mtp-native\|3bit-long-cache-mtp-native` |
| Worker and cache | `--fn-worker torch\|native`, `--prefix-caching`, `--native-kv-tier auto\|GIB\|off`, `--kv-profile capacity\|speed`, `--kv-cache-memory-bytes` |
| Session hibernation | `--extend-cache [auto\|ram\|disk]`, `--disk-cache-dir DIR`, `--disk-cache-gib GIB`, `--disk-cache-allow-hdd`, `--wipe-disk-cache` |
| Memory layout | `--memory GIB`, `--host-pools auto\|gtt\|userptr`, `--expert-vram-gib`, `--ple-host auto\|pinned\|pageable\|filebacked`, `--ple-raw-dir DIR`, `--expert-cold auto\|off\|SHARE`, `--expert-cold-dir DIR` |
| Drafter and images | `--drafter distilled\|stock`, `--vision`, `--vision-max-pixels N\|2mp\|4k` |
| Server | `--port`, `--host ADDRESS`, `--api-key KEY`, `--name`, `--served-model-name`, `--detach` |
| Paths and devices | `--weights DIR`, `--cache DIR`, `--image REF`, `--devices GPU-...,GPU-...` |
| Start-up | `--settle-s`, `--keep-page-cache`, `--dry-run` |

The launcher picks the image per mode: the 3-bit torch modes run the 3-bit image (`...-20261010-r2`), the 4-bit torch
modes `...-20261017-r1`, the 3-bit native mode (`--mode decode --fn-worker native`) `...-20261129-k5-v1`, the 3-bit
native mode with `--prefix-caching` `...-20261203-kvc-v1`, every other native mode `...-20261107-hib-v1`.

<a id="how-the-numbers-were-taken"></a>

## How we tested

| What | How |
|---|---|
| Hardware | Two AMD Radeon AI PRO R9700 (32 GB each), PCIe 4.0 x16 host with 251 GiB of RAM. The 16-bit reference does not fit there (about 360 GB): it is the original checkpoint served with stock vLLM on a larger AMD GPU server. |
| Serving | Every number comes from the server exactly as the launcher ships it, through its OpenAI-compatible API. |
| Task benchmarks | Thinking on (the model's default chat template); temperature 1.0, top-p 0.95, top-k 20; replies capped at 16,384 tokens, and a capped reply counts as wrong. The same prompts and the same per-question seed for every model. Full GSM8K (1,319), HumanEval (164, run in a sandbox) and MMLU-Pro (1,400: 100 per subject, 14 subjects). Differences are paired per question: 95 % confidence intervals and an exact McNemar test. |
| Closeness to the 16-bit model | KL, top-1 and long-document numbers come from an emulation of the served arithmetic on a 294,912-position evaluation corpus and 44 held-out documents of 8K-32K tokens; needles from the running server. |
| Speed | BetterBench 0.6.0 standard profile: 20 passes per category after warm-up, unique prompts (no prefix-cache hits), 1/2/4/8 concurrent requests x 48, prefill depths 2K-128K, exact bf16 activations on the wire. LocalMaxxing v0.1.54 (its matrix with 1 and 8 requests and 8,192 output tokens): one warm-up request, three runs on one server, the median run kept. Raw outputs: `benchmarks/`; tables: [BENCHMARKS.md](BENCHMARKS.md). |

The launcher leaves `HSA_ENABLE_IPC_MODE_LEGACY` unset. That is ROCr's default IPC path, which also works with the
in-tree amdgpu driver. Set `HSA_ENABLE_IPC_MODE_LEGACY=1` in your environment to force the legacy path.

## Files

`run-flashnext*.sh` (the wrappers), `launch-flashnext.py` (the launcher; also builds the runtime view `<weights>-view` once),
`modes.json` (environment and engine arguments of every mode), `README.md`, `README-3bit.md`, `README-4bit.md`,
`RELEASE-NOTES.md`, `BENCHMARKS.md`, `THIRD_PARTY_NOTICES.md`, `runtime.lock.json` and `checkpoint.lock.json` (what this release
was built from and tested with), `Dockerfile` + `prepare_image_context.py` + `build-context.lock.json` (rebuild the image, see
REPRODUCE.md), `release-audit.json`, `deployment-check.json`, `metrics.json` and `benchmarks/` (raw BetterBench outputs).
