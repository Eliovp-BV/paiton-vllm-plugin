# Qwen3.8 Flash Next 3-bit on two R9700: the fastest

[Overview: 3-bit or 4-bit?](README.md) · [Release notes](RELEASE-NOTES.md) · [Benchmarks](BENCHMARKS.md) ·
weights: [EliovpAI/Qwen3.8-Flash-Next-W3A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-Flash-Next-W3A8-Paiton-RDNA4)

[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) with mixed 3-bit experts. Everything runs from VRAM:
**287.2 tok/s** for a single request and 712.2 tok/s at 8 requests with `--fn-worker native` (216 / 565 tok/s on the
torch-worker default).

It is served by vLLM 0.29 on ROCm 10 with tensor parallel 2 and the Paiton plugin (native grouped MoE, native
collectives, native hidden-chain and sampled MTP drafts): regular vLLM with our own kernels, not a custom engine. The
default commands serve the torch worker; `--fn-worker native` is the faster native Paiton worker
([below](#native-worker-opt-in)).

[Run it](#run-it) · [Hardware](#hardware) · [Native worker](#native-worker-opt-in) · [Long context](#long-context) ·
[Speed](#speed) · [Accuracy](#accuracy) · [Known issues](#known-issues-and-limitations)

## Run it

Requirements: [Hardware](#hardware) below and the common [requirements](README.md#requirements). The first start downloads and
verifies the weights (SHA256SUMS) into `~/paiton-models/Qwen3.8-Flash-Next-W3A8-a100b3ae` (`--weights DIR` to change it).

```bash
bash models/Qwen3.8-Flash-Next/run-flashnext.sh            # decode mode (default): 98,304-token window, speculative decoding on
bash models/Qwen3.8-Flash-Next/run-flashnext-200k.sh       # 200,000-token mode (prefill-long): speculative decoding off
bash models/Qwen3.8-Flash-Next/run-flashnext-exact.sh      # exact-arithmetic prefill, about 7 % slower
bash models/Qwen3.8-Flash-Next/run-flashnext-cached.sh     # decode mode with prefix caching (agents and coding tools)
bash models/Qwen3.8-Flash-Next/run-flashnext.sh --fn-worker native   # opt-in: decode mode on the native worker
bash models/Qwen3.8-Flash-Next/run-flashnext.sh --fn-worker native --prefix-caching   # native prefix caching (3bit-long-cache-mtp-native; 3bit-cache-native below 63 GiB of available RAM)
```

By hand: `python3 models/Qwen3.8-Flash-Next/launch-flashnext.py --mode decode|prefill-long|decode-nopf|prefill-long-nopf [--prefix-caching] [--dry-run]`
(`--mode decode` also takes `--fn-worker native [--drafter stock] [--prefix-caching]`; `--mode 3bit-cache-native|3bit-long-cache-native`
take `--native-kv-tier auto|GIB|off` and `--memory GIB`).

### Agents and coding tools: add `--prefix-caching`

An agent resends the whole conversation every turn; with the prefix cache the
shared part is reused instead of read again: a repeated 64K-token prefix reaches its first token in 0.35 s instead of 9.6 s, with
identical output. It is opt-in because the speed table is measured without it (the benchmark never repeats a prefix). The launcher
warns when the KV cache (about 112K tokens in `decode`) is small relative to the window.

### Exact-arithmetic prefill

`--mode decode-nopf` / `--mode prefill-long-nopf` use the exact prefill path, about 7 % slower (prefill
@64K 7,607 on the development stack); decode is identical.

### After the start

The first start of a mode takes about five to six minutes; wait for `launcher: READY on port …`. The API is at
`http://127.0.0.1:18982/v1` (or `http://<this-machine-ip>:18982/v1`) and the model name is `Qwen3.8-Flash-Next`.
Network, API key, stopping and troubleshooting: [overview](README.md#use-the-server).

## Hardware

- Two AMD Radeon AI PRO R9700 (32 GiB each), ROCm 10 host driver.
- System RAM: 128 GB or more. The host tables (n-gram table and others, about 55 GiB over both GPUs) live in pinned system
  memory. By default they use ROCm's user-pointer memory, as published; `--host-pools gtt` puts them in GPU-mapped GTT memory (needs
  about 120 GiB of RAM or more), which removes the occasional memory pauses under load and costs ~1 GiB VRAM in decode.
- Disk: about 116 GB for the weights; the image of the torch modes is 41 GB: `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261010-r2`
  @ `sha256:ea84a147c6dd44f47a41836ace6b39864fab940095c4c0ba13e82537dd9e2a4b` (pinned in modes.json; the launcher pulls it by digest).
  `--fn-worker native` runs `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261129-k5-v1` @ `sha256:1dbfaba0c47c7795b0569eb9510bf767366b891237eaee475f5bb908096c4ae2` instead
  (the 7 November image plus one layer of about 7.6 GB). `--fn-worker native --prefix-caching` runs
  `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261203-kvc-v1` @ `sha256:a1f821def6da49b4556b6a1790f64ab20825500f2758c3d784541d5d1cc7a61b`
  (the 7 November image plus one layer of about 14 MB). The other native cache modes, and `--extend-cache`, stay on the 7 November image,
  `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261107-hib-v1` @ `sha256:4c952985709a7c8feccdda9ca68db087f83b3b24ab75a547e7167a32c618f93c`.
- Native worker: about 60 GiB of free GTT for the host tables (about 128 GB of RAM or more at the default GTT limit); without it
  the launcher stops with the reason. Native prefix caching: `--prefix-caching` keeps speculative decoding where that GTT is free
  (tested as 200 and 128 GiB hosts, RAM prefix tier 16 GiB per GPU, about 89 GiB of host RAM in use with the tier). Below it the
  launcher keeps speculative decoding on user-pointer host pools when at least 63 GiB of RAM is available (since 3 Dec; tested under
  96 GiB and 64 GiB memory limits, not on a machine of that size), and otherwise serves `3bit-cache-native` (tested under 128 GiB
  and 64 GiB memory limits; at 64 GiB the tier is off, hits from VRAM; tight: about 7 GiB left after the host tables).
- Peak VRAM per card: 30.3 GiB in `decode`, 31.5 GiB in `prefill-long` under 64K-128K prefill load.

## Native worker (opt-in)

`--mode decode --fn-worker native` serves `--mode decode`'s 98,304-token window with speculative decoding through the native
Paiton worker, with a KV cache of about 542K tokens (5.5 contexts of 98,304 tokens; about 112K on the torch default).

Drafts per step (host-picked draft depth):

| Requests running | Temperature | Drafts per step |
|---|---|---:|
| One | 0 | 4 (it was 3) |
| One | above 0 | 3 to 5 |
| Two or more in the batch | any | 3, as before |

Above temperature 0 the host reads the drafter's probabilities while the step runs. It asks for the 4th draft when the
product of the first two drafts' probabilities is at least 0.9, and for the 5th when the product of the first three is at least
0.9. The model checks every draft before it is sent: a wrong draft costs time, never a wrong token.
`--native-env PAITON_FN_SPEC_HOST=0` switches the host-picked depth off (4 drafts at any temperature).

The drafter of this mode is D3s: the published drafter's architecture and formats, retrained on the served 3-bit model. It
ships inside the image, so there is no new weights download.

| `--mode decode --fn-worker native`, 29 Nov, mean of two runs | Drafter D3s (default) |
|---|---:|
| Weighted single-stream decode | 287.2 tok/s |
| TTFT p50, short prompts | 56 ms |
| Prefill, 64K-token prompt (in this mode) | 8,392 tok/s |
| Eight concurrent requests, aggregate | 712.2 tok/s |
| Four concurrent requests, aggregate | 552.5 tok/s |

`--drafter stock` still loads the checkpoint's own drafter in this mode. It passed a load and identity check
(16 of 16 single requests at temperature 0 gave the previous release's token ids); its speed was not measured in this release. All speed tables, the comparison with the previous release
and the output checks: [BENCHMARKS.md](BENCHMARKS.md#release-20261129).

No image input, request-API limits (no logprobs, structured outputs, penalties, ...) and the host requirement (about 60 GiB of free
GTT): [overview](README.md#native-worker-opt-in). This mode runs
`ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261129-k5-v1` @ `sha256:1dbfaba0c47c7795b0569eb9510bf767366b891237eaee475f5bb908096c4ae2`: the 7 November
image (`...-20261107-hib-v1`) plus one layer of about 7.6 GB with a new native executor, new builds of three kernel libraries (TP
collective, sequence mixers, grouped MoE) and the drafter D3s. No file of the 7 November image is changed, and a host that has
it pulls only the new layer.

### Prefix caching on the native worker

`--mode decode --fn-worker native --prefix-caching` switches to `--mode 3bit-long-cache-mtp-native` (262,144-token
window, speculative decoding on) where the free GTT holds the host tables (about 60 GiB: 128 GB+ at the default GTT
limit). On a smaller host with at least 63 GiB of RAM available the launcher keeps that mode with the host tables in
user-pointer memory (since 3 Dec; [figures and limits](BENCHMARKS.md#release-20261203)). Below 63 GiB it says why and
serves `--mode 3bit-cache-native` (98,304-token window, speculative decoding off) instead. `--mode 3bit-long-cache-native`
has a 262,144-token window, also with speculative decoding off.

The two modes without speculative decoding use prefix caching with 2,048-token blocks and a RAM prefix tier sized from
the host (`--native-kv-tier auto`, up to 16 GiB per GPU). They start from about 63 GiB of RAM (RAM tier off at 64 GiB,
16 GiB per GPU at 128 GiB).

Speed without prefix hits (BetterBench standard profile):

| Mode | Decode, 1 request | 8 requests | Prefill, 64K prompt |
|---|---:|---:|---:|
| `3bit-long-cache-mtp-native`, RAM tier on | 252.6 tok/s | 651.9 tok/s | 8,358 tok/s |
| `3bit-long-cache-mtp-native`, `--native-kv-tier off` | 252.4 tok/s | 652.9 tok/s | 8,405 tok/s |
| `3bit-cache-native` | 101.0 tok/s | 403.4 tok/s | 8,731 tok/s |
| `3bit-long-cache-native` | 100.5 tok/s | 401.5 tok/s | 8,725 tok/s |
| For comparison: `--mode decode --fn-worker native` with speculative decoding, no prefix caching (29 Nov) | 287.2 tok/s | 712.2 tok/s | 8,392 tok/s |

A repeated prompt, time to the first token:

| Mode | Prompt | Cold | Hit |
|---|---|---:|---:|
| `3bit-long-cache-mtp-native` | 200K tokens | 25.84 s | 0.68 s |
| `3bit-long-cache-mtp-native` | 90K tokens | 11.07 s | 0.60 s |
| `3bit-long-cache-mtp-native` | 200K tokens, from the RAM tier | 25.6 s | 0.94 s |
| `3bit-cache-native` | 90K tokens | 10.53 s | 0.32 s |
| `3bit-cache-native` | 32K tokens | 3.70 s | 0.27 s |
| `3bit-cache-native` | from the RAM tier | 10.48 s | 0.42 s |
| `3bit-long-cache-native` | 200K-token document | 24.53 s | 0.42 s |

Details: [overview](README.md#prefix-caching-on-the-native-worker).

## Long context

- `decode`: 98,304-token window, speculative decoding on; `prefill-long`: 200,000-token window, speculative decoding off.
- Tested end to end at 200K: needles 40/40 at 200,000 tokens, identical to bf16; prefix caching with byte-identical hits (a 128K repeat
  goes from 20 s to 0.41 s time-to-first-token); prefill measured to 128K ([BENCHMARKS.md](BENCHMARKS.md)).
- Single-stream decode in the 200K mode: 105.3 / 100.6 / 99.9 tok/s after 32K / 100K / 190K-token prompts (TTFT 24.8 s at 190K).
  200K with speculative decoding on does not fit the KV pool.

## Speed

Official numbers of the default (torch worker, the checkpoint's own drafter), measured on the shipped image through this launcher
(BetterBench 0.6.0 standard profile, exact bf16 wire, cold prefix cache, 2x R9700):

| `--mode decode` / `--mode prefill-long` (default, torch worker) | |
|---|---:|
| Weighted single-stream decode | 216.3 tok/s |
| Eight concurrent requests, aggregate | 565.1 tok/s (48/48; ladder 1/2/4/8 = 204.6 / 315.1 / 449.2 / 565.1) |
| Prefill, 64K-token prompt | 8,161 tok/s (exactly 64,000 tokens: 8,212) |
| TTFT p50, short prompts | 117 ms |
| Update p99 | 13.9 ms per stream update (MTP: ~2.9 tokens per update) |

Per-category decode (tok/s): chat 202.1, code 214.3, file_edit 236.0, json 259.2, math 255.5, prose 183.3, reasoning 190.1,
summarization 239.8. Prefill by depth (tok/s): 2K 7,925 / 8K 8,321 / 16K 8,311 / 32K 8,232 / 64K 8,161 / 128K 7,928.
Decode and concurrency: `--mode decode` (MTP depth 3, 98,304-token window). Prefill: `--mode prefill-long` (200,000-token window,
MTP off). Both modes use the bf16 KV cache. How the numbers were taken: [overview](README.md#how-the-numbers-were-taken).

## Accuracy

The 3-bit weights of this release (Hugging Face revision `a100b3ae`) are the default download. On a host with older 3-bit
weights, the launcher downloads them into a fresh folder (`~/paiton-models/Qwen3.8-Flash-Next-W3A8-a100b3ae`) and says once that
the old folder can be deleted.

| Task | 16-bit model | 3-bit | [4-bit](README-4bit.md) |
|---|---:|---:|---:|
| GSM8K (grade-school math, 1,319 questions) | 96.9 % | 97.4 % | 96.8 % |
| HumanEval (Python coding, 164 problems) | 96.3 % | 94.5 % | 96.3 % |
| MMLU-Pro (knowledge and reasoning, 1,400 questions) | 84.7 % | 83.6 % | 83.7 % |

No difference to the 16-bit model is statistically significant (paired 95 % intervals: GSM8K +0.5 [−0.3, +1.3], HumanEval
−1.8 [−5.0, +1.3], MMLU-Pro −1.1 [−2.3, +0.0] points). For scale, the 16-bit model itself moves by up to 1.2 points between two
runs with different random seeds.

| Closeness to the 16-bit model | 3-bit | 4-bit |
|---|---:|---:|
| KL, free / routing locked (0 = identical) | 0.0550 / 0.0367 | 0.0306 / 0.0166 |
| Same most likely next token | 91.18 % | 93.36 % |
| Long documents (8K-32K tokens), NLL against the 16-bit model's 1.7574 | 1.7636 (+0.35 %) | 1.7603 (+0.16 %) |
| KL measured on the running server, two R9700 (top-64) | 0.0563 | – |
| Needles found in a 131K-token prompt | 40 of 40 | 40 of 40 |
| AI2D science diagrams with images (16-bit 85.3 %) | 81.8 % ¹ | – |

KL measures how far the next-word probabilities are from the 16-bit model's (two correct 16-bit implementations differ by about
0.008). NLL is how surprised the model is by real text; +0.35 % means slightly more surprised than the 16-bit model.
¹ through an emulation of the 3-bit arithmetic; the 3-bit modes take text only. How we tested: [overview](README.md#how-we-tested).

## Known issues and limitations

- In very long agentic sessions (beyond ~30K tokens) the 3-bit can end replies early. Use `--prefix-caching`, and prefer the
  [4-bit](README-4bit.md) for long coding sessions. Measured at real stop points of long agent sessions beyond 28K tokens: the
  3-bit stops with probability 0.452, the 16-bit model 0.328.
- 98,304-token window in `decode` (MTP pool, also with `--fn-worker native`), 200,000 in `prefill-long` with MTP off. No image
  input in this release.
- The native worker is opt-in and has request-API limits ([overview](README.md#request-api-limits)). On hosts below about 60 GiB
  of free GTT and with less than 63 GiB of RAM available, native prefix caching runs with speculative decoding off (`3bit-cache-native`).
