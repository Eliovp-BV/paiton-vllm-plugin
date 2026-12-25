<p align="center"><img src="assets/paiton-banner.svg" alt="Paiton" width="100%"></p>

# Paiton

**Paiton makes local AI models run fast on the AMD Radeon AI PRO R9700.** On one 32 GB card Qwen4-35B-A3B reads
prompts of about 6,000 to 24,000 tokens at more than 14,000 tokens per second by default (3-bit and 4-bit weights),
decodes at 369 tokens per second for one request (3-bit, BetterBench weighted) and takes 262,144 tokens of context per request (up
to 499,712 with the 3-bit weights, 1,046,528 with `--kv-host auto`). It also reads images, opt-in
with `--vision`.

Chat and coding models run in regular vLLM with the Paiton plugin and our own GPU kernels, behind an OpenAI-compatible
API. Image, video and 3D models come with an API, a command-line tool or a ComfyUI workflow. Each model has a
Docker launcher.

[![Latest release](https://img.shields.io/github/v/release/Eliovp-BV/paiton-vllm-plugin?label=release)](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/plugin-Apache--2.0-blue)](LICENSE)
[![Weights on Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/EliovpAI)

[New: Qwen4-35B-A3B](#new-qwen4-35b-a3b) · [How much faster](#how-much-faster) · [Pick a model](#start-here) ·
[Quick start](#quick-start) · [All models](#models) · [Requirements](#requirements) · [Documentation](#documentation) ·
[Support](#support)

## New: Muse-Glimmer-1.5-30B

Meta's Muse-Glimmer-1.5-30B now runs on one R9700, with 3-bit or 4-bit weights and a drafter. It thinks before it answers, and with `--vision` it reads pictures. The 3-bit set starts without a flag and
decodes one request at 210.3 tok/s with thinking (BetterBench, weighted decode, short prompts); the 4-bit set decodes 183.6. 3-bit is faster and leaves more
room for long chats, 4-bit is closer to the full model: KL 0.032 against 0.055. At the default thinking level both sets score a little lower than the 16-bit model
([QualityBench](models/Muse-Glimmer-1.5-30B/README.md#qualitybench)). A request can have 262,144 tokens of context by default; behind long
prompts answers come more slowly ([Speed](models/Muse-Glimmer-1.5-30B/README.md#speed)).

```bash
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh            # text
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh --vision   # text and pictures
```

| One R9700, 300 W | 3-bit (default) | 4-bit (`--weights 4bit`) |
| --- | --- | --- |
| Weighted decode, 1 request (BetterBench, short prompts), with / without thinking, tok/s | 210.3 / 261.2 | 183.6 / 217.6 |
| Total, 1 / 8 requests at once, short prompts, tok/s | 198.6 / 702.0 | 161.7 / 649.9 |
| Prompt reading, 6.1K / 47K tokens, tok/s | 3,466 / 3,046 | 3,473 / 3,091 |
| First token, 1.7K-token prompt, s | 0.50 | 0.48 |
| KL to the 16-bit model (0 = the same) | 0.055 | 0.032 |
| Context per request, tokens, by default | 262,144 | 262,144 |

[Model guide](models/Muse-Glimmer-1.5-30B/README.md) · [3-bit weights](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-W3A8-Paiton-RDNA4) ·
[4-bit weights](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-W4A8-Paiton-RDNA4) ·
[Drafter](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-DFlash2-W4A8-Paiton-RDNA4)

## New: Qwen4-35B-A3B

Qwen4-35B-A3B now runs on one R9700 with 3-bit or 4-bit weights. One image holds both weight sets and our drafter,
which is on by default. The 3-bit set is faster and takes longer prompts; the 4-bit set is closer to the 16-bit model.
Since r2.4 both read prompts with fast prefill by default; add `--exact-prefill` for the exact output and a larger
KV cache. Add `--prefix-cache` so that a prompt that starts like a recent one reuses the cached part, and `--vision`
to send images.

Since r2.5, `--kv-host auto` keeps a 3-bit KV cache on the card: more than 2 million KV tokens with the 3-bit weights
and 1,494,586 with the 4-bit weights, up to 1,046,528 tokens per request, with no host RAM. It costs a little accuracy
and prompt-reading speed ([details](models/Qwen4-35B-A3B/README.md#1m-context---kv-host)); `--kv-host fp8` keeps the
r2.4 path.

With two R9700s, `--gpu 0,1` runs it as one server on both cards: 20,106 tok/s prompt reading at the 8K depth and 486
tok/s weighted decode on the 3-bit weights, against 14,007 and 369 on one card
([details](models/Qwen4-35B-A3B/README.md#two-r9700s---gpu-01)).

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh                  # 3-bit
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --weights 4bit   # 4-bit
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --kv-host auto   # 3-bit KV cache, up to 1,046,528 tokens per request
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --gpu 0,1        # one server on two R9700s
```

The server answers on this machine only (127.0.0.1:8000). To serve other machines, add `--listen 0.0.0.0 --api-key KEY`.

Two low-refusal weight sets run in the same image (`--weights 3bit-lowrefusal`, `--weights 4bit-lowrefusal`). They
answer requests the original model refuses, including harmful ones; you are responsible for how you use them. See
[Low-refusal weights](models/Qwen4-35B-A3B/README.md#low-refusal-weights).

| One R9700, 300 W | 3-bit | 4-bit |
| --- | --- | --- |
| Decode, 1 request, weighted (BetterBench) | 369 tok/s | 355 tok/s |
| Total, 1 / 8 requests at once | 302 / 843 tok/s | 292 / 761 tok/s |
| Prompt reading, 8K / 32K depth (about 5,900 / 23,600 tokens) | 14,007 / 14,273 tok/s | 14,087 / 14,172 tok/s |
| The same with `--exact-prefill` | 10,895 / 10,815 tok/s† | 10,850 / 10,776 tok/s† |
| First token, 512-token depth | 63.2 ms | 65.3 ms |
| Context per request | 499,712 tokens | 262,144 tokens |
| KV cache, default / `--exact-prefill` | 766,365 / 902,876 tokens | 543,371 / 677,888 tokens |
| With `--kv-host auto`‡: decode, 1 request, weighted | 367 tok/s | 356 tok/s |
| With `--kv-host auto`‡: total, 1 / 8 requests at once | 302 / 808 tok/s | 292 / 752 tok/s |
| With `--kv-host auto`‡: prompt reading, 8K / 32K depth | 11,045 / 11,142 tok/s | 10,916 / 10,995 tok/s |
| With `--kv-host auto`‡: first token, 512-token depth | 72.8 ms | 73.8 ms |
| With `--kv-host auto`: context per request | 1,046,528 tokens | 1,046,528 tokens |
| With `--kv-host auto`: KV cache | 2,192,889 tokens | 1,494,586 tokens |

A start without flags runs the same settings and vLLM command as r2.4, so the rows without `--kv-host auto` are the
r2.4 numbers. † Measured on the r2.4 release candidate. The KV cache sizes without `--kv-host auto` are from the r2.4 release candidate too; the
released images hold more: 856,324 tokens (3-bit) and 559,441 (4-bit) at a start without flags in r2.6. ‡ From the r2.5 test of no flags against `--kv-host auto` on the
release candidate, with a server on each card of the machine, where the start without flags measured 374 and 359 tok/s weighted decode: see
[every row](models/Qwen4-35B-A3B/README.md#betterbench-no-flags-against---kv-host-auto) and the
[BetterBench reports](docs/benchmarks/r2.5/README.md).

Fast prefill reads prompts faster, but the KV cache holds fewer tokens. For the largest KV cache, start with
`--exact-prefill`; prompt reading is then slower. For 1M context (`--kv-host auto`) you need no extra
flag: it always takes the exact prompt path. How r2.4 compares with other engines on the same card:
[head-to-head](#qwen4-35b-a3b-head-to-head-on-one-r9700). Task scores against the same engines (QualityBench): the
same within noise, with the 3-bit build taking at least 15 % less card memory
([model guide](models/Qwen4-35B-A3B/README.md#qualitybench-on-one-r9700)).

[Model guide](models/Qwen4-35B-A3B/README.md) ·
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6) ·
[3-bit weights](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4) ·
[4-bit weights](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4) ·
[3-bit low-refusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal) ·
[4-bit low-refusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal)

### Qwen4-35B-A3B head-to-head on one R9700

We ran r2.4 and two other engines, Engine A and Engine B, on the same Radeon AI PRO R9700 at 300 W with BetterBench
26.12.1.1. One engine ran at a time, each with its own weights and its own
documented start command, and thinking was off in every engine. Each engine ran twice in mirrored order (ours,
theirs, theirs, ours); every cell is the mean of the two runs.

r2.4 is clearly faster on decode, on several requests at once and on prompt reading. On time to first token we
clearly have work to do: Engine B answers a 512-token prompt in 60.1 ms, r2.4 in 63.2 ms (3-bit) and 65.3 ms (4-bit).
We are also slightly behind in one decode category, prose: 1.3 % (3-bit) and 2.2 % (4-bit) slower than Engine A, and on
the 4-bit set 1.1 % slower than Engine B. With 4 requests at once the 4-bit set is on par with Engine B (+0.2 %).

#### 3-bit

| BetterBench row | r2.4 3-bit | Engine A | Engine B | r2.4 ahead (+) or behind (-) of Engine A / Engine B |
|---|---|---|---|---|
| Weighted decode, 1 request (tok/s) | 369 | 309 | 312 | +19.6 % / +18.5 % |
| Decode, code (tok/s) | 396 | 379 | 333 | +4.3 % / +18.8 % |
| Decode, reasoning (tok/s) | 263 | 235 | 233 | +11.8 % / +12.8 % |
| Decode, prose (tok/s) | 185 | 188 | 179 | -1.3 % / +3.6 % |
| Decode, json (tok/s) | 645 | 427 | 539 | +51.1 % / +19.6 % |
| Decode, file_edit (tok/s) | 417 | 316 | 316 | +32.0 % / +31.8 % |
| Decode, summarization (tok/s) | 320 | 245 | 259 | +30.6 % / +23.4 % |
| Decode, chat (tok/s) | 338 | 273 | 284 | +23.8 % / +18.8 % |
| Decode, math (tok/s) | 500 | 450 | 410 | +11.3 % / +22.0 % |
| Total, 1 / 2 / 4 / 8 requests at once (tok/s) | 302 / 428 / 581 / 843 | 281 / 278 / 275 / 276 | 266 / 393 / 535 / 536 | A: +7.6 / +54.0 / +111.1 / +205.4 %; B: +13.6 / +8.8 / +8.6 / +57.2 % |
| Prompt reading, 2K / 8K / 16K / 32K / 64K depth (tok/s) | 12,162 / 14,007 / 14,084 / 14,273 / 13,996 | 9,508 / 12,842 / 12,695 / 13,010 / 12,851 | 10,837 / 10,053 / 9,807 / 9,683 / 9,601 | A: +27.9 / +9.1 / +10.9 / +9.7 / +8.9 %; B: +12.2 / +39.3 / +43.6 / +47.4 / +45.8 % |
| First token, 512-token depth (ms, lower is better) | 63.2 | 92.1 | 60.1 | +45.6 % / -4.9 % |

#### 4-bit

| BetterBench row | r2.4 4-bit | Engine A | Engine B | r2.4 ahead (+) or behind (-) of Engine A / Engine B |
|---|---|---|---|---|
| Weighted decode, 1 request (tok/s) | 355 | 303 | 312 | +17.1 % / +14.0 % |
| Decode, code (tok/s) | 393 | 353 | 333 | +11.2 % / +18.0 % |
| Decode, reasoning (tok/s) | 250 | 244 | 233 | +2.6 % / +7.5 % |
| Decode, prose (tok/s) | 177 | 181 | 179 | -2.2 % / -1.1 % |
| Decode, json (tok/s) | 606 | 429 | 539 | +41.1 % / +12.3 % |
| Decode, file_edit (tok/s) | 373 | 327 | 316 | +14.0 % / +17.8 % |
| Decode, summarization (tok/s) | 327 | 244 | 259 | +33.9 % / +26.1 % |
| Decode, chat (tok/s) | 326 | 268 | 284 | +21.4 % / +14.6 % |
| Decode, math (tok/s) | 461 | 434 | 410 | +6.2 % / +12.5 % |
| Total, 1 / 2 / 4 / 8 requests at once (tok/s) | 292 / 403 / 536 / 761 | 278 / 275 / 275 / 272 | 266 / 393 / 535 / 536 | A: +5.0 / +46.6 / +94.9 / +179.9 %; B: +9.7 / +2.6 / +0.2 (on par) / +42.0 % |
| Prompt reading, 2K / 8K / 16K / 32K / 64K depth (tok/s) | 12,000 / 14,087 / 14,068 / 14,172 / 13,851 | 9,505 / 12,878 / 12,737 / 13,032 / 12,847 | 10,837 / 10,053 / 9,807 / 9,683 / 9,601 | A: +26.3 / +9.4 / +10.4 / +8.7 / +7.8 %; B: +10.7 / +40.1 / +43.4 / +46.4 / +44.3 % |
| First token, 512-token depth (ms, lower is better) | 65.3 | 91.2 | 60.1 | +39.8 % / -7.9 % |

#### How we ran it

- Date and place: 13 and 14 December 2026, on our test machine. The r2.4 runs used the release image on 14 December;
  the Engine A and Engine B runs are from 13 and 14 December, on the same card with the same harness.
- Card and host: one AMD Radeon AI PRO R9700 (32 GB) capped at 300 W, in a host with an AMD Ryzen Threadripper 3960X,
  251.6 GiB of RAM, Ubuntu 24.04, Linux 6.17 and amdgpu driver 7.1.3.
- Harness: BetterBench 26.12.1.1, its full method, thinking off in every engine, BetterBench's default sampling
  (temperature 0.7, top-p 0.95, top-k 20) and a new prompt for every request (cold prefix cache). BetterBench
  26.12.1.1 uses the same corpus and method as 0.6.1; only its report changed.
- Order: one engine at a time and a fresh server for every run, in mirrored order (r2.4, the other engine, the other
  engine, r2.4). Every cell is the mean of the two runs. We repeated a timed step once when the driver evicted GPU
  queues for more than 1 s, the host reclaimed more than 1,000 memory pages per second, or a kernel compiled during
  the step.
- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261214-r2.4` @ `sha256:691e3974f1b1cb2952cd3e0027ccb7c999a5dc2ad03466efd2e1b37d4c14d0d6`.
- Ties: a row within 1 % counts as on par; more than 1 % behind counts as a loss.
- Setups: r2.4 ran with its default start command (`run-qwen4-35b.sh`, plus `--weights 4bit` for the 4-bit set): fast
  prefill and our drafter on. Engine A and Engine B ran with their own 4-bit-class weights, their own drafters and
  their documented start commands. Engine A's documented setup serves one request at a time, so its totals stay near
  275 tok/s from 2 to 8 requests. Engine B's documented single-card setup serves up to 4 requests at once.
- Rows: weighted decode is BetterBench's combined score for one request: 3 warm-up runs per prompt category, then the
  median of 10 runs, combined with the default weights (code 30 %, reasoning 20 %, prose 15 %, json 15 %, file_edit
  10 %, summarization 10 %); chat and math run as well but do not count in it. Several requests at once: one pass of
  48 requests per level, total output tokens per second. Prompt reading: 2 warm-ups, then the median of 8, one
  request; the 2K to 64K depths are about 1,500 / 5,900 / 11,800 / 23,600 / 47,000 prompt tokens with this model's
  tokenizer, and the 512 depth (first token) is about 430 tokens.
- Proof: the BetterBench reports of our four runs, as BetterBench wrote them, with their raw results:
  [3-bit run 1](docs/benchmarks/r2.4/qwen4-35b-3bit-run1.html), [3-bit run 2](docs/benchmarks/r2.4/qwen4-35b-3bit-run2.html),
  [4-bit run 1](docs/benchmarks/r2.4/qwen4-35b-4bit-run1.html), [4-bit run 2](docs/benchmarks/r2.4/qwen4-35b-4bit-run2.html)
  (HTML files: download one and open it in a browser; the `.json` file next to each holds the raw numbers).

## How much faster

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speedup-dark.svg">
    <img src="assets/speedup-light.svg" width="900" alt="Bar chart: Paiton against the stock engine for eleven models on a Radeon AI PRO R9700, from 25.2 times faster (Qwen3.8 27B) to no gain (Wan2.2 TI2V-5B)">
  </picture>
</p>

Every bar compares Paiton with the stock engine for the same model on the same R9700. The gain depends on the model:
large for the language and image models where Paiton replaces most of the compute path, a few percent for the video
models, and none for Wan2.2 image-to-video. The 27B row was measured on 16 September; the current release is faster
(156 tok/s with the same MXFP4 weights, 180 tok/s with the 3-bit weights). Qwen3.8 Flash Next has no bar because its
16-bit original (360 GB) does not fit on two R9700s. Each model's guide has the workload, the date and the limits of
its numbers.

The 27B bar has a weak baseline: stock vLLM as run on 16 September (4.5 tok/s), with no draft model and the
checkpoint's 4-bit math emulated. In the same run another engine with the same DFlash2 draft model reached 99.3 tok/s,
and Paiton (113.5 tok/s) was 14 % faster than that.
[Source table and method](models/Qwen3.8-MXFP4-DFlash2/BENCHMARKS.md#three-engine-comparison).

<a id="start-here"></a>

## Pick a model

| You have | Your work | Run | What to expect |
| --- | --- | --- | --- |
| 1x R9700 | Agents, coding and long reasoning; pictures with `--vision` | [Muse-Glimmer-1.5-30B](models/Muse-Glimmer-1.5-30B/README.md) | 210.3 tok/s on short prompts; 262,144 tokens per request by default |
| 1x R9700 | Fast chat, coding and tools, long prompts | [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md), 3-bit | 369 tok/s; 499,712 tokens per request, 1,046,528 with `--kv-host auto` |
| 1x R9700 | Qwen4-35B-A3B, most accurate | [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md), 4-bit, `--weights 4bit` | 355 tok/s; 262,144 tokens per request, 1,046,528 with `--kv-host auto` |
| 1x R9700 | Fast chat and coding | [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md), 3-bit | about 180 tok/s, 65K tokens per request |
| 1x R9700 | Coding agents, long documents | [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md), 3-bit, `--mode long-kv4` | 262K tokens per request, prefix caching, images with `--vision` |
| 1x R9700 | The most accurate answers | [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md), MXFP4 | about 156 tok/s, 65K tokens per request |
| 1x R9700 | Chat, tools and images with reasoning, the model's own output | [Inkling 2 Mini](models/Inkling-2-Mini/README.md) | 1,048,576 tokens per request; 97 to 106 tok/s at temperature 1.0 (LocalMaxxing matrix, one request), 161.3 tok/s greedy on 1,024-token prompts (`vllm bench serve`); published weights unchanged |
| 1x R9700 | Inkling 2 Mini for long prompts: documents, code bases, agents | [Inkling 2 Mini](models/Inkling-2-Mini/README.md#8-bit-prompt-steps---fp8-prefill), `--fast --fp8-prefill` | prompts read at 5,891 to 9,206 tok/s (8K to 128K tokens), 762,496 tokens per request; output close to the default, not the same |
| 1x R9700 | Inkling 2 Mini for interactive chat and coding, fastest replies | [Inkling 2 Mini](models/Inkling-2-Mini/README.md#super-fast-3-bit-image), `--w3` | 153 to 180 tok/s at temperature 1.0 (LocalMaxxing matrix, one request), 1,048,576 tokens per request; 3-bit experts, output close to the default |
| 1x RX 9070 XT or RX 9070 (16 GB) | Chat, tools and reasoning on a 16 GB card | [Inkling 2 Mini](models/Inkling-2-Mini/README.md#16-gb-cards) | 65,536 tokens per request, one request at a time, 83.3 tok/s greedy on our real-text set (measured on an R9700 held to 16 GB); 32 GB of RAM or more |
| 2x R9700 | A larger model, fastest | [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md), 3-bit | about 287 tok/s, 98K-token window; 128 GB+ of RAM |
| 2x R9700 | A larger model, most accurate | [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md), 4-bit | the 16-bit model's task scores, about 245 tok/s; 196 GB+ of RAM |
| 2x R9700 | Coding agents | [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md), 4-bit, `--prefix-caching` | 262K-token window; a repeated 200K-token prompt starts in under 1 s |
| 2x R9700 | The largest model here, on a PC with 256 GB of RAM | [DeepSeek V4.1 Flash](models/DeepSeek-V4.1-Flash-1214/README.md), 2-bit and 3-bit experts | 76.7 tok/s, 65,600 tokens per request, one request at a time; 400 GB of disk |
| 1x R9700 | Images, video or 3D | [Image](#image-generation) · [Video](#video-generation) · [3D](#3d-generation) | see the pictures below |

Speeds are for one request at a time; several requests at once add up to more (489 tok/s for eight requests on the 27B
3-bit, 712 tok/s on Flash Next 3-bit). The exact command, downloads and host requirements for each row are in the
model's guide. Prefer a browser? [Paiton Studio](https://github.com/Eliovp-BV/paiton-studio) runs Paiton in a browser
workspace on a Linux host.

<table>
  <tr>
    <td width="33%"><img src="models/FLUX.2-klein/assets/fox-paiton.png" alt="Fox image generated with FLUX.2 klein on an R9700"></td>
    <td width="33%"><img src="models/MiniMax-H3/assets/fox-15s-poster.jpg" alt="Frame from a 15-second MiniMax H3 video generated on a single R9700"></td>
    <td width="33%"><img src="models/Idol/assets/turntable-lighthouse.webp" alt="Turntable of a 3D lighthouse generated from one image with Idol on an R9700"></td>
  </tr>
  <tr>
    <td align="center"><a href="models/FLUX.2-klein/README.md">FLUX.2 klein</a>: text to image, about 1 s</td>
    <td align="center"><a href="models/MiniMax-H3/README.md">MiniMax H3</a>: video with stereo audio</td>
    <td align="center"><a href="models/Idol/README.md">Idol</a>: one image to 3D, 16 s</td>
  </tr>
</table>

**Latest release:** 25 December, DeepSeek-V4.1-Flash-1214 r2 on two R9700s (image deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261225-r2): the two cards now check the data
they send each other over PCIe, and in our tests PCs with less RAM gave the same answers as with every expert in RAM, only slower (default image tested with 96, 128 and 192 GB, shortcut image with 96 GB). The weights are the same as in r1.
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261225-r2) · [Model guide](models/DeepSeek-V4.1-Flash-1214/README.md) · [Weights](https://huggingface.co/EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4).

Before that, on 25 December: Muse-Glimmer-1.5-30B with pictures on one R9700 (image muse-glimmer-1.5-30b-rocm10-vllm033-20261225-r1.1):
started with `--vision` it reads up to 8 pictures in a prompt, with the 3-bit or the 4-bit weights. JSON answers no longer end in endless spaces.
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/muse-glimmer-1.5-30b-rocm10-vllm033-20261225-r1.1) · [Model guide](models/Muse-Glimmer-1.5-30B/README.md#pictures).

Earlier, on 24 December: DeepSeek-V4.1-Flash-1214 r1 on two R9700s (image deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261223-r1): a 763B-parameter
model on two cards and a PC with 256 GB of RAM. It decodes at 77.3 tok/s (BetterBench weighted, greedy, one
request) and answers a 16K-token prompt after 7.20 s.
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261223-r1) · [Model guide](models/DeepSeek-V4.1-Flash-1214/README.md) · [Weights](https://huggingface.co/EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4).

Earlier, on 24 December: [Muse-Glimmer-1.5-30B](models/Muse-Glimmer-1.5-30B/README.md) r1 on one R9700.

Earlier, on 22 December: Qwen4-35B-A3B r2.6 (image qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6): `--gpu 0,1` runs one server on two R9700s,
20,106 tok/s prompt reading at the 8K depth and 486 tok/s weighted decode on the 3-bit weights. A start on one card is
the same as in r2.5.
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6) · [Model guide](models/Qwen4-35B-A3B/README.md).

Earlier, on 19 December: Qwen4-35B-A3B r2.5 on one R9700 (image qwen4-35b-a3b-rocm10-vllm029-20261217-r2.5): `--kv-host auto` now keeps a
3-bit KV cache on the card, more than 2 million KV tokens with the 3-bit weights and 1,494,586 with the 4-bit weights,
up to 1,046,528 tokens per request with no host RAM; `--kv-host fp8` keeps the r2.4 path.
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261217-r2.5) · [Model guide](models/Qwen4-35B-A3B/README.md).

Earlier, on 14 December: Qwen4-35B-A3B r2.4 on one R9700 (image qwen4-35b-a3b-rocm10-vllm029-20261214-r2.4): fast prefill by default on
every weight set (`--exact-prefill` for the exact output and the largest KV cache), 369 tok/s weighted decode for one
request and 843 tok/s at 8 requests on the 3-bit set, 1M context with `--kv-host auto` on both weight sets, a fix for a rare memory fault with
fast prefill ([issue 39](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/39)), and a BetterBench
head-to-head on the same card.
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261214-r2.4) · [Model guide](models/Qwen4-35B-A3B/README.md).

Earlier, on 11 December: Qwen4-35B-A3B r2.3 on one R9700 (image qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3): a fix for `--prefix-cache`,
where long replies could fall into an endless repeat ([issue 37](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/37)), faster prompt reading (13,830 tok/s
on a 23,560-token prompt with `--fast-prefill` on the 3-bit set) and decode (813.0 tok/s at 8 requests on 3-bit,
389.0 tok/s at 2 requests on 4-bit instead of 303.4), a prompt cached with `--prefix-cache` reusable after more new prompts
(four on the 3-bit set, three on the 4-bit set, instead of one), the launcher answers on 127.0.0.1
unless you add `--listen 0.0.0.0 --api-key KEY`, and backported vLLM fixes for 20 security advisories.
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3) · [Model guide](models/Qwen4-35B-A3B/README.md).

Earlier, on 9 December: Qwen4-35B-A3B r2.2 (prefill above 13,000 tok/s with the opt-in `--fast-prefill`, code
decode 407.0 tok/s, opt-in prefix caching with `--prefix-cache`). On 7 December: Qwen4-35B-A3B r2.1 (image input with `--vision`, 333.6 tok/s for one request on the
3-bit set). Before that, on 3 December: Qwen3.8 Flash Next image 20261203-kvc-v1 (prefix caching on the 3-bit at full decode
speed: 252.6 tok/s for one request instead of 215.4; hosts below 120 GB keep speculative decoding with it). Also on
3 December: Qwen3.8 27B image r8 (new 3-bit weights closer to the 16-bit model, faster first token in long
conversations) and Inkling 2 Mini v1.4.1 (the SSD prompt cache now restores prompts with the default drafter on).
v1.4.1 follows v1.4.0 of 2 December (on 16 GB cards the first token after a 32K-token prompt comes
after 13 s instead of 24; the prompt cache in system memory works with the drafter; large images are scaled down
instead of refused).
[r2.2 release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261209-r2.2) ·
[27B release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen38-rocm102-vllm032-20261202-r8) ·
[v1.4.1 release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/inkling-2-mini-rdna4-v1.4.1) ·
[v1.4.0 release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/inkling-2-mini-rdna4-v1.4.0) ·
[earlier announcements](HISTORY.md).

<a id="run-with-a-managed-container"></a><a id="managed-containers"></a><a id="launch-commands"></a>

## Quick start

The shortest way to see Paiton work is **MiniCPM5-2B**, a small chat and coding model that starts with one command
and checks your setup. The Qwen3.8 27B needs two or three downloads first; its [guide](models/Qwen3.8-MXFP4-DFlash2/README.md#set-up)
lists them.
You need Git, Docker, `curl`, internet access for the first setup, and the GPU
requirements above. [Reserve 60 GB of disk space for the first installation](models/MiniCPM5-2B/BENCHMARKS.md),
including the container runtime.

### 1. Start the server

```bash
git clone --depth 1 https://github.com/Eliovp-BV/paiton-vllm-plugin.git
cd paiton-vllm-plugin
PAITON_BIND=127.0.0.1 ./models/MiniCPM5-2B/serve-docker.sh
```

The first launch downloads the container and model weights, then prepares the
runtime. Later launches reuse the cache. Leave this terminal running.

### 2. Send your first request

Open a second terminal. Check that the server is ready:

```bash
curl --fail -i http://127.0.0.1:8036/health
```

Once it returns **HTTP 200**, send a message:

```bash
curl --fail http://127.0.0.1:8036/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "minicpm5-2b",
    "messages": [{"role": "user", "content": "Explain binary search in two sentences."}],
    "max_tokens": 256,
    "temperature": 0
  }'
```

The response contains the model's answer in `choices[0].message.content`.

**Connect a client:** API base URL `http://127.0.0.1:8036/v1` · model `minicpm5-2b`.
This example accepts connections from this machine only. The
[MiniCPM guide](models/MiniCPM5-2B/README.md) covers network access, API keys and terminal chat.

### 3. Stop or choose another model

```bash
docker stop paiton-minicpm5-2b
```

Your downloaded weights and caches are retained. To start again, run
`PAITON_BIND=127.0.0.1 ./models/MiniCPM5-2B/serve-docker.sh` from the repository
folder. For another model, follow its guide below.

## Requirements

| Requirement | What you need |
| --- | --- |
| **GPU** | Radeon AI PRO R9700, 32 GB. Most guides run on a single card; Flash Next and DeepSeek V4.1 Flash need two. The [AMD Instinct](#amd-instinct) builds list their own GPUs. Other GPUs have not been qualified. |
| **Host** | Linux x86-64 with a working AMD GPU driver. Our test host runs Ubuntu 24.04 with kernel 6.17.0 and amdgpu-dkms 7.1.3 (MES firmware 0x91). Other distros, kernels and drivers are untested. The Flash Next guide asks for a ROCm 10 host driver; the other guides name no version. |
| **Two cards** | Flash Next runs on two R9700 with tensor parallel 2. We tested it with both cards at PCIe 4.0 x16. PCIe 3.0 and x8/x8 slot splits are untested: on one x8/x8 board the two cards do not start together yet ([issue 33](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/33), open). |
| **Containers** | Docker with access to `/dev/kfd` and `/dev/dri`. ComfyUI launchers also require Docker Compose. |
| **Host tools** | Git, `curl`, and for the Qwen3.8 27B and Flash Next downloads, Python 3 with `pip install huggingface_hub` (Flash Next: Python 3.10 or newer). |
| **Memory and storage** | Check your model's guide before downloading. Requirements depend on the model and selected profile. |

Free disk space for the first start (image sizes as Docker stores them, unpacked):

| Model | Disk |
| --- | --- |
| Muse-Glimmer-1.5-30B | 18.2 GB of weights and drafter (4-bit set: 21.1 GB), and the image (53.5 GB on disk) |
| MiniCPM5-2B | 60 GB, the container runtime included |
| Qwen3.8 27B | about 103 GB with the 3-bit weights: the r8 image (68.1 GB), the target (23.4 GB), the draft model (2.1 GB) and the 3-bit weights (9.6 GB) |
| Qwen3.8 Flash Next | 116 GB (3-bit) or 133 GB (4-bit) of weights, plus the image: 41 GB for the 3-bit torch modes, 56 GB for the 4-bit and the other native modes, 70 GB for the 3-bit `--fn-worker native` |
| Inkling 2 Mini | 21.2 GB of weights and draft model and the image (a 23 GB download, 67 GB on disk); 9.6 GB more for the 3-bit image's expert files |
| DeepSeek V4.1 Flash | 400 GB of weights, plus the image |

The compile and runtime caches the launchers write come on top.

Before the first Flash Next start, add `--dry-run` to the command
([Flash Next guide](models/Qwen3.8-Flash-Next/README.md#requirements)). It checks RAM, the GTT limit, the GPU links and
the disk, and prints what your host is missing.

The Docker launchers supply each model's inference environment. Keep the GPU
available to the selected model; run one model at a time on a single R9700.
If a start fails, see [Troubleshooting](docs/TROUBLESHOOTING.md).

<a id="model-library"></a><a id="reading-the-benchmarks"></a>

## Models

Each guide covers setup, profiles and support limits. Benchmark links include
the tested configuration, performance measurements and quality tradeoffs.

<a id="chat-reasoning-coding-and-visual-understanding"></a>

### Chat, reasoning and coding

These models provide an OpenAI-compatible API through vLLM.

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [Muse-Glimmer-1.5-30B](models/Muse-Glimmer-1.5-30B/README.md) | Text, pictures, tools and reasoning on a single R9700; 3-bit or 4-bit weights with Meta's drafter | [Results](models/Muse-Glimmer-1.5-30B/README.md#speed) |
| [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md) | Chat, coding, tools and image input on a single R9700; 3-bit or 4-bit weights with our drafter, up to 499,712 tokens per request, 1,046,528 with `--kv-host auto` | [Results](models/Qwen4-35B-A3B/README.md#head-to-head-on-one-r9700) |
| [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md) | Chat and coding on a single R9700; accuracy, speed and long-conversation profiles | [Results](models/Qwen3.8-MXFP4-DFlash2/README.md#benchmarks) |
| [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md) | Chat and coding on two R9700s; 3-bit or 4-bit, with optional image input on supported 4-bit profiles | [Results](models/Qwen3.8-Flash-Next/BENCHMARKS.md) |
| [DeepSeek V4.1 Flash](models/DeepSeek-V4.1-Flash-1214/README.md) | Chat, coding and tools on two R9700s and a PC with a lot of RAM; 2-bit and 3-bit experts with the model's own draft layers, 65,600 tokens per request | [Results](models/DeepSeek-V4.1-Flash-1214/BENCHMARKS.md) |
| [Inkling 2 Mini](models/Inkling-2-Mini/README.md) | Chat, coding, tools and image input on an R9700, 1,048,576 tokens per request, speculative decoding, an opt-in fast mode and a 3-bit image; the default image also runs on 16 GB RX 9070 XT and RX 9070 cards | [Results](models/Inkling-2-Mini/BENCHMARKS.md) |
| [MiniCPM5-2B](models/MiniCPM5-2B/README.md) | Lightweight chat, coding and tools | [Results](models/MiniCPM5-2B/BENCHMARKS.md) |
| [Qwen3.8 NEO CODER MAX 27B](models/Qwen3.8-NEO-CODER-MAX/README.md) | Coding and visual chat | [Results](models/Qwen3.8-NEO-CODER-MAX/BENCHMARKS.md) |
| [Qwen3-Coder 30B A3B](models/Qwen3-Coder-30B/README.md) | Code generation, review, testing and tools | [Results](models/Qwen3-Coder-30B/BENCHMARKS.md) |
| [GPT-OSS-20B](models/GPT-OSS-20B/README.md) | Reasoning, coding, tools and structured outputs | [Results](models/GPT-OSS-20B/BENCHMARKS.md) |
| [Ornith 1.5 35B A3B](models/Ornith-1.5/README.md) | Chat with optional reasoning | [Results](models/Ornith-1.5/BENCHMARKS.md) |

Earlier release: [Qwen3.8 27B Qronos](models/Qwen3.8/README.md), superseded by the
current Qwen3.8 27B guide above.

### Image generation

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [FLUX.2 klein 4B](models/FLUX.2-klein/README.md) | Text to image through ComfyUI, web or CLI | [Results](models/FLUX.2-klein/BENCHMARKS.md) |
| [Qwen-Image-2.1](models/Qwen-Image-2.1/README.md) | Image generation and editing through an API or CLI | [Results](models/Qwen-Image-2.1/BENCHMARKS.md) |
| [MiniMax-H3-Image](models/MiniMax-H3-Image/README.md) | Text to image and editing with reference images, 4 to 16 MP, through an API or CLI | [Results](models/MiniMax-H3-Image/README.md) |

### 3D generation

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [Idol](models/Idol/README.md) | One image to a 3D Gaussian splat (`.ply`) through a CLI | [Results](models/Idol/BENCHMARKS.md) |

### Video generation

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [FastWan FullAttn 5B](models/FastWan/README.md) | Text to silent video through ComfyUI | [Results](models/Wan2.2/BENCHMARKS.md) |
| [Wan2.2 TI2V-5B](models/Wan2.2/README.md) | Text or image to silent video through ComfyUI | [Results](models/Wan2.2/BENCHMARKS.md) |
| [MiniMax H3](models/MiniMax-H3/README.md) | Video with stereo audio from image and video references, through an API, CLI or ComfyUI node | [Results](models/MiniMax-H3/BENCHMARKS.md) |
| [LTX-2.5](models/LTX-2.5/README.md) | Text or image to video with audio, 704p and 1080p, through an API or CLI | [Results](models/LTX-2.5/README.md) |

<a id="meeting-recordings"></a><a id="meeting-notes"></a>

### Meeting notes (preview)

[Meeting](models/Meeting/README.md) is a review candidate for transcripts,
speaker labels and timestamped notes from recordings. Review generated notes
against the recording. Live Teams capture and Studio integration are unsupported.
[Benchmarks and limits](models/Meeting/BENCHMARKS.md).
<a id="amd-instinct-mi350p"></a><a id="amd-instinct"></a>

### AMD Instinct (CDNA4)

This repository has public, unoptimized builds for AMD Instinct GPUs (MI350P, MI355X). The Paiton engine behind our
MI350P and MI355X results is not part of this repository. To ask about it, use the
[contact form on eliovp.com](https://eliovp.com/contact?enquiry=paiton#contact-form). The
[MI350P guide](docs/MI350P.md) was measured on one MI350P.

| Model and guide | GPUs | Main use | Benchmarks |
| --- | --- | --- | --- |
| [Qwen3.8 Flash Next](docs/MI350P.md) | 1x MI350P | Stock vLLM with AMD's MXFP4 checkpoint, one command | [Guide](docs/MI350P.md) |
| [Kimi-K3.1-Pro](models/Kimi-K3.1-Pro/README.md) | 4x MI355X | Plain PyTorch community build of the 1.56 TB model; slow, one request at a time | [Results](models/Kimi-K3.1-Pro/BENCHMARKS.md) |

<a id="run-in-your-vllm-environment"></a><a id="native-cli"></a><a id="native-serving-presets"></a><a id="existing-commands-remain-supported"></a>

## Use your own vLLM environment

Already have a compatible vLLM installation? The pip-installable plugin supports
named presets inside their **exact supported runtime environments**. It does not
install or replace vLLM, PyTorch or ROCm.

Follow the [native installation guide](docs/NATIVE_EXECUTION.md) for supported
combinations, installation and verification. Preset capabilities differ from the
container releases; use the model's container guide for its published release profiles.

<a id="where-to-find-things"></a><a id="model-weights-and-existing-downloads"></a>

## Documentation

| Looking for | Guide |
| --- | --- |
| Reuse downloaded weights, configure caches or prepare offline | [Model weights and caches](docs/MODEL_WEIGHTS.md) |
| Install into a supported vLLM environment | [Native installation](docs/NATIVE_EXECUTION.md) |
| Use the older compatibility launcher | [Legacy vLLM launcher](docs/EXISTING_VLLM.md) |
| Build or validate native runtime packages | [Native packaging (contributors)](docs/NATIVE_PACKAGING.md) |
| Run Qwen3.8 Flash Next on an AMD Instinct MI350P | [MI350P public default](docs/MI350P.md) |
| Run Kimi-K3.1-Pro on 4 AMD Instinct GPUs | [Kimi-K3.1-Pro community build](models/Kimi-K3.1-Pro/README.md) |
| Fix a failed start, a slowdown or a GPU reset | [Troubleshooting](docs/TROUBLESHOOTING.md) |
| Earlier announcements and results | [History](HISTORY.md) |
| Download wheels, runtimes or model weights | [GitHub Releases](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases) · [Hugging Face](https://huggingface.co/EliovpAI) |

## Support

Check [Troubleshooting](docs/TROUBLESHOOTING.md) first. For questions or problems,
[open an issue](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/new/choose). The bug report form asks for
your model and profile, GPUs and system RAM, kernel and driver versions, the PCIe link of each GPU, the launch command
with its `--dry-run` output (27B, Flash Next and Inkling 2 Mini launchers), the image digest and the logs.

## About Paiton

This repository contains public integrations and compiled runtime artifacts.
The plugin is [Apache-2.0 licensed](LICENSE); the Paiton compiler is proprietary.
Model weights and bundled components retain their own licenses. See
[third-party notices](THIRD_PARTY_NOTICES.md) and each model's notices.

[Paiton by ElioVP](https://eliovp.com/products/paiton).
