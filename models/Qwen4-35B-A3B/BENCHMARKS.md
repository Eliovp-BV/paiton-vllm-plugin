# Qwen4-35B-A3B benchmarks

This page ends with r2.3. Later reports: [r2.4](../../docs/benchmarks/r2.4/README.md), [r2.4 QualityBench](../../docs/benchmarks/r2.4/qualitybench/README.md) and
[r2.5](../../docs/benchmarks/r2.5/README.md). Up to r2.3 "no flags" meant the exact prompt path, which is `--exact-prefill` today.

## r2.3 (11 December 2026)

All numbers in this section were measured on 11 December 2026 on the test machine's two AMD Radeon AI PRO R9700s at
300 W, in one test that ran r2.2 and r2.3 side by side: the 3-bit set on one card and the 4-bit set on the other,
started together, so both cards were serving during every part. Per weight set the test started four fresh servers
through `run-qwen4-35b.sh`, one after the other: r2.2 without flags, r2.3 without flags, r2.3 with `--fast-prefill` and
r2.2 with `--fast-prefill`. Every cell ran three times.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3` @ `sha256:b2546799380b254547b0abdec47e877b67c4e8202d0c598f79b6cd1d36a7c95f`
- Compared with: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261209-r2.2` @ `sha256:4b8ff5dc753a85f8522e4ca92b4af70f7e88c84c6126c2129a9c24882ea89fac`
- Weights: the same revisions as r1 (below).
- Benchmark: BetterBench 0.6.0, corpus v1.0, standard profile: temperature 0.7, top-p 0.95, top-k 20, seed 42. Every
  request gets a unique prefix, so the prefix cache never helps. Thinking off (the server default).
- Each cell shows the best pass, then all three passes in brackets. A pass marked \* had a GPU memory eviction, a
  kernel compile or a host memory reclaim during it; the best pass is the highest one without a mark, or the highest
  of all three when every pass has one.
- Raw results: [3-bit](benchmarks/2026-12-11-r2.3/3bit/) and [4-bit](benchmarks/2026-12-11-r2.3/4bit/), one JSON file per
  pass, cleaned the same way as for r1. Files starting with `r2.2-` are the r2.2 image in the same test.
- The r2.2 numbers here come from this test and differ a little from the r2.2 section below, which ran on another day.

### Several requests at once

BetterBench 0.6.0 standard profile (temperature 0.7), no flags. 48 requests per level, spread over all eight
categories without weights. Total is all output tokens divided by the wall time of the level.

3-bit:

| Requests | r2.3 total tok/s | r2.2 total tok/s |
|---|---|---|
| 1 | 287.8 (287.9\* / 287.8 / 287.7) | 286.8 (272.5\* / 261.3\* / 286.8\*) |
| 2 | 418.9 (419.9\* / 418.9 / 418.8) | 404.3 (404.3\* / 379.6\* / 368.4\*) |
| 4 | 567.3 (564.8\* / 562.9 / 567.3) | 560.1 (560.1\* / 486.4\* / 558.2\*) |
| 8 | 813.0 (815.6\* / 813.0 / 785.2) | 715.2 (652.0\* / 709.3\* / 715.2\*) |

4-bit:

| Requests | r2.3 total tok/s | r2.2 total tok/s |
|---|---|---|
| 1 | 272.9 (272.6\* / 272.9 / 272.8) | 267.7 (258.6\* / 243.8\* / 267.7\*) |
| 2 | 389.0 (384.6\* / 382.6 / 389.0) | 303.4 (303.0\* / 292.5\* / 303.4\*) |
| 4 | 517.2 (517.3\* / 516.9 / 517.2) | 463.5 (462.0\* / 454.6\* / 463.5\*) |
| 8 | 747.3 (733.6\* / 730.3 / 747.3) | 659.5 (656.4\* / 659.5\* / 608.8\*) |

### Prefill

BetterBench 0.6.0 prefill sweep: one request at a time, a new prompt each time (the prefix cache never hits),
prompt tokens divided by the time to first token, tok/s. The 64K prompt ran with `--fast-prefill` only.

| Weights, image and flags | 2K (1,527 tokens) | 8K (5,905 tokens) | 16K (11,813 tokens) | 32K (23,560 tokens) | 64K (47,027 tokens) |
|---|---|---|---|---|---|
| 3-bit, r2.3, no flags | 10,435 (10,325 / 10,366\* / 10,435) | 10,536 (10,514 / 10,529\* / 10,536) | 10,511 (10,493 / 10,514\* / 10,511) | 10,468 (10,446 / 10,479\* / 10,468) | not run |
| 3-bit, r2.2, no flags | 10,317 (10,342\* / 10,366\* / 10,317) | 10,458 (10,446\* / 10,462\* / 10,458) | 10,436 (10,414\* / 10,445\* / 10,436) | 10,392 (10,312\* / 10,388\* / 10,392) | not run |
| 3-bit, r2.3, `--fast-prefill` | 12,304 (12,304 / 12,188 / 12,152) | 13,663 (13,663 / 13,603 / 13,566) | 13,763 (13,763 / 13,704 / 13,662) | 13,830 (13,830 / 13,785 / 13,758) | 13,482 (13,482 / 13,448 / 13,430) |
| 3-bit, r2.2, `--fast-prefill` | 11,783 (11,783 / 11,707 / 11,607) | 13,072 (13,072 / 13,036 / 13,028) | 13,099 (13,099 / 13,062 / 13,043) | 13,174 (13,174 / 13,150 / 13,151) | 12,842 (12,842 / 12,838 / 12,832) |
| 4-bit, r2.3, no flags | 10,221 (10,168 / 10,221 / 10,204) | 10,451 (10,441 / 10,446 / 10,451) | 10,438 (10,438 / 10,435 / 10,431) | 10,393 (10,385 / 10,393 / 10,392) | not run |
| 4-bit, r2.2, no flags | 10,162 (10,106\* / 10,162 / 10,114) | 10,356 (10,354\* / 10,356 / 10,353) | 10,340 (10,349\* / 10,336 / 10,340) | 10,290 (10,290\* / 10,284 / 10,290) | not run |
| 4-bit, r2.3, `--fast-prefill` | 11,923 (11,923 / 11,870 / 11,904) | 13,461 (13,413 / 13,461 / 13,443) | 13,559 (13,559 / 13,551 / 13,555) | 13,676 (13,658 / 13,668 / 13,676) | 13,347 (13,347 / 13,332 / 13,339) |
| 4-bit, r2.2, `--fast-prefill` | 11,443 (11,423 / 11,426 / 11,443) | 12,939 (12,923 / 12,934 / 12,939) | 12,972 (12,964 / 12,971 / 12,972) | 13,105 (13,092 / 13,087 / 13,105) | 12,797 (12,795 / 12,787 / 12,797) |

### LocalMaxxing

The LocalMaxxing speed test with `--fast-prefill` on both weight sets, lmx 0.1.66, three passes. Server command:
`bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --fast-prefill` (add `--weights 4bit` for the 4-bit set). code-v1 and
reasoning-v1 use the site's canonical prompt, 512-token replies, 1 request, 1 warm-up and 3 runs. Prefill cells: one
request, a new prompt each time, prefix caching off, time to first token measured at the client.

| Test | 3-bit tok/s | 4-bit tok/s |
|---|---|---|
| code-v1 | 405.9 (405.9 / 383.2 / 404.2) | 379.3 (379.3 / 378.9 / 376.6) |
| reasoning-v1 | 375.6 (375.6 / 359.7 / 342.7) | 338.6 (338.6 / 334.5 / 327.0) |
| Prefill, 8K (8,193 tokens) | 13,379 (13,372\* / 13,309 / 13,379) | 13,232 (13,232 / 13,199 / 13,168) |
| Prefill, 16K (16,211 tokens) | 13,797 (13,751\* / 13,767 / 13,797) | 13,663 (13,663 / 13,643 / 13,649) |
| Prefill, 32K (32,265 tokens) | 13,731 (13,716\* / 13,682 / 13,731) | 13,602 (13,595 / 13,599 / 13,602) |
| Prefill, 64K (64,355 tokens) | 13,296 (13,287\* / 13,265 / 13,296) | 13,254 (13,254 / 13,233 / 13,220) |
| Prefill, 128K (128,521 tokens) | 12,602 (12,611\* / 12,585 / 12,602) | 12,558 (12,548 / 12,558 / 12,552) |

### KV cache

| Flags | 3-bit KV cache (tokens) | 4-bit KV cache (tokens) |
|---|---|---|
| none | 812,695 | 582,656 |
| `--fast-prefill` | 646,686 | 421,840 |
| `--prefix-cache` | 757,865 | 515,831 |

r2.2 had 811,634 tokens on 3-bit without flags and 645,636 with `--fast-prefill`; the 4-bit sizes are the same.
The prefix-cache reuse test, host RAM and the accuracy check with `--fast-prefill` are in the
[r2.3 release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3).

## r2.2 (9 December 2026)

All numbers in this section were measured on 9 December 2026 on one AMD Radeon AI PRO R9700 at 300 W, each part on a
fresh server started through `run-qwen4-35b.sh`. The runs used a build with the same code and libraries as the
release image; the image differs from it only in one metadata file that no code reads.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261209-r2.2` @ `sha256:4b8ff5dc753a85f8522e4ca92b4af70f7e88c84c6126c2129a9c24882ea89fac`
- Weights: the same revisions as r1 (below).
- Benchmark: BetterBench 0.6.0, corpus v1.0, standard profile: temperature 0.7, top-p 0.95, top-k 20, seed 42. Every
  request gets a unique prefix, so the prefix cache never helps. Thinking off (the server default).
- The test machine has two R9700s. Each part below says whether the other card was serving or idle.
- Raw results: [3-bit](benchmarks/2026-12-09-r2.2/3bit/) and [4-bit](benchmarks/2026-12-09-r2.2/4bit/), one JSON file per
  phase and flag, cleaned the same way as for r1. The file names name the flags; `bb-conc-before.json` is the same
  build without this release's decode changes, from the same run as `bb-conc.json`.

### Decode, one request, by prompt category

BetterBench 0.6.0 standard profile (temperature 0.7, top-p 0.95, top-k 20), no flags. 3 warm-up runs, then 20
measured runs per category; speed is the median per-run decode speed. Tokens per update is how many tokens arrive
together in one stream update with the drafter on. First token is the median. Both cards of the test machine were serving during these runs.

| Category | Weight | 3-bit tok/s | 3-bit tokens per update | 3-bit first token | 4-bit tok/s | 4-bit tokens per update | 4-bit first token |
|---|---|---|---|---|---|---|---|
| json | 0.15 | 585.1 (r2.1 569.7) | 4.55 | 52 ms | 554.3 (r2.1 534.2) | 4.70 | 58 ms |
| math | 0 | 466.5 (r2.1 454.2) | 5.29 | 50 ms | 451.9 (r2.1 430.4) | 5.37 | 56 ms |
| file_edit | 0.1 | 405.4 (r2.1 388.2) | 4.19 | 55 ms | 345.2 (r2.1 329.4) | 4.01 | 59 ms |
| code | 0.3 | 368.6 (r2.1 364.9) | 4.28 | 52 ms | 366.5 (r2.1 347.0) | 4.26 | 60 ms |
| summarization | 0.1 | 326.8 (r2.1 317.9) | 3.16 | 55 ms | 265.4 (r2.1 244.8) | 2.81 | 59 ms |
| chat | 0 | 291.6 (r2.1 273.4) | 2.92 | 53 ms | 317.6 (r2.1 296.6) | 3.10 | 60 ms |
| reasoning | 0.2 | 248.2 (r2.1 227.5) | 2.42 | 51 ms | 254.9 (r2.1 234.1) | 2.44 | 56 ms |
| prose | 0.15 | 167.5 (r2.1 150.7) | 1.81 | 51 ms | 167.9 (r2.1 144.6) | 1.83 | 55 ms |
| Weighted | | 346.3 (r2.1 333.6) | | 52 ms | 330.3 (r2.1 310.1) | | 58 ms |

Weighted BetterBench decode in the same run: 3-bit 346.3 tok/s without the flag and 345.7 with it, 4-bit 330.3 and 335.0. Raw results: `bb-decode-fast-prefill.json`.

### Several requests at once

BetterBench 0.6.0 standard profile (temperature 0.7), no flags. 48 requests per level, spread over all eight
categories without weights. Total is all output tokens divided by the wall time of the level. One card was serving
and the other idle during these runs. "Before" is the same build without this release's decode changes, measured in
the same run.

| Requests | 3-bit total tok/s | 3-bit before | 3-bit per request | 3-bit first token | 4-bit total tok/s | 4-bit before | 4-bit per request | 4-bit first token |
|---|---|---|---|---|---|---|---|---|
| 1 | 286.8 | 271.1 | 372.7 | 52 ms | 271.7 | 259.3 | 354.3 | 58 ms |
| 2 | 403.7 | 395.8 | 263.4 | 72 ms | 306.6 | 351.5 | 183.1 | 78 ms |
| 4 | 561.0 | 558.0 | 192.9 | 84 ms | 492.0 | 497.7 | 159.7 | 88 ms |
| 8 | 713.8 | 714.6 | 126.7 | 101 ms | 650.3 | 647.1 | 116.9 | 108 ms |

### Decode on fixed prompts, one request, greedy

Temperature 0, one request at a time, no flags, a fresh server per run. Both cards of the test machine were serving during these runs. On these 14
replies the token ids are the same as without this release's decode changes.

| Prompt | Output tokens | 3-bit tok/s | 4-bit tok/s |
|---|---|---|---|
| BetterBench 0.6.0 code set (4 prompts, chat; median of 4) | each prompt's own limit | 406.1 | 407.0 |
| Fibonacci chat: "Write a short Python function that computes the Fibonacci sequence and explain it." through the chat template (median of 5) | 256 | 476.1 | 491.2 |
| Raw Fibonacci: the same prompt on `/v1/completions` without the chat template (median of 5) | 256 | 305.2 | 350.9 |

### Prefill

BetterBench 0.6.0 prefill sweep: one request at a time, a new prompt each time (the prefix cache never hits),
prompt tokens divided by the time to first token. One run per row. Both cards of the test machine were serving during these runs.

| Weights and flags | 2K (1,528 tokens) | 8K (5,906 tokens) | 16K (11,813 tokens) | 32K (23,560 tokens) | 64K (47,028 tokens) |
|---|---|---|---|---|---|
| r2.1, 3-bit | 10,005 | 9,911 | 9,752 | 9,624 | 9,421 |
| 3-bit, no flags | 10,650 | 10,742 | 10,664 | 10,536 | 10,311 |
| 3-bit, `--fast-prefill` | 11,893 | 13,275 | 13,273 | 13,285 | 12,941 |
| 3-bit, `--prefix-cache --fast-prefill` | 11,828 | 12,616 | 12,607 | 12,470 | 12,260 |
| r2.1, 4-bit | 9,780 | 9,728 | 9,559 | 9,387 | 9,263 |
| 4-bit, no flags | 10,361 | 10,499 | 10,424 | 10,281 | 10,166 |
| 4-bit, `--fast-prefill` | 11,602 | 13,111 | 13,110 | 13,106 | 12,813 |
| 4-bit, `--prefix-cache --fast-prefill` | 11,543 | 12,426 | 12,376 | 12,244 | 12,067 |

With `--prefix-cache` and `--fast-prefill` together the server keeps chunks of 2,048 tokens, so that row is slower
than `--fast-prefill` alone; the 8-bit paths stay on.

### KV cache and context

| KV cache in tokens (fp8 QSA pages), as the server log prints it (`GPU KV cache size`) | 3-bit | 4-bit |
|---|---|---|
| No flags | 811,634 (r2.1 688,562) | 582,656 (r2.1 464,896) |
| `--fast-prefill` | 645,636 | 421,840 |
| `--prefix-cache` | 757,865 | 515,831 |
| `--prefix-cache --fast-prefill` | 756,021 | 515,831 |
| `--vision` | 701,294 | 476,160 |
| Context per request, in every row above | up to 499,712 tokens | 262,144 tokens |

Want faster prefill (13K+)? Your KV cache shrinks to 645,636 tokens (from 811,634) on the 3-bit set and to
421,840 tokens (from 582,656) on the 4-bit set.

Without flags r2.2 holds 17.9 % more KV tokens than r2.1 on the 3-bit set and 25.3 % more on the 4-bit set.
It would hold 23,341 and 22,528 tokens more, but that memory keeps a 250 MiB 4-bit copy of the output head,
which speeds up decode.

### Long prompts

LocalMaxxing's prefill cells with `--fast-prefill`: one request, a new prompt each time, prefix caching off, time to
first token measured at the client. Both cards of the test machine were serving during these runs (one weight set on each).

| Prompt | 3-bit tok/s | 3-bit first token | 4-bit tok/s | 4-bit first token |
|---|---|---|---|---|
| 8K (8,194 tokens) | 12,751 | 0.64 s | 12,943 | 0.63 s |
| 16K (16,212 tokens) | 13,233 | 1.23 s | 13,365 | 1.21 s |
| 32K (32,266 tokens) | 13,158 | 2.45 s | 13,226 | 2.44 s |
| 64K (64,356 tokens) | 12,768 | 5.04 s | 12,824 | 5.02 s |
| 128K (128,522 tokens) | 12,136 | 10.59 s | 12,163 | 10.57 s |

### LocalMaxxing

The full LocalMaxxing speed test with `--fast-prefill` on both weight sets, lmx 0.1.66. Matrix results on the site: [3-bit](https://www.localmaxxing.com/en/inference-benchmarks/cmxg4ag50001ztb013vw675fz), [4-bit](https://www.localmaxxing.com/en/inference-benchmarks/cmxg4dbnj002rtb01z8l4crpe).
Server command: `bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --fast-prefill` (add `--weights 4bit` for the 4-bit set). Both cards of the test machine were serving during these runs (one weight set on each).

| Test | Settings | 3-bit | 4-bit |
|---|---|---|---|
| code-v1 | the site's canonical prompt, 512-token replies, 1 request, 1 warm-up and 3 runs | 410.8 tok/s | 346.2 tok/s |
| reasoning-v1 | the site's canonical prompt, 512-token replies, 1 request, 1 warm-up and 3 runs | 350.8 tok/s | 326.1 tok/s |
| Matrix, decode, 1 user | context 0, 30 s, up to 8,192 tokens, the site's prompt at the server's default sampling | 230.7 tok/s | 212.6 tok/s |
| Matrix, decode, 2 users | context 0, 30 s, up to 8,192 tokens, the site's prompt at the server's default sampling | 348.6 tok/s | 278.0 tok/s |
| Matrix, decode, 4 users | context 0, 30 s, up to 8,192 tokens, the site's prompt at the server's default sampling | 533.4 tok/s | 511.6 tok/s |

The same run's prefill cells are in [Long prompts](#long-prompts).

### Accuracy with `--fast-prefill`

kl-v2: 118 chat and agent conversations, 169,310 scored positions, the 64 most likely tokens per position against
a 16-bit reference, 95 % bootstrap intervals over conversations.

| kl-v2, separate runs (not paired) | 3-bit KL to 16-bit | 3-bit same top token | 4-bit KL to 16-bit | 4-bit same top token |
|---|---|---|---|---|
| No flags (measured on r2.1) | 0.0593 [0.0537, 0.0652] | 90.65 % | 0.0349 [0.0316, 0.0383] | 92.89 % |
| `--fast-prefill` | 0.0617 [0.0559, 0.0674] | 90.39 % | 0.0385 [0.0349, 0.0424] | 92.53 % |

Turning the flag on: 3-bit 0.0593 to 0.0617, 4-bit 0.0349 to 0.0385. Without flags, r2.2 gives the same tokens and
log-probabilities as r2.1 for a single request. With several requests at once, outputs on near-tie prompts can differ between runs, as they already do between r2.1 runs.

| kl-v2, paired (both arms in one run) | 3-bit | 4-bit |
|---|---|---|
| This release's flag against the first build of the flag | +0.0011 [+0.0005, +0.0017] | +0.0011 [+0.0006, +0.0016] |
| First build of the flag against no flag, on r2.1 | 0.0592 to 0.0606, +0.0014 [+0.0009, +0.0020] | 0.0351 to 0.0372, +0.0021 [+0.0016, +0.0027] |

The first build of the flag had 8-bit activations in the dense matrix products only, in 2,048-token chunks.

Long context: 44 real documents of 8K to 32K tokens (22 web texts, 22 agent transcripts), one request each, so
every document runs the 8,192-token chunks; scored at context 2,048 and above (229,813 positions in 41 documents).

| Long context | 3-bit | 4-bit |
|---|---|---|
| KL to 16-bit with `--fast-prefill` | 0.0658 [0.0566, 0.0771] | 0.0397 [0.0342, 0.0466] |
| Paired against the first build of the flag | +0.00095 [+0.00041, +0.00159] | +0.00079 [+0.00039, +0.00114] |
| The same by context: 2K-8K / 8K-16K / 16K-32K | +0.0011 / +0.0008 / +0.0006 | +0.00084 / +0.00075 / +0.00065 |

The cost of the flag does not grow with context up to 32K tokens.

The 16-bit model differs from itself by KL 0.0142 when only the batch layout changes.

### Limits

- One card, one host. Your numbers depend on the card's power limit, its memory clock and the host.
- Runs with the other card serving share the host's CPU and PCIe links with it.
- Sampled replies (temperature 0.7) differ from run to run, and the drafter's hit rate moves with them.
- The benchmark marks p99 values from 20 to 48 runs as rough, so this section lists medians for the time to first
  token and the prefill speed. The p99 values are in the JSON files.

## r2.1 (7 December 2026)

All numbers in this section come from the r2.1 release image on one AMD Radeon AI PRO R9700 at 300 W, measured on
7 December 2026. Each part ran on a fresh server started with the default settings (no flags) through
`run-qwen4-35b.sh`; the image rows used `--vision`.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261207-r2.1` @ `sha256:0601358229e3de4587b623fb3f59b17fc3a944cbf40b3f508cb4ce6364bc281d`
- Weights: the same revisions as r1 (below).
- The 3-bit prefill rows were measured on a release candidate whose settings for those rows are the same as
  the release image's. The 4-bit image rows were measured on a candidate that drafted 3 tokens per step on 4-bit. The
  4-bit decode and concurrency rows are the mean of two fresh servers (raw results `bb-decode.json` and
  `bb-decode-2.json`, `bb-conc.json` and `bb-conc-2.json`).
- Benchmark: BetterBench 0.6.0, corpus v1.0, standard profile: temperature 0.7, top-p 0.95, top-k 20, seed 42. Every
  request gets a unique prefix, so the prefix cache never helps. Thinking off (the server default).
- Server defaults: fp8 KV pages, drafter on. 3-bit: 7 drafted tokens per step for one request, 5 for 2 to 4, 3 for 5
  to 8. 4-bit: 7 for one request, 3 for 2 to 8 (r1: 3). Up to 499,712 tokens per request on the 3-bit set and 262,144 on the 4-bit set.
- Raw results: [3-bit](benchmarks/2026-12-07-r2.1/3bit/) and [4-bit](benchmarks/2026-12-07-r2.1/4bit/), one JSON file per
  phase, cleaned the same way as for r1.

### Decode, one request, by prompt category

3 warm-up runs, then 20 measured runs per category. Speed is the median per-run decode speed. Tokens per update is how
many tokens arrive together in one stream update with the drafter on. Time to first token is the median.

| Category | Weight | 3-bit tok/s | 3-bit tokens per update | 3-bit first token | 4-bit tok/s | 4-bit tokens per update | 4-bit first token |
|---|---|---|---|---|---|---|---|
| json | 0.15 | 569.7 | 4.58 | 54 ms | 534.2 | 4.77 | 60 ms |
| math | 0 | 454.2 | 5.40 | 52 ms | 430.4 | 5.42 | 59 ms |
| file_edit | 0.1 | 388.2 | 4.20 | 57 ms | 329.4 | 4.01 | 61 ms |
| code | 0.3 | 364.9 | 4.47 | 54 ms | 347.0 | 4.31 | 60 ms |
| summarization | 0.1 | 317.9 | 3.22 | 56 ms | 244.8 | 2.85 | 61 ms |
| chat | 0 | 273.4 | 2.95 | 51 ms | 296.6 | 3.16 | 61 ms |
| reasoning | 0.2 | 227.5 | 2.59 | 54 ms | 234.1 | 2.55 | 59 ms |
| prose | 0.15 | 150.7 | 1.83 | 53 ms | 144.6 | 1.85 | 56 ms |
| **Weighted** | | **333.6** | | 54 ms | **310.1** | | 59 ms |

r1 for comparison: 284.9 (3-bit) and 230.0 (4-bit). The median time between stream updates is 11.9 to 13.0 ms in
every category, and its 99th percentile is 12.7 to 14.2 ms.

### Several requests at once

48 requests per level, spread over all eight categories without weights. Total is all output tokens divided by the
wall time of the level, so it includes the time to first token and the gaps between requests.

| Requests | 3-bit total tok/s | 3-bit per request | 3-bit first token | 4-bit total tok/s | 4-bit per request | 4-bit first token |
|---|---|---|---|---|---|---|
| 1 | 267.4 | 354.1 | 54 ms | 255.9 | 337.3 | 60 ms |
| 2 | 382.6 | 257.3 | 85 ms | 341.8 | 205.1 | 109 ms |
| 4 | 540.4 | 188.4 | 97 ms | 476.6 | 154.6 | 119 ms |
| 8 | 677.7 | 120.1 | 131 ms | 614.3 | 109.4 | 138 ms |

### Prefill

2 warm-up runs, then 8 measured runs per depth, 16 output tokens, on a server that had not yet served several
requests at once. Prefill speed is prompt tokens divided by the time to first token, measured at the client.

| Depth | Prompt tokens | 3-bit tok/s | 3-bit first token | 4-bit tok/s | 4-bit first token |
|---|---|---|---|---|---|
| 2K | 1,528 | 10,005 | 0.15 s | 9,780 | 0.16 s |
| 8K | 5,906 | 9,911 | 0.60 s | 9,728 | 0.61 s |
| 16K | 11,813 | 9,752 | 1.21 s | 9,559 | 1.24 s |
| 32K | 23,560 | 9,624 | 2.45 s | 9,387 | 2.52 s |
| 64K | 47,028 | 9,421 | 4.99 s | 9,263 | 5.08 s |

A second pass on a fresh server read the 3-bit 2K and 8K prompts at 10,003 / 9,937 tok/s.

### Decode after a long prompt

256 output tokens per run, temperature 0.7, 16 fixed seeds per prompt on a fresh server for each weight set; decode
as all tokens divided by all decode time, first token as the median. The same documents are sent as chat messages, so
the prompts are 28,230 and 113,994 tokens. The r1 columns ran the r1 image with the same recipe. Single
runs at these lengths spread from about 160 to 240 tok/s, because the drafter's hit rate depends on the sampled reply.
The r1 section below lists r1's first measurement (medians of 3 runs, 212.5 and 225.8 tok/s), which this spread makes
too noisy to compare with.

| Prompt tokens | 3-bit first token | 3-bit decode | 3-bit decode, r1 | 4-bit first token | 4-bit decode | 4-bit decode, r1 |
|---|---|---|---|---|---|---|
| 28,230 | 3.0 s | 201.3 tok/s | 194.4 tok/s | 3.0 s | 195.0 tok/s | 181.1 tok/s |
| 113,994 | 12.6 s | 188.8 tok/s | 195.8 tok/s | 12.7 s | 181.7 tok/s | 179.4 tok/s |

At 113,994 tokens r2.1 decodes 3.6 % slower than r1 on the 3-bit set; its first token comes 5.1 % sooner. At 113,994 tokens r2.1 decodes 1.3 % faster than r1 on the 4-bit set; its first token comes 5.1 % sooner.

### Image input (`--vision`)

One new image per request, 5 rounds, 256 output tokens, medians.

| Image | 3-bit first token | 3-bit decode | 4-bit first token | 4-bit decode |
|---|---|---|---|---|
| 1920x1080 | 0.41 s | 235.6 tok/s | 0.42 s | 213.4 tok/s |
| 2560x1440 | 0.83 s | 248.3 tok/s | 0.84 s | 231.3 tok/s |
| 3840x2160 | 2.55 s | 253.6 tok/s | 2.60 s | 190.6 tok/s |

### Limits

- One card, one host. Your numbers depend on the card's power limit, its memory clock and the host.
- Sampled replies (temperature 0.7) differ from run to run, and the drafter's hit rate moves with them.
- The benchmark marks p99 values from 20 to 48 runs as rough, so this section lists medians for the time to first
  token and the prefill speed. The p99 values are in the JSON files.

## r1 (5 December 2026)
All numbers in this section come from the r1 release image on one AMD Radeon AI PRO R9700 at 300 W, measured on
5 December 2026. Each weight set ran on a fresh server started with the default settings (no flags).

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261205-r1` @
  `sha256:b88fe0129663b84c96869429ef3f0548ed0b70f7b15c569884b4e2be07d45e14`
- Weights: [3-bit W3A8](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4) (revision
  21ea0b3a79cc62a98a3959e019b34c88ca2a1880) and [4-bit W4A8](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4)
  (revision fcad171cd554981fdcef9f191dec4e61b624604b)
- Benchmark: BetterBench 0.6.0, corpus v1.0, standard profile: temperature 0.7, top-p 0.95, top-k 20, seed 42. Every
  request gets a unique prefix, so the prefix cache never helps. Thinking off (the server default).
- Server defaults: fp8 KV pages, drafter on (3-bit: 5 drafted tokens per step up to 4 requests, 3 above; 4-bit: 3),
  up to 499,712 tokens per request on the 3-bit set and 262,144 on the 4-bit set.
- Raw results: [3-bit](benchmarks/2026-12-05-r1/3bit/) and [4-bit](benchmarks/2026-12-05-r1/4bit/), one JSON file per
  phase with every run. We removed the host name, the local endpoint, an internal build label and the GPU's rocm-smi
  dump, and added the weight set to the notes.

### Decode, one request, by prompt category

3 warm-up runs, then 20 measured runs per category. Speed is the median per-run decode speed. Tokens per update is how
many tokens arrive together in one stream update with the drafter on. Time to first token is the median.

| Category | Weight | 3-bit tok/s | 3-bit tokens per update | 3-bit first token | 4-bit tok/s | 4-bit tokens per update | 4-bit first token |
|---|---|---|---|---|---|---|---|
| json | 0.15 | 431.6 | 3.89 | 56 ms | 305.4 | 3.25 | 69 ms |
| math | 0 | 364.6 | 4.51 | 54 ms | 281.5 | 3.43 | 62 ms |
| file_edit | 0.1 | 320.4 | 3.66 | 63 ms | 236.7 | 2.93 | 71 ms |
| code | 0.3 | 315.3 | 3.94 | 56 ms | 255.0 | 3.17 | 68 ms |
| summarization | 0.1 | 282.8 | 3.04 | 62 ms | 215.6 | 2.46 | 64 ms |
| chat | 0 | 247.6 | 2.77 | 64 ms | 230.5 | 2.58 | 65 ms |
| reasoning | 0.2 | 216.6 | 2.47 | 56 ms | 202.3 | 2.29 | 63 ms |
| prose | 0.15 | 146.5 | 1.85 | 54 ms | 147.0 | 1.83 | 63 ms |
| **Weighted** | | **284.9** | | 57 ms | **230.0** | | 66 ms |

The weighted figure is the published decode speed: the category medians weighted as in the Weight column (math and
chat count 0). The median time between stream updates is 12.3 to 12.7 ms in every category, and its 99th percentile is 13.0 to
14.6 ms.

### Several requests at once

48 requests per level, spread over all eight categories without weights. Total is all output tokens divided by the
wall time of the level, so it includes the time to first token and the gaps between requests. That is why the total
at one request (242.7) is below the weighted 284.9 above.

| Requests | 3-bit total tok/s | 3-bit per request | 3-bit first token | 4-bit total tok/s | 4-bit per request | 4-bit first token |
|---|---|---|---|---|---|---|
| 1 | 242.7 | 301.3 | 56 ms | 210.2 | 253.2 | 64 ms |
| 2 | 377.0 | 253.1 | 93 ms | 338.9 | 215.7 | 115 ms |
| 4 | 524.5 | 177.4 | 130 ms | 475.4 | 154.0 | 124 ms |
| 8 | 668.6 | 114.9 | 143 ms | 618.8 | 112.7 | 140 ms |

Per request is the median decode speed of one request; first token is the median.

### Prefill

2 warm-up runs, then 8 measured runs per depth, 16 output tokens. Prefill speed is prompt tokens divided by the time
to first token, measured at the client. The depth names are the benchmark's own; the prompt token counts are the real
ones.

| Depth | Prompt tokens | 3-bit tok/s | 3-bit first token | 4-bit tok/s | 4-bit first token |
|---|---|---|---|---|---|
| 2K | 1,528 | 9,308 | 0.16 s | 9,250 | 0.16 s |
| 8K | 5,906 | 8,980 | 0.66 s | 9,012 | 0.66 s |
| 16K | 11,813 | 8,882 | 1.33 s | 8,903 | 1.33 s |
| 32K | 23,560 | 8,797 | 2.68 s | 8,813 | 2.67 s |
| 64K | 47,028 | 8,669 | 5.43 s | 8,747 | 5.39 s |

### Decode after a long prompt

3 runs per prompt, 256 output tokens, medians. Decode speed after a long prompt also depends on how well the drafter
guesses that prompt's reply, so the longer prompt here is not slower on the 3-bit set.

| Prompt tokens | 3-bit first token | 3-bit decode | 4-bit first token | 4-bit decode |
|---|---|---|---|---|
| 28,241 | 3.2 s | 212.5 tok/s | 3.2 s | 189.6 tok/s |
| 114,004 | 13.5 s | 225.8 tok/s | 13.6 s | 175.7 tok/s |

Single runs on prompts up to 493,712 tokens are in the [model guide](README.md).

### Limits

- One card, one host. Your numbers depend on the card's power limit, its memory clock and the host.
- Sampled replies (temperature 0.7) differ from run to run, and the drafter's hit rate moves with them. A full pass
  on the release candidate earlier the same day gave 285.7 tok/s (3-bit) and 230.0 tok/s (4-bit) weighted decode,
  and prefill between 0.3 % lower and 4 % higher.
- The benchmark marks p99 values from 20 to 48 runs as rough, so this page lists medians for the time to first token
  and the prefill speed. The p99 values are in the JSON files.
