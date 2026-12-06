# Qwen4-35B-A3B benchmarks

## r2 (6 December 2026)

All numbers in this section come from the r2 release image on one AMD Radeon AI PRO R9700 at 300 W, measured on
6 December 2026. Each part ran on a fresh server started with the default settings (no flags) through
`run-qwen4-35b.sh`; the image rows used `--vision`.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261206-r2` @ `sha256:f052fa0a3376f09b990a98348877621e989d5e80c080062bb3cd2f892f65fbf5`
- Weights: the same revisions as r1 (below).
- The 4-bit rows and the 3-bit prefill rows were measured on release candidates whose settings for those rows are the
  same as the release image's.
- Benchmark: BetterBench 0.6.0, corpus v1.0, standard profile: temperature 0.7, top-p 0.95, top-k 20, seed 42. Every
  request gets a unique prefix, so the prefix cache never helps. Thinking off (the server default).
- Server defaults: fp8 KV pages, drafter on. 3-bit: 7 drafted tokens per step for one request, 5 for 2 to 4, 3 for 5
  to 8. 4-bit: 3 (as in r1). Up to 499,712 tokens per request on the 3-bit set and 262,144 on the 4-bit set.
- Raw results: [3-bit](benchmarks/2026-12-06-r2/3bit/) and [4-bit](benchmarks/2026-12-06-r2/4bit/), one JSON file per
  phase, cleaned the same way as for r1.

### Decode, one request, by prompt category

3 warm-up runs, then 20 measured runs per category. Speed is the median per-run decode speed. Tokens per update is how
many tokens arrive together in one stream update with the drafter on. Time to first token is the median.

| Category | Weight | 3-bit tok/s | 3-bit tokens per update | 3-bit first token | 4-bit tok/s | 4-bit tokens per update | 4-bit first token |
|---|---|---|---|---|---|---|---|
| json | 0.15 | 548.8 | 4.58 | 57 ms | 305.3 | 3.20 | 63 ms |
| math | 0 | 438.6 | 5.40 | 54 ms | 282.8 | 3.43 | 62 ms |
| file_edit | 0.1 | 374.4 | 4.20 | 58 ms | 235.8 | 2.93 | 64 ms |
| code | 0.3 | 351.5 | 4.47 | 56 ms | 257.6 | 3.20 | 64 ms |
| summarization | 0.1 | 307.6 | 3.22 | 58 ms | 214.5 | 2.43 | 63 ms |
| chat | 0 | 263.5 | 2.95 | 52 ms | 228.3 | 2.58 | 63 ms |
| reasoning | 0.2 | 219.7 | 2.59 | 56 ms | 201.8 | 2.26 | 63 ms |
| prose | 0.15 | 145.2 | 1.83 | 54 ms | 145.8 | 1.83 | 61 ms |
| **Weighted** | | **321.7** | | 56 ms | **230.3** | | 63 ms |

r1 for comparison: 284.9 (3-bit) and 230.0 (4-bit). The median time between stream updates is 12.3 to 12.8 ms in
every category, and its 99th percentile is 13.1 to 14.1 ms.

### Several requests at once

48 requests per level, spread over all eight categories without weights. Total is all output tokens divided by the
wall time of the level, so it includes the time to first token and the gaps between requests.

| Requests | 3-bit total tok/s | 3-bit per request | 3-bit first token | 4-bit total tok/s | 4-bit per request | 4-bit first token |
|---|---|---|---|---|---|---|
| 1 | 257.7 | 342.7 | 56 ms | 210.3 | 249.3 | 62 ms |
| 2 | 380.6 | 256.8 | 85 ms | 340.2 | 212.8 | 112 ms |
| 4 | 538.0 | 189.7 | 96 ms | 480.2 | 156.7 | 121 ms |
| 8 | 675.1 | 119.0 | 122 ms | 628.5 | 114.8 | 139 ms |

### Prefill

2 warm-up runs, then 8 measured runs per depth, 16 output tokens, on a server that had not yet served several
requests at once. Prefill speed is prompt tokens divided by the time to first token, measured at the client.

| Depth | Prompt tokens | 3-bit tok/s | 3-bit first token | 4-bit tok/s | 4-bit first token |
|---|---|---|---|---|---|
| 2K | 1,528 | 9,748 | 0.16 s | 9,510 | 0.16 s |
| 8K | 5,906 | 9,764 | 0.61 s | 9,596 | 0.62 s |
| 16K | 11,813 | 9,609 | 1.23 s | 9,429 | 1.25 s |
| 32K | 23,560 | 9,487 | 2.49 s | 9,281 | 2.54 s |
| 64K | 47,028 | 9,312 | 5.05 s | 9,201 | 5.11 s |

### Decode after a long prompt

256 output tokens per run, temperature 0.7. 3-bit: 8 fixed seeds per prompt on a fresh server, decode as all
tokens divided by all decode time, first token as the median; the same documents sent as chat messages, so the prompts
are 28,230 and 113,994 tokens. 4-bit: median of 3 runs. Single runs at these lengths
spread from about 160 to 240 tok/s, because the drafter's hit rate depends on the sampled reply; r1's 212.5 and
225.8 (below) are medians of 3 runs, so compare them with care.

| Prompt tokens | 3-bit first token | 3-bit decode | 4-bit first token | 4-bit decode |
|---|---|---|---|---|
| 28,241 | 3.0 s | 201.0 tok/s | 3.1 s | 177.9 tok/s |
| 114,004 | 12.7 s | 190.6 tok/s | 12.9 s | 174.9 tok/s |

### Image input (`--vision`)

One new image per request, 5 rounds, 256 output tokens, medians.

| Image | 3-bit first token | 3-bit decode | 4-bit first token | 4-bit decode |
|---|---|---|---|---|
| 1920x1080 | 0.42 s | 227.1 tok/s | 0.42 s | 206.1 tok/s |
| 2560x1440 | 0.84 s | 239.5 tok/s | 0.85 s | 222.8 tok/s |
| 3840x2160 | 2.56 s | 246.3 tok/s | 2.59 s | 183.6 tok/s |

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
