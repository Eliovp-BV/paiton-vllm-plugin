# Qwen4-35B-A3B benchmarks

All numbers on this page come from the release image on one AMD Radeon AI PRO R9700 at 300 W, measured on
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

## Decode, one request, by prompt category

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

## Several requests at once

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

## Prefill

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

## Decode after a long prompt

3 runs per prompt, 256 output tokens, medians. Decode speed after a long prompt also depends on how well the drafter
guesses that prompt's reply, so the longer prompt here is not slower on the 3-bit set.

| Prompt tokens | 3-bit first token | 3-bit decode | 4-bit first token | 4-bit decode |
|---|---|---|---|---|
| 28,241 | 3.2 s | 212.5 tok/s | 3.2 s | 189.6 tok/s |
| 114,004 | 13.5 s | 225.8 tok/s | 13.6 s | 175.7 tok/s |

Single runs on prompts up to 493,712 tokens are in the [model guide](README.md).

## Limits

- One card, one host. Your numbers depend on the card's power limit, its memory clock and the host.
- Sampled replies (temperature 0.7) differ from run to run, and the drafter's hit rate moves with them. A full pass
  on the release candidate earlier the same day gave 285.7 tok/s (3-bit) and 230.0 tok/s (4-bit) weighted decode,
  and prefill between 0.3 % lower and 4 % higher.
- The benchmark marks p99 values from 20 to 48 runs as rough, so this page lists medians for the time to first token
  and the prefill speed. The p99 values are in the JSON files.
