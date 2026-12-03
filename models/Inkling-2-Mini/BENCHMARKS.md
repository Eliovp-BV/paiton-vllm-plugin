# Inkling 2 Mini benchmarks

Measured on 25 and 26 November 2026 on a single Radeon AI PRO R9700 (gfx1201, 32 GB) at a 300 W power cap,
with the images `inkling-2-mini-rdna4-v1.2.0` (default and `--fast`) and `inkling-2-mini-w3-rdna4-v1.2.0` (super fast)
or the earlier builds a table names (ROCm 10.2, vLLM 0.32), and the checkpoint `thinkingmachines/Inkling-2-Mini` at
revision `7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6`, with the launcher's defaults unless a row says otherwise: the
4-bit cache (`--kv-cache kv4`) and speculative decoding with the default drafter (its checkpoint and revision are in
[NOTICE.md](NOTICE.md)). The [16 GB section](#16-gb-cards-an-r9700-held-to-16-gb) and the
[v1.3.0 section](#v130-against-v120-on-a-32-gb-card) were measured on 28 and 29 November with the v1.3.0 image
`inkling-2-mini-rdna4-v1.3.0`, the [v1.4.0 section](#v140-against-v130) on 1 and 2 December with the v1.4.0
release candidate, and its v1.4.1 rows on 2 and 3 December; the other tables are from v1.2.0 and the earlier builds they name.

vLLM has no path for this model on the R9700, so there is no stock number to compare with. Every comparison here is
with Paiton's own first complete build of 24 November ("first build" below): the same weights and arithmetic on
Paiton's first compiled expert, attention and operator libraries, with the layers called one by one from Python and
without the drafter.

## How the numbers were taken

- Every arm is a fresh container and a fresh server. Comparisons run in mirrored order (old, new, new, old) and the
  tables show both runs of each arm.
- Each table says whether its requests are greedy (temperature 0) or at temperature 1.0, the model's default
  (its `generation_config.json`: temperature 1.0, no top-p or top-k, which the server uses when a request sets none).
  Sampled runs use seed 1, and their replies differ from the greedy ones in length.
- "Real text" is 11 requests: chat, code and tool-call prompts with 64 to 160 new tokens each, and one 2,400-token
  prompt with 64 new tokens. The first request or group warms the server up and is not counted. Tokens per second
  is the number of generated tokens divided by the wall time of the requests, prompt processing included.
- `vllm bench serve` is vLLM's benchmark client in the image: real-text prompts (Python standard library source
  and a coding task) that each start with their own line, so no request reuses another's cached tokens, and
  replies run to 512 tokens. The guide's headline speeds come from it.
- The default-setting tables from "Context and cache formats" to "Release image against the first build" come from
  v1.0.0 and the build before it. Run again on v1.0.0, the `vllm bench serve` cells came within 0.4 % of them and the
  1,038,311-token prompt read at 1,174 tok/s against 1,172; the 1,038,311-token rows are v1.0.0's own runs, except the
  fact cell of the cache-format table, which is v1.2.0's. v1.2.0 has
  the same model libraries except the expert library, whose prompt kernels are faster and give the same bits: with
  the default settings its greedy tokens are the same as v1.0.0's on the 11 check requests, alone and four at once.
  A v1.2.0 run of the 1,024-token `vllm bench serve` cells with the drafter on came within 1 % of the "on" columns
  below (151.8 / 129.8 tok/s with one request, 287.7 / 296.2 with four; one run, not mirrored). The
  [fast mode and super fast](#fast-mode---fast-and-super-fast-3-bit-image) numbers come from the v1.2.0 images.
- No other job ran on this card during an arm. The second card of the host ran other work at the same time.
- Compare numbers within the same card: the same image and arm ran 2.6 % faster on the host's second R9700 than on
  the first. All rows of a table come from the same card; the `vllm bench serve` table is from the second card.

## Context and cache formats, greedy

The real-text set with each `--kv-cache` format, mirrored (fp8, bf16, bf16, fp8; the `kv4` row is the default's
mirror against an earlier build):

| `--kv-cache` | Tokens per request | 11 requests, tok/s at 1 / 4 | Tokens per check step at 1 / 4 |
| --- | ---: | --- | --- |
| `kv4` (default) | 1,048,576 | 142.7 / 240.7 and 142.6 / 241.0 | 4.03 / 3.68 |
| `fp8` | 558,496 | 140.1 / 237.1 and 140.6 / 238.1 | 3.95 / 3.68 |
| `bf16` | 279,248 | 146.5 / 244.2 and 146.7 / 243.1 | 4.15 / 3.81 |

Ten facts hidden in a long text, one request, reply budget 4,000 tokens, one run each. Each cell: prompt speed,
facts found, generation speed after the prompt:

| `--kv-cache` | 260,049 tokens | 522,196 tokens | 1,038,311 tokens |
| --- | --- | --- | --- |
| `kv4` (default) | 2,542 tok/s, 9 of 10 without an answer, 193.6 tok/s | 1,772 tok/s, 10 of 10, 125.6 tok/s | 1,185 tok/s, 8 of 10 without an answer or 10 of 10 (two texts), 103.6 tok/s |
| `fp8` | 2,397 tok/s, 9 of 10, 158.0 tok/s | 1,713 tok/s, 10 of 10, 120.8 tok/s | does not fit |
| `bf16` | 2,380 tok/s, 10 of 10, 120.0 tok/s | does not fit | does not fit |

The fp8 miss at 260,049 tokens is a reply that spent its 4,000-token budget on reasoning and never started the
answer; its reasoning names 9 of the 10 facts. The 260,049-token `kv4` cell is a v1.2.0 run, on a 260,062-token text with other random facts:
greedy, the reasoning named 9 of the 10 facts and then repeated a line until the 4,000-token cap; at temperature
1.0 the reasoning also named 9 of 10 and the cap came before the answer (prompt 2,542 tok/s, generation 193.6 tok/s greedy and 141.8 at temperature 1.0). v1.0.0 found all ten on a
different text. The 1,038,311-token `kv4` cell is a v1.2.0 run, on a text with other random facts: greedy, the reasoning named
8 of the 10 facts, then repeated a list until the 4,000-token cap, so no answer came. At temperature 1.0 the reply
gave 9 of 10 (1,187 tok/s, generation 117.4 tok/s). v1.0.0 gives the same greedy output on this text: the same loop, 8 of 10 in the reasoning. On a second text with new random facts,
greedy gave all ten in the reply (1,190 tok/s); at temperature 1.0 its reasoning named all ten, but the 4,000-token
cap came before the answer.

## `vllm bench serve`, 1,024-token prompts

vLLM's own benchmark client from the image, on the host's second card. Off is `--no-drafter`, on is the default; four
fresh servers in the order off, on, on, off; no prompt tokens came from the prefix cache. Requests per cell: 8 at one
and two clients, 16 at four. Total output tok/s:

| Requests at once | Mode | Off, runs 1 / 4 | On, runs 2 / 3 | On / off | First token p50, off / on | Time per token p50, off / on |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | greedy | 68.8 / 68.8 | 151.3 / 151.3 | 2.20x | 290 / 317 ms | 14.0 / 6.0 ms |
| 2 | greedy | 112.1 / 112.1 | 200.9 / 200.8 | 1.79x | 473 / 380 ms | 16.9 / 8.8 ms |
| 4 | greedy | 170.8 / 170.5 | 285.0 / 284.8 | 1.67x | 635 / 417 ms | 22.3 / 12.8 ms |
| 1 | temperature 1.0 | 68.9 / 68.9 | 129.4 / 129.4 | 1.88x | 291 / 300 ms | 14.0 / 7.2 ms |
| 2 | temperature 1.0 | 112.1 / 112.2 | 199.5 / 201.4 | 1.79x | 474 / 377 ms | 16.9 / 9.1 ms |
| 4 | temperature 1.0 | 169.5 / 169.4 | 296.0 / 294.3 | 1.74x | 635 / 461 ms | 22.5 / 12.4 ms |

At four requests the default drafter checks 3.38 (greedy) and 3.49 (temperature 1.0) tokens per step, at one
request 4.07 and 3.40.

## Long prompts, greedy

One request per length, 320 new tokens, one run each (not mirrored), prompt not in the prefix cache:

| Prompt tokens | First token | Prompt speed | Generation, no drafter | Generation, default drafter |
| ---: | ---: | ---: | ---: | ---: |
| 4,285 | 1.1 s | 3,824 tok/s | 69.0 tok/s | 120.7 tok/s |
| 17,225 | 4.4 s | 3,921 tok/s | 68.0 tok/s | 110.8 tok/s |
| 71,411 | 20.3 s | 3,524 tok/s | 64.7 tok/s | 130.3 tok/s |
| 143,840 | 46.9 s | 3,068 tok/s | 61.2 tok/s | 106.6 tok/s |
| 218,915 | 80.6 s | 2,718 tok/s | 57.8 tok/s | 117.1 tok/s |
| 522,196 | 294.7 s | 1,772 tok/s | not run | 125.6 tok/s (2,684 tokens, the fact check above) |

First token and prompt speed are from the run without the drafter; with the drafter they are within 2 %. At every
length up to 218,915 tokens, and at a 43-token prompt, the reply with the drafter is the same text as the reply
without it. Each length is one run with its own reply, so generation speed does not fall steadily with the length.

Four requests of 247,027 prompt tokens each at once (988,108 in the cache together) all finished: the card's memory
peaked at 29.89 of 31.86 GiB, system memory use did not grow and vLLM preempted no request.

BetterBench 0.6.0, standard decode and concurrency runs (temperature 0.7, top-p 0.95, top-k 20, prompts of changing
length), on v1.0.0 and again on this image: card memory peaked at 30.71 GiB (decode, 160 of 160 requests) and 30.63 GiB
(concurrency, 48 of 48 at every level), with the launcher's 1 GiB allocator headroom. Without it the same runs grew
to 31.39 and 31.45 GiB.

## Release image against the first build, real text, greedy

| Arm | 1 request, tok/s | 4 at once, tok/s |
| --- | --- | --- |
| First build | 25.8 / 24.8 | 72.1 / 66.7 |
| Release image, `--no-drafter` | 66.6 / 66.6 | 138.6 / 138.5 |
| Release image (default drafter) | 142.7 / 142.6 | 240.7 / 241.0 |

The default-drafter row comes from a mirrored run against an earlier build of this release, which drew its drafts
greedily: 137.1 / 137.5 and 230.7 / 229.8 tok/s there with the same greedy tokens, so +3.9 % for one request and
+4.6 % for four.

The three drafter settings of the release image, greedy:

| Arm | 1 request, tok/s | 4 at once, tok/s | Tokens per check step |
| --- | --- | --- | --- |
| `--no-drafter` | 66.6 / 66.6 | 138.6 / 138.5 | 1 |
| `--drafter dspark` | 109.3 / 109.4 | 181.1 / 182.2 | 3.02 at one request, 2.88 at four |
| Default drafter | 142.7 / 142.6 | 240.7 / 241.0 | 4.03 at one request, 3.68 at four |

The `--no-drafter` and `--drafter dspark` rows come from one mirrored run (no drafter, DSpark, DSpark, no drafter).

At temperature 1.0, where the model accepts fewer draft tokens, mirrored the same way:

| Arm | 1 request, tok/s | 4 at once, tok/s | Tokens per check step |
| --- | --- | --- | --- |
| `--no-drafter` | 66.6 / 66.6 | 136.7 / 136.7 | 1 |
| `--drafter dspark` | 98.8 / 98.8 | 171.5 / 171.7 | 2.69 at one request, 2.53 at four |
| Default drafter | 137.8 / 137.7 | 231.5 / 231.5 | 3.87 at one request, 3.42 at four |

The default drafter's drafts are sampled, so more of them are accepted at temperature 1.0: the earlier build, which drew its
drafts greedily, gave 116.2 / 116.2 and 198.9 / 199.1 tok/s in the same mirror (3.34 and 3.06 tokens per check step),
so +18.5 % for one request and +16.4 % for four.

In the greedy runs the token ids of all 11 requests are the same with each drafter and without one, alone and four
at once. The launcher drafts five tokens for one request and four when requests run side by side.

## Fast mode (`--fast`) and super fast (3-bit image)

`--fast` sets 2,048-token prompt steps (default 512) and four drafts while one request runs (default five); the
weights, the arithmetic and the draft check stay those of the default. The launcher then fits 524,800
tokens per request instead of 1,048,576. Super fast, the image `inkling-2-mini-w3-rdna4-v1.2.0`, adds 3-bit experts
(all 24 layers), 8-bit attention projections and the relaxed draft check (`0.1,0.3`, see the
[guide](README.md#super-fast-3-bit-image)), with 1,048,576 tokens per request.

LocalMaxxing's inference matrix (lmx 0.1.66 with the site's settings: its prose prompt at temperature 1.0, 30 s per
cell), one fresh server per version on the same card, one run each (not mirrored). Prompt speed, one request, tok/s:

| Prompt | Default | `--fast` | Super fast |
| ---: | ---: | ---: | ---: |
| 8K | 3,940 | 5,562 | 5,715 |
| 16K | 3,550 | 5,322 | 5,320 |
| 32K | 3,531 | 4,888 | 5,294 |
| 64K | 3,524 | 4,697 | 4,697 |
| 128K | 3,089 | 4,022 | 4,081 |

Generation, total tok/s at 1 / 2 / 4 requests at once:

| Context | Default | `--fast` | Super fast |
| ---: | --- | --- | --- |
| none | 93.8 / 151.5 / 249.7 | 102.4 / 153.1 / 244.0 | 179.7 / 286.7 / 400.0 |
| 4K | 87.3 / 161.5 / 248.7 | 100.0 / 166.8 / 245.5 | 165.6 / 256.8 / 372.4 |
| 16K | 92.9 / 153.7 / 243.0 | 105.8 / 164.0 / 230.1 | 170.5 / 258.9 / 377.3 |
| 32K | 88.1 / 147.8 / 238.0 | 106.3 / 154.8 / 237.1 | 161.3 / 252.1 / 385.7 |
| 64K | 91.2 / 159.8 / 225.1 | 96.6 / 153.9 / 240.8 | 157.8 / 261.1 / 371.4 |
| 128K | 98.4 / 143.8 / 212.6 | 96.8 / 142.6 / - | 152.8 / 235.1 / 355.6 |

A single decode cell can move by about 10 % between two clean runs, because the number of accepted drafts varies;
the prompt cells move far less. Fast mode has no 4-user number at 128K: four requests
with 128K tokens of context each need more than its 524,832-token cache.

- Tokens per check step on this prose: 2.39 with the default, 2.44 with `--fast` and 3.06 with super fast (vLLM's draft
  metrics over each whole run; super fast keeps more drafts through its relaxed check). Each context fill starts with its
  own random text, so the generation cells move by a few percent from run to run through the accepted drafts; the
  prompt cells repeat within 0.3 %.
- LocalMaxxing's two short speed tests (512-token replies, one request), `code-v1` / `reasoning-v1`:
  default 165.4 / 164.4 tok/s, the mean of four clean runs (`code-v1` 155.0 to 177.6, `reasoning-v1` 154.7 to
  176.8); `--fast` 152.0 / 166.6 (one run, first token after 137 / 144 ms); super fast 194.4 / 198.2, the mean of two
  clean runs (189.3 to 199.5 and 195.0 to 201.3). The accepted drafts move these short replies by up to 15 % from
  run to run.
- The super fast runs are on LocalMaxxing, submitted as INT3+NVFP4+MXFP8: the
  [matrix](https://www.localmaxxing.com/en/inference-benchmarks/cmwy1h22z00nwpd015sxg9ohx) in the tables above and the
  speed tests [`code-v1`](https://www.localmaxxing.com/en/runs/cmwy1fmri00jupd01smx13pwq) (189.3 tok/s) and
  [`reasoning-v1`](https://www.localmaxxing.com/en/runs/cmwy1fni800jxpd011bs22xqv) (195.0 tok/s), the lower run of
  each pair.
- The `--fast` runs are on LocalMaxxing too: the
  [matrix](https://www.localmaxxing.com/en/inference-benchmarks/cmwy1p9ed0120pd0149iqw514) in the tables above and the
  speed tests [`code-v1`](https://www.localmaxxing.com/en/runs/cmwy1p9q5012qpd01b6pmx5fz) (152.0 tok/s) and
  [`reasoning-v1`](https://www.localmaxxing.com/en/runs/cmwy1pa3g012tpd016feh30o1) (166.6 tok/s).
- Ten facts hidden in a long text, temperature 1.0: super fast found all ten in a 1,038,311-token prompt (prompt
  788.7 s, 1,317 tok/s; generation 125.5 tok/s, 1,434 tokens). `--fast` at its own context, one run each: at
  temperature 1.0 (516,065 tokens, prompt 238.5 s, 2,164 tok/s) the reasoning named all ten facts, but the 4,000-token
  budget ran out before the answer started, as in the fp8 case above; greedy (516,063 tokens, prompt 241.2 s,
  2,140 tok/s) the reply gave all ten, with 1,203 tokens at 114.4 tok/s.

`vllm bench serve` with `--fast` on the v1.2.0 image, same method as the 1,024-token table above (512-token replies,
new prompts in every cell), one run per prompt length. Total tok/s and latencies:

1,024-token prompts:

| Users | Sampling | Total tok/s | First token p50 / p99 | Time per token p50 / p99 |
| ---: | --- | ---: | --- | --- |
| 1 | greedy | 148.2 | 216 ms / 219 ms | 6.4 / 7.7 ms |
| 1 | temperature 1.0 | 134.0 | 215 ms / 218 ms | 7.1 / 7.8 ms |
| 2 | greedy | 207.7 | 249 ms / 402 ms | 8.9 / 9.7 ms |
| 2 | temperature 1.0 | 205.5 | 250 ms / 415 ms | 9.1 / 10.2 ms |
| 4 | greedy | 298.1 | 276 ms / 748 ms | 12.5 / 13.9 ms |
| 4 | temperature 1.0 | 310.5 | 337 ms / 747 ms | 11.8 / 13.8 ms |
| 8 (4 run, 4 wait) | greedy | 307.8 | 6,700 ms / 8,028 ms | 12.3 / 14.9 ms |
| 8 (4 run, 4 wait) | temperature 1.0 | 301.7 | 6,987 ms / 7,970 ms | 12.7 / 15.1 ms |

8,192-token prompts:

| Users | Sampling | Total tok/s | First token p50 / p99 | Time per token p50 / p99 |
| ---: | --- | ---: | --- | --- |
| 1 | greedy | 99.7 | 1,505 ms / 1,515 ms | 7.4 / 8.0 ms |
| 1 | temperature 1.0 | 92.6 | 1,499 ms / 1,504 ms | 8.0 / 8.8 ms |
| 2 | greedy | 132.6 | 1,562 ms / 2,881 ms | 12.1 / 14.8 ms |
| 2 | temperature 1.0 | 129.7 | 1,568 ms / 2,865 ms | 12.0 / 13.2 ms |
| 4 | greedy | 167.4 | 1,595 ms / 5,658 ms | 19.9 / 22.5 ms |
| 4 | temperature 1.0 | 165.2 | 1,698 ms / 5,667 ms | 18.8 / 23.7 ms |
| 8 (4 run, 4 wait) | greedy | 169.3 | 13.7 s / 17.8 s | 20.3 / 23.6 ms |
| 8 (4 run, 4 wait) | temperature 1.0 | 170.6 | 13.3 s / 17.6 s | 20.0 / 24.0 ms |

32,768-token prompts:

| Users | Sampling | Total tok/s | First token p50 / p99 | Time per token p50 / p99 |
| ---: | --- | ---: | --- | --- |
| 1 | greedy | 50.2 | 6,308 ms / 6,624 ms | 7.3 / 9.6 ms |
| 1 | temperature 1.0 | 48.2 | 6,374 ms / 6,405 ms | 8.5 / 8.5 ms |
| 2 | greedy | 58.4 | 9,030 ms / 12.5 s | 16.7 / 21.6 ms |
| 2 | temperature 1.0 | 57.8 | 9,619 ms / 12.6 s | 15.5 / 22.4 ms |
| 4 | greedy | 65.7 | 10.9 s / 25.6 s | 38.0 / 45.6 ms |
| 4 | temperature 1.0 | 64.5 | 12.6 s / 24.8 s | 41.2 / 49.9 ms |
| 8 (4 run, 4 wait) | greedy | 66.9 | 36.7 s / 55.0 s | 45.9 / 52.9 ms |
| 8 (4 run, 4 wait) | temperature 1.0 | 66.3 | 37.2 s / 55.4 s | 42.7 / 48.8 ms |

The default on the same image, one run, 1,024-token prompts: 151.8 / 129.8 tok/s (greedy / temperature 1.0) with one
request, 287.7 / 296.2 with four; 8,192-token prompts: 90.6 / 86.5 and 147.5 / 145.3. Super fast
on the 3-bit image, one run per prompt length, total tok/s and latencies.

1,024-token prompts:

| Users | Sampling | Total tok/s | First token p50 / p99 | Time per token p50 / p99 |
| ---: | --- | ---: | --- | --- |
| 1 | greedy | 187.4 | 196 ms / 199 ms | 5.1 / 5.3 ms |
| 1 | temperature 1.0 | 201.8 | 190 ms / 199 ms | 4.6 / 5.0 ms |
| 2 | greedy | 272.8 | 224 ms / 368 ms | 6.7 / 7.6 ms |
| 2 | temperature 1.0 | 305.4 | 223 ms / 362 ms | 6.0 / 6.7 ms |
| 4 | greedy | 401.0 | 248 ms / 718 ms | 9.1 / 10.9 ms |
| 4 | temperature 1.0 | 422.3 | 246 ms / 712 ms | 8.6 / 10.2 ms |
| 8 (4 run, 4 wait) | greedy | 402.5 | 5,209 ms / 6,094 ms | 9.3 / 11.3 ms |
| 8 (4 run, 4 wait) | temperature 1.0 | 433.1 | 4,882 ms / 5,501 ms | 8.6 / 10.1 ms |

8,192-token prompts:

| Users | Sampling | Total tok/s | First token p50 / p99 | Time per token p50 / p99 |
| ---: | --- | ---: | --- | --- |
| 1 | greedy | 118.9 | 1,440 ms / 1,449 ms | 5.4 / 6.3 ms |
| 1 | temperature 1.0 | 128.6 | 1,443 ms / 1,446 ms | 5.1 / 5.4 ms |
| 2 | greedy | 160.7 | 1,604 ms / 2,803 ms | 9.1 / 11.9 ms |
| 2 | temperature 1.0 | 176.4 | 1,612 ms / 2,854 ms | 8.1 / 9.0 ms |
| 4 | greedy | 199.0 | 1,761 ms / 5,472 ms | 16.6 / 19.0 ms |
| 4 | temperature 1.0 | 210.3 | 1,518 ms / 5,467 ms | 15.4 / 16.9 ms |
| 8 (4 run, 4 wait) | greedy | 197.4 | 11.9 s / 15.6 s | 16.5 / 23.1 ms |
| 8 (4 run, 4 wait) | temperature 1.0 | 211.7 | 11.2 s / 14.9 s | 15.9 / 18.9 ms |

32,768-token prompts:

| Users | Sampling | Total tok/s | First token p50 / p99 | Time per token p50 / p99 |
| ---: | --- | ---: | --- | --- |
| 1 | greedy | 59.1 | 6,086 ms / 6,134 ms | 5.0 / 5.8 ms |
| 1 | temperature 1.0 | 59.1 | 6,168 ms / 6,178 ms | 4.8 / 5.5 ms |
| 2 | greedy | 64.7 | 7,669 ms / 12.0 s | 12.8 / 24.8 ms |
| 2 | temperature 1.0 | 66.4 | 9,322 ms / 12.2 s | 11.9 / 17.3 ms |
| 4 | greedy | 71.0 | 8,330 ms / 24.0 s | 39.1 / 44.3 ms |
| 4 | temperature 1.0 | 73.0 | 10.8 s / 23.8 s | 30.5 / 44.9 ms |
| 8 (4 run, 4 wait) | greedy | 70.9 | 35.0 s / 52.5 s | 39.6 / 51.9 ms |
| 8 (4 run, 4 wait) | temperature 1.0 | 73.1 | 33.9 s / 52.1 s | 41.5 / 44.6 ms |

`--fast`, output against the default:

- Greedy: the token ids of the 11 check requests are the same as with the defaults, alone and four at once. A prompt
  longer than 512 tokens is read in larger pieces, which changes the order of some sums in attention, so a greedy
  reply can part from the default's after some tokens: in our check of 10 prompts from 2,063 to 32,783 tokens, 256 greedy tokens each, none parted.
- Temperature 1.0: distribution test against serving without a drafter (5-token replies, 3 prompts, 2,500 seeds per
  prompt, the token frequencies at positions 2 to 5, 12 cells): 0 of 12 cells differ, total variation mean 0.045 and
  max 0.079, the size of the test's own noise. The defaults drew the same samples on the same image.

Super fast, output against the default:

- Greedy token ids against the image's own exact path for the same 3-bit weights: equal on all 11 check requests, alone and four
  at once.
- 3-bit experts against the checkpoint's own experts (our quality study: teacher-forced, the 3-bit weights decoded
  from the published files, 64 prompts from short chat, code, tool and image prompts to 512K-token documents; floor:
  the reference run again with only the order of the attention sums changed). The 3-bit experts pick the reference's
  top token 1.0 to 3.2 points less often than the floor does up to 128K tokens, 1.7 points less at 256K and 2.1 at
  512K. In the 2K to 512K documents they give every token of all 76 planted codes the highest probability, as the
  reference does. Over the six groups up to 128K: 95.28 % against 97.18 %, 0.0189 KL per token above the floor.

  | Prompts | Count | Scored tokens | Same top token, 3-bit | Same top token, reference run again | Added KL per token (95 % interval) |
  |---|---:|---:|---:|---:|---|
  | Short chat, code and tool prompts | 21 | 2,572 | 94.87 % | 98.06 % | 0.0235 (0.0188 to 0.0283) |
  | Short prompts with an image | 3 | 385 | 97.40 % | 98.38 % | 0.0123 (0.0074 to 0.0175) |
  | 2K tokens | 12 | 5,003 | 93.34 % | 95.91 % | 0.0271 (0.0226 to 0.0319) |
  | 8K tokens | 7 | 4,043 | 95.45 % | 96.94 % | 0.0106 (0.0081 to 0.0137) |
  | 32K tokens | 6 | 3,623 | 96.69 % | 97.90 % | 0.0171 (0.0124 to 0.0230) |
  | 128K tokens | 5 | 2,085 | 93.91 % | 95.88 % | 0.0228 (0.0173 to 0.0285) |
  | 256K tokens | 5 | 2,085 | 94.24 % | 95.94 % | 0.0137 (0.0098 to 0.0175) |
  | 512K tokens | 5 | 2,085 | 95.01 % | 97.09 % | 0.0167 (0.0130 to 0.0207) |

  Added KL is the KL divergence from the reference minus that of the floor, in nats per token. The intervals cover
  token noise within a row, not the choice of prompts; the 256K and 512K rows rest on five documents each.
- Task set, 35 tasks: greedy 34 of 35, as with the default. Temperature 1.0, seeds 1 to 3: 35, 34 and 33 of 35
  (102 of 105); the default 32, 32 and 32 (96), `--fast` 32, 33 and 34 (99). Three seeds can move such a total by
  about 5 (the default's arithmetic scored 99 on the v1.0.0 image), so the totals don't rank the versions; the
  next-token numbers above do.
- The relaxed draft check alone, measured with the 4-bit experts: in the distribution test above 10 of 12 cells
  differ (mean 0.230, max 0.430), and 42 % of the sampled tokens were the token that serving without a drafter picks
  most often, against 29 % with the standard check. The 3-bit image was not run through this test.

Memory with BetterBench decode and concurrency (temperature 0.7, top-p 0.95, top-k 20): `--fast` peaked at 29.38 GiB (decode,
160 of 160 requests) and 29.47 GiB (concurrency, 48 of 48 at every level); super fast at 29.33 and 29.42 GiB, with
the same counts.

## 16 GB cards (an R9700 held to 16 GB)

Measured on 28 November 2026 with the image `inkling-2-mini-rdna4-v1.3.0` on one R9700 at a 300 W power cap,
PCIe 4.0 x16. A second process holds VRAM on the card, and the launcher planned from the free VRAM it measured, as
on a real 16 GB card: 15.6 GiB free, the 4-bit cache, 9.0 GiB of
the model's 14.6 GiB of experts on the card and the rest in pinned system memory. One request at a time, drafter on,
a fresh server per column.

| | 65,536 tokens (default) | `--max-model-len 32768` |
| --- | ---: | ---: |
| Generation, real text, greedy, tok/s | 83.3 | 86.2 |
| Generation, real text, temperature 1.0, tok/s | 80.4 | 83.1 |
| First token after a 4,285-token prompt | 3.3 s | 3.1 s |
| First token after a 17,225-token prompt | 12.4 s | 11.7 s |
| First token after a 32,120-token prompt | 23.6 s | 22.6 s |

With every expert on the card (the same settings on the full R9700) the 32,120-token prompt gets its first token
after 8.1 s. The time goes to the PCIe link: on our real text the server copied about 0.3 GB of experts per
generation step, and about 4.1 GB per 512-token step of a long prompt, at 27 to 28 GB/s.

Output: greedy, the card held to 16 GB gave the same tokens as the full card (every expert on the card) on the 11
check requests, sent alone and four at once (the server runs them one after the other), and the same replies to the
4,285-, 17,225- and 32,120-token prompts, at both context lengths. A soak of 32 sampled requests at the
default (temperature 0.7, top-p 0.95, top-k 20; 62,967 tokens in 662 s) ran without a memory fault.

System memory: the server pins 15.45 GiB (expert copies and the input embedding) and used 2.9 GiB more at
most. On the build of 27 November, with the launcher's plan for a 32 GB host (one expert layer kept whole on the
card, 14.92 GiB of copies) and the container's memory capped at 12 GiB, the greedy tokens were the same.

### The bench tools on 16 GB

The same card held to 16 GB with the default settings, 29 November 2026, two fresh servers per tool. LocalMaxxing uses
the model's default sampling; BetterBench uses its standard profile (temperature 0.7, top-p 0.95, top-k 20).

| | tok/s |
| --- | ---: |
| LocalMaxxing, one user, generation at 0 / 4K / 16K / 32K tokens of context | 79.6 / 80.2 / 82.0 / 82.0 |
| LocalMaxxing, prompt speed at 4K / 8K / 16K / 32K tokens | 1,172 / 1,223 / 1,229 / 1,272 |
| BetterBench decode | 108.1 |
| BetterBench at 1 / 2 / 4 / 8 requests, total | 98.9 / 98.1 / 97.9 / 97.0 |

The table gives the mean of two runs. LocalMaxxing's generation cells move by up to 10 % between clean runs,
because the drafter accepts more or fewer tokens on the sampled text. The 16 GB start serves one request at a time,
so more requests wait in vLLM's queue: BetterBench's total stays near 98 tok/s from 1 to 8 requests.

## v1.3.0 against v1.2.0 on a 32 GB card

Mirrored runs with fresh servers (v1.2.0, v1.3.0, v1.3.0, v1.2.0) on one R9700, 29 November 2026, each image with its
own defaults: v1.2.0 reads prompts in 512-token steps, v1.3.0 in 2,048-token steps with the draft policy and prompt
lookup. The `--fp8-prefill` and `--fast --fp8-prefill` arms ran twice each on v1.3.0 after the mirrored arms. The
tables give the mean of the two runs of each arm.

LocalMaxxing matrix, total generation tok/s (prose prompt, temperature 1.0):

| Users | Context | v1.2.0 | v1.3.0 | Change |
| ---: | --- | ---: | ---: | ---: |
| 1 | no context | 93.8 | 100.0 | +6.6 % |
| 1 | 4K | 102.3 | 98.8 | -3.4 % |
| 1 | 16K | 102.5 | 103.6 | +1.1 % |
| 1 | 32K | 95.9 | 105.8 | +10.3 % |
| 1 | 64K | 103.5 | 97.4 | -5.9 % |
| 1 | 128K | 97.3 | 97.9 | +0.6 % |
| 2 | no context | 151.6 | 151.3 | -0.2 % |
| 2 | 4K | 155.8 | 149.6 | -4.0 % |
| 2 | 16K | 153.9 | 156.0 | +1.4 % |
| 2 | 32K | 162.4 | 150.6 | -7.3 % |
| 2 | 64K | 145.8 | 156.5 | +7.4 % |
| 2 | 128K | 147.3 | 150.8 | +2.4 % |
| 4 | no context | 249.6 | 250.1 | +0.2 % |
| 4 | 4K | 243.5 | 245.5 | +0.8 % |
| 4 | 16K | 243.4 | 243.6 | +0.1 % |
| 4 | 32K | 244.0 | 233.0 | -4.5 % |
| 4 | 64K | 208.9 | 239.1 | +14.4 % |
| 4 | 128K | 222.6 | 224.6 | +0.9 % |

LocalMaxxing prefill cells, tok/s (its client counts first-token time in steps of about 0.5 s, so the 4K and 16K
cells move in steps):

| Prompt tokens | v1.2.0 | v1.3.0 | `--fast --fp8-prefill` |
| ---: | ---: | ---: | ---: |
| 4K | 2,720 | 4,088 | 8,199 |
| 8K | 3,924 | 6,208 | 9,206 |
| 16K | 3,548 | 5,324 | 7,982 |
| 32K | 3,737 | 5,776 | 7,943 |
| 64K | 3,474 | 5,066 | 7,252 |
| 128K | 3,086 | 4,366 | 5,891 |

`vllm bench serve` (512 new tokens, new prompts in every cell), total output tok/s greedy / temperature 1.0, and the
mean first token with greedy decoding:

| Prompt tokens | Requests | v1.2.0 | v1.3.0 | First token v1.2.0 / v1.3.0, s |
| ---: | --- | --- | --- | --- |
| 1,024 | 1 | 151.9 / 129.8 | 161.3 / 144.7 | 0.30 / 0.20 |
| 1,024 | 2 | 202.0 / 200.5 | 209.1 / 207.4 | 0.41 / 0.26 |
| 1,024 | 4 | 287.3 / 298.4 | 299.8 / 309.5 | 0.53 / 0.33 |
| 1,024 | 8 sent (4 run) | 295.1 / 293.5 | 309.4 / 305.7 | 6.39 / 5.93 |
| 8,192 | 1 | 90.6 / 86.9 | 105.5 / 99.0 | 2.10 / 1.33 |
| 8,192 | 2 | 118.3 / 115.7 | 138.6 / 136.4 | 2.42 / 1.58 |
| 8,192 | 4 | 147.6 / 145.7 | 176.9 / 174.2 | 3.49 / 1.98 |
| 8,192 | 8 sent (4 run) | 150.3 / 150.2 | 179.4 / 178.3 | 15.09 / 11.90 |
| 32,768 | 1 | 43.2 / 40.3 | 58.3 / 54.8 | 8.63 / 5.66 |
| 32,768 | 2 | 48.8 / 46.6 | 63.9 / 63.7 | 12.17 / 8.20 |
| 32,768 | 4 | 53.0 / 52.7 | 73.4 / 71.1 | 19.09 / 11.34 |
| 32,768 | 8 sent (4 run) | 54.5 / 52.4 | 74.0 / 73.0 | 46.42 / 31.57 |

BetterBench 0.6.0, standard profile: decode tok/s per category (one request) and total tok/s at 1 to 8 requests:

| Test | v1.2.0 | v1.3.0 | Change |
| --- | ---: | ---: | ---: |
| decode, chat | 125.6 | 126.1 | +0.3 % |
| decode, code | 158.1 | 166.9 | +5.6 % |
| decode, file_edit | 171.8 | 180.1 | +4.9 % |
| decode, json | 177.2 | 193.3 | +9.1 % |
| decode, math | 184.5 | 188.5 | +2.1 % |
| decode, prose | 128.5 | 125.3 | -2.6 % |
| decode, reasoning | 135.4 | 135.5 | +0.1 % |
| decode, summarization | 167.0 | 176.5 | +5.7 % |
| 1 at once | 141.7 | 145.7 | +2.9 % |
| 2 at once | 208.2 | 207.7 | -0.2 % |
| 4 at once | 299.7 | 300.6 | +0.3 % |
| 8 at once | 301.3 | 301.9 | +0.2 % |

Single categories depend on which texts the sampling draws, and no greedy check ran, so the mean over the 8 categories
is the figure to compare.

## v1.4.0 against v1.3.0

v1.4.0 runs the same native libraries as v1.3.0 (byte for byte, every kernel's registers, spills and occupancy
unchanged); its changes are in the launcher, the plugin's Python code and two vLLM backports.

32 GB card, default start, mirrored runs with fresh servers (v1.3.0, v1.4.0, v1.4.0, v1.3.0) on one R9700, 2 December
2026; LocalMaxxing 0.1.66 run locally (not submitted), BetterBench 0.6.0. Context 1,048,576 in every run.

| | v1.3.0 | v1.4.0 | v1.4.0 | v1.3.0 |
| --- | ---: | ---: | ---: | ---: |
| LocalMaxxing generation, mean of 6 contexts (0 to 128K), 1 / 2 / 4 users, tok/s | 104.4 / 160.9 / 240.7 | 104.7 / 160.1 / 242.3 | 105.8 / 154.5 / 246.8 | 103.2 / 161.6 / 244.9 |
| LocalMaxxing prefill 4K / 8K / 32K / 128K, tok/s | 4,095 / 6,226 / 5,772 / 4,444 | 4,097 / 6,240 / 5,776 / 4,444 | 4,100 / 6,236 / 5,776 / 4,444 | 4,091 / 6,214 / 5,775 / 4,445 |
| BetterBench decode, tok/s (first token, median) | 163.3 (110 ms) | 163.3 (110 ms) | 163.3 (110 ms) | 163.3 (110 ms) |
| BetterBench concurrency 1 / 2 / 4 / 8, tok/s | 150.6 / 214.9 / 308.6 / 310.1 | 150.6 / 214.9 / 308.5 / 309.6 | 150.6 / 214.9 / 308.6 / 309.4 | 150.6 / 215.0 / 307.6 / 308.6 |

Prefill and BetterBench agree within 0.3 %. LocalMaxxing's generation cells use the model's default sampling, so the
number of accepted draft tokens changes from cell to cell (2.1 to 2.8 per step); the second v1.4.0 run at two users
drew fewer (2.13 to 2.33 in three of its six cells) and came out 4 % lower. No request failed.

16 GB plan, R9700 held to 15.9 GiB, mirrored (v1.3.0, v1.4.0, v1.4.0, v1.3.0), one request, 1 December 2026 (the
v1.4.0 launcher and cache code on the v1.3.0 image):

| | v1.3.0 | v1.4.0 |
| --- | ---: | ---: |
| Prompt step, tokens | 512 | 1,280 |
| Generation, greedy / default sampling, tok/s | 109.3 / 99.4 | 109.6 / 99.8 |
| First token after a 32,783-token prompt | 24.2 s | 13.2 s |
| Generation after that prompt, tok/s | 95.8 | 96.1 |
| Free VRAM at the peak, GiB | 0.90 | 0.92 |

A 16 GB start with `--extend-cache disk` keeps v1.3.0's plan; mirrored against v1.3.0 on 2 December it gave
111.5 / 111.7 / 111.7 / 109.3 tok/s greedy, 101.6 / 101.0 / 101.8 / 101.6 at default sampling and 25.5 s to the first
token after the 32K prompt in all four runs.

v1.4.1 changes that start: with `--extend-cache disk` the 16 GB plan is the same as without it. Mirrored with fresh
servers (v1.4.0, v1.4.1, v1.4.1, v1.4.0) on the R9700 held to 15.9 GiB, one request, 2 December 2026 (the v1.4.1
launcher and cache code on the v1.4.0 image; the release image has the same three files):

| `--extend-cache disk` on the 16 GB plan | v1.4.0 | v1.4.1 |
| --- | ---: | ---: |
| Prompt step, tokens | 512 | 1,280 |
| Generation, greedy, tok/s | 111.8 and 111.8 | 111.9 and 111.9 |
| Generation, default sampling, tok/s | 101.9 and 101.9 | 102.0 and 102.0 |
| First token after a 32,783-token prompt | 25.76 s and 25.75 s | 13.71 s and 13.70 s |
| Restore after a restart, tokens reused of 31,755 | 31,744 | 31,744 |
| Free VRAM at the peak, GiB | 0.91 | 0.89 |

v1.4.1 runs the same native libraries as v1.4.0 and v1.3.0, byte for byte; its three changed files are Python. On a
32 GB card its default tokens equal v1.4.0's (21 prompts greedy at one and four requests, and at 1K and 32K tokens,
on both images).

`--int8-attention` on top of `--fast --fp8-prefill`, 32 GB card, mirrored (without, with, with, without), fresh
servers, 2 December 2026, default drafter:

| | without | with | change |
| --- | ---: | ---: | ---: |
| Context the server sets | 762,304 / 762,496 | 928,640 / 928,640 | +22 % |
| Prefill 8K / 16K / 32K / 64K, tok/s (mean of two) | 9,322 / 9,267 / 8,632 / 7,577 | 8,199 / 8,135 / 7,637 / 6,783 | -12.0 / -12.2 / -11.5 / -10.5 % |
| Generation, 11 requests, greedy, tok/s | 154.5 / 154.3 | 161.9 / 161.9 | +4.8 % |
| The same at temperature 1.0 (3 seeds), tok/s | 151.7 / 151.3 | 159.3 / 159.3 | +5.1 % |
| LocalMaxxing generation with no context, 1 user, tok/s | 113.0 / 112.9 | 112.8 / 112.8 | 0 % |

The first "without" run's LocalMaxxing generation cell ran while another job used the second card and gave 97.3;
the table uses a rerun of that arm. `--int8-attention` changes the output a little; it is off by default.

## Quality

With the default and `--fast` the weights are the publisher's and run in the arithmetic they were trained in, so
the quality checks in this section look for port faults, not for quantization loss. Super fast's checks are in the
section above.

- Greedy replies of the served model match the PyTorch reference's token ids on four fixture prompts for the first
  47, 50, 13 and 78 tokens (the full fixture length for the first and last). The image prompt matches for 97
  tokens.
- Task set, 35 tasks, greedy, defaults, through the launcher: **34 of 35**. Arithmetic 10 of 10, code output 10 of
  10, tool calls 9 of 10, needle in a long text 5 of 5 (two at 31,000 tokens, answered in 10.2 and 12.2 s; three at
  130,000 tokens, 45.2 to 46.1 s). The miss is a translation request that the model answers directly and correctly
  without calling the offered tool.
- Ten facts hidden in a 522,196-token text, greedy, defaults (v1.0.0): all ten found. At 260,062 tokens on v1.2.0:
  9 of 10 in the reasoning without an answer, greedy (a loop) and at temperature 1.0. At 1,038,311 tokens on v1.2.0: greedy 8 of 10 in the reasoning without an answer, 9 of 10 at temperature 1.0; on a second text greedy gave all ten.
- The 4-bit cache against a bf16 reference (our quality study, 2K to 512K-token documents): about 0.005 next-token
  KL, of which 0.001 comes from the 4-bit values; no loss of top-1 agreement or of a needle. fp8 showed no change.
- 8-bit output head (the default): next-token KL against the bf16 head 0.00045 on the check set.
- `--int8-attention` (off by default): KL about 0.003 against the default. Greedy, mirrored against the default on the
  build of 25 November (bf16 cache, the draft head in the model's checkpoint), not measured with the default drafter:

  | Arm | 1 request, tok/s | 4 at once, tok/s |
  | --- | --- | --- |
  | Default, drafter on | 111.9 / 111.7 | 187.1 / 186.8 |
  | `--int8-attention`, drafter on | 115.6 / 115.3 | 194.6 / 193.6 |
  | Default, `--no-drafter` | 68.4 / 68.3 | 134.1 / 134.0 |
  | `--int8-attention`, `--no-drafter` | 78.2 / 78.3 | 151.5 / 151.3 |

  The context gets smaller with it: 235,600 tokens with the drafter (254,224 without the option) and 309,120
  without the drafter (330,736). Prompt speed stays within 1.3 % at 4,285 to 143,840 tokens, and the drafter reply is
  the same text as the plain reply at those lengths. It is not run through the task set and not measured at
  temperature 1.0.

## Limits of these numbers

- Every run used the same host and a 300 W power cap. A card at a higher cap or a faster host gives other numbers.
- The real-text set is 11 requests. It shows the size of an effect; it is too small for a second decimal.
- The long-prompt and fact-check tables are one run per cell.
- On very long prompts greedy decoding can fall into a repeating loop (two of our three long greedy checks on v1.2.0,
  at 260,062 and 1,038,312 tokens; v1.0.0 repeats the same way), and at temperature 1.0 the reasoning can run past
  4,000 tokens before the answer. Use the model's default sampling and give long answers a `max_tokens` above 4,000.
- Four requests at once is the most we ran.
- The 16 GB numbers come from an R9700 held to 16 GB by a second process, not from an RX 9070 XT or RX 9070, and
  only on PCIe 4.0 x16. A card with less VRAM free at start keeps fewer experts on the card and is slower.
- The quality checks of the default are greedy. Sampled requests are checked for running and for plausible replies,
  and through the distribution test.
- Super fast's task set is three seeds at temperature 1.0; a gap of a few tasks is within what sampling can move.
