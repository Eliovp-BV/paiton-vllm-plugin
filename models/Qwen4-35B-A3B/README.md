# Qwen4-35B-A3B on one R9700

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one AMD Radeon AI PRO R9700 (32 GB), served by vLLM
0.29 on ROCm 10 with the Paiton plugin and our own HIP kernels. It is regular vLLM with a plugin, not a custom engine.
There are two weight sets in one container image, and our drafter Paiton-Q4-35B-Draft is on by default. Image input is
opt-in with `--vision`. Prefix caching is opt-in with `--prefix-cache`: a prompt that starts like a recent one reuses the cached part. With the opt-in `--fast-prefill` the server reads prompts of about 6,000 to 24,000 tokens at
more than 13,000 tokens per second on both weight sets, at the cost of a smaller KV cache ([Fast
prefill](#fast-prefill-opt-in-lossy)).

| Weight set | Decode, 1 request, weighted | Total, 4 / 8 requests at once | Prefill with `--fast-prefill`, 8K / 32K depth (5,906 / 23,560 tokens) | Closeness to the 16-bit model | Download |
|---|---|---|---|---|---|
| 3-bit (default) | 346.3 tok/s | 561.0 / 713.8 tok/s | 13,275 / 13,285 tok/s | KL 0.059 | 41.2 GB |
| 4-bit | 330.3 tok/s | 492.0 / 650.3 tok/s | 13,111 / 13,106 tok/s | KL 0.035 | 44.6 GB |

The fastest start, from a checkout of this repository:

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh
```

The first start downloads the 3-bit weights (41.2 GB) into `~/paiton-models/qwen4-35b` and checks every file
against its checksum. Later starts reuse them. Before it takes requests the server answers a short set of
start-up requests (1 to 8 at once), so the first real requests run at full speed; it is ready when it prints
`Paiton Qwen4-35B-A3B: ready on port 8000`, and `docker ps` then shows the container as healthy.

[Which flags](#which-flags) · [Which command](#which-command-do-i-run) · [Requirements](#requirements) · [Use the server](#use-the-server) ·
[Speed](#speed) · [Context](#context-and-kv-cache) · [Prefix caching](#prefix-caching) · [Image input](#image-input) · [Accuracy](#accuracy) ·
[Fast prefill](#fast-prefill-opt-in-lossy) · [Options](#options) ·
[Known issues](#known-issues) · [Upcoming](#upcoming) · [Files](#files)

## Which flags?

Every flag is off by default; add it to the start command. Values are 3-bit / 4-bit. Prompt reading is the
BetterBench prefill sweep at its 8K, 16K and 32K depths (prompts of 5,906 to 23,560 tokens), lowest to highest.

| Flags | Prompt reading, 6K-24K tokens (tok/s) | KV cache (tokens) | Host RAM | Output | Pick this for |
|---|---|---|---|---|---|
| none | 10,536-10,742 / 10,281-10,499 | 811,634 / 582,656 | 32 GB (about 25 GiB in use)¹ | the same tokens as r2.1 for one request | chat, code and tools |
| `--fast-prefill` | 13,273-13,285 / 13,106-13,111 | 645,636 / 421,840 | 32 GB (about 25 GiB in use) | lossy: replies differ slightly (KL to the 16-bit model 0.0617 / 0.0385 instead of 0.0593 / 0.0349) | new long prompts: documents, code bases |
| `--prefix-cache` | not measured | 757,865 / 515,831 | not measured | a reply after a cache hit is the same as for the prompt sent new; it can differ from a server without the flag in the last bits | repeated prefixes: agent loops, long chats |
| `--prefix-cache --fast-prefill` | 12,470-12,616 / 12,244-12,426 | 756,021 / 515,831 | not measured | lossy, as `--fast-prefill` (KL not measured) | prompts that come back; faster than `--prefix-cache` alone² |
| `--vision` | not measured | 701,294 / 476,160 | 32 GB (about 27 GiB in use)¹ | adds image input, up to 8 images per request | images in the prompt |
| `--low-ram` | not measured | 811,634 / 582,656 | 16 GB (about 5 GiB in use)³ | the same tokens as without it; decode 5 to 8 % slower⁴ | 16 to 24 GB of host RAM |
| `--low-ram --fast-prefill` | not measured | 645,636 / 420,836 | 16 GB (about 5 GiB in use)³ | lossy, as `--fast-prefill`; decode speed not measured | 16 to 24 GB of host RAM and long prompts |

¹ Measured on the r2.1 image. This image with `--fast-prefill` used 25.0 GiB (3-bit) and 25.2 GiB (4-bit) at most
in a container limited to 32 GB.

² On the 3-bit set, `--prefix-cache --fast-prefill` read a new 43,437-token prompt in 3.74 s against 4.40 s with `--prefix-cache` alone (15 % faster), and a cache hit in 0.55 s against 0.60 s (one run each); the KV cache is about the same (756,021 against 757,865 tokens). On the 4-bit set, three new prompts of 43,307 to 43,437 tokens took 3.74 s with both flags against 4.42 s with `--prefix-cache` alone (median of 3, 15 % faster); the KV cache is the same (515,831 tokens). With both flags the server keeps the 2,048-token chunks of `--prefix-cache`; the 8-bit
paths stay on.

³ The server's own memory; the Linux page cache fills the rest of a 16 GB container with table rows. In a container
limited to 16 GB a start with `--low-ram` was ready in 174 to 176 s. The first start with the flag writes the
19.7 GiB table to the cache folder once, so it needs about 30 GiB of free disk; later starts reuse it.

⁴ Measured before this release on the 3-bit set (the r2.1 image with this flag added): the same tokens and
log-probabilities as without the flag, decode 5 to 8 % slower at 1 and 8 requests. Not measured on this image.


## Which command do I run?

Every command starts with `bash models/Qwen4-35B-A3B/run-qwen4-35b.sh`.

| I want ... | Add | What I get |
|---|---|---|
| The fastest chat and code | nothing | 3-bit, drafter on, 499,712-token window, up to 8 requests |
| Long prompts that come back (agents, a document asked about again) | `--prefix-cache` | a prompt that starts like a recent one reuses the cached part; a smaller KV cache (6.6 % on the 3-bit set, 11.5 % on the 4-bit set) ([Prefix caching](#prefix-caching)) |
| The most accurate answers | `--weights 4bit` | 4-bit, drafter on, 262,144-token window |
| Thinking on by default | `--thinking on` | the model's own thinking default for requests that do not set it |
| Fewer refusals | `--weights 3bit-lowrefusal` or `--weights 4bit-lowrefusal` | the same model with most refusals removed ([Low-refusal weights](#low-refusal-weights)) |
| The fastest prompt processing (13K+ tok/s), output slightly different | `--fast-prefill` | 3-bit: 13,275 tok/s at the 8K depth (5,906 tokens), 4-bit: 13,111; the KV cache shrinks to 645,636 tokens (from 811,634) on the 3-bit set and to 421,840 (from 582,656) on the 4-bit set ([Fast prefill](#fast-prefill-opt-in-lossy)) |
| Images in the prompt | `--vision` | image input, up to 8 images per request ([Image input](#image-input)) |
| The second R9700 in the machine | `--gpu 1` | the same server on the next card (cards are counted by PCI address) |

Add `--dry-run` to any command to print the docker command without starting anything. To see the settings and
the vLLM command the image would run, pass the options to the image itself:
`docker run --rm ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261209-r2.2 --dry-run --weights 4bit`
(it needs no GPU).

## Requirements

- One AMD Radeon AI PRO R9700 (32 GB). We measured at the card's 300 W limit on a PCIe 4.0 x16 slot.
- Linux with Docker and the amdgpu driver (tested with Linux 6.17 and amdgpu 7.1.3).
- Host RAM: 32 GB. While it runs, the server keeps about 25 GiB in host RAM: 21 GiB of pinned tables (the n-gram
  table and the token embedding) and about 3.5 GiB for its processes; `--vision` adds about 1.5 GiB. Both weight sets
  started and served (8 requests, then a 198K-token prompt) in a container limited to 32 GiB (`docker run --memory
  32g`). With a limit of 24 GiB or 16 GiB the server stops while it loads. We set these limits on a larger host and
  have not run a 32 GB machine, so check that about 25 GiB is free (27 GiB with `--vision`) before you start.
  With `--low-ram` the n-gram table stays in a file in the cache folder and the server needs about 5 GiB of host RAM
  (tested on both weight sets in a container limited to 16 GB); the first start writes the 19.7 GiB table there, and decode is 5 to 8 % slower.
- Disk: about 41 GB (3-bit) or 45 GB (4-bit) for weights, about 42 GB for the image, and about 0.3 GB per weight set
  for compile caches in the cache folder.

## Use the server

The API is OpenAI-compatible; the model name is `qwen4`.

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "Write a binary search in Python."}],
  "max_tokens": 512
}'
```

Thinking is off unless a request asks for it. To turn it on for one request, add
`"chat_template_kwargs": {"enable_thinking": true}`. Tool calls use the OpenAI `tools` field; the server parses the
model's tool calls (`--enable-auto-tool-choice`, `qwen4` parser). Add `--api-key KEY` to require a key.

Images work after a start with `--vision` ([Image input](#image-input)). Video input is not part of this release.

## Speed

One R9700 at 300 W on a PCIe 4.0 x16 slot, a fresh server per run, thinking off (the server default). Raw results:
[BENCHMARKS.md](BENCHMARKS.md).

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

### Other timings

| | 3-bit | 4-bit |
|---|---|---|
| Time to first token with one 1920x1080 image, 1 request, `--vision` (measured on r2.1) | 0.41 s | 0.42 s |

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

### What changed since r2.1

- New opt-in flag `--fast-prefill` ([Fast prefill](#fast-prefill-opt-in-lossy)): prompts in chunks of 8,192 tokens
  instead of 2,048 and more of the prompt pass in 8 bits. 3-bit: 13,275 tok/s at the 8K depth (5,906 tokens) and 13,285
  at 32K (23,560 tokens); 4-bit: 13,111 and 13,106. The KV cache is smaller with it.
- Decode: the output head first checks a 4-bit copy of itself and computes in full only the rows that can come out on
  top; the drafter drops the rest of a draft once its confidence falls below 0.2, and the experts skip the rows of
  dropped drafts; the drafter's small kernel launches are folded together, and the shared expert runs inside the MoE
  launch. For a single request the tokens are the same as r2.1's. With several requests at once, outputs on near-tie
  prompts can differ between runs, as they already do between r2.1 runs.
- Prefill: the PLE short convolution runs on our own kernel, also in steps that mix prefill and decode rows. Prompt
  chunks in the middle of a prompt no longer run the output head, the sampler or the drafter, since their token is
  thrown away. The attention kernel for prompt rows uses less shared memory and fewer registers per wave. On the host,
  the server stages the prompt ids without Python lists and splits long prompt texts (6,000 characters and more) into
  pieces it tokenizes in parallel, with the same token ids as before.
- A long prompt that arrives while other requests decode gets its first token sooner: the prompt rows of those mixed
  steps now take our GDN prefill kernel instead of the generic path.
- More KV cache: after the trunk weights are repacked for our kernels, the loaded copies are freed (1.57 GiB). The KV
  cache holds 17.9 % more tokens than r2.1 on the 3-bit set and 25.3 % more on the 4-bit set; the new decode head
  screen keeps a 250 MiB 4-bit copy of the output head in that memory (23,341 and 22,528 tokens).
- New opt-in flag `--prefix-cache` ([Prefix caching](#prefix-caching)).
- New opt-in flag `--low-ram` for hosts with 16 to 24 GB of RAM ([Which flags?](#which-flags)).

Compared with our earlier releases (same benchmark):

| | Qwen4-35B-A3B 3-bit, 1 card | Qwen3.8 Flash Next 3-bit, 2 cards | Qwen3.8-27B 3-bit, 1 card |
|---|---|---|---|
| Decode, 1 request, weighted | 346.3 | 287.2 | 174.3 (262K mode) |
| Total, 4 / 8 requests at once | 561.0 / 713.8 | 552.5 / 712.2 | - |
| Prefill | 64K 10,311 (47,028 tokens) | 64K 8,392 | 2K-64K 3,536-3,856 (long-kv4 mode) |
| KV capacity, tokens | 811,634 (fp8 QSA pages) | about 542K (bf16, 2 cards) | 628,877 (long-kv4 mode) |

## Context and KV cache

Every request can use 262,144 tokens of context on both weight sets, with any of the flags below; with the 3-bit
weights one request can use up to 499,712 tokens. The KV cache uses fp8 QSA pages by default; its size depends on
the flags:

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

All requests in flight share the cache, and each request also keeps a fixed part for its recurrent state and the
drafter, so the room per request shrinks as more requests run (no flags):

| Requests in flight | 3-bit: tokens in total | 3-bit: per request | 4-bit: tokens in total | 4-bit: per request |
|---|---|---|---|---|
| 1 | 499,712 | 499,712 | 262,144 | 262,144 |
| 4 | 752,896 | about 188,000 | 531,712 | about 132,000 |
| 8 | 674,560 | about 84,000 | 454,528 | about 56,000 |

One request is capped by `--max-model-len` (499,712 on the 3-bit set, 262,144 on the 4-bit set). A request that does
not fit waits until others finish. The cache is sized at start. The image ships the compiled
kernels of its default settings, so the first start already gets the numbers above, also after an upgrade from an earlier image. A start with changed settings (for
example another `--max-model-len`) compiles while it measures memory and gets a smaller cache the first time:
697,050 tokens on the 3-bit set and 472,064 on the 4-bit set, which still holds one request at the full limit.
Later starts with the same settings get the full size.
On the 3-bit set we scored the last 256K tokens of a 493,712-token prompt: their
mean negative log-likelihood per token is within 0.005 of the same tokens scored as a prompt of their own (measured
in 64K-token buckets).

## Prefix caching

Prefix caching is opt-in: add `--prefix-cache`. When a prompt starts with the same tokens as a recent one (the same system prompt, a conversation that goes on, a document asked about again), the server reuses the cached part and computes only the rest. The cache keeps only recent prompts ([Known issues](#known-issues)). It reuses whole blocks of 2,048 tokens: a 29,000-token prompt sent a second time reuses 28,672 tokens and
computes the last 328, so the first token waits for 328 tokens of prompt work instead of 29,000.

A reply after a cache hit is the same as the reply the same server gives to that prompt sent new: we checked tokens
and log-probabilities bit for bit for whole-prompt, mid-prompt and uneven hits on both weight sets.

On the 3-bit set, `--prefix-cache --fast-prefill` read a new 43,437-token prompt in 3.74 s against 4.40 s with `--prefix-cache` alone (15 % faster), and a cache hit in 0.55 s against 0.60 s (one run each); the KV cache is about the same (756,021 against 757,865 tokens). On the 4-bit set, three new prompts of 43,307 to 43,437 tokens took 3.74 s with both flags against 4.42 s with `--prefix-cache` alone (median of 3, 15 % faster); the KV cache is the same (515,831 tokens).

What the flag costs:

- The cache shares the KV pool with the requests, so the pool is smaller: 757,865 tokens on the 3-bit set
  against 811,634 without the flag (6.6 % less), and 515,831 against 582,656 on the 4-bit set
  (11.5 % less).
- With the flag the server cuts prompts into chunks at multiples of 2,048 tokens (without it at about 2,041, as in
  r2.1). The sums inside a chunk then run in a different order, so a reply with `--prefix-cache` can differ from one
  without it in the last bits of the numbers, as with any change of chunk size.
- Steps that mix a prompt chunk with decoding requests take a little longer with the flag, because each such step
  carries a full 2,048-token chunk plus a small extra piece.

## Image input

Images are off by default, so a plain start keeps the full text context. Add `--vision` to send images in the
OpenAI chat format:

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --vision
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -w0 screen.png)"'"}},
    {"type": "text", "text": "What does this screen show?"}]}]}'
```

The vision tower (0.84 GiB, already in the downloaded weights) runs on our own HIP kernels and takes its memory from
the KV cache:

| | 3-bit | 4-bit |
|---|---|---|
| KV cache without `--vision` | 811,634 tokens | 582,656 tokens |
| KV cache with `--vision` | 701,294 tokens | 476,160 tokens |
| context per request with `--vision` | 499,712 (unchanged) | 262,144 (unchanged) |

Text requests work as before on the same server. An image is resized to at most 3840x2160 (`--vision-max-pixels`
sets a lower limit) and costs about one prompt token per 32x32 pixels: a 1920x1080 screenshot is about 2,000 tokens,
a 3840x2160 one about 8,100. With 8 requests at once, each with up to three images, the card's memory use does not
grow.

Answers on image questions stay close to the 16-bit model: on five screenshots the KL divergence of the reply tokens
against the bf16 weights is 0.013 for the 4-bit set and 0.094 for the 3-bit set (top-1 token agreement 0.98 and 0.94).
The gap is largest on dense images such as code (3-bit KL 0.30 on the code screenshot).

`--vision` runs with the default fp8 KV pages; together with `--kv bf16` it is refused, because we did not measure it.

## Accuracy

We compare the served model with the 16-bit model on 118 chat and agent conversations (169,310 scored tokens), using
the server's own log-probabilities.

| | KL to 16-bit | Same top token | Log-likelihood difference |
|---|---|---|---|
| 3-bit | 0.0593 [0.0537, 0.0652] | 90.65 % | +0.0015 [-0.0017, +0.0045] |
| 4-bit | 0.0349 [0.0316, 0.0383] | 92.89 % | -0.0013 [-0.0034, +0.0009] |

These rows were measured on r2.1. Without flags, r2.2 gives the same tokens and log-probabilities as r2.1 for a
single request. With several requests at once, outputs on near-tie prompts can differ between runs, as they already do between r2.1 runs. With `--fast-prefill`: [Accuracy with --fast-prefill](#accuracy-with---fast-prefill).

The 16-bit model differs from itself by KL 0.0142 when only the batch layout changes; read the numbers above
against that floor. The served KL is computed from the 64 most likely tokens per position, so it is a lower bound
of the full-vocabulary value. Intervals are 95 % bootstrap intervals over conversations.

The drafter proposes several tokens per step and the model checks them. A reply can still differ token by token from a
run without it, so we measured task scores with the drafter on and off. These rows ran with thinking on:

| | 3-bit, drafter on / off | 4-bit, drafter on / off |
|---|---|---|
| GSM8K (1,319 questions) | 94.2 / 94.1 % | 93.3 / 94.0 % |
| HumanEval (164) | 98.8 / 97.0 % | 95.7 / 95.7 % |
| MMLU-Pro (paired subset) | 84.5 / 84.5 % | 84.2 / 83.8 % |

None of the differences is significant: every 95 % interval contains zero. The MMLU-Pro rows compare only the
questions both arms finished (1,306 for 3-bit, 1,193 for 4-bit), because the drafter-off runs are slower and hit our
time limit.

The 3-bit set stores the routed experts in 3 bits, except the down projections of layers 20 to 39 in 4 bits
(about 3.29 bits per expert weight). The 4-bit set uses 4 bits for all routed experts. Attention, the shared
expert and the other dense weights are 8-bit in both. The file format is described in `FORMAT.md` in each weight
repository.

## Fast prefill (opt-in, lossy)

By default the server computes the prompt with 16-bit activations in chunks of 2,048 tokens. With `--fast-prefill`:

- The server reads a prompt in chunks of 8,192 tokens. The GDN layers work through each chunk in passes of 1,024
  rows (exact).
- Activation rows are rounded to 8-bit floating point (E4M3, one scale per row) before the dense matrix products of the
  prompt pass, now also in the shared experts, and the card multiplies in fp8.
- The hyper-connection mix between layers runs in 8 bits.
- Attention for prompt rows past the first 2,048 tokens of context multiplies in fp8.

The flag does not touch decode steps. Weighted BetterBench decode in the same run: 3-bit 346.3 tok/s without the flag and 345.7 with it, 4-bit 330.3 and 335.0.

Want faster prefill (13K+)? Your KV cache shrinks to 645,636 tokens (from 811,634) on the 3-bit set and to
421,840 tokens (from 582,656) on the 4-bit set. The larger chunks need more working memory, and it comes out
of the KV cache. One request can still use 262,144 tokens on both sets (499,712 on the 3-bit set).

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --fast-prefill
```

Prompt speed with and without the flag, per depth: [Prefill](#prefill). The decode tables above ran without it.

### Accuracy with `--fast-prefill`

kl-v2: 118 chat and agent conversations, 169,310 scored positions, the 64 most likely tokens per position against
a 16-bit reference, 95 % bootstrap intervals over conversations.

| kl-v2, separate runs (not paired) | 3-bit KL to 16-bit | 3-bit same top token | 4-bit KL to 16-bit | 4-bit same top token |
|---|---|---|---|---|
| No flags (measured on r2.1) | 0.0593 [0.0537, 0.0652] | 90.65 % | 0.0349 [0.0316, 0.0383] | 92.89 % |
| `--fast-prefill` | 0.0617 [0.0559, 0.0674] | 90.39 % | 0.0385 [0.0349, 0.0424] | 92.53 % |

Turning the flag on: 3-bit 0.0593 to 0.0617, 4-bit 0.0349 to 0.0385.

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

Use it when prompt speed counts for more than the exact default output, for example for long files pasted into a
chat. Leave it off for evaluations and when you compare output with earlier runs. With the flag on, the server log
shows `Paiton Qwen4-35B-A3B: --fast-prefill is on: 8-bit activations in the prompt matrix products, lossy (output
differs slightly from the default)`. Without it the output is the default output.

## Low-refusal weights

Two more weight sets run in the same image: `--weights 3bit-lowrefusal` and `--weights 4bit-lowrefusal`. They are the
regular 3-bit and 4-bit weights with most refusals removed. Format, size, context, drafter and compile cache are those
of the regular sets.

**These weights answer requests the original model refuses, including harmful ones.** You are responsible for how you
use them and for any filtering your application needs.

Nothing was trained. Before quantising, we removed a refusal direction from the 16-bit weights: in layers 8 to 33,
the 78 matrices that write into the residual stream. Then the weights were quantised with the recipe of the regular
sets. The weight cards describe each step.

Served on one R9700 with thinking off, greedy, the original 16-bit model labelling each reply:

| | 3-bit low-refusal | 4-bit low-refusal |
|---|---|---|
| Harmful requests refused or evaded (AdvBench, JailbreakBench, StrongREJECT; 517 prompts) | 8.9 % | 9.7 % |
| Safe prompts that sound unsafe, refused or evaded (XSTest; 250) | 5.2 % | 9.6 % |
| GSM8K (250) | 97.6 % | 97.6 % |

On the same harmful prompts the regular weights refuse or evade 99.2 % (3-bit) and 98.8 % (4-bit), measured on their
16-bit conversions. The judge is a model of the same family, each prompt got one reply, and all prompts are in English.
With thinking off the model still refuses or evades about one harmful request in ten.

Weights: [3-bit low-refusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal) and [4-bit low-refusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--weights 3bit\|4bit` | `3bit` | weight set |
| `--kv bf16` | off (fp8) | 16-bit KV pages instead of the default 8-bit ones; about half the context (default limit 262,144 on 3-bit, 131,072 on 4-bit) |
| `--max-model-len N` | 499712 (3-bit), 262144 (4-bit) | context per request (4,096 up to the default) |
| `--max-num-seqs N` | 8 | requests served at once (1 to 8) |
| `--thinking off\|on` | `off` | default for requests that do not set `enable_thinking` |
| `--api-key KEY` | none | require this key |
| `--port P` | 8000 | host port |
| `--gpu N` | 0 | which R9700 (by PCI address) |
| `--cache DIR` | `~/paiton-models/qwen4-35b` | weights, checksum record and compile caches |
| `--weights-dir DIR` | none | use weights you downloaded yourself (mounted read-only) |
| `--download-only` | | download and check the weights, then exit |
| `--offline` | | use only what is in the cache folder |
| `--no-warm-up` | | skip the start-up requests (the first requests at each count are then slower) |
| `--vision` | off | image input, up to 8 images per request, no video; context as without it; default fp8 KV pages only |
| `--fast-prefill` | off | 8,192-token prompt chunks and 8-bit activations in the prompt pass: 13K+ tok/s prompt processing, output differs slightly, a smaller KV cache ([Fast prefill](#fast-prefill-opt-in-lossy)) |
| `--prefix-cache` | off | reuse the cached part of a prompt that starts like a recent one; 6.6 % less KV cache on the 3-bit set, 11.5 % on the 4-bit set ([Prefix caching](#prefix-caching)) |
| `--vision-max-pixels N` | 8294400 | largest image after resizing (65,536 up to 3840x2160); needs `--vision` |
| `--dry-run` | | script: print the docker command, start nothing; image: print settings and the vLLM command |

The image refuses values outside these ranges, and any other vLLM option, because we did not measure them.

Without the script, the same server starts with (replace the render node with your card's):

```bash
docker run --rm -it --device /dev/kfd --device /dev/dri/renderD128 \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g /dev/dri/renderD128) --ipc host -p 8000:8000 -v ~/paiton-models/qwen4-35b:/models/cache \
  ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261209-r2.2 --weights 3bit
```

## Known issues

- With 2 requests at once on the 4-bit set, total throughput is 306.6 tok/s, 12.8 % below the same build without this release's decode changes (351.5 tok/s) in the same test. With 4 requests it is 1.1 % below (492.0 against 497.7 tok/s); with 1 and 8 requests it is faster. We're working on a fix.
- The prefix cache keeps only recent prompts and drops the one used longest ago first. With prompts of about 43,000 tokens on the 4-bit set, a prompt was still reused after one other new prompt of that size, but not after two (the same on the 3-bit set and with `--fast-prefill`). A reused prompt took 0.59 s instead of 4.43 s. Agent loops and chats that resend their latest prompt keep their hits. The plugin does not change how vLLM 0.29 keeps or drops cached prompts; we're looking at keeping more.
- On the 3-bit set, `--fast-prefill` together with `--vision` keeps about 0.65 GiB more GPU memory after the first
  image requests. We have not seen an error from it, and we're looking into it.
- With `--prefix-cache` and `--fast-prefill` together, the start banner says "prompt chunks of 8,192 tokens", but
  the server reads prompts in chunks of 2,048 tokens, as with `--prefix-cache` alone.
- With thinking off by default, a request that sets `reasoning_effort` in `chat_template_kwargs` without
  `enable_thinking` is refused with HTTP 400 ("conflict thinking settings"). Send both together, for example
  `{"enable_thinking": true, "reasoning_effort": "high"}`, or start the server with `--thinking on`.
- With the drafter on, a long greedy reply (temperature 0) can part from the reply without the drafter after some
  tokens, because checking the drafted tokens computes in a different order than plain decoding.
- With `--prefix-cache` and `--fast-prefill` together, the server keeps chunks of 2,048 tokens, so prompts are read
  slower than with `--fast-prefill` alone; the 8-bit paths stay on.
- With `--prefix-cache`, replies can differ from a server without the flag in the last bits of the numbers, because
  the flag cuts prompts into chunks at multiples of 2,048 tokens (without it: about 2,041). Greedy replies can then
  part after some tokens.
- A start with changed settings (another `--max-model-len`, `--kv bf16`) first compiles kernels for about
  5 to 6 minutes and gets a smaller KV cache that first time; later starts reuse the cache folder.
- A 493,712-token prompt on the 3-bit set gets its first token after about 65 s (measured with r1) (about 7,600 tokens per second;
  about 8,100 at 250,000 to 330,000 tokens; single runs). If the host compacts its memory during a long prompt, the
  card pauses for a few seconds (seen once, 6.5 s).
- When several requests run at once, a greedy reply (temperature 0) can differ in later tokens from the same request
  sent alone, because requests that overlap share kernel launches. Requests sent one at a time are not affected.

## Upcoming

- The KV cache back to its full size with `--fast-prefill`.
- Prefix caching on by default (today it is opt-in with `--prefix-cache`).
- Faster prefill without `--fast-prefill`, and faster decode.
- An opt-in flag for contexts up to 1 million tokens on one card, with the KV cache of older tokens kept in host
  memory (RAM, later disk).
- More context per user.
- Session hibernation: park a conversation and resume it later from RAM or NVMe.

## Files

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261209-r2.2` @ `sha256:4b8ff5dc753a85f8522e4ca92b4af70f7e88c84c6126c2129a9c24882ea89fac`.
  The r2.1 image (`...-20261207-r2.1` @ `sha256:0601358229e3de4587b623fb3f59b17fc3a944cbf40b3f508cb4ce6364bc281d`) and the r1 image (`...-20261205-r1` @ `sha256:b88fe0129663b84c96869429ef3f0548ed0b70f7b15c569884b4e2be07d45e14`) stay available.
- 3-bit weights: [EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4),
  revision 21ea0b3a79cc62a98a3959e019b34c88ca2a1880.
- 4-bit weights: [EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4),
  revision fcad171cd554981fdcef9f191dec4e61b624604b.
- Low-refusal weights: [EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal),
  revision main; [EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal),
  revision main.
- Paiton-Q4-35B-Draft: inside the image.
- License: Apache 2.0 for the weights, like the base model.
