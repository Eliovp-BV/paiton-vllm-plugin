# Qwen4-35B-A3B on one or two R9700s

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one AMD Radeon AI PRO R9700 (32 GB), served by vLLM
0.29 on ROCm 10 with the Paiton plugin and our own HIP kernels. It is regular vLLM with a plugin, not a custom engine.
There are two weight sets in one container image, and our drafter Paiton-Q4-35B-Draft is on by default. Since r2.4
every weight set reads prompts with fast prefill by default; `--exact-prefill` gives the exact output and a larger KV
cache ([Fast prefill](#fast-prefill-is-the-default-since-r24)). Image input is opt-in with `--vision`. Prefix caching
is opt-in with `--prefix-cache`: a prompt that starts like a recent one reuses the cached part. With the opt-in
`--kv-host auto` the card keeps a 3-bit KV cache for the attention layers: more than 2 million KV tokens with the 3-bit
weights, up to 1,046,528 tokens in one request, and no host RAM. `--kv-host fp8` is the r2.4 path: less KV cache on the
card, the older blocks in host RAM, and slightly higher accuracy ([1M context](#1m-context---kv-host)).
New in r2.6: with two R9700s in one machine, `--gpu 0,1` starts one server that uses both cards for every request
([Two R9700s](#two-r9700s---gpu-01)). On the 3-bit weights it reads an 8K-depth prompt at 20,106 tok/s against 14,007 on
one card, and decodes one request at 486 tok/s against 369. A start on one card is the same as in r2.5.

The numbers in the 3-bit and 4-bit tables below: one R9700 (32 GB, 300 W), r2.4 image, one server at a time, unless a row says otherwise. Rows marked ‡ are from r2.5, measured while a second
server ran on the other card of the machine. The two-card numbers are in their own section. Prompt sizes are the medians of an earlier BetterBench run; BetterBench changes each prompt a little, so in
these runs they differ by up to 3 %. The KV cache sizes in both tables are from the last r2.4 release candidates. The released images hold more: r2.6 prints 856,324 tokens (3-bit)
and 559,441 (4-bit) at a start without flags ([KV cache](#context-and-kv-cache)). Weighted decode is the BetterBench combined score for one request ([How we measured these tables](#how-we-measured-these-tables)). Totals for
several requests are output tokens per second over all requests together.

The first start downloads the 3-bit weights (41.2 GB) into `~/paiton-models/qwen4-35b` and checks every file
against its checksum. Later starts reuse them. Before it takes requests the server answers a short set of
start-up requests (1 to 8 at once), so the first real requests run at full speed; it is ready when it prints
`Paiton Qwen4-35B-A3B: ready on port 8000`, and `docker ps` then shows the container as healthy. The server answers
on this machine only (127.0.0.1); to serve other machines, see [Use the server](#use-the-server).

[Which flags](#which-flags) · [Which command](#which-command-do-i-run) · [Two R9700s](#two-r9700s---gpu-01) · [Requirements](#requirements) · [Use the server](#use-the-server) ·
[Head-to-head](#head-to-head-on-one-r9700) · [Speed](#speed) · [Context](#context-and-kv-cache) · [Prefix caching](#prefix-caching) · [Image input](#image-input) · [Accuracy](#accuracy) ·
[Fast prefill](#fast-prefill-lossy-the-default-since-r24) · [Options](#options) ·
[Known issues](#known-issues) · [Upcoming](#upcoming) · [Files](#files)

## 3-bit: the fastest

Run our 3-bit version:

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh
```

Fast prefill is the default. It reads prompts faster, but the KV cache holds fewer tokens. For the largest KV cache,
start with `--exact-prefill`; prompt reading is then slower:

| | Default (fast prefill) | `--exact-prefill` |
|---|---|---|
| KV cache | 766,365 tokens | 902,876 tokens |
| Prompt reading at 5,905 tokens | 14,007 tok/s | 10,895 tok/s† |

† Measured on the release candidate.

For 1M context add `--kv-host auto` (3-bit KV cache on the card) or `--kv-host fp8` (older KV blocks in host RAM).
Both take the exact prompt path on their own (the server refuses `--fast-prefill` together with `--kv-host`).

**Faster than every other engine we tested on one R9700: BetterBench weighted decode, 2 to 8 concurrent requests, and
prompt reading from 2K to 64K** ([head-to-head](#head-to-head-on-one-r9700)). We clearly
have work to do on our time to first token.

**Same task scores as both other engines in QualityBench, and the 3-bit build takes at least 15 % less card memory**
([QualityBench](#qualitybench-on-one-r9700)).

| 3-bit | Default | Other flag |
|---|---|---|
| Prompt reading, 1,527 / 5,905 / 11,813 / 23,560 / 47,027 tokens | 12,162 / 14,007 / 14,084 / 14,273 / 13,996 tok/s (fast prefill, the default) | `--exact-prefill`, first four sizes: 10,756 / 10,895 / 10,878 / 10,815 tok/s† |
| First token, 435-token prompt | 63.2 ms | |
| Weighted decode, 1 request | 369 tok/s | |
| Total, 1 / 2 / 4 / 8 requests at once | 302 / 428 / 581 / 843 tok/s | |
| Total, 1 / 8 requests at once, greedy | 307.7 / 813.9 tok/s† | |
| Decode, public code prompt, 1 request, greedy | 394.5 tok/s† | |
| KV cache, one card | 766,365 tokens, up to 499,712 per request | `--exact-prefill`: 902,876 |
| KV cache with `--vision` | 683,429 | with `--exact-prefill`: 782,988 |
| KV cache with `--prefix-cache` | 844,531 (prompts take the exact path) | |
| `--kv-host auto` (3-bit KV cache, 1M context)‡ | 1,046,528 tokens per request, exact prompt path; KV cache 2,192,889 tokens; first token after 1,045,000 tokens 142.1 s, decode 236.7 tok/s; no host RAM pool | refused with `--fast-prefill`, `--extend-cache` and `--kv bf16` |
| `--kv-host fp8` (1M context, the r2.4 `--kv-host auto`) | 1,046,528 tokens per request, exact prompt path; first token after 1,045,000 tokens 145.4 s†, decode 269.7 tok/s†; 4.0 GiB of pinned host pool | `--fast-prefill` with `--kv-host` is refused at start in this release |
| Accuracy: KL to the 16-bit model, wikitext-2, 8 x 2,048 tokens | not measured | exact prompt path, on an MI355X: 0.0986 |
| Accuracy: kl-v2, 118 chat and agent conversations | 0.0631 | `--exact-prefill`: 0.0595; `--kv-host auto`: 0.0677‡ |
| Answers: GSM8K 1,319 / HumanEval 164, thinking on | 94.1 % / 97.6 % | `--exact-prefill`: 93.7 % / 97.0 % |
| Answers: 50 GSM8K problems behind about 23,500 tokens, greedy | 96 % | `--exact-prefill`: 92 % |

† Measured on the release candidate.
‡ Measured on r2.5 ([Accuracy with `--kv-host auto`](#accuracy-with---kv-host-auto), [1M context](#1m-context---kv-host)).

Fast prefill reads prompts in 8,192-token chunks with 8-bit activations, so the output differs slightly from the exact
path ([why it is the default](#fast-prefill-is-the-default-since-r24)). `--prefix-cache`, `--kv-host` and `--extend-cache`
switch 3-bit prompts to the exact path. With `--prefix-cache` you can add `--fast-prefill` to keep the fast one; with
`--kv-host` or `--extend-cache` the server refuses `--fast-prefill` at start.

## 4-bit: more accuracy, still fast

Do you want more accuracy and still a very good speed? Run our 4-bit version:

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --weights 4bit
```

Fast prefill is the default. It reads prompts faster, but the KV cache holds fewer tokens. For the largest KV cache,
start with `--exact-prefill`; prompt reading is then slower:

| | Default (fast prefill) | `--exact-prefill` |
|---|---|---|
| KV cache | 543,371 tokens | 677,888 tokens |
| Prompt reading at 5,905 tokens | 14,087 tok/s | 10,850 tok/s† |

† Measured on the release candidate.

For 1M context add `--kv-host auto` (3-bit KV cache on the card) or `--kv-host fp8` (older KV blocks in host RAM).
Both take the exact prompt path on their own (the server refuses `--fast-prefill` together with `--kv-host`).

| 4-bit | Default | Other flag |
|---|---|---|
| Prompt reading, 1,527 / 5,905 / 11,813 / 23,560 / 47,027 tokens | 12,000 / 14,087 / 14,068 / 14,172 / 13,851 tok/s (fast prefill, the default) | `--exact-prefill`, first four sizes: 10,625 / 10,850 / 10,824 / 10,776 tok/s† |
| First token, 435-token prompt | 65.3 ms | |
| Weighted decode, 1 request | 355 tok/s | |
| Total, 1 / 2 / 4 / 8 requests at once | 292 / 403 / 536 / 761 tok/s | |
| Total, 1 / 8 requests at once, greedy | 292.4 / 783.7 tok/s† | |
| Decode, public code prompt, 1 request, greedy | 393.6 tok/s† | |
| KV cache, one card | 543,371 tokens, up to 262,144 per request | `--exact-prefill`: 677,888 |
| KV cache with `--vision` | not measured | with `--exact-prefill`: 562,176 |
| KV cache with `--prefix-cache` | 602,085 (exact prompt path) | |
| `--kv-host auto` (3-bit KV cache, 1M context)‡ | 1,046,528 tokens per request, exact prompt path; KV cache 1,494,586 tokens; first token after 1,045,000 tokens 142.2 s, decode 241.1 tok/s; no host RAM pool | refused with `--fast-prefill`, `--extend-cache` and `--kv bf16` |
| `--kv-host fp8` (1M context, the r2.4 `--kv-host auto`) | 1,046,528 tokens per request, exact prompt path | `--fast-prefill` with `--kv-host` is refused at start in this release |
| Accuracy: KL to the 16-bit model, wikitext-2, 8 x 2,048 tokens | not measured | exact prompt path, on an MI355X: 0.0570 |
| Accuracy: kl-v2, 118 chat and agent conversations | 0.0403 | `--exact-prefill`: 0.0347; `--kv-host auto`: 0.0455‡ |
| Answers: GSM8K 1,319 / HumanEval 164, thinking on | 94.1 % / 95.7 % | `--exact-prefill`: 93.6 % / 96.3 % |
| Answers: 50 GSM8K problems behind about 23,500 tokens, greedy | 94 % | `--exact-prefill`: 92 % |

† Measured on the release candidate.
‡ Measured on r2.5 ([Accuracy with `--kv-host auto`](#accuracy-with---kv-host-auto), [1M context](#1m-context---kv-host)).

Fast prefill is the 4-bit default as well, but on this set it did not pass our answer test: HumanEval missed the pass
mark by one problem, and 45 of 50 long answers were the same as on the exact path where we required 48. If you want the
exact output, add `--exact-prefill`. `--prefix-cache`, `--kv-host` and `--extend-cache` switch 4-bit prompts to the
exact path, as on 3-bit.

## How we measured these tables

- Prompt reading, first token and totals at 1 to 8 requests: BetterBench 26.12.1.1, median after warm-ups, cold
  prompts, the same method on both weight sets, BetterBench's default sampling (T 0.7, top-p 0.95, top-k 20). The
  greedy rows are separate runs at temperature 0.
- Weighted decode: BetterBench 26.12.1.1, one request. Each prompt category gets 3 warm-up runs, then the median of 10
  runs. The score combines the category medians with the tool's default weights: code 30 %, reasoning 20 %, prose
  15 %, json 15 %, file_edit 10 %, summarization 10 %. The chat and math categories run as well, but have no weight and
  do not count in the weighted score. BetterBench 26.12.1.1 uses the same corpus and method as 0.6.1; only its report changed.
- Public code prompt: a Go rate-limiter task, temperature 0, up to 8,192 tokens, median of 5.
- KV cache: the number vLLM prints at start, with the image's built-in compile cache.
- 1M context: one request of 1,045,000 tokens, 256 tokens out (rows marked ‡: 512 tokens out).
- wikitext-2: KL over the 128 most likely tokens plus the rest, against the 16-bit model, run on an MI355X with the
  same 8-bit and 4-bit or 3-bit arithmetic as the exact prompt path on the R9700.
- kl-v2: 169,310 scored positions, the 64 most likely tokens per position against a 16-bit reference.
- Answer tests: the same per-item seeds in every arm, pass marks written down before the run.

## Which flags?

Every flag except fast prefill is off by default; add it to the start command. Values are 3-bit / 4-bit. Prompt
reading is the BetterBench prefill sweep at its 8K, 16K and 32K depths (prompts of 5,905 to 23,560 tokens), lowest to
highest.

| Flags | Prompt reading, 6K-24K tokens (tok/s) | KV cache (tokens) | Host RAM | Output | Pick this for |
|---|---|---|---|---|---|
| none (fast prefill) | 14,007-14,273 / 14,068-14,172 | 766,365 / 543,371 | 32 GB (about 25 GiB in use)¹ | lossy: replies differ slightly from the exact path (kl-v2 KL to the 16-bit model 0.0631 / 0.0403 instead of 0.0595 / 0.0347) | chat, code, tools and long prompts |
| `--exact-prefill` | 10,815-10,895 / 10,776-10,850† | 902,876 / 677,888 | 32 GB (about 25 GiB in use)¹ | the exact path | the exact output, or the largest KV cache |
| `--prefix-cache` | not measured | 844,531 / 602,085 | 32 GB (about 25 GiB in use)¹ | prompts take the exact path; a reply after a cache hit is the same as for the prompt sent new | repeated prefixes: agent loops, long chats |
| `--prefix-cache --fast-prefill` | 12,470-12,616 / 12,244-12,426 (r2.2) | not measured | 32 GB (about 25 GiB in use)¹ | lossy, as fast prefill (KL not measured) | prompts that come back; faster than `--prefix-cache` alone² |
| `--vision` | not measured | 683,429 / not measured | 32 GB (about 27 GiB in use)¹ | adds image input, up to 8 images per request | images in the prompt |
| `--kv-host auto` | 11,045-11,142 / 10,916-10,995‡ (the exact prompt path) | 2,192,889 / 1,494,586 at 1,046,528 per request‡ | no host RAM pool; use not measured | lossy: a 3-bit KV cache for the attention layers, kl-v2 KL to the 16-bit model 0.0677 / 0.0455‡ | 1M context on the card, or many long requests at once |
| `--kv-host fp8` | not measured | not measured on r2.5 | 48 GB for 1,046,528 tokens (32 GB with `--low-ram`) | the exact path | 1M context with the exact output |
| `--gpu 0,1` (two cards)⁵ | 19,996-20,191 / 19,435 (4-bit: 5,905 tokens only) | 2,734,970 / 2,364,186 | about 30 GiB in use (larger host; no test with a memory limit) | lossy: the two-card prompt path (kl-v2 KL to the 16-bit model 0.0676 / 0.0435) | two R9700s in one machine: faster prompt reading and decode, a larger KV cache |
| `--low-ram` | not measured | not measured | 16 GB (about 5 GiB in use)³ | the same tokens as without it; decode 5 to 8 % slower⁴ | 16 to 24 GB of host RAM |

† Measured on the release candidate.

¹ Measured on the r2.1 image, the `--prefix-cache` rows on the r2.3 image. In the r2.3 tests the server used at most 25.2 GiB of host RAM on both weight sets, without flags and with `--fast-prefill`, `--prefix-cache` or both; r2.2 in the same tests used the same within 0.1 GiB.

² On the 3-bit set, `--prefix-cache --fast-prefill` read a new 43,437-token prompt in 3.74 s against 4.40 s with `--prefix-cache` alone (15 % faster), and a cache hit in 0.55 s against 0.60 s (one run each); the KV cache is about the same (756,021 against 757,865 tokens). On the 4-bit set, three new prompts of 43,307 to 43,437 tokens took 3.74 s with both flags against 4.42 s with `--prefix-cache` alone (median of 3, 15 % faster); the KV cache is the same (515,831 tokens). With both flags the server keeps the 2,048-token chunks of `--prefix-cache`; the 8-bit
paths stay on.

³ The server's own memory; the Linux page cache fills the rest of a 16 GB container with table rows. In a container
limited to 16 GB a start with `--low-ram` was ready in 174 to 176 s. The first start with the flag writes the
19.7 GiB table to the cache folder once, so it needs about 30 GiB of free disk; later starts reuse it.

‡ Measured on r2.5.

⁴ Measured before this release on the 3-bit set (the r2.1 image with this flag added): the same tokens and
log-probabilities as without the flag, decode 5 to 8 % slower at 1 and 8 requests. Not measured on this image.

⁵ Measured on r2.6 with both cards at 300 W.


## Which command do I run?

Every command starts with `bash models/Qwen4-35B-A3B/run-qwen4-35b.sh`.

| I want ... | Add | What I get |
|---|---|---|
| The fastest chat and code | nothing | 3-bit, drafter on, 499,712-token window, up to 16 requests at once (measured with 1 to 8) |
| Long prompts that come back (agents, a document asked about again) | `--prefix-cache` | a prompt that starts like a recent one reuses the cached part; prompts take the exact path; KV cache 844,531 tokens on the 3-bit set, 602,085 on the 4-bit set ([Prefix caching](#prefix-caching)) |
| The most accurate answers | `--weights 4bit` | 4-bit, drafter on, 262,144-token window |
| Thinking on by default | `--thinking on` | the model's own thinking default for requests that do not set it |
| Fewer refusals | `--weights 3bit-lowrefusal` or `--weights 4bit-lowrefusal` | the same model with most refusals removed ([Low-refusal weights](#low-refusal-weights)) |
| The exact output, or the largest KV cache | `--exact-prefill` | prompts read slower (10,895 instead of 14,007 tok/s at 5,905 tokens on the 3-bit set); KV cache 902,876 tokens instead of 766,365 (3-bit), 677,888 instead of 543,371 (4-bit) ([Fast prefill](#fast-prefill-is-the-default-since-r24)) |
| Images in the prompt | `--vision` | image input, up to 8 images per request ([Image input](#image-input)) |
| The second R9700 in the machine | `--gpu 1` | the same server on the next card (cards are counted by PCI address) |
| Both R9700s as one faster server | `--gpu 0,1` | one server on two cards: prompt reading 20,106 tok/s at 5,905 tokens instead of 14,007, KV cache 2,734,970 tokens on the 3-bit set ([Two R9700s](#two-r9700s---gpu-01)) |
| Requests from other machines | `--listen 0.0.0.0 --api-key KEY` | the API on every network interface of the host, with a key ([Use the server](#use-the-server)) |

Add `--dry-run` to any command to print the docker command without starting anything. To see the settings and
the vLLM command the image would run, pass the options to the image itself:
`docker run --rm ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6 --dry-run --weights 4bit`
(it needs no GPU).

## Requirements

- One AMD Radeon AI PRO R9700 (32 GB), or two for `--gpu 0,1`. We measured at the card's 300 W limit on a PCIe 4.0
  x16 slot; the two-card numbers with both cards at 300 W, each in an x16 slot.
- Linux with Docker and the amdgpu driver (tested with Linux 6.17 and amdgpu 7.1.3).
- Host RAM: 32 GB. While it runs, the server keeps about 25 GiB in host RAM: 21 GiB of pinned tables (the n-gram
  table and the token embedding) and about 3.5 GiB for its processes; `--vision` adds about 1.5 GiB. Both weight sets
  started and served (8 requests, then a 198K-token prompt) in a container limited to 32 GiB (`docker run --memory
  32g`). With a limit of 24 GiB or 16 GiB the server stops while it loads. We set these limits on a larger host and
  have not run a 32 GB machine, so check that about 25 GiB is free (27 GiB with `--vision`) before you start.
  With `--low-ram` the n-gram table stays in a file in the cache folder and the server needs about 5 GiB of host RAM
  (tested on both weight sets in a container limited to 16 GB); the first start writes the 19.7 GiB table there, and decode is 5 to 8 % slower.
  With `--gpu 0,1` the server keeps about 30 GiB (measured on a larger host; two cards on a 32 GB machine are not
  tested).
- Disk: about 41 GB (3-bit) or 45 GB (4-bit) for weights, about 43 GB for the image, and about 0.3 GB per weight set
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
model's tool calls (`--enable-auto-tool-choice`, `qwen4` parser).

The launcher publishes the API port on 127.0.0.1, so only programs on the same machine can reach it. To serve other
machines, start with `--listen 0.0.0.0 --api-key KEY`: the port is then open on every network interface of the host,
and each request has to send the key (`-H 'Authorization: Bearer KEY'`). `--api-key KEY` alone also works, and
requires the key on this machine too.

A web page in a browser can't call the API directly: since r2.3 the server sends no cross-origin (CORS) headers, so
the browser blocks the answer (r2.2 allowed every origin). Programs, and web apps that call the API from their own
server, are not affected.

Since r2.3 the server refuses a request (HTTP 400) with more than 128 `stop_token_ids`, more than 128 `bad_words`, or
more than 1,024 conversations on `/v1/chat/completions/batch`, and a request that sets `mm_processor_kwargs` or
`media_io_kwargs`. The scale-out routes (`/inference/v1/generate` and the render and derender routes) are off.

Images work after a start with `--vision` ([Image input](#image-input)). Video input is not part of this release.

## Two R9700s (`--gpu 0,1`)

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --gpu 0,1                  # 3-bit on the first two R9700s
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --gpu 0,1 --weights 4bit   # 4-bit
```

This is one server and one model: each layer's work is split over the two cards (vLLM's tensor parallel mode with
our own kernels for the exchange between the cards). Because it is one server, a single request gets faster
too. The API, the model name and the port are the same as on one card.

The cards are counted by PCI address, as for `--gpu N`. Both must be R9700s. We measured with both cards at their
300 W limit, each in an x16 slot.

BetterBench 26.12.1.1, drafter on. The two-card column is r2.6. The one-card column is the r2.4 measurement from the
[head-to-head](#head-to-head-on-one-r9700), with one server running at a time; a one-card start of r2.5 or r2.6 runs the same
settings. In the r2.5 test, with a server on each card of the machine, the same start decoded 374 tok/s (3-bit) and 359 (4-bit) weighted
([every row](#betterbench-no-flags-against---kv-host-auto)). The KV cache row is r2.6 in both columns.

| 3-bit, BetterBench | One card | Two cards | Two cards / one card |
|---|---|---|---|
| Weighted decode, 1 request (tok/s) | 369 | 486 | 1.32 |
| Decode, code (tok/s) | 396 | 535 | 1.35 |
| Decode, reasoning (tok/s) | 263 | 356 | 1.35 |
| Decode, prose (tok/s) | 185 | 233 | 1.26 |
| Decode, json (tok/s) | 645 | 817 | 1.27 |
| Decode, file_edit (tok/s) | 417 | 543 | 1.30 |
| Decode, summarization (tok/s) | 320 | 422 | 1.32 |
| Decode, chat (tok/s) | 338 | 458 | 1.36 |
| Decode, math (tok/s) | 500 | 643 | 1.29 |
| Total, 1 request at once (tok/s) | 302 | 395 | 1.31 |
| Total, 2 requests at once (tok/s) | 428 | 580 | 1.36 |
| Total, 4 requests at once (tok/s) | 581 | 775 | 1.33 |
| Total, 8 requests at once (tok/s) | 843 | 1,124 | 1.33 |
| Prompt reading, 2K depth (tok/s) | 12,162 | 16,464 | 1.35 |
| Prompt reading, 8K depth (tok/s) | 14,007 | 20,106 | 1.44 |
| Prompt reading, 16K depth (tok/s) | 14,084 | 19,996 | 1.42 |
| Prompt reading, 32K depth (tok/s) | 14,273 | 20,191 | 1.41 |
| Prompt reading, 64K depth (tok/s) | 13,996 | 19,695 | 1.41 |
| First token, 512-token depth (ms, lower is better) | 63.2 | 51.5 | 0.81 |
| KV cache at start (tokens; per request) | 856,324 (499,712) | 2,734,970 (499,712) | 3.19 |

| 4-bit, BetterBench | One card | Two cards | Two cards / one card |
|---|---|---|---|
| Weighted decode, 1 request (tok/s) | 355 | 466 | 1.31 |
| Decode, code (tok/s) | 393 | 522 | 1.33 |
| Decode, reasoning (tok/s) | 250 | 344 | 1.38 |
| Decode, prose (tok/s) | 177 | 230 | 1.30 |
| Decode, json (tok/s) | 606 | 779 | 1.29 |
| Decode, file_edit (tok/s) | 373 | 488 | 1.31 |
| Decode, summarization (tok/s) | 327 | 404 | 1.24 |
| Decode, chat (tok/s) | 326 | 446 | 1.37 |
| Decode, math (tok/s) | 461 | 618 | 1.34 |
| Total, 1 request at once (tok/s) | 292 | 380 | 1.30 |
| Total, 8 requests at once (tok/s) | 761 | 1,038 | 1.36 |
| Prompt reading, 8K depth (tok/s) | 14,087 | 19,435 | 1.38 |
| First token, 512-token depth (ms, lower is better) | 65.3 | 54.3 | 0.83 |
| KV cache at start (tokens; per request) | 559,441 (262,144) | 2,364,186 (262,144) | 4.23 |

The 4-bit test on two cards ran the short set of rows: 2 and 4 requests at once and the 2K, 16K, 32K and 64K depths
were not measured on 4-bit.

The KV cache at start is 2,734,970 tokens on the 3-bit weights and 2,364,186 on the 4-bit weights (one card
without flags: 856,324 and 559,441). One request can use 499,712 tokens (3-bit) or 262,144 (4-bit), as on one card.

### What it costs

Two cards read prompts on a lossy path of their own: 8-bit activations in the prompt pass, as fast prefill does on
one card, and 8-bit values on the wire between the cards. On our 118 conversations (kl-v2), against one card
without flags, two cards add 0.0044 KL and lose 0.41 points of top-token agreement on the 3-bit weights, and add
0.0032 and lose 0.43 on the 4-bit weights. The 4-bit set leaves one of the 3-bit set's lossy steps off, because with it
the 4-bit result was outside the bound we set before the test.

| KL to the 16-bit model / same top token | 3-bit weights | 4-bit weights |
|---|---|---|
| One card, `--exact-prefill` | 0.0595 / 90.64 % | 0.0347 / 92.92 % |
| One card, no flags (fast prefill) | 0.0631 / 90.32 % | 0.0403 / 92.37 % |
| Two cards | 0.0676 / 89.91 % | 0.0435 / 91.94 % |

The server takes about 165 s to start on two cards, about the same as on one. It keeps about 30 GiB in host RAM
(one card: about 25 GiB). We measured that on a larger host and have not run two cards on a 32 GB machine.

### What does not run on two cards yet

`--exact-prefill`, `--prefix-cache`, `--kv-host`, `--extend-cache`, `--vision`, `--low-ram`, `--kv bf16` and the
low-refusal weight sets. The server refuses each of them at start together with `--gpu 0,1`, because we have not
measured them on two cards. For any of these, start one server per card with `--gpu 0` and `--gpu 1`.
`--fast-prefill` is refused as well: two cards already read prompts on their own fast path, so leave the flag out.

## Head-to-head on one R9700

We ran r2.4 and two other engines, Engine A and Engine B, on the same Radeon AI PRO R9700 at 300 W with BetterBench
26.12.1.1. One engine ran at a time, each with its own weights and its own
documented start command, and thinking was off in every engine. Each engine ran twice in mirrored order (ours,
theirs, theirs, ours); every cell is the mean of the two runs.

r2.4 is clearly faster on decode, on several requests at once and on prompt reading. On time to first token we
clearly have work to do: Engine B answers a 512-token prompt in 60.1 ms, r2.4 in 63.2 ms (3-bit) and 65.3 ms (4-bit).
We are also slightly behind in one decode category, prose: 1.3 % (3-bit) and 2.2 % (4-bit) slower than Engine A, and on
the 4-bit set 1.1 % slower than Engine B. With 4 requests at once the 4-bit set is on par with Engine B (+0.2 %).

### 3-bit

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

### 4-bit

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

### How we ran it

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
  [3-bit run 1](../../docs/benchmarks/r2.4/qwen4-35b-3bit-run1.html), [3-bit run 2](../../docs/benchmarks/r2.4/qwen4-35b-3bit-run2.html),
  [4-bit run 1](../../docs/benchmarks/r2.4/qwen4-35b-4bit-run1.html), [4-bit run 2](../../docs/benchmarks/r2.4/qwen4-35b-4bit-run2.html)
  (HTML files: download one and open it in a browser; the `.json` file next to each holds the raw numbers).

## Speed

The tables in this section were measured on r2.3 (r2.2 where marked), when the exact path was the default. For r2.4
numbers see the tables at the top of this page and the [head-to-head](#head-to-head-on-one-r9700). "No flags" in this
section therefore means what `--exact-prefill` does today.

One R9700 at 300 W on a PCIe 4.0 x16 slot, a fresh server per run, thinking off (the server default). Raw results:
[BENCHMARKS.md](BENCHMARKS.md).

### Decode, one request, by prompt category

BetterBench 0.6.0 standard profile (temperature 0.7, top-p 0.95, top-k 20), no flags. 3 warm-up runs, then 20
measured runs per category; speed is the median per-run decode speed. Tokens per update is how many tokens arrive
together in one stream update with the drafter on. First token is the median. Both cards of the test machine were serving during these runs.
Measured on r2.2. In the r2.3 test, r2.3 was 0.3 to 1.9 % faster than r2.2 at one request ([Several requests at once](#several-requests-at-once)).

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
categories without weights. Total is all output tokens divided by the wall time of the level. r2.2 and r2.3 ran in
one test on the same machine, one fresh server per image and mode; the 3-bit set on one card and the 4-bit set on
the other, started together. Each cell ran three times; the table shows the best run.

| Requests | 3-bit r2.3 total tok/s | 3-bit r2.2 | 4-bit r2.3 total tok/s | 4-bit r2.2 |
|---|---|---|---|---|
| 1 | 287.8 | 286.8 | 272.9 | 267.7 |
| 2 | 418.9 | 404.3 | 389.0 | 303.4 |
| 4 | 567.3 | 560.1 | 517.2 | 463.5 |
| 8 | 813.0 | 715.2 | 747.3 | 659.5 |

### Decode on fixed prompts, one request, greedy

Temperature 0, one request at a time, no flags, a fresh server per run. Both cards of the test machine were serving during these runs. Measured
on r2.2; on these 14 replies the token ids are the same as without r2.2's decode changes.

| Prompt | Output tokens | 3-bit tok/s | 4-bit tok/s |
|---|---|---|---|
| BetterBench 0.6.0 code set (4 prompts, chat; median of 4) | each prompt's own limit | 406.1 | 407.0 |
| Fibonacci chat: "Write a short Python function that computes the Fibonacci sequence and explain it." through the chat template (median of 5) | 256 | 476.1 | 491.2 |
| Raw Fibonacci: the same prompt on `/v1/completions` without the chat template (median of 5) | 256 | 305.2 | 350.9 |

### Prefill

BetterBench 0.6.0 prefill sweep: one request at a time, a new prompt each time (the prefix cache never hits),
prompt tokens divided by the time to first token. The r2.3 and r2.2 rows: best of 3 in the r2.3 test (both cards
serving, one weight set each). The r2.1 and `--prefix-cache --fast-prefill` rows were measured on r2.2, one run per row.

| Weights and flags | 2K (1,528 tokens) | 8K (5,906 tokens) | 16K (11,813 tokens) | 32K (23,560 tokens) | 64K (47,028 tokens) |
|---|---|---|---|---|---|
| r2.1, 3-bit | 10,005 | 9,911 | 9,752 | 9,624 | 9,421 |
| 3-bit, no flags, r2.2 | 10,317 | 10,458 | 10,436 | 10,392 | 10,311 |
| 3-bit, no flags, r2.3 | 10,435 | 10,536 | 10,511 | 10,468 | not run |
| 3-bit, `--fast-prefill`, r2.2 | 11,783 | 13,072 | 13,099 | 13,174 | 12,842 |
| 3-bit, `--fast-prefill`, r2.3 | 12,304 | 13,663 | 13,763 | 13,830 | 13,482 |
| 3-bit, `--prefix-cache --fast-prefill` (r2.2) | 11,828 | 12,616 | 12,607 | 12,470 | 12,260 |
| r2.1, 4-bit | 9,780 | 9,728 | 9,559 | 9,387 | 9,263 |
| 4-bit, no flags, r2.2 | 10,162 | 10,356 | 10,340 | 10,290 | 10,166 |
| 4-bit, no flags, r2.3 | 10,221 | 10,451 | 10,438 | 10,393 | not run |
| 4-bit, `--fast-prefill`, r2.2 | 11,443 | 12,939 | 12,972 | 13,105 | 12,797 |
| 4-bit, `--fast-prefill`, r2.3 | 11,923 | 13,461 | 13,559 | 13,676 | 13,347 |
| 4-bit, `--prefix-cache --fast-prefill` (r2.2) | 11,543 | 12,426 | 12,376 | 12,244 | 12,067 |

The r2.2 64K no-flag cells are from the r2.2 release test (one run each).

With `--prefix-cache` and `--fast-prefill` together the server keeps chunks of 2,048 tokens, so that row is slower
than `--fast-prefill` alone; the 8-bit paths stay on.

### Long prompts

LocalMaxxing's prefill cells with `--fast-prefill`: one request, a new prompt each time, prefix caching off, time to
first token measured at the client. Both cards of the test machine were serving during these runs (one weight set on each). Best of 3.

| Prompt | 3-bit tok/s | 3-bit first token | 4-bit tok/s | 4-bit first token |
|---|---|---|---|---|
| 8K (8,193 tokens) | 13,379 | 0.61 s | 13,232 | 0.62 s |
| 16K (16,211 tokens) | 13,797 | 1.18 s | 13,663 | 1.19 s |
| 32K (32,265 tokens) | 13,731 | 2.35 s | 13,602 | 2.37 s |
| 64K (64,355 tokens) | 13,296 | 4.84 s | 13,254 | 4.86 s |
| 128K (128,521 tokens) | 12,602 | 10.20 s | 12,558 | 10.23 s |

### Other timings

| | 3-bit | 4-bit |
|---|---|---|
| Time to first token with one 1920x1080 image, 1 request, `--vision` (measured on r2.1) | 0.41 s | 0.42 s |

### LocalMaxxing

The full LocalMaxxing speed test with `--fast-prefill` on both weight sets, lmx 0.1.66.
Server command: `bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --fast-prefill` (add `--weights 4bit` for the 4-bit set). Both cards of the test machine were serving during these runs (one weight set on each). Best of 3.

| Test | Settings | 3-bit | 4-bit |
|---|---|---|---|
| code-v1 | the site's canonical prompt, 512-token replies, 1 request, 1 warm-up and 3 runs | 405.9 tok/s | 379.3 tok/s |
| reasoning-v1 | the site's canonical prompt, 512-token replies, 1 request, 1 warm-up and 3 runs | 375.6 tok/s | 338.6 tok/s |

The same run's prefill cells are in [Long prompts](#long-prompts).

### What changed since r2.5

- `--gpu 0,1` starts one server on two R9700s. On the 3-bit weights: prompt reading at the 8K depth 20,106 tok/s
  (one card 14,007), weighted decode 486 tok/s (369), 8 requests at once 1,124 tok/s (843), first token of a
  512-token prompt 51.5 ms (63.2), KV cache 2,734,970 tokens (856,324). The two-card prompt path is lossy
  ([What it costs](#what-it-costs)).
- A start on one card runs the same settings and vLLM command as r2.5, and loads the same libraries.
- The weights are the same as in r2.4 and r2.5.

### What changed since r2.4

- `--kv-host auto` now keeps a 3-bit KV cache for the attention layers on the card, with no host RAM pool. With the
  3-bit weights the card holds 2,192,889 KV tokens at 1,046,528 per request, with the 4-bit weights 1,494,586.
  In the same test a start without flags held 855,188 tokens (3-bit, 499,712 per request) and 557,432
  (4-bit, 262,144 per request). The cache is lossy ([Accuracy with `--kv-host auto`](#accuracy-with---kv-host-auto)) and takes the
  exact prompt path ([1M context](#1m-context---kv-host)).
- `--kv-host fp8` and `--kv-host <GiB>` are the r2.4 path: 8-bit KV pages, less KV cache on the card, the oldest
  blocks in pinned host RAM, and slightly higher accuracy. `--kv-host fp8` is what r2.4 called `--kv-host auto`.
- Every `--kv-host` start defaults to `--max-model-len 1046528`; a `--max-model-len` you give still wins.
- A start without `--kv-host` runs the same settings and vLLM command as r2.4.

### What changed since r2.3

- Fast prefill is the default on every weight set, and the new flag `--exact-prefill` turns it off
  ([Fast prefill is the default since r2.4](#fast-prefill-is-the-default-since-r24)). The default KV cache is
  smaller as a result: 766,365 tokens instead of 902,876 on the 3-bit set, 543,371 instead of 677,888 on the 4-bit
  set.
- New opt-in flag `--kv-host auto|<GiB>` for both weight sets (since r2.5 `--kv-host fp8|<GiB>`): one request can
  use up to 1,046,528 tokens, and the KV cache of the oldest blocks moves to pinned host RAM while the newest stay on
  the card ([1M context](#1m-context---kv-host)). It takes the exact prompt path on its own (the server refuses
  `--fast-prefill` with it) and works with `--vision` and `--low-ram`. With it, the 3-bit set runs 7 drafts per step without the drafter's copy window, the layout of r2.3; the launcher sets this by itself.
- Faster prompt reading in fast mode: the hyper-connection up-projection keeps its result in 32-bit floats
  before it rounds to 8 bits, and the hyper-connection combine reads and writes memory without filling the cache
  (the same bits). On a 23,560-token prompt, 14,273 tok/s on the 3-bit set and 14,172 on the 4-bit set (r2.3 with
  `--fast-prefill`: 13,830 and 13,676 tok/s, measured in the r2.3 release run). The output
  stays as close to the 16-bit model as r2.3's flag (KL 0.0631 against 0.0628 on the 3-bit set, 0.0403 against 0.0404
  on the 4-bit set; [Accuracy with --fast-prefill](#accuracy-with---fast-prefill)).
- Fixed a rare GPU memory fault with `--fast-prefill`, at any prompt length: an attention kernel read past the end of
  a buffer, and when that buffer ended where its GPU memory mapping ended, the engine stopped with "Memory access
  fault" ([#39](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/39)). The fix does not change the output.

### What changed in r2.3

- Fix for `--prefix-cache` ([issue 37](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/37)): long replies could fall into an endless repeat (for example
  "ualualual...") until `max_tokens`, and a follow-up chat turn could start from a wrong cached state. The cause was
  the recurrent state that the server saves at each 2,048-token block boundary after a speculative-decoding step:
  vLLM's save assumes one state copy per drafted token, while our recurrent layers keep the state in two pages, so
  after some steps the save took the wrong page. r2.3 saves that state from both pages. On the r2.3 image with `--prefix-cache`, 30 long replies on the 4-bit set (up to 48,000 tokens each, 6 at a
  time) and 15 on the 3-bit set (up to 24,000 tokens) ran without a loop. Servers without
  `--prefix-cache` were not affected.
- Faster prompt reading with `--fast-prefill`: the 8-bit matrix products of the prompt pass use larger tiles at
  8,192-token chunks. The results are the same bits as before. On a 23,560-token prompt this saves about 24 ms on
  both weight sets (about 32 ms at 32,768 tokens).
- Faster prompt reading in every mode: the drafter reads the context rows of a prompt chunk in one kernel launch per
  layer instead of one per segment. The results are the same bits as before.
- With `--fast-prefill`, the hyper-connection up-projection and mix between layers also rebuild their normalized
  input from 8-bit codes. In an earlier check on the 3-bit set, this change alone added 0.0010 to KL against the
  16-bit model (paired difference +0.0011 [+0.0003, +0.0018]; r2.2 with `--fast-prefill` measured 0.0617 on 3-bit
  and 0.0385 on 4-bit; KL was not re-measured on the combined r2.3 image). With thinking on, the flag scored GSM8K 93.8 % and HumanEval 94.5 % on the 3-bit set (against 94.0 % and 95.1 % on r2.2 with the flag; 400 and 164 problems) and 94.2 % and 95.7 % on the 4-bit set (against 94.2 % and 98.2 %); on 50 long-context GSM8K prompts (about 23,500 tokens), 94.0 % against 92.0 % on 3-bit and 92.0 % against 94.0 % on 4-bit (no significant difference, every McNemar p >= 0.29).
  Without `--fast-prefill` the output is the same as before.
- Faster decode: the small matrix products of the decode step (up to 128 rows) run on a faster kernel with the same
  results (0.3 to 1.9 % faster at one request in the r2.3 test).
- Faster decode with several requests at once: a new draft-budget allocator shares a 32-row draft budget across
  active requests by drafter confidence instead of giving every request the same fixed draft count. Requests the
  drafter predicts well get more draft tokens and hard requests get fewer. Single-request decode and KV cache size
  are unchanged.
- With 2 requests at once on the 4-bit set, total decode goes from 303.4 to 389.0 tok/s in the r2.3 test (+28.2 %,
  best of 3; [Several requests at once](#several-requests-at-once); without the other decode changes, the draft-cut
  fix alone raised this cell from 306.7 to 368.5 tok/s). The fix is in the draft cut that r2.2 added (the drafter
  drops the rest of a draft once its confidence falls below 0.2).
- With `--prefix-cache`, the fixed save costs decode speed: 1.1 to 2.6 % at 1 to 4 requests at once, measured
  against an r2.3 build without the fix. Without `--prefix-cache`, decode speed is unchanged.
- The speculative-decoding metadata of a step is reused with up to 8 requests at once; r2.2 reused it with one
  request only.
- With `--prefix-cache`, a long prompt stays in the cache after more new prompts: after four on the 3-bit set and
  three on the 4-bit set, against one in r2.2 ([Prefix caching](#prefix-caching)). The KV cache is the same size.
- The launcher publishes the API port on 127.0.0.1 by default. Add `--listen 0.0.0.0 --api-key KEY` to serve other
  machines ([Use the server](#use-the-server)).
- vLLM fixes, backported from upstream vLLM: 17 for 20 security advisories that affect vLLM 0.29, and one for image
  prompts with `--prefix-cache`. The server no longer answers cross-origin browser requests, and some request limits
  are new ([Use the server](#use-the-server), [Image input](#image-input)). The full list is in the
  [release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3).
- KV cache sizes match r2.2 (and are about 1,050 tokens larger on the 3-bit set with no flags or `--fast-prefill`).
  Without flags, 19 full-length replies, 16 greedy replies and 14 structured-output and stop-sequence cases sent one
  at a time had the same token ids on r2.3 as on r2.2 ([Accuracy](#accuracy)).

### What changed in r2.2

- New opt-in flag `--fast-prefill` ([Fast prefill](#fast-prefill-lossy-the-default-since-r24)): prompts in chunks of 8,192 tokens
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

| | Qwen4-35B-A3B 3-bit, 1 card, exact prompt path (r2.2; totals and KV capacity r2.3) | Qwen3.8 Flash Next 3-bit, 2 cards | Qwen3.8-27B 3-bit, 1 card |
|---|---|---|---|
| Decode, 1 request, weighted | 346.3 | 287.2 | 174.3 (262K mode) |
| Total, 4 / 8 requests at once | 567.3 / 813.0 | 552.5 / 712.2 | - |
| Prefill | 64K 10,311 (47,028 tokens) | 64K 8,392 | 2K-64K 3,536-3,856 (long-kv4 mode) |
| KV capacity, tokens | 812,695 (fp8 QSA pages) | about 542K (bf16, 2 cards) | 628,877 (long-kv4 mode) |

## Context and KV cache

Every request can use 262,144 tokens of context on both weight sets, with any of the flags below; with the 3-bit
weights one request can use up to 499,712 tokens. The KV cache uses fp8 QSA pages by default; its size depends on
the flags:

| KV cache in tokens (fp8 QSA pages), as the server log prints it (`GPU KV cache size`) | 3-bit | 4-bit |
|---|---|---|
| No flags (fast prefill), r2.6 | 856,324 | 559,441 |
| No flags, r2.4 release candidate† | 766,365 | 543,371 |
| `--exact-prefill`† | 902,876 | 677,888 |
| `--prefix-cache` (exact prompt path)† | 844,531 | 602,085 |
| `--vision`† | 683,429 (782,988 with `--exact-prefill`) | not measured (562,176 with `--exact-prefill`) |
| Context per request, in every row above | up to 499,712 tokens | 262,144 tokens |

† Measured on the last r2.4 release candidates; compare these rows with each other. The released images from r2.4 on hold more, because two later
changes freed memory on the card. We measured that only for a start without flags. The same goes for the 766,365 and 543,371 tokens elsewhere on this page.

With `--kv-host auto` the attention layers keep a 3-bit KV cache instead: 2,192,889 tokens on the 3-bit set and
1,494,586 on the 4-bit set, with up to 1,046,528 tokens per request ([1M context](#1m-context---kv-host)).

Fast prefill needs more working memory, so the default KV cache is smaller than with `--exact-prefill`. A 250 MiB
4-bit copy of the output head also takes room in the cache; it speeds up decode.

All requests in flight share the cache, and each request also keeps a fixed part for its recurrent state and the
drafter, so the room per request shrinks as more requests run (measured on r2.3 with the exact path):

| Requests in flight | 3-bit: tokens in total | 3-bit: per request | 4-bit: tokens in total | 4-bit: per request |
|---|---|---|---|---|
| 1 | 499,712 | 499,712 | 262,144 | 262,144 |
| 4 | 752,896 | about 188,000 | 531,712 | about 132,000 |
| 8 | 674,560 | about 84,000 | 454,528 | about 56,000 |

One request is capped by `--max-model-len` (499,712 on the 3-bit set, 262,144 on the 4-bit set). A request that does
not fit waits until others finish. The cache is sized at start. The image ships the compiled
kernels of its default settings, so the first start already gets the numbers above, also after an upgrade from an earlier image. A start with changed settings (for
example another `--max-model-len`) compiles while it measures memory and gets a smaller cache the first time
(on r2.3: 697,050 tokens on the 3-bit set and 472,064 on the 4-bit set), which still holds one request at the full limit.
Later starts with the same settings get the full size.
On the 3-bit set we scored the last 256K tokens of a 493,712-token prompt: their
mean negative log-likelihood per token is within 0.005 of the same tokens scored as a prompt of their own (measured
in 64K-token buckets).

## 1M context (`--kv-host`)

With `--kv-host`, one request can use up to 1,046,528 tokens on either weight set, and that is also the default
`--max-model-len` (a `--max-model-len` you give still wins). The flag takes one of two ways to hold the KV cache:

- `--kv-host auto` keeps a 3-bit KV cache for the attention layers on the card, with no host RAM pool. At the 1M
  length the card holds 2,192,889 KV tokens on the 3-bit set (2.10 requests at the full length) and 1,494,586 on
  the 4-bit set (1.43 requests). The cache is lossy: see [Accuracy with `--kv-host auto`](#accuracy-with---kv-host-auto).
  The server refuses it together with `--fast-prefill`, `--extend-cache`, `--prefix-cache` or `--kv bf16`. It
  starts with `--vision`, but we have not measured the two together yet.
- `--kv-host fp8` and `--kv-host <GiB>` are the r2.4 path (r2.4 called it `--kv-host auto`). The KV cache stays in
  8-bit pages and the card keeps the newest blocks; when it runs out, the oldest blocks of a request move to a pool of
  pinned host RAM, and the attention reads them from there over PCIe. `fp8` sizes the pool from the host's free RAM;
  `<GiB>` sets it. With it, the 3-bit set runs 7 drafts per step without the drafter's copy window, the layout of
  r2.3; the launcher sets this by itself.

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --kv-host auto
```

The 1M row on r2.5: one request of 1,045,000 prompt tokens, temperature 0, 512 tokens out,
drafter on.

| 1,045,000-token prompt, `--kv-host auto` | 3-bit | 4-bit |
|---|---|---|
| First token | 142.1 s | 142.2 s |
| Decode, 1 request | 236.7 tok/s | 241.1 tok/s |
| KV cache on the card (`GPU KV cache size`) | 2,192,889 tokens | 1,494,586 tokens |

r2.4 with the host RAM pool (now `--kv-host fp8`), 3-bit, 256 tokens out: first token 145.4 s, decode 269.7 tok/s
(r2.4 release candidate).

### BetterBench: no flags against `--kv-host auto`

BetterBench 26.12.1.1 on r2.5, the method of the [head-to-head](#head-to-head-on-one-r9700),
both servers in one test, `--kv-host auto` at its default length of 1,046,528 tokens per request. Both weight sets ran
at the same time, one on each card of the test machine. `--kv-host auto` reads prompts on the exact path, so prompt
reading and the first token are slower than with fast prefill, the no-flag default.
The eight BetterBench reports behind these tables, two runs per start and weight set on the r2.5 release candidate,
are in [docs/benchmarks/r2.5](../../docs/benchmarks/r2.5/README.md), each with a link that opens it in the browser.

| 3-bit, BetterBench | No flags | `--kv-host auto` | `--kv-host auto` / no flags |
|---|---|---|---|
| Weighted decode, 1 request (tok/s) | 374 | 367 | 0.98x |
| Decode, code (tok/s) | 403 | 392 | 0.97x |
| Decode, reasoning (tok/s) | 257 | 253 | 0.98x |
| Decode, prose (tok/s) | 184 | 185 | 1.01x |
| Decode, json (tok/s) | 644 | 637 | 0.99x |
| Decode, file_edit (tok/s) | 430 | 405 | 0.94x |
| Decode, summarization (tok/s) | 348 | 345 | 0.99x |
| Decode, chat (tok/s) | 336 | 342 | 1.02x |
| Decode, math (tok/s) | 495 | 501 | 1.01x |
| Total, 1 request at once (tok/s) | 306 | 302 | 0.99x |
| Total, 2 requests at once (tok/s) | 428 | 426 | 1.00x |
| Total, 4 requests at once (tok/s) | 582 | 571 | 0.98x |
| Total, 8 requests at once (tok/s) | 827 | 808 | 0.98x |
| Prompt reading, 2K depth (tok/s) | 12,190 | 10,359 | 0.85x |
| Prompt reading, 8K depth (tok/s) | 14,064 | 11,045 | 0.79x |
| Prompt reading, 16K depth (tok/s) | 14,146 | 11,141 | 0.79x |
| Prompt reading, 32K depth (tok/s) | 14,241 | 11,142 | 0.78x |
| Prompt reading, 64K depth (tok/s) | 13,950 | 10,975 | 0.79x |
| First token, 512-token depth (ms) | 64.1 | 72.8 | 1.14x the time |
| KV cache at start (tokens per request) | 855,188 (499,712) | 2,192,889 (1,046,528) | |

| 4-bit, BetterBench | No flags | `--kv-host auto` | `--kv-host auto` / no flags |
|---|---|---|---|
| Weighted decode, 1 request (tok/s) | 359 | 356 | 0.99x |
| Decode, code (tok/s) | 395 | 380 | 0.96x |
| Decode, reasoning (tok/s) | 267 | 273 | 1.02x |
| Decode, prose (tok/s) | 180 | 178 | 0.99x |
| Decode, json (tok/s) | 609 | 606 | 1.00x |
| Decode, file_edit (tok/s) | 362 | 374 | 1.03x |
| Decode, summarization (tok/s) | 326 | 326 | 1.00x |
| Decode, chat (tok/s) | 301 | 325 | 1.08x |
| Decode, math (tok/s) | 464 | 457 | 0.98x |
| Total, 1 request at once (tok/s) | 287 | 292 | 1.02x |
| Total, 2 requests at once (tok/s) | 398 | 399 | 1.00x |
| Total, 4 requests at once (tok/s) | 540 | 523 | 0.97x |
| Total, 8 requests at once (tok/s) | 784 | 752 | 0.96x |
| Prompt reading, 2K depth (tok/s) | 12,244 | 10,434 | 0.85x |
| Prompt reading, 8K depth (tok/s) | 14,068 | 10,916 | 0.78x |
| Prompt reading, 16K depth (tok/s) | 14,057 | 10,991 | 0.78x |
| Prompt reading, 32K depth (tok/s) | 14,170 | 10,995 | 0.78x |
| Prompt reading, 64K depth (tok/s) | 13,871 | 10,866 | 0.78x |
| First token, 512-token depth (ms) | 65.0 | 73.8 | 1.14x the time |
| KV cache at start (tokens per request) | 557,432 (262,144) | 1,494,586 (1,046,528) | |

Weighted decode is the BetterBench combined score for one request
([How we measured these tables](#how-we-measured-these-tables)).

### Host RAM with `--kv-host fp8`

`--kv-host fp8` changes no numbers: with blocks moved to host RAM, the replies had the same tokens and
log-probabilities as the same server without the pool (our r2.4 release check, on both weight sets).

Host RAM for a 1,046,528-token request with `--kv-host fp8` (3-bit; the container's memory limit, measured on the r2.3 image with the
same pool code; your OS needs a few GiB on top):

| Host RAM | Without `--low-ram` | With `--low-ram` |
|---|---|---|
| 32 GB | up to 856,704 tokens (a 30 GiB container refused 1,046,528 at start and named that limit) | 1,046,528 (peak 9.3 GiB) |
| 48 GB or more | 1,046,528 (peak 29.0 GiB) | 1,046,528 |

With 16 GiB and `--low-ram` the start refused 1,046,528 and named 926,256 tokens as the largest that fits. The server
checks the RAM at start and says the largest context that fits when it is short.

Limits of `--kv-host fp8` and `--kv-host <GiB>`:

- Not with `--prefix-cache` (the cache cannot yet hold blocks that live in host RAM) and not with `--kv bf16`; the
  launcher refuses both and says what to do instead.
- One request at the full 1,046,528 tokens fills the pool; other requests wait until it ends.

## Prefix caching

Prefix caching is opt-in: add `--prefix-cache`. When a prompt starts with the same tokens as a recent one (the same system prompt, a conversation that goes on, a document asked about again), the server reuses the cached part and computes only the rest. The cache keeps only recent prompts: with prompts of about 43,000 tokens, a prompt was still reused after four other new prompts of that size on the 3-bit set and after three on the 4-bit set (r2.2: after one; [Known issues](#known-issues)). r2.3 also has an upstream vLLM fix for `--prefix-cache` with `--vision` and two or more images per request ([release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3)). It reuses whole blocks of 2,048 tokens (saved at multiples of 8,192 tokens when a prompt is new, see below):
a 29,000-token prompt sent a second time reuses 24,576 tokens and computes the last 4,424 instead of all 29,000.

A reply after a cache hit is the same as the reply the same server gives to that prompt sent new: we checked tokens
and log-probabilities bit for bit for whole-prompt, mid-prompt and uneven hits on both weight sets.

r2.3 fixes a bug of r2.2 with this flag: long replies could fall into an endless repeat, and a follow-up chat turn
could start from a wrong cached state ([issue 37](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/37)). We tested a follow-up that hits the cache inside an earlier reply on the r2.3 image: 17 long replies were cut just after a cached block (6 on the 4-bit set, 11 on the 3-bit set) and sent again on the same server. All 17 hit the cache and went on with the same first token as the original reply; 11 repeated the next 64 tokens exactly, the others parted after 7 to 52 tokens, and the mean difference in log probability was at most 0.033.

On the 3-bit set, `--prefix-cache --fast-prefill` read a new 43,437-token prompt in 3.74 s against 4.40 s with `--prefix-cache` alone (15 % faster), and a cache hit in 0.55 s against 0.60 s (one run each); the KV cache is about the same (756,021 against 757,865 tokens). On the 4-bit set, three new prompts of 43,307 to 43,437 tokens took 3.74 s with both flags against 4.42 s with `--prefix-cache` alone (median of 3, 15 % faster); the KV cache is the same (515,831 tokens).

When a prompt is new, the server keeps its state only at multiples of 8,192 tokens. A prompt shorter than 8,192
tokens therefore hits the cache only from its third send (a 4,211-token prompt: nothing on the second send, 2,048
tokens on the third), and a 29,000-token prompt reuses 24,576 tokens on its second send and 26,624 from the third.
A chat that grows turn by turn first hits at about its fifth turn (5,308 tokens).

What the flag costs:

- The cache shares the KV pool with the requests, so the pool is smaller than with `--exact-prefill`, which reads
  prompts on the same path: 844,531 tokens on the 3-bit set against 902,876 (6.5 % less), and 602,085 against 677,888
  on the 4-bit set (11.2 % less). The default start holds fewer tokens than both (766,365 and 543,371), because fast
  prefill needs more working memory.
- With the flag the server cuts prompts into chunks at multiples of 2,048 tokens; with `--exact-prefill` alone the cuts
  fall in other places. The sums inside a chunk then run in a different order, so a reply with `--prefix-cache` can
  differ from one with `--exact-prefill` in the last bits of the numbers, as with any change of chunk size.
- Decode with `--prefix-cache` is 1.1 to 2.6 % slower at 1 to 4 requests at once (measured against an r2.3 build
  without the state-save fix). Without `--prefix-cache`, decode speed is unchanged.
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
| KV cache, default start | 766,365 tokens | 543,371 tokens |
| KV cache with `--vision` | 683,429 tokens | not measured |
| KV cache with `--exact-prefill` | 902,876 tokens | 677,888 tokens |
| KV cache with `--vision --exact-prefill` | 782,988 tokens | 562,176 tokens |
| context per request with `--vision` | 499,712 (unchanged) | 262,144 (unchanged) |

Text requests work as before on the same server. An image is resized to at most 3840x2160 (`--vision-max-pixels`
sets a lower limit) and costs about one prompt token per 32x32 pixels: a 1920x1080 screenshot is about 2,000 tokens,
a 3840x2160 one about 8,100. With 8 requests at once, each with up to three images, the card's memory use does not
grow.

Since r2.3 the server refuses a request whose images hold more than about 179 million pixels together before
resizing (vLLM counts 4 bytes per pixel against a limit of 715,827,880 bytes), or whose image downloads add up to more
than 256 MiB. Eight 3840x2160 images hold 66 million pixels. Images must be in a still-image format that Pillow
decodes itself (PNG, JPEG, WebP, GIF, TIFF, BMP and others); EPS and ICNS images are refused.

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
single request. In the r2.3 test, 19 full-length replies, 16 greedy replies and 14 structured-output and stop-sequence cases sent
one at a time had the same token ids on r2.3 as on r2.2. When several requests run at once, greedy replies can vary
with batch composition and arrival order (in any mode, as in vLLM itself), because overlapping requests share kernel
launches and the shared draft budget. With `--fast-prefill`: [Accuracy with --fast-prefill](#accuracy-with---fast-prefill).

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

### QualityBench on one R9700

We ran [QualityBench](https://github.com/launch80/QualityBench) v0.5.0 on the r2.4 3-bit and 4-bit builds and on the
two engines from the [head-to-head](#head-to-head-on-one-r9700), each with its own 4-bit-class weights, on 14 December
2026. Every build ran on its own Radeon AI PRO R9700 at 300 W with the same tasks, settings and tokenizer: thinking off,
greedy decoding, one run per build.

![QualityBench: r2.4 3-bit and 4-bit against Engine A and Engine B on one R9700](../../docs/benchmarks/r2.4/qualitybench/comparison.png)

| Task (items) | r2.4 3-bit | r2.4 4-bit | Engine A | Engine B |
|---|---:|---:|---:|---:|
| GSM8K (1,319) | 93.9 % | 93.9 % | 94.5 % | 94.6 % |
| IFEval, prompt-level strict (541) | 79.9 % | 79.7 % | 79.7 % | 78.6 % |
| MMLU-Pro, fixed subset (1,000) | 78.1 % | 76.9 % | 78.6 % | 77.6 % |
| HumanEval+ (164) | 90.9 % | 89.6 % | 89.0 % | 88.4 % |
| MBPP+ (378) | 77.2 % | 77.2 % | 77.2 % | 77.0 % |
| BFCL, 4 categories (400) | 81.5 % | 82.2 % | 78.8 % | 80.8 % |
| LiveCodeBench v6 (175) | 38.3 % | 36.0 % | 38.3 % | 38.3 % |
| Needle at 32K and 128K (20) | 20/20 | 20/20 | 20/20 | 20/20 |
| Correct answers, 7 scored tasks (3,977) | 3,286 | 3,270 | 3,283 | 3,275 |
| Model memory on the card | 16.4 GiB | 19.4 GiB | 19.8 GiB | 19.4 GiB |

The four builds score the same within the noise of one run. On the questions only one of two builds got right, no
pair differs (two-sided sign test over the same 3,977 questions): 3-bit against Engine A p = 0.92, against Engine B
p = 0.62; 4-bit against Engine A p = 0.52, against Engine B p = 0.84. QualityBench's own `compare` agrees: each r2.4
build passes its per-task threshold (no task more than 2 points lower, or the paired 95 % interval includes zero) on
7 of 7 tasks against both engines.

The 3-bit build takes 16.4 GiB of model memory on the card, 15.6 % less than Engine B and 17.4 % less than Engine A,
and leaves room for 856,324 tokens of KV cache in this run (4-bit: 559,441).

- Memory: r2.4 from vLLM's startup log ("Model loading took"), Engine B from its startup log (static weights,
  experts and vision encoder), Engine A from its published R9700 size (its startup log reports 23.2 GiB including
  buffers). Engine B keeps its token embedding (970 MiB) in host memory; r2.4 keeps it on the card.
- r2.4 ran the release image with its default start command (fast prefill on) and one added flag, `--max-logprobs 64`,
  which QualityBench's perplexity task needs. Perplexity (wikitext-2 / code): 7.10 / 2.710 for 3-bit, 7.11 / 2.696 for
  4-bit. Neither other engine returns the 64 prompt log-probabilities per position that task asks for, so it has no
  numbers for them.
- Engine A ran the 8 short tasks with 16 requests at once on a 16,384-token context, and the needle task on its
  documented single-request 131,072-token setup. Engine B ran its documented single-card setup (4 requests at once).
- With thinking off, QualityBench caps replies at 2,048 tokens (4,096 for LiveCodeBench) and scores a capped reply as
  wrong. That happened on 1 to 7 % of the replies per task in five of the seven tasks, for every build. For GSM8K and
  BFCL, QualityBench notes no capped replies.
- One run per build: a second run would move single scores by a point or two in either direction.
- Reports: QualityBench's own HTML report and results file for all four builds, its comparison of each r2.4 build
  with each other engine, and the comparison picture are in
  [docs/benchmarks/r2.4/qualitybench](../../docs/benchmarks/r2.4/qualitybench/README.md), each with a link that opens
  it in the browser.

## Fast prefill is the default since r2.4

On every weight set the server now reads prompts in fast mode without any flag: 14,007 tok/s (3-bit) and 14,087 tok/s (4-bit) on a
5,905-token prompt (BetterBench, one request), against 10,895 tok/s on the 3-bit set and 10,850 on the 4-bit set with
`--exact-prefill` (measured on the release candidate). To get the
exact output back, start with `--exact-prefill`.

On the 3-bit set we switched after it passed an answer test whose pass marks were written down before the run. Both
servers ran the release candidate, with the same per-item seeds, and every item was scored in both modes:

| Test (3-bit) | Exact | Fast prefill | Pass mark |
|---|---|---|---|
| GSM8K, all 1,319 questions, thinking on | 93.7 % | 94.1 % | not significantly lower (McNemar p < 0.10), and no more than the run-to-run spread + 0.5 points lower |
| HumanEval, all 164 problems, thinking on | 97.0 % | 97.6 % | the same |
| 50 GSM8K questions behind about 23,500 tokens of filler, greedy, thinking off | 92 % | 96 % | accuracy not lower, at least 48 of 50 final answers identical: **48** |
| Needle at 128K and 400K tokens, thinking off | found | found, same answer text | same answer on every item |

Fast mode does change the output. In the same run its text differed from the exact mode on 55 of 64 short GSM8K
prompts (one request, greedy); the scores above show what that did to the answers. KL to the 16-bit
model on the kl-v2 set is 0.0631 with fast prefill against 0.0595 exact (one test; table below).

The 4-bit set did not pass the same test, and fast prefill is still its default: HumanEval 96.3 % exact against
95.7 % fast, one problem past the pass mark, and 45 of 50 long answers identical against the 48 required. GSM8K passed
(93.6 % and 94.1 %). If you want the exact 4-bit output, start with `--exact-prefill`.

Fast mode needs more working memory, so the default KV cache is smaller: 766,365 tokens instead of 902,876 with
`--exact-prefill` on the 3-bit set, and 543,371 instead of 677,888 on the 4-bit set. For the largest KV cache, start with
`--exact-prefill`; prompt reading is then slower (5,905 tokens: 10,895 tok/s instead of 14,007 on the 3-bit set, and
10,850 instead of 14,087 on the 4-bit set; the exact numbers measured on the release candidate). For 1M context add `--kv-host auto` or
`--kv-host fp8`; both take the exact prompt path on their own (the server refuses `--fast-prefill` together with `--kv-host`).

## Fast prefill (lossy, the default since r2.4)

With `--exact-prefill` the server computes the prompt with 16-bit activations in chunks of 2,048 tokens. With fast
prefill (the default, or `--fast-prefill` together with `--prefix-cache`):

- The server reads a prompt in chunks of 8,192 tokens. The GDN layers work through each chunk in passes of 1,024
  rows (exact).
- Activation rows are rounded to 8-bit floating point (E4M3, one scale per row) before the dense matrix products of the
  prompt pass, now also in the shared experts, and the card multiplies in fp8.
- The hyper-connection mix between layers runs in 8 bits, and since r2.3 so do its up-projection and mix inputs.
  Since r2.4 the up-projection keeps its result in 32-bit floats before rounding.
- Attention for prompt rows past the first 2,048 tokens of context multiplies in fp8.

Fast prefill does not touch decode steps. Weighted BetterBench decode in the same run (r2.2): 3-bit 346.3 tok/s without the flag and 345.7 with it, 4-bit 330.3 and 335.0.

The larger chunks need more working memory, and it comes out of the KV cache: 766,365 tokens against 902,876 with
`--exact-prefill` on the 3-bit set, and 543,371 against 677,888 on the 4-bit set. One request can still use 499,712
tokens on the 3-bit set and 262,144 on the 4-bit set.

Fast prefill needs no flag. To turn it off:

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --exact-prefill
```

Prompt speed of r2.3 with and without it, per depth: [Prefill](#prefill). The decode tables under [Speed](#speed) ran without it.

### Accuracy with `--fast-prefill`

kl-v2: 118 chat and agent conversations, 169,310 scored positions, the 64 most likely tokens per position against
a 16-bit reference, 95 % bootstrap intervals over conversations.

| kl-v2, separate runs (not paired) | 3-bit KL to 16-bit | 3-bit same top token | 4-bit KL to 16-bit | 4-bit same top token |
|---|---|---|---|---|
| Exact path (r2.1, no flags) | 0.0593 [0.0537, 0.0652] | 90.65 % | 0.0349 [0.0316, 0.0383] | 92.89 % |
| `--fast-prefill`, r2.2 | 0.0617 [0.0559, 0.0674] | 90.39 % | 0.0385 [0.0349, 0.0424] | 92.53 % |

r2.4 against r2.3, kl-v2 with all three servers in one test (the r2.3 image with r2.4's `--fast-prefill` kernel and
settings mounted):

| kl-v2, one test | 3-bit KL to 16-bit | 3-bit same top token | 4-bit KL to 16-bit | 4-bit same top token |
|---|---|---|---|---|
| Exact path (r2.3, no flags) | 0.0595 | 90.65 % | 0.0347 | 92.92 % |
| `--fast-prefill`, r2.3 | 0.0628 | 90.37 % | 0.0404 | 92.38 % |
| `--fast-prefill`, r2.4 | 0.0631 | 90.32 % | 0.0403 | 92.37 % |
| r2.4 against r2.3 with the flag, paired | +0.00028 [-0.00036, +0.00093] | | -0.00012 [-0.00083, +0.00056] | |

With thinking on, r2.3's flag against r2.4's in one test: GSM8K (400 problems) 94.0 % and 94.0 % on the 3-bit set,
93.2 % and 94.0 % on the 4-bit set; HumanEval (164) 154 and 154 solved on 3-bit, 156 and 161 on 4-bit; 50 long-context
GSM8K prompts (about 23,600 tokens) 94 % and 96 % on 3-bit, 92 % and 94 % on 4-bit. No difference is significant
(every McNemar p >= 0.12).

Turning the flag on in r2.2: 3-bit 0.0593 to 0.0617, 4-bit 0.0349 to 0.0385. KL was not re-measured on the
combined r2.3 image; in an earlier check on the 3-bit set, r2.3's 8-bit hyper-connection change added 0.0010 to
KL (paired +0.0011 [+0.0003, +0.0018]). With thinking on, the flag scored GSM8K 93.8 % and HumanEval 94.5 % on the 3-bit set (against 94.0 % and 95.1 % on r2.2 with the flag; 400 and 164 problems) and 94.2 % and 95.7 % on the 4-bit set (against 94.2 % and 98.2 %); on 50 long-context GSM8K prompts (about 23,500 tokens), 94.0 % against 92.0 % on 3-bit and 92.0 % against 94.0 % on 4-bit (no significant difference, every McNemar p >= 0.29).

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

For evaluations, and to compare output with runs of r2.3 or earlier without flags, start with `--exact-prefill`. The
server log names the path: `Paiton Qwen4-35B-A3B: prefill fast: 8-bit activations in the prompt matrix products, prompt
chunks of 8,192 tokens, lossy` or `Paiton Qwen4-35B-A3B: prefill exact: prompt chunks of 2,048 tokens`.

### Accuracy with `--kv-host auto`

The 3-bit KV cache stores the keys and values of the attention layers in 3 bits, so the output differs from the
8-bit KV pages. kl-v2 on r2.5, all three servers in one test per weight set (118 chat and agent
conversations, 169,310 scored positions, the 64 most likely tokens per position against a 16-bit reference, 95 %
bootstrap intervals over conversations):

| kl-v2, one test | 3-bit KL to 16-bit | 3-bit same top token | 4-bit KL to 16-bit | 4-bit same top token |
|---|---|---|---|---|
| `--exact-prefill` | 0.0595 | 90.64 % | 0.0347 | 92.92 % |
| No flags (fast prefill) | 0.0631 | 90.32 % | 0.0403 | 92.37 % |
| `--kv-host auto` | 0.0677 | 89.96 % | 0.0455 | 91.78 % |
| `--kv-host auto` against `--exact-prefill`, paired | +0.0083 [+0.0073, +0.0091]; -0.69 points [-0.80, -0.56] | | +0.0108 [+0.0099, +0.0118]; -1.14 points [-1.28, -0.98] | |
| `--kv-host auto` against no flags, paired | +0.0046 [+0.0039, +0.0054]; -0.37 points | | +0.0053 [+0.0044, +0.0061]; -0.59 points | |

On top of the exact path, the 3-bit KV cache adds about twice the KL that fast prefill adds: +0.0083 against +0.0036
on the 3-bit set, +0.0108 against +0.0056 on the 4-bit set.

Long prompts, `--kv-host auto` against `--exact-prefill`, scored on the last 2,048 positions of a long prompt:

| Long prompt, last 2,048 positions | 3-bit | 4-bit |
|---|---|---|
| After 32K tokens: same top token / mean negative log-likelihood per token | 96.88 % / +0.0049 | 96.73 % / +0.0016 |
| After 128K tokens: same top token / mean negative log-likelihood per token | 97.51 % / +0.0108 | 97.17 % / +0.0125 |

For the closest output at 1M tokens, use `--kv-host fp8`, which keeps the 8-bit pages and the exact path. With the flag
on, the server log shows `Paiton Qwen4-35B-A3B: --kv-host auto (lossy): 3-bit KV cache on the card, no host pool,
PAITON_FN_QSA_KV_OVERRIDE=kv3c`.

## Low-refusal weights

Two more weight sets run in the same image: `--weights 3bit-lowrefusal` and `--weights 4bit-lowrefusal`. They are the
regular 3-bit and 4-bit weights with most refusals removed. Format, size, context, drafter and compile cache are those
of the regular sets.

Like every weight set, they read prompts in fast mode by default; start with `--exact-prefill` for the exact output
and a larger KV cache.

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
| `--max-model-len N` | 499712 (3-bit), 262144 (4-bit); 1046528 with `--kv-host` | context per request (4,096 up to the default) |
| `--max-num-seqs N` | 16; 8 with `--prefix-cache`, `--extend-cache` or `--kv-host fp8` | requests served at once: 4 to 16, or 4 to 8 with those flags. Values below 4 are refused; a single request runs normally at 4 |
| `--thinking off\|on` | `off` | default for requests that do not set `enable_thinking` |
| `--api-key KEY` | none | require this key |
| `--port P` | 8000 | host port |
| `--listen ADDR` | `127.0.0.1` | script: the host address the port is published on; `0.0.0.0` for every interface (set `--api-key` then) |
| `--gpu N` or `--gpu A,B` | 0 | which R9700 (by PCI address); two numbers start one server on both cards ([Two R9700s](#two-r9700s---gpu-01)) |
| `--tp 2` | off | image: one server on two cards. The script sets it for `--gpu A,B`; without the script, pass both render nodes |
| `--cache DIR` | `~/paiton-models/qwen4-35b` | weights, checksum record and compile caches |
| `--weights-dir DIR` | none | use weights you downloaded yourself (mounted read-only) |
| `--download-only` | | download and check the weights, then exit |
| `--offline` | | use only what is in the cache folder |
| `--no-warm-up` | | skip the start-up requests (the first requests at each count are then slower) |
| `--vision` | off | image input, up to 8 images per request, no video; context as without it; default fp8 KV pages only |
| `--exact-prefill` | off | 2,048-token prompt chunks and 16-bit activations: the exact output, a larger KV cache, slower prompt reading ([Fast prefill](#fast-prefill-is-the-default-since-r24)) |
| `--fast-prefill` | on, except with `--prefix-cache`, `--kv-host` or `--extend-cache` | 8,192-token prompt chunks and 8-bit activations in the prompt pass: 13K+ tok/s prompt processing, output differs slightly, a smaller KV cache ([Fast prefill](#fast-prefill-lossy-the-default-since-r24)) |
| `--prefix-cache` | off | reuse the cached part of a prompt that starts like a recent one; prompts take the exact path unless you add `--fast-prefill` ([Prefix caching](#prefix-caching)) |
| `--kv-host auto\|fp8\|GiB` | off | `auto`: a 3-bit KV cache for the attention layers on the card, lossy; not with `--fast-prefill`, `--extend-cache`, `--prefix-cache` or `--kv bf16`. `fp8` or a size in GiB: older KV blocks in pinned host RAM (the r2.4 path); not with `--prefix-cache` or `--kv bf16`. Each sets `--max-model-len` to 1046528 unless you give one ([1M context](#1m-context---kv-host)) |
| `--vision-max-pixels N` | 8294400 | largest image after resizing (65,536 up to 3840x2160); needs `--vision` |
| `--dry-run` | | script: print the docker command, start nothing; image: print settings and the vLLM command |

The image refuses values outside these ranges, and any other vLLM option, because we did not measure them.

Without the script, the same server starts with (replace the render node with your card's):

```bash
docker run --rm -it --device /dev/kfd --device /dev/dri/renderD128 \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g /dev/dri/renderD128) --ipc host -p 127.0.0.1:8000:8000 -v ~/paiton-models/qwen4-35b:/models/cache \
  ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6 --weights 3bit
```

On two cards (replace both render nodes with your cards'):

```bash
docker run --rm -it --device /dev/kfd --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g /dev/dri/renderD128) --ipc host -p 127.0.0.1:8000:8000 -v ~/paiton-models/qwen4-35b:/models/cache \
  ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6 --weights 3bit --tp 2
```

## Known issues

- The image ships the compiled graphs of
  `--kv-host auto` and `--kv-host fp8` at their default length, so their first start compiles no graph. Another
  `--max-model-len` with `--kv-host` compiles 2 graphs (about 13 s) the first time; later starts reuse them.
- Under heavy host memory pressure from other programs, output can pause for seconds: the driver evicts the GPU
  queues. We measured pauses of up to 79 s under a synthetic load on the test machine. A fix is planned for the next
  release.
- With `--prefix-cache`, the server keeps the state of a new prompt only at multiples of 8,192 tokens. A prompt
  shorter than that is reused only from its third send: a 4,211-token prompt reused nothing on its second send and
  2,048 tokens on its third; a 10,500-token prompt reused 8,192 tokens on its second send, and a 29,000-token prompt
  24,576 tokens on its second send and 26,624 on its third. A chat that grows turn by turn first hits the cache
  at about its fifth turn (5,308 tokens).
- Keep the card dedicated to the server: a step that mixes a new prompt chunk with decoding requests uses about
  0.3 GiB (`--exact-prefill`) to 0.4 GiB (fast prefill, the default) of temporary GPU memory above what vLLM reserves at start. That
  fits in the card's remaining headroom when nothing else shares the GPU (same as in r2.2).
- The prefix cache keeps only recent prompts and drops the one used longest ago first. With prompts of about 43,000 tokens, a prompt was still reused after four other new prompts of that size on the 3-bit set, but not after five; on the 4-bit set after three, but not after four (the same with `--fast-prefill`; r2.2: after one, not after two). A reused prompt took 0.60 to 0.62 s instead of about 4.4 s (without `--fast-prefill`). Agent loops and chats that resend their latest prompt keep their hits.
- On the 3-bit set, fast prefill (the default) together with `--vision` keeps about 0.65 GiB more GPU memory after the first
  image requests. We have not seen an error from it, and we're looking into it.
- With `--prefix-cache` and `--fast-prefill` together the server keeps prompt chunks of about 2,048 tokens, as with
  `--prefix-cache` alone, so prompts are read slower than with the default start. The 8-bit matrix products stay on.
- With thinking off by default, a request that sets `reasoning_effort` in `chat_template_kwargs` without
  `enable_thinking` is refused with HTTP 400 ("conflict thinking settings"). Send both together, for example
  `{"enable_thinking": true, "reasoning_effort": "high"}`, or start the server with `--thinking on`.
- With the drafter on, a long greedy reply (temperature 0) can part from the reply without the drafter after some
  tokens, because checking the drafted tokens computes in a different order than plain decoding.
- With `--prefix-cache`, replies can differ from a server with `--exact-prefill` in the last bits of the numbers,
  because the flag cuts prompts into chunks at multiples of 2,048 tokens. Greedy replies can then part after some
  tokens.
- A start with changed settings (another `--max-model-len`, `--kv bf16`) first compiles kernels for about
  5 to 6 minutes and gets a smaller KV cache that first time; later starts reuse the cache folder.
- A 493,712-token prompt on the 3-bit set gets its first token after about 65 s (measured with r1) (about 7,600 tokens per second;
  about 8,100 at 250,000 to 330,000 tokens; single runs). If the host compacts its memory during a long prompt, the
  card pauses for a few seconds (seen once, 6.5 s).
- Greedy output (temperature 0) is reproducible for one request at a time. When several requests run at once, a
  greedy reply can vary with batch composition and arrival order (in any mode, as in vLLM itself), because
  overlapping requests share kernel launches and the shared draft budget splits differently as requests join and
  leave.
- On two cards only the default start is measured: `--gpu 0,1` with `--weights 3bit` or `--weights 4bit`. The
  other flags are refused there ([Two R9700s](#what-does-not-run-on-two-cards-yet)).
- On two cards the server keeps about 30 GiB in host RAM. Two cards on a 32 GB machine are not tested.
- Both cards must stay dedicated to the server, as one card must on a one-card start.

## Upcoming

- The KV cache back to its full size with `--fast-prefill`.
- Prefix caching on by default (today it is opt-in with `--prefix-cache`).
- Faster prompt reading with `--exact-prefill`, faster decode, and a shorter time to the first token.
- Prefix-cache hits for prompts shorter than 8,192 tokens on their second send.
- `--kv-host` together with `--prefix-cache`; the KV pool on disk.
- `--kv-host auto` together with `--fast-prefill`.
- More context per user.
- Session hibernation: park a conversation and resume it later from RAM or NVMe.
- Prefix caching, `--exact-prefill` and `--kv-host` on two cards.
- A larger window per request on two cards.

## Files

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6` @ `sha256:885b6f71e66e9e093ea9201f485da95afdadc783fbcbd8465a2512e4340c056a`.
  The r2.5 image (`...-20261217-r2.5` @ `sha256:08fd90bb6c78761f464cf74ea4bb2f5bbcbfe620c629aa2af44324a4696dcab8`), the r2.4 image (`...-20261214-r2.4` @ `sha256:691e3974f1b1cb2952cd3e0027ccb7c999a5dc2ad03466efd2e1b37d4c14d0d6`), the r2.3 image (`...-20261211-r2.3` @ `sha256:b2546799380b254547b0abdec47e877b67c4e8202d0c598f79b6cd1d36a7c95f`), the r2.2 image (`...-20261209-r2.2` @ `sha256:4b8ff5dc753a85f8522e4ca92b4af70f7e88c84c6126c2129a9c24882ea89fac`), the r2.1 image (`...-20261207-r2.1` @ `sha256:0601358229e3de4587b623fb3f59b17fc3a944cbf40b3f508cb4ce6364bc281d`) and the r1 image (`...-20261205-r1` @ `sha256:b88fe0129663b84c96869429ef3f0548ed0b70f7b15c569884b4e2be07d45e14`) stay available.
- 3-bit weights: [EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4),
  revision 21ea0b3a79cc62a98a3959e019b34c88ca2a1880.
- 4-bit weights: [EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4),
  revision fcad171cd554981fdcef9f191dec4e61b624604b.
- Low-refusal weights: [EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal),
  revision main; [EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal),
  revision main.
- Paiton-Q4-35B-Draft: inside the image.
- License: Apache 2.0 for the weights, like the base model.
