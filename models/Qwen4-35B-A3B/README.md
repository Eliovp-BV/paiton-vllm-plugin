# Qwen4-35B-A3B on one R9700

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one AMD Radeon AI PRO R9700 (32 GB), served by vLLM
0.29 on ROCm 10 with the Paiton plugin and our own HIP kernels. It is regular vLLM with a plugin, not a custom engine.
There are two weight sets in one container image, and our drafter Paiton-Q4-35B-Draft is on by default. Image input is
opt-in with `--vision`. Prefix caching is opt-in with `--prefix-cache`: a prompt that starts like a recent one reuses the cached part. With the opt-in `--fast-prefill` the server reads prompts of about 6,000 to 24,000 tokens at
13,461 to 13,830 tokens per second on both weight sets, at the cost of a smaller KV cache ([Fast
prefill](#fast-prefill-opt-in-lossy)).

| Weight set | Decode, 1 request, weighted | Total, 4 / 8 requests at once | Prefill with `--fast-prefill`, 8K / 32K depth (5,906 / 23,560 tokens) | Closeness to the 16-bit model | Download |
|---|---|---|---|---|---|
| 3-bit (default) | 346.3 tok/s* | 567.3 / 813.0 tok/s | 13,663 / 13,830 tok/s | KL 0.059 | 41.2 GB |
| 4-bit | 330.3 tok/s* | 517.2 / 747.3 tok/s | 13,461 / 13,676 tok/s | KL 0.035 | 44.6 GB |

\* Measured on r2.2; r2.3 is 0.3 to 1.9 % faster at one request in the r2.3 test ([Several requests at once](#several-requests-at-once)).

The fastest start, from a checkout of this repository:

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh
```

The first start downloads the 3-bit weights (41.2 GB) into `~/paiton-models/qwen4-35b` and checks every file
against its checksum. Later starts reuse them. Before it takes requests the server answers a short set of
start-up requests (1 to 8 at once), so the first real requests run at full speed; it is ready when it prints
`Paiton Qwen4-35B-A3B: ready on port 8000`, and `docker ps` then shows the container as healthy. The server answers
on this machine only (127.0.0.1); to serve other machines, see [Use the server](#use-the-server).

[Which flags](#which-flags) · [Which command](#which-command-do-i-run) · [Requirements](#requirements) · [Use the server](#use-the-server) ·
[Speed](#speed) · [Context](#context-and-kv-cache) · [Prefix caching](#prefix-caching) · [Image input](#image-input) · [Accuracy](#accuracy) ·
[Fast prefill](#fast-prefill-opt-in-lossy) · [Options](#options) ·
[Known issues](#known-issues) · [Upcoming](#upcoming) · [Files](#files)

## Which flags?

Every flag is off by default; add it to the start command. Values are 3-bit / 4-bit. Prompt reading is the
BetterBench prefill sweep at its 8K, 16K and 32K depths (prompts of 5,906 to 23,560 tokens), lowest to highest.

| Flags | Prompt reading, 6K-24K tokens (tok/s) | KV cache (tokens) | Host RAM | Output | Pick this for |
|---|---|---|---|---|---|
| none | 10,468-10,536 / 10,393-10,451 | 812,695 / 582,656 | 32 GB (about 25 GiB in use)¹ | the same tokens as r2.1 for one request | chat, code and tools |
| `--fast-prefill` | 13,663-13,830 / 13,461-13,676 | 646,686 / 421,840 | 32 GB (about 25 GiB in use) | lossy: replies differ slightly (r2.2 KL to the 16-bit model 0.0617 / 0.0385 instead of 0.0593 / 0.0349; r2.3 adds +0.0010 on 3-bit, no significant change on GSM8K or HumanEval) | new long prompts: documents, code bases |
| `--prefix-cache` | not measured | 757,865 / 515,831 | 32 GB (about 25 GiB in use)¹ | a reply after a cache hit is the same as for the prompt sent new; it can differ from a server without the flag in the last bits | repeated prefixes: agent loops, long chats |
| `--prefix-cache --fast-prefill` | 12,470-12,616 / 12,244-12,426 | 756,021 / 515,831 | 32 GB (about 25 GiB in use)¹ | lossy, as `--fast-prefill` (KL not measured) | prompts that come back; faster than `--prefix-cache` alone² |
| `--vision` | not measured | 701,294 / 476,160 | 32 GB (about 27 GiB in use)¹ | adds image input, up to 8 images per request | images in the prompt |
| `--low-ram` | not measured | 811,634 / 582,656 | 16 GB (about 5 GiB in use)³ | the same tokens as without it; decode 5 to 8 % slower⁴ | 16 to 24 GB of host RAM |
| `--low-ram --fast-prefill` | not measured | 645,636 / 420,836 | 16 GB (about 5 GiB in use)³ | lossy, as `--fast-prefill`; decode speed not measured | 16 to 24 GB of host RAM and long prompts |

¹ Measured on the r2.1 image, the `--prefix-cache` rows on the r2.3 image. In the r2.3 tests the server used at most 25.2 GiB of host RAM on both weight sets, without flags and with `--fast-prefill`, `--prefix-cache` or both; r2.2 in the same tests used the same within 0.1 GiB.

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
| Long prompts that come back (agents, a document asked about again) | `--prefix-cache` | a prompt that starts like a recent one reuses the cached part; a smaller KV cache (6.7 % on the 3-bit set, 11.5 % on the 4-bit set) ([Prefix caching](#prefix-caching)) |
| The most accurate answers | `--weights 4bit` | 4-bit, drafter on, 262,144-token window |
| Thinking on by default | `--thinking on` | the model's own thinking default for requests that do not set it |
| Fewer refusals | `--weights 3bit-lowrefusal` or `--weights 4bit-lowrefusal` | the same model with most refusals removed ([Low-refusal weights](#low-refusal-weights)) |
| The fastest prompt processing (13K+ tok/s), output slightly different | `--fast-prefill` | 3-bit: 13,663 tok/s at the 8K depth (5,906 tokens), 4-bit: 13,461; the KV cache shrinks to 646,686 tokens (from 812,695) on the 3-bit set and to 421,840 (from 582,656) on the 4-bit set ([Fast prefill](#fast-prefill-opt-in-lossy)) |
| Images in the prompt | `--vision` | image input, up to 8 images per request ([Image input](#image-input)) |
| The second R9700 in the machine | `--gpu 1` | the same server on the next card (cards are counted by PCI address) |
| Requests from other machines | `--listen 0.0.0.0 --api-key KEY` | the API on every network interface of the host, with a key ([Use the server](#use-the-server)) |

Add `--dry-run` to any command to print the docker command without starting anything. To see the settings and
the vLLM command the image would run, pass the options to the image itself:
`docker run --rm ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3 --dry-run --weights 4bit`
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

## Speed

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

### What changed since r2.2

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
| Total, 4 / 8 requests at once | 567.3 / 813.0 | 552.5 / 712.2 | - |
| Prefill | 64K 10,311 (47,028 tokens) | 64K 8,392 | 2K-64K 3,536-3,856 (long-kv4 mode) |
| KV capacity, tokens | 812,695 (fp8 QSA pages) | about 542K (bf16, 2 cards) | 628,877 (long-kv4 mode) |

## Context and KV cache

Every request can use 262,144 tokens of context on both weight sets, with any of the flags below; with the 3-bit
weights one request can use up to 499,712 tokens. The KV cache uses fp8 QSA pages by default; its size depends on
the flags:

| KV cache in tokens (fp8 QSA pages), as the server log prints it (`GPU KV cache size`) | 3-bit | 4-bit |
|---|---|---|
| No flags | 812,695 (r2.2 811,634, r2.1 688,562) | 582,656 (r2.1 464,896) |
| `--fast-prefill` | 646,686 (r2.2 645,636) | 421,840 |
| `--prefix-cache` | 757,865 | 515,831 |
| `--prefix-cache --fast-prefill` | 756,021 | 515,831 |
| `--vision` | 701,294 | 476,160 |
| Context per request, in every row above | up to 499,712 tokens | 262,144 tokens |

Want faster prefill (13K+)? Your KV cache shrinks to 646,686 tokens (from 812,695) on the 3-bit set and to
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

- The cache shares the KV pool with the requests, so the pool is smaller: 757,865 tokens on the 3-bit set
  against 812,695 without the flag (6.7 % less), and 515,831 against 582,656 on the 4-bit set
  (11.5 % less).
- With the flag the server cuts prompts into chunks at multiples of 2,048 tokens (without it at about 2,041, as in
  r2.1). The sums inside a chunk then run in a different order, so a reply with `--prefix-cache` can differ from one
  without it in the last bits of the numbers, as with any change of chunk size.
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
| KV cache without `--vision` | 812,695 tokens | 582,656 tokens |
| KV cache with `--vision` | 701,294 tokens | 476,160 tokens |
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

## Fast prefill (opt-in, lossy)

By default the server computes the prompt with 16-bit activations in chunks of 2,048 tokens. With `--fast-prefill`:

- The server reads a prompt in chunks of 8,192 tokens. The GDN layers work through each chunk in passes of 1,024
  rows (exact).
- Activation rows are rounded to 8-bit floating point (E4M3, one scale per row) before the dense matrix products of the
  prompt pass, now also in the shared experts, and the card multiplies in fp8.
- The hyper-connection mix between layers runs in 8 bits, and since r2.3 so do its up-projection and mix inputs.
- Attention for prompt rows past the first 2,048 tokens of context multiplies in fp8.

The flag does not touch decode steps. Weighted BetterBench decode in the same run (r2.2): 3-bit 346.3 tok/s without the flag and 345.7 with it, 4-bit 330.3 and 335.0.

Want faster prefill (13K+)? Your KV cache shrinks to 646,686 tokens (from 812,695) on the 3-bit set and to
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
| `--fast-prefill`, r2.2 | 0.0617 [0.0559, 0.0674] | 90.39 % | 0.0385 [0.0349, 0.0424] | 92.53 % |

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
| `--listen ADDR` | `127.0.0.1` | script: the host address the port is published on; `0.0.0.0` for every interface (set `--api-key` then) |
| `--gpu N` | 0 | which R9700 (by PCI address) |
| `--cache DIR` | `~/paiton-models/qwen4-35b` | weights, checksum record and compile caches |
| `--weights-dir DIR` | none | use weights you downloaded yourself (mounted read-only) |
| `--download-only` | | download and check the weights, then exit |
| `--offline` | | use only what is in the cache folder |
| `--no-warm-up` | | skip the start-up requests (the first requests at each count are then slower) |
| `--vision` | off | image input, up to 8 images per request, no video; context as without it; default fp8 KV pages only |
| `--fast-prefill` | off | 8,192-token prompt chunks and 8-bit activations in the prompt pass: 13K+ tok/s prompt processing, output differs slightly, a smaller KV cache ([Fast prefill](#fast-prefill-opt-in-lossy)) |
| `--prefix-cache` | off | reuse the cached part of a prompt that starts like a recent one; 6.7 % less KV cache on the 3-bit set, 11.5 % on the 4-bit set ([Prefix caching](#prefix-caching)) |
| `--vision-max-pixels N` | 8294400 | largest image after resizing (65,536 up to 3840x2160); needs `--vision` |
| `--dry-run` | | script: print the docker command, start nothing; image: print settings and the vLLM command |

The image refuses values outside these ranges, and any other vLLM option, because we did not measure them.

Without the script, the same server starts with (replace the render node with your card's):

```bash
docker run --rm -it --device /dev/kfd --device /dev/dri/renderD128 \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g /dev/dri/renderD128) --ipc host -p 127.0.0.1:8000:8000 -v ~/paiton-models/qwen4-35b:/models/cache \
  ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3 --weights 3bit
```

## Known issues

- With `--prefix-cache`, the server keeps the state of a new prompt only at multiples of 8,192 tokens. A prompt
  shorter than that is reused only from its third send: a 4,211-token prompt reused nothing on its second send and
  2,048 tokens on its third; a 10,500-token prompt reused 8,192 tokens on its second send, and a 29,000-token prompt
  24,576 tokens on its second send and 26,624 on its third. A chat that grows turn by turn first hits the cache
  at about its fifth turn (5,308 tokens).
- Keep the card dedicated to the server: a step that mixes a new prompt chunk with decoding requests uses about
  0.3 GiB (no flags) to 0.4 GiB (`--fast-prefill`) of temporary GPU memory above what vLLM reserves at start. That
  fits in the card's remaining headroom when nothing else shares the GPU (same as in r2.2).
- The prefix cache keeps only recent prompts and drops the one used longest ago first. With prompts of about 43,000 tokens, a prompt was still reused after four other new prompts of that size on the 3-bit set, but not after five; on the 4-bit set after three, but not after four (the same with `--fast-prefill`; r2.2: after one, not after two). A reused prompt took 0.60 to 0.62 s instead of about 4.4 s (without `--fast-prefill`). Agent loops and chats that resend their latest prompt keep their hits.
- On the 3-bit set, `--fast-prefill` together with `--vision` keeps about 0.65 GiB more GPU memory after the first
  image requests. We have not seen an error from it, and we're looking into it.
- With `--prefix-cache` and `--fast-prefill` together, the start banner says "prompt chunks of 8,192 tokens", but
  the server keeps chunks of 2,048 tokens (as with `--prefix-cache` alone), so prompts are read slower than with
  `--fast-prefill` alone; the 8-bit paths stay on.
- With thinking off by default, a request that sets `reasoning_effort` in `chat_template_kwargs` without
  `enable_thinking` is refused with HTTP 400 ("conflict thinking settings"). Send both together, for example
  `{"enable_thinking": true, "reasoning_effort": "high"}`, or start the server with `--thinking on`.
- With the drafter on, a long greedy reply (temperature 0) can part from the reply without the drafter after some
  tokens, because checking the drafted tokens computes in a different order than plain decoding.
- With `--prefix-cache`, replies can differ from a server without the flag in the last bits of the numbers, because
  the flag cuts prompts into chunks at multiples of 2,048 tokens (without it: about 2,041). Greedy replies can then
  part after some tokens.
- A start with changed settings (another `--max-model-len`, `--kv bf16`) first compiles kernels for about
  5 to 6 minutes and gets a smaller KV cache that first time; later starts reuse the cache folder.
- A 493,712-token prompt on the 3-bit set gets its first token after about 65 s (measured with r1) (about 7,600 tokens per second;
  about 8,100 at 250,000 to 330,000 tokens; single runs). If the host compacts its memory during a long prompt, the
  card pauses for a few seconds (seen once, 6.5 s).
- Greedy output (temperature 0) is reproducible for one request at a time. When several requests run at once, a
  greedy reply can vary with batch composition and arrival order (in any mode, as in vLLM itself), because
  overlapping requests share kernel launches and the shared draft budget splits differently as requests join and
  leave.

## Upcoming

- The KV cache back to its full size with `--fast-prefill`.
- Prefix caching on by default (today it is opt-in with `--prefix-cache`).
- Faster prefill without `--fast-prefill`, and faster decode.
- Prefix-cache hits for prompts shorter than 8,192 tokens on their second send.
- An opt-in flag for contexts up to 1 million tokens on one card, with the KV cache of older tokens kept in host
  memory (RAM, later disk).
- More context per user.
- Session hibernation: park a conversation and resume it later from RAM or NVMe.

## Files

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3` @ `sha256:b2546799380b254547b0abdec47e877b67c4e8202d0c598f79b6cd1d36a7c95f`.
  The r2.2 image (`...-20261209-r2.2` @ `sha256:4b8ff5dc753a85f8522e4ca92b4af70f7e88c84c6126c2129a9c24882ea89fac`), the r2.1 image (`...-20261207-r2.1` @ `sha256:0601358229e3de4587b623fb3f59b17fc3a944cbf40b3f508cb4ce6364bc281d`) and the r1 image (`...-20261205-r1` @ `sha256:b88fe0129663b84c96869429ef3f0548ed0b70f7b15c569884b4e2be07d45e14`) stay available.
- 3-bit weights: [EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4),
  revision 21ea0b3a79cc62a98a3959e019b34c88ca2a1880.
- 4-bit weights: [EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4),
  revision fcad171cd554981fdcef9f191dec4e61b624604b.
- Low-refusal weights: [EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal),
  revision main; [EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal),
  revision main.
- Paiton-Q4-35B-Draft: inside the image.
- License: Apache 2.0 for the weights, like the base model.
