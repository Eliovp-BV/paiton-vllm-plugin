# Qwen3.8 release reference

Start with the [quickstart](README.md#pick-how-to-run-it) to pick the weights and mode and launch the current image.
This page holds detailed measurements and advanced setup. Earlier releases are in the [history](HISTORY.md).

- [Release notes of the current image](#release-notes-2-december-2026); earlier ones are in the [history](HISTORY.md#earlier-release-notes)
- [Existing Hugging Face cache](#already-in-the-hugging-face-cache)
- [GPU and memory controls](#gpu-context-and-memory-controls)
- [Long context and prefix caching](#long-context-200k-and-220k)
- [Coding mode (`--mode long-kv4`)](#coding-mode), [RAM and SSD cache tiers (`--extend-cache`)](#cache-tiers),
  [524,288 tokens (`--mode long-512k`)](#mode-long-512k) and
  [system-memory options](#system-memory-and-experimental-options)
- [Vision measurements](#images-and-vision)
- [3-bit weights and quality](#faster-decode-and-prefill-3-bit-w3a4-weights-optional)
- [4-bit KV cache](#more-context-capacity-4-bit-kv-cache)
- [Optional n-gram co-drafting](#faster-agentic-coding-decode-n-gram-co-drafting-opt-in)
- [Benchmark results](#current-benchmark-results)
- [Native serving without DFlash2](#native-serving)
- [Earlier releases and comparisons](HISTORY.md)

The older `run-rocm10.sh` commands on this page choose 3-bit when `PAITON_W3ROT_DIR`
is set and MXFP4 otherwise. The quickstart's `run-mxfp4.sh` and `run-3bit.sh`
select the weight mode explicitly. Since image r6 the launcher serves the 3-bit weights only: MXFP4 runs on image r5
with the launcher of the r5 tag ([how](README.md#mxfp4-on-r5)).

<a id="release-notes-2-december-2026"></a>

### Release notes: 2 December 2026 (image r8, current)

The image `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm102-vllm032-20261202-r8` (`sha256:fef7eb581183deda93187741642dc639e5509c461c82fd194e1d279f1110c463`) is r7 plus four layers: two Python files
for the API server, the kernels and adapter for new 3-bit weights, a compile-cache seed with their graphs, and an
updated adapter file. Base
image, vLLM and launch settings are r7's: for every documented mode the launcher builds the same Docker command for r8
as for r7, apart from the image. New 3-bit weights, in
a format with one bit shared by 8 weights, come closer to the 16-bit model and read prompts 2.5 to 3.0 % faster. The
API server keeps the token ids of recent long prompts, so in an agent conversation at about 200K tokens a follow-up
turn gets its first token after 0.79 s instead of 1.20 s. The new weights are in a new Hugging Face repository,
[EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4). The
7 November weights still run on r8.

New 3-bit weights:

- New 3-bit format, W3SB, for the projections that take rotated inputs (MLP gate/up, attention q/k/v, Gated DeltaNet
  `in_proj`). Each weight is h · (2q + b): q is a 3-bit value from −4 to 3, b is one bit shared by 8 neighbouring
  weights, and h is one BF16 step per output row. That is 3.125 bits per weight, the same as before, and the download
  stays at 9.56 GB. MLP down, attention o_proj and Gated DeltaNet out_proj keep INT3 with one BF16 scale per 128
  inputs.
- The weights come from a GPTQ run for the new format, followed by the three scale distillations of the earlier
  updates, on their data. The agent trajectories now leave out the one that quotes GPL-2.0 code.
- New kernels: a decode GEMV for the new format, and a prefill GEMM that adds the products of 3-bit codes and 4-bit
  activations in integers and applies the scales once per 128-element group. The image has a compile-cache seed with
  their graphs, so the first start on an empty cache takes 90 to 96 s (r7: 93 to 102 s).
- The 7 November weights run on r8 with the same kernels as on r7. With them, r8 gives r7's greedy answers
  for the 32 release prompts and the 16 agent prompts.

Faster API server for long prompts:

- Prompt token ids are cached. vLLM tokenizes the whole prompt for every request, and chat and agent clients send the
  whole conversation again each turn; at 311K tokens of text that took 0.55 to 0.67 s per request. The API server now
  keeps the token ids of its last four long prompts. When a new prompt starts with more than half of a stored one, the
  server reuses the stored ids up to the last special token both prompts share (for example `<|im_start|>`) and
  tokenizes only the rest: 7 to 10 ms at 311K tokens. A cut at a special token gives the same ids as a full encode.
  Prompts under 64K characters, and requests that need offsets or truncation, take vLLM's own path. The cache holds
  about 8 MB per stored prompt at 200K tokens.
- The detokenizer starts from a short end of the prompt. vLLM started each request's detokenizer by decoding the
  whole prompt, so the first output token waited for that decode. r8 starts it from the last few prompt tokens, the
  rule upstream vLLM adopted in pull request 67153 (after the vLLM version in this image). Clients that send token
  ids get this part too.
- Both parts are on by default. `PAITON_TOKCACHE=0` in front of the launch command turns them off; the launcher
  passes it on to the container. `PAITON_TOKCACHE=check` also encodes every long prompt in full, compares the ids and
  logs the result in the server's `[paiton.tokcache]` lines; it is slower and meant for checking.

Existing installs: run `git pull`, then download the new 3-bit weights (9.56 GB) from
[EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4)
(revision `f02c4a0d59703039a7208ea542120b12c50188f1`) as in the guide, and run `sha256sum -c SHA256SUMS`. The image is r7 plus four layers,
about 320 MB unpacked: two Python files for the API server, the kernels and adapter for the new weights, the
compile-cache seed, and an updated adapter file. With r7 on the machine, Docker downloads only those. The new weights need r8: with `--image` set
to r7 or older, the launcher stops and says so. The 7 November weights (repository
[EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4),
revision `aee42dfdb78e851462743120a575bf2d6f7b9882`) run on r8 and on the older images. The SSD tier keeps one folder
per image under `$PAITON_CACHE_DIR/kv-disk`, so r8 starts with an empty SSD cache; the r7 folder stays until you
delete it.

Accuracy of the new weights against the 7 November weights:

| Measured | 7 November weights | New weights |
| --- | ---: | ---: |
| KL divergence to bf16, decode / prefill (115 held-out texts, emulated) | 0.0677 / 0.0821 | 0.0617 / 0.0773 (−8.8 / −5.8 %) |
| Top-1 agreement with bf16, decode / prefill | 89.56 / 88.41 % | 90.17 / 88.77 % |
| GSM8K / HumanEval / MMLU-Pro, served | 95.7 / 94.5 / 79.8 % | 95.8 / 94.5 / 80.0 % |
| Five 131K-token documents, served, `--mode long-kv4`, NLL per position bucket | | better in 8-32K and 64K+, equal in the other three |
| SWE-bench Verified, 80 held-out tasks, solved (same image) | 47 | 46 and 49 (two runs) |

The task scores and the 131K check were measured with the launch settings of image r6 (BF16 output head), the same
for both columns; no task score changed significantly (every p ≥ 0.85). SWE-bench ran with the same tasks, agent
settings (mini-swe-agent, 250-step limit, temperature 0.7) and image for both columns. Paired per task, the new weights
solve as many as the 7 November weights (p 1.00 and 0.80), and their two runs differ from each other by 3 tasks.

Speed. Every run below used R9700 cards at 300 W and a fresh server, in mirrored order (old, new, new, old). Each
number is the mean of the two runs per image; the gap is the largest difference between the two runs of one image.
Per draft step means the server's decode time divided by its draft steps.

The token-id cache, measured with the 7 November weights on both images (r8 without the new kernels against r7, two
cards):

| r8 against r7 | Change | Gap |
| --- | ---: | ---: |
| `--mode long-kv4`, agent conversation at about 200K tokens, first token of a follow-up turn (mean of 24 turns) | 34.1 % faster (0.79 against 1.20 s) | 2.3 % |
| The same conversation, all 25 turns end to end | 7.7 % faster (105.3 against 114.1 s) | 0.5 % |
| Chat request at 199,679 tokens on a cache hit, 1 output token | 49.9 % faster (0.43 against 0.86 s) | 10.8 % |
| The same request sent as token ids | 14.3 % faster | 5.7 % |
| Two conversations of about 100K tokens taking turns, first token of a follow-up turn | 25.1 % faster | 2.5 % |
| `--mode long-512k`, chat at about 311K tokens, first token of a follow-up turn (one card) | 38.9 % faster (1.15 against 1.89 s) | 4.2 % |
| `--mode long-512k`, 300K / 500K-token prompt asked again, first token | 6.3 / 7.4 % faster | 2.0 % |

The new weights and kernels, measured on r7 with the same kernel layer (new weights against the 7 November weights,
one card):

| New weights against the 7 November weights | Change |
| --- | ---: |
| Prompt reading, 2K / 8K / 32K / 56K tokens | 2.5 / 3.0 / 2.5 / 2.5 % faster |
| `--mode long-512k`, reading a new 300K / 500K prompt | 1.5 / 1.1 % faster |
| One request, decode per draft step and tokens per second | the same (0.0 % and +0.3 %) |
| Four and eight requests, decode per draft step when both draft the same number of tokens | the same within 0.5 % |
| Four requests, one prompt per batch, 512 tokens each, tokens per second | 11.7 % more |
| Eight requests, one prompt per batch, 512 tokens each, tokens per second | 2.2 % fewer |
| `--mode long-kv4`, agent conversation at about 200K tokens, decode per draft step | 0.4 % slower |

Both together on the release image, r8 with the new weights against r8 with the 7 November weights, one card, mirrored
order. The 7 November arm ran on r8 without the new kernel layer; with those weights, r8 gives the same tokens either
way.

| r8, new weights against the 7 November weights | Change | Gap |
| --- | ---: | ---: |
| `--mode long-kv4`, agent conversation at about 200K tokens, first token of a follow-up turn, mean / median of 24 turns | 1.0 % slower / 2.4 % faster (0.792 / 0.618 against 0.784 / 0.632 s) | 0.5 % |
| The same conversation, all 25 turns end to end | 3.1 % faster (101.8 against 105.1 s) | 0.1 % |
| The same conversation, server decode per draft step | 0.4 % slower | 0.0 % |
| Chat request at 199,679 tokens on a cache hit, 1 output token | 0.6 % faster | 0.5 % |
| Prompt reading, 2K / 8K / 32K / 56K tokens | 2.7 / 3.0 / 2.8 / 2.8 % faster | 0.6 % |
| One request, 32 prompts greedy: decode per draft step / tokens per second | 0.4 % slower / 0.2 % fewer | 0.1 % |
| RAM tier, 120,001-token prompt asked again after eviction, first token (mean of 16) | 3.0 % slower (0.312 against 0.303 s) | 3.2 % |
| RAM tier, first read of a 120,001-token prompt | 1.7 % faster | 0.2 % |
| Start until ready, warm compile cache, `--mode long-kv4` | the same (101.2 s) | 1.0 % |

The RAM tier change is smaller than the gap between the two runs of one image. On r7 the same comparison measured
22 ms; a kernel profile found the same time per call for every kernel, so we see no clear change there.

With several requests, tokens per second depend on how many drafted tokens the weights accept. The DFlash2 drafter
drafts longer when it is accepted more, so a step takes longer and carries more tokens. The new weights accept more
on some prompts and fewer on others, which gives the +11.7 % and −2.2 % above. The SSD tier, `--vision` and start
until ready are within ±2 % of r7. One request at a time, the 16 agent prompts and draft acceptance with the
7 November weights are r7's; the API server uses the same memory as on r7. In the 200K agent conversation, the
server's decode time per draft step is 0.2 % higher with the token-id cache: the GPU idles less between turns, and
with a 0.4 s pause before each turn it is the same as on r7. Timed at the client as total time minus first-token
time, r8 looks 10 % slower at 200K, because on r7 the first token arrives late and the next tokens follow in a burst.

Same answers: each image gave the same tokens in both of its runs, for every request set. With the 7 November
weights, r8 gives r7's greedy tokens for the 32 release prompts, the 16 agent prompts, the 32 vision prompts, the
long-kv4 agent replays, the cache-hit against cold-read probes, every RAM tier, SSD tier and 512K request and the
512K chat turns. With `PAITON_TOKCACHE=check`, 111 requests gave the same ids from the cache as from a full encode.
With the new weights, the release image gives the same greedy tokens as the new kernels on r7 for the 32 release
prompts, the 16 agent prompts, the 32 `--vision` prompts and the image and chat probes, and the same 25 replies in
both runs of the 200K conversation. With four requests in flight and free admission order the answers can differ
from run to run, on r7 as well.

Known issues: every server prints `[paiton] install_attn_config_hook failed: AttributeError(...)`
at start, as r7 does; it is harmless.

Limits: one card type (R9700). Needles, long coding sessions and vision accuracy were not re-run with the new weights,
and their greedy outputs differ from the 7 November weights. The token-id cache needs text prompts that grow from
turn to turn, as in chat and agent use; a client that sends token ids gets only the detokenizer part.

### Release notes: 30 November 2026 (image r7)

The image `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm102-vllm032-20261130-r7` (`sha256:ed4d41a714f57b9ce9144b5700c4a5f010d7fd312e524950409579b456e63a6b`) is r6 plus one
layer of 0.5 MB with two kernel changes. Base image, vLLM, weights and launch settings are r6's: for every documented
mode the launcher builds the same Docker command for r7 as for r6, apart from the image. Update this repository to get
the launcher that selects r7; with r6 on the machine Docker downloads only the new layer.

- 3-bit decode with several requests at once: the small side projection in the 3-bit layers uses the multi-row kernel
  once a decode step carries 16 or more rows. r6 used the one-row kernel there.
- 4-bit KV cache attention, decode: for its most common launch shape the kernel unpacks each tile of 4-bit keys once
  and shares it through on-chip memory, where r6 unpacked it three times. The output is bit-identical to r6's kernel.
- 5 files differ from r6: one Python adapter, the KV4 policy, the two KV4 libraries and their manifest. File modes and
  every other library are r6's. The server log shows the new KV4 variant (`kv4t-decode-iu8-kpre-klds3-gprev-wkldsk-law1`)
  in its `[paiton.kv4]` line.
- The SSD tier keeps one folder per image under `$PAITON_CACHE_DIR/kv-disk`, so r7 starts with an empty SSD cache and
  fills it again. The r6 folder stays until you delete it.

Measured against r6 with the 3-bit weights on one R9700 at 300 W, a fresh server for every run, in the order r6, r7,
r7, r6. Each number is the mean of the two runs per image; per draft step is the server's decode time divided by its
draft steps.

| Measured, r7 against r6 | Change | Gap between the two runs of one image |
| --- | ---: | ---: |
| Four requests at once, greedy, decode per draft step | 1.12 % faster | 0.05 % |
| Eight requests at once, greedy, decode per draft step | 2.01 % faster | 0.05 % |
| Eight requests at once, greedy, tokens per second at the client | 2.22 % more | 0.04 % |
| Four requests of 8K tokens at once, decode tokens per second | 1.41 % more | 0.07 % |
| Eight requests of 8K tokens at once, decode tokens per second | 2.77 % more | 0.04 % |
| `--mode long-kv4`, agent conversation at about 200K tokens, decode per draft step | 1.58 % faster | 0.04 % |

- One request at a time, prompt reading from 2K to 56K tokens, short agent conversations, `--vision`, the RAM tier and
  `--mode long-512k` run as fast as on r6. In the SSD tier the first token after a 128K restore came after 1.78 s
  against 1.75 s, about the gap between two r6 runs of that test (1.74 and 1.77 s).
- Start until ready is r6's: 90 to 93 s in default mode, 106 to 108 s with `--vision`, 90 to 91 s in
  `--mode long-512k`.
- Draft acceptance is r6's (3.814 tokens per draft for one greedy request). The greedy answers are r6's for the 32
  release prompts, the 16 agent prompts, the 16 vision prompts, the long-kv4 agent replays, the cache-hit against
  cold-read probes and every RAM tier, SSD tier and 512K request. With several requests in flight and free admission
  order the answers can differ from run to run, on r6 as well: at four requests of 32K tokens r7 gave 2 to 3 different
  answers per request over 11 runs, r6 gave 2 to 4, and every answer r7 gave also came from r6.

<a id="release-notes-24-november-2026"></a>

### Release notes: 24 November 2026 (image r6)

The image `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm102-vllm032-20261124-r6` (`sha256:e96b59ecd4de5fd27859469f99e2d90393561dcfcd53ccdd197d87bc6f10555a`) moves the
27B to a new base: AMD's `rocm/vllm` image, pinned by digest
`sha256:380efeed0d5fa65fc044253adc1ce53a04907d1202b30fb36e175370ee39a003`, with ROCm 10.2.0, vLLM 0.32.0, PyTorch
2.14.0 and Python 3.14. r5 ran on ROCm 10.0, vLLM 0.29 and Python 3.12. The 3-bit weights are r5's (revision
`aee42dfdb78e851462743120a575bf2d6f7b9882`), so there is nothing new to download. Update this repository to get the
launcher that selects r6; `--dry-run` prints the full Docker command.

- The native libraries are r5's, rebuilt for the new base; the MXFP4 module keeps r5's device code. One native
  library is new: the 19 bookkeeping kernels that vLLM's model runner calls on every step (input preparation, block
  tables, slot mapping, sampler bookkeeping) run as native HIP instead of Triton. They give the same results as the
  Triton kernels: 0 mismatches in 14,361 launches compared side by side.
- r6 serves the 3-bit weights only; its release checks ran with them. The launcher refuses `run-mxfp4.sh`,
  `--weights mxfp4` and `run-rocm10.sh` without `PAITON_W3ROT_DIR`, and names the r5 tag. MXFP4 runs on image r5 with
  the launcher of that tag ([how](README.md#mxfp4-on-r5)). This launcher also refuses r5 and the earlier images; they
  run the same way ([run an earlier release](HISTORY.md#run-an-earlier-release)).
- A prefix-cache hit reuses more of the cached prompt in more modes. vLLM drops the last block from every prefix-cache
  hit when the server runs a drafter of the EAGLE kind (1,600 tokens on vLLM 0.32, 800 on 0.29), because such a
  drafter's cache entry at one position also depends on the next token. The DFlash2 drafter computes each position's
  entry from the target model's hidden state at that position alone, so it does not need the drop. r5 turned the drop
  off in `--mode long-kv4` without the cache tiers. r6 also turns it off with the RAM and SSD tiers
  (`--host-cache-gib`, `--extend-cache`) and in `--mode long-512k`; `--dry-run` shows it as
  `"disable_eagle_block_drop": true` in `--speculative-config`. With `--vision` the drop stays on, as on r5, because
  that case was not measured without it; `--mode long` (FP8 cache) also keeps it.
- vLLM 0.32 refuses a request with HTTP 400 when its `cache_salt` contains `/`, `@`, `\` or NUL or is longer than 128
  characters; r5 accepted those. At start the server log warns "no KV cache group could be identified as the draft
  model's". That warning is expected and harmless.
- The server log also has the line `[paiton] install_attn_config_hook failed: AttributeError(...)`. That hook sets
  attention tile sizes for the AITER version of r5; the AITER of the new base does not have the function it replaces,
  so the server runs AITER's own settings. Every r6 number on this page was measured that way.
- [N-gram co-drafting](#faster-agentic-coding-decode-n-gram-co-drafting-opt-in) (`PAITON_NGRAM_CODRAFT=1`) is not
  available on r6 yet: the mode only starts on the vLLM files it was reviewed against, and those are vLLM 0.29's. The
  launcher prints a note and does not pass the variable on. The mode runs on r5 with the launcher of the r5 tag.

Measured against r5 with each server on one R9700 at 300 W and a fresh server for every run, mirrored over two cards:
on the first card r5 ran first, on the second card r6 ran first. A cell with two numbers gives the first card,
then the second. Per draft step is the server's decode time divided by its draft steps, so it does not depend on how
many tokens each step accepted. The agent rows replay recorded agent conversations turn by turn, one conversation at a
time. The cache tier rows ran in `--mode long-kv4`.

| Measured, r6 against r5 | First card / second card |
| --- | ---: |
| `--mode long-kv4`, agent conversation at about 200K tokens, decode per draft step | 12.8 / 12.2 % faster |
| `--mode long-kv4`, short agent conversations, decode per draft step | 2.68 / 2.73 % faster |
| `--mode long-kv4 --vision`, decode per draft step | 0.78 / 0.92 % faster |
| One request, greedy, decode per draft step | 0.47 / 0.43 % faster |
| Four requests at once, greedy, decode per draft step | 0.13 / 0.18 % faster |
| 16 agent prompts of about 10K tokens, one request, decode per draft step | 0.37 / 0.41 % faster |
| Prompt reading at about 2K, 8K, 32K and 56K tokens, tokens per second | 0.05 to 0.41 % faster |

| Measured | r5 | r6 |
| --- | ---: | ---: |
| Start until ready, warm compile cache, default mode | 117 to 136 s | 93 to 96 s |
| The same with `--vision` | 156 / 156 s | 112 / 115 s |
| Start until ready: SSD tier, RAM tier, `--mode long-512k` | 128 / 125, 129 / 132, 125 / 123 s | 105 / 102, 109 / 113, 115 / 94 s |
| RAM tier (`--host-cache-gib 32`): first token of a 120,001-token prompt asked again after eviction | 1.12 / 1.10 s (118,400 tokens from RAM) | 0.34 / 0.33 s (120,000 tokens from RAM) |
| SSD tier (`--extend-cache disk`): first token after a restart, 32K conversation plus a question | 1.12 / 1.12 s (30,400 tokens reused) | 0.62 / 0.60 s (32,000 tokens reused) |
| The same with a 64K / 128K conversation | 1.14 / 1.13 and 1.77 / 1.76 s | 1.10 / 1.12 and 1.74 / 1.75 s |
| `--mode long-512k`: first token of a 300K-token prompt asked again with 400 more tokens | 1.55 / 1.52 s | 1.51 / 1.49 s |
| The same with a 500K-token prompt | 2.37 / 2.33 s | 2.34 / 2.25 s |
| Reading a new prompt: 120K (RAM tier), 300K and 500K (`--mode long-512k`) | 39.98 / 39.76, 147.19 / 146.84, 338.23 / 335.07 s | 39.54 / 39.27, 146.51 / 146.27, 336.93 / 335.58 s |
| Decode per draft step with the RAM and SSD tiers | 28.15 / 27.64 ms | 27.90 / 27.38 ms |

- At about 200K tokens the first token of an agent turn came after 4.22 / 4.18 s on average, against 4.24 / 4.22 s on
  r5. On short agent turns it reaches the client 1 to 2 ms later: r6's replies open with a tool call more often, and
  the tool parser holds the stream until the call is complete.
- Draft acceptance is the same: 3.814 and 3.810 tokens per draft for one greedy request. With the cache tiers both
  images write the same text.
- The cache-hit gains come from the drop: the RAM and 32K SSD rows reuse 1,600 more tokens of the stored prompt, so
  the request recomputes 1,600 fewer. Reading a new prompt takes as long as on r5; the 500K read on the second card is
  the one cold row where r6 is behind (335.58 against 335.07 s), and on both cards the second run of that row was the
  faster one.
- A greedy answer from a cache hit equals a cold read of the same prompt for the 32K and 64K SSD restores, 4 of 4 RAM
  re-asks and 2 of 2 512K re-asks. The 128K SSD restore and its cold twin differ from token 29 (on r5 they agree): the
  restored request and the cold read split the prompt into prefill chunks at different places, which changes the
  rounding. Earlier images show the same effect (r2 on a 128K prefix hit without the tiers, also from token 29), and
  both texts are valid outputs of the model.

Limits: one card type (R9700) and one conversation at a time in the agent replays. The numbers come from two release
candidates with r6's runtime files on an earlier build of the same AMD base image (the same ROCm, vLLM and PyTorch
versions; r6's base is built from the released ROCm 10.2 packages). The first candidate gave the decode, prompt,
replay, vision and default start rows, the second, which adds r6's launcher and cache tier change, the cache tier and
512K rows. r6 itself, the second candidate's runtime files on the final base, then ran against that candidate on one
card in the order candidate, r6, r6, candidate: 32 greedy prompts, 16 agent prompts and 16 vision prompts gave the same
tokens, and decode per draft step, prompt reading and the 200K agent replay stayed within 0.3 % of the candidate in
both directions.

<a id="release-notes-23-november-2026"></a>

### Release notes: 23 November 2026 (image r5)

The image `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm10-vllm029-20261123-r5` (`sha256:9c28a28e336a5b359a147d2d19e9981fab560755a6db64f51b367974abedf121`) is the 19 November
r4 image with the vLLM scheduler file changed, plus the two files that record its checksum. The native libraries,
weights, modes, limits and default settings are those of r4. Update this repository to get the launcher that selects it.

- In `--mode long-kv4` the next turn of a conversation resumes closer to the end of the previous prompt. vLLM drops the
  last 800-token unit from every prefix-cache hit when the server runs a drafter of the EAGLE kind, because such a
  drafter's cache entry at one position also depends on the next token. The DFlash2 drafter computes each position's
  entry from the target model's hidden state at that position alone, so it does not need the drop. On r5 the launcher
  turns it off (it adds `PAITON_PC_DFLASH_NO_DROP=1`, which `--dry-run` shows), and a follow-up turn resumes at the
  last 800-token boundary of the previous prompt instead of one unit before it.
- Measured on one R9700 at 300 W with SWE-bench agent conversations replayed turn by turn (the server writes each
  reply, the recorded tool output follows), in the order r4, r5, r5, r4 with a fresh server each time. In a conversation
  at about 199K tokens of context, a follow-up turn re-reads 448 tokens of the previous prompt instead of 1,162, and its
  first token comes after 1.07 and 1.08 s (median of the two r5 servers) instead of 1.59 and 1.56 s. In three shorter
  conversations (prompts of 1.7K to 16.6K tokens) a turn re-reads 407 tokens instead of 1,154, and all 141 follow-up
  turns hit the cache instead of 135. Greedy answers from the cache equal a cold read at 6 of 8 points on both images.
- Draft acceptance was 3.92 tokens per draft against 3.99 on r4. The replies are the server's own and differ between the
  images after a few turns, so this is not a paired number: with four conversations at once (the 199K one and the three
  short ones) the two r5 servers gave 3.95 and 4.08, the two r4 servers 3.99 and 3.32. Those four-conversation runs had
  no errors. On r5 every follow-up turn hit the cache and re-read 377 to 444 tokens instead of 1,053 to 1,237, and the
  long conversation's median first-token time was 1.70 and 1.49 s against 2.57 and 2.36 s.
- The switch is on for text requests in `--mode long-kv4` without the RAM or SSD cache tiers. With `--vision`,
  `--extend-cache` or `--host-cache-gib`, in `--mode long-512k` and in the other modes, r5 runs as r4: those cases were
  not measured with the switch. In the 65K mode the four greedy chats of the release check gave the same tokens on r4
  and r5, and `PAITON_NGRAM_CODRAFT=1` arms on r5. Task scores were not rerun for r5.

<a id="release-notes-19-november-2026"></a>

### Release notes: 19 November 2026 (image r4)

The image `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm10-vllm029-20261119-r4` (`sha256:e43170cdfd93526f5141b82e57e4e22cdd734dc62c94704b8cc30f533015ab17`) is the 18 November
r3 image with two Python files of the n-gram co-drafting mode changed. The native libraries, weights, modes, limits and
default settings are those of r3. Update this repository to get the launcher that selects it.

- `PAITON_NGRAM_CODRAFT=1` works again. In the r1, r2 and r3 images the mode never started: it checks that the vLLM
  files it hooks into are the versions it was reviewed against, and its record of one file was out of date, so it stayed
  off without an error. The record now matches the image; the changed lines of that file were reviewed first.
- With the mode on, the server logs its decision once at start: `[paiton.ngram_codraft] {"armed": true, ...}`. If the
  mode cannot run, the log says `WARNING [paiton.ngram_codraft] PAITON_NGRAM_CODRAFT=1 is set, but n-gram co-drafting
  is OFF (<reason>)` and the server decodes with DFlash2 alone.
- With the mode off (the default), r4 gives the same tokens as r3 at the same speed: 32 of 32 prompts identical, 177.9
  against 177.3 tok/s at one request.
- The mode helps little on this image: greedy agent requests decode 1.9 % faster, sampled agent requests (temperature
  1.0) 4.9 % slower, and chat and short prompts do not change. Table and advice:
  [n-gram co-drafting](#faster-agentic-coding-decode-n-gram-co-drafting-opt-in).

Task scores were not rerun for r4: its native code is r3's, and with the mode off its output is r3's token for token.

<a id="release-notes-18-november-2026"></a>

### Release notes: 18 November 2026 (image r3)

The image `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm10-vllm029-20261118-r3` (`sha256:c2b1fefa491e3187171b90f6e80af105c110258a65fe15ed9b7c026827e4bf1c`) is the 7 November r2
image with three native libraries rebuilt: the 3-bit GEMMs, the 4-bit KV cache attention of `--mode long-kv4` and the
GDN verify step of speculative decoding. On r3 the launcher also verifies the drafted tokens as one block. The
weights, every mode's context, cache and request limits, and the environment switches of r2 are unchanged. Update this
repository to get the launcher that selects it; `--dry-run` prints the full Docker command.

- The 3-bit prompt GEMMs pick their tile height from the prompt length. A short prompt reads faster: the first token of a
  112 to 523-token prompt comes 4 to 17 % sooner (62.5 ms instead of 75.3 ms at 134 tokens), a 29K-token prompt reads at
  4,096 instead of 4,051 tok/s.
- `--mode long-kv4` reads long prompts with a new attention kernel for the 4-bit cache: a new 120K-token prompt gets its
  first token in 39.9 s instead of 41.1 s, a 228K-token prompt in 98.7 s instead of 103.0 s.
- The GDN verify step of the 65K mode runs the retuned kernel: one request decodes 32 prompts at 164.0 instead of 162.2
  tok/s, eight requests one prompt at 523.3 instead of 516.6 tok/s. Two and four requests decode at the same speed.
- Speculative decoding checks the tokens the drafter proposes as one block instead of one at a time
  (`"rejection_sample_method": "block"` in `--speculative-config`, every mode). Both rules keep the model's output
  distribution; the block rule accepts more draft tokens when a request is sampled. At temperature 1.0 one request
  accepts 4.3 % more draft tokens per step and decodes 3.2 % faster (166.9 instead of 161.8 tok/s on 32 prompts), four
  requests 2.0 % faster. At the server's default sampling (temperature 0.7) the gain is small: on r2, 1.2 % more accepted tokens and
  0.8 % faster, inside the run-to-run noise.
  Greedy requests (temperature 0) give the same tokens at the same speed. `--image` with an earlier image keeps
  token-wise verification.
- Greedy output is identical to r2, token for token, on 20 short prompts, the 120K and 228K-token prompts and the
  one-prompt decode runs; each of 32 further prompts gave a reply of the same length.

Table and method: [history](HISTORY.md#image-r3). Task scores on r3 (thinking on, the model's default sampling, the same questions and seeds as the r2
run): GSM8K 96.0, HumanEval 95.7, MMLU-Pro 79.8, against 95.8, 97.0 and 79.5 on r2. No difference is significant (exact
McNemar p 0.62 or higher); these runs used token-wise verification. With block verification the task scores did not
change significantly either: at temperature 1.0 on r2, GSM8K 95.8 against 96.1, HumanEval 92.1 against 94.5 and MMLU-Pro
83.0 against 82.8 on 893 questions (p 0.29 or higher), and on r3 HumanEval with two more seed sets, 95.7 against 95.1
and 96.3 against 96.3. The MXFP4 weights give the same output on r3 as on r2 and decode slightly faster
(76.3 against 75.8 tok/s).

Runtime cache: give r3 its own `PAITON_CACHE_DIR` (`runtime-cache/qwen38-rocm10-20261118` in the quickstart). The first
start fills it: 185 s until ready with the 3-bit weights (r2: 186 s), 221 s with MXFP4 (r2: 220 s).

<a id="release-notes-7-november-2026"></a>

### Release notes: 7 November 2026 (image r2; new 3-bit weights)

The image `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm10-vllm029-20261107-r2` (`sha256:efe8c3f3242330009822e97afa10c10fb4a83ec250eb5e5468abc6a6650278c8`) is the 5 October r1
image plus native kernels and one fix. Every mode's context, cache and request limits are unchanged. Update this repository
to get the launcher that selects it; `--dry-run` prints the full Docker command.

Native kernels: the DFlash2 drafter's attention, its fp8 cache write and its output heads, and parts of the 3-bit
model's GDN and gate paths run on Paiton's own HIP kernels instead of Triton kernels. Each decode step is
about 3.5 % cheaper and the drafter's acceptance is unchanged (32 prompts), so overall speed is about the same to
slightly faster, for the 3-bit and the MXFP4 weights. The arithmetic is not bit-identical to r1, so greedy text can
differ after some tokens.
Each piece has an environment switch in the image (`PAITON_DFA_NATIVE`, `PAITON_DFH_NATIVE`, `PAITON_DFV_NATIVE`,
`PAITON_W3_GDN_LEAN`, `PAITON_W3F_GATE_QUANT`, `PAITON_W3F_QK_ROPE`, `PAITON_W3F_DRAFT_CONV`); setting one to `0` restores the
previous kernel for that piece.

Fix for `prompt_logprobs`: on r1, a 3-bit request with `prompt_logprobs` sent the whole prompt through the speculative
verify head, which ran out of GPU resources and stopped the server (and would have returned approximate values). r2 uses
the exact output head for those logprobs; the verify head still serves decoding.

New 3-bit weights (Hugging Face revision `aee42dfdb78e851462743120a575bf2d6f7b9882`): see the [quickstart](README.md) for the measured
changes. Download them again; the earlier revisions stay downloadable.
8 November: the full 500-task SWE-bench Verified run of these weights on r2 solved 323 (24 October weights 284, p 0.0006;
16-bit model 390); on the 250 tasks held out from training, 165 against 134 (p 0.0002). Table and caveats in the
[quickstart](HISTORY.md#3-bit-weights-fewer-agent-loops).

Runtime cache: give r2 its own `PAITON_CACHE_DIR` (`runtime-cache/qwen38-rocm10-20261107` in the quickstart).

Earlier images stay runnable with `--image` and keep their behaviour. See [Run an earlier release](README.md#run-an-earlier-release).

Release notes of earlier images and launcher updates are in the [history](HISTORY.md#earlier-release-notes).

### Download without the `hf` command

`pip install --user huggingface_hub` puts the `hf` command in `~/.local/bin`, which some shells do not search. The
Python package downloads the same pinned revisions into the same folders. Set the `PAITON_*_DIR` variables from the
[guide](README.md#download-the-weights) first. Target and drafter:

```bash
python3 -c 'import os; from huggingface_hub import snapshot_download as get
get("unsloth/Qwen3.8-27B-NVFP4", revision="f0b7c9e722f5565102fff8481c99e4d86ae099c7", local_dir=os.environ["PAITON_TARGET_DIR"])
get("tcclaviger/Qwen3.8-27B-DFlash2-FP8", revision="ee0cb26a8279b7910cc28d82a8a3e15e4728d56f", local_dir=os.environ["PAITON_DRAFT_DIR"])'
```

The optional 3-bit weights:

```bash
python3 -c 'import os; from huggingface_hub import snapshot_download as get
get("EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4", revision="f02c4a0d59703039a7208ea542120b12c50188f1", local_dir=os.environ["PAITON_W3ROT_DIR"])'
```

### Already in the Hugging Face cache

If you previously ran `hf download` without `--local-dir`, select the Hub cache
that contains both pinned snapshots. The following **65K Docker command** mounts
the entire cache read-only and selects the snapshots inside it, preserving their
links to `blobs/`. It starts the 65K mode with MXFP4 weights and
the same settings as the launcher; only the weight paths differ. The three
`PAITON_W3_*=0` variables switch off the image's 3-bit path and the two
`PAITON_KV4*=0` variables its 4-bit KV cache, as the launcher does without
`PAITON_W3ROT_DIR`. For the 3-bit weights, the long-context mode or `--vision`, use
the launcher instead. It cannot use Hub-cache snapshots: it needs standalone target
and draft folders ([First download](README.md#model-weights-and-existing-downloads) or
[Already in a local folder](README.md#model-weights-and-existing-downloads)), plus the
[3-bit folder](README.md#optional-3-bit-w3a4-weights) for the 3-bit weights.

For a cache on another drive, replace the first export with
`export HF_HUB_CACHE="/absolute/path/to/your/hub-cache"`.

```bash
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}}"
export PAITON_CACHE_DIR="$PWD/runtime-cache/qwen38-rocm10-20261005"
mkdir -p "$PAITON_CACHE_DIR"

docker run --rm --name paiton-qwen38-65k-cached --network host \
  --device /dev/kfd --device /dev/dri --group-add video --ipc=host \
  --mount "type=bind,src=$HF_HUB_CACHE,dst=/hf-hub,readonly" \
  --mount "type=bind,src=$PAITON_CACHE_DIR,dst=/cache" \
  -e HF_HUB_OFFLINE=1 \
  -e PAITON_W3_DECODE=0 -e PAITON_W3_PREFILL=0 -e PAITON_W3_A4=0 \
  -e PAITON_KV4=0 -e PAITON_KV4_CAPACITY=0 \
  -e ROCR_VISIBLE_DEVICES -e HIP_VISIBLE_DEVICES -e CUDA_VISIBLE_DEVICES \
  ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm10-vllm029-20261004-r1@sha256:6a97d65fda17c1c48b36d3423c6f3709bd65a3849227e45a8a24a552d4c81b9d \
  serve /hf-hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/f0b7c9e722f5565102fff8481c99e4d86ae099c7 \
  --tokenizer /hf-hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/f0b7c9e722f5565102fff8481c99e4d86ae099c7 \
  --served-model-name Qwen3.8 \
  --host 127.0.0.1 \
  --port 18982 \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 65536 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 4096 \
  --kv-cache-dtype fp8 \
  --kv-cache-memory-bytes 6535819798 \
  --gpu-memory-utilization 0.98 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --language-model-only \
  --safetensors-load-strategy lazy \
  --attention-backend PDK \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64], "pass_config": {"fuse_norm_quant": true, "fuse_act_quant": true}}' \
  --speculative-config '{"method":"dflash","model":"/hf-hub/models--tcclaviger--Qwen3.8-27B-DFlash2-FP8/snapshots/ee0cb26a8279b7910cc28d82a8a3e15e4728d56f","num_speculative_tokens":7,"draft_tensor_parallel_size":1,"attention_backend":"TRITON_ATTN","max_model_len":65536,"disable_padded_drafter_batch":true,"draft_sample_method":"greedy"}' \
  --mamba-cache-mode align \
  --mamba-cache-dtype bfloat16 \
  --mamba-ssm-cache-dtype float16 \
  --no-async-scheduling \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --override-generation-config '{"temperature": 0.7, "top_p": 0.95, "top_k": 20}' \
  --seed 42
```

Both snapshots must be complete; a different cached revision is not selected
implicitly. If one is missing, run the corresponding pinned `hf download`
command from [First download](README.md#model-weights-and-existing-downloads) **without `--local-dir`** to fill
your configured Hub cache, then retry this command. Do not mount only a linked
snapshot at `/models/target` or `/models/draft`: that can break its blob links.
[Cache layout and path guide](../../docs/MODEL_WEIGHTS.md).

## GPU, context, and memory controls

Context is **not compiled into the image**: `--context` sets both the target and
DFlash draft limits at startup, and above 65,536 tokens it selects the long-context
mode. The limit includes input and generated tokens. A larger
limit still requires sufficient cache and VRAM; it does not guarantee useful
model quality at that length.
The checkpoint's configured ceiling is 262,144 tokens: the 3-bit weights serve it
(`--mode long`); with the MXFP4 weights the largest serving limit tested here is **220,000**.
`--mode long-512k` (experimental, 3-bit weights) goes to 524,288 with the model's official long-context scaling;
see [below](#mode-long-512k).

The launcher exposes `/dev/kfd` and all of `/dev/dri`, adds the `video` group,
and uses host IPC (with a disk cache tier, a private IPC namespace; see [Cache tiers](#cache-tiers)).
Select the GPU with your usual ROCm environment variables.
For example, if the R9700 is ROCm GPU 1:

```bash
export ROCR_VISIBLE_DEVICES=1
bash models/Qwen3.8-MXFP4-DFlash2/run-rocm10.sh
```

By default the launcher runs the server on exactly one GPU: the first qualified R9700 it finds, or the one given with
`--devices N` (`--list-gpus` prints the numbers, render devices and PCI addresses). A `HIP_VISIBLE_DEVICES` /
`ROCR_VISIBLE_DEVICES` environment is forwarded as before and replaces the automatic choice (not together with
`--devices`).

The launcher forwards your `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` and
`CUDA_VISIBLE_DEVICES` values unchanged. If a variable is unset on the host, it
is also unset in the container, overriding the image's default. The launcher
does not force a GPU index or UUID. An explicitly empty mask remains empty;
it does not mean "show all GPUs".

On Linux, `ROCR_VISIBLE_DEVICES` also filters ROCr tools such as `rocminfo`;
`HIP_VISIBLE_DEVICES` applies at the HIP layer. If you set both, HIP indices refer
to the GPUs remaining after the ROCr filter. Check any existing exports before
launching: setting both variables to `1` does not necessarily select the second
physical card. Leave unused variables unset; don't assign empty strings.
These controls do not make unsupported GPU architectures compatible with this image.

For a GPU shared with a desktop, start with the smaller preset:

```bash
bash models/Qwen3.8-MXFP4-DFlash2/run-rocm10.sh \
  --profile desktop
```

This selects 32,768 tokens, one scheduled request, 1,024-token prefill chunks,
smaller graph captures, and a 2 GiB KV allocation. It is a starting point
for sharing VRAM, not a guarantee against memory exhaustion. The unchanged
benchmark presets reserve a fixed KV pool and target a dedicated GPU.

Customize the limits without rebuilding or downloading another image:

```bash
bash models/Qwen3.8-MXFP4-DFlash2/run-rocm10.sh \
  --profile desktop --context 16384
```

Setting memory utilization switches to automatic KV sizing unless you explicitly
provide `--kv-cache-memory-bytes`. Lowering context alone does **not** reduce a
fixed KV allocation. `--kv-cache-memory-bytes auto` also enables automatic sizing.
Automatic profiling can leave insufficient cache for the requested context in
this runtime; startup reports the required and available cache sizes.
Use `--dry-run` to inspect the complete Docker command, or `--help` for all options.
Customized settings are separate from the benchmark configuration below.

With the 3-bit weights, the 65K mode gives most of the memory they free to the KV
cache: 8,859,648,000 bytes with the default 4-bit cache (393,216 tokens in vLLM's
startup log) or 9,381,235,631 bytes (250,578 tokens) with `--kv-cache fp8`,
against 6,535,819,798 bytes (174,634 tokens) for MXFP4. Under full load, peak VRAM
was 31.8 GiB with the 4-bit cache and 31.6 GiB with the FP8 cache, with no
out-of-memory errors. An explicit `--kv-cache-memory-bytes` or
`--gpu-memory-utilization`, `--vision`, the `desktop` profile and the long-context
mode use their own budgets.

<a id="long-context-200k-and-220k"></a>
### Long context: up to 262K on the 3-bit weights, 200K and 220K with MXFP4

Any `--context` above 65,536 starts the long-context mode on the **same image**:

```bash
# 3-bit weights: the checkpoint's full 262,144-token context, eight requests, image input allowed
bash models/Qwen3.8-MXFP4-DFlash2/run-3bit.sh --mode long        # the same as --context 262144

# 3-bit weights, coding mode: the same 262,144 tokens per request, a 2x larger shared 4-bit cache, prefix caching
bash models/Qwen3.8-MXFP4-DFlash2/run-3bit.sh --mode long-kv4

# the coding mode with more prefix cache in system RAM or on an NVMe/SSD (opt-in)
bash models/Qwen3.8-MXFP4-DFlash2/run-3bit.sh --mode long-kv4 --extend-cache

# 3-bit weights, experimental: up to 524,288 tokens per request (long-context scaling on every request)
bash models/Qwen3.8-MXFP4-DFlash2/run-3bit.sh --mode long-512k

# MXFP4 weights: one conversation of up to 200,000 tokens (220,000 is the largest tested)
bash models/Qwen3.8-MXFP4-DFlash2/run-mxfp4.sh --mode long       # the same as --context 200000
```

With the **3-bit weights**, `--mode long` runs the release engine shape: up to
eight scheduled requests, a 4,096-token prefill budget, the release graph set, an
FP8 KV pool of 11.46 GB (316,325 cached tokens with the FP8 output head since the 11 October launcher update,
281,665 before; one full-context conversation
plus short concurrent requests), prefix caching, and thinking disabled
(`--mode long-kv4`: a 4-bit pool with prefix caching and the embedding table in system RAM, see
[below](#coding-mode)). With
**MXFP4** it keeps the one-request configuration measured on 28 September (8 GiB FP8
pool, 1,024-token prefill chunks); its pool holds 231,067 tokens, so the launcher
refuses `--context` above 220,000 with MXFP4 and names the 3-bit weights. Both
apply the memory-allocation setting this configuration needs and leave little spare
VRAM: select a dedicated R9700, not a card driving a busy desktop.
`run-rocm10-200k.sh` and `--profile chat` start the long-context mode with 200,000 tokens (the 3-bit weights then
serve 200,000, not 262,144; use `--mode long`). `run-rocm10-200k.sh` names its container `paiton-qwen38-200k`.

Measured on one R9700 with the 3-bit weights, 1 October (fresh processes, `--mode long`, the same as `--context 262144`):

| | 198,989-token prompt | 257,992-token prompt |
|---|---:|---:|
| New prompt, time to first token | 85 s | 126 s |
| Identical prompt reused (cached tokens) | 1.2 s (198,000) | 1.7 s (256,960) |
| Follow-up turn on the cached prompt | 1.4 s to first token, 78 tok/s | 1.7 s, 76 tok/s |
| Long answer at this depth (650–700 tokens) | 73 tok/s | 72 tok/s |

All planted facts were found in every prompt (near 5%, 50% and 94% of the 199K
prompts; 4%, 38% and 73% of the 258K ones). Plain and streamed tool calls, an
over-limit request (258,000 input plus 6,000 output, rejected with HTTP 400) and a
normal request after it all passed. The 4,096-token prefill budget is what shortens
the first token: on the same image, alternating fresh processes with the previous
1,024 budget measured 50.7 / 94.2 / 139.2 s against 45.8 / 85.8 / 126.3 s at 128K /
199K / 258K input tokens (−9 to −10 %), with every planted fact found in both.

Repetition: five distinct full-context prompts in a row (each evicting the previous one's
cache), each followed by its cached repeat and seven concurrent short requests, measured
125.7 to 126.1 s cold, 1.67 to 1.69 s cached and no errors or preemptions in any cycle,
with idle VRAM flat after the first cycle.

Concurrency in this mode: eight 32K-token requests and four 61K-token requests
submitted at once all completed without errors or preemptions. Requests are
prefilled one after another, so their first tokens arrive staggered (9 to 76 s
for eight 32K prompts). While a cold full-context prompt is being processed, other
requests wait for it by default (126 s in the measurement). Add
`--long-prefill-threshold 2048` to serve short requests within seconds beside a
long prompt; the long prompt then takes about 16% longer to its first token
(146 s instead of 126 s at 258K). The 316,325-token pool holds one full-length
conversation, so concurrent questions about the same ~257K-token document are
effectively handled one at a time: serve one long document at a time.

The 65K mode does not use prefix caching (APC), so zero cache hits there are
expected. The persistent disk cache used during startup is separate from the
in-memory conversation prefix cache.

`--prefix-caching on` enables the experimental APC configuration and selects the
compatible recurrent-state settings. This changes memory requirements; do not
assume the 65K mode's fixed cache budget remains sufficient. Use `--mode long`
for the complete configuration. Cache hits require an
unchanged token prefix that is still resident. They reduce repeated prompt work,
not the cost of generating each new token.

`--mode long`, `--mode long-kv4` and `--mode long-512k` report cached tokens in
`usage.prompt_tokens_details.cached_tokens` (`--mode long-kv4` on the 2 October image has no prefix caching and
reports none).
Streaming clients must also request `"stream_options":{"include_usage":true}`
to receive usage in the stream. Server-side cache counters are available at
`http://127.0.0.1:18982/metrics`.

These retrieval checks are not a quality evaluation; accuracy at a 257K-token context
is measured below. Repetition
penalties and sampling settings belong in each client's API requests. Report the
prompt, settings and server logs when diagnosing loops; a sampling workaround is
not a general fix.

With the MXFP4 weights in the 65K mode, the model's template enables thinking when the client
omits that setting; the 3-bit weights (`run-3bit.sh`), the long-context modes and our benchmarks
disable it. Use `--thinking on|off` to set the server default, or send
`"chat_template_kwargs":{"enable_thinking":false}` in each request.

**Accuracy at a 257K-token context.** The same three suites we use for every
quantisation decision, with each question placed after a 257,000-token
background document (a 128K-section archive repeated and shuffled; the document
is cached once, every question is a new request that reads all of it), served by
the long-context mode on the 3-bit weights (previous weights `7a2e3d70`) with the FP8 cache, greedy decoding,
thinking off, one request at a time. Reference: the same model and weights at
short context (September 3-bit run), paired per item; Δ in points with a 95%
interval:

| Benchmark | 3-bit, short context | 3-bit, after 257K tokens | Δ [95% CI] |
|---|---:|---:|---:|
| GSM8K 5-shot (1,319) | 95.30 | 95.83 | +0.53 [−0.30, +1.36] |
| HumanEval pass@1 (164) | 93.90 | 91.46 | −2.44 [−6.20, +1.32] |
| MMLU-Pro subset, 0-shot (14 × 100) | 59.71 | 60.29 | +0.57 [−1.30, +2.44] |

With `--vision` (an image in the request after a 238,000-token document, the
smaller 500-question GSM8K sample and a 14 × 50 MMLU-Pro subset): GSM8K 95.40,
HumanEval 93.29, MMLU-Pro 62.00. We read all of this as no measurable loss from
the context length itself: the differences are within the paired intervals, and
the HumanEval change (4 problems) is not significant at this sample size. The
MXFP4 weights score 95.68 / 95.12 / 62.57 on the same suites; the gap to them is
the 3-bit weights' known cost, not the long context.

<a id="the-4-bit-cache-in-the-long-context-mode"></a><a id="coding-mode"></a>

#### Coding mode: `--mode long-kv4`

`run-3bit.sh --mode long-kv4` serves up to 262,144 tokens per request and eight requests, with the long-context
mode's 4,096-token prefill budget and allocator cap and the attention cache in the
[4-bit format](#more-context-capacity-4-bit-kv-cache). On the 3 October image it adds:

- **Prefix caching for long conversations.** The model's Gated DeltaNet layers carry a recurrent state that a cache
  hit resumes from. With a speculative drafter, vLLM keeps that state at every 1,600-token block of a cached prompt,
  several cache blocks each, so one long prompt can push every other document out of the cache. This mode keeps it
  every 32,000 tokens plus one block before each prompt's end, where the next turn of the same conversation resumes.
  In our 20-turn coding session this found the same cache hits as keeping every state.
- **The embedding table in system RAM.** The 2.4 GiB input embedding moves into one pinned system-memory buffer
  that the GPU reads directly (a few rows per step), and the freed VRAM goes to the KV cache: 569,878 tokens, 2.17
  times a full-length request (628,877 with the FP8 output head, the default since the 6 October evening launcher update). Two 261,000-token requests ran together without preemption. Decode speed is
  unchanged (BetterBench −0.5 %).

Measured on one R9700, 3 October: [capacity, speed, coding workloads and accuracy](README.md#coding-mode-results).
A new question about a 258K-token document already read took 2.7 s instead of 134 s, with the same output as a cold
read, and repeated prompts of 16K to 131K tokens came back from the cache in 1.0 to 2.4 s. Over 60 positions of a
long text, answers from the cache predict the text like a cold read (log-likelihood difference +0.008 nats per
token, 95 % interval −0.055 to +0.083; the same top token at 59 of 60 positions). Over five 131K-token documents
the 4-bit cache is within ±0.007 nats per token of the FP8 cache in every position range (both measured on
pre-release builds of this configuration).

**Without pinnable system RAM.** The launcher pins the table only where the host allows 2.4 GiB: total RAM less
about 11.75 GiB (the server's own memory and a 7 GiB reserve), at most the GPU driver's pinned-memory (TTM) limit
less 0.5 GiB, so 16 GB of RAM is enough
(`PAITON_HOST_PIN_LIMIT_GIB` overrides the limit for a host whose memory is known to be free). Otherwise it keeps
the table on the GPU, the cache holds 451,879 tokens (one full-length request plus short ones), prefix caching stays
on, and the launcher prints one note. `--no-system-memory-weights` selects this form on purpose. With less than
6 GiB of system memory available at launch, the launcher warns: the server and the pinned table need about that
much.

**What it gives up.**

- **Reading a new prompt is slower.** With prefix caching a prefill step ends where a later request can resume
  from the cache. On the 3 October image cold prefill is 3,641 / 3,856 / 3,769 / 3,824 / 3,536 tok/s at
  2K / 8K / 16K / 32K / 64K, against 4,167 / 4,165 / 4,102 / 3,954 / 3,633 on the 2 October image: about 3 % slower
  for long prompts and 7 to 13 % for short ones.
- **Only repeats are fast.** A new 258K-token document still takes about 2 minutes to read. When the cache is full,
  the least recently used prefixes are dropped, and reading them again costs a full read, unless
  [`--extend-cache`](#cache-tiers) keeps them in system RAM or on an SSD.
- **2.4 GiB of system RAM** stays pinned while the server runs.
- **No images:** `--vision` is refused; use `--mode long --vision` (up to 245,000 tokens).
- **3-bit weights only:** the 4-bit cache is qualified with them; MXFP4 is refused.

**On earlier images.** The 3 October image (`--image`) runs this mode as described here, but refuses the RAM and
SSD cache tiers (`--extend-cache`, `--host-cache-gib`). The 2 October image runs the previous form of the mode: no prefix caching, the
table on the GPU and a 458,922-token cache (1.63 times `--mode long`'s 281,665). Every request re-reads its full
prompt, including the earlier turns of its conversation: a repeated 32K-token prompt took 10.2 s instead of 2.9 s
from the FP8 cache, a 258K-token prompt about 2 minutes every time. An explicit `--prefix-caching on` is refused
there, and `--context 262144 --kv-cache kv4` starts the same form on the current and the 2 October images. Its
BetterBench and accuracy are the "2 October image" columns of the [quickstart's tables](README.md#coding-mode-results)
(peak VRAM 30.92 GiB). The 29 September image refuses both spellings.

<a id="cache-tiers"></a>

#### RAM and SSD cache tiers: `--extend-cache`

`--extend-cache [auto|ram|disk]` (`--mode long-kv4`, and `--mode long` with the 3-bit weights; opt-in) keeps
prefix-cache blocks that leave the GPU in
system RAM, or on an NVMe/SSD behind a small RAM staging tier, and restores them on the next hit instead of reading
the document again. It needs the 4 October image: with the 4-bit cache, a hit from RAM or disk must resume on a
recurrent-state block, and this image's prefix-cache connector makes sure it does.

| Choice | Where the cache goes | Sized by the launcher |
| --- | --- | --- |
| `auto` (also the flag alone) | System RAM when a RAM tier would hold at least 1.25 times the GPU cache's tokens; otherwise the NVMe/SSD folder | the tier, the embedding table's placement and the disk cap, from the host's RAM and free space |
| `ram` | System RAM | the largest tier the host can pin |
| `disk` | `PAITON_CACHE_DIR/kv-disk`, or `--disk-cache-dir DIR`, on NVMe/SSD, behind a RAM staging tier (4 GiB on a 16 GB host, 4.5 GiB from 24 GB) | up to 64 GiB or a quarter of the free space, whichever is smaller |

One `Note: --extend-cache …` line at start states the choice, the GPU cache, the tier and disk capacities and the
largest document a disk restore covers. What `auto` picks for each host size is in the
[quickstart](README.md#extend-cache).

**Measured** on a 16 GB host with a SATA SSD, `--extend-cache` (auto: 4 GiB staging, the embedding table on the
GPU), after a full server restart: a 130K-token document came back in 6.8 s instead of 46.9 s cold, a 200K-token
document in 9.0 s instead of 86.4 s, both identical to a fresh read. NVMe should be faster; we have not measured it.

With `--mode long` (3-bit weights, FP8 cache, text only), `--extend-cache disk` keeps a chat's cache on NVMe across a
server restart. The staging tier is 7.5 GiB, enough to restore a whole 200K-token chat; hosts with less RAM get 6, 4.5
or 3 GiB (about 160K, 120K or 80K tokens). Measured on one R9700 with an NVMe drive, after a full restart:

| Conversation | Resume | Read again from scratch |
| --- | --- | --- |
| 32K tokens | 0.8 s | 8.5 s |
| 64K tokens | 1.3 s | 19.3 s |
| 128K tokens | 2.3 s | 46.8 s |
| 190K tokens | 3.2 s | 79.1 s |

The output is bit-identical to the same chat served from the GPU cache. Decode speed does not change. The FP8 cache
takes more room than the 4-bit one: about 73 KB on disk per newly read token, so the 64 GiB cap holds about 930K
tokens. A server killed while it writes the cache restarts cleanly and reuses what was written. `auto` picks system RAM
on hosts with a lot of it, and RAM does not survive a restart, so pass `disk` to keep chats across restarts.

- **Correctness.** Every reopened document gives output bit-identical to the same document served from the GPU
  cache, at every length tested (32K to about 258K tokens). A safety fallback recomputes any hit it cannot place.
  Without a cache tier, outputs are identical to the 3 October image.
- **The RAM tier copies the GPU cache.** It keeps a copy of what the GPU cache holds, so the reusable cache is about
  the size of the larger of the two, not their sum; RAM adds capacity only when its tier is bigger than the GPU
  cache. A RAM tier of N GiB restores a recently read document of up to about N × 55K tokens (4 GiB: about
  220K); with several large documents competing, older ones are recomputed, correctly, just not faster. With
  `--host-cache-gib` and `--mode long` (FP8 cache) the limit per GiB is lower, since that cache takes more bytes per
  token.
- **The disk tier.** One folder per image, weights and cache format, kept across restarts. It stores about 40 KB per
  newly read prompt token (64 GiB holds about 1.7M new tokens); tokens served from the cache are not stored again.
  The cap is checked at start and the folder can grow past it while the server runs; a folder over its cap is
  removed at the next start. Every restore passes through the RAM staging tier: documents up to about 220K tokens
  with 4 GiB of staging, about 250K with 4.5 GiB. Spinning disks are refused (`--disk-cache-allow-hdd` overrides
  that, with slow restores).
- **System memory.** The tier is pinned system memory. On a 16 GB host the launcher refuses a RAM tier with the
  embedding table in system RAM (that needs 32 GB) and, with a tier, moves the table to the GPU (GPU cache 451,879
  tokens). It refuses to start when available memory is short, naming the shortfall, and warns when it is tight.
- **Running the image by hand with the disk tier:** give the container `--ipc private --shm-size <tier + 1 GiB>`
  (for example `--shm-size 5g` with 4 GiB of staging). The disk tier keeps its RAM part in `/dev/shm`; in the host's
  IPC namespace a crashed server would leave it there. The launcher does this itself, so a crash never leaves the
  tier behind.
- **Setting the tiers by hand:** `--host-cache-gib` and `--disk-cache-dir` still work; see
  [System memory and experimental options](#system-memory-and-experimental-options). `--extend-cache` sets them
  itself and refuses `--host-cache-gib`.
- **Refused:** in `--mode long-512k` and the 65,536-token mode, with the MXFP4 weights, in `--mode long` with
  `--vision` or `--system-memory-weights`, and on the 3 October image and older (given by tag or by digest).

<a id="mode-long-512k"></a>

#### 524,288 tokens: `--mode long-512k` (experimental)

`run-3bit.sh --mode long-512k` serves up to 524,288 tokens per request, twice the checkpoint's native 262,144, with
everything else as in the coding mode:

- **The model's official long-context scaling**, the model card's route past 262,144 tokens: the launcher extends
  the position range to 524,288 tokens (twice the native length) for every request in this mode; `--dry-run`
  prints the exact setting. Only the 16 full-attention layers use rotary positions. The image also corrects vLLM's
  scaled frequencies for the multimodal position encoding ([release notes](HISTORY.md#release-notes-3-october-2026)).
- **The drafter's position table extended to 524,288.** The launcher writes a copy of the drafter's `config.json`
  with that length to `paiton-launcher/` in `PAITON_CACHE_DIR` and mounts it over the original; the downloaded files
  stay unchanged.
- **A 594,290-token cache** with the embedding table in system RAM: one full-length request (1.13 times 524,288)
  plus short ones.
- **Requirements:** the 3-bit weights, 2.4 GiB of pinnable system RAM (there is no fallback) and the 3 October
  image. The launcher refuses `--vision`, `--no-system-memory-weights` and `--prefix-caching off` in this mode, and
  names the alternative.

**Why it is opt-in.** The scaling is static: it rescales the rotary frequencies for every request, short ones
included, so answers differ slightly from `--mode long-kv4`. On our suites (previous weights `7a2e3d70`) the difference stayed within noise:
GSM8K 95.53, HumanEval 94.51, MMLU-Pro 60.64 and the needle at 61,440 tokens 80/80, against 95.45 / 92.68 / 59.93 /
80/80 in the coding mode (paired per question, p > 0.05 for each); DFlash2's acceptance length changed by
−1.5 to +2.1 % per benchmark.

**At long context** (one R9700, 3 October): four facts planted at 5, 35, 65 and 95 % of a 300K-token and of a
500K-token document were all found. Reading cold took 158 s and 361 s (about 6 minutes); follow-up questions took
2.8 to 2.9 s and 4.2 to 4.4 s, with 297,600 and 497,600 tokens from the cache.

**Speed** (BetterBench, full run): weighted single-stream decode 173.3 tok/s (−0.6 % against the 2 October
image), aggregate output 144.6 / 247.5 / 360.7 / 463.5 tok/s at 1 / 2 / 4 / 8 requests (within 1.1 %), cold
prefill 3,638 / 3,846 / 3,959 / 3,829 / 3,541 tok/s at 2K / 8K / 16K / 32K / 64K (2.5 to 3.5 % below from 16K up;
short prompts pay a fixed cost for the prefix cache). The weighted decode hides one category: chat prompts decoded at
116.1 instead of 137.9 tok/s (−16 %, one run).

**Long text quality.** Over five 131K-token documents (novels, Python and C++ sources), the position scaling
raises the per-token log-loss by at most 0.004 nats against `--mode long-kv4` at every distance up to 131K tokens
(0.0005 to 0.0039 per position range; individual documents move both ways).

<a id="system-memory-and-experimental-options"></a>

#### System memory and experimental options

The modes above set everything; these options are for tuning and testing. Pinned system memory is bounded per
host: the embedding table and `--host-cache-gib` together stay within total RAM less the server's own memory
(4.75 GiB with the embedding table in system RAM, 4.5 GiB with it on the GPU) and a 7 GiB reserve, and within the
kernel's pinned-memory limit less 0.5 GiB (`/sys/module/ttm/parameters/pages_limit`, or the kernel's default of half the RAM
when it reads 0; `PAITON_HOST_PIN_LIMIT_GIB` overrides it). `--help` describes each option.

| Option | What it does | Status |
| --- | --- | --- |
| `--no-system-memory-weights` | `--mode long-kv4` with the embedding table on the GPU: nothing pinned, a 451,879-token cache, prefix caching kept. | Measured; the same form as the automatic fallback |
| `--system-memory-weights` | `--mode long` (3-bit, without `--vision`) with the embedding table in pinned system RAM and the freed VRAM in the FP8 cache (KV budget 12.7 GB instead of 10.2 GB). Refused with `--vision`; `--mode long --vision` serves up to 245,000 tokens. | Experimental, not measured end to end |
| `--host-cache-gib GIB` | Keeps up to GIB of prefix-cache blocks that leave the GPU in pinned system RAM, so a document read earlier comes back over PCIe instead of being read again. Needs prefix caching. `--mode long` (FP8 cache), and `--mode long-kv4` on the 4 October image; refused in `--mode long-512k` and, with the 4-bit cache, on the 3 October image and older. `--extend-cache` sizes it for you. | Experimental. `--mode long`, pre-release build: a 64K-token document came back in 0.87 s instead of 19.4 s, with the same output as a cold read. `--mode long-kv4`: see [Cache tiers](#cache-tiers) |
| `--disk-cache-dir DIR`, `--disk-cache-gib GIB`, `--wipe-disk-cache` | A file tier behind `--host-cache-gib` (the same modes), one folder per image, weights and cache format, kept across restarts. Set by hand, the launcher refuses to start when the folder exceeds `--disk-cache-gib` (default 64); with `--extend-cache` it removes an over-full folder instead. With a disk tier the container gets a private IPC namespace (`--ipc private --shm-size` the tier plus 1 GiB). | Measured with `--mode long-kv4` ([Cache tiers](#cache-tiers)); not yet measured with `--mode long` |
| `--gdn-state lazy` | One recurrent-state stash per request instead of one snapshot per draft token: more cache tokens without prefix caching (2 October form of `--mode long-kv4`: 506,260 instead of 458,922). | Experimental in the long modes; refused with prefix caching; decode numerics differ from the default |

### Images and vision

Add `--vision` to send images, such as screenshots, UI captures or charts, as OpenAI-style `image_url` content:

```bash
bash models/Qwen3.8-MXFP4-DFlash2/run-rocm10.sh --vision
```

The checkpoint's vision encoder then loads next to the language model, and its
memory comes out of the KV cache: 278,050 tokens instead of 393,216 with the 3-bit
weights and the 4-bit cache (180,416 with `--kv-cache fp8`), and 120,277 instead of
174,634 with MXFP4. An image costs about one token per 32 × 32 pixels: a 1920 × 1080
screenshot is about 2,000 tokens, and larger images are scaled down to at most
16,384 tokens (4096 × 4096 pixels).

On one R9700, with the 3-bit weights, with MXFP4 and in the `desktop` profile, the model
read a code editor, a failing pytest run, a web sign-in form and a bar chart correctly,
and the centre text and corner labels of a 4096 × 4096 image (16,425 prompt tokens,
11 s to the first token). A 58K-token prompt with a chart answered questions about
both, eight concurrent requests with an image each completed, DFlash2 stayed active,
and text answers and decode speed were unchanged.

`--vision` works in the 65K mode, including `--profile desktop`, and in the
long-context mode with the 3-bit weights up to `--context 245000`, which `--mode long --vision` picks (the encoder
takes 0.88 GiB out of the KV pool, which then holds 253,298 tokens). In that mode
the prefix cache keys include the image content: on one R9700 the five test images
answered correctly cold and when repeated from the cache, the same text followed by
a different image was answered about the new image, images placed just before,
on and after a cache-block boundary read correctly, a 200,819-token prompt with a
planted codename and a chart answered both after 87 s (1.3 s when reused), and
eight concurrent image requests all answered within 9 s; four repetitions of the
200K-plus-chart prompt with fresh text each time stayed within 0.2% on the cold first
token (86.8 to 87.0 s) and reused the cache in about 1.3 s. With MXFP4 the
long-context mode refuses `--vision`, and so does `--mode long-512k`; `--mode long-kv4 --vision` (the coding mode) reads
images with 496,129 cached tokens and 262,144 per request. Images up to 4K are read at full resolution, larger ones
are downscaled. Known item: with the FP8 KV cache (`--mode long --vision`) single characters of tiny text (about 15 px)
in 4K screenshots can be misread; the coding mode reads them exactly.
Video input is not tested. An explicit
`--kv-cache-memory-bytes` or `--gpu-memory-utilization` replaces the vision budget.

## Faster decode and prefill: 3-bit W3A4 weights (optional)

The image can serve our own rotated 3-bit weights for the decoder projections in
place of MXFP4:
[EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4) (the 2 December weights; the 7 November weights are in
[EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-INT3-Paiton-RDNA4)).
They are an add-on to the same pinned target and DFlash2 drafter, not a
standalone checkpoint. [Download them](README.md#optional-3-bit-w3a4-weights), keep
`PAITON_W3ROT_DIR` set, and start the launcher as usual.

**How they work.** The decoder projections use 3-bit integer weights with one
scale per 128 weights, stored in a block-wise Hadamard-rotated basis and
calibrated with GPTQ on permissively licensed data. During prefill, the rotated
layers also take 4-bit activations using RDNA4 int4 matrix math; decode keeps
8-bit activations. Model memory falls from 19.18 to 15.89 GiB, and the launcher
gives most of the difference to the KV cache.

**What you gain.** +19.9% weighted decode, +15.7% to +22.1% aggregate throughput
at one to eight concurrent requests, and +5.0% to +12.7% prefill with
correspondingly shorter time to first token (see
[Current benchmark results](#current-benchmark-results)). With the FP8 cache, the
larger KV budget holds 3.8 instead of 2.7 concurrent 65K-token requests; the
default [4-bit KV cache](#more-context-capacity-4-bit-kv-cache) raises this to
6.0 by vLLM's count. Four 61K-token requests with 512 output
tokens each, FP8 cache (26 September measurement):

| Configuration | KV cache | Wall time | Requests decoding together |
|---|---:|---:|---:|
| MXFP4 | 174,634 tokens | 105.6 s | 2 |
| W3A4, same KV budget | 174,634 tokens | 92.9 s | 2 |
| W3A4, launcher default with `--kv-cache fp8` | 250,578 tokens | **86.2 s** | **4**, at 199 tok/s combined |

At the same KV budget, two 61K-token requests decode at 117 instead of 69 tok/s
combined. With a warm runtime cache, startup takes about 230 s instead of about 210 s.

**What it costs.** Served model (previous weights `7a2e3d70`), greedy decoding, thinking off, paired with
MXFP4 on identical items; Δ in points with a 95% interval:

| Benchmark | MXFP4 | W3A4 | Δ [95% CI] |
|---|---:|---:|---:|
| GSM8K 5-shot (1,319) | 95.68 | 95.30 | −0.38 [−1.44, +0.68] |
| HumanEval pass@1 (164) | 95.12 | 93.90 | −1.22 [−4.99, +2.56] |
| MMLU-Pro subset, 0-shot (14 × 100) | 62.57 | 59.71 | −2.86 [−4.81, −0.90] |
| Needle at 61,440 tokens (80) | 100 | 100 | 0 |

Math, code and long-context retrieval stay within noise; knowledge recall drops
by about 3 points. DFlash2 acceptance changes by −0.4% to +2.8%. Outputs differ
from the MXFP4 path, greedy ones included. **For maximum knowledge accuracy, use
MXFP4** (`--weights mxfp4`, or leave `PAITON_W3ROT_DIR` unset); it keeps this
release's other improvements. Since image r6, MXFP4 runs on image r5 ([how](README.md#mxfp4-on-r5)).

The 3-bit weights replace the language model's weights and are tied to the pinned
target revision; with `--vision`, the vision encoder comes from the target
checkpoint. They were benchmarked and evaluated in the 65K mode, and the
long-context mode passed its checks with them ([Long context](#long-context-200k-and-220k)).
The `desktop` profile also uses them when `PAITON_W3ROT_DIR` is set; that
combination has not been measured. Transformers, stock vLLM and llama.cpp cannot
load them.
The weights are Apache-2.0; the
[model card](https://huggingface.co/EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4)
lists the calibration data and its attributions.

## More context capacity: 4-bit KV cache

With the [3-bit W3A4 weights](#faster-decode-and-prefill-3-bit-w3a4-weights-optional),
the 65K mode stores the attention KV cache in 4 bits. It is on by default; launch
as usual.

**How it works.** Keys and values are stored as 4-bit integers in groups of 32
values, each group with its own scale and zero point. Keys are Hadamard-rotated
before quantization, which spreads outlier channels across the group; queries
get the same rotation, so attention scores are unaffected by it. The denser pages
are published to vLLM's KV-cache allocator, so the scheduler admits more tokens
from the same memory; our earlier 4-bit version only reduced the bytes read. The
16 full-attention layers use this cache. The Gated DeltaNet recurrent state and
the DFlash2 drafter's cache are unchanged, and the scales take space, so the
gain is about 1.8× as many attention tokens per byte, not 2×.

**2 October image.** The cache uses a new 4-bit page format with its own attention decode, in the 65K mode and in
`--mode long-kv4`. Compared with the previous 4-bit kernel (the 29 September image's), one decode step of an
attention layer takes 14 % less time at 200K tokens with one request (509 vs 590 µs) and 12 % less at the 65K
mode's eight-request shape (1,353 vs 1,534 µs). Kernel timings of the released build on one R9700, 9 paired samples.

**When it is on.** `--kv-cache auto` (the default) selects the 4-bit cache only
where it was measured end to end: the 65K mode with the 3-bit weights, up to
65,536 tokens. Everything else uses the FP8 cache: MXFP4 weights, `--mode long`
(prefix caching), the `desktop` profile and other contexts.
`--kv-cache fp8` keeps the FP8 cache and the 26 September budget in the 65K mode.
[`--mode long-kv4`](#coding-mode) and [`--mode long-512k`](#mode-long-512k) select the 4-bit cache in the
long-context mode, with prefix caching (on the 2 October image `--mode long-kv4` runs without it). Elsewhere (the 65K preset, or an explicit `--profile release` or `desktop` above 65,536
tokens), `--kv-cache kv4` selects the 4-bit cache without prefix caching up to 262,144 tokens (200,000 on the 28
and 29 September images), beyond what we measured end to end, and stops with an error outside that range.

**What you gain.** Launcher defaults with the 3-bit weights, requests with 512
output tokens each, greedy decoding:

| | 26 Sept image, FP8 KV | 28 Sept image, 4-bit KV |
|---|---:|---:|
| KV cache size in vLLM's startup log | 250,578 tokens | 393,216 tokens |
| Attention tokens with eight requests running¹ | 211,136 | 358,336 (**1.70×**) |
| Four 61K-token requests, combined decode² | 188 tok/s | **219 tok/s** |
| Six 61K-token requests | not all at once | all six together, 248 tok/s² |
| Eight 32K-token requests | not all at once | all eight together, 339 tok/s² |

¹ vLLM's log figure does not subtract the recurrent-state and draft-cache blocks
that each running request also takes from the same pool.
² While every request is decoding. This rate varies between sessions (the 26
September run of the FP8 configuration measured 199 tok/s at four 61K-token
requests), so compare within this table.

Time to first token is unchanged: prefill from 2K to 64K tokens is within ±0.3%
of the 26 September image. Single-request decode is unchanged too: the time per
decoding step is identical, and over 232 sampled requests per image both caches
decode equally fast.

**VRAM.** The 4-bit cache needs about 0.16 GiB more working memory and runs more
requests at once, so the launcher gives it 8,859,648,000 instead of 9,381,235,631
bytes; at idle, 0.44 GiB more VRAM stays free than with the FP8 cache. Under full
load, peak VRAM was 31.65 to 31.76 GiB (FP8 cache: up to 31.63 GiB), with no
out-of-memory errors; with either cache, PyTorch keeps freed memory reserved. The
capacity figures above use this budget.

**What it costs.** Served model with the 3-bit weights (previous weights `7a2e3d70`), greedy decoding,
thinking off, paired with the FP8 cache on identical items; Δ in points with a
95% interval:

| Benchmark | FP8 KV | 4-bit KV | Δ [95% CI] |
|---|---:|---:|---:|
| GSM8K 5-shot (1,319) | 95.30 | 96.13 | +0.83 [−0.07, +1.74] |
| HumanEval pass@1 (164) | 93.90 | 93.90 | 0.00 [−2.93, +2.93] |
| MMLU-Pro subset, 0-shot (14 × 100) | 59.71 | 61.43 | +1.71 [+0.21, +3.22] |
| Needle at 61,440 tokens (80) | 100 | 100 | 0 |

We read this as no loss, not as a gain from the 4-bit cache. DFlash2 acceptance
changes by −1.2% to +1.8%. The 2 October format scores GSM8K 95.22, HumanEval 94.51 and MMLU-Pro 60.57 on the
same suites: equal to the FP8 cache, and within the paired intervals of the 28 September 4-bit cache.

**Long sessions.** A new test in our suite plants 11 facts in each of 24
synthetic coding-agent sessions of 32K and 61K tokens, written in the model's own
tool-call format: user decisions, values in tool output next to look-alike
distractors, and the assistant's own conclusions. The model then writes a handoff
summary, answers direct questions about the facts, and answers them again from
its summary alone. Over the same 264 facts, the 4-bit cache kept 87.9% of the
facts in its summaries (FP8: 89.0%), recalled 99.6% directly (100%), answered
83.7% from its own summary (86.7%), and wrote lazy references such as "see above"
in 2 sessions (2). All differences are within noise: every 95% interval includes
zero, and an earlier run of the same 4-bit configuration scored 90.5%, 99.6% and
85.6%. On the same test, the 3-bit weights showed no measurable
loss against MXFP4 either (facts kept 89.0 vs 89.4%, answers from the summary
86.7 vs 84.8%).

## Faster agentic coding decode: n-gram co-drafting (opt-in)

The switch below works on the 19 November image (r4) and on r5. In the images of 5 October (r1), 7 November (r2) and
18 November (r3) it has no effect: the server logs `armed: false` for the mode and decodes as with the mode off. Image
r6 (vLLM 0.32) does not have it yet: the launcher prints a note and does not pass the variable on. To use it, run r5
with the launcher of tag `qwen38-rocm10-vllm029-20261123-r5` ([how](README.md#mxfp4-on-r5)).

The 24 September image introduced an optional second drafter in front of DFlash2.
When the last few generated tokens already occurred earlier in the prompt or the
output, the matcher proposes the tokens that followed last time, so copy-heavy
generations such as file rewrites, code echoed back into an edit, or repeated
structure accept more tokens per step. The proposals enter the existing rejection
sampler as one-hot draft rows, so the target distribution is unchanged; when every
request in a batch has a match, the DFlash2 draft forward is skipped.

It is **off by default**. Enable it per launch with `PAITON_NGRAM_CODRAFT=1`; the
launcher forwards the variable when it is set on the host:

```bash
PAITON_NGRAM_CODRAFT=1 bash models/Qwen3.8-MXFP4-DFlash2/run-rocm10.sh --profile chat
```

When the mode runs, the server log has one line with `"armed": true`. When it cannot run, the log has a line that
starts with `WARNING [paiton.ngram_codraft]` and gives the reason, and decoding continues with DFlash2 alone. On r4
the mode started in every documented mode: 65K, `--vision`, `--mode long`, `--profile chat`, `--mode long-kv4` with
and without `--vision`, `--mode long-512k`, the RAM and SSD cache tiers, `--profile desktop`, and the MXFP4 weights in
65K and `--mode long`.

Measured on r4 with the 3-bit weights in the 65K mode, one R9700 at 300 W, block verification on as the launcher sets
it, in the order off, on, on, off with a fresh server each time. Each value is the mean of two servers; the two servers
of one setting differed by 0.2 % or less, except at four sampled requests (2.7 %).

| Workload | Off | `PAITON_NGRAM_CODRAFT=1` | Change |
|---|---:|---:|---:|
| 16 agent turns from recorded SWE-bench coding sessions, greedy, one request, tok/s | 106.7 | 108.7 | +1.9% |
| Accepted tokens per step in those turns | 5.50 | 5.75 | |
| The same 16 turns at temperature 1.0, tok/s | 94.1 | 89.6 | −4.9% |
| 32 short prompts (chat, math, code, multiple choice), greedy, one request, tok/s | 177.9 | 178.3 | +0.2% |
| The same 32 prompts, greedy, four requests, tok/s | 422.1 | 424.9 | +0.7% |
| The 8 chat prompts of the 32, greedy, one request, tok/s | 148.4 | 148.5 | 0.0% |
| 32 prompts at temperature 1.0, one request, tok/s | 171.4 | 172.1 | +0.4% |
| 32 prompts at temperature 1.0, four requests, tok/s | 397.6 | 393.4 | −1.1% |

Each agent turn has up to about 60,000 characters of context and generates up to 1,024 tokens. In greedy decoding the
mode accepts more tokens per step and the turns finish sooner. At temperature 1.0 a step takes 67.2 instead of 61.9 ms
while the accepted tokens per step rise only from 4.83 to 5.02, so the same turns are slower. The 24 September image
measured +27% on a 35-turn session in the 200K profile that rewrote long files; the turns above copy less. Leave the
mode off for sampled requests and for chat; it can help greedy requests that copy long spans of their context.

What to expect from the output: sampling still draws from the target distribution, and greedy decoding still returns
the argmax chain in exact arithmetic. A different acceptance pattern changes which verify step computes a position, so
greedy output can differ where the top two tokens are nearly tied. With the mode on, 10 of 16 agent replies and 31 of
32 short replies were token for token the same as with it off, and the two servers with the mode on gave identical
replies. A check on r2 found that every committed token was the model's own top choice, and the task scores did not
change with the mode on: GSM8K 95.8 against 96.1, HumanEval 95.1 against 94.5, MMLU-Pro 80.4 against 79.1 on 560
questions (paired p 0.35 or higher). Structured-output workloads that must not change wording should leave the mode
off. `PAITON_NGRAM_CODRAFT_HOT_MATCH` (default 16, the match length that keeps a request on the drafting path) trades
the gain against the cost on traffic that does not copy.

## Current benchmark results

**Coding mode and `--mode long-512k`, 3 October.** Capacity, BetterBench, coding workloads and accuracy are in the
[quickstart's results](README.md#coding-mode-results); details in [Coding mode](#coding-mode) and
[524,288 tokens](#mode-long-512k).

**28 September image.** The tables below were measured on the 26 September image;
the 28 September image runs at the same speed. In a BetterBench A/B between the two
(3-bit weights, the settings below, two runs each), prefill from 2K to 64K was
within ±0.3% and aggregate throughput at one to eight requests within −2.4% to 0.0%.
Weighted single-stream decode read 181.8 vs 191.0 tok/s (−4.8%), but that is a
sampling effect, not a slowdown: BetterBench's fixed seed replays the same 40
sampled answers in every run, the 4-bit cache sends each answer down a different
path, and the time per decoding step is identical. Over 232 requests with eight
seeds per prompt, both images decode equally fast (within 1%). For long-context
capacity, see [4-bit KV cache](#more-context-capacity-4-bit-kv-cache).

**262K long-context mode, 1 October (3-bit weights, full 20-pass BetterBench, thinking off, cold prefix cache).**
The same tool and settings as the September tables, run for 20 passes per category on
`run-3bit.sh --mode long` (the same as `--context 262144`) and on the 65K default (`run-3bit.sh --thinking off`) in fresh processes:

| BetterBench row | 262K mode | 65K default |
|---|---:|---:|
| Weighted single-stream decode | 174.3 tok/s | 178.9 tok/s |
| Gap between stream updates, p99 | 29.3 ms | 28.0 ms |
| Time to first token, p50 (short prompts) | 85 ms | 86 ms |
| Eight concurrent requests, aggregate output | 458.9 tok/s | 478.8 tok/s |
| Prefill at 47K input tokens (64K depth) | 3,549 tok/s | 3,481 tok/s |
| Prefill at 94K / 184K input tokens | 3,040 / 2,395 tok/s | – |

The 262K mode measured here (`--mode long`) keeps the FP8 cache with prefix caching; the 65K default uses the
4-bit cache without it.
[Reports and numbers](benchmarks/2026-10-01-262k/README.md).

R9700, 300 W; vLLM 0.29 / ROCm 10; 65,536 context; maximum eight sequences; APC off; thinking off; n-gram co-drafting off. Temperature 0.7, top-p 0.95, top-k 20, seed 42. BetterBench 0.6.0 quick. Three arms, each run twice in fresh processes, interleaved: the published 24 September image; this round's runtime with MXFP4 weights; and the 26 September image with the 3-bit W3A4 weights. The tables show the mean of the two runs; changes compare W3A4 with the 24 September release. All arms set `GPU_MAX_HW_QUEUES=1`, so the gains exclude that setting.

**Decode, single stream, tok/s.** The headline of the 26 September release.

| Category | 24 Sept release | 26 Sept, MXFP4 | 26 Sept, W3A4 | Change |
|---|---:|---:|---:|---:|
| chat | 121.2 | 122.9 | **135.8** | +12.0% |
| code | 179.9 | 182.7 | **226.0** | +25.6% |
| file edit | 179.9 | 182.7 | **195.0** | +8.5% |
| json | 217.5 | 220.8 | **269.0** | +23.7% |
| math | 183.8 | 186.5 | **228.9** | +24.5% |
| prose | 78.5 | 79.6 | **94.7** | +20.7% |
| reasoning | 117.8 | 119.4 | **133.5** | +13.3% |
| summarization | 138.4 | 140.5 | **158.4** | +14.4% |

Weighted decode: **153.8 → 156.1 → 184.4 tok/s (+19.9%)**.

**Concurrency, aggregate generated tok/s over each complete 48-request workload.**

| Concurrent requests | 24 Sept release | 26 Sept, MXFP4 | 26 Sept, W3A4 | Change |
|---:|---:|---:|---:|---:|
| 1 | 122.0 | 123.7 | **148.8** | +22.0% |
| 2 | 204.2 | 209.3 | **249.3** | +22.1% |
| 4 | 308.2 | 315.5 | **368.3** | +19.5% |
| 8 | 425.3 | 428.0 | **492.1** | +15.7% |

**Prefill, input tok/s.** Time to first token shortens by the same factors.

| Nominal prefill depth | 24 Sept release | 26 Sept, MXFP4 | 26 Sept, W3A4 | Change |
|---:|---:|---:|---:|---:|
| 2,000 | 3,689 | 3,691 | **4,156** | +12.7% |
| 8,000 | 3,834 | 3,831 | **4,165** | +8.6% |
| 16,000 | 3,871 | 3,871 | **4,103** | +6.0% |
| 32,000 | 3,751 | 3,750 | **3,958** | +5.5% |
| 64,000 | 3,455 | 3,455 | **3,629** | +5.0% |

**What changed in the 26 September image.** The optional [3-bit W3A4 weights](#faster-decode-and-prefill-3-bit-w3a4-weights-optional); a fused Gated DeltaNet speculative-verify kernel, exact against the previous path (the MXFP4 arm returns the same twelve greedy outputs as the 24 September release) and worth +1.5% weighted decode; and `GPU_MAX_HW_QUEUES=1`, which removes a slower decode mode that some fresh server processes on the R9700 started in.

Sampled output content and accepted-token work can differ; these are serving-throughput measurements, not identical-output timing.
Nominal prefill depths correspond to median actual prompt lengths 1516.5, 5894.5, 11802, 23549.5 and 47016.5.

Every run: 40/40 decode, 192/192 concurrency and 40/40 prefill scored requests (plus the fixed warmups), and no serving errors. Each run repeats its twelve greedy outputs after the benchmark. Median C1 decode forward time: 28.3–28.4 ms (24 Sept), 28.0 ms (MXFP4), 22.4–22.5 ms (W3A4). The W3A4 timing runs used an earlier calibration of the same 3-bit format; the tensor layout and runtime are identical, so the timing applies to the published weights.

Decode has five scored requests per category after one warmup. Prefill has eight scored requests per depth after two warmups. Category values are means of two complete runs, not selected across repeats; the two W3A4 runs differ most on file edit (179.0 and 211.1 tok/s) and chat (132.5 and 139.1 tok/s).

[Machine-readable results](benchmarks/2026-09-26-w3a4/numbers.json) · [Benchmark page](benchmarks/2026-09-26-w3a4/README.md).

## Native serving

Activate the supported environment listed below, then install and serve:

```bash
python -m pip install https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/download/v0.3.4/paiton_vllm_plugin-0.3.4-py3-none-any.whl
paiton serve qwen38-nvfp4
```

Paiton automatically downloads and verifies the native bundle and reuses the
pinned checkpoint in your Hugging Face cache. Missing checkpoint files are
downloaded from the publisher. To reuse an existing local copy, run
`paiton --model-dir /path/to/model serve qwen38-nvfp4`; successful preparation
remembers that path for later launches.

Use `paiton --prepare-only serve qwen38-nvfp4` to prepare without starting the
server, then `paiton --offline serve qwen38-nvfp4` for offline operation.
Paiton options precede `serve`; vLLM options such as `--port` follow the model.
See the [native setup guide](../../docs/NATIVE_EXECUTION.md) for installation,
offline use and troubleshooting. The container commands in the [quickstart](README.md) remain supported.

- **Native bundle:** `qwen38-rocm10-native-20260921`; downloaded and verified automatically.
- **Checkpoint:** `unsloth/Qwen3.8-27B-NVFP4`, revision `f0b7c9e722f5565102fff8481c99e4d86ae099c7`.
- **Existing runtime:** Python 3.12, vLLM `0.29.0`, Torch `2.12.0+rocm10.0.0`, ROCm SDK 10.0.0; one `gfx1201` R9700. Full ABI/package pins appear in `paiton models`.
- **Preset / profile:** `qwen38-nvfp4` / `qwen38-nvfp4-w4a8-text-65k`.
- **Serving behavior:** Explicit text-only NVFP4→MXFP4 requantization, FP8 activations, FP8 KV, FP16 recurrent cache, 65K context, APC off, no speculation. Original weights stay unchanged; conversion is lossy and occurs only in device memory at model load. Existing upstream warmup/graph compilation remains.
- **API:** `http://127.0.0.1:18982/v1`, model name `Qwen3.8`. Wait for readiness; `curl http://127.0.0.1:18982/health` checks the server.

The shorter command uses the shared native resolver and the same installed
Python. `paiton --profile qwen38-nvfp4-w4a8-text-65k vllm serve /models/existing-qwen38-nvfp4`
also works. The source checkpoint is preserved. See the
[validation and compatibility notes](../../docs/NATIVE_EXECUTION.md#validation-status)
for exactly what was tested.


## Earlier releases

How to run an earlier image, comparisons with earlier images, and the releases before 5 October are in the
[history](HISTORY.md).
