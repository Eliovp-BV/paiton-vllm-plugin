# DeepSeek-V4.1-Flash-1214 on two R9700s

[![Video: DeepSeek V4.1 Flash on two R9700s (MP4)](media/paiton-deepseek-v41-flash.png)](media/paiton-deepseek-v41-flash.mp4)

[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (763B parameters,
40 layers, 384 routed experts per layer, 6 picked per token) on two AMD Radeon AI PRO R9700 cards (32 GB each),
served through vLLM 0.29's OpenAI-compatible server with the Paiton plugin. Our own engine runs the model: HIP kernels
for both cards, and a CPU pool for the experts that do not fit on the cards. There is no PyTorch or Triton in the engine.

Our pack has 2.63 bits per expert weight on average, scale factors included: 14 of the 40 layers are fully in 3-bit, the
other 26 are in 2-bit with the down projection in 3-bit. The original ships these weights in 4-bit.

The model is far larger than 64 GB of VRAM. About 2,755 of its 15,360 routed experts live on the two cards in
our low-bit pack (2-bit and 3-bit, 32.0 GB). The other experts stay in host RAM, and the CPU computes the
ones a token picks from there (AVX2). The engram lookup tables (203 GB) stay on NVMe and are read as needed. That is
why this release needs a host with a lot of RAM and why the CPU and its RAM bandwidth set part of the decode speed
([Requirements](#requirements)).

All numbers on this page: the test machine's two R9700s at 300 W, Ryzen Threadripper 3960X, 256 GB DDR4, one request
at a time ([BENCHMARKS.md](BENCHMARKS.md) has every run and how we measured it).

| | Release |
|---|---|
| Decode, BetterBench weighted, greedy, 1 request | **77.3 tok/s** |
| First token, prompt of 4K / 16K / 64K tokens | 2.79 / 7.20 / 23.20 s |
| Prompt reading, the same prompts | 1,444 / 2,236 / 2,753 tok/s |
| Accuracy: KL to the original model, chat / long prompts | 0.0731 / 0.0867 |
| Longest prompt + answer | 65,600 tokens |
| Server ready after start | 285-320 s |

Decode was 77.54 / 77.09 tok/s on two fresh servers. The prompt rows are medians of three fresh servers, each reading the
prompt for the first time. The prompts have 4,031, 16,104 and 63,863 tokens. In two of the three 64K reads the driver paused the cards, for 0.9 and 0.5 s.
See [Known issues](#known-issues).

[Start](#start) · [Requirements](#requirements) · [Use the server](#use-the-server) · [Draft model](#draft-model) · [Options](#options) ·
[Accuracy](#accuracy) · [Known issues](#known-issues) · [Files](#files)

## Start

```bash
git clone https://github.com/Eliovp-BV/paiton-vllm-plugin.git
cd paiton-vllm-plugin
bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh
```

The first start downloads the weights (400 GB) from
[EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4](https://huggingface.co/EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4) into `~/paiton-models/ds41-1214` and checks every file against
`SHA256SUMS`. Later starts reuse them. Put the folder on an NVMe drive with `--models-dir /path`: the engram tables are
read from it while the server runs.

In our test on a server with a fast connection, 21 GB came at 68 MB/s. At that speed the whole download would take about
1 hour 40 minutes; yours depends on your connection. If the download stops, run the same command again. Finished files are kept, but in our test
the files that were only partly there started again from zero. The two largest files are 101 GB each. The first start also
reads every file once for the checksums, which took 3 minutes on that server.

The server is ready when it prints `Paiton DS41-1214: ready on port 8000`. On the test machine that takes 285-320 s:
most of it is reading the expert tier into RAM and locking it there. The server answers on this machine only
(127.0.0.1); `--host 0.0.0.0` serves other machines.

## Requirements

| | Needed | Test machine |
|---|---|---|
| GPUs | 2x Radeon AI PRO R9700 (32 GB, gfx1201) | 2x R9700 at 300 W |
| PCIe | Gen4 x16 per card or better; experts and prompts cross the link | Gen4 x16 root port per card, 28.4 GB/s measured per card |
| CPU | x86-64 with AVX2; more cores and memory channels should help | Threadripper 3960X, 24 cores (Zen 2) |
| Host RAM | 96 GB to start; 256 GB or more for full speed (below) | 256 GB DDR4-2666, 4 channels, 67.8 GB/s measured read |
| Disk | 400 GB on NVMe for the weights | 12 TB NVMe |
| Software | Linux with the amdgpu driver (ROCm 7.1 or newer), Docker | Ubuntu 24.04.5, kernel 6.17.0-1028-oem, amdgpu-dkms 7.1.3 |

Host RAM: the server sizes its host-RAM expert cache from the host. It takes the smaller of the host's RAM and the
container limit (`--memory`, 228 GB by default). From that it sets aside 24 GB for the engine and vLLM
and some free room for the OS: 25 GB at the default size, never less than 16 GB. The rest, up to the 179 GB of the whole
expert set, goes to the expert cache, locked in RAM. If the cache would get less than 24 GB the server refuses to start
and says why. A PC with 64 GB is refused, because it reports only about 62 GB. When the cache holds fewer experts than the whole host set, the
missing ones are read from the NVMe drive as they are needed. On such a host, about 17.5 GB of the cache (8.75 GB per
card) holds the experts that sit on the cards between prompts and come back to the host during prefill. They are among
the most used experts, so this is part of the working set, not a separate cost. The cards' own experts (about 32 GB)
are read from the drive at start-up and take no room in the expert cache; they pass through the kernel's page cache,
which the kernel can reclaim.
So far we have only measured this release with 256 GB of RAM. With less RAM the server reads more experts from the SSD, so answers come more slowly. If the demand is there, we will look into a version that works with less system memory. Expect slower decode with it.

The decode speed depends on the host more than on most of our releases. For most output tokens the CPU reads expert weights
from host RAM, and the cards wait for the CPU on part of each step. More memory bandwidth should help; we have no
like-for-like comparison of hosts for this version yet.

## Use the server

It is an OpenAI-compatible server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), with the model name `ds41`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "ds41",
  "messages": [{"role": "user", "content": "Write a haiku about a GPU."}],
  "max_tokens": 2000
}'
```

Tool calls work through `tools` in the request, with `tool_choice` `"auto"`; the server parses the model's DeepSeek V4.1 tool-call format.
For `"required"` and named functions see [Known issues](#known-issues). Thinking text comes back in `reasoning`.

The server runs one request at a time; further requests wait in line. Stop it with:

```bash
docker stop paiton-ds41
```

## Draft model

The engine runs a small draft model: the model's own three multi-token-prediction stages, 7.9 GB on disk and 4.3 GB of
VRAM on the second card. In each decode step it guesses up to 5 next tokens, and the full model checks them in one
pass, so a step can give several tokens. On our BetterBench prompts (greedy) a step gives 2.41 tokens on average:
file editing 3.89, JSON 3.41, math 3.13, summarization 2.97, code 2.50, chat 2.29, reasoning 1.88, prose 1.83. The numbers above are for short prompts. After long prompts we have only measured answers of 192
tokens, on one kind of text. This release has no option to turn the draft model off.

If a request uses a presence, frequency or repetition penalty, logit_bias or allowed_token_ids, drafting is off for that
request, so its answer is written more slowly. The same holds for requests that ask for log-probabilities.

## Options

```bash
bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh --help
```

| Option | Default | What it does |
|---|---|---|
| `--models-dir DIR` | `~/paiton-models` | where the weights are downloaded and read |
| `--port N` | 8000 | port of the server |
| `--host ADDR` | 127.0.0.1 | address the port listens on |
| `--max-model-len N` | 65600 | longest prompt + answer |
| `--pin auto\|1\|0` | auto | lock the expert cache in RAM (auto locks it; a cache that does not fit is refused, see above) |
| `--memory SIZE` | 228g, or the host's RAM if smaller | memory limit of the container; the expert cache is sized from it |
| `--split-balance auto\|1\|0` | auto | share the prompt work between the cards by load (auto turns it off when a card's PCIe link is slower than Gen3 x16 or Gen4 x8) |
| `--offline` | off | use only the weights already in `--models-dir` |
| `--image REF` | the release image | run another image tag |
| `--dry-run` | off | print the docker command and exit |
| `--long-prompt-shortcut` | off | read prompts over 8,192 tokens faster by computing less of them, [see below](#shortcut-for-long-prompts) |

The container accepts only the options shown by `--help` and stops on any other. You can't pass vLLM's own options through.
The server's vLLM settings, such as one request at a time and the whole prompt in one step, belong to the engine. Answers can go
wrong if you start vLLM in this container yourself with other settings.

## Shortcut for long prompts

```bash
bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh --long-prompt-shortcut
```

This starts another image that reads prompts over 8,192 tokens faster. It is off by default, and no other number on this page
was measured with it. The shortcut computes the upper half of the model only for the last 2,560 tokens of the prompt instead of
the last 8,192. Shorter prompts and the decode steps run the same code in both images.

By design that leaves out nothing that can reach the answer: layers 0 to 19 compute the whole prompt, layer 20 stores what
the later layers can look up for the whole prompt, and in the part after that the oldest token that can matter is 2,541 before the end.
The design is no proof that the answers stay as good. An expert that fewer than 16 tokens of a part of the prompt need runs on the
processor, and there the server skips picks with a small weight. With fewer tokens computed, that happens to more experts.
When every expert ran on the cards and nothing was skipped, the answers with and without it were identical, but that was one test
with one 16K prompt and a second turn, 321 tokens. We don't know how much of the difference comes from the skipping.

| Prompt | First token, default | First token, with the shortcut |
|---|---|---|
| about 11.8K tokens | 5.70 s (5.55-6.76) | 4.29 s (4.18-5.29) |
| 16,104 tokens | 7.20 s (7.10-7.25) | 5.84 s (5.75-6.04) |
| about 23.5K tokens | 9.06 s (8.78-11.67) | 7.52 s (7.41-8.57) |
| 63,863 tokens | 23.20 s (22.45-23.23) | 20.84 s (20.68-24.25) |

Medians of three fresh servers, with the range in brackets. One of the three servers took 3.30 s for the 4K prompt, with 0.6 s in it during which the driver had paused the cards. Another one took 24.25 s for the 64K prompt, with 3.5 s of such a pause in it.

**Quality: two tests failed, the third and largest passed.** We fixed each rule before its test.
The first compared our own answers with and without the shortcut. The first choice had to be the same at 99 % of 845 positions, so at 8 of them at most it could differ. After 455 positions it already differed at 10, and we stopped. The KL between the two was 0.0024; the limit was 0.002.
The second compared both with the original model: on six new texts, the KL to the original model may grow by at
most 0.002, at the upper end of the 95 % interval. It grew by 0.0006 on average, but the interval runs from -0.0023 to +0.0047, so
this test couldn't rule out a loss. Most of the growth came from one text of 16,320 tokens. Over all twelve texts, six of them read before the rule was fixed,
there is no average loss: -0.0007, interval -0.0029 to +0.0017.
These two tests had 6 texts each and ran with an older choice of the experts kept on the cards, not with the released one. They stay failed.
The final test, with 72 texts and the released choice: passed. The rule was fixed before its single run. The texts have 8,332 to 63,027 tokens: code, prose, chat and tables. With the shortcut the KL to the original was 0.00004 higher (95 % interval -0.0008 to +0.0009; the rule allowed up to +0.0018 at the upper end), and the first choice was the same as the original's 0.12 points less often (the rule allowed 1 point). Swapping experts between RAM and the cards was off in this test, while the server does swap. The test ran on two R9700S cards.

The answers with and without the shortcut still differ. On these 72 texts the KL between the two is 0.0023, about as much as in the first test, so
they don't show that the first rule would pass now. If we add that to the default's KL on long prompts, we get 0.0890 instead of 0.0867
(0.08668 + 0.00006 + 0.00231; the first two parts are explained under [Accuracy](#accuracy)). The texts behind those two parts have
at most 16,384 tokens.

On the 60 long-context questions under
[Accuracy](#accuracy) the version with the shortcut got 52 right, the default 51, and the original 52 in each of its two passes.
60 questions are too few to show a small loss.

## Accuracy

| Test | Questions | Original, two passes | This release |
|---|---|---|---|
| HumanEval+ (code) | 164 | 89.6 / 90.2 % | 90.9 % |
| GSM8K (math word problems) | 1,319 | 93.9 / 94.3 % | 94.6 % |
| MMLU-Pro (knowledge) | 1,400 | 82.4 / 83.1 % | 81.1 % |
| IFEval (following instructions) | 541 | 88.7 / 87.2 % | 87.6 % |
| Long context, 16K to 64K tokens | 60 | 86.7 / 86.7 % | 85.0 % |
| KL, chat prompts (lower is closer) | 58 | 0 | 0.0731 |
| KL, long prompts (lower is closer) | 119 | 0 | 0.0867 |

Over all 3,484 questions the release got 87.8 % right and the original 88.1 % in its first pass and 88.4 % in its second. Against the first pass that is 0.4 points less before rounding (95 % interval -1.1 to +0.4), so we measured no clear difference overall. The first pass was the one that counts, by rules we fixed before our release answered its first question. For MMLU-Pro we used 100 questions from each of 14 subjects, not the full set. The release is lower there: by 1.3 points against the first pass (-2.7 to +0.1) and by 1.9 against the second (-3.3 to -0.6), which points to a small real loss. IFEval's scorer varies by a few tenths of a point between runs on the same answers. Both sides answered the same questions with the same prompts and scoring, at temperature 0 and without thinking. The original ran on two MI355X cards with an open-source inference server. Ours is the real server with drafting on, on two R9700S cards (the server version of the R9700) in another machine than the one used for the speeds. The answers to the questions come from that server, not from a software model. We haven't tested thinking mode, sampled answers or more than 64K tokens of context this way.

The accuracy and coding tests ran on build163v, an earlier build with the same expert pack. At temperature 0 this release gave the same answers as build163v, token for token: the same eight test requests on each of three servers, 5 to 63,863 prompt tokens long, and all 58 BetterBench answers.
The second part of the KL was measured on build163, an earlier build of the same engine. The changes since then don't touch
what it measured: they affect drafted answers, random sampling, and very short prompt pieces right after a cancelled or
one-token request.

AIME 2025 (competition math, with thinking) isn't in the table because its answers are sampled at random and the original
ran once, not twice. With 30 problems, four tries each, the original got 119 of 120 right and this release 115. Averaged per
problem that is 3.3 points less (95 % interval: 7.4 less to 0.7 more). The interval includes 0, but 30 problems are too few to
rule out a loss of a few points. The release also thinks longer: 814 more tokens per answer on average (95 % interval: 287 to
1,341), about 19 %, so you wait longer for an answer. This ran on the released build on two R9700S cards.
It ran without the long-prompt shortcut.

KL is the divergence of our output distribution from the original model's (a BF16 run of the original weights); 0 is
identical.
The KL is a sum of measurements, not one run of the finished image. The first part is the pack with its settings in a software model on another GPU (MI355X), including the skipped experts and the 8-bit inputs: chat 0.0726 (95 % interval 0.0628 to 0.0826), long 0.0867 (0.0762 to 0.0985). The second part is what sharing the prompt work between the two cards adds, measured with our engine: chat 0.0005 (-0.0001 to 0.0011) on the same 58 texts, long 0.00006 (-0.0003 to 0.0004) on 40 of the 119 texts. All long texts in these two parts have between 4,096 and 16,384 tokens, so for longer prompts we have no direct number for either part. The accuracy test, with questions of up to 64K tokens, ran with the prompt work shared between the cards. The intervals belong to the parts; we have none for the total.

These things make our output differ from the original model:

1. The experts are in our 2-bit and 3-bit pack (14 layers (10, 11, 24-31, 36-39) all 3-bit; the other 26 layers 2-bit with the down projection in 3-bit); the original ships them in 4-bit (MXFP4).
2. By default, when a token picks a host-RAM expert with a routing weight under 0.155 (of the six picks' total of 1),
   the server skips that expert. In our test run that was about 66 % of the picks from host RAM.
   The KL numbers above include it.
   Experts on the cards are never skipped. This release has no switch to turn it off.
3. The output head is in 8 bits; the original has it in BF16.
4. The expert layers compute with 8-bit integer inputs.

In prompts over 8,192 tokens, layers 21 to 39 compute only the last 8,192 tokens. They read everything older from what the lower layers stored.
This saves time, but the output isn't exactly the same as when every layer computes the whole prompt. We compared the two on 20 different texts of
8,196 to 8,254 tokens: the model's first choice was the same at 1,278 of 1,300 positions, and the average KL between the two was 0.0020.
Measured against the original model on the same 20 texts, both are equally far away (KL 0.119 and 0.120). That test ran on build163v, on two
R9700S cards.

The shared experts (FP8) and the engram tables (E4M3) are the original weights, byte for byte.

## Known issues

- Slow starts on some machines: on our second machine, a two-socket server with two R9700S cards, the server took 520, 810 and 955 s to get
  ready in three starts and almost 18 minutes in another. The test machine needs 285-320 s. Part of the cause is probably in the Linux kernel. When
  the cards run with translated memory addresses (IOMMU type `DMA` or `DMA-FQ`), the kernel has to find a free address range for memory
  it maps for them, and that search can get very slow. Its log then shows "soft lockup" or "hard LOCKUP" messages with `iova` in the call
  trace. It probably explains only part of the wait: registering the expert memory, one of the steps that need this search,
  took 1 to 4 minutes in the logs we looked at. The test machine runs in `identity` mode, which doesn't need this search, and its log has no such message.
  `cat /sys/class/drm/card*/device/iommu_group/type` shows the mode, one line per graphics chip in the machine. By the kernel's
  source code, translated mode is the default for these cards on Intel boards with VT-d switched on, and on AMD boards from Linux 7.4 on. We haven't
  measured a desktop PC in this mode, and we haven't tested whether another mode helps. A fix was proposed to the kernel developers in May and June 2026, but on 24 December we didn't
  find it in the main kernel yet.
- The driver sometimes pauses the graphics cards for a moment. In the test of this release 9 of 99 prompt requests were held up like that for more than 0.2 s, 3 of them for more than a second, at most 2.7 s. Over five test runs that day, on two builds and in two configurations, it was 31 of 452; in one earlier run it was 18 of 174, at most 5.2 s. Most of this happens soon after a start. Over 23 server starts, the pauses in the first five minutes added up to 2.8 s on a typical start, and to between 0.1 and 10.2 s in all, whether or not a request was running. Six servers ran for 9 to 14 minutes: after the first five minutes, five of them had no pause of 0.05 s or more, and one had a single pause of 0.12 s. We don't know how it is after hours.
  We haven't proven the cause yet.
- Another program that uses a lot of memory on the same machine can pause requests for seconds at a time, even if it uses
  little CPU: the kernel then moves memory pages the cards are using. In one case, on an earlier build, 11.8K-token
  prompts took 22 to 67 s instead of about 9 while a test script ran beside the server. Leave the machine to the server
  when response time matters.
- If the cards are paused, the server waits up to 180 s for them. After that it stops with
  `tp2: card 0 exchange error 0x1` instead of answering wrongly, and the running request fails. Start it again with the
  same command. If a card really hangs, it can take about 6 minutes until the server stops (an estimate).
  `DS41_TP2_TIMEOUT_S=60 bash run-ds41.sh` sets another limit in seconds.
- The two cards exchange data directly over PCIe, and that data can arrive late. This release has a safeguard against it, but
  it isn't perfect. We ran a test program with the same safeguard on two R9700s. In exchanges of 64 rows, the largest size of
  this kind, at most 2 of 562,479 were read too early. In 1.29 million exchanges of the small sizes used while an answer is
  written, none was. Prompt pieces of more than 64 tokens use another form of the exchange, which this count doesn't cover; in
  its own tests we found no wrong value. If it happens in the server, it can change an answer without an error message.
  We are working on a version that checks what it reads and reads it again if needed.
  The accuracy tests above, AIME included, ran on servers with the same exchange code, so any such fault during them is already in
  their scores. The KL figures don't show that.
- The first request after start is slower in its first decode steps, just after the first token; later ones are not.
- On our test machine the first 6.7K-token prompt after a start took 7.8 s to its first token on one server and 4.6 s on another; the next one took 4.4 s on both.
  In a later test we started five servers of the default version and sent the same prompt twice to each. The first took 4.6 s on all
  five, the second between 4.4 and 6.7 s. In two other checks the second took 6.9 and 7.2 s. Each time the second was slow, the driver had
  paused the cards.
- On a two-socket server the first long prompt after a start can take over a minute. The slow search in the
  Linux kernel described above may be the cause, but we haven't shown that. Later prompts are normal.
- One request at a time. Several users wait in line.
- The original's model card recommends an output limit of at least 256K tokens. Here prompt and answer together can have at most 65,600 tokens.
- JSON output isn't supported: don't use `response_format` or `structured_outputs`. Our engine doesn't hold the model to the format, but vLLM
  still checks the answer and ends the request when it leaves the format. On the running server, a `response_format` request worked in 0 of 12
  tries when the prompt didn't mention JSON, in 7 of 24 when it asked for JSON, and in 6 of 6 when it asked for bare JSON without a code fence.
  The others failed with HTTP 500 or with an error in the stream. `structured_outputs` with a choice failed with HTTP 500 in 6 of 6.
  Leave these options out, ask for bare JSON in the prompt, and check the answer in your client.
- `tool_choice` `"required"` and a named function are accepted, but they behave like `"auto"`, the default when a request has `tools`:
  the model decides whether it calls a tool. A call isn't guaranteed, and with a named function the model may call another tool.
  Many libraries use a named function to get structured answers. Check in your client that the call is there and is the right one.
  Look at `tool_calls` itself, not at `finish_reason`: with `"required"` it said `tool_calls` even when a whole (not streamed)
  answer was plain text, and with a named function it said `stop` even when there was a call.
  We tested this on a running server with this build, on a second machine with two R9700S cards. None of the 24 requests with `"required"` or
  a named function failed, whole or streamed. All 12 whose question fitted the tool got a right call with valid arguments; the other 12
  got plain text.
- `bad_words` and `prompt_logprobs` have no effect. The server only writes a warning to its log.
- `/v1/completions` with `echo` and `logprobs` together fails with HTTP 500.
- Text only. The original model also takes images; this release does not.
- The same prompt can get a different answer when other requests came before it, even at temperature 0. This
  includes sending the same prompt twice in a row. The server skips
  low-weight experts only when they are not in GPU memory, and earlier requests decide which experts are there. GPU and
  CPU also round slightly differently. The same requests in the same order after a fresh start gave the same answers in
  our tests.
- With sampling, the same `seed` doesn't repeat a text either: in our test 6 of 6 pairs differed.
- On a PC whose RAM can't hold all experts, the same prompt can give a slightly different answer from one run to the next,
  because the result can depend on how fast the SSD delivers an expert.
- The same prompt can give slightly different text on two hosts if `--split-balance` is on for one and off for the other.
- We have not measured this version with less than 256 GB of RAM (see [Requirements](#requirements)).
- Prefix caching is off: every request reads its whole prompt.

## Files

| File | What it is |
|---|---|
| `run-ds41.sh` | starts the server in the release image |
| `BENCHMARKS.md` | every measured run, with settings and prompts |
| Image | `ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261223-r1` @ `sha256:a1c8f1c12abaca73c3d03f1f4f1dfe1e37b9e79ecac58537ec9fa1871a35c86c` |
| Weights | [EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4](https://huggingface.co/EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4), revision `7eed2caadde3056fc2eca5d232288cfaa7a4a93d` |
