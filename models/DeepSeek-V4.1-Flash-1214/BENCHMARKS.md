# DeepSeek-V4.1-Flash-1214 benchmarks

## r1 (2026-12-24)

Every number in this section comes from the test machine: two AMD Radeon AI PRO R9700 (32 GB) at 300 W, each on its
own PCIe Gen4 x16 root port, AMD Ryzen Threadripper 3960X (24 cores), 256 GB DDR4-2666 in 4 channels, Ubuntu 24.04.5,
kernel 6.17.0-1028-oem, IOMMU in identity mode. One server at a time, nothing else on the cards.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261223-r1` @ `sha256:a1c8f1c12abaca73c3d03f1f4f1dfe1e37b9e79ecac58537ec9fa1871a35c86c`
- Weights: [EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4](https://huggingface.co/EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4) revision `7eed2caadde3056fc2eca5d232288cfaa7a4a93d`
- Server settings: the release defaults of `run-ds41.sh` (one request at a time, 65,600-token context, draft model on,
  host-RAM tier locked, low-weight host experts skipped at 0.155). Runs before the image was built used the same
  engine library and settings from mounted files; the table says which.

### How we measured

- Decode: BetterBench 0.6.1, its 29 prompts over 8 categories, one warm-up pass and one measured pass (29 answers) per server, greedy
  (temperature 0), one request at a time, streamed. Decode tok/s of a request = output tokens / (time of the last token
  - time of the first token). "Weighted" is the weighted mean of the category medians: code 0.30, reasoning 0.20,
  prose 0.15, json 0.15, file_edit 0.10, summarization 0.10 (chat and math are measured but not weighted). Each prompt
  starts with a short fixed tag. Prefix caching is off, so no request reuses another's work. Every server is started fresh.
- Mirrored order: each comparison starts fresh servers in the order A, B, B, A, so slow drift of the host shows up as a
  difference between the two A runs. Both numbers of a pair are given.
- Text check: both B servers get the same requests in the same order after a fresh start, and must give the same answers
  (58 per server, both passes). The earlier runs compared the first
  200 characters of each answer, the release test the whole answers.
- Pauses: the driver sometimes pauses the cards. In the test of this release 9 of 99 prompt requests were held up like that for more than 0.2 s, 3 of them for more than a second, at most 2.7 s. Over five test runs that day, on two builds and in two configurations, it was 31 of 452; in one earlier run it was 18 of 174, at most 5.2 s. Most of this happens soon after a start. Over 23 server starts, the pauses in the first five minutes added up to 2.8 s on a typical start, and to between 0.1 and 10.2 s in all, whether or not a request was running. Six servers ran for 9 to 14 minutes: after the first five minutes, five of them had no pause of 0.05 s or more, and one had a single pause of 0.12 s. We don't know how it is after hours.
  We haven't proven the cause yet. Single requests are never left out because of a pause; a whole server is, if our
  check of the host stops it (next point).
  On another machine with two R9700S cards we also tested the exchange between the cards: eight whole requests, run on the released
  build while we provoked such pauses, gave exactly the same results as without them.
- Repeated servers: none in this release test.
- Prompt reading: one request with the prompt and 16 output tokens; we take the time to the first. Cold: the first request
  of that length on a fresh server, both servers given. Warm: the median of the requests after it (6 per server at 6.7K
  tokens, 3 at 16K and 64K). tok/s = prompt tokens / time to first token.
- Accuracy: KL divergence from the original model's distribution (a BF16 run of the original weights), over 58 chat
  prompts and 119 long prompts. It is a sum of measurements, not one run of the finished image; the parts are under
  the accuracy table.


### Decode

rc89, rc90 and rc91 are earlier test runs with other expert packs, not the release pack. The
release test has the release pack and the released engine.

| Run | Date (UTC) | Engine build | Settings | Weighted tok/s (two servers) | ms per step | Tokens per step | Note |
|---|---|---|---|---|---|---|---|
| rc89 B | 22 Dec 05:5x | build150 | u24 3-bit pack, skip 0.145, native engram, 2 MB pages, fp8 shared expert | 75.61 / 75.94 | 31.93 / 31.82 | 2.345 | engram dedup on, earlier reader |
| rc89 A | 22 Dec 05:5x | build150 | previous candidate (row-FP4 engram, skip 0.115) | 67.90 / 68.64 | 35.23 / 34.96 | | |
| rc90 B | 22 Dec | build150 | rc89 B with engram dedup off | 75.40 / 75.69 | 32.38 / 32.60 | | |
| rc90 A | 22 Dec | build150 | rc89 A with engram dedup off | 67.77 / 66.95 | 35.27 / 35.89 | | |
| rc91 N | 22 Dec | build155 | rc90 B with engram dedup on | 76.57 / 75.21 | 31.67 / 32.10 | | |
| Release test | 23 Dec 14:42-14:59 | build163y | release pack, skip 0.155 | 77.54 / 77.09 | 31.49 / 31.63 | 2.41 | |
| rc90 B again | 23 Dec 00:54-02:19 | build150 | four servers | 75.54 / 75.28 / 75.88 / 75.07 | 32.09 / 32.34 / 31.95 / 32.17 | | |

Median decode per category in the release test (tok/s, two servers): chat 67.0 / 65.4, code 81.7 / 81.2, file_edit 95.6 / 94.8, json 83.2 / 81.8, math 100.7 / 101.7, prose 65.0 / 64.7, reasoning 65.9 / 65.9, summarization 80.6 / 80.9.

The second server in the release test ran the finished image, the first one the same library outside it. Both gave the same answers on all 58 requests (full texts compared) and the same text on a 6.7K-token prompt read twice. The image you download is that image with one changed file, which handles tool calls. A server started from it gave the same 58 answers again.

Coding, 23 Dec, on build163v (the build before this one, with the same greedy answers): the 164 HumanEval tasks, one pass on one fresh
server, temperature 0, without thinking. The answers came at 105.4 tok/s overall; the median task had 108.2 tok/s (62-133). One
answer was cut off at the limit of 2,048 tokens. We measured only the speed here, not whether the code is right.

### Prompt reading, our own prompts

The rc89 B rows use an earlier pack, not the release pack.

| Run | Prompt tokens | Warm: first token (s) | Warm tok/s | Cold: first token (s), two servers | Cold tok/s |
|---|---|---|---|---|---|
| rc89 B | 6,700 | 6.57-6.60 | about 1,017 | | |
| rc89 B | 16,384 | 12.36-12.37 | about 1,325 | | |
| rc89 B | 65,536 | 37.82-37.92 | about 1,731 | | |
| Release test (two servers, one warm request each) | 6,700 | 4.39 / 4.40 | 1,526 / 1,523 | 7.83 / 4.58 | 856 / 1,463 |

### Prompt reading, public test prompts

First reads on three fresh servers. The 4K, 16K and 64K prompts are publicly available test texts. The BetterBench prompts
come from its own generator, which draws new text for every request.

| Prompt | Servers x prompts | First token, median (range) | Prompt reading, median (range) |
|---|---|---|---|
| 4,031 tokens | 3 x 1 | 2.79 s (2.78-2.85) | 1,444 tok/s (1,412-1,450) |
| BetterBench depth 16000, about 11.8K tokens | 3 x 8 | 5.70 s (5.55-6.76) | 2,075 tok/s (1,736-2,124) |
| 16,104 tokens | 3 x 1 | 7.20 s (7.10-7.25) | 2,236 tok/s (2,222-2,268) |
| BetterBench depth 32000, about 23.5K tokens | 3 x 8 | 9.06 s (8.78-11.67) | 2,601 tok/s (2,021-2,675) |
| 63,863 tokens | 3 x 1 | 23.20 s (22.45-23.23) | 2,753 tok/s (2,749-2,845) |

Two more lengths, on build163v (the build before this one, with the same greedy answers), on two fresh servers:

| Prompt | Servers x prompts | First token, median (range) | Prompt reading, median (range) |
|---|---|---|---|
| BetterBench depth 8000, about 5.9K tokens | 2 x 8 | 3.31 s (3.28-3.40) | 1,788 tok/s (1,771-1,803) |
| BetterBench depth 64000, about 47K tokens | 2 x 8 | 16.24 s (15.99-16.84) | 2,896 tok/s (2,794-2,948) |

- In two of the three 64K reads the driver paused the cards, for 0.9 and 0.5 s.
- Each server first reads "hi" and a 3,810-token warm-up prompt, then the 4K, 16K and 64K prompts twice each. The table has the
  first read. The BetterBench prompts come after that, each with a new random tag, so nothing is reused.
  The first two per server are warm-ups and are not counted.

### Accuracy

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
On each side the scorer marked one right answer as wrong because of how it was written; read by hand it is 116 against 120.
It ran without the long-prompt shortcut.

The KL is a sum of measurements, not one run of the finished image. The first part is the pack with its settings in a software model on another GPU (MI355X), including the skipped experts and the 8-bit inputs: chat 0.0726 (95 % interval 0.0628 to 0.0826), long 0.0867 (0.0762 to 0.0985). The second part is what sharing the prompt work between the two cards adds, measured with our engine: chat 0.0005 (-0.0001 to 0.0011) on the same 58 texts, long 0.00006 (-0.0003 to 0.0004) on 40 of the 119 texts. All long texts in these two parts have between 4,096 and 16,384 tokens, so for longer prompts we have no direct number for either part. The accuracy test, with questions of up to 64K tokens, ran with the prompt work shared between the cards. The intervals belong to the parts; we have none for the total.

KL by pack:

| Pack | Chat KL | Long KL |
|---|---|---|
| Release (14 layers (10, 11, 24-31, 36-39) all 3-bit; the other 26 layers 2-bit with the down projection in 3-bit) | 0.0731 | 0.0867 |
| rc89 B pack (u24 3-bit, skip 0.145, fp8 shared), software model only | 0.0755 | 0.0924 |

### Start-up and memory

| | Release image |
|---|---|
| Server ready after start | 285-320 s |
| Host RAM locked for the expert tier | 179 GB |
| Experts on the cards (card 0 / card 1) | 1,597 / 1,158 |

