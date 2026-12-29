# DeepSeek-V4.1-Flash-1214 benchmarks

## r3 (2026-12-28)

r3 has the same weights as r1 and r2. It has faster kernels and starts on PCs with 64 GB of RAM. With 128 GB it uses the expert cache differently, which makes long prompts faster. Some faults in the server are repaired.
The speeds below were measured on 27 December on the test machine described under [r1](#r1-2026-12-24), with two R9700s at 300 W.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261228-r3` @ `sha256:5860dfb9457b76d6e32444f410a83730ad1e7ec1da63c914eaf79134b091319e`
- With the shortcut for long prompts: `ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261228-r3-long-prompt-shortcut` @ `sha256:b6a77fb8bfd20af2b75a4db6b65c8570f759a4bc7f42a3f3c30c09c16a52a27b`

Decode, BetterBench weighted, greedy, one request, finished images on fresh servers in mirrored order (r2, r3, r3, r2). Each server answers the 29 prompts twice, and the second pass counts:

| Image | Weighted tok/s (two servers) |
|---|---|
| r2 | 77.42 / 77.46 |
| r3 | 80.54 / 81.21 (mean 80.9) |

### Time to the first token

In seconds, first read of each text on each server. The case reports are generated texts built from one sentence pattern in which only names, drugs and numbers change. The documentation is that of Node.js 22, the source code is Python 3.12's standard library.
The 11.8K and 23.5K rows are BetterBench prompts behind long text: median and range of 16 reads on two servers.
The servers for case reports and BetterBench prompts ran in the order r2, r3, r3, r2 with the engine libraries of both versions; those for documentation and source code were the finished images.

| Prompt | r2 (two servers) | r3 (two servers) |
|---|---|---|
| Case reports, 4,031 tokens | 2.83 / 4.62 | 2.79 / 4.86 |
| BetterBench, about 11.8K tokens | 5.70 (5.50-5.84) | 5.71 (5.61-5.94) |
| Case reports, 16,104 tokens | 7.15 / 7.19 | 7.11 / 7.33 |
| BetterBench, about 23.5K tokens | 9.05 (8.87-9.19) | 9.12 (8.94-9.37) |
| Case reports, 63,863 tokens | 25.58 / 26.68 | 22.87 / 22.61 |
| Documentation, 4,028 tokens | 3.37 / 3.31 | 3.29 / 3.31 |
| Documentation, 16,028 tokens | 8.09 / 8.03 | 8.14 / 7.95 |
| Documentation, 62,028 tokens | 24.37 / 24.68 | 24.79 / 24.56 |
| Source code, 4,028 tokens | 3.31 / 3.31 | 3.40 / 3.31 |
| Source code, 16,028 tokens | 8.30 / 8.15 | 8.30 / 8.21 |
| Source code, 62,028 tokens | 24.96 / 25.01 | 25.40 / 24.83 |

The image with the shortcut for long prompts passed its own release test on 28 December. It gave the same answers as r2's shortcut image. Decode in the second BetterBench pass was 80.5 tok/s against 77.4 for r2's shortcut image, one server each. Its prompt times, in the same form as above:

| Prompt | r3 with the shortcut |
|---|---|
| Case reports, 4,031 tokens | 2.80 / 2.79 |
| BetterBench, about 11.8K tokens | 4.30 (4.21-4.38) |
| Case reports, 16,104 tokens | 5.90 / 5.75 |
| BetterBench, about 23.5K tokens | 7.62 (7.47-7.73) |
| Case reports, 63,863 tokens | 20.92 / 20.44 |
| Documentation, 4,028 / 16,028 / 62,028 tokens | 3.30 / 6.59 / 22.84 (one server) |
| Source code, 4,028 / 16,028 / 62,028 tokens | 3.31 / 6.83 / 22.58 (one server) |

In r3's release test the driver held up 3 of 90 prompt requests for more than 0.2 s, at most 2.3 s. Read a second time on the same servers, without a pause, the 4,031 tokens took 2.75 s. The driver also held up r2 in 3 of the first reads of case reports: 63,863 tokens, 3.3 s; 4,031 tokens, 1.8 s; 63,863 tokens, 4.1 s. So the table above makes r2 look slower there than it is.

Without the reads that a driver pause of more than 0.2 s held up, and with the second reads included, r3 against r2 (a minus sign means that r3 is faster):

| Prompt | r2 | r3 | Difference |
|---|---|---|---|
| Case reports, 4,031 tokens | 2.73 s | 2.75 s | +0.6 % |
| BetterBench, about 11.8K tokens | 5.69 s | 5.73 s | +0.7 % |
| Case reports, 16,104 tokens | 7.17 s | 7.22 s | +0.7 % |
| BetterBench, about 23.5K tokens | 9.04 s | 9.14 s | +1.1 % |
| Case reports, 63,863 tokens | 22.41 s | 22.46 s | +0.2 % |
| Documentation, 4,028 tokens | 3.28 s | 3.26 s | -0.6 % |
| Documentation, 16,028 tokens | 8.00 s | 7.99 s | -0.1 % |
| Documentation, 62,028 tokens | 24.56 s | 24.55 s | 0.0 % |
| Source code, 4,028 tokens | 3.28 s | 3.30 s | +0.8 % |
| Source code, 16,028 tokens | 8.14 s | 8.19 s | +0.5 % |
| Source code, 62,028 tokens | 24.78 s | 24.92 s | +0.6 % |

### r3 by RAM size

| RAM in your PC | Decode, tok/s | Documentation, 16K | Documentation, 62K | Case reports, 64K | Measured with |
|---|---|---|---|---|---|
| 64 GB | 32.3 | 26.82 s | 79.39 s | 50.25 s | r3's image, one server |
| 96 GB | 44.3 | 22.72 s | 65.48 s | 42.73 s | r3's image, one server |
| 128 GB | 62.7 | 20.25 s | 38.29 s | 26.40 s | r3's image, one server |
| 192 GB | 76.7 | 12.26 s | 37.77 s | 28.09 s | r3's image, one server |
| 256 GB | 84.1 | 8.04 s | 24.67 s | 22.74 s | r3's image, two servers; case reports: r3's engine library, two servers |

The time columns are the seconds to the first token. All servers ran on our 256 GB test machine on 27 and 28 December. We limited their memory to what Linux reports on a smaller PC
(62, 94, 125 and 188 GB; 228 GB for the full size). We haven't tested a real PC with less RAM: there the desktop and other programs share the memory, so close the big ones. Fewer memory channels can make it slower too.
With 192 GB r3 still uses the cache as r2 did. That is why very long prompts are not clearly faster there than with 128 GB.
Decode is each server's first pass over the 29 BetterBench prompts. r3's main decode number is the second pass, so the 256 GB row differs a little. Where two servers ran, the table has their mean. With one server per size, a difference of about 3 % in decode can be chance.
Every long prompt was read for the first time on its server. The very first prompt after a start isn't in the table: one of 6,700 tokens took 15.4 s with 64 GB, 11.6 s with 96 GB, 13.4 s with 128 GB, 8.2 s with 192 GB and 5.6 s with 256 GB.
These are speeds shortly after a start; we haven't measured them after hours of work.

The kind of text matters: the case reports follow one sentence pattern and need fewer different experts than documentation or source code, so they are read faster.
**Your drive matters.** With less than 256 GB the server reads experts from the drive while it works. Our test machine has a fast data-centre SSD
(Samsung MZPLJ12T, PCIe 4.0 x8, 7.6 GB/s in our test). While it answered the 29 prompts of the decode test, the server read 102 GB from it with 192 GB of RAM, 354 GB with 128 GB, 1,028 GB with 96 GB and 1,899 GB with 64 GB, the last two at 3.3 and 4.5 GB/s on average.
These are reads, not writes. With a slower drive, expect lower speeds than ours, most of all with 64 and 96 GB. We haven't measured other drives.

Decode in the second pass was 79.6 tok/s with 192 GB, 62.5 with 128 GB, 46.3 with 96 GB and 31.7 with 64 GB. More prompt times with r3's image, one server per size:

| Prompt | 192 GB | 128 GB | 96 GB | 64 GB |
|---|---|---|---|---|
| Case reports, 4,031 / 16,104 / 63,863 tokens | 3.77 / 9.09 / 28.09 s | 4.69 / 9.25 / 26.40 s | 7.76 / 14.37 / 42.73 s | 9.34 / 17.25 / 50.25 s |
| Documentation, 4,028 / 16,028 / 62,028 tokens | 5.73 / 12.26 / 37.77 s | 13.20 / 20.25 / 38.29 s | 12.45 / 22.72 / 65.48 s | 14.82 / 26.82 / 79.39 s |
| Source code, 4,028 / 16,028 / 62,028 tokens | 5.85 / 12.62 / 37.79 s | 13.71 / 20.73 / 38.56 s | 12.18 / 23.00 / 66.34 s | 15.03 / 27.19 / 79.91 s |

The 4K prompts of documentation and source code ran right behind a 64K prompt. With less than 256 GB they show a cache that another prompt has just filled, not a fresh server.

With 128 GB we compared both ways to use the expert cache on fresh servers in mirrored order, two of each, before the image was built. r2 keeps the experts that decoding uses in RAM while it reads a long prompt. r3 doesn't do that at this size.

| 128 GB of RAM | r3's choice | As in r2 |
|---|---|---|
| Documentation, 62,028 tokens | 39.67 / 39.55 s | 58.36 / 58.24 s |
| Case reports, 63,863 tokens | 29.94 / 30.33 s | 43.86 / 41.73 s |
| Documentation, 16,028 tokens | 19.77 / 19.73 s | 19.69 / 19.57 s |
| Decode, first BetterBench pass | 62.17 / 62.07 tok/s | 60.10 / 59.91 tok/s |
| Decode right after documentation, 62,028 tokens | 34.9 / 34.1 tok/s | 51.1 / 49.9 tok/s |
| Decode right after documentation, 16,028 tokens | 30.2 / 30.6 tok/s | 36.0 / 36.9 tok/s |

With r3's choice the prompt pushes the answer's experts out of the cache, so the answer right behind a long prompt comes more slowly. First token and an answer of 128 tokens together took 43.3 / 43.3 s against 60.8 / 60.8 s after 62,028 tokens, and 24.0 / 23.9 s against 23.2 / 23.0 s after 16,028. After the case reports the answer was not slower.

### Late first tokens

Measured on 29 December on the test machine with r3's published image. Eight fresh servers: four started as published on 28 December, four with `HSA_USERPTR_FOR_PAGED_MEM=0`, in turn. Each read the same 31 prompts of 11.6K to 11.9K tokens. `run-ds41.sh` passes the setting since 29 December.

| 124 requests each | Without the setting | With it |
|---|---|---|
| Held up by the driver for more than 0.2 s | 10 | 0 |
| Longest hold-up | 8.5 s | 0.05 s |
| Average time to the first token | 5.88 s | 5.64 s |
| Longest time to the first token, per server | 14.0 / 5.8 / 8.9 / 5.8 s | 5.8 / 5.9 / 5.8 / 5.9 s |

All 10 were on two of the four servers. In the reads that weren't held up, the setting made no difference (5.63 and 5.64 s).
One more server each ran with the setting and its memory limited to 94 and 62 GB: no request was held up, and the longest first token took 9.7 and 11.5 s. All ten servers gave the same answers (16 tokens per prompt).
We didn't measure decode with the setting on r3. All other numbers on this page were measured without it.

### Same answers

At temperature 0, r3 gave the same answers as r1 on all 58 BetterBench requests and on the eight test requests of 5 to 63,863 prompt tokens, token for token, on every server. On 12 more long texts and on the log-probabilities of 4 others it matched r2.
That is why the accuracy results under r1 carry over. We didn't repeat them for r3.
With less RAM the answers stayed the same too: 70 answers were equal with 64, 96, 128, 192 and 256 GB on the test machine. On our second machine (two R9700S cards), 45 answers with 62, 96, 125 and 128 GB matched those of a server with every expert in RAM (the 128 GB server still used the cache as r2 does), and with the shortcut the same held at 62 and 96 GB.

## r2 (2026-12-25)

r2 has the same weights and settings as r1. New are a check on the data the cards send each other and, on a PC with less RAM, which experts stay in RAM after a long prompt.
Machine, prompts and method are those of r1 below.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261225-r2` @ `sha256:a1da95ed9072928e511ecebf4e468ce7b22eaf68d49acad7aaf831490e735c3e`
- With the shortcut for long prompts: `ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261225-r2-long-prompt-shortcut` @ `sha256:3a0ece7c64b8c9bea262b39d512e5121117dd478845ba60597d2abd6f67f8581`

Decode, BetterBench weighted, greedy, one request, finished images on fresh servers in mirrored order (r1, r2, r2, r1):

| Image | Weighted tok/s (two servers) |
|---|---|
| r1 | 76.58 / 77.08 |
| r2 | 76.15 / 77.28 |

Time to the first token, in seconds. The text prompts are read for the first time on each server; the 11.8K and 23.5K rows are BetterBench
prompts behind long text. r1 and r2 here are the engine libraries on fresh servers, in the order r1, r2, r2, r1, r2. The first r1 server
isn't in the table. It ran twice, and both times the driver paused the cards, for 8.7 and 10.8 s in total. Later that day
we measured both again in turn (r1, r2, r2, r1). r1's two servers of that round are in the table, r2's are not. Without the reads that the driver
paused, r2 was 1.7 % slower than r1 at 63,863 tokens in that round, and within 0.8 % of r1 at the other lengths.
r1's 24.00 s had a pause of 1.4 s in it.

| Prompt | r1 (three servers) | r2 (three servers) | r2 with the shortcut (three servers) |
|---|---|---|---|
| 4,031 tokens | 5.16 / 3.55 / 2.80 | 2.80 / 2.80 / 5.40 | 5.40 / 2.79 / 2.80 |
| about 11.8K tokens | 5.61 s (5.48-5.81) | 5.67 s (5.52-5.81) | 4.33 s (4.22-8.16) |
| 16,104 tokens | 7.17 / 7.19 / 7.18 | 7.27 / 7.14 / 7.11 | 5.86 / 6.05 / 5.72 |
| about 23.5K tokens | 9.03 s (8.82-9.28) | 9.05 s (8.82-9.23) | 7.58 s (7.45-8.58) |
| 63,863 tokens | 22.39 / 24.00 / 22.52 | 22.49 / 22.50 / 22.57 | 21.12 / 20.91 / 20.72 |

The times above 3 s at 4,031 tokens come from the driver, which paused the cards during that read: 2.4 and 1.1 s on two of r1's servers, 2.8 s on one of r2's servers, 2.8 s on one of the shortcut's servers. Without a pause r2 needs about 2.8 s for it. In r2's test the driver held up 9 of 198 prompt requests for more than 0.2 s, at most 3.9 s.
The slowest reads with the shortcut had a pause of the cards by the driver in them: 3.9 s in the 8.16 s at 11.8K tokens, 1.1 s in the 8.58 s at 23.5K.

We compared r1 and r2 directly at 63,863 tokens in two rounds that day, with five fresh servers of each version in all and two reads on each. r2 needed 23.43 s on
average to the first token and r1 22.84 s. The driver had paused the cards for 0.72 s per read with r2 and 0.20 s with r1. That explains much of the difference,
perhaps not all of it: in the few reads with a pause of 0.2 s or less, r2 needed 22.89 s (4 reads) and r1 22.55 s (7 reads).
We can't say yet whether r2 gets more pauses than r1. One of the r2 servers was disturbed by other work on the machine; without it r2's average is 23.32 s.

Answers: all 58 BetterBench answers and all eight answers to the prompts of 5 to 63,863 tokens were the same as r1's, token for token, on every
server, with and without the shortcut (each against r1's own version).

Less RAM, default image, on our second machine (two R9700S cards), servers limited to 96 and 128 GB against one with every expert in RAM: the same 58 BetterBench
answers, and the same eight answers of 128 tokens with their log-probabilities. The same held at 96 GB for prompts of 64,500 tokens, with answers of up to 1,000 tokens, also with the slowed drive.
The shortcut image at 96 GB against one with every expert in RAM: the same 29 BetterBench answers, the same seven answers after prompts of 6,700 to 64,500 tokens, and one more 64,500-token prompt with the same log-probabilities. These tests used r1's containers with r2's two libraries and its launcher.
Later we ran the default image with 96, 128, 192 and 256 GB on our test machine, and all 35 answers we compared were the same at every size.

### r2 by RAM size

| RAM in your PC | Decode, tok/s | First token, 4K prompt | 16K prompt | 64K prompt |
|---|---|---|---|---|
| 96 GB | 43.2 | 7.64 s | 14.42 s | 42.72 s |
| 128 GB | 57.5 | 6.13 s | 12.60 s | 37.75 s |
| 192 GB | 69.2 | 3.82 s | 9.16 s | 28.52 s |
| 256 GB | 77.2 | 2.77 s | 7.50 s | 22.48 s |

One server per size. Our test machine always had its 256 GB in 4 channels; we limited the server's memory to what `run-ds41.sh` sets when Linux reports that much RAM
(`94g`, `125g` and `188g`; `228g` for 256 GB). A PC with fewer memory channels may be slower than the table. Each server answered the 29 BetterBench prompts once
and then, after two other requests, read the three long prompts (4,031, 16,104 and 63,863 tokens) for the first time, once each.
The 256 GB row is one server's single pass in this run; the decode table above is from two servers' second pass. With one run per size, a difference of about 3 % in decode can be chance.
The 7.50 s for 16K with 256 GB include a driver pause of 0.29 s; the table above has 7.11 to 7.27 s.
With less than 256 GB these are speeds shortly after a start. We haven't measured yet how fast a server is that has run for longer.
The very first prompt after a start isn't in the table and is slower: one of 6,700 tokens took about 15 s with 96, 128 and 192 GB, and 4.5 s with 256 GB.
The numbers come from our test machine: Threadripper 3960X (24 cores), DDR4-2666 in 4 channels (67.8 GB/s measured read).
**Your drive matters.** With less than 256 GB the server reads experts from the drive while it works. Our test machine has a fast data-centre SSD
(Samsung MZPLJ12T, PCIe 4.0 x8, up to 7.7 GB/s in our test). With 96 GB the server reads a lot from the drive: during the 317 s of the decode test it read about 1,000 GB, 3.3 GB/s on average.
With a slower drive, expect lower speeds than ours, most of all with 96 GB. We haven't measured other drives.

## r1 (2026-12-24)

Unless we say otherwise, the speeds in this section come from the test machine: two AMD Radeon AI PRO R9700 (32 GB) at 300 W, each on its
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
  On 29 December we found a cause and changed the start script, see [r3](#late-first-tokens). Single requests are never left out because of a pause; a whole server is, if our
  check of the host stops it (next point).
  On another machine with two R9700S cards we also tested the exchange between the cards: eight whole requests, run on r1's
  build while we provoked such pauses, gave exactly the same results as without them.
- Repeated servers: none in this release test.
- Prompt reading: one request with the prompt and 16 output tokens; we take the time to the first. Cold: the first request
  of that length on a fresh server, both servers given. Warm: the median of the requests after it (rc89 B: 6 per server at 6.7K
  tokens, 3 at 16K and 64K; release test: one). tok/s = prompt tokens / time to first token.
- Accuracy: KL divergence from the original model's distribution (a BF16 run of the original weights), over 58 chat
  prompts and 119 long prompts. It is a sum of measurements, not one run of the finished image; the parts are under
  the accuracy table.


### Decode

rc89, rc90 and rc91 are earlier test runs with other expert packs, not the release pack. The
release test has the release pack and r1's engine.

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

The second server in the release test ran the finished image, the first one the same library outside it. Both gave the same answers on all 58 requests (full texts compared) and the same text on a 6.7K-token prompt read twice. r1's public image is that image with one changed file, which handles tool calls. A server started from it gave the same 58 answers again.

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

These tests ran on other machines, and all but AIME on earlier builds; the text below the table says which.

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
1,341), about 19 %, so you wait longer for an answer. This ran on r1's build on two R9700S cards.
On each side the scorer marked one right answer as wrong because of how it was written; read by hand it is 116 against 120.
It ran without the long-prompt shortcut.

The KL is a sum of measurements, not one run of the finished image. The first part is the pack with its settings in a software model on another GPU (MI355X), including the skipped experts and the 8-bit inputs: chat 0.0726 (95 % interval 0.0628 to 0.0826), long 0.0867 (0.0762 to 0.0985). The second part is what sharing the prompt work between the two cards adds, measured with our engine: chat 0.0005 (-0.0001 to 0.0011) on the same 58 texts, long 0.00006 (-0.0003 to 0.0004) on 40 of the 119 texts. All long texts in these two parts have between 4,096 and 16,384 tokens, so for longer prompts we have no direct number for either part. The accuracy test, with questions of up to 64K tokens, ran with the prompt work shared between the cards. The intervals belong to the parts; we have none for the total.

In prompts over 8,192 tokens, layers 21 to 39 compute only the last 8,192 tokens and read everything older from what the lower layers stored. That is the default, and the output isn't exactly the same as when every layer computes the whole prompt. The KL on long prompts was measured with all layers computed over the whole prompt, so it doesn't include this. On 20 texts of 8,196 to 8,254 tokens
the model's first choice was the same with and without the cut at 1,278 of 1,300 positions, and the average KL between the two was 0.0020 (build163v, two R9700S cards).
In these texts the cut leaves out only 4 to 62 tokens, so this doesn't show how large the difference is for much longer prompts.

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
| Experts that stay on the cards (card 0 / card 1) | 1,597 / 1,158 |
| More experts on the cards, except while a prompt is read (card 0 / card 1) | 751 / 755 |

