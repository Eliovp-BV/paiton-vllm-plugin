# Muse-Glimmer-1.5-30B benchmarks

## r1 (24 December 2026)

The speeds of short prompts were measured on the image below, in one run on 24 December 2026, 19:53 UTC. The long prompts were measured earlier on 24 December, on the build before it, with the same weights. All of it ran on the two AMD Radeon AI PRO R9700s of our test machine at 300 W (AMD Ryzen Threadripper 3960X, 256 GB of RAM). One card served the 3-bit set and the
other the 4-bit set; after half of the run they changed places with fresh servers, but for reading a prompt: there each set stayed on one card. Some parts were measured again later that evening, on the same image with fresh servers, because other programs ran on the test machine during the first try: the second round with thinking and without thinking of both sets, one round each of 3-bit with 1 and 4 requests and of 4-bit with 4 and 8 requests, and three prompt lengths of the 3-bit set (1.7K, 6.1K and 47K tokens). One round each of 4-bit with 1 and 2 requests was left out for the same reason. Each server started through `run-muse-glimmer.sh` with no other option than the weight set and local folders for the weights.

The speeds at [Meta's recommended sampling](#speeds-at-metas-recommended-sampling) are from a separate run on 25 December, with the image named there.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:muse-glimmer-1.5-30b-rocm10-vllm033-20261224-r1` @ `sha256:1ded49fc9a05141c5b517c253c418772d9e3c6f1ed239ebc69ca2a3753da4874`
- Benchmark: BetterBench 26.12.1.1, temperature 0.7, top-p 0.95, top-k 20. Every request has a unique beginning, so the prefix cache never helps. With thinking, `reasoning_effort` is xhigh.
- We read the card's memory clock during every part. A part with a low clock does not count and is repeated. For prompts above 300,000 tokens we allow the clock to be one step lower in up to 15 % of the readings, all of them after the first 250,000 tokens, if the time is within 2 % of what the shorter prompts predict. We set these numbers after seeing four rejected measurements and before any new one.
- Raw results: [3-bit](benchmarks/2026-12-24-r1/3bit/) and [4-bit](benchmarks/2026-12-24-r1/4bit/), one JSON file for each part. We took out the host name and the card listing.

### One request

Medians in tokens per second, 20 replies for each category and column. The weighted decode is 30 % code, 20 % reasoning, 15 % prose, 15 % json, 10 % file_edit and 10 % summarization.

| Category | 3-bit, thinking | 3-bit, no thinking | 4-bit, thinking | 4-bit, no thinking |
|---|---|---|---|---|
| chat | 246.8 | 162.0 | 208.3 | 121.2 |
| code | 192.8 | 314.0 | 163.9 | 254.9 |
| file_edit | 265.4 | 317.5 | 245.9 | 297.7 |
| json | 252.7 | 350.0 | 222.2 | 257.4 |
| math | 264.9 | 324.3 | 188.6 | 263.8 |
| prose | 153.0 | 104.6 | 133.1 | 87.9 |
| reasoning | 176.0 | 144.8 | 147.0 | 128.9 |
| summarization | 298.9 | 380.7 | 271.5 | 337.5 |
| **weighted decode** | **210.3** | **261.2** | **183.6** | **217.6** |
| 95 % range | 197 to 232 | 228 to 278 | 173 to 196 | 194 to 227 |
| each half alone | 212.7, 213.8 | 254.7, 254.3 | 182.7, 184.5 | 218.5, 212.4 |

### Speeds at Meta's recommended sampling

The table above and the one for several requests below use BetterBench's default sampling, temperature 0.7, top-p 0.95 and top-k 20. Without sampling settings in the request the server uses the ones Meta recommends: temperature 1.0, top-p 0.95, top-k 64. So we asked the same prompts at those settings.
Image `muse-glimmer-1.5-30b-rocm10-vllm033-20261225-r1.1`, 25 December 2026, one R9700 at 300 W for each set, thinking on (`xhigh`), nothing in the prefix cache.

| One request, weighted decode, tok/s (95 % range) | 3-bit | 4-bit |
|---|---|---|
| 1.0 / 0.95 / 64, two rounds | 196.0 (185 to 215) | 169.6 (156 to 180) |
| 0.7 / 0.95 / 20, one round on the same servers | 210.5 (198 to 231) | 185.5 (173 to 200) |

The engine needs the same time for a step at both settings, 25.50 ms with the 3-bit set and 30.25 ms with the 4-bit set. A step gives fewer tokens at 1.0: 4.65 in place of 4.90 with the 3-bit set, and 4.73 in place of 5.15 with the 4-bit set. The speeds are 7 and 9 % lower here, but the ranges overlap, so take that as a rough figure.

| One request at 1.0 / 0.95 / 64, median of 20 replies, tok/s | 3-bit | 4-bit |
|---|---|---|
| code | 186.9 | 158.6 |
| reasoning | 147.4 | 141.6 |
| prose | 140.5 | 138.9 |
| json | 228.1 | 192.3 |
| file_edit | 257.6 | 212.0 |
| summarization | 293.5 | 228.0 |
| chat (no weight) | 207.3 | 201.3 |
| math (no weight) | 230.3 | 196.7 |

| Requests at once, 1.0 / 0.95 / 64, total tok/s | 3-bit, mean (rounds) | 4-bit, mean (rounds) |
|---|---|---|
| 1 | 177.9 (181.0, 174.8) | 158.3 (158.5, 158.1) |
| 2 | 314.2 (315.5, 312.9) | 277.4 (275.9, 279.0) |
| 4 | 473.9 (494.0, 453.8) | 442.1 (440.0, 444.1) |
| 8 | 667.6 (660.9, 674.4) | 596.4 (599.0, 593.9) |

Each round is 48 requests: all output tokens divided by the time. Raw results: [2026-12-25-default-sampling](benchmarks/2026-12-25-default-sampling/), one JSON file for each part, without the host name and the card listing.

### Several requests at once

48 requests a round, spread over all eight categories, with thinking. Total is all output tokens divided by the wall time; with more than one valid round it is their mean.

| Requests | 3-bit, tok/s | rounds | 4-bit, tok/s | rounds |
|---|---|---|---|---|
| 1 | 198.6 | 198.1, 199.0 | 161.7 | 161.7 |
| 2 | 333.0 | 331.8, 334.2 | 297.1 | 297.1 |
| 4 | 504.5 | 489.2, 511.1, 513.1 | 459.7 | 473.8, 447.2, 458.1 |
| 8 | 702.0 | 702.0, 712.7, 691.2 | 649.9 | 645.2, 632.1, 672.3 |

### Reading a prompt

One request, nothing in the cache, medians of 5 prompts up to 24K tokens and of 3 above. Tokens are the server's own count, medians too: the two sets got different prompts of about the same length.

| Prompt, tokens, 3-bit / 4-bit | 3-bit, tok/s | first token, s | 4-bit, tok/s | first token, s |
|---|---|---|---|---|
| 1,681 / 1,661 | 3,382 | 0.50 | 3,432 | 0.48 |
| 6,064 / 6,053 | 3,466 | 1.76 | 3,473 | 1.74 |
| 8,017 / 7,979 | 3,461 | 2.31 | 3,500 | 2.28 |
| 11,900 / 11,965 | 3,432 | 3.46 | 3,472 | 3.45 |
| 23,890 / 23,823 | 3,287 | 7.27 | 3,332 | 7.15 |
| 31,918 / 32,009 | 3,201 | 9.97 | 3,246 | 9.87 |
| 46,825 / 46,761 | 3,046 | 15.37 | 3,091 | 15.13 |
| 63,875 / 63,988 | 2,890 | 22.10 | 2,931 | 21.83 |

### Long prompts

Measured on the build before this image, with the same weights. One request at a time, with drafts, `reasoning_effort` low. "From the cache" is the next turn of the same conversation. The decode speed is over two answers of 300 tokens behind the prompt. In brackets: how many readings a median stands on. In the second half of a 512K prompt both of our cards ran their memory one step slower at times. The first-token times are within 1 % of what the shorter prompts predict.

| Prompt, set | First token, s | from the cache, s | decode, tok/s | hidden facts found |
|---|---|---|---|---|
| 128K, 3-bit | 52.3 (3) | 0.51 (3) | 118 (3) | 6 of 6 |
| 128K, 4-bit | 52.2 (3) | 0.50 (3) | 98 (3) | 6 of 6 |
| 256K, 3-bit | 139 (2) | 1.06 (2) | 87 (2) | 4 of 4 |
| 256K, 4-bit | 139 (2) | 1.03 (2) | 75 (2) | 4 of 4 |
| 512K, 3-bit | 415 (3) | 2.02 (4) | 68 (4) | 4 of 4 |
| 512K, 4-bit | 417 (2) | 2.01 (4) | 65 (4) | 4 of 4 |

Prompts that were read while a large copy of another job ran on the test machine are left out of the times and were measured again. The facts count from the whole first run.

### Accuracy

The speeds with short prompts and the size of the KV cache were measured on this image itself. The answer tests, the KL, the memory tests, the JSON tests, the start times and the long prompts come from earlier builds of it, with the same weights. With this build our 112 comparison texts came out the same, token for token: 48 for each weight set, and 16 sampled ones for the 4-bit set.

| | 16-bit model | 3-bit | 4-bit |
|---|---|---|---|
| KL to the 16-bit model, 127 test texts | 0 | 0.055 | 0.032 |
| KL, 359 reasoning texts | 0 | 0.034 | 0.024 |
| GSM8K, 2,638 answers | 97.0 % | 97.1 % (lost 8, won 9) | 97.0 % (lost 10, won 10) |
| HumanEval, 328 answers | 99.1 % | 97.9 % (lost 4, won 0) | 98.8 % (lost 3, won 2) |
| Facts found in prompts of 115K to 119K tokens, of 40 | 40 | 40 | 40 |

"Lost" and "won" count the answers that only the 16-bit model or only our set had right. QualityBench, the JSON tests and how all of this was measured are in the [model guide](README.md#accuracy).

## Pictures (24 and 25 December 2026)

Measured with `--vision` on the same two cards. The KV cache sizes with pictures were measured on this image itself, and so were the 3-bit set's memory use and first-token times with pictures. The same for the 4-bit set, and the 1,000 picture questions, were measured shortly before, with the same picture code and libraries in the build before this one. After that, the part that opens picture files was repaired and the form of drafting for prompts with pictures was changed.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:muse-glimmer-1.5-30b-rocm10-vllm033-20261225-r1.1` @ `sha256:863723cc0c4d5024912ef399b1dd460117c11af24c9c54a09b1147f9e9ea82db`
- First token: one request with one picture on an idle server, nothing in the prefix cache, medians of 5 requests. The test pictures are plain ones that decode at once.
- Raw results: [2026-12-25-pictures](benchmarks/2026-12-25-pictures/)

| Picture | Tokens | 3-bit, first token, s | 4-bit, first token, s |
|---|---|---|---|
| 448 x 448 | 256 | 0.21 | 0.20 |
| 896 x 896 | 1,024 | 0.60 | 0.56 |
| 1920 x 1080 | 2,691 | 1.67 | 1.50 |
| 1792 x 1792 | 4,096 | 2.66 | 2.36 |

Answers to a prompt with a picture, 4-bit set, 8 requests at once, 60 requests: about 465 tok/s in total, and about 597 for the same question with the picture described in one sentence. One request alone with long thinking, six replies each: 103 to 110 tok/s with the 3-bit set, 91 to 93 with the 4-bit set.

240 other picture questions, three replies each at the default settings with `max_tokens` 8192, 4-bit set on the R9700: 572 of 720 answers right with our picture code and 571 with vLLM's. The replies were about the same length (1.6 % shorter with ours, 95 % interval 4.8 % shorter to 1.7 % longer).

The KV cache holds 932,282 tokens with the 3-bit set and 595,295 with the 4-bit set. How the picture questions were asked and counted is in the [model guide](README.md#how-well-it-reads-them).
