# Muse-Glimmer-1.5-30B benchmarks

## r1 (23 December 2026)

Every speed on this page was measured on one image in two runs: run 1 on 23 December 2026, 21:37 UTC, run 2 on 24 December 2026, 01:03 UTC, and the long prompts in runs of their own on 24 December 2026, on the two AMD Radeon AI PRO R9700s of our test machine at 300 W (AMD Ryzen Threadripper 3960X, 256 GB of RAM). In run 1 one card served the 3-bit set and the
other the 4-bit set; after half of the run they changed places with fresh servers. Run 2 repeated only rows with several requests at once, because the memory clock check of run 1 left too few valid rounds there. Each server started through `run-muse-glimmer.sh` with no other option than the weight set and local folders for the weights.

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:muse-glimmer-1.5-30b-rocm10-vllm033-20261223-r1` @ `sha256:8b82b62b848d066f5ab197bcfa4416efe5d838878d2ed611cc5b4d18c252ac99`. Measured on the build one step before this image. The last step corrected the notice file and added one comment line to 24 Python files; no code changed.
- Benchmark: BetterBench 26.12.1.1, temperature 0.7, top-p 0.95, top-k 20. Every request has a unique beginning, so the prefix cache never helps. With thinking, `reasoning_effort` is xhigh.
- We read the card's memory clock during every part. A part with a low clock does not count and is repeated. For prompts above 300,000 tokens we allow the clock to be one step lower in up to 15 % of the readings, all of them after the first 250,000 tokens, if the time is within 2 % of what the shorter prompts predict. We set these numbers after seeing four rejected measurements and before any new one.
- Raw results: [3-bit](benchmarks/2026-12-23-r1/3bit/) and [4-bit](benchmarks/2026-12-23-r1/4bit/), one JSON file for each part. We took out the host name and the card listing.

### One request

Medians in tokens per second, 20 replies for each category and column. The weighted decode is 30 % code, 20 % reasoning, 15 % prose, 15 % json, 10 % file_edit and 10 % summarization.

| Category | 3-bit, thinking | 3-bit, no thinking | 4-bit, thinking | 4-bit, no thinking |
|---|---|---|---|---|
| chat | 208.0 | 167.7 | 196.4 | 120.5 |
| code | 191.2 | 245.2 | 160.8 | 230.2 |
| file_edit | 251.9 | 312.4 | 227.7 | 273.2 |
| json | 251.6 | 318.3 | 215.5 | 266.2 |
| math | 226.8 | 304.3 | 183.5 | 252.0 |
| prose | 147.7 | 120.3 | 132.7 | 81.7 |
| reasoning | 167.8 | 132.5 | 137.7 | 115.1 |
| summarization | 326.4 | 338.7 | 272.6 | 269.6 |
| **weighted decode** | **208.6** | **231.0** | **178.0** | **198.6** |
| 95 % range | 197 to 223 | 213 to 259 | 168 to 186 | 182 to 214 |
| each half alone | 215.7, 205.9 | 251.6, 217.3 | 179.3, 175.9 | 204.2, 195.7 |

### Several requests at once

48 requests a round, spread over all eight categories, with thinking. Total is all output tokens divided by the wall time; with more than one valid round it is their mean. For the 3-bit set, 2, 4 and 8 requests are the valid rounds of both runs together. For the 4-bit set, 4 and 8 requests come from run 2 alone. All other rows are from run 1.

| Requests | 3-bit, tok/s | rounds | 4-bit, tok/s | rounds |
|---|---|---|---|---|
| 1 | 185.3 | 183.7, 186.8 | 160.9 | 159.4, 162.3 |
| 2 | 332.9 | 333.1, 327.5, 323.0, 348.2 | 287.0 | 291.0, 283.0 |
| 4 | 501.0 | 501.2, 504.4, 488.2, 510.0 | 458.5 | 461.7, 441.9, 471.8 |
| 8 | 707.8 | 702.4, 704.5, 712.9, 711.6 | 632.1 | 645.1, 626.8, 624.3 |

### Reading a prompt

One request, nothing in the cache, medians of 5 prompts up to 24K tokens and of 3 above. Tokens are the server's own count.

| Prompt, tokens | 3-bit, tok/s | first token, s | 4-bit, tok/s | first token, s |
|---|---|---|---|---|
| 1,666 | 3,372 | 0.50 | 3,358 | 0.50 |
| 6,068 | 3,437 | 1.76 | 3,516 | 1.74 |
| 7,963 | 3,456 | 2.30 | 3,503 | 2.28 |
| 11,942 | 3,403 | 3.51 | 3,474 | 3.45 |
| 23,900 | 3,269 | 7.31 | 3,330 | 7.17 |
| 31,751 | 3,191 | 9.95 | 3,249 | 9.83 |
| 46,810 | 3,036 | 15.42 | 3,091 | 15.17 |
| 63,997 | 2,884 | 22.18 | 2,926 | 21.92 |

### Long prompts

One request at a time, with drafts, `reasoning_effort` low. "From the cache" is the next turn of the same conversation. The decode speed is over two answers of 300 tokens behind the prompt. In brackets: how many readings a median stands on. In the second half of a 512K prompt both of our cards ran their memory one step slower at times. The first-token times are within 1 % of what the shorter prompts predict.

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

The answer tests, the KL and the memory tests ran on earlier builds of this image, with the same weights and the same kernels for the model itself; for the 4-bit set the drafter's library is newer now. With this build our 112 comparison texts came out the same, token for token: 48 for each weight set, and 16 sampled ones for the 4-bit set.

| | 16-bit model | 3-bit | 4-bit |
|---|---|---|---|
| KL to the 16-bit model, 127 test texts | 0 | 0.055 | 0.032 |
| KL, 359 reasoning texts | 0 | 0.034 | 0.024 |
| GSM8K, 2,638 answers | 97.0 % | 97.1 % (lost 8, won 9) | 97.0 % (lost 10, won 10) |
| HumanEval, 328 answers | 99.1 % | 97.9 % (lost 4, won 0) | 98.8 % (lost 3, won 2) |
| Facts found in prompts of 115K to 119K tokens, of 40 | 40 | 40 | 40 |

"Lost" and "won" count the answers that only the 16-bit model or only our set had right. QualityBench, the JSON tests and how all of this was measured are in the [model guide](README.md#accuracy).
