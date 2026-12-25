# Qwen4-35B-A3B r2.4: QualityBench reports

The QualityBench v0.5.0 reports behind the
[QualityBench table](../../../../models/Qwen4-35B-A3B/README.md#qualitybench-on-one-r9700) in the model guide, as
QualityBench wrote them, for all four builds and for QualityBench's own comparison of each r2.4 build with each other
engine. "View" opens a report in the browser; you can also download the `.html` file and open it (it works offline).
The `.json` file with the same name is the results summary in QualityBench's `bench.qualitybench.v1` format.
The files name version 0.4.0, because the program at the tag v0.5.0 still prints that number.

We changed two fields in the files of the other two engines and in the four comparisons: `engine` and `precision` say
"Engine A" or "Engine B" and "4-bit-class weights" in place of the engine's name, version and weight label. Everything
else is as QualityBench wrote it.

| Report | View | Files |
|---|---|---|
| r2.4 3-bit | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/qwen4-35b-3bit.html) | `qwen4-35b-3bit.html` / `.json` |
| r2.4 4-bit | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/qwen4-35b-4bit.html) | `qwen4-35b-4bit.html` / `.json` |
| Engine A, 8 tasks | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/engine-a.html) | `engine-a.html` / `.json` |
| Engine A, needle task (its single-request 131,072-token setup) | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/engine-a-needle.html) | `engine-a-needle.html` / `.json` |
| Engine B | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/engine-b.html) | `engine-b.html` / `.json` |
| Comparison: r2.4 3-bit against Engine A | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/compare-3bit-vs-engine-a.html) | `compare-3bit-vs-engine-a.html` / `.json` |
| Comparison: r2.4 3-bit against Engine B | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/compare-3bit-vs-engine-b.html) | `compare-3bit-vs-engine-b.html` / `.json` |
| Comparison: r2.4 4-bit against Engine A | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/compare-4bit-vs-engine-a.html) | `compare-4bit-vs-engine-a.html` / `.json` |
| Comparison: r2.4 4-bit against Engine B | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/compare-4bit-vs-engine-b.html) | `compare-4bit-vs-engine-b.html` / `.json` |
| The four builds side by side | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.4/qualitybench/comparison.html) | `comparison.png` / `comparison.html` (task scores with 95 % intervals and model memory on the card; the `.html` version has hover details and a table view) |

All runs ran on 14 December 2026, each build on one AMD Radeon AI PRO R9700 at 300 W, with
`qualitybench run --thinking off` and the default tasks. r2.4 ran the release image
(`ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261214-r2.4`) with its default start command
plus `--max-logprobs 64`. Engine A and Engine B ran with their own 4-bit-class weights and their documented
single-card setups; how each one ran is in the
[model guide](../../../../models/Qwen4-35B-A3B/README.md#qualitybench-on-one-r9700). The perplexity task failed on
both other engines (no prompt log-probabilities, or fewer than the 64 per position it asks for), so their reports
list it as failed and show no perplexity.
