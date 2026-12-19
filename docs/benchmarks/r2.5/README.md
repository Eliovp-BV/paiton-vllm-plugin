# Qwen4-35B-A3B r2.5: BetterBench reports

The BetterBench 26.12.1.1 reports of the eight runs behind the tables in
[BetterBench: no flags against `--kv-host auto`](../../../models/Qwen4-35B-A3B/README.md#betterbench-no-flags-against---kv-host-auto)
in the model guide, as BetterBench wrote them. "View" opens a report in the browser; you can also download the `.html`
file and open it (it works offline). The `.json` file with the same name holds its raw results.

| Weights | Start | Run | View | Files |
|---|---|---|---|---|
| 3-bit | no flags | 1 | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.5/qwen4-35b-3bit-noflag-run1.html) | `qwen4-35b-3bit-noflag-run1.html` / `.json` |
| 3-bit | `--kv-host auto` | 1 | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.5/qwen4-35b-3bit-kv-host-auto-run1.html) | `qwen4-35b-3bit-kv-host-auto-run1.html` / `.json` |
| 3-bit | `--kv-host auto` | 2 | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.5/qwen4-35b-3bit-kv-host-auto-run2.html) | `qwen4-35b-3bit-kv-host-auto-run2.html` / `.json` |
| 3-bit | no flags | 2 | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.5/qwen4-35b-3bit-noflag-run2.html) | `qwen4-35b-3bit-noflag-run2.html` / `.json` |
| 4-bit | no flags | 1 | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.5/qwen4-35b-4bit-noflag-run1.html) | `qwen4-35b-4bit-noflag-run1.html` / `.json` |
| 4-bit | `--kv-host auto` | 1 | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.5/qwen4-35b-4bit-kv-host-auto-run1.html) | `qwen4-35b-4bit-kv-host-auto-run1.html` / `.json` |
| 4-bit | `--kv-host auto` | 2 | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.5/qwen4-35b-4bit-kv-host-auto-run2.html) | `qwen4-35b-4bit-kv-host-auto-run2.html` / `.json` |
| 4-bit | no flags | 2 | [view](https://raw.githack.com/Eliovp-BV/paiton-vllm-plugin/main/docs/benchmarks/r2.5/qwen4-35b-4bit-noflag-run2.html) | `qwen4-35b-4bit-noflag-run2.html` / `.json` |

All eight ran on 16 December 2026 on our test machine with the r2.5 release candidate, one AMD Radeon AI PRO R9700 at
300 W per weight set: the 3-bit runs on one card and the 4-bit runs on the other, at the same time. Each card ran
six fresh servers one after the other in mirrored order: the four in this table, in the order shown, plus two
`--kv-host auto` servers at 499,712 (3-bit) and 262,144 (4-bit) tokens per request, run second and fifth, which are
not in the model guide's tables. The `--kv-host auto` servers in this table ran at 1,046,528 tokens per request
(`--max-model-len 1046528`), the length that `--kv-host auto` sets by default in r2.5. The model guide's tables show
the mean of the two runs per start and weight set.

We changed one thing in the files: the `--kv-host auto` reports carried our internal name for the test arm in front
of the flags in their "arm" note, and we removed it. Everything else is as BetterBench wrote it.
