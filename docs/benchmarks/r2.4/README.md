# Qwen4-35B-A3B r2.4: BetterBench reports

The BetterBench 26.12.1.1 reports of the four r2.4 runs behind the speed tables in the
[model guide](../../../models/Qwen4-35B-A3B/README.md#head-to-head-on-one-r9700), as BetterBench wrote them. Each
`.html` file is BetterBench's own report (download it and open it in a browser); the `.json` file with the same name
holds its raw results.

| File | Weights | Run |
|---|---|---|
| `qwen4-35b-3bit-run1.html` / `.json` | 3-bit | first r2.4 run of the mirrored order |
| `qwen4-35b-4bit-run1.html` / `.json` | 4-bit | second |
| `qwen4-35b-4bit-run2.html` / `.json` | 4-bit | third |
| `qwen4-35b-3bit-run2.html` / `.json` | 3-bit | fourth |

All four ran on 14 December 2026 on one AMD Radeon AI PRO R9700 at 300 W with the r2.4 image
(`ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261214-r2.4`) and its default start command. The
model guide's tables show the mean of the two runs per weight set.
