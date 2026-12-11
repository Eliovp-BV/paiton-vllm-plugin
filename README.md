<p align="center"><img src="assets/paiton-banner.svg" alt="Paiton" width="100%"></p>

# Paiton

**Paiton makes local AI models run fast on the AMD Radeon AI PRO R9700.** On one 32 GB card Qwen4-35B-A3B reads
prompts of about 6,000 to 24,000 tokens at more than 13,000 tokens per second with the opt-in `--fast-prefill` (3-bit
and 4-bit weights), writes code at 407 tokens per second (4-bit, greedy, BetterBench code set)
and takes 262,144 tokens of context per request (up to 499,712 with the 3-bit weights). It also reads images, opt-in
with `--vision`.

Chat and coding models run in regular vLLM with the Paiton plugin and our own GPU kernels, behind an OpenAI-compatible
API. Image, video and 3D models come with an API, a command-line tool or a ComfyUI workflow. Each model has a
Docker launcher.

[![Latest release](https://img.shields.io/github/v/release/Eliovp-BV/paiton-vllm-plugin?label=release)](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/plugin-Apache--2.0-blue)](LICENSE)
[![Weights on Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/EliovpAI)

[New: Qwen4-35B-A3B](#new-qwen4-35b-a3b) · [How much faster](#how-much-faster) · [Pick a model](#start-here) ·
[Quick start](#quick-start) · [All models](#models) · [Requirements](#requirements) · [Documentation](#documentation) ·
[Support](#support)

## New: Qwen4-35B-A3B

Qwen4-35B-A3B now runs on one R9700 with 3-bit or 4-bit weights. One image holds both weight sets and our drafter,
which is on by default. The 3-bit set is faster and takes longer prompts; the 4-bit set is closer to the 16-bit model.
Add `--prefix-cache` so that a prompt that starts like a recent one reuses the cached part, `--vision` to send
images, and `--fast-prefill` for faster prompt processing with slightly different output.

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh                  # 3-bit
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --weights 4bit   # 4-bit
```

The server answers on this machine only (127.0.0.1:8000). To serve other machines, add `--listen 0.0.0.0 --api-key KEY`.

Two low-refusal weight sets run in the same image (`--weights 3bit-lowrefusal`, `--weights 4bit-lowrefusal`). They
answer requests the original model refuses, including harmful ones; you are responsible for how you use them. See
[Low-refusal weights](models/Qwen4-35B-A3B/README.md#low-refusal-weights).

| One R9700, 300 W | 3-bit | 4-bit |
| --- | --- | --- |
| Decode, 1 request, weighted (BetterBench) | 346.3 tok/s | 330.3 tok/s |
| Decode, 1 / 8 requests at once (total) | 287.8 / 813.0 tok/s | 272.9 / 747.3 tok/s |
| Prompt reading, 23,560-token prompt | 10,468 tok/s | 10,393 tok/s |
| Prompt reading, `--fast-prefill`, 8K / 32K depth (5,906 / 23,560 tokens) | 13,663 / 13,830 tok/s | 13,461 / 13,676 tok/s |
| Decode on code, 1 request, greedy (BetterBench code set) | 406.1 tok/s | 407.0 tok/s |
| Context per request | 499,712 tokens | 262,144 tokens |
| KV cache, default / `--fast-prefill` | 812,695 / 646,686 tokens | 582,656 / 421,840 tokens |

Want faster prefill (13K+)? Your KV cache shrinks to 646,686 tokens (from 812,695) on the 3-bit set and to
421,840 tokens (from 582,656) on the 4-bit set.

[Model guide](models/Qwen4-35B-A3B/README.md) ·
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3) ·
[3-bit weights](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4) ·
[4-bit weights](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4) ·
[3-bit low-refusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal) ·
[4-bit low-refusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal)

## How much faster

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speedup-dark.svg">
    <img src="assets/speedup-light.svg" width="900" alt="Bar chart: Paiton against the stock engine for eleven models on a Radeon AI PRO R9700, from 25.2 times faster (Qwen3.8 27B) to no gain (Wan2.2 TI2V-5B)">
  </picture>
</p>

Every bar compares Paiton with the stock engine for the same model on the same R9700. The gain depends on the model:
large for the language and image models where Paiton replaces most of the compute path, a few percent for the video
models, and none for Wan2.2 image-to-video. The 27B row was measured on 16 September; the current release is faster
(156 tok/s with the same MXFP4 weights, 180 tok/s with the 3-bit weights). Qwen3.8 Flash Next has no bar because its
16-bit original (360 GB) does not fit on two R9700s. Each model's guide has the workload, the date and the limits of
its numbers.

The 27B bar has a weak baseline: stock vLLM as run on 16 September (4.5 tok/s), with no draft model and the
checkpoint's 4-bit math emulated. In the same run another engine with the same DFlash2 draft model reached 99.3 tok/s,
and Paiton (113.5 tok/s) was 14 % faster than that.
[Source table and method](models/Qwen3.8-MXFP4-DFlash2/BENCHMARKS.md#three-engine-comparison).

<a id="start-here"></a>

## Pick a model

| You have | Your work | Run | What to expect |
| --- | --- | --- | --- |
| 1x R9700 | Fast chat, coding and tools, long prompts | [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md), 3-bit | 346.3 tok/s, 499,712 tokens per request |
| 1x R9700 | Qwen4-35B-A3B, most accurate | [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md), 4-bit, `--weights 4bit` | 330.3 tok/s, 262,144 tokens per request |
| 1x R9700 | Fast chat and coding | [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md), 3-bit | about 180 tok/s, 65K tokens per request |
| 1x R9700 | Coding agents, long documents | [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md), 3-bit, `--mode long-kv4` | 262K tokens per request, prefix caching, images with `--vision` |
| 1x R9700 | The most accurate answers | [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md), MXFP4 | about 156 tok/s, 65K tokens per request |
| 1x R9700 | Chat, tools and images with reasoning, the model's own output | [Inkling 2 Mini](models/Inkling-2-Mini/README.md) | 1,048,576 tokens per request; 97 to 106 tok/s at temperature 1.0 (LocalMaxxing matrix, one request), 161.3 tok/s greedy on 1,024-token prompts (`vllm bench serve`); published weights unchanged |
| 1x R9700 | Inkling 2 Mini for long prompts: documents, code bases, agents | [Inkling 2 Mini](models/Inkling-2-Mini/README.md#8-bit-prompt-steps---fp8-prefill), `--fast --fp8-prefill` | prompts read at 5,891 to 9,206 tok/s (8K to 128K tokens), 762,496 tokens per request; output close to the default, not the same |
| 1x R9700 | Inkling 2 Mini for interactive chat and coding, fastest replies | [Inkling 2 Mini](models/Inkling-2-Mini/README.md#super-fast-3-bit-image), `--w3` | 153 to 180 tok/s at temperature 1.0 (LocalMaxxing matrix, one request), 1,048,576 tokens per request; 3-bit experts, output close to the default |
| 1x RX 9070 XT or RX 9070 (16 GB) | Chat, tools and reasoning on a 16 GB card | [Inkling 2 Mini](models/Inkling-2-Mini/README.md#16-gb-cards) | 65,536 tokens per request, one request at a time, 83.3 tok/s greedy on our real-text set (measured on an R9700 held to 16 GB); 32 GB of RAM or more |
| 2x R9700 | A larger model, fastest | [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md), 3-bit | about 287 tok/s, 98K-token window; 128 GB+ of RAM |
| 2x R9700 | A larger model, most accurate | [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md), 4-bit | the 16-bit model's task scores, about 245 tok/s; 196 GB+ of RAM |
| 2x R9700 | Coding agents | [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md), 4-bit, `--prefix-caching` | 262K-token window; a repeated 200K-token prompt starts in under 1 s |
| 1x R9700 | Images, video or 3D | [Image](#image-generation) · [Video](#video-generation) · [3D](#3d-generation) | see the pictures below |

Speeds are for one request at a time; several requests at once add up to more (489 tok/s for eight requests on the 27B
3-bit, 712 tok/s on Flash Next 3-bit). The exact command, downloads and host requirements for each row are in the
model's guide. Prefer a browser? [Paiton Studio](https://github.com/Eliovp-BV/paiton-studio) runs Paiton in a browser
workspace on a Linux host.

<table>
  <tr>
    <td width="33%"><img src="models/FLUX.2-klein/assets/fox-paiton.png" alt="Fox image generated with FLUX.2 klein on an R9700"></td>
    <td width="33%"><img src="models/MiniMax-H3/assets/fox-15s-poster.jpg" alt="Frame from a 15-second MiniMax H3 video generated on a single R9700"></td>
    <td width="33%"><img src="models/Idol/assets/turntable-lighthouse.webp" alt="Turntable of a 3D lighthouse generated from one image with Idol on an R9700"></td>
  </tr>
  <tr>
    <td align="center"><a href="models/FLUX.2-klein/README.md">FLUX.2 klein</a>: text to image, about 1 s</td>
    <td align="center"><a href="models/MiniMax-H3/README.md">MiniMax H3</a>: video with stereo audio</td>
    <td align="center"><a href="models/Idol/README.md">Idol</a>: one image to 3D, 16 s</td>
  </tr>
</table>

**Latest release:** 11 December, Qwen4-35B-A3B r2.3 on one R9700 (image qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3): a fix for `--prefix-cache`,
where long replies could fall into an endless repeat ([issue 37](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/37)), faster prompt reading (13,830 tok/s
on a 23,560-token prompt with `--fast-prefill` on the 3-bit set) and decode (813.0 tok/s at 8 requests on 3-bit,
389.0 tok/s at 2 requests on 4-bit instead of 303.4), a prompt cached with `--prefix-cache` reusable after more new prompts
(four on the 3-bit set, three on the 4-bit set, instead of one), the launcher answers on 127.0.0.1
unless you add `--listen 0.0.0.0 --api-key KEY`, and backported vLLM fixes for 20 security advisories.
[Release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3) · [Model guide](models/Qwen4-35B-A3B/README.md).

Before that, on 9 December: Qwen4-35B-A3B r2.2 (prefill above 13,000 tok/s with the opt-in `--fast-prefill`, code
decode 407.0 tok/s, opt-in prefix caching with `--prefix-cache`). On 7 December: Qwen4-35B-A3B r2.1 (image input with `--vision`, 333.6 tok/s for one request on the
3-bit set). Before that, on 3 December: Qwen3.8 Flash Next image 20261203-kvc-v1 (prefix caching on the 3-bit at full decode
speed: 252.6 tok/s for one request instead of 215.4; hosts below 120 GB keep speculative decoding with it). Also on
3 December: Qwen3.8 27B image r8 (new 3-bit weights closer to the 16-bit model, faster first token in long
conversations) and Inkling 2 Mini v1.4.1 (the SSD prompt cache now restores prompts with the default drafter on).
v1.4.1 follows v1.4.0 of 2 December (on 16 GB cards the first token after a 32K-token prompt comes
after 13 s instead of 24; the prompt cache in system memory works with the drafter; large images are scaled down
instead of refused).
[r2.2 release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen4-35b-a3b-rocm10-vllm029-20261209-r2.2) ·
[27B release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/qwen38-rocm102-vllm032-20261202-r8) ·
[v1.4.1 release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/inkling-2-mini-rdna4-v1.4.1) ·
[v1.4.0 release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/tag/inkling-2-mini-rdna4-v1.4.0) ·
[earlier announcements](HISTORY.md).

<a id="run-with-a-managed-container"></a><a id="managed-containers"></a><a id="launch-commands"></a>

## Quick start

The shortest way to see Paiton work is **MiniCPM5-2B**, a small chat and coding model that starts with one command
and checks your setup. The Qwen3.8 27B needs two or three downloads first; its [guide](models/Qwen3.8-MXFP4-DFlash2/README.md#set-up)
lists them.
You need Git, Docker, `curl`, internet access for the first setup, and the GPU
requirements above. [Reserve 60 GB of disk space for the first installation](models/MiniCPM5-2B/BENCHMARKS.md),
including the container runtime.

### 1. Start the server

```bash
git clone --depth 1 https://github.com/Eliovp-BV/paiton-vllm-plugin.git
cd paiton-vllm-plugin
PAITON_BIND=127.0.0.1 ./models/MiniCPM5-2B/serve-docker.sh
```

The first launch downloads the container and model weights, then prepares the
runtime. Later launches reuse the cache. Leave this terminal running.

### 2. Send your first request

Open a second terminal. Check that the server is ready:

```bash
curl --fail -i http://127.0.0.1:8036/health
```

Once it returns **HTTP 200**, send a message:

```bash
curl --fail http://127.0.0.1:8036/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "minicpm5-2b",
    "messages": [{"role": "user", "content": "Explain binary search in two sentences."}],
    "max_tokens": 256,
    "temperature": 0
  }'
```

The response contains the model's answer in `choices[0].message.content`.

**Connect a client:** API base URL `http://127.0.0.1:8036/v1` · model `minicpm5-2b`.
This example accepts connections from this machine only. The
[MiniCPM guide](models/MiniCPM5-2B/README.md) covers network access, API keys and terminal chat.

### 3. Stop or choose another model

```bash
docker stop paiton-minicpm5-2b
```

Your downloaded weights and caches are retained. To start again, run
`PAITON_BIND=127.0.0.1 ./models/MiniCPM5-2B/serve-docker.sh` from the repository
folder. For another model, follow its guide below.

## Requirements

| Requirement | What you need |
| --- | --- |
| **GPU** | Radeon AI PRO R9700, 32 GB. Most guides run on a single card; Flash Next needs two. The [AMD Instinct](#amd-instinct) builds list their own GPUs. Other GPUs have not been qualified. |
| **Host** | Linux x86-64 with a working AMD GPU driver. Our test host runs Ubuntu 24.04 with kernel 6.17.0 and amdgpu-dkms 7.1.3 (MES firmware 0x91). Other distros, kernels and drivers are untested. The Flash Next guide asks for a ROCm 10 host driver; the other guides name no version. |
| **Two cards** | Flash Next runs on two R9700 with tensor parallel 2. We tested it with both cards at PCIe 4.0 x16. PCIe 3.0 and x8/x8 slot splits are untested: on one x8/x8 board the two cards do not start together yet ([issue 33](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/33), open). |
| **Containers** | Docker with access to `/dev/kfd` and `/dev/dri`. ComfyUI launchers also require Docker Compose. |
| **Host tools** | Git, `curl`, and for the Qwen3.8 27B and Flash Next downloads, Python 3 with `pip install huggingface_hub` (Flash Next: Python 3.10 or newer). |
| **Memory and storage** | Check your model's guide before downloading. Requirements depend on the model and selected profile. |

Free disk space for the first start (image sizes as Docker stores them, unpacked):

| Model | Disk |
| --- | --- |
| MiniCPM5-2B | 60 GB, the container runtime included |
| Qwen3.8 27B | about 103 GB with the 3-bit weights: the r8 image (68.1 GB), the target (23.4 GB), the draft model (2.1 GB) and the 3-bit weights (9.6 GB) |
| Qwen3.8 Flash Next | 116 GB (3-bit) or 133 GB (4-bit) of weights, plus the image: 41 GB for the 3-bit torch modes, 56 GB for the 4-bit and the other native modes, 70 GB for the 3-bit `--fn-worker native` |
| Inkling 2 Mini | 21.2 GB of weights and draft model and the image (a 23 GB download, 67 GB on disk); 9.6 GB more for the 3-bit image's expert files |

The compile and runtime caches the launchers write come on top.

Before the first Flash Next start, add `--dry-run` to the command
([Flash Next guide](models/Qwen3.8-Flash-Next/README.md#requirements)). It checks RAM, the GTT limit, the GPU links and
the disk, and prints what your host is missing.

The Docker launchers supply each model's inference environment. Keep the GPU
available to the selected model; run one model at a time on a single R9700.
If a start fails, see [Troubleshooting](docs/TROUBLESHOOTING.md).

<a id="model-library"></a><a id="reading-the-benchmarks"></a>

## Models

Each guide covers setup, profiles and support limits. Benchmark links include
the tested configuration, performance measurements and quality tradeoffs.

<a id="chat-reasoning-coding-and-visual-understanding"></a>

### Chat, reasoning and coding

These models provide an OpenAI-compatible API through vLLM.

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md) | Chat, coding, tools and image input on a single R9700; 3-bit or 4-bit weights with our drafter, up to 499,712 tokens per request | [Results](models/Qwen4-35B-A3B/README.md#speed) |
| [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md) | Chat and coding on a single R9700; accuracy, speed and long-conversation profiles | [Results](models/Qwen3.8-MXFP4-DFlash2/README.md#benchmarks) |
| [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md) | Chat and coding on two R9700s; 3-bit or 4-bit, with optional image input on supported 4-bit profiles | [Results](models/Qwen3.8-Flash-Next/BENCHMARKS.md) |
| [Inkling 2 Mini](models/Inkling-2-Mini/README.md) | Chat, coding, tools and image input on an R9700, 1,048,576 tokens per request, speculative decoding, an opt-in fast mode and a 3-bit image; the default image also runs on 16 GB RX 9070 XT and RX 9070 cards | [Results](models/Inkling-2-Mini/BENCHMARKS.md) |
| [MiniCPM5-2B](models/MiniCPM5-2B/README.md) | Lightweight chat, coding and tools | [Results](models/MiniCPM5-2B/BENCHMARKS.md) |
| [Qwen3.8 NEO CODER MAX 27B](models/Qwen3.8-NEO-CODER-MAX/README.md) | Coding and visual chat | [Results](models/Qwen3.8-NEO-CODER-MAX/BENCHMARKS.md) |
| [Qwen3-Coder 30B A3B](models/Qwen3-Coder-30B/README.md) | Code generation, review, testing and tools | [Results](models/Qwen3-Coder-30B/BENCHMARKS.md) |
| [GPT-OSS-20B](models/GPT-OSS-20B/README.md) | Reasoning, coding, tools and structured outputs | [Results](models/GPT-OSS-20B/BENCHMARKS.md) |
| [Ornith 1.5 35B A3B](models/Ornith-1.5/README.md) | Chat with optional reasoning | [Results](models/Ornith-1.5/BENCHMARKS.md) |

Earlier release: [Qwen3.8 27B Qronos](models/Qwen3.8/README.md), superseded by the
current Qwen3.8 27B guide above.

### Image generation

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [FLUX.2 klein 4B](models/FLUX.2-klein/README.md) | Text to image through ComfyUI, web or CLI | [Results](models/FLUX.2-klein/BENCHMARKS.md) |
| [Qwen-Image-2.1](models/Qwen-Image-2.1/README.md) | Image generation and editing through an API or CLI | [Results](models/Qwen-Image-2.1/BENCHMARKS.md) |
| [MiniMax-H3-Image](models/MiniMax-H3-Image/README.md) | Text to image and editing with reference images, 4 to 16 MP, through an API or CLI | [Results](models/MiniMax-H3-Image/README.md) |

### 3D generation

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [Idol](models/Idol/README.md) | One image to a 3D Gaussian splat (`.ply`) through a CLI | [Results](models/Idol/BENCHMARKS.md) |

### Video generation

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [FastWan FullAttn 5B](models/FastWan/README.md) | Text to silent video through ComfyUI | [Results](models/Wan2.2/BENCHMARKS.md) |
| [Wan2.2 TI2V-5B](models/Wan2.2/README.md) | Text or image to silent video through ComfyUI | [Results](models/Wan2.2/BENCHMARKS.md) |
| [MiniMax H3](models/MiniMax-H3/README.md) | Video with stereo audio from image and video references, through an API, CLI or ComfyUI node | [Results](models/MiniMax-H3/BENCHMARKS.md) |
| [LTX-2.5](models/LTX-2.5/README.md) | Text or image to video with audio, 704p and 1080p, through an API or CLI | [Results](models/LTX-2.5/README.md) |

<a id="meeting-recordings"></a><a id="meeting-notes"></a>

### Meeting notes (preview)

[Meeting](models/Meeting/README.md) is a review candidate for transcripts,
speaker labels and timestamped notes from recordings. Review generated notes
against the recording. Live Teams capture and Studio integration are unsupported.
[Benchmarks and limits](models/Meeting/BENCHMARKS.md).
<a id="amd-instinct-mi350p"></a><a id="amd-instinct"></a>

### AMD Instinct (CDNA4)

This repository has public, unoptimized builds for AMD Instinct GPUs (MI350P, MI355X). The Paiton engine behind our
MI350P and MI355X results is not part of this repository. To ask about it, use the
[contact form on eliovp.com](https://eliovp.com/contact?enquiry=paiton#contact-form). The
[MI350P guide](docs/MI350P.md) was measured on one MI350P.

| Model and guide | GPUs | Main use | Benchmarks |
| --- | --- | --- | --- |
| [Qwen3.8 Flash Next](docs/MI350P.md) | 1x MI350P | Stock vLLM with AMD's MXFP4 checkpoint, one command | [Guide](docs/MI350P.md) |
| [Kimi-K3.1-Pro](models/Kimi-K3.1-Pro/README.md) | 4x MI355X | Plain PyTorch community build of the 1.56 TB model; slow, one request at a time | [Results](models/Kimi-K3.1-Pro/BENCHMARKS.md) |

<a id="run-in-your-vllm-environment"></a><a id="native-cli"></a><a id="native-serving-presets"></a><a id="existing-commands-remain-supported"></a>

## Use your own vLLM environment

Already have a compatible vLLM installation? The pip-installable plugin supports
named presets inside their **exact supported runtime environments**. It does not
install or replace vLLM, PyTorch or ROCm.

Follow the [native installation guide](docs/NATIVE_EXECUTION.md) for supported
combinations, installation and verification. Preset capabilities differ from the
container releases; use the model's container guide for its published release profiles.

<a id="where-to-find-things"></a><a id="model-weights-and-existing-downloads"></a>

## Documentation

| Looking for | Guide |
| --- | --- |
| Reuse downloaded weights, configure caches or prepare offline | [Model weights and caches](docs/MODEL_WEIGHTS.md) |
| Install into a supported vLLM environment | [Native installation](docs/NATIVE_EXECUTION.md) |
| Use the older compatibility launcher | [Legacy vLLM launcher](docs/EXISTING_VLLM.md) |
| Build or validate native runtime packages | [Native packaging (contributors)](docs/NATIVE_PACKAGING.md) |
| Run Qwen3.8 Flash Next on an AMD Instinct MI350P | [MI350P public default](docs/MI350P.md) |
| Run Kimi-K3.1-Pro on 4 AMD Instinct GPUs | [Kimi-K3.1-Pro community build](models/Kimi-K3.1-Pro/README.md) |
| Fix a failed start, a slowdown or a GPU reset | [Troubleshooting](docs/TROUBLESHOOTING.md) |
| Earlier announcements and results | [History](HISTORY.md) |
| Download wheels, runtimes or model weights | [GitHub Releases](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases) · [Hugging Face](https://huggingface.co/EliovpAI) |

## Support

Check [Troubleshooting](docs/TROUBLESHOOTING.md) first. For questions or problems,
[open an issue](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/new/choose). The bug report form asks for
your model and profile, GPUs and system RAM, kernel and driver versions, the PCIe link of each GPU, the launch command
with its `--dry-run` output (27B, Flash Next and Inkling 2 Mini launchers), the image digest and the logs.

## About Paiton

This repository contains public integrations and compiled runtime artifacts.
The plugin is [Apache-2.0 licensed](LICENSE); the Paiton compiler is proprietary.
Model weights and bundled components retain their own licenses. See
[third-party notices](THIRD_PARTY_NOTICES.md) and each model's notices.

[Paiton by ElioVP](https://eliovp.com/products/paiton).
