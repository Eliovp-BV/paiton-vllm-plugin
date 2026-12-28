<p align="center"><img src="assets/paiton-banner.svg" alt="Paiton" width="100%"></p>

# Paiton

<a id="qwen4-35b-a3b-head-to-head-on-one-r9700"></a>

**The fastest out there on the AMD Radeon AI PRO R9700. Prove us wrong.**

Not another vibe-coded engine. We have been building Paiton since 2023, well before LLMs started writing kernels, when
tuning a single one took us weeks. We use AI today too, of course. It gets to work with three years of our own HIP kernels
and everything we learned writing them.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fastest-dark.svg">
    <img src="assets/fastest-light.svg" width="900" alt="Bar chart, tokens per second on one Radeon AI PRO R9700. Qwen4-35B-A3B, Paiton against the best comparable value, published by others: one request 369 against 338, eight requests at once 843 against 713. Muse-Glimmer-1.5-30B, v2 of 28 December against v1 of 25 December, 3-bit weights: one request with thinking 251.0 against 210.3, eight requests at once 904.7 against 702.0.">
  </picture>
</p>

Qwen4: the best comparable values we know of for one R9700, as of 28 December 2026. Ours: BetterBench, thinking off, 300 W. The others' numbers are their
authors' own, partly with another version of the test or another power limit. Muse-Glimmer: our own two versions, v1 with the figures we published for it.

**Found something faster?** [Open an issue](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/new/choose) with the
command and the numbers. If you're right, we'll be faster again soon.

**And it's more than an engine.** This repository is the vLLM plugin: chat and coding models behind an OpenAI-compatible
API. Paiton also runs standalone, without vLLM, and it does images, video and 3D through an API, a command-line tool or
ComfyUI. Every model has a Docker launcher.

How we measured: [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md#head-to-head-on-one-r9700), all rows against two other engines, measured by us on the same card on 13 and 14 December ·
[Muse-Glimmer-1.5-30B](models/Muse-Glimmer-1.5-30B/BENCHMARKS.md), both versions measured by us

[![Latest release](https://img.shields.io/github/v/release/Eliovp-BV/paiton-vllm-plugin?label=release)](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/plugin-Apache--2.0-blue)](LICENSE)
[![Weights on Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/EliovpAI)

[Quick start](#quick-start) · [Pick a model](#start-here) · [Requirements](#requirements) · [Against stock](#how-much-faster) ·
[More models](#models) · [Documentation](#documentation) · [Releases](#releases) · [Support](#support)

<a id="run-with-a-managed-container"></a><a id="managed-containers"></a><a id="launch-commands"></a>

## Quick start

You need Linux, Docker, Git, `curl` and a Radeon AI PRO R9700 ([all requirements](#requirements)).

```bash
git clone --depth 1 https://github.com/Eliovp-BV/paiton-vllm-plugin.git
cd paiton-vllm-plugin
```

### Check your setup with a small model

MiniCPM5-2B is a small chat and coding model. Reserve 60 GB of disk for this first installation.

```bash
PAITON_BIND=127.0.0.1 ./models/MiniCPM5-2B/serve-docker.sh
```

The first start downloads the container and the weights. Leave the terminal open. In a second one, wait until this
returns HTTP 200:

```bash
curl --fail -i http://127.0.0.1:8036/health
```

Then send a message:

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

The answer is in `choices[0].message.content`. For a chat client, use the base URL `http://127.0.0.1:8036/v1` and the
model name `minicpm5-2b`. Stop the server with `docker stop paiton-minicpm5-2b`; downloads and caches stay.

### Run a larger model

Each of these commands downloads what it needs and serves on port 8000, for this machine only:

```bash
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh            # Muse-Glimmer-1.5-30B, 3-bit
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh --vision   # the same, also reads pictures
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh                      # Qwen4-35B-A3B, 3-bit
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --gpu 0,1            # the same on two R9700s
bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh                # DeepSeek V4.1 Flash, needs two R9700s
```

Add `--weights 4bit` to the Muse-Glimmer or Qwen4 command for the 4-bit set, and `--dry-run` to any of the
five to print the Docker command without starting it. To serve other machines with Muse-Glimmer or Qwen4, add
`--listen 0.0.0.0 --api-key KEY`.

Most other launchers listen on every network interface by default. To keep them on this machine, set
`PAITON_BIND=127.0.0.1` for a `serve-docker.sh` launcher (Inkling 2 Mini and others), or add `--host 127.0.0.1` for
Qwen3.8 27B and Flash Next.

<a id="start-here"></a>

## Pick a model

| Model | Good for | Speed, one request | Context per request, tokens |
| --- | --- | --- | --- |
| **One R9700** | | | |
| [Muse-Glimmer-1.5-30B](models/Muse-Glimmer-1.5-30B/README.md) | Reasoning, coding and agents; pictures with `--vision` | [251.0 tok/s](models/Muse-Glimmer-1.5-30B/BENCHMARKS.md) (3-bit), 244.7 (4-bit, `4bit-r2`) | 262,144; 1,048,576 with `--max-model-len` |
| [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md) | Fast chat, coding and tools, long prompts; images with `--vision` | [369 tok/s](models/Qwen4-35B-A3B/README.md#head-to-head-on-one-r9700) (3-bit), 355 (4-bit) | 499,712 (3-bit), 262,144 (4-bit); 1,046,528 with `--kv-host auto` |
| [Qwen3.8 27B](models/Qwen3.8-MXFP4-DFlash2/README.md) | Chat and coding; coding agents and long documents with `--mode long-kv4` | [180 tok/s](models/Qwen3.8-MXFP4-DFlash2/README.md#benchmarks) (3-bit), 156 (MXFP4, more accurate) | 65,536; 262,144 with `--mode long-kv4` (3-bit) |
| [Inkling 2 Mini](models/Inkling-2-Mini/README.md) | Chat, tools and images; also runs on a [16 GB RX 9070 XT or RX 9070](models/Inkling-2-Mini/README.md#16-gb-cards) | [97 to 106 tok/s](models/Inkling-2-Mini/BENCHMARKS.md); 153 to 180 with `--w3` (3-bit experts) | 1,048,576; 65,536 on a 16 GB card |
| [MiniCPM5-2B](models/MiniCPM5-2B/README.md) | A small first model for chat, coding and tools | [197 tok/s](models/MiniCPM5-2B/BENCHMARKS.md) | 8,192 |
| **Two R9700s** | | | |
| [Qwen4-35B-A3B](models/Qwen4-35B-A3B/README.md#two-r9700s---gpu-01) with `--gpu 0,1` | The same model on both cards | 486 tok/s (3-bit) | 499,712 (3-bit), 262,144 (4-bit) |
| [Qwen3.8 Flash Next](models/Qwen3.8-Flash-Next/README.md) with `--fn-worker native` | A larger model for chat, coding and agents | [287 tok/s](models/Qwen3.8-Flash-Next/BENCHMARKS.md) (3-bit), 245 (4-bit, more accurate) | 98,304; 262K with `--prefix-caching` |
| [DeepSeek V4.1 Flash](models/DeepSeek-V4.1-Flash-1214/README.md) | The largest model here; text only, one request at a time | [81 tok/s](models/DeepSeek-V4.1-Flash-1214/BENCHMARKS.md) | 65,600 |

The speeds come from each model's guide, which has the exact command, the test and its limits. The guides don't all use
the same test, so compare models with care. Qwen4-35B-A3B also has two low-refusal weight sets; read
[what that means](models/Qwen4-35B-A3B/README.md#low-refusal-weights) first.

For other chat models, images, video and 3D see [More models](#models). Prefer a browser?
[Paiton Studio](https://github.com/Eliovp-BV/paiton-studio) runs Paiton in a browser workspace on a Linux host.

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

## Requirements

| | What you need |
| --- | --- |
| GPU | One Radeon AI PRO R9700 (32 GB); two for Flash Next and DeepSeek V4.1 Flash. Inkling 2 Mini also runs on a 16 GB RX 9070 XT or RX 9070. The [AMD Instinct](#amd-instinct) builds list their own GPUs. Other GPUs have not been qualified. |
| Host | Linux x86-64 with a working AMD GPU driver. We test on Ubuntu 24.04 with kernel 6.17 and amdgpu 7.1.3; other versions are untested. Flash Next asks for a ROCm 10 host driver. |
| Software | Docker with access to `/dev/kfd` and `/dev/dri`, Git and `curl`. The ComfyUI launchers also need Docker Compose. Qwen3.8 27B and Flash Next need Python 3 with `pip install huggingface_hub` (Flash Next: Python 3.10 or newer). |
| Two cards | Tested with both at PCIe 4.0 x16. On one x8/x8 board Flash Next does not start yet ([issue 33](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/33), open). |

Run one model at a time on a card.

| Model | System RAM | Disk: weights + image |
| --- | --- | --- |
| Muse-Glimmer-1.5-30B | about 4 GiB in use; 15 GiB free with `--vision` | 19.5 GB (3-bit) or 20.0 GB (4-bit) + 53.5 GB |
| Qwen4-35B-A3B | 32 GB; less with `--low-ram` | 41 GB (3-bit) or 45 GB (4-bit) + 43 GB |
| Qwen3.8 27B | 16 GB | 35.1 GB (with the 3-bit weights) + 68.1 GB |
| Inkling 2 Mini | 32 GB or more with a 16 GB card | 22 GB + 67 GB; 9.6 GB more for `--w3` |
| Qwen3.8 Flash Next | 128 GB (3-bit) or 196 GB (4-bit); its guide has modes for less | 116 GB (3-bit) or 133 GB (4-bit) + 41 to 70 GB |
| DeepSeek V4.1 Flash | 64 GB to start (slow), 256 GB for full speed | 400 GB (NVMe) + 40 GB |

Caches come on top. If a start fails, see [Troubleshooting](docs/TROUBLESHOOTING.md).

<a id="how-much-faster"></a>

## Against the stock engine

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speedup-dark.svg">
    <img src="assets/speedup-light.svg" width="900" alt="Bar chart: Paiton against the stock engine for eleven models on a Radeon AI PRO R9700, from 25.2 times faster (Qwen3.8 27B) to no gain (Wan2.2 TI2V-5B)">
  </picture>
</p>

Each bar compares Paiton with the stock engine for the same model on the same R9700. The 27B bar has a weak baseline:
stock vLLM on 16 September, without a draft model and with emulated 4-bit math (4.5 tok/s). Another engine with the same
draft model reached 99.3 tok/s in that run, and Paiton 113.5
([method](models/Qwen3.8-MXFP4-DFlash2/BENCHMARKS.md#three-engine-comparison)).

<a id="model-library"></a><a id="reading-the-benchmarks"></a>

## More models

<a id="models"></a><a id="chat-reasoning-coding-and-visual-understanding"></a>

### Chat and coding

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [Qwen3.8 NEO CODER MAX 27B](models/Qwen3.8-NEO-CODER-MAX/README.md) | Coding and visual chat | [Results](models/Qwen3.8-NEO-CODER-MAX/BENCHMARKS.md) |
| [Qwen3-Coder 30B A3B](models/Qwen3-Coder-30B/README.md) | Code generation, review, testing and tools | [Results](models/Qwen3-Coder-30B/BENCHMARKS.md) |
| [GPT-OSS-20B](models/GPT-OSS-20B/README.md) | Reasoning, coding, tools and structured outputs | [Results](models/GPT-OSS-20B/BENCHMARKS.md) |
| [Ornith 1.5 35B A3B](models/Ornith-1.5/README.md) | Chat with optional reasoning | [Results](models/Ornith-1.5/BENCHMARKS.md) |

[Qwen3.8 27B Qronos](models/Qwen3.8/README.md) is an earlier release; use Qwen3.8 27B instead.

<a id="image-generation"></a><a id="video-generation"></a><a id="3d-generation"></a>

### Images, video and 3D

| Model and guide | Main use | Benchmarks |
| --- | --- | --- |
| [FLUX.2 klein 4B](models/FLUX.2-klein/README.md) | Text to image: ComfyUI, web or CLI | [Results](models/FLUX.2-klein/BENCHMARKS.md) |
| [Qwen-Image-2.1](models/Qwen-Image-2.1/README.md) | Image generation and editing: API or CLI | [Results](models/Qwen-Image-2.1/BENCHMARKS.md) |
| [MiniMax-H3-Image](models/MiniMax-H3-Image/README.md) | Text to image and editing, 4 to 16 MP: API or CLI | [Results](models/MiniMax-H3-Image/README.md) |
| [FastWan FullAttn 5B](models/FastWan/README.md) | Text to silent video: ComfyUI | [Results](models/Wan2.2/BENCHMARKS.md) |
| [Wan2.2 TI2V-5B](models/Wan2.2/README.md) | Text or image to silent video: ComfyUI | [Results](models/Wan2.2/BENCHMARKS.md) |
| [MiniMax H3](models/MiniMax-H3/README.md) | Video with stereo audio from images and video: API, CLI or ComfyUI | [Results](models/MiniMax-H3/BENCHMARKS.md) |
| [LTX-2.5](models/LTX-2.5/README.md) | Text or image to video with audio, 704p and 1080p: API or CLI | [Results](models/LTX-2.5/README.md) |
| [Idol](models/Idol/README.md) | One image to a 3D Gaussian splat (`.ply`): CLI | [Results](models/Idol/BENCHMARKS.md) |

<a id="meeting-recordings"></a><a id="meeting-notes"></a>

### Meeting notes (preview)

[Meeting](models/Meeting/README.md) turns recordings into transcripts, speaker labels and timestamped notes. It is a
review candidate: check the notes against the recording ([benchmarks and limits](models/Meeting/BENCHMARKS.md)).

<a id="amd-instinct-mi350p"></a><a id="amd-instinct"></a>

### AMD Instinct (CDNA4)

These two builds are public and unoptimized. The Paiton engine for Instinct GPUs is not in this repository;
[contact us](https://eliovp.com/contact?enquiry=paiton#contact-form) to ask about it.

| Model and guide | GPUs | Main use |
| --- | --- | --- |
| [Qwen3.8 Flash Next](docs/MI350P.md) | 1x MI350P | Stock vLLM with AMD's MXFP4 checkpoint |
| [Kimi-K3.1-Pro](models/Kimi-K3.1-Pro/README.md) | 4x MI355X | Plain PyTorch community build; slow, one request at a time ([results](models/Kimi-K3.1-Pro/BENCHMARKS.md)) |

<a id="run-in-your-vllm-environment"></a><a id="native-cli"></a><a id="native-serving-presets"></a><a id="existing-commands-remain-supported"></a><a id="use-your-own-vllm-environment"></a><a id="where-to-find-things"></a><a id="model-weights-and-existing-downloads"></a>

## Documentation

| Looking for | Guide |
| --- | --- |
| Fix a failed start, a slowdown or a GPU reset | [Troubleshooting](docs/TROUBLESHOOTING.md) |
| Reuse downloaded weights, set up caches or work offline | [Model weights and caches](docs/MODEL_WEIGHTS.md) |
| Install the plugin into your own vLLM (exact supported versions only; it does not install vLLM, PyTorch or ROCm) | [Native installation](docs/NATIVE_EXECUTION.md) |
| Use the older compatibility launcher | [Legacy vLLM launcher](docs/EXISTING_VLLM.md) |
| Build or validate native runtime packages | [Native packaging (contributors)](docs/NATIVE_PACKAGING.md) |

## Releases

What changed in each version is in the [release notes](https://github.com/Eliovp-BV/paiton-vllm-plugin/releases). Older
announcements are in [HISTORY.md](HISTORY.md), and the weights are on
[Hugging Face](https://huggingface.co/EliovpAI).

## Support

Check [Troubleshooting](docs/TROUBLESHOOTING.md) first, then
[open an issue](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/new/choose). The form asks for your model and
profile, GPUs and RAM, kernel and driver versions, the PCIe link of each GPU, the launch command, the image digest and the
logs.

<a id="about-paiton"></a>

## License

The plugin is [Apache-2.0 licensed](LICENSE). The Paiton compiler is proprietary; this repository has the public
integrations and compiled runtime files. Model weights and bundled components keep their own licenses: see the
[third-party notices](THIRD_PARTY_NOTICES.md) and each model's notices.

[Paiton by ElioVP](https://eliovp.com/products/paiton)
