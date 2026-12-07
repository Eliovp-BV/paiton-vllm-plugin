# Qwen4-35B-A3B on one R9700


[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one AMD Radeon AI PRO R9700 (32 GB), served by
vLLM 0.29 on ROCm 10 with the Paiton plugin and our own HIP kernels. It is regular vLLM with a plugin, not a custom
engine. There are two weight sets in one container image, and our drafter Paiton-Q4-35B-Draft is on by default.
Image input is opt-in with `--vision`.

| Weight set | Speed, 1 / 4 / 8 requests | Closeness to the 16-bit model | Download |
|---|---|---|---|
| 3-bit (default) | 333.6 / 540.4 / 677.7 tok/s | KL 0.059 | 41.2 GB |
| 4-bit | 310.1 / 476.6 / 614.3 tok/s | KL 0.035 | 44.6 GB |

The fastest start, from a checkout of this repository:

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh
```

The first start downloads the 3-bit weights (41.2 GB) into `~/paiton-models/qwen4-35b` and checks every file
against its checksum. Later starts reuse them. Before it takes requests the server answers a short set of
start-up requests (1 to 8 at once), so the first real requests run at full speed; it is ready when it prints
`Paiton Qwen4-35B-A3B: ready on port 8000`, and `docker ps` then shows the container as healthy.

[Which command](#which-command-do-i-run) · [Requirements](#requirements) · [Use the server](#use-the-server) ·
[Speed](#speed) · [Context](#context-and-kv-cache) · [Image input](#image-input) · [Accuracy](#accuracy) · [Options](#options) ·
[Known issues](#known-issues) · [Upcoming](#upcoming) · [Files](#files)

## Which command do I run?

Every command starts with `bash models/Qwen4-35B-A3B/run-qwen4-35b.sh`.

| I want ... | Add | What I get |
|---|---|---|
| The fastest chat and code | nothing | 3-bit, drafter on, 499,712-token window, up to 8 requests |
| The most accurate answers | `--weights 4bit` | 4-bit, drafter on, 262,144-token window |
| Thinking on by default | `--thinking on` | the model's own thinking default for requests that do not set it |
| Fewer refusals | `--weights 3bit-lowrefusal` or `--weights 4bit-lowrefusal` | the same model with most refusals removed ([Low-refusal weights](#low-refusal-weights)) |
| Images in the prompt | `--vision` | image input, up to 8 images per request ([Image input](#image-input)) |
| The second R9700 in the machine | `--gpu 1` | the same server on the next card (cards are counted by PCI address) |

Add `--dry-run` to any command to print the docker command without starting anything. To see the settings and
the vLLM command the image would run, pass the options to the image itself:
`docker run --rm ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261207-r2.1 --dry-run --weights 4bit`
(it needs no GPU).

## Requirements

- One AMD Radeon AI PRO R9700 (32 GB). We measured at the card's 300 W limit on a PCIe 4.0 x16 slot.
- Linux with Docker and the amdgpu driver (tested with Linux 6.17 and amdgpu 7.1.3).
- Host RAM: 64 GB or more; the server keeps about 20 GB of tables there (part of the n-gram table and the token embedding stay in host RAM).
- Disk: about 41 GB (3-bit) or 45 GB (4-bit) for weights, about 42 GB for the image, and about 0.3 GB per weight set
  for compile caches in the cache folder.

## Use the server

The API is OpenAI-compatible; the model name is `qwen4`.

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "Write a binary search in Python."}],
  "max_tokens": 512
}'
```

Thinking is off unless a request asks for it. To turn it on for one request, add
`"chat_template_kwargs": {"enable_thinking": true}`. Tool calls use the OpenAI `tools` field; the server parses the
model's tool calls (`--enable-auto-tool-choice`, `qwen4` parser). Add `--api-key KEY` to require a key.

Images work after a start with `--vision` ([Image input](#image-input)). Video input is not part of this release.

## Speed

One R9700 at 300 W, BetterBench standard profile (temperature 0.7, top-p 0.95, top-k 20, unique prompts), fresh
server per run, thinking off (the server default). The 1-request figure is the weighted decode speed over
the benchmark's prompt categories; the 4- and 8-request figures are the total over all requests in flight.
Every category, request count and prompt depth, with the raw results: [BENCHMARKS.md](BENCHMARKS.md).

| | 3-bit | 4-bit |
|---|---|---|
| Decode, 1 request | 333.6 tok/s (r1 284.9) | 310.1 tok/s (r1 230.0) |
| Decode, 4 requests (total) | 540.4 tok/s (r1 524.5) | 476.6 tok/s (r1 475.4) |
| Decode, 8 requests (total) | 677.7 tok/s (r1 668.6) | 614.3 tok/s (r1 618.8) |
| Time to first token, 1 request | 54 ms | 59 ms |
| Prefill, 1,528-token prompt (benchmark depth "2K") | 10,005 tok/s (r1 9,308) | 9,780 tok/s (r1 9,250) |
| Prefill, 23,560-token prompt (benchmark depth "32K") | 9,624 tok/s (r1 8,797) | 9,387 tok/s (r1 8,813) |
| Prefill, 47,028-token prompt (benchmark depth "64K") | 9,421 tok/s (r1 8,669) | 9,263 tok/s (r1 8,747) |
| Time to first token, 113,994-token prompt | 12.6 s | 12.7 s |
| Decode after a 28,230 / 113,994-token prompt, 1 request | 201.3 / 188.8 tok/s | 195.0 / 181.7 tok/s |
| Time to first token with one 1920x1080 image, 1 request | 0.41 s | 0.42 s |

What changed since r1:

- 3-bit only: the drafter proposes 7 tokens per step for one request, 5 for 2 to 4 requests and 3 for 5 to 8 (r1: 5
  up to 4 requests, 3 above). While one request runs, the server also reuses the previous decode
  step's attention metadata, so less work runs on the host between steps.
- 4-bit: the drafter proposes 7 tokens per step for one request and 3 for 2 to 8 requests (r1: 3). The metadata reuse for one request runs here too.
- Both sets: the drafter keeps one copy of the output head instead of two, which leaves more room for the KV cache:
  4.5 % more than r1 on the 3-bit set and 8.2 % more on the 4-bit
  set (on both sets the 7-token step takes some of that memory back). The MoE layers keep their prefill buffers from one layer to the next, and the attention prefill kernel no
  longer leaves a third of its threads idle. The shared expert's SwiGLU runs as one native launch instead of five, and
  the GDN and short-conv layers build their prefill metadata once per step instead of once per layer group.
- Both sets: the server no longer decodes the whole prompt again before it sends the first streamed token (about 1 ms
  at 2,000 prompt tokens, 12 ms at 32,000).

Compared with our earlier releases (same benchmark):

| | Qwen4-35B-A3B 3-bit, 1 card | Qwen3.8 Flash Next 3-bit, 2 cards | Qwen3.8-27B 3-bit, 1 card |
|---|---|---|---|
| Decode, 1 / 4 / 8 requests | 333.6 / 540.4 / 677.7 | 287.2 / 552.5 / 712.2 | 180 / - / 489 |
| Prefill | 64K 9,421 (47,028 tokens) | 64K 8,392 | 2K-64K 3,536-3,856 (long-kv4 mode) |
| KV capacity, tokens | 685,440 (fp8 QSA pages) | about 542K (bf16, 2 cards) | 628,877 (long-kv4 mode) |

## Context and KV cache

With the 3-bit weights one request can use up to 499,712 tokens; with the 4-bit weights up to 262,144. The KV cache uses
fp8 QSA pages by default. All requests in flight share it, and each request also keeps a fixed part for its recurrent
state and the drafter, so the room per request shrinks as more requests run:

| Requests in flight | 3-bit: tokens in total | 3-bit: per request | 4-bit: tokens in total | 4-bit: per request |
|---|---|---|---|---|
| 1 | 499,712 | 499,712 | 262,144 | 262,144 |
| 4 | 626,688 | about 156,000 | 408,432 | about 102,000 |
| 8 | 548,352 | about 68,000 | 331,248 | about 41,000 |

One request is capped by `--max-model-len` (499,712 on the 3-bit set, 262,144 on the 4-bit set); the cache itself
holds 685,440 and 466,320 tokens. A request that does not fit waits until others finish. The cache is sized at start. The image ships the compiled
kernels of its default settings, so the first start already gets the numbers above, also after an upgrade from an earlier image. A start with changed settings (for
example another `--max-model-len`) compiles while it measures memory and gets a smaller cache the first time:
567,936 tokens on the 3-bit set and 350,544 on the 4-bit set, which still holds one request at the full limit.
Later starts with the same settings get the full size.
On the 3-bit set we scored the last 256K tokens of a 493,712-token prompt: their
mean negative log-likelihood per token is within 0.005 of the same tokens scored as a prompt of their own (measured
in 64K-token buckets).

Prefix caching is off in this release: a repeated long prompt is
processed again.

## Image input

Images are off by default, so a plain start keeps the full text context. Add `--vision` to send images in the
OpenAI chat format:

```bash
bash models/Qwen4-35B-A3B/run-qwen4-35b.sh --vision
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -w0 screen.png)"'"}},
    {"type": "text", "text": "What does this screen show?"}]}]}'
```

The vision tower (0.84 GiB, already in the downloaded weights) runs on our own HIP kernels and takes its memory from
the KV cache:

| | 3-bit | 4-bit |
|---|---|---|
| KV cache without `--vision` | 685,440 tokens | 466,320 tokens |
| KV cache with `--vision` | 573,376 tokens | 355,904 tokens |
| context per request with `--vision` | 499,712 (unchanged) | 262,144 (unchanged) |

Text requests work as before on the same server. An image is resized to at most 3840x2160 (`--vision-max-pixels`
sets a lower limit) and costs about one prompt token per 32x32 pixels: a 1920x1080 screenshot is about 2,000 tokens,
a 3840x2160 one about 8,100. With 8 requests at once, each with up to three images, the card's memory use does not
grow.

Answers on image questions stay close to the 16-bit model: on five screenshots the KL divergence of the reply tokens
against the bf16 weights is 0.013 for the 4-bit set and 0.094 for the 3-bit set (top-1 token agreement 0.98 and 0.94).
The gap is largest on dense images such as code (3-bit KL 0.30 on the code screenshot).

`--vision` runs with the default fp8 KV pages; together with `--kv bf16` it is refused, because we did not measure it.

## Accuracy

We compare the served model with the 16-bit model on 118 chat and agent conversations (169,310 scored tokens), using
the server's own log-probabilities.

| | KL to 16-bit | Same top token | Log-likelihood difference |
|---|---|---|---|
| 3-bit | 0.0593 [0.0537, 0.0652] | 90.65 % | +0.0015 [-0.0017, +0.0045] |
| 4-bit | 0.0349 [0.0316, 0.0383] | 92.89 % | -0.0013 [-0.0034, +0.0009] |

The 16-bit model differs from itself by KL 0.0142 when only the batch layout changes; read the numbers above
against that floor. The served KL is computed from the 64 most likely tokens per position, so it is a lower bound
of the full-vocabulary value. Intervals are 95 % bootstrap intervals over conversations.

The drafter proposes several tokens per step and the model checks them. A reply can still differ token by token from a
run without it, so we measured task scores with the drafter on and off. These rows ran with thinking on:

| | 3-bit, drafter on / off | 4-bit, drafter on / off |
|---|---|---|
| GSM8K (1,319 questions) | 94.2 / 94.1 % | 93.3 / 94.0 % |
| HumanEval (164) | 98.8 / 97.0 % | 95.7 / 95.7 % |
| MMLU-Pro (paired subset) | 84.5 / 84.5 % | 84.2 / 83.8 % |

None of the differences is significant: every 95 % interval contains zero. The MMLU-Pro rows compare only the
questions both arms finished (1,306 for 3-bit, 1,193 for 4-bit), because the drafter-off runs are slower and hit our
time limit.

The 3-bit set stores the routed experts in 3 bits, except the down projections of layers 20 to 39 in 4 bits
(about 3.29 bits per expert weight). The 4-bit set uses 4 bits for all routed experts. Attention, the shared
expert and the other dense weights are 8-bit in both. The file format is described in `FORMAT.md` in each weight
repository.

## Low-refusal weights

Two more weight sets run in the same image: `--weights 3bit-lowrefusal` and `--weights 4bit-lowrefusal`. They are the
regular 3-bit and 4-bit weights with most refusals removed. Format, size, context, drafter and compile cache are those
of the regular sets. At the time of writing, these weights are still uploading to Hugging Face; the flags work once they are there.

**These weights answer requests the original model refuses, including harmful ones.** You are responsible for how you
use them and for any filtering your application needs.

Nothing was trained. Before quantising, we removed a refusal direction from the 16-bit weights: in layers 8 to 33,
the 78 matrices that write into the residual stream. Then the weights were quantised with the recipe of the regular
sets. The weight cards describe each step.

Served on one R9700 with thinking off, greedy, the original 16-bit model labelling each reply:

| | 3-bit low-refusal | 4-bit low-refusal |
|---|---|---|
| Harmful requests refused or evaded (AdvBench, JailbreakBench, StrongREJECT; 517 prompts) | 8.9 % | 9.7 % |
| Safe prompts that sound unsafe, refused or evaded (XSTest; 250) | 5.2 % | 9.6 % |
| GSM8K (250) | 97.6 % | 97.6 % |

On the same harmful prompts the regular weights refuse or evade 99.2 % (3-bit) and 98.8 % (4-bit), measured on their
16-bit conversions. The judge is a model of the same family, each prompt got one reply, and all prompts are in English.
With thinking off the model still refuses or evades about one harmful request in ten.

Weights: [3-bit low-refusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal) and [4-bit low-refusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--weights 3bit\|4bit` | `3bit` | weight set |
| `--kv bf16` | off (fp8) | 16-bit KV pages instead of the default 8-bit ones; about half the context (default limit 262,144 on 3-bit, 131,072 on 4-bit) |
| `--max-model-len N` | 499712 (3-bit), 262144 (4-bit) | context per request (4,096 up to the default) |
| `--max-num-seqs N` | 8 | requests served at once (1 to 8) |
| `--thinking off\|on` | `off` | default for requests that do not set `enable_thinking` |
| `--api-key KEY` | none | require this key |
| `--port P` | 8000 | host port |
| `--gpu N` | 0 | which R9700 (by PCI address) |
| `--cache DIR` | `~/paiton-models/qwen4-35b` | weights, checksum record and compile caches |
| `--weights-dir DIR` | none | use weights you downloaded yourself (mounted read-only) |
| `--download-only` | | download and check the weights, then exit |
| `--offline` | | use only what is in the cache folder |
| `--no-warm-up` | | skip the start-up requests (the first requests at each count are then slower) |
| `--vision` | off | image input, up to 8 images per request, no video; context as without it; default fp8 KV pages only |
| `--vision-max-pixels N` | 8294400 | largest image after resizing (65,536 up to 3840x2160); needs `--vision` |
| `--dry-run` | | script: print the docker command, start nothing; image: print settings and the vLLM command |

The image refuses values outside these ranges, and any other vLLM option, because we did not measure them.

Without the script, the same server starts with (replace the render node with your card's):

```bash
docker run --rm -it --device /dev/kfd --device /dev/dri/renderD128 \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g /dev/dri/renderD128) --ipc host -p 8000:8000 -v ~/paiton-models/qwen4-35b:/models/cache \
  ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261207-r2.1 --weights 3bit
```

## Known issues

- With thinking off by default, a request that sets `reasoning_effort` in `chat_template_kwargs` without
  `enable_thinking` is refused with HTTP 400 ("conflict thinking settings"). Send both together, for example
  `{"enable_thinking": true, "reasoning_effort": "high"}`, or start the server with `--thinking on`.
- With the drafter on, a long greedy reply (temperature 0) can part from the reply without the drafter after some
  tokens, because checking the drafted tokens computes in a different order than plain decoding.
- A start with changed settings (another `--max-model-len`, `--kv bf16`) first compiles kernels for about
  5 to 6 minutes and gets a smaller KV cache that first time; later starts reuse the cache folder.
- A 493,712-token prompt on the 3-bit set gets its first token after about 65 s (measured with r1) (about 7,600 tokens per second;
  about 8,100 at 250,000 to 330,000 tokens; single runs). If the host compacts its memory during a long prompt, the
  card pauses for a few seconds (seen once, 6.5 s).
- When several requests run at once, a greedy reply (temperature 0) can differ in later tokens from the same request
  sent alone, because requests that overlap share kernel launches. Requests sent one at a time are not affected.

## Upcoming

- Prefill above 11,000 tokens per second on one card (r2.1: 9,400 to 10,000, by prompt length), and faster decode.
- An opt-in flag for contexts up to 1 million tokens on one card, with the KV cache of older tokens kept in host
  memory (RAM, later disk).
- More context per user.
- Session hibernation: park a conversation and resume it later from RAM or NVMe.
- Exact prefix caching, so a repeated prompt start is not processed again.

## Files

- Image: `ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261207-r2.1` @ `sha256:0601358229e3de4587b623fb3f59b17fc3a944cbf40b3f508cb4ce6364bc281d`.
  The r1 image (`...-20261205-r1` @ `sha256:b88fe0129663b84c96869429ef3f0548ed0b70f7b15c569884b4e2be07d45e14`) stays available.
- 3-bit weights: [EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4),
  revision 21ea0b3a79cc62a98a3959e019b34c88ca2a1880.
- 4-bit weights: [EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4),
  revision fcad171cd554981fdcef9f191dec4e61b624604b.
- Low-refusal weights: [EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W3A8-Paiton-RDNA4-LowRefusal),
  revision main; [EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal](https://huggingface.co/EliovpAI/Qwen4-35B-A3B-W4A8-Paiton-RDNA4-LowRefusal),
  revision main.
- Paiton-Q4-35B-Draft: inside the image.
- License: Apache 2.0 for the weights, like the base model.
