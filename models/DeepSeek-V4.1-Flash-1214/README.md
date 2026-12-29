# DeepSeek-V4.1-Flash-1214 on two R9700s

[![Video: DeepSeek V4.1 Flash on two R9700s (MP4)](media/paiton-deepseek-v41-flash.png)](media/paiton-deepseek-v41-flash.mp4)

[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (763B parameters,
40 layers, 384 routed experts per layer, 6 picked per token) on two AMD Radeon AI PRO R9700 cards (32 GB each),
served through vLLM 0.29's OpenAI-compatible server with the Paiton plugin. Our own engine runs the model: HIP kernels
for both cards, and a CPU pool for the experts that do not fit on the cards. There is no PyTorch or Triton in the engine.
On our test machine with 256 GB of RAM it decodes at 81 tok/s. This release reads text only, not images.

Our pack has 2.63 bits per expert weight on average, scale factors included: 14 of the 40 layers are fully in 3-bit, the
other 26 are in 2-bit with the down projection in 3-bit. The original ships these weights in 4-bit.

The model is far larger than 64 GB of VRAM. While the server writes an answer, the two cards hold
about 4,260 of its 15,360 routed experts in our low-bit pack (2-bit and 3-bit, about 49 GB). About 1,500 of them leave
the cards while it reads a prompt, because it needs that memory then. The other experts stay in host RAM, and the CPU computes the
ones a token picks from there (AVX2). The engram lookup tables (203 GB) stay on NVMe and are read as needed. That is
why this release needs a host with a lot of RAM and why the CPU and its RAM bandwidth set part of the decode speed
([Requirements](#requirements)).

All speeds on this page, unless we say otherwise: the test machine's two R9700s at 300 W, Ryzen Threadripper 3960X, 256 GB DDR4, one request
at a time ([BENCHMARKS.md](BENCHMARKS.md) has the speed and accuracy runs and how we measured them).

| | r3 |
|---|---|
| Decode, BetterBench weighted, greedy, 1 request | **80.9 tok/s** |
| First token, case reports of 4K / 16K / 64K tokens | 3.83 / 7.22 / 22.74 s |
| First token, documentation of 4K / 16K / 62K tokens | 3.30 / 8.04 / 24.67 s |
| First token, source code of 4K / 16K / 62K tokens | 3.35 / 8.26 / 25.11 s |
| Accuracy: KL to the original model, chat / long prompts | 0.0731 / 0.0867 (earlier builds, same weights) |
| Longest prompt + answer | 65,600 tokens |
| Server ready after start | 286-335 s |

These speeds need 256 GB of RAM. With 64, 96, 128 or 192 GB the server is slower: [what to expect with your RAM](#what-to-expect-with-your-ram).

We measured them on 27 December. Decode was 80.54 / 81.21 tok/s on two fresh servers; r2, measured in turn with r3, had 77.42 / 77.46. Each prompt time is the mean of two fresh servers that read the
text for the first time. For the case reports these servers ran r3's engine library, for the other texts the finished image. The case reports have 4,031, 16,104 and 63,863 tokens, the other texts 4,028, 16,028 and 62,028. The case reports are generated texts built from one sentence pattern in which only names, drugs and numbers change. The documentation is that of Node.js 22, the source code is Python 3.12's standard library.
The driver paused the cards in 2 of these 18 reads: case reports, 4,031 tokens, 0.4 s; case reports, 4,031 tokens, 2.3 s. Read a second time on the same servers, without a pause, the 4,031 tokens took 2.75 s. The KL is carried over from earlier builds ([Accuracy](#accuracy)).

[New in r3](#new-in-r3) · [Start](#start) · [Requirements](#requirements) · [Use the server](#use-the-server) · [Draft model](#draft-model) · [Options](#options) ·
[Accuracy](#accuracy) · [Known issues](#known-issues) · [Files](#files)

## New in r3

- Faster. Decode went from 77 to 81 tok/s, measured in turn on the same day. Reading a prompt didn't get faster: with 256 GB of RAM the time to the first token was between 0.6 % below and 1.1 % above r2's in our test. The prompt times of both versions are in [BENCHMARKS.md](BENCHMARKS.md).
- PCs with 64 GB of RAM. The server now starts there. It works, but it is slow ([numbers](#what-to-expect-with-your-ram)).
- Long prompts with 128 GB of RAM. 62K tokens of documentation took 39.6 s instead of 58.3 s to the first token, and 64K tokens of case reports 30.1 s instead of 42.8 s. The server now picks another way to use its expert cache at this size. We compared the two ways before the image was built.
- Repairs. Unusual sampling settings in a request can no longer stop the server. If other people can reach your server, please update.
- Start. An empty or damaged record of the file check no longer stops every start: the files are checked again. The server now also respects a container memory limit on older systems (cgroup v1). `--offline` with an unfinished download gives a clear message.
- Time limits. If a card doesn't finish a step within 120 s, or the CPU workers need more than 30 s, the server stops with a message. Before, it could wait forever.

The weights are the same as for r1 and r2.

On 29 December we changed the start script: with long texts, the answer sometimes started many seconds late. If you already run r3, pull the repository and start the server again ([details](#known-issues)).

## Start

```bash
git clone https://github.com/Eliovp-BV/paiton-vllm-plugin.git
cd paiton-vllm-plugin
bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh
```

If docker says `denied`, run `docker logout ghcr.io` first; the images are public.

To update from an older version, or to get the changed start script for r3, stop the running server first, because Docker refuses a second one with the same name. Then pull the repository and start again with the options you used before. The weights stay; only the new image is downloaded.

```bash
docker stop paiton-ds41
cd paiton-vllm-plugin && git pull
bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh
```

If no server is running, leave out the first line. If you checked out a tag, run `git checkout main` before `git pull`. Leave out `--image` and `PAITON_DS41_IMAGE` if they name an older version.
The old image stays on your disk. When r3 runs, you can delete it: `docker images ghcr.io/eliovp/paiton-vllm-plugin` lists the versions you have, and `docker image rm` with the full name removes one.

The first start downloads the weights (400 GB) from
[EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4](https://huggingface.co/EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4) into `~/paiton-models/ds41-1214` and checks every file against
`SHA256SUMS`. Later starts reuse them. To use another NVMe drive, give the parent folder: with
`--models-dir /mnt/nvme` the weights go into `/mnt/nvme/ds41-1214`. The engram tables are
read from there while the server runs. The image takes about 40 GB more in Docker's own storage.

In our test on a server with a fast connection, 21 GB came at 68 MB/s. At that speed the whole download would take about
1 hour 40 minutes; yours depends on your connection. If the download stops, run the same command again. Finished files are kept, but in our test
the files that were only partly there started again from zero. The two largest files are 101 GB each. The first start also
reads every file once for the checksums, which took 3 minutes on that server.

The server is ready when it prints `Paiton DS41-1214: ready on port 8000`. On the test machine that takes 286-335 s:
most of it is reading the expert tier into RAM and locking it there. The server answers on this machine only
(127.0.0.1); `--host 0.0.0.0` serves other machines.
**The server has no access key.** Anyone who can reach the port can use it. Use `--host 0.0.0.0` only in a network you trust.

## Requirements

| | Needed | Test machine |
|---|---|---|
| GPUs | 2x Radeon AI PRO R9700 (32 GB, gfx1201) | 2x R9700 at 300 W |
| PCIe | Gen4 x16 per card or better; experts and prompts cross the link | Gen4 x16 root port per card, 28.4 GB/s measured per card |
| CPU | x86-64 with AVX2; more cores and memory channels should help | Threadripper 3960X, 24 cores (Zen 2) |
| Host RAM | 256 GB or more for full speed; starts from 64 GB, but slowly (below) | 256 GB DDR4-2666, 4 channels, 67.8 GB/s measured read |
| Disk | 400 GB on NVMe for the weights, about 40 GB for the image | 12 TB NVMe |
| Software | Linux with the amdgpu driver of ROCm 7.1 or newer, Docker (ROCm 10 is inside the image) | Ubuntu 24.04.5, kernel 6.17.0-1028-oem, amdgpu-dkms 7.1.3 |

Host RAM: the server sizes its host-RAM expert cache from the host. It takes the smaller of the host's RAM and the
container limit (`--memory`, `228g` by default). From that it sets aside 24 GB for the engine and vLLM
and some free room for the OS: 25 GB at the default size, never less than 16 GB. The rest, up to the 179 GB of the whole
expert set, goes to the expert cache, locked in RAM. If the cache would get less than 20 GB the server refuses to start
and says why; that happens below 60 GB of RAM. A PC sold with 64 GB usually reports about 62 GB and starts. If its built-in graphics take several GB for themselves, it may not. (RAM sizes here count
in units of 1,024³ bytes, as Linux and Docker do; file sizes in 1,000³.) With
256 GB of RAM every expert fits in the cache, including copies of the ones that are also on the cards. With less RAM only part of them fits,
and the server reads the others from the NVMe drive as they are needed. At start-up, about 32 GB of experts are read from the
drive straight onto the cards. While the server writes an answer, the cards hold about 17.5 GB of experts more (8.75 GB per card). These pass through the
cache at start-up and again after nearly every prompt, because the server needs that card memory to read a prompt.

Desktop: on our test machine no monitor is connected to either card. The server fills the free memory of each card with experts. In our release test 390 to 400 MB were free on each card when the server was ready,
and 390 MB at the lowest point; with the shortcut for long prompts it was 368 to 378 MB. A desktop on one of the two R9700s leaves less room, and we haven't tested the server that way. If you can, connect the monitor to another graphics output.

### What to expect with your RAM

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
(Samsung MZPLJ12T, PCIe 4.0 x8, 7.6 GB/s in our test). While it answered the 29 prompts of the decode test, the server read 1,028 GB from it with 96 GB of RAM and 1,899 GB with 64 GB, at 3.3 and 4.5 GB/s on average.
These are reads, not writes. With a slower drive, expect lower speeds than ours, most of all with 64 and 96 GB. We haven't measured other drives.

In our tests the answers were the same at every size. On the test machine, r3 gave the same 70 answers with 64, 96, 128, 192 and 256 GB. On our second machine, with two R9700S cards, we compared servers with
r3's engine limited to 62, 96, 125 and 128 GB with one that had every expert in RAM (the 128 GB server still used the cache as r2 does): the same 45 answers at temperature 0, at 96 GB also with the drive slowed to 1.5 GB/s. With the shortcut for long prompts we did this at 62 and 96 GB, and those answers matched too.

With less than 256 GB the server is slower, both until the first word and after it. With 64 or 96 GB, reading a very long prompt takes much longer
than with full RAM, and longer again on a slow drive, so keep the weights on a fast NVMe SSD. The first prompts after a
start are the slowest for their length.

A long prompt needs nearly every expert once and can push the experts that decoding needs out of RAM. Since r2 the server keeps them there when the experts don't all
fit. With 128 GB of RAM (125 to 128 GB reported) r3 no longer does that, because at this size long prompts are read faster without it. The price: the prompt pushes the answer's experts out of the cache, so the answer right after a long prompt of documentation or code comes more slowly. After 62K tokens of documentation we measured 34.9 and 34.1 tok/s, against 51.1 and 49.9 the other way; the first token and an answer of 128 tokens together still took 43.3 s instead of 60.8 s. After 16K tokens they took about 0.9 s longer. The BetterBench decode test didn't get slower. At every other size below full RAM r3 uses the cache as r2 did. That includes 128 GB PCs where Linux reports less than 125 GB, or where you set `--memory` lower. The image with the shortcut wasn't tested that way and still keeps them. At the start the server prints what it found, for example:

```
Paiton DS41-1214: this server may use 94 GB of RAM, 54 GB of it for the expert cache; the other experts are read from the drive, so answers will be slower than with 256 GB.
```

With 64 GB of RAM it says:

```
Paiton DS41-1214: this server may use 62 GB of RAM, 22 GB of it for the expert cache; this will be slow, because most experts are read from the drive. Close other programs that use a lot of memory.
```

The decode speed depends on the host more than on most of our releases. For most output tokens the CPU reads expert weights
from host RAM, and the cards wait for the CPU on part of each step. More memory bandwidth should help; we have no
like-for-like comparison of hosts for this version yet.

## Use the server

It is an OpenAI-compatible server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), with the model name `ds41`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "ds41",
  "messages": [{"role": "user", "content": "Write a haiku about a GPU."}],
  "max_tokens": 2000
}'
```

Tool calls work through `tools` in the request, with `tool_choice` `"auto"`; the server parses the model's DeepSeek V4.1 tool-call format.
Check the name and the arguments of a call before you run it: when the model writes a call badly, an argument can be missing or wrong.
For `"required"` and named functions see [Known issues](#known-issues). Thinking text comes back in `reasoning`.
Thinking is on by default, and its tokens count toward `max_tokens`: with a small limit the answer can be empty.
To turn it off for a request, add `"chat_template_kwargs": {"thinking_mode": "chat"}`.

The server runs one request at a time. Further requests wait in line, so a short question behind a long prompt waits until that one is finished. Stop the server with:

```bash
docker stop paiton-ds41
```

## Draft model

The engine runs a small draft model: the model's own three multi-token-prediction stages, 7.9 GB on disk and 4.3 GB of
VRAM on the second card. In each decode step it guesses up to 5 next tokens, and the full model checks them in one
pass, so a step can give several tokens. On our BetterBench prompts (greedy) a step gave 2.41 tokens on average with r1:
file editing 3.89, JSON 3.41, math 3.13, summarization 2.97, code 2.50, chat 2.29, reasoning 1.88, prose 1.83. These numbers are for short prompts; r3 drafts the same way and gave the same answers. After long prompts we have only measured answers of 192
tokens, on one kind of text. This release has no option to turn the draft model off.

If a request uses a presence, frequency or repetition penalty, logit_bias or allowed_token_ids, drafting is off for that
request, so its answer is written more slowly. The same holds for requests that ask for log-probabilities.

## Options

```bash
bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh --help
```

| Option | Default | What it does |
|---|---|---|
| `--models-dir DIR` | `~/paiton-models` | parent folder of the weights (they go into `DIR/ds41-1214`) |
| `--port N` | 8000 | port of the server |
| `--host ADDR` | 127.0.0.1 | address the port listens on; there is no access key, so open it only in a network you trust |
| `--max-model-len N` | 65600 | longest prompt + answer; 65600 is also the maximum |
| `--pin auto\|1\|0` | auto | lock the expert cache in RAM (auto locks it; a cache that does not fit is refused, see above). `0` leaves it unlocked; we haven't measured that |
| `--memory SIZE` | 228g, or the host's RAM if smaller | memory limit of the container; the expert cache is sized from it |
| `--split-balance auto\|1\|0` | auto | share the prompt work between the cards by load (auto turns it off when a card's PCIe link is slower than Gen3 x16 or Gen4 x8) |
| `--offline` | off | use only the weights already in `--models-dir`; the download must be complete |
| `--image REF` | the release image | run another image tag (not together with `--long-prompt-shortcut`) |
| `--dry-run` | off | print the docker command and exit |
| `--long-prompt-shortcut` | off | read prompts over 8,192 tokens faster by computing less of them, [see below](#shortcut-for-long-prompts) |

With more than two R9700s in the PC, the script takes the first two by PCI address.

The container accepts only the options shown by `--help` and stops on any other. You can't pass vLLM's own options through.
The server's vLLM settings, such as one request at a time and the whole prompt in one step, belong to the engine. Answers can go
wrong if you start vLLM in this container yourself with other settings.

## Shortcut for long prompts

```bash
bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh --long-prompt-shortcut
```

This starts another image that reads prompts over 8,192 tokens faster. It uses the same weights and shares most of its layers with the default image.
With 62 and 96 GB of RAM it gave the same answers as with every expert in RAM in our test; its speed at these sizes isn't measured. It is off by default, and no speed or accuracy number outside this section
was measured with it. The shortcut computes the upper half of the model only for the last 2,560 tokens of the prompt instead of
the last 8,192. Shorter prompts and the decode steps run the same code in both images.

By design that leaves out nothing that can reach the answer: layers 0 to 19 compute the whole prompt, layer 20 stores what
the later layers can look up for the whole prompt, and in the part after that the oldest token that can matter is 2,541 before the end.
The design is no proof that the answers stay as good. An expert that fewer than 16 tokens of a part of the prompt need runs on the
processor, and there the server skips picks with a small weight. With fewer tokens computed, that happens to more experts.
When every expert ran on the cards and nothing was skipped, the answers with and without it were identical, but that was one test
with one 16K prompt and a second turn, 321 tokens. We don't know how much of the difference comes from the skipping.

| Prompt | r3, default | r3 with the shortcut |
|---|---|---|
| about 11.8K tokens | 5.71 s (5.61-5.94) | 4.30 s (4.21-4.38) |
| Case reports, 16,104 tokens | 7.11 / 7.33 s | 5.90 / 5.75 s |
| Documentation, 16,028 tokens | 8.14 / 7.95 s | 6.59 s |
| about 23.5K tokens | 9.12 s (8.94-9.37) | 7.62 s (7.47-7.73) |
| Documentation, 62,028 tokens | 24.79 / 24.56 s | 22.84 s |
| Case reports, 63,863 tokens | 22.87 / 22.61 s | 20.92 / 20.44 s |

First reads on fresh servers, one number per server. The 11.8K and 23.5K rows are BetterBench prompts behind long text: median and range of 16 reads on two servers. The default image ran on 27 December, the shortcut image on 28 December. Decode with the shortcut was 80.5 tok/s in the second BetterBench pass, on one server.

**Quality: two tests failed, the third and largest passed.** All three ran before r3. For r3 we checked that the shortcut image gives the same answers as r2's shortcut image: its release test on 28 December passed. We fixed each rule before its test.
The first compared our own answers with and without the shortcut. The first choice had to be the same at 99 % of 845 positions, so at 8 of them at most it could differ. After 455 positions it already differed at 10, and we stopped. The KL between the two was 0.0024; the limit was 0.002.
The second compared both with the original model: on six new texts, the KL to the original model may grow by at
most 0.002, at the upper end of the 95 % interval. It grew by 0.0006 on average, but the interval runs from -0.0023 to +0.0047, so
this test couldn't rule out a loss. Most of the growth came from one text of 16,320 tokens. Over all twelve texts, six of them read before the rule was fixed,
there is no average loss: -0.0007, interval -0.0029 to +0.0017.
These two tests had 6 texts each and ran with an older choice of the experts kept on the cards, not with the released one. We still count them as failed.
The final test, with 72 texts and the released choice: passed. The rule was fixed before its single run. The texts have 8,332 to 63,027 tokens: code, prose, chat and tables. With the shortcut the KL to the original was 0.00004 higher (95 % interval -0.0008 to +0.0009; the rule allowed up to +0.0018 at the upper end), and the first choice was the same as the original's 0.12 points less often (the rule allowed 1 point). Swapping experts between RAM and the cards was off in this test, while the server does swap. The test ran on two R9700S cards.

The answers with and without the shortcut still differ. On these 72 texts the KL between the two is 0.0023, about as much as in the first test, so
they don't show that the first rule would pass now. If we add that to the default's KL on long prompts, we get about 0.089 instead of 0.0867
(0.08668 + 0.00006 + 0.00231; the first two parts are explained under [Accuracy](#accuracy)). The texts behind those two parts have
at most 16,384 tokens. Neither part includes the default's cut to the last 8,192 tokens.

On the 60 long-context questions under
[Accuracy](#accuracy) the version with the shortcut got 52 right, the default 51, and the original 52 in each of its two passes.
60 questions are too few to show a small loss.

## Accuracy

| Test | Questions | Original, two passes | Our weights, earlier build |
|---|---|---|---|
| HumanEval+ (code) | 164 | 89.6 / 90.2 % | 90.9 % |
| GSM8K (math word problems) | 1,319 | 93.9 / 94.3 % | 94.6 % |
| MMLU-Pro (knowledge) | 1,400 | 82.4 / 83.1 % | 81.1 % |
| IFEval (following instructions) | 541 | 88.7 / 87.2 % | 87.6 % |
| Long context, 16K to 64K tokens | 60 | 86.7 / 86.7 % | 85.0 % |
| KL, chat prompts (lower is closer) | 58 | 0 | 0.0731 |
| KL, long prompts (lower is closer) | 119 | 0 | 0.0867 |

Over all 3,484 questions our version got 87.8 % right and the original 88.1 % in its first pass and 88.4 % in its second. Against the first pass that is 0.4 points less before rounding (95 % interval -1.1 to +0.4), so we measured no clear difference overall. The first pass was the one that counts, by rules we fixed before our version answered its first question. For MMLU-Pro we used 100 questions from each of 14 subjects, not the full set. Our version is lower there: by 1.3 points against the first pass (-2.7 to +0.1) and by 1.9 against the second (-3.3 to -0.6), which points to a small real loss. IFEval's scorer varies by a few tenths of a point between runs on the same answers. Both sides answered the same questions with the same prompts and scoring, at temperature 0 and without thinking. The original ran on two MI355X cards with an open-source inference server. Ours is the real server with drafting on, on two R9700S cards (the server version of the R9700) in another machine than the one used for the speeds. The answers to the questions come from that server, not from a software model. We haven't tested thinking mode, sampled answers or more than 64K tokens of context this way.

The accuracy and coding tests ran on build163v, an earlier build with the same expert pack; we didn't repeat them for r2 or r3. At temperature 0 r1 gave the same answers as build163v, r2 the same as r1, and r3 the same as r1, token for token: the same eight test requests of 5 to 63,863 prompt tokens on every server, and all 58 BetterBench answers. r3 also gave the same 12 answers as r2 on new long texts, and the same log-probabilities on four more.
The second part of the KL was measured on build163, an earlier build of the same engine. The changes up to r2 don't touch what it measured: they affect drafted answers, random sampling, and very short prompt pieces right after a cancelled or
one-token request. r3 also has faster kernels. We didn't measure the KL again for it, but its answers were the same as r2's, and so were the log-probabilities of the four answers we compared.

AIME 2025 (competition math, with thinking) isn't in the table because its answers are sampled at random and the original
ran once, not twice. With 30 problems, four tries each, the original got 119 of 120 right and our version 115. Averaged per
problem that is 3.3 points less (95 % interval: 7.4 less to 0.7 more). The interval includes 0, but 30 problems are too few to
rule out a loss of a few points. Our version also thinks longer: 814 more tokens per answer on average (95 % interval: 287 to
1,341), about 19 %, so you wait longer for an answer. This ran on r1's build on two R9700S cards.
It ran without the long-prompt shortcut.

KL is the divergence of our output distribution from the original model's (a BF16 run of the original weights); 0 is
identical.
The KL is a sum of measurements, not one run of the finished image. The first part is the pack with its settings in a software model on another GPU (MI355X), including the skipped experts and the 8-bit inputs: chat 0.0726 (95 % interval 0.0628 to 0.0826), long 0.0867 (0.0762 to 0.0985). The second part is what sharing the prompt work between the two cards adds, measured with our engine: chat 0.0005 (-0.0001 to 0.0011) on the same 58 texts, long 0.00006 (-0.0003 to 0.0004) on 40 of the 119 texts. All long texts in these two parts have between 4,096 and 16,384 tokens, so for longer prompts we have no direct number for either part. The accuracy test, with questions of up to 64K tokens, ran with the prompt work shared between the cards. The intervals belong to the parts; we have none for the total.

These things make our output differ from the original model:

1. The experts are in our 2-bit and 3-bit pack (14 layers (10, 11, 24-31, 36-39) all 3-bit; the other 26 layers 2-bit with the down projection in 3-bit); the original ships them in 4-bit (MXFP4).
2. By default, when a token picks a host-RAM expert with a routing weight under 0.155 (of the six picks' total of 1),
   the server skips that expert. In our test run that was about 66 % of the picks from host RAM.
   The KL numbers above include it.
   Experts on the cards are never skipped. This release has no switch to turn it off.
3. The output head is in 8 bits; the original has it in BF16.
4. The expert layers compute with 8-bit integer inputs.

In prompts over 8,192 tokens, layers 21 to 39 compute only the last 8,192 tokens. They read everything older from what the lower layers stored.
This saves time, but the output isn't exactly the same as when every layer computes the whole prompt. We compared the two on 20 different texts of
8,196 to 8,254 tokens: the model's first choice was the same at 1,278 of 1,300 positions, and the average KL between the two was 0.0020.
Measured against the original model on the same 20 texts, both are equally far away (KL 0.119 and 0.120). That test ran on build163v, on two
R9700S cards.
The KL on long prompts was measured with all layers computed over the whole prompt, so it doesn't include this.
In these texts the cut leaves out only 4 to 62 tokens, so this doesn't show how large the difference is for much longer prompts.

The shared experts (FP8) and the engram tables (E4M3) are the original weights, byte for byte.

## Known issues

Numbers in this list come from r1 or earlier builds, unless we name another version.

- No access key. Anyone who can reach the port can use the server. By default only your own PC can. Use `--host 0.0.0.0` only in a network you trust.
- One request at a time. Several users wait in line, and a short question waits until a long prompt before it is read and answered.
- Every request reads its whole prompt again. That includes every turn of a chat. The server keeps nothing from one request to the next (prefix caching is off).
- Text around tool calls can get lost. What the model writes before its first tool call reaches your client. Text between two calls or after the last one is dropped.
- Tool calls can go wrong when the model writes them badly. If it leaves out or misspells a tag, the call can reach your client as plain text, or with an argument missing or wrong. Check the arguments before a tool changes or deletes something. A tool name arrives as the model wrote it, also when your client has no such tool, so check the name.
- Control marks in a text count as real ones. The model marks the start of a user message or the end of its thinking with special words. If such a word stands in a text you send, for example in a web page or a file that an agent reads, the model
  can't tell it from a real one. Someone could use that to make their text look like a message from you. Don't let the model act on texts from strangers without a check.
- Slow starts on some machines: on our second machine, a two-socket server with two R9700S cards, the server took 520, 810 and 955 s to get
  ready in three starts and almost 18 minutes in another. With r3 the test machine needs 286-335 s. Part of the cause is probably in the Linux kernel. When
  the cards run with translated memory addresses (IOMMU type `DMA` or `DMA-FQ`), the kernel has to find a free address range for memory
  it maps for them, and that search can get very slow. Its log then shows "soft lockup" or "hard LOCKUP" messages with `iova` in the call
  trace. It probably explains only part of the wait: registering the expert memory, one of the steps that need this search,
  took 1 to 4 minutes in the logs we looked at. The test machine runs in `identity` mode, which doesn't need this search, and its log has no such message.
  `cat /sys/class/drm/card*/device/iommu_group/type` shows the mode, one line per graphics chip in the machine. By the kernel's
  source code, translated mode is the default for these cards on Intel boards with VT-d switched on, and on AMD boards from Linux 7.4 on. An AMD board can
  be in this mode with an older kernel too: our second machine is, with kernel 6.17. We haven't measured a desktop PC in this mode, and we haven't tested whether another mode helps. A fix was proposed to the kernel developers in May and June 2026, but on 24 December we didn't
  find it in the main kernel yet.
- Answers that start many seconds late. With long texts, the answer sometimes started many seconds later than usual. Since 29 December `run-ds41.sh` starts the server with a setting that stopped this in our test. To get it, stop the server, pull the repository and start again ([commands](#start)). The image and the weights stay the same.
  The cause: Linux sometimes moves memory that the cards are using, and the driver stops both cards each time. With `HSA_USERPTR_FOR_PAGED_MEM=0` the driver provides part of that memory itself, and Linux can't move that part.
  We tested r3's image on our test machine with four fresh servers without the setting and four with it, in turn, each with 31 prompts of about 11.8K tokens. Without it, the driver held up 10 of 124 requests for more than 0.2 s, and the longest wait for the first token was 14.0 s. With it, none of 124 was held up, and the longest wait was 5.9 s. The answers were the same. They were also the same on one server limited to 94 GB of memory and on one limited to 62 GB, and no request was held up there either. [BENCHMARKS.md](BENCHMARKS.md#late-first-tokens) has the numbers.
  Not tested with the setting: decode speed on r3, the image with the [shortcut for long prompts](#shortcut-for-long-prompts) (the script sets it there too), a PC that really has 64 GB of RAM, servers that run for hours, and machines that run the cards with translated memory addresses (see the point above). All other speeds in this README were measured without it.
  The setting takes 2.6 GB of the memory that the driver may use, by default half of your RAM. If you start the image with your own `docker run`, add `-e HSA_USERPTR_FOR_PAGED_MEM=0`. If the server starts more slowly or not at all with it, this switches it off:
  `HSA_USERPTR_FOR_PAGED_MEM=1 bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh`
- Another program that uses a lot of memory on the same machine can pause requests for seconds at a time, even if it uses
  little CPU: the kernel then moves memory pages the cards are using. In one case, on an earlier build, 11.8K-token
  prompts took 22 to 67 s instead of about 9 while a test script ran beside the server. Leave the machine to the server
  when response time matters.
- If a card stands still for too long, the server stops with a message and the running request fails. Start it again with the same command. There are three limits: 180 s for the data the cards send each other
  (message `tp2: card 0 exchange error 0x1`), and new in r3, 120 s for a step on one card and 30 s for the CPU workers. `DS41_TP2_TIMEOUT_S=60 bash models/DeepSeek-V4.1-Flash-1214/run-ds41.sh` sets another limit for the first, in seconds.
- The container starts as root. We tested it as a normal user only without the cards, so `run-ds41.sh` has no option for that.
- After a very long prompt the first word waits another 50 ms or so, because the server first turns the whole prompt back into text (55,867 tokens; reading them takes far longer).
- There is no time limit for the drive. If it stops answering while the server reads an expert, the server can wait forever. Then stop it with `docker stop paiton-ds41`.
- The two cards exchange data directly over PCIe, and that data can arrive late. Since r2 each card checks that it got what
  the other one sent, and reads it again if it didn't. If the data still isn't right after the time limit above, the server stops with
  `exchange error 0x11`, and you have to start it again. The log has one `[tp2 check]` line per card after the start and then about every five minutes while the server works. "Read again" in it is not an
  error; "given up" above 0 means that the server stopped because of it. In our release test r2 decoded at 76.7 tok/s and r1, without the check, at 76.8.
  One point is still open. Prompt pieces of more than 64 tokens use a second form of the exchange. In our test program neither r1's nor r2's
  version of it ever gave a wrong value, on either of our two machines. A version without any safeguard did: on our second machine even
  without a pause, on our test machine only after one. So on our test machine the runs without a pause can't show that the safeguard or
  the check helps. No test of ours proves that a wrong value never gets through.
  The accuracy tests above, AIME included, ran on servers without this check, so any such fault during them is already in
  their scores. The KL figures don't show that.
- The first request after start is slower in its first decode steps, just after the first token; later ones are not.
- The first long prompt after a start can take longer. In r3's test a first prompt of 6.7K tokens took 6.65 / 4.58 s to its first token and the same prompt again 4.40 / 5.19 s (two servers).
  In r2's tests the second one sometimes took up to 7.2 s, each time because the driver had paused the cards.
- On a two-socket server the first long prompt after a start can take over a minute. The slow search in the
  Linux kernel described above may be the cause, but we haven't shown that. Later prompts are normal.
- The original's model card recommends an output limit of at least 256K tokens. Here prompt and answer together can have at most 65,600 tokens.
- JSON output isn't supported: don't use `response_format` or `structured_outputs`. Our engine doesn't hold the model to the format, but vLLM
  still checks the answer and ends the request when it leaves the format. On the running server, a `response_format` request worked in 0 of 12
  tries when the prompt didn't mention JSON, in 7 of 24 when it asked for JSON, and in 6 of 6 when it asked for bare JSON without a code fence.
  The others failed with HTTP 500 or with an error in the stream. `structured_outputs` with a choice failed with HTTP 500 in 6 of 6.
  Leave these options out, ask for bare JSON in the prompt, and check the answer in your client.
- `tool_choice` `"required"` and a named function are accepted, but they behave like `"auto"`, the default when a request has `tools`:
  the model decides whether it calls a tool. A call isn't guaranteed, and with a named function the model may call another tool.
  Many libraries use a named function to get structured answers. Check in your client that the call is there and is the right one.
  Look at `tool_calls` itself, not at `finish_reason`: with `"required"` it said `tool_calls` even when a whole (not streamed)
  answer was plain text, and with a named function it said `stop` even when there was a call.
  We tested this on a running server with r1's build, on a second machine with two R9700S cards. None of the 24 requests with `"required"` or
  a named function failed, whole or streamed. All 12 whose question fitted the tool got a right call with valid arguments; the other 12
  got plain text.
- `bad_words` and `prompt_logprobs` have no effect. The server only writes a warning to its log.
- `/v1/completions` with `echo` and `logprobs` together fails with HTTP 500.
- Text only. The original model also takes images; this release does not.
- The same prompt can get a different answer when other requests came before it, even at temperature 0. This
  includes sending the same prompt twice in a row. The server skips
  low-weight experts only when they are not in GPU memory, and earlier requests decide which experts are there. GPU and
  CPU also round slightly differently. The same requests in the same order after a fresh start gave the same answers in
  our tests.
- With sampling, the same `seed` doesn't repeat a text either: in our test 6 of 6 pairs differed.
- The same prompt can give slightly different text on two hosts if `--split-balance` is on for one and off for the other.
- With less than 256 GB of RAM answers are slower ([what to expect with your RAM](#what-to-expect-with-your-ram)).

## Files

| File | What it is |
|---|---|
| `run-ds41.sh` | starts the server in the release image |
| `BENCHMARKS.md` | the speed and accuracy runs, with settings and prompts |
| Image | `ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261228-r3` @ `sha256:5860dfb9457b76d6e32444f410a83730ad1e7ec1da63c914eaf79134b091319e` |
| Image with the shortcut | `ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261228-r3-long-prompt-shortcut` @ `sha256:b6a77fb8bfd20af2b75a4db6b65c8570f759a4bc7f42a3f3c30c09c16a52a27b` |
| Weights | [EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4](https://huggingface.co/EliovpAI/DeepSeek-V4.1-Flash-1214-IQ2-Paiton-RDNA4), revision `7eed2caadde3056fc2eca5d232288cfaa7a4a93d` |
