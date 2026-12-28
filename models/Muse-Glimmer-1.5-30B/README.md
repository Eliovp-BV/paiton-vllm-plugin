# Muse-Glimmer-1.5-30B on one R9700

[meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) on one AMD Radeon AI PRO R9700
(32 GB), served by vLLM 0.33 on ROCm 10 with the Paiton plugin and our own HIP kernels. It is regular vLLM with a plugin.
There are two sets of weights, a 3-bit one and a 4-bit one, and one image runs both. Both are new in this version, and we built and tuned both ourselves, from Meta's 16-bit model: the 3-bit set has 3.43 bits a weight on average and takes 17.9 GB ([what is in it](#the-new-3-bit-set)), the 4-bit set has 3.59 and takes 18.5 GB ([what is in it](#the-new-4-bit-set)). A drafter is on by default: Meta's own DFlash2
model for this checkpoint, quantised to 4 bits by us. It reads text, and pictures when you start it with `--vision` ([Pictures](#pictures)).

The server starts with the new 3-bit set, and that is the one we recommend. On 4,141 mixed questions it is level with our 4-bit sets; on 2,000 hard ones, each asked twice, it had 0.85 points fewer right than the 4-bit set of 24 December (1,705 and 1,704 against 1,713 and 1,730). If the most right answers on hard questions matter most to you, start that one: `--weights 4bit-r1` ([Accuracy](#the-new-3-bit-set)). The new 3-bit set leaves a little more room for long chats than the 4-bit sets. The most room has the 3-bit set of 24 December, `--weights 3bit-r1`: a KV cache of 1,507,277 tokens against 1,314,075, both in this image (v1's image had 1,512,052). The new 4-bit set (`--weights 4bit-r2`) is by KL closer to Meta's 16-bit model: KL
0.048 against 0.052 for the 3-bit set, where 0 would be the same model ([Accuracy](#accuracy)). With one request at a time the two are about equally fast; with 8 at once the 3-bit set gave 5 % more tokens a second in total in our runs.

| One R9700, 300 W | 3-bit (default, `3bit-r2`) | 4-bit (`4bit-r2`) |
|---|---|---|
| Weighted decode, 1 request (BetterBench, short prompts), with / without thinking, tok/s | 251.0 / 268.9 | 244.7 / 273.8 |
| Decode behind a prompt of 128K / 256K / 512K tokens, 1 request, tok/s | 136 / 109 / 90 | 131 / 113 / 85 |
| Total, 1 / 2 / 4 / 8 requests at once, short prompts, tok/s | 226.0 / 390.5 / 634.2 / 904.7 | 221.6 / 393.0 / 621.4 / 863.4 |
| Prompt reading, 6.1K / 24K / 64K tokens, tok/s | 3,520 / 3,365 / 2,963 | 3,550 / 3,408 / 3,022 |
| First token, 1.7K-token prompt, s | 0.49 | 0.47 |
| KV cache, tokens | 1,314,075 | 1,279,705 |
| KL to the 16-bit model (0 = the same), on an MI355X | 0.052 | 0.048 |
| Context per request, tokens: default / with [`--max-model-len 1048576`](#up-to-1048576-tokens) | 262,144 / 1,048,576 | 262,144 / 1,048,576 |

All numbers: one server on one R9700 (32 GB, 300 W), the image named under [Quick start](#quick-start), unless a section says otherwise. Some tests were not repeated for this version: the times with pictures, the table for a card that also drives a desktop, the KV cache with `--kv bf16`, the JSON tests and most answer tests. They come from the versions of 24 and 25 December, and their tables say so. Where such a table has a 3-bit or a 4-bit column, it is that set of those versions, not the new one.
[How we measured](#how-we-measured) has the method.

This version (v2) replaces the one of 25 December (v1); [the two side by side](#v1-against-v2). Text answers with thinking come faster, tool calls arrive as the model wrote them ([Tool calls](#tool-calls)), and both sets of weights are new; the sets of 24 December stay available ([names](#the-sets-and-their-names)). The drafter is the same as before. With `--vision` most of the new speed-ups are off, for text requests too ([Pictures](#pictures)).

With the 3-bit set and one request a step takes about 1.7 % longer than in v1 (25.9 instead of 25.5 ms), but it brings more tokens: with thinking on 251 tok/s against 210. Without thinking it was 269 against 259, a difference within the scatter.

[Quick start](#quick-start) · [Requirements](#requirements) · [Use the server](#use-the-server) ·
[Pictures](#pictures) · [The date in the prompt](#the-date-in-the-prompt) · [Speed](#speed) · [Context and KV cache](#context-and-kv-cache) ·
[Accuracy](#accuracy) · [Options](#options) · [Known issues](#known-issues) · [Licence](#licence-and-usage-policy)

## Quick start

```bash
git clone https://github.com/Eliovp-BV/paiton-vllm-plugin
cd paiton-vllm-plugin
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh
```

That starts the 3-bit set. For the 4-bit set:

```bash
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh --weights 4bit-r2
```

The first start downloads one set of weights and the drafter, 19.5 GB for the 3-bit set or 20.0 GB for the 4-bit set, into
`~/paiton-models/muse-glimmer-1.5-30b` and checks every file against its checksum. The other set is downloaded only when you start it. The first start after the
download also compiles the model's graphs. On our test machine it took 180 s with the 3-bit set and 179 s with the 4-bit set. Later starts reuse the
files and the graphs and took about 91 s with either set. A new image version, the other set, `--vision` and another `--kv` format each compile once more. If a start is cut off while it compiles, the next one notices it and compiles again. The server is ready when it prints
`Paiton Muse-Glimmer-1.5-30B: ready on port 8000`. With `--port`, that line still says 8000, the port inside the container. The server answers on this machine only
(127.0.0.1); for other machines add `--listen 0.0.0.0 --api-key KEY`.

To update, stop the server with Ctrl-C, run `git pull` and start it again. This downloads the new image. The drafter stays as it is; each new set is downloaded when you first start it, 17.9 GB for 3 bits and 18.5 GB for 4 bits. With `--offline` the server says so and stops until you have started it once without. The earlier set stays in the cache until you delete it.

### The sets and their names

| Name | Weights | Size | Distance to the 16-bit model (KL, 127 test texts) |
|---|---|---|---|
| `--weights 3bit-r2` | new: mostly 3-bit weights, 3.43 bits on average | 17.9 GB | 0.052 |
| `--weights 4bit-r2` | new: mixed 3- and 4-bit weights, 3.59 bits on average | 18.5 GB | 0.048 |
| `--weights 3bit-r1` | the 3-bit set of 24 December | 16.6 GB | 0.056 |
| `--weights 4bit-r1` | the 4-bit set of 24 December: 4 bits in every layer | 19.5 GB | 0.032 |

`--weights 3bit` starts the new 3-bit set, `3bit-r2`, and so does a start without `--weights`. `--weights 4bit` starts the new set, `4bit-r2`. In the versions of 24 and 25 December the same commands started the sets of 24 December, which now have to be named: `3bit-r1` and `4bit-r1`. If an earlier version has downloaded one of them, it starts from those files, with `--offline` too.

About the new 3-bit set. On 4,141 answers the new 3-bit set is level with our 4-bit sets: 3,841 right, against 3,853 for the old 4-bit set (95 % range of the difference -0.8 to +0.2 points) and 3,847 for the new one (-0.6 to +0.3). The 3-bit set of 24 December had 3,840. On 2,000 further MMLU-Pro questions, each asked twice (at temperature 0 and 1.0), the new 3-bit set had 1,705 and 1,704 right and the one of 24 December 1,719 and 1,701. That is 0.27 points fewer, which can be chance (95 % range of the difference -0.98 to +0.43). The 4-bit set of 24 December had 1,713 and 1,730: there the new 3-bit set is 0.85 points behind, more than chance explains (range 0.17 to 1.53). It is level with the new 4-bit set (1,691 and 1,722). On our 127 test texts the new set is closer to the original model's own probabilities than the one of 24 December (KL 0.052 against 0.056), on 359 reasoning texts there is no difference we can show (0.033 and 0.034). [More on it](#the-new-3-bit-set).

The new 4-bit set is level with the one of 24 December on the 4,141 answers we asked both for: 3,847 right with `4bit-r2` and 3,853 with `4bit-r1`. On the first 1,000 MMLU-Pro questions `4bit-r2` had 824 right and `4bit-r1` 818; on 2,000 further ones, each asked twice (at temperature 0 and 1.0), `4bit-r2` had 1,691 and 1,722 right and `4bit-r1` 1,713 and 1,730. That is 0.75 points fewer with the new set, slightly more than chance explains (95 % range 0.03 to 1.47). The most right answers on these hard questions still come from `4bit-r1`, and `--weights 4bit-r1` starts it. All of it ran on an MI355X. [More on it](#the-new-4-bit-set).

Where this guide says "3-bit" or "4-bit" without a date, it means the new sets. On the same build and the same cards the new 4-bit set decodes at 244.7 tok/s with thinking and the one of 24 December at 210.2, so the new weights alone bring 16 %. Without thinking it is 273.8 against 235.0 (17 %), and with 8 requests at once 863.4 against 780.8 in total (11 %). Prompts from 6.1K to 64K tokens are read 1 to 2 % more slowly by the new set.

Image: `ghcr.io/eliovp/paiton-vllm-plugin:muse-glimmer-1.5-30b-rocm10-vllm033-20261228-r2` (`sha256:0957f6edebad5a5d2aea60ffdab89c1e7e514a2e1e2c683c7368deb51bec6119`). Weights:
[3-bit](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-W3A8-Paiton-RDNA4), [4-bit](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-W4A8-Paiton-RDNA4), [drafter](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-DFlash2-W4A8-Paiton-RDNA4).

## Requirements

- One AMD Radeon AI PRO R9700 (32 GB). The launcher finds it by its PCI id and refuses other cards. The sizes in this guide are
  for a card that no other program uses. If your desktop runs on the same card, read [the section below](#if-your-desktop-runs-on-this-card).
- Linux with Docker and the amdgpu driver (tested with Linux 6.17 and amdgpu 7.1.3).
- A processor with AVX, because ROCm needs it: Intel Core since 2011, AMD FX and every Ryzen have it. Without it the server stops with a sentence that says so.
- Host RAM: the server uses about 4 GiB while it runs, with either set. With `--vision` have 15 GiB free ([Memory](#memory)).
- Disk: 19.5 GB for the 3-bit set and the drafter, or 20.0 GB for the 4-bit set and the drafter (3.8 GB of either are the picture part, which only
  `--vision` uses). The image takes about 53.5 GB, the compile cache 0.15 GB for each set.

### If your desktop runs on this card

Open the programs that need card memory before you start the server. It looks at the free memory once, at the start, takes most of it and leaves about 0.6 GiB. If the desktop needs more later, stop the server, open those programs
and start it again: it then takes less, and its KV cache is smaller. If your computer has a second graphics output, such as the processor's own, connect the monitor there.

We measured this on 23 December with a test program that held card memory while the server started and worked. The columns are the two sets of that day, `3bit-r1` and `4bit-r1`. The new 3-bit set leaves less room than its column says, the new 4-bit set more:

| Taken by other programs | 3-bit: KV cache, least card memory left | 4-bit: KV cache, least card memory left |
|---|---|---|
| 1.5 GB | about 1,511,000 tokens, at least 0.6 GiB | about 1,177,000 tokens, at least 0.6 GiB |
| 3 GB | about 1,357,000 tokens, at least 0.6 GiB | about 1,023,000 tokens, at least 0.6 GiB |
| 12.2 GB | does not start | does not start |

With `--vision` and 1.5 GB taken by another program the KV cache was as large as on an empty card, and at least 0.7 GiB of card memory stayed free with the 3-bit set and 1.5 GiB with the 4-bit set.

With `--vision` the 3-bit set can use almost all of the card's memory. If your screen is connected to this card, run it from another output or start the server without `--vision`.

The server needs at least 21 GiB of free card memory, or 25 GiB with `--vision`. With less it stops after a second and says how much is free and how much it needs. A little above that limit the usual context may no longer fit. The server then starts with a
shorter one and prints the limit, and a longer prompt gets an error (HTTP 400). We tested that last part without a card only.

## Use the server

The API is OpenAI-compatible and the model name is `glimmer`.

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glimmer",
  "messages": [{"role": "user", "content": "Write a binary search in Python."}],
  "reasoning_effort": "low",
  "max_tokens": 4096
}'
```

The model always thinks before it answers. `reasoning_effort` sets how long: `low`, `medium`, `high` or `xhigh`. The
default is `xhigh`, as in Meta's release, and a reply can then use thousands of tokens before its first visible word. Give
such requests a large `max_tokens`, or use `low` for short questions. Any other value is refused. At the default, with 4,096 tokens, the answer was missing in 7 to 21 of 60 replies to one simple picture question ([Pictures](#pictures)). The thinking text comes
back in its own field of the reply.

Requests from other machines need `--listen 0.0.0.0 --api-key KEY`. Clients then send the key as `Authorization: Bearer KEY`; which routes need it is
under [What the server refuses](#what-the-server-refuses). With `--listen` and no key, anyone who can reach the port can use the model.

Without sampling settings in the request, the server uses the ones Meta recommends: temperature 1.0, top-p 0.95, top-k
64. Tool calls use the OpenAI `tools` field, JSON schemas `response_format`. A schema applies to the answer, not to the thinking
part before it. `thinking_token_budget` limits the thinking part to that many tokens.

### JSON schemas

Schemas are enforced with xgrammar. Give strings and nested lists a maximum length: without one the model can write until the token limit, and
the JSON is then cut off. Conditions (`if`, `then`, `else`) are accepted, but not enforced. A schema with `uniqueItems`, `multipleOf`, a `pattern`
together with a length limit, `propertyNames` together with `properties`, or an unknown `format` gets an error (HTTP 400) that names the problem.

A schema fixes the form of an answer, not its sense: the model can still put a useless value into a valid field.

Between two parts of the JSON the server allows at most 32 spaces and line breaks in a row, enough for a pretty-printed answer. Without that limit the model now and then writes nothing else until it runs out of tokens, and the JSON is then
incomplete. Meta's 16-bit weights do this too (35 of 940 in an earlier test). We tested the limit with 940 requests per set and a prompt that is hard on purpose: it asks for one example of "the requested object" and never says what the object is. Answers cut off at 900 tokens:

| 940 requests, 12 schemas | 3-bit, without the limit | 3-bit, with it | 4-bit, without the limit | 4-bit, with it |
|---|---|---|---|---|
| Cut off at 900 tokens | 45 | 4 | 55 | 15 |
| Complete, but with a useless value in it | 1 | 3 | 7 | 9 |

All four runs sent the same requests on the same day. An earlier test without the limit, which stood in this guide before, had 29 (3-bit) and 61 (4-bit) of 940 cut off; the difference is within chance (p 0.08 and 0.63). Every complete answer fitted
its schema. Of the 19 answers that are still cut, 18 run on inside a string without a `maxLength`, and one keeps adding fields to an object that allows any number of them. So give strings a maximum length, name the fields in the prompt, set `max_tokens`, and
treat `finish_reason` `length` as an error. These shares belong to our test and say nothing about ordinary use.

The numbers come from an AMD Instinct MI355X in the plugin's reference kernels, without a drafter. `reasoning_effort` was low, 260 of the 940 requests ran at temperature 0 and 680 at 1.0.

### Tool calls

The server reads the arguments of a tool call by the types in your schema:

- A field declared as a string arrives as the text the model wrote, also when it looks like something else (`true`, `1.10`, `{"a": 1}`). Numbers, booleans, lists and objects arrive as such. In the version of 25 December such a string could arrive as a number, a boolean or an object.
- This holds as well for fields that come through a `$ref` or an `allOf` at the top of the schema, or through `patternProperties`. If patterns of different types stand in one tool, `1.10` can still become 1.1. An `anyOf` or `oneOf` at the top is not looked into.
- The arguments are always valid JSON. A number too large for JSON readers, such as `1e999`, arrives as text, and half of a surrogate pair as the character U+FFFD.
- What the model says before a call or between two calls arrives as normal text. The version of 25 December lost it.
- The model now and then adds something to a tool's name, such as `Bash.command` for a tool named `Bash`. The server then uses `Bash`, unless you registered a tool with the longer name.

It is the same with streaming and without, in `/v1/chat/completions` and `/v1/responses`.

### Streaming and cut answers

Streaming a long answer costs no more per piece than a short one. vLLM 0.33 reads the whole reply again for every streamed piece: after 30,000 tokens of thinking
that takes 18.2 ms for a piece of 4 tokens on one CPU core. This image reads only the new text, 0.04 ms. `--without native-streaming` brings vLLM's own way back.

A streamed answer has the same text as the answer in one piece, also when `max_tokens` cuts it. vLLM's own parser can lose text there: an answer in which the
model writes no channel header arrives empty, and an answer that ends or is cut right after ` to`, ` t` or `<` arrives without those characters.
Several tool calls in one streamed answer all arrive, also under heavy load; vLLM's own parser can lose one or more of them there.

If `max_tokens` cuts a tool call in half, the unfinished call is left out of the answer; `finish_reason` says `length`. With `max_tokens` 1 or 2 the answer is
empty, because the model starts with an internal header.

### What the server refuses

A request over one of these limits gets an error (HTTP 400) and does not reach the model:

| In one request | Limit |
|---|---|
| `stop` strings | 4 |
| `stop_token_ids` | 128; 126 together with `min_tokens` |
| `allowed_token_ids` | 1,024 |
| `bad_words` | 128 entries and 1,024 tokens in total |
| conversations in `/v1/chat/completions/batch`, prompts in `/v1/completions` | 1,024 |
| a chat template, or the tokenizer options `tokenize`, `padding`, `max_length`, `tokenizer_kwargs`, `return_dict` and `return_tensors`, in `chat_template_kwargs` | not accepted |
| pictures | 8 with `--vision` ([Pictures](#pictures)), otherwise not accepted |
| video, audio, `mm_processor_kwargs`, `media_io_kwargs` | not accepted |
| `min_p`, `logit_bias` | not accepted while the drafter is on; a server started `--without drafter` takes them, `logit_bias` with up to 1,024 entries |

With `--api-key`, a request without the key gets an error (HTTP 401) on `/tokenize`, `/detokenize` and `/invocations` too, unlike plain vLLM.
Pages that only read stay open without the key: `/health`, `/ping`, `/metrics`, `/load`, `/version`, `/kv_event_sources` and the API docs (`/docs`,
`/redoc`, `/openapi.json`). Anyone who can reach the port can see that the server runs, its version and how busy it is, but no prompts or answers.

A web page from another address cannot call the API from the browser, because the server sends no CORS headers. The routes for splitting
a server over several machines (`/inference/v1/generate`, render and derender) are off. These limits come from vLLM 0.33 and from later vLLM security fixes
that we added to the image.

## Pictures

With `--vision` the server reads pictures as well as text:

```bash
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh --vision
```

It is off by default, because the picture part of the model takes card memory that a text server uses for its KV cache. There is nothing more to download: the picture part is in both weight sets.
`--vision` works together with `--weights 4bit`, `--kv bf16` and the other options. The first start with it compiles graphs of its own.

With `--vision` most of the parts that make text faster in this version are off, because we have not tested those together with pictures. The new 4-bit set also rounds one input in another way there: the text server uses one fixed scale for each layer at `down_proj`, the server with `--vision` works out a scale for each token. We tried both with pictures and kept the second. So start with `--vision` only when you send pictures. The KV cache is smaller with it too ([Memory](#memory)).

A prompt with a picture is slower than text in both parts. These times are from the version of 25 December, with its 4-bit set. Reading: a picture of 1792 x 1792 took 2.66 s to the first token with the 3-bit set and 2.36 s with the 4-bit set, a text of about the same length 1.21 s and 1.20 s. Answering: a prompt with pictures gets a simpler form of drafting. With the 4-bit set and 8 requests at once we measured about 465 tok/s in total for a question about a picture, and about 597 tok/s for the same question with the picture described in one sentence. One request alone, with a picture and long thinking, ran at 103 to 110 tok/s with the 3-bit set and at 91 to 93 tok/s with the 4-bit set (six replies each).

Pictures go inside the request, in the OpenAI format, as base64 data. This sends `screen.png` from the current folder:

```bash
{ printf '{"model": "glimmer", "reasoning_effort": "low", "max_tokens": 4096, "messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,'
  base64 -w0 screen.png
  printf '"}}, {"type": "text", "text": "What does this screen show?"}]}]}'
} | curl -s http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d @-
```

The picture goes through a pipe here because a shell refuses arguments of more than 128 KB, and most screenshots are larger than that. The same in Python, without extra packages, for one picture and for two:

```python
import base64, json, mimetypes, urllib.request

def picture(path):
    kind = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(open(path, "rb").read()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}}

def ask(question, *paths):
    content = [picture(p) for p in paths] + [{"type": "text", "text": question}]
    body = {"model": "glimmer", "reasoning_effort": "low", "max_tokens": 4096, "messages": [{"role": "user", "content": content}]}
    request = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"]

print(ask("What does this screen show?", "screen.png"))
print(ask("What is different in the second picture?", "before.png", "after.png"))
```

Both examples set `reasoning_effort` to `low`. The model thinks before it answers, and with the default, `xhigh`, and `max_tokens` 4096 the answer was missing in 7 to 21 of 60 replies to one simple picture question: the tokens ran out while the model was still thinking.
`finish_reason` is then `length` (`stop_reason` `max_tokens` on `/v1/messages`). Set `reasoning_effort` lower or `max_tokens` higher. How many tokens are enough at `xhigh` depends on the question; numbers for 240 short ones are below.

The question was to read a four-digit number from a picture, asked 60 times each.
On an MI355X, without a drafter, the answer was missing in 17 replies with the 16-bit model and in 21 with the 4-bit set, on the R9700 in 11 with the 3-bit set and in 7 with the 4-bit set.
On this one question the 4-bit set thought about 15 % shorter on the R9700 than the same weights in the plugin's reference kernels on an MI355X. A change of the picture that nobody can see moves the length there by up to 30 %. So we asked 240 other picture questions three times each, at the default settings with `max_tokens` 8192, with our picture code and with vLLM's, both on the R9700 with the 4-bit weights. The replies were about the same length (1.6 % shorter with our code, 95 % interval 4.8 % shorter to 1.7 % longer), and 572 of 720 answers were right, against 571 with vLLM's. A small difference is not excluded. Of these 1,440 replies 39 were longer than 4,096 tokens, and 9 were cut at 8,192.
At `low`, none of the 4,000 picture questions we asked each set on an MI355X, with the picture code of vLLM, reached a limit of 2,048 tokens. On the R9700 one of 1,000 did with the 4-bit set. These were short questions; an open one can take longer.

With `--api-key`, add the header `Authorization: Bearer KEY` to both.

### Formats, sizes and tokens

PNG, JPEG, WebP, GIF, BMP and TIFF work. HEIC, the format iPhones save by default, does not: send a JPEG. Of an animated GIF or WebP the server reads the first frame, and a photo is turned the way its EXIF mark says. Transparent parts become white,
so white writing on a transparent picture disappears. A grey picture with 16 bits a pixel is scaled to 8 bits by its own darkest and brightest value.

A picture costs one token for every 28 x 28 pixels and at most 4,096 tokens. Up to about 3.2 million pixels (1792 x 1792) it is read at nearly its own size, with each side rounded to a multiple of 28.
A larger one is scaled down first, so small print in a 4K screenshot can become unreadable. Cut out the part you are asking about and send that.

| Picture | Tokens | First token, 3-bit, s | First token, 4-bit of 25 December, s |
|---|---|---|---|
| 448 x 448 | 256 | 0.21 | 0.20 |
| 896 x 896 | 1,024 | 0.60 | 0.56 |
| 1920 x 1080 | 2,691 | 1.67 | 1.50 |
| 1792 x 1792 | 4,096 | 2.66 | 2.36 |
| 3840 x 2160, scaled to 2380 x 1344 | 4,080 | not measured | not measured |

One request with one picture on an idle server, nothing in the prefix cache, medians of 5 requests.
The test pictures were plain ones that decode at once, so the times leave out the decoding of a large photo. On one core of another machine that took about 10 ms for a JPEG of 1792 x 1792, 26 ms for a WebP and 60 ms for a PNG, and about 40, 130 and 230 ms at 12 megapixels.

A prompt can hold up to 8 pictures, 32,768 tokens at most. The server reads them one after the other, so the wait grows with their number: eight of the largest took 21 s with the 3-bit set and 20 s with the 4-bit set, until an answer of 32 tokens was complete (one request each). Pictures of a conversation that is still in the prefix cache are not read again.

Answers to a prompt with pictures use a simpler form of drafting than text answers and so come out more slowly ([numbers](#pictures)). That holds for every turn of a chat as long as a picture is in it. A text request that
runs at the same time as one with a picture comes out more slowly too; we have not measured by how much.

In a chat the pictures of earlier turns count too, because a chat program sends the whole conversation again each time. The message with the ninth picture is refused with `At most 8 image(s) may be provided in one prompt.`, and so is every message
after it. Start a new chat then, or delete older messages with pictures from this one.

### Memory

| | 3-bit | 4-bit |
|---|---|---|
| KV cache with `--vision`, tokens | 780,605 | 715,959 |
| KV cache without it, tokens | 1,314,075 | 1,279,705 |

The context per request is 262,144 tokens, or up to 524,288 with `--max-model-len`. The server needs at least 25 GiB of free card memory to start with `--vision`, 4 GiB more than without. Host RAM: about 4 to 4.5 GiB on a fresh server.
The pictures of all requests together now have one limit. At the start the server looks at the free host RAM, keeps what it needs for itself and gives the rest to pictures, at least 2 GiB. When more pictures come in at once, the later ones wait for their turn; text requests do not wait. In our test on another machine 48 requests with large pictures at once ran in 16 GiB of RAM; the version of 25 December ran out of memory with 28 GiB. `--picture-ram GIB` sets the limit by hand, and `--picture-ram 0` turns it off. A request that waits still holds its own data in RAM, and the number of waiting requests has no limit. The server warns when less than 15 GiB is free.

Text requests come more slowly on a server with `--vision` than on one without it, because most of the new parts of this version are off there. We have not measured by how much. The words can differ too, because the drafts are made in another way.

### Web addresses and other refusals

The server opens no web addresses and no local files that a request names: such an address could lead into your own network. To allow it for certain hosts, name them at the start:
`--vision --picture-hosts images.example.com`, several with commas between them. The server then fetches pictures from exactly these hosts and follows no redirects. It doesn't check where such a name leads, so name only hosts whose DNS
entries you trust.

A refused request gets an error (HTTP 400), and other requests go on:

| What was sent | The message begins with |
|---|---|
| 9 pictures or more, those of earlier turns included | `At most 8 image(s) may be provided in one prompt.` |
| a picture, to a server started without `--vision` | `At most 0 image(s) may be provided in one prompt.` |
| a web address | `This server does not open this web address: its host is not one of the allowed domains.` |
| a local file (`file:`) | `Cannot load local files.` |
| a broken file, or HEIC, AVIF, ICO, ICNS, EPS, PDF or SVG | `Failed to load image: this is not a picture the server can open.` |
| a strip too long and narrow to be scaled to 4,096 tokens | `picture of 2 x 9368 patches (4684 tokens): this server takes at most 4096 tokens a picture` |
| a video | `This server does not read videos` |
| sound | `At most 0 audio(s) may be provided in one prompt.` |
| `mm_processor_kwargs` or `media_io_kwargs` | `Per-request mm_processor_kwargs are disabled by default`, or the same with `media_io_kwargs` |
| more than 178,956,970 pixels | `The picture is too large` |
| data that is not base64 | `The data in the picture's data: URL is not base64.` |
| a `data:` address that does not say `;base64` | `A data: URL has to hold base64 data and say so` |

With `--picture-hosts` two cases get another code: a picture that the host does not have gets HTTP 422, and an address where nobody answers gets HTTP 500. A very slow host held a request for about half a minute to a minute in our tests before it was refused.

The server doesn't read videos. This model needs a step for video frames that vLLM 0.33 doesn't have, and the answers would be wrong. Send single pictures of the video.

### How well it reads them

The new 4-bit set has the same picture part in 16 bits, but its language model is another one. So we asked both 4-bit sets the same questions on an MI355X, with the way of rounding that `--vision` uses, in the plugin's reference kernels, with vLLM's picture code and without a drafter. One run each at temperature 0 with `reasoning_effort` low:

| Right answers | 4-bit of 24 December | New 4-bit set |
|---|---|---|
| 1,000 questions (600 from TextVQA, 400 from ChartQA), on an MI355X | 784 | 780 |
| 3,000 other questions from the same two sources, on an MI355X | 2,347 | 2,339 |
| Both together | 3,131 | 3,119 |

Of the 4,000 the new set has 12 fewer right, 0.3 points; the 95 % range of that difference is -0.9 to +0.3 points. That is within chance, and a loss of up to about one point is still possible.

Everything below was asked before this version, with the two sets of 24 December. Of 4,000 questions about pictures the new 3-bit set had 3,125 right and the one of 24 December 3,102, on an MI355X. That difference is within chance (95 % range -0.03 to +1.18 points). A second run of the 4-bit set of 24 December on the 1,000 questions had 779 right, so a total further down is 3,126 and not 3,131.

We asked 1,000 questions about pictures (600 from TextVQA and 400 from ChartQA), one run each at temperature 0 with `reasoning_effort` low:

| 1,000 picture questions, right answers | 16-bit model | 3-bit of 24 December | 4-bit of 25 December |
|---|---|---|---|
| This server, on the R9700 | does not fit on this card | 779 | 780 |
| The weights in reference kernels, on an MI355X | 777 | 768 | 784 |

The 3-bit set reads pictures with vLLM's own code. In our test of 1,000 picture questions it had 779 right that way and 766 with our code (p 0.029), so we use vLLM's there. The 4-bit set reads them with our code: 780 right, 782 with vLLM's.
In the second row all three ran with vLLM's code and without a drafter. Further runs there gave 774 and 781 for the 16-bit model, 761 for the 3-bit set and 779 for the 4-bit set. The 779 of the 3-bit set on the R9700 is the highest of its three runs with vLLM's picture code (779, 768 and 761), so please don't read it as better than the 16-bit model.
When we asked the questions on the R9700, answers to prompts with pictures were still drafted in the same way as text answers.

On the MI355X the 3-bit set was behind the 16-bit model on these 1,000 questions in every run, by 0.6 to 2.0 points. With 1,000 questions a difference of a point is hard to tell from chance.

So we asked 3,000 other questions from the same two sources (2,298 from TextVQA and 702 from ChartQA), one run each on the MI355X, with vLLM's picture code and without a drafter:

| 3,000 other picture questions, right answers | 16-bit model | 3-bit of 24 December | 4-bit of 25 December |
|---|---|---|---|
| The weights in reference kernels, on an MI355X | 2,318 (77.3 %) | 2,334 (77.8 %) | 2,347 (78.2 %) |

Here neither set was behind the 16-bit model. The 95 % interval of the difference is -0.2 to +1.3 points for the 3-bit set and +0.2 to +1.7 points for the 4-bit set, so a loss of more than one point is unlikely with either. We don't conclude from this that our sets read pictures better than the original. Together with the 1,000 questions, asked again on the same servers, the 16-bit model had 3,099 of 4,000 right, the 3-bit set 3,095 and the 4-bit set 3,126.
An emulation of our picture code, with the 3-bit weights on the same machine, had 2,341 of the 3,000 right. We found no difference to vLLM's code there (p 0.56).

The picture part runs in 16 bits with both sets. No picture was used when we made the 3-bit and 4-bit weights. The questions are in English; we tested no other language.

## The date in the prompt

The prompt format of this model starts with a line that holds the current date. That has two effects on a server that runs
for more than a day:

- After midnight UTC every prompt differs from yesterday's near its start. A long conversation that was in the prefix cache is
  read again in full, once. The tables under [Speed](#speed) show how long that takes.
- Two runs of the same prompt on different days are two different prompts, so their replies can differ at temperature 0 as
  well.

Start with `--fix-date` to keep the start day's date for as long as the server runs. Cached conversations then survive midnight,
and the model is told an old date from the second day on. A client can do the same per request with
`"chat_template_kwargs": {"current_date": "2026-12-22"}`.

`reasoning_effort` stands near the start of the prompt as well. Changing it within a conversation makes the server read the whole conversation again, so
keep one setting per conversation.

## Speed

### v1 against v2

| **3-bit** | v1 | v2 |
|---|---|---|
| Decode, 1 request, with thinking, tok/s | 210.3 | 251.0 |
| Decode, 1 request, without thinking, tok/s | 261.2 | 268.9 |
| Total, 1 request, with thinking, tok/s | 198.6 | 226.0 |
| Total, 2 requests at once, with thinking, tok/s | 333.0 | 390.5 |
| Total, 4 requests at once, with thinking, tok/s | 504.5 | 634.2 |
| Total, 8 requests at once, with thinking, tok/s | 702.0 | 904.7 |
| First token, prompt of 1.7K tokens, s | 0.50 | 0.49 |
| First token, prompt of 6.1K tokens, s | 1.76 | 1.73 |
| First token, prompt of 12K tokens, s | 3.46 | 3.40 |
| First token, prompt of 24K tokens, s | 7.27 | 7.13 |
| First token, prompt of 47K tokens, s | 15.37 | 14.98 |
| First token, prompt of 64K tokens, s | 22.10 | 21.59 |
| First token, prompt of 128K tokens, s | 52.3 | 51.5 |
| First token, prompt of 256K tokens, s | 139 | 137 |
| First token, prompt of 512K tokens, s | 415 | 410 |
| First token of the next question behind 128K tokens, s | 0.51 | 0.14 |
| First token of the next question behind 256K tokens, s | 1.06 | 0.21 |
| First token of the next question behind 512K tokens, s | 2.02 | 0.32 |
| Decode behind 128K tokens, tok/s | 118 | 136 |
| Decode behind 256K tokens, tok/s | 87 | 109 |
| Decode behind 512K tokens, tok/s | 68 | 90 |
| Room for context (KV cache), text server, tokens | 1,512,052 | 1,314,075 |
| Room for context with `--vision`, tokens | 932,282 | 780,605 |
| Longest context a request can have, tokens | 524,288 | 1,048,576 |
| Right answers of 4,141 | 3,840 | 3,841 |
| Right answers of 2,000 hard MMLU-Pro questions, asked twice | 1,719 / 1,701 | 1,705 / 1,704 |
| Right answers of 4,000 picture questions | 3,102 | 3,125 |
| KL to the 16-bit model, 127 test texts (lower is closer) | 0.056 | 0.052 |
| Download, without the drafter, GB | 16.6 | 17.9 |

| **4-bit** | v1 | v2 |
|---|---|---|
| Decode, 1 request, with thinking, tok/s | 183.6 | 244.7 |
| Decode, 1 request, without thinking, tok/s | 217.6 | 273.8 |
| Total, 1 request, with thinking, tok/s | 161.7 | 221.6 |
| Total, 2 requests at once, with thinking, tok/s | 297.1 | 393.0 |
| Total, 4 requests at once, with thinking, tok/s | 459.7 | 621.4 |
| Total, 8 requests at once, with thinking, tok/s | 649.9 | 863.4 |
| First token, prompt of 1.7K tokens, s | 0.48 | 0.47 |
| First token, prompt of 6.1K tokens, s | 1.74 | 1.71 |
| First token, prompt of 12K tokens, s | 3.45 | 3.35 |
| First token, prompt of 24K tokens, s | 7.15 | 7.00 |
| First token, prompt of 47K tokens, s | 15.13 | 14.74 |
| First token, prompt of 64K tokens, s | 21.83 | 21.22 |
| First token, prompt of 128K tokens, s | 52.2 | 50.0 |
| First token, prompt of 256K tokens, s | 139 | 132 |
| First token, prompt of 512K tokens, s | 417 | 391 |
| First token of the next question behind 128K tokens, s | 0.50 | 0.14 |
| First token of the next question behind 256K tokens, s | 1.03 | 0.21 |
| First token of the next question behind 512K tokens, s | 2.01 | 0.33 |
| Decode behind 128K tokens, tok/s | 98 | 131 |
| Decode behind 256K tokens, tok/s | 75 | 113 |
| Decode behind 512K tokens, tok/s | 65 | 85 |
| Room for context (KV cache), text server, tokens | 1,178,071 | 1,279,705 |
| Room for context with `--vision`, tokens | 595,295 | 715,959 |
| Longest context a request can have, tokens | 524,288 | 1,048,576 |
| Right answers of 4,141 | 3,853 | 3,847 |
| Right answers of 2,000 hard MMLU-Pro questions, asked twice | 1,713 / 1,730 | 1,691 / 1,722 |
| Right answers of 4,000 picture questions | 3,131 | 3,119 |
| KL to the 16-bit model, 127 test texts (lower is closer) | 0.032 | 0.048 |
| Download, without the drafter, GB | 19.5 | 18.5 |

v1 is our release of 25 December (image `muse-glimmer-1.5-30b-rocm10-vllm033-20261225-r1.1`, weights `r1`), with the figures we published then. v2 is this release of 28 December (image `muse-glimmer-1.5-30b-rocm10-vllm033-20261228-r2`, weights `r2`). Speeds: the same benchmark, one R9700 at 300 W. v2's 4-bit speeds with short prompts are from the build before the final image. v1's speeds with short prompts are from the image of 24 December, which ran at the same speed as the one of 25 December in a direct comparison, and its long prompts from the build before that. Answers, pictures and KL: the weights on an MI355X. The 4,141 answers are GSM8K and HumanEval twice each, 1,000 MMLU-Pro questions and LiveCodeBench. We call a difference below about 2 % between two days "about the same". Every run also writes other replies, so a decode score for one request has a 95 % range of its own, up to 13 % to one side; the benchmark page has the ranges. v1 with 3 bits also ran beside v2 on the evening of 28 December, on the same cards: 210.4 tok/s with one request, 258.7 without thinking, and 336.7, 507.8 and 727.7 in total for 2, 4 and 8. Against that run v2's totals are 16, 25 and 24 % higher.

The tables show the text server. With `--vision` most of the new speed settings are off, for text too ([Pictures](#pictures)).

The speeds with short prompts below were measured on 28 December. The 3-bit set was measured on this image itself, the 4-bit set on the build before it.

### Decode, one request, by prompt category

Tokens per second. "Thinking" and "no thinking" are explained below the tables.

| BetterBench category | 3-bit, thinking | 3-bit, no thinking | 4-bit, thinking | 4-bit, no thinking |
|---|---|---|---|---|
| code | 229.7 | 305.0 | 233.2 | 311.2 |
| reasoning | 186.0 | 153.5 | 190.1 | 163.3 |
| prose | 190.2 | 123.4 | 191.1 | 118.5 |
| json | 308.0 | 373.8 | 293.2 | 365.6 |
| file_edit | 337.7 | 345.5 | 284.3 | 334.0 |
| summarization | 364.2 | 375.9 | 357.1 | 417.4 |
| chat (no weight) | 285.4 | 195.9 | 286.8 | 201.5 |
| math (no weight) | 288.3 | 347.8 | 289.8 | 344.1 |
| **weighted decode** | **251.0** | **268.9** | **244.7** | **273.8** |
| 95 % range of the weighted decode | 237 to 274 | 249 to 291 | 227 to 266 | 256 to 305 |

These speeds hold for short prompts: BetterBench's have about 180 to 320 tokens. The speeds behind long prompts:

| Prompt, one request | 3-bit, tok/s | 4-bit, tok/s |
|---|---|---|
| 128K tokens | 136 | 131 |
| 256K tokens | 109 | 113 |
| 512K tokens | 90 | 85 |

These runs used the low thinking level and other questions than BetterBench ([Long prompts](#long-prompts)), so the two tables are no exact comparison.

Behind long prompts the model writes more slowly, because each step takes longer. How many tokens a step gives depends on the task as well: the drafter sees the last 2,048 tokens only,
so where an answer repeats text from further back, fewer of its drafts are accepted.

Weighted decode is 30 % code, 20 % reasoning, 15 % prose, 15 % json, 10 % file_edit and 10 % summarization, each the median of its replies. Temperature 0.7,
top-p 0.95, top-k 20, which is BetterBench's default. The range is wide because each category has only 20 replies.
"No thinking" means that the benchmark opens the answer itself at the end of the prompt, so the model writes no thinking text.

The drafter guesses best when the next words are predictable. At this model's own default, temperature 1.0, a step gave
4 to 8 % fewer tokens than at 0.7 in our tests of the drafter with the 16-bit model. With the version of 25 December the weighted decode at the default settings (temperature 1.0, top-p 0.95, top-k 64) was 7 % lower than at 0.7 / 0.95 / 20 with the 3-bit set and 9 % lower with the 4-bit set of that version ([tables](BENCHMARKS.md#speeds-at-metas-recommended-sampling)). Expect about the same here; we have not measured it again.

### Several requests at once

| Requests | 3-bit, total tok/s | 4-bit, total tok/s | Drafts per request and step |
|---|---|---|---|
| 1 | 226.0 | 221.6 | 31 |
| 2 | 390.5 | 393.0 | 15 |
| 4 | 634.2 | 621.4 | 15 |
| 8 | 904.7 | 863.4 | 7 |

With thinking, and with short prompts as above. The server lowers the number of drafts as more requests run, so that one step stays short. The drafts form a tree: for some places in the text the drafter proposes more than one word, and the model takes the one that fits.

### Prompt reading

One request. The question itself was not in the prefix cache, but the first 128 tokens were: they are the start of the chat template, the same in every prompt. They count in the reading speed, which is therefore up to 8 % too high at 1.7K tokens, 2 % at 6.1K and less at longer prompts.

| Prompt tokens | 3-bit, prompt tok/s | 3-bit, first token, s | 4-bit, prompt tok/s | 4-bit, first token, s |
|---|---|---|---|---|
| 1.7K | 3,424 | 0.49 | 3,509 | 0.47 |
| 6.1K | 3,520 | 1.73 | 3,550 | 1.71 |
| 12K | 3,507 | 3.40 | 3,541 | 3.35 |
| 24K | 3,365 | 7.13 | 3,408 | 7.00 |
| 47K | 3,125 | 14.98 | 3,176 | 14.74 |
| 64K | 2,963 | 21.59 | 3,022 | 21.22 |

### Long prompts

One request at a time. "From the cache" is the next turn of the same conversation: a short new question behind the same text.
Measured on this image, on 28 December: medians of 3 prompts at 128K and of 2 each at 256K and 512K. All with `reasoning_effort` low; the first tokens and the hidden facts at temperature 0, the decode speeds at temperature 0.7, top-p 0.95 and top-k 20.

| Prompt tokens, set | First token, s | First token from the cache, s | Hidden facts found |
|---|---|---|---|
| 128K, 3-bit | 51.5 | 0.14 | 6 of 6 |
| 128K, 4-bit | 50.0 | 0.14 | 6 of 6 |
| 256K, 3-bit | 137 | 0.21 | 4 of 4 |
| 256K, 4-bit | 132 | 0.21 | 4 of 4 |
| 512K, 3-bit | 410 | 0.32 | 4 of 4 |
| 512K, 4-bit | 391 | 0.33 | 4 of 4 |

The decode speed behind these prompts stands under [Decode, one request](#decode-one-request-by-prompt-category). The 512K row needs `--max-model-len 524288`; the
other two run with the default as well. All three lengths ran with `--max-model-len 524288`. In the second half of a 512K prompt both cards ran their memory one step slower at times, in about 12 % of the readings; the first-token times are within 0.2 % of what the shorter prompts predict.

## Context and KV cache

Of the model's 52 layers, 39 look at the last 2,048 tokens only and 13 look at the whole prompt. Only the 13 need more
memory as a prompt grows.

| | KV cache, tokens: 3-bit | KV cache, tokens: 4-bit | Context per request: default, maximum |
|---|---|---|---|
| `--kv fp8` (default) | 1,314,075 | 1,279,705 | 262,144, 1,048,576 (524,288 with `--vision` and with `4bit-r1`) |
| `--kv bf16` | about 811,000 with `3bit-r1`; the new set not measured | 686,420 | 262,144, 262,144 |

With `--kv fp8` the 13 full-length layers store 8-bit values; the other 39 stay at 16 bits.

Prefix caching is on: the next turn of a conversation reuses the whole previous prompt, with the reasoning sent back or not, so the server reads only
the new text. When all conversations together need more than the cache holds, one of them is read again in full. `--no-prefix-cache` turns it off.

### Up to 1,048,576 tokens

```bash
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh --max-model-len 1048576
```

Both formats of the KV cache start with 262,144 tokens per request. With `--kv fp8`, the default, a request can have up to 1,048,576 tokens, or 524,288 with `--vision`. We tried it with the 3-bit set and with `4bit-r2`, each with a text of about 1,000,000 tokens and three numbers hidden in it: both sets found all three, and the second and third question got their first token after 0.5 to 0.7 s with either set. `4bit-r1` takes up to 524,288 tokens. The test only asks for numbers that stand in the text; it says nothing about how well the model sums up such a text.

Three things to know before you use it:

- The first read is long: 22 minutes with the 3-bit set and 21 with `4bit-r2`, for 1,000,000 tokens.
- While the server reads, other requests wait. A short question that we sent during the read was answered after 21 and 20 minutes.
- The KV cache has to hold the whole text. With this limit, on a card that no other program uses, it holds 1,437,719 tokens with the 3-bit set and 1,399,476 with `4bit-r2`, so one text of this length fits and a second one does not. When other chats have pushed the text out, the next question reads it again from the start. If the desktop or another program uses the same card, the cache is smaller and the server may allow less than you asked for; the line `context limit:` at the start says how much.

## Accuracy

Both sets are lossy, in the places below. Everything else runs at the precision of Meta's 16-bit checkpoint.

| What | 3-bit set | 4-bit set | Switch |
|---|---|---|---|
| Weights of the 52 layers | 3 and 4 bits, 3.43 on average ([below](#the-new-3-bit-set)) | 3 and 4 bits, 3.59 on average ([below](#the-new-4-bit-set)) | none |
| Activations in their matrix products | 8 bits | 8 bits | none |
| Output matrix | the same as the 4-bit set | 4 bits, with 8-bit input; the drafter has its own with 8 bits | none |
| Token embedding | 8 bits | 8 bits | none |
| KV cache in the 13 full-length layers | 8 bits | 8 bits | `--kv bf16` turns it off |
| Picture part | 16 bits | 16 bits | |

All of it together, against the 16-bit model, on an MI355X:

| | 3-bit | 4-bit |
|---|---|---|
| KL on 127 test texts, lower is closer | 0.052 | 0.048 |
| KL on 359 reasoning texts | 0.033 | 0.030 |
| The same most likely token, 127 test texts | 91.8 % | 92.2 % |

On the MI355X the weights ran in the plugin's reference kernels, not in our R9700 kernels. On the first of the two text sets the two weight sets are close: 0.040 to 0.055 is the 95 % range for the 4-bit set.

The drafter is not in this table. It proposes tokens, and the model accepts or replaces each one. The tests below ran with it on.

| Test | 16-bit model | 3-bit of 24 December | 4-bit of 24 December |
|---|---|---|---|
| GSM8K, 1,319 questions, 2 runs each | 97.0 % | 97.1 % | 97.0 % |
| HumanEval, 164 tasks, 2 runs each | 99.1 % | 97.9 % | 98.8 % |
| Facts found in prompts of 115K to 119K tokens, 40 facts in 25 prompts | 40 | 40 | 40 |

Counted in answers, against the 16-bit model: in GSM8K the 3-bit set lost 8 and won 9 of 2,638, the 4-bit set lost 10 and won 10. In HumanEval the 3-bit set lost 4 of 328 and won none, the 4-bit set lost 3 and won 2.
That is a narrow pass for the 3-bit set in HumanEval: our pass mark allows a net loss of 4 answers there, and chance alone could explain the difference (p 0.125).

All three ran the same questions with the same seeds and sampling: temperature 1.0, top-p 0.95 and top-k 20, with thinking at `xhigh`, the default. The server's own
default is top-k 64. The 16-bit model does not fit on this card; it ran in vLLM without our plugin on an AMD Instinct MI355X. The pass marks were written down
before the run.

These answer tests ran on the first release of 24 December and were not repeated on the R9700. This version computes with faster kernels and drafts in another way.

### The new 3-bit set

It has 3.43 bits a weight on average, with the scales counted in. The two matrices that open the feed-forward part (`gate_proj` and `up_proj`) have 3 bits in all 52 layers, the one that closes it (`down_proj`) in 19, and the attention's q, k, v and gate in 36. The rest has 4 bits, the output matrix too, with its input in 8 bits. Which layers keep 4 bits was chosen by how much each one moves the model's output. After the quantisation we trained the scales against the 16-bit model's outputs. For this tuning we left out every text that shares 13 words in a row with GSM8K, HumanEval, MMLU-Pro, LiveCodeBench or our long-prompt test. The first calibration and tuning of the 3-bit layers, for the set of 24 December, did not have that check for all of these tests.

On 4,141 answers the new 3-bit set is level with our 4-bit sets: 3,841 right, against 3,853 for the old 4-bit set (95 % range of the difference -0.8 to +0.2 points) and 3,847 for the new one (-0.6 to +0.3). The 3-bit set of 24 December had 3,840. On 2,000 further MMLU-Pro questions, each asked twice (at temperature 0 and 1.0), the new 3-bit set had 1,705 and 1,704 right and the one of 24 December 1,719 and 1,701. That is 0.27 points fewer, which can be chance (95 % range of the difference -0.98 to +0.43). The 4-bit set of 24 December had 1,713 and 1,730: there the new 3-bit set is 0.85 points behind, more than chance explains (range 0.17 to 1.53). It is level with the new 4-bit set (1,691 and 1,722). On our 127 test texts the new set is closer to the original model's own probabilities than the one of 24 December (KL 0.052 against 0.056), on 359 reasoning texts there is no difference we can show (0.033 and 0.034).

| On an MI355X | 16-bit model | 3-bit of 24 December | New 3-bit set |
|---|---|---|---|
| KL, 127 test texts | 0 | 0.056 | 0.052 |
| KL, 359 reasoning texts | 0 | 0.034 | 0.033 |
| GSM8K, 2 runs, right of 2,638 | 2,564 | 2,558 | 2,558 |
| HumanEval, 2 runs, right of 328 | 322 | 325 | 322 |
| MMLU-Pro, fixed subset, right of 1,000 | 838 | 818 | 818 |
| LiveCodeBench v6, right of 175 | 146 | 139 | 143 |
| **All, right of 4,141** | **3,870** | **3,840** | **3,841** |
| MMLU-Pro, 2,000 further questions, asked twice (temperature 0 / 1.0), not in "All" | not asked | 1,719 / 1,701 | 1,705 / 1,704 |

GSM8K and HumanEval were asked twice, so the 4,141 answers belong to 2,658 different questions. The ranges above count a question once. The answers come from the weights in stock vLLM, with `reasoning_effort` at `xhigh`, no drafter and 8-bit inputs, not from the R9700 server. One exception: in GSM8K and HumanEval the 3-bit set of 24 December had 16-bit inputs, which can only favour it. IFEval, HumanEval+, MBPP+ and BFCL were not run with the new set. Of 4,000 questions about pictures the new 3-bit set had 3,125 right and the one of 24 December 3,102, on an MI355X. That difference is within chance (95 % range -0.03 to +1.18 points).

### The new 4-bit set

We call it 4-bit; on average it has 3.59 bits a weight, with the scales counted in. Most matrices have 4 bits. In 44 of the 52 layers the two matrices that open the feed-forward part (`gate_proj` and `up_proj`) have 3 bits, and in 19 layers the one that closes it (`down_proj`) has 3 too. Which layers keep 4 bits was chosen by how much each one moves the model's output. After the quantisation we trained the scales against the 16-bit model's outputs. For this tuning we left out every text that shares 13 words in a row with GSM8K, HumanEval, MMLU-Pro, LiveCodeBench or our long-prompt test. The first calibration and tuning of the 3-bit layers, for the set of 24 December, did not have that check for all of these tests. The output matrix has 4 bits and takes its input in 8 bits.

The set takes 18.5 GB, 1.1 GB less than the 4-bit set of 24 December, and each step reads less from the card memory. That is where much of its speed comes from.

It is further from the 16-bit model than the set of 24 December: KL 0.048 against 0.032 on our 127 test texts and 0.030 against 0.024 on the 359 reasoning texts, all four measured on an MI355X. We repeated four of the answer tests with it:

| Right answers, on an MI355X | Asked | 16-bit model | 4-bit of 24 December | New 4-bit set |
|---|---|---|---|---|
| GSM8K, 2 runs | 2,638 | 2,564 | 2,566 | 2,559 |
| HumanEval, 2 runs | 328 | 322 | 323 | 321 |
| MMLU-Pro, fixed subset | 1,000 | 838 | 818 | 824 |
| MMLU-Pro, 2,000 further questions, asked twice (temperature 0 / 1.0), not in "All" | 2,000 | not asked | 1,713 / 1,730 | 1,691 / 1,722 |
| LiveCodeBench v6 | 175 | 146 | 146 | 143 |
| **All** | **4,141** | **3,870** | **3,853** | **3,847** |

These are 4,141 answers to 2,658 different questions, because GSM8K and HumanEval were asked twice, each time with other seeds. The new set has 6 right answers fewer than the old one and 23 fewer than the 16-bit model. All three found all 40 hidden facts in the long prompts. It is another run than the table above, so its figures for the 16-bit model differ a little. The answers come from the weights in stock vLLM on an AMD Instinct MI355X, with `reasoning_effort` at `xhigh`, no drafter and our 8-bit inputs, not from the R9700 server. IFEval, HumanEval+, MBPP+ and BFCL were not run with the new set.

On the first 1,000 MMLU-Pro questions `4bit-r2` had 824 right and `4bit-r1` 818; on 2,000 further ones, each asked twice (at temperature 0 and 1.0), `4bit-r2` had 1,691 and 1,722 right and `4bit-r1` 1,713 and 1,730. That is 0.75 points fewer with the new set, slightly more than chance explains (95 % range 0.03 to 1.47). The most right answers on these hard questions still come from `4bit-r1`, and `--weights 4bit-r1` starts it. These are questions on 14 subjects with up to ten answers to choose from. Our 3-bit set of 24 December had 1,719 and 1,701 in the same two passes; over both, it and `4bit-r2` are level (-0.85 to +0.50 points). The tables show both passes.

### QualityBench

These tests ran with the two sets of 24 December; the new sets were not asked. QualityBench 0.5.0 has seven scored tests. We ran it on Meta's 16-bit model and on both of our sets, all on an AMD Instinct MI355X, with a 16-bit KV
cache and no drafter. Our sets ran with 8-bit activations in the plugin's reference kernels. So these tables measure the weights together with the 8-bit activations; our R9700 kernels were not part of it.
Each table is one run at temperature 0 with the same questions for all three.

With `reasoning_effort` at `low` neither set differs from the 16-bit model by more than chance. At `xhigh`, the default, there is a small loss: over all 3,977 questions the 3-bit set is 0.7 points lower (sign test, p 0.044)
and the 4-bit set 0.6 points (p 0.081). With GSM8K as QualityBench grades it, that is 1.2 points (p 0.018) and 1.4 points (p 0.003). The weakest results are LiveCodeBench for the 3-bit set, 79.4 against 83.4 %, and MMLU-Pro for both sets, 81.8 against 83.8 %.

The 4-bit column in the tables of this section is the 4-bit set of 24 December.

With `reasoning_effort` at `xhigh`, the default:

| Test | Questions | 16-bit model | 3-bit | 4-bit |
|---|---|---|---|---|
| GSM8K, corrected grading (as QualityBench grades it) | 1,319 | 95.6 % (80.7 %) | 94.8 % (78.7 %) | 95.2 % (78.0 %) |
| IFEval | 541 | 92.1 % | 91.5 % | 92.6 % |
| MMLU-Pro, fixed subset | 1,000 | 83.8 % | 81.8 % | 81.8 % |
| HumanEval+ | 164 | 93.9 % | 95.1 % | 94.5 % |
| MBPP+ | 378 | 78.0 % | 80.2 % | 78.0 % |
| BFCL, 4 categories | 400 | 92.5 % | 92.8 % | 92.0 % |
| LiveCodeBench v6 | 175 | 83.4 % | 79.4 % | 83.4 % |

With `reasoning_effort` at `low`:

| Test | Questions | 16-bit model | 3-bit | 4-bit |
|---|---|---|---|---|
| GSM8K, corrected grading (as QualityBench grades it) | 1,319 | 93.5 % (69.7 %) | 94.0 % (68.2 %) | 94.2 % (68.7 %) |
| IFEval | 541 | 90.8 % | 89.3 % | 90.0 % |
| MMLU-Pro, fixed subset | 1,000 | 81.5 % | 81.6 % | 82.1 % |
| HumanEval+ | 164 | 94.5 % | 93.9 % | 94.5 % |
| MBPP+ | 378 | 76.5 % | 77.2 % | 77.8 % |
| BFCL, 4 categories | 400 | 92.8 % | 93.0 % | 92.8 % |
| LiveCodeBench v6 | 175 | 72.0 % | 70.3 % | 72.0 % |

QualityBench reads the $ that opens a formula as a dollar sign and so counts many right answers as wrong. The first GSM8K figure is graded by its own rule after those signs are taken off; the figure in
brackets is what it reports.

QualityBench accepts a version in a test if it is at most 2 points lower, or if the 95 % range of the difference includes zero. At `low` both sets pass all seven tests. At `xhigh` the 4-bit set misses that in GSM8K: as QualityBench grades it, the set is
2.7 points below the 16-bit model. It passes the other six tests, and the 3-bit set passes all seven. Three of these passes are right at the limit. In MMLU-Pro both sets are 2.0 points lower, which is more than
chance explains (p 0.01). In LiveCodeBench the 3-bit set is 4.0 points lower, and the range ends at zero.

A reply that reaches the token limit counts as wrong. At `xhigh` the limit was 16,384 tokens, and 32,768 in LiveCodeBench. In MMLU-Pro 19, 33 and 30 of the 1,000 replies (16-bit, 3-bit, 4-bit) reached it, in
LiveCodeBench 16, 21 and 16 of the 175. Over all seven tests it was 67, 90 and 74 replies, and 25, 34 and 19 of those were loops that repeat the same text without end. Most loops came in IFEval: 16, 20 and 12 of its 541
questions, and those differences are within chance.

26 of the 175 questions were cut at the limit of 32,768 tokens in at least one version. Two of them were loops of the 3-bit version. The other 24 were asked again with more room: each version got 15 of them right, and 9 were still open after an hour of writing in at least one version.

At `low` the limit in LiveCodeBench was 8,192 tokens; 9, 11 and 10 of the 175 replies reached it. Asked again with 16,384 tokens, all but 1, 0 and 4 of them finished, and none was a
loop: the limit was short for the hardest problems, the same for all three.

GSM8K has other figures here than in the table above: that test ran twice at temperature 1.0, with our sets on the R9700, and its prompt asks for a marked final answer. The scores cannot be compared with those in our Qwen4 guide either: that model ran without thinking, and this one always thinks.

### Compared with Meta's own INT4 weights

Our new 4-bit set is about as far from Meta's full-precision model as Meta's own INT4 weights: KL 0.048 against 0.047 on our test texts and 0.030 against 0.032 on reasoning texts, measured on the same machine, lower is closer. The 95 % ranges of ours are 0.040 to 0.055 and 0.028 to 0.032. Our language model has 14.6 GB, Meta's 14.4; the whole download without a drafter is 18.5 against 16.0 GB, because our picture part is stored in 16 bits.

The comparison of answers below was made with the 4-bit set of 24 December, which was closer (0.032 and 0.024) and larger (19.5 GB).

The 3-bit set of 24 December is further from the 16-bit model than Meta's INT4 weights: 0.056 against 0.047 on the same test texts, both on the
MI355X (on the R9700 it measures 0.055).

Closer to the original doesn't mean better answers. Over all 3,977 questions of QualityBench at `xhigh` there is no measurable difference between Meta's INT4 weights and either of our two sets: 3,537 right for Meta's INT4, 3,539 for
our 4-bit set of 24 December, 3,533 for our 3-bit set (paired sign test, p 0.94 and 0.83, GSM8K with the corrected grading). In GSM8K Meta's INT4 scores higher: 96.2 % against 95.2 % (4-bit) and 94.8 % (3-bit) with the corrected grading, 83.8 % against
78.0 % and 78.7 % as QualityBench grades it. With that grading both of our sets are also lower over all questions: 3,312 (4-bit, p 0.002) and 3,320 (3-bit, p 0.007) against 3,373. Meta's weights ran in stock vLLM with 16-bit activations,
ours in the plugin's reference kernels with 8-bit activations, all on an MI355X. Meta's own recipe with 8-bit activations was not measured.

How the distance was measured: both versions ran on an MI355X and were scored against the 16-bit model at the same positions, 151,952 in 127 test texts and 640,477 in 359
reasoning texts. Both text sets are ours. Some of the texts, most of them tool-call and agent texts, share passages with our calibration data; without the tool-call
and agent texts the ratio is the same. Ours ran with this plugin, with an 8-bit output matrix (the new 4-bit set: 4 bits), the 8-bit embedding and 8-bit activations, but in the plugin's reference code and not in our R9700
kernels. Meta's INT4 weights ran in vLLM without our plugin, unpacked to 16 bits, with 16-bit activations. Its model card allows that setting. The KL counts the 64 most likely tokens
of each position, which is a lower bound for both. Differences of about 0.001 between two runs of the same weights can come from rounding alone. We did not measure Meta's INT8 activations on a server, its 4-bit KV cache or its NVFP4 weights.
How well each set predicts the actual next token, against Meta's weights: the new 4-bit set is level on the 127 test texts and 0.004 nats per token behind on the reasoning texts. The 4-bit set of 24 December was 0.008 behind on the test texts and level on the reasoning texts.

We ran no safety tests on this modified model. Meta's safety and benchmark results are for the original weights and do not carry
over to these files.

## How we measured

- BetterBench 26.12.1.1, prompts not in the cache except for the start of the chat template, medians after warm-ups, 2 rounds. Chat and math run as well but do not count in the
  weighted decode.
- Several requests at once: 48 requests a round, all output tokens divided by the time. The totals are means of 2 rounds with one request and of 3 with more. `BENCHMARKS.md` lists each round.
- Prompt speed and first token: the median of 5 prompts up to 24K tokens and of 3 above that. The server's own tokenizer counts the tokens, chat template
  included, of which the first 128 come from the prefix cache.
- With thinking: `reasoning_effort` is xhigh, so most of the measured tokens are thinking text.
- In one of our earlier test runs both cards were slow for the first minutes, and we did not find the cause for certain. So we read the memory clock during every run
  behind the speed tables. A measurement with a low clock does not count. For prompts above 300,000 tokens we allow the clock to be one step lower in up to 15 % of the readings, all of them after the first 250,000 tokens, if the time is within 2 % of what the shorter prompts predict. We set these numbers after seeing four rejected measurements and before any new one.
- KV cache: the number vLLM prints when the server starts on a card that nothing else uses.
- KL: 151,952 scored positions of chat, code, mathematics, science, tool calls, long texts and several languages, the 64 most likely tokens per
  position, against the 16-bit model. The set has almost no thinking text in it; the answer tests cover that part.

## Options

Add these to `run-muse-glimmer.sh`. Anything else is refused with one line that says why. `--kv-host`, `--gpu 0,1`
and the other options you may know from Qwen4-35B-A3B are not in this version.

| Option | Default | What it does |
|---|---|---|
| `--weights 3bit\|4bit\|3bit-r1\|3bit-r2\|4bit-r1\|4bit-r2` | `3bit` | which set of weights; `3bit` is `3bit-r2` and `4bit` is `4bit-r2` ([names](#the-sets-and-their-names)) |
| `--kv fp8\|bf16` | `fp8` | format of the KV cache in the 13 full-length layers |
| `--vision` | off | read pictures too, up to 8 in a prompt; takes memory from the KV cache |
| `--picture-hosts HOST[,HOST]` | none | with `--vision`: also open web addresses of pictures on these hosts |
| `--picture-ram GIB` | what is free at the start | with `--vision`: host RAM the pictures of all requests may use together; `0` means no limit |
| `--max-model-len N` | 262144 | context limit per request; at most 1048576 with `--kv fp8` (524288 with `--vision` and with `4bit-r1`), 262144 with `--kv bf16`. [What long texts cost](#up-to-1048576-tokens) |
| `--max-num-seqs N` | 16 | requests served at once |
| `--no-prefix-cache` | prefix cache on | read every prompt in full |
| `--fix-date` | off | keep the start day's date in every prompt |
| `--metrics` | off | every reply, streamed or not, also reports its token counts, the tokens read from the prefix cache and its timings, for tools such as Llama-Swap; `/load` shows how many requests are running. A request for several answers at once (`n` above 1) gets no timings |
| `--gpu N` | 0 | the N-th R9700 by PCI address |
| `--port P`, `--listen ADDR` | 8000, 127.0.0.1 | where the API answers |
| `--api-key KEY` | none | require this key. The script passes it to Docker by name, so no process list shows it |
| `--weights-dir DIR`, `--draft-dir DIR` | none | use folders you downloaded yourself; a 4-bit folder needs `--weights 4bit` as well, and the folder decides whether the new or the earlier set starts. A folder that does not exist is refused |
| `--cache DIR` | `~/paiton-models/muse-glimmer-1.5-30b` | downloads and compile caches |
| `--offline`, `--download-only` | off | use only what is there; or download, check and stop |
| `--without PART[,PART]` | none | switch off `drafter`, `tree`, `prompt-attention`, `native-step`, `native-sampler`, `native-streaming` or `read-ahead`, to find the cause of a problem; not a measured setup |
| `--no-warm-up` | off | skip the start-up requests |
| `--dry-run` | off | print the docker command |

## Known issues

- No video and no sound: such a request gets an error (HTTP 400). Pictures need `--vision`.
- With the default `reasoning_effort`, `xhigh`, the model can use up `max_tokens` while it is still thinking, and the answer is then missing. [Numbers and what to do](#pictures).
- A prompt takes 8 pictures at most, and those of earlier turns count. A chat that has reached the limit goes on only without some of the old pictures ([why](#formats-sizes-and-tokens)).
- Cached conversations are read again after midnight UTC ([why](#the-date-in-the-prompt)).
- On an idle server a repeated request gives the same text at temperature 0, and with a seed also at other temperatures. When part of the prompt comes from the
  prefix cache, or other requests run at the same time, the rounding can differ, and the answer then often has other words.
- With the drafter on, the server checks several tokens in one step and adds the same numbers in another order. At temperature 0 most longer answers therefore
  have other words than those of a server started `--without drafter`.
- vLLM 0.33 refuses `min_p` and `logit_bias` with HTTP 400 while the drafter is on.
- With a JSON schema (`response_format`) an answer can still run on inside a string until the token limit, and the JSON is then incomplete. Give strings a `maxLength`, and treat `finish_reason` `length` as an error
  ([JSON schemas](#json-schemas)).
- A streamed answer with broken or quoted tool-call markup can still look odd, as in vLLM 0.33 itself. If the model writes a control token inside an argument, the call ends there.
- With `--vision` text comes more slowly than without it ([Memory](#memory)).

## Licence and usage policy

The original weights and the drafter are Meta's, under Apache 2.0. Meta adds a
[usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md); a copy is in our weight
repositories. Among other things the model is not meant for people under 18, and whoever runs a service with it has to tell
users about its known dangers. We changed the weights (quantisation), and we are not affiliated with or endorsed by Meta.

The Paiton plugin is licensed under Apache-2.0. The compiled Paiton libraries are proprietary, copyright Eliovp BV, and free to use with this image.

The image contains vLLM 0.33.0 (Apache 2.0) with 24 files changed by us: security fixes from newer vLLM source, and changes of our own.

## Files

| File | What it is |
|---|---|
| `run-muse-glimmer.sh` | finds the card and starts the container |
| `container_entrypoint.py` | downloads and checks the weights, starts vLLM |
| `engine-profile.json`, `choices.json` | the settings of the release, and which weight set starts without a flag |
| `BENCHMARKS.md`, `benchmarks/` | raw results of the tables above |
