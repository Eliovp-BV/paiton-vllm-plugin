# Muse-Glimmer-1.5-30B on one R9700

[meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) on one AMD Radeon AI PRO R9700
(32 GB), served by vLLM 0.33 on ROCm 10 with the Paiton plugin and our own HIP kernels. It is regular vLLM with a plugin.
There are two sets of weights in this release, one with 3 bits and one with 4 bits, and one image runs both. A drafter is on by default: Meta's own DFlash2
model for this checkpoint, quantised to 4 bits by us. It reads text, and pictures when you start it with `--vision` ([Pictures](#pictures)).

The server starts with the 3-bit set. It is faster and leaves more room for long chats. The 4-bit set (`--weights 4bit`) is closer to Meta's 16-bit model: KL
0.032 against 0.055 for the 3-bit set, where 0 would be the same model ([Accuracy](#accuracy)).

| One R9700, 300 W | 3-bit (default) | 4-bit |
|---|---|---|
| Weighted decode, 1 request (BetterBench, short prompts), with / without thinking, tok/s | 210.3 / 261.2 | 183.6 / 217.6 |
| Decode behind a prompt of 128K / 256K / 512K tokens, 1 request, tok/s | 118 / 87 / 68 | 98 / 75 / 65 |
| Total, 1 / 2 / 4 / 8 requests at once, short prompts, tok/s | 198.6 / 333.0 / 504.5 / 702.0 | 161.7 / 297.1 / 459.7 / 649.9 |
| Prompt reading, 6.1K / 24K / 64K tokens, tok/s | 3,466 / 3,287 / 2,890 | 3,473 / 3,332 / 2,931 |
| First token, 1.7K-token prompt, s | 0.50 | 0.48 |
| KV cache, tokens | 1,512,052 | 1,178,071 |
| KL to the 16-bit model (0 = the same) | 0.055 | 0.032 |
| Context per request, tokens, by default | 262,144 | 262,144 |

All numbers: one server on one R9700 (32 GB, 300 W), the image named under [Quick start](#quick-start) unless a section says otherwise. The answer tests, the KL, the memory tests without pictures, the tables of text speeds and the long prompts come from earlier builds of this image, with the same weights. The speeds at temperature 1.0 and the speed comparisons at 0.7 were measured on this image itself. The KV cache sizes with pictures were measured on this image itself, and so were the 3-bit set's memory use and first-token times with pictures. The same for the 4-bit set, and the 1,000 picture questions, were measured shortly before, with the same picture code and libraries in the build before this one. After that, the part that opens picture files was repaired and the form of drafting for prompts with pictures was changed. With this build our 112 comparison texts came out the same, token for token: 48 for each weight set, and 16 sampled ones for the 4-bit set.
[How we measured](#how-we-measured) has the method.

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
bash models/Muse-Glimmer-1.5-30B/run-muse-glimmer.sh --weights 4bit
```

The first start downloads one set of weights and the drafter, 18.2 GB for the 3-bit set or 21.1 GB for the 4-bit set, into
`~/paiton-models/muse-glimmer-1.5-30b` and checks every file against its checksum. The other set is downloaded only when you start it. The first start after the
download also compiles the model's graphs and takes about 3 minutes on our test machine, with either set. Later starts reuse the
files and the graphs and take about 90 s. A new image version, the other set, `--vision` and another `--kv` format each compile once more, which takes about 3 minutes. An update downloads no weights again. The server is ready when it prints
`Paiton Muse-Glimmer-1.5-30B: ready on port 8000`. With `--port`, that line still says 8000, the port inside the container. The server answers on this machine only
(127.0.0.1); for other machines add `--listen 0.0.0.0 --api-key KEY`.

To update, stop the server with Ctrl-C, run `git pull` and start it again. From the version of 24 December this downloads about 3 MB and no weights.

Image: `ghcr.io/eliovp/paiton-vllm-plugin:muse-glimmer-1.5-30b-rocm10-vllm033-20261225-r1.1` (`sha256:863723cc0c4d5024912ef399b1dd460117c11af24c9c54a09b1147f9e9ea82db`). Weights:
[3-bit](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-W3A8-Paiton-RDNA4), [4-bit](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-W4A8-Paiton-RDNA4), [drafter](https://huggingface.co/EliovpAI/Muse-Glimmer-1.5-30B-DFlash2-W4A8-Paiton-RDNA4).

## Requirements

- One AMD Radeon AI PRO R9700 (32 GB). The launcher finds it by its PCI id and refuses other cards. The sizes in this guide are
  for a card that no other program uses. If your desktop runs on the same card, read [the section below](#if-your-desktop-runs-on-this-card).
- Linux with Docker and the amdgpu driver (tested with Linux 6.17 and amdgpu 7.1.3).
- Host RAM: the server uses about 4 GiB while it runs, with either set. With `--vision` have 16 GiB free ([Memory](#memory)).
- Disk: 18.2 GB for the 3-bit set and the drafter, or 21.1 GB for the 4-bit set and the drafter (3.8 GB of either are the picture part, which only
  `--vision` uses). The image takes about 53.5 GB, the compile cache 0.15 GB for each set.

### If your desktop runs on this card

Open the programs that need card memory before you start the server. It looks at the free memory once, at the start, takes most of it and leaves about 0.6 GiB. If the desktop needs more later, stop the server, open those programs
and start it again: it then takes less, and its KV cache is smaller. If your computer has a second graphics output, such as the processor's own, connect the monitor there.

We measured this with a test program that held card memory while the server started and worked:

| Taken by other programs | 3-bit: KV cache, least card memory left | 4-bit: KV cache, least card memory left |
|---|---|---|
| 1.5 GB | about 1,511,000 tokens, at least 0.6 GiB | about 1,177,000 tokens, at least 0.6 GiB |
| 3 GB | about 1,357,000 tokens, at least 0.6 GiB | about 1,023,000 tokens, at least 0.6 GiB |
| 12.2 GB | does not start | does not start |

With `--vision` and 1.5 GB taken by another program the KV cache was as large as on an empty card, and at least 0.7 GiB of card memory stayed free with the 3-bit set and 1.5 GiB with the 4-bit set.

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

Which version to use: this one replaces the version of 24 December. Without `--vision` our tests found no difference between the two: the 112 comparison texts are the same, token for token, an engine step takes as long, and the KV cache has the same size. In a direct comparison at temperature 0.7 with the same prompts and seeds, the two versions wrote the same texts with each set, and their speeds with 1 and 8 requests were less than 0.1 % apart. With the 3-bit set the first token of prompts of 6.1K and 47K tokens came within 0.2 % of the same time; for the 4-bit set we have no valid comparison of long prompts yet. With `--vision` the KV cache is smaller ([Memory](#memory)), and text requests stay as fast while no request with a picture is running.

A prompt with a picture is slower in both parts. Reading: a picture of 1792 x 1792 took 2.66 s to the first token with the 3-bit set and 2.36 s with the 4-bit set, a text of about the same length 1.21 s and 1.20 s. Answering: a prompt with pictures gets a simpler form of drafting. With the 4-bit set and 8 requests at once we measured about 465 tok/s in total for a question about a picture, and about 597 tok/s for the same question with the picture described in one sentence. One request alone, with a picture and long thinking, ran at 103 to 110 tok/s with the 3-bit set and at 91 to 93 tok/s with the 4-bit set (six replies each).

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

| Picture | Tokens | First token, 3-bit, s | First token, 4-bit, s |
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
| KV cache with `--vision`, tokens | 932,282 | 595,295 |
| KV cache without it, tokens | 1,512,052 | 1,178,071 |

The context per request stays 262,144 tokens. The server needs at least 25 GiB of free card memory to start with `--vision`, 4 GiB more than without. Host RAM: about 4 to 4.5 GiB on a fresh server, about 6 to 9 GiB after many pictures, and up to
15.7 GiB in our hardest test, where 16 requests with 8 of the largest pictures each came in at once, beside 4 text requests. The launcher warns when less than 16 GiB is free.

Text requests get the same answers on a server with `--vision` as on one without (48 of 48 test texts with each set, token for token, asked one at a time). They are as fast, too, with 1 and 8 requests, at temperature 0 and at 0.7 (difference below 0.1 % with both sets), and the first token of prompts of 6.1K and 47K tokens comes within 0.2 % of the same time, while no
request with a picture is running. With the 3-bit set we measured the speeds at temperature 0 before that set got vLLM's picture code; a text step uses no picture code.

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

We asked 1,000 questions about pictures (600 from TextVQA and 400 from ChartQA), one run each at temperature 0 with `reasoning_effort` low:

| 1,000 picture questions, right answers | 16-bit model | 3-bit | 4-bit |
|---|---|---|---|
| This server, on the R9700 | does not fit on this card | 779 | 780 |
| The weights in reference kernels, on an MI355X | 777 | 768 | 784 |

The 3-bit set reads pictures with vLLM's own code. In our test of 1,000 picture questions it had 779 right that way and 766 with our code (p 0.029), so we use vLLM's there. The 4-bit set reads them with our code: 780 right, 782 with vLLM's.
In the second row all three ran with vLLM's code and without a drafter. Further runs there gave 774 and 781 for the 16-bit model, 761 for the 3-bit set and 779 for the 4-bit set. The 779 of the 3-bit set on the R9700 is the highest of its three runs with vLLM's picture code (779, 768 and 761), so please don't read it as better than the 16-bit model.
When we asked the questions on the R9700, answers to prompts with pictures were still drafted in the same way as text answers.

On the MI355X the 3-bit set was behind the 16-bit model on these 1,000 questions in every run, by 0.6 to 2.0 points. With 1,000 questions a difference of a point is hard to tell from chance.

So we asked 3,000 other questions from the same two sources (2,298 from TextVQA and 702 from ChartQA), one run each on the MI355X, with vLLM's picture code and without a drafter:

| 3,000 other picture questions, right answers | 16-bit model | 3-bit | 4-bit |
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

The text speeds were measured on the build before this image, muse-glimmer-1.5-30b-rocm10-vllm033-20261224-r1, with the same weights. The speeds at temperature 1.0, below the tables, were measured on this image itself.

### Decode, one request, by prompt category

Tokens per second. "Thinking" and "no thinking" are explained below the tables.

| BetterBench category | 3-bit, thinking | 3-bit, no thinking | 4-bit, thinking | 4-bit, no thinking |
|---|---|---|---|---|
| code | 192.8 | 314.0 | 163.9 | 254.9 |
| reasoning | 176.0 | 144.8 | 147.0 | 128.9 |
| prose | 153.0 | 104.6 | 133.1 | 87.9 |
| json | 252.7 | 350.0 | 222.2 | 257.4 |
| file_edit | 265.4 | 317.5 | 245.9 | 297.7 |
| summarization | 298.9 | 380.7 | 271.5 | 337.5 |
| chat (no weight) | 246.8 | 162.0 | 208.3 | 121.2 |
| math (no weight) | 264.9 | 324.3 | 188.6 | 263.8 |
| **weighted decode** | **210.3** | **261.2** | **183.6** | **217.6** |
| 95 % range of the weighted decode | 197 to 232 | 228 to 278 | 173 to 196 | 194 to 227 |

These speeds hold for short prompts: BetterBench's have about 180 to 320 tokens. The speeds behind long prompts:

| Prompt, one request | 3-bit, tok/s | 4-bit, tok/s |
|---|---|---|
| 128K tokens | 118 | 98 |
| 256K tokens | 87 | 75 |
| 512K tokens | 68 | 65 |

These runs used the build before this image, the low thinking level and other questions than BetterBench ([Long prompts](#long-prompts)), so the two tables are no exact comparison.

Behind long prompts the model writes more slowly, because each step takes longer. How many tokens a step gives depends on the task as well: the drafter sees the last 2,048 tokens only,
so where an answer repeats text from further back, fewer of its drafts are accepted.

Weighted decode is 30 % code, 20 % reasoning, 15 % prose, 15 % json, 10 % file_edit and 10 % summarization, each the median of its replies. Temperature 0.7,
top-p 0.95, top-k 20, which is BetterBench's default. The range is wide because each category has only 20 replies.
"No thinking" means that the benchmark opens the answer itself at the end of the prompt, so the model writes no thinking text.

The drafter guesses best when the next words are predictable. At this model's own default, temperature 1.0, a step gave
4 to 8 % fewer tokens than at 0.7 in our tests of the drafter with the 16-bit model. With this image, at the default settings (temperature 1.0, top-p 0.95, top-k 64), the weighted decode with thinking was 196.0 tok/s with the 3-bit set and 169.6 with the 4-bit set, against 210.5 and 185.5 at 0.7 / 0.95 / 20 in the same run. With 8 requests at once the total was 668 and 596 tok/s ([tables](BENCHMARKS.md#speeds-at-metas-recommended-sampling)).

### Several requests at once

| Requests | 3-bit, total tok/s | 4-bit, total tok/s | Drafts per request and step |
|---|---|---|---|
| 1 | 198.6 | 161.7 | 15 |
| 2 | 333.0 | 297.1 | 15 |
| 4 | 504.5 | 459.7 | 15 |
| 8 | 702.0 | 649.9 | 7 |

With thinking, and with short prompts as above. The server lowers the number of drafts as more requests run, so that one step stays short.

### Prompt reading

One request, nothing in the prefix cache.

| Prompt tokens | 3-bit, prompt tok/s | 3-bit, first token, s | 4-bit, prompt tok/s | 4-bit, first token, s |
|---|---|---|---|---|
| 1.7K | 3,382 | 0.50 | 3,432 | 0.48 |
| 6.1K | 3,466 | 1.76 | 3,473 | 1.74 |
| 12K | 3,432 | 3.46 | 3,472 | 3.45 |
| 24K | 3,287 | 7.27 | 3,332 | 7.15 |
| 47K | 3,046 | 15.37 | 3,091 | 15.13 |
| 64K | 2,890 | 22.10 | 2,931 | 21.83 |

### Long prompts

One request at a time. "From the cache" is the next turn of the same conversation: a short new question behind the same text.
The long prompts were measured on the build before this image, with the same weights. Times are medians of 3 readings at 128K and 2 at 256K. At 512K the first token is the median of 3 readings with the 3-bit set and 2 with the 4-bit set; the times from the cache and the decode speeds are medians of 4. All with `reasoning_effort` low; the first tokens and the hidden facts at temperature 0, the decode speeds at temperature 0.7, top-p 0.95 and top-k 20.

| Prompt tokens, set | First token, s | First token from the cache, s | Hidden facts found |
|---|---|---|---|
| 128K, 3-bit | 52.3 | 0.51 | 6 of 6 |
| 128K, 4-bit | 52.2 | 0.50 | 6 of 6 |
| 256K, 3-bit | 139 | 1.06 | 4 of 4 |
| 256K, 4-bit | 139 | 1.03 | 4 of 4 |
| 512K, 3-bit | 415 | 2.02 | 4 of 4 |
| 512K, 4-bit | 417 | 2.01 | 4 of 4 |

The decode speed behind these prompts stands under [Decode, one request](#decode-one-request-by-prompt-category). The 512K row needs `--max-model-len 524288`; the
other two run with the default. In the second half of a 512K prompt both of our cards ran their memory one step slower at times. The first-token times are within 1 % of what the shorter prompts predict.

## Context and KV cache

Of the model's 52 layers, 39 look at the last 2,048 tokens only and 13 look at the whole prompt. Only the 13 need more
memory as a prompt grows.

| | KV cache, tokens: 3-bit | KV cache, tokens: 4-bit | Context per request: default, maximum |
|---|---|---|---|
| `--kv fp8` (default) | 1,512,052 | 1,178,071 | 262,144, 524,288 |
| `--kv bf16` | about 811,000 | about 632,000 | 262,144, 262,144 |

With `--kv fp8` the 13 full-length layers store 8-bit values; the other 39 stay at 16 bits.

Prefix caching is on: the next turn of a conversation reuses the whole previous prompt, with the reasoning sent back or not, so the server reads only
the new text. When all conversations together need more than the cache holds, one of them is read again in full. `--no-prefix-cache` turns it off.

## Accuracy

Both sets are lossy, in the places below. Everything else runs at the precision of Meta's 16-bit checkpoint.

| What | 3-bit set | 4-bit set | Switch |
|---|---|---|---|
| Weights of the 52 layers | 3 bits; two of the eight matrices of a layer (`o_proj`, `down_proj`) partly or all 4 bits | 4 bits | none |
| Activations in their matrix products | 8 bits | 8 bits | none |
| Output matrix | 5 bits | 8 bits | none |
| Token embedding | 8 bits | 8 bits | none |
| KV cache in the 13 full-length layers | 8 bits | 8 bits | `--kv bf16` turns it off |
| Picture part | 16 bits | 16 bits | |

All of it together, against the 16-bit model:

| | 3-bit | 4-bit |
|---|---|---|
| KL on 127 test texts, lower is closer | 0.055 | 0.032 |
| KL on 359 reasoning texts | 0.034 | 0.024 |
| The same most likely token | 91.6 % | 94.0 % |

The drafter is not in this table. It proposes tokens, and the model accepts or replaces each one. The tests below ran with it on.

| Test | 16-bit model | 3-bit | 4-bit |
|---|---|---|---|
| GSM8K, 1,319 questions, 2 runs each | 97.0 % | 97.1 % | 97.0 % |
| HumanEval, 164 tasks, 2 runs each | 99.1 % | 97.9 % | 98.8 % |
| Facts found in prompts of 115K to 119K tokens, 40 facts in 25 prompts | 40 | 40 | 40 |

Counted in answers, against the 16-bit model: in GSM8K the 3-bit set lost 8 and won 9 of 2,638, the 4-bit set lost 10 and won 10. In HumanEval the 3-bit set lost 4 of 328 and won none, the 4-bit set lost 3 and won 2.
That is a narrow pass for the 3-bit set in HumanEval: our pass mark allows a net loss of 4 answers there, and chance alone could explain the difference (p 0.125).

All three ran the same questions with the same seeds and sampling: temperature 1.0, top-p 0.95 and top-k 20, with thinking at `xhigh`, the default. The server's own
default is top-k 64. The 16-bit model does not fit on this card; it ran in vLLM without our plugin on an AMD Instinct MI355X. The pass marks were written down
before the run.

### QualityBench

QualityBench 0.5.0 has seven scored tests. We ran it on Meta's 16-bit model and on both of our sets, all on an AMD Instinct MI355X, with a 16-bit KV
cache and no drafter. Our sets ran with 8-bit activations in the plugin's reference kernels. So these tables measure the weights together with the 8-bit activations; our R9700 kernels were not part of it.
Each table is one run at temperature 0 with the same questions for all three.

With `reasoning_effort` at `low` neither set differs from the 16-bit model by more than chance. At `xhigh`, the default, there is a small loss: over all 3,977 questions the 3-bit set is 0.7 points lower (sign test, p 0.044)
and the 4-bit set 0.6 points (p 0.081). With GSM8K as QualityBench grades it, that is 1.2 points (p 0.018) and 1.4 points (p 0.003). The weakest results are LiveCodeBench for the 3-bit set, 79.4 against 83.4 %, and MMLU-Pro for both sets, 81.8 against 83.8 %.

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

Our 4-bit weights stay closer to Meta's full-precision model than Meta's own INT4 weights do: about two thirds of the distance on our test texts, about
three quarters on reasoning texts. Distance here is KL divergence, lower is closer: 0.0315 against 0.0473, and 0.0237 against 0.0315, measured on the same machine;
on the R9700 ours measures 0.032. Our 4-bit language model is larger, 15.7 against 14.4 GB; the whole download without a drafter is 19.5 against 16.0 GB.

This is about the 4-bit set only. The 3-bit set is further from the 16-bit model than Meta's INT4 weights: 0.056 against 0.047 on the same test texts, both on the
MI355X (on the R9700 the 3-bit set measures 0.055).

Closer to the original doesn't mean better answers. Over all 3,977 questions of QualityBench at `xhigh` there is no measurable difference between Meta's INT4 weights and either of our two sets: 3,537 right for Meta's INT4, 3,539 for
our 4-bit set, 3,533 for our 3-bit set (paired sign test, p 0.94 and 0.83, GSM8K with the corrected grading). In GSM8K Meta's INT4 scores higher: 96.2 % against 95.2 % (4-bit) and 94.8 % (3-bit) with the corrected grading, 83.8 % against
78.0 % and 78.7 % as QualityBench grades it. With that grading both of our sets are also lower over all questions: 3,312 (4-bit, p 0.002) and 3,320 (3-bit, p 0.007) against 3,373. Meta's weights ran in stock vLLM with 16-bit activations,
ours in the plugin's reference kernels with 8-bit activations, all on an MI355X. Meta's own recipe with 8-bit activations was not measured.

How the distance was measured: both versions ran on an MI355X and were scored against the 16-bit model at the same positions, 151,952 in 127 test texts and 640,477 in 359
reasoning texts. Both text sets are ours. Some of the texts, most of them tool-call and agent texts, share passages with our calibration data; without the tool-call
and agent texts the ratio is the same. Ours ran with this plugin, with the 8-bit output matrix, the 8-bit embedding and the 8-bit activations of this release, but in the plugin's reference code and not in our R9700
kernels. Meta's INT4 weights ran in vLLM without our plugin, unpacked to 16 bits, with 16-bit activations. Its model card allows that setting. The KL counts the 64 most likely tokens
of each position, which is a lower bound for both. Differences of about 0.001 between two runs of the same weights can come from rounding alone. We did not measure Meta's INT8 activations on a server, its 4-bit KV cache or its NVFP4 weights.
On the 127 test texts Meta's weights predict the actual next token slightly better than
ours (0.008 nats per token); on the reasoning texts there is no difference.

We ran no safety tests on this modified model. Meta's safety and benchmark results are for the original weights and do not carry
over to these files.

## How we measured

- BetterBench 26.12.1.1, prompts not in the cache, medians after warm-ups, 2 rounds. Chat and math run as well but do not count in the
  weighted decode.
- Several requests at once: 48 requests a round, all output tokens divided by the time. The totals are means of 2 or 3 rounds; 4-bit with 1 request and 4-bit with 2 requests are one round each. `BENCHMARKS.md` lists each round.
- Prompt speed and first token: the median of 5 prompts up to 24K tokens and of 3 above that. The server's own tokenizer counts the tokens, chat template
  included.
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
| `--weights 3bit\|4bit` | `3bit` | which set of weights |
| `--kv fp8\|bf16` | `fp8` | format of the KV cache in the 13 full-length layers |
| `--vision` | off | read pictures too, up to 8 in a prompt; takes memory from the KV cache |
| `--picture-hosts HOST[,HOST]` | none | with `--vision`: also open web addresses of pictures on these hosts |
| `--max-model-len N` | 262144 | context limit per request; at most 524288 with `--kv fp8`, 262144 with `--kv bf16` |
| `--max-num-seqs N` | 16 | requests served at once |
| `--no-prefix-cache` | prefix cache on | read every prompt in full |
| `--fix-date` | off | keep the start day's date in every prompt |
| `--metrics` | off | every reply, streamed or not, also reports its token counts, the tokens read from the prefix cache and its timings, for tools such as Llama-Swap; `/load` shows how many requests are running. A request for several answers at once (`n` above 1) gets no timings |
| `--gpu N` | 0 | the N-th R9700 by PCI address |
| `--port P`, `--listen ADDR` | 8000, 127.0.0.1 | where the API answers |
| `--api-key KEY` | none | require this key; it is passed on as an environment variable, so no process list shows it |
| `--weights-dir DIR`, `--draft-dir DIR` | none | use folders you downloaded yourself; the 4-bit folder needs `--weights 4bit` as well |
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
- A streamed answer with broken or quoted tool-call markup can still look odd, as in vLLM 0.33 itself.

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
