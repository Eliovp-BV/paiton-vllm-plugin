# Inkling 2 Mini on a single R9700

Inkling 2 Mini is Thinking Machines' model for chat, coding, tool calls and image input. This guide serves it with
vLLM and the Paiton plugin on a Radeon AI PRO R9700 (32 GB), in three versions, and the first two can also read
prompts in 8 bits:

| Version | Start | Tokens per request | Output | One request at temperature 1.0: generation / prompt speed, tok/s |
| --- | --- | ---: | --- | --- |
| Default | `serve-docker.sh` | 1,048,576 | the model's own | 97 to 106 / 4,366 to 6,208 |
| Fast | `serve-docker.sh --fast` | 855,104 | the model's own, as with the default | prompts 5 to 6 % faster than the default at 16K to 64K tokens |
| Super fast | `serve-docker.sh --w3` | 1,048,576 | close to the default, not the same | 153 to 180 / 4,081 to 5,715 |
| Default, 8-bit prompts | `serve-docker.sh --fp8-prefill` | 957,248 | close to the default, not the same | prompts 33 to 38 % faster than the default at 16K to 64K tokens |
| Fast, 8-bit prompts | `serve-docker.sh --fast --fp8-prefill` | 762,496 | close to the default, not the same | 92 to 103 / 5,891 to 9,206 |

Which one to start:

| Your work | Start | What to expect |
| --- | --- | --- |
| Long prompts: documents, code bases, agents that send large contexts | `--fast --fp8-prefill` | the fastest prompt reading, 5,891 to 9,206 tok/s; 762,496 tokens per request |
| Interactive chat and coding, where reply speed matters most | `--w3` | the fastest replies, 153 to 180 tok/s; prompts read at 4,081 to 5,715 tok/s |
| Answers that must match the model's own output (evaluations, comparisons) | default, or `--fast` | exact; `--fast` reads 16K- to 64K-token prompts 5 to 6 % faster and holds 855,104 tokens per request |
| The longest context | default or `--w3` | 1,048,576 tokens per request |
| Coding agents with long contexts, where reply speed matters more than prompt reading | `--fast --fp8-prefill --int8-attention` | 928,640 tokens per request; replies about 5 % faster and prompts 10 to 12 % slower than `--fast --fp8-prefill` |
| A 16 GB card | default | one request at a time, 65,536 tokens per request; see [16 GB cards](#16-gb-cards) |

`--fp8-prefill`, `--int8-attention` and `--w3` give output close to the default, not the same. `--fast`, `--fp8-prefill` and `--w3` need a
32 GB card.

The speeds are the ranges over LocalMaxxing's one-request matrix (its prose prompt; generation with no context up to
128K tokens of it, prompt speed for 8K- to 128K-token prompts);
the tables are in [Fast mode](#fast-mode) and [Super fast](#super-fast-3-bit-image). Super fast was measured on
v1.2.0; its v1.3.0, v1.4.0 and v1.4.1 images give the same greedy tokens. Default and fast run on the image
`inkling-2-mini-rdna4-v1.4.1` and use the publisher's weights unchanged. Super fast is a second image,
`inkling-2-mini-w3-rdna4-v1.4.1`, with 3-bit copies of the expert weights that we made from the publisher's
checkpoint, 8-bit attention projections and a relaxed draft check; [Super fast](#super-fast-3-bit-image) says what
each of these costs.

v1.3.0 changes the default on 32 GB cards: prompts are read in steps of 2,048 tokens instead of 512, the number of
drafted tokens follows each request's acceptance so far, and replies that copy from the prompt get drafts looked up
in the prompt. The full 1,048,576-token context still fits, and the output is the model's own. A table below that
was measured on an earlier version says so; the v1.3.0 runs against v1.2.0 are in the
[benchmarks](BENCHMARKS.md#v130-against-v120-on-a-32-gb-card).

v1.4.0 keeps the 32 GB numbers of v1.3.0: its native libraries are the same files, and a mirrored bench gave the same
prompt speed and BetterBench results within 0.3 % ([benchmarks](BENCHMARKS.md#v140-against-v130)). On 16 GB cards
it reads prompts in steps of 1,280 tokens, and the first token after a 32K-token prompt comes after 13.2 s instead of
24.2 s. The prompt cache in system memory now restores prompts with the default drafter on, a large image is scaled
down instead of refused, and each turn of a 1.24M-token conversation spends about 2.5 s less in the API process before the
first reply token ([What it runs](#what-it-runs)).

v1.4.1 fixes the SSD prompt cache (`--extend-cache disk`): it now restores prompts with the default drafter on, on
32 GB and 16 GB cards ([Prompt cache in RAM or on an SSD](#prompt-cache-in-ram-or-on-an-ssd-opt-in)). The native
libraries are the same files as in v1.4.0 and the default tokens are unchanged.

The default image also runs on 16 GB RDNA4 cards (Radeon RX 9070 XT and RX 9070), with part of the experts in
system memory, one request at a time and 65,536 tokens per request; see [16 GB cards](#16-gb-cards).

With the defaults one request can hold **1,048,576 tokens**, the model's full context length. With 1,024-token
prompts and 512-token replies (`vllm bench serve`), one request generates at **161.3 tok/s**
with greedy decoding and at **144.7 tok/s** at the model's default temperature of 1.0 (the model's
own sampling settings: no top-p or top-k); four requests at once reach 299.8 and
309.5 tok/s in total. After a 522,196-token prompt one request still generates at 126 tok/s (v1.0.0). All
numbers are from November 2026 at a 300 W power cap; the tables are in [Context and speed](#context-and-speed) and the
[benchmarks](BENCHMARKS.md). vLLM has no path for this model on this card, so the comparison in the benchmarks is with
Paiton's own first complete build, which ran at 25 to 26 tok/s for one request and 67 to 72 for four on our real-text
set (greedy), where the v1.2.0 default gives 143 and 241.

Start it:

```bash
git clone --depth 1 https://github.com/Eliovp-BV/paiton-vllm-plugin.git
cd paiton-vllm-plugin
./models/Inkling-2-Mini/serve-docker.sh            # default
./models/Inkling-2-Mini/serve-docker.sh --fast     # fast
./models/Inkling-2-Mini/serve-docker.sh --w3       # super fast: the 3-bit image
./models/Inkling-2-Mini/serve-docker.sh --fp8-prefill   # 8-bit prompt steps, not exact
./models/Inkling-2-Mini/serve-docker.sh --fast --fp8-prefill   # long prompts: fastest prompt reading, not exact
```

The first start downloads the pinned weights (20.2 GB) and the drafter (1.0 GB); super fast also downloads its 3-bit
expert files (9.6 GB). The OpenAI-compatible API is on port 8042, model name `inkling-2-mini`.

[Context and speed](#context-and-speed) · [Fast mode](#fast-mode) · [8-bit prompt steps](#8-bit-prompt-steps---fp8-prefill) ·
[Super fast](#super-fast-3-bit-image) · [16 GB cards](#16-gb-cards) · [Run](#run) · [Options](#options) ·
[Prompt cache in RAM or on an SSD](#prompt-cache-in-ram-or-on-an-ssd-opt-in) · [Reasoning effort](#reasoning-effort) ·
[Images](#images) ·
[What it does not do yet](#what-it-does-not-do-yet) · [Weights](#model-weights-and-existing-downloads)

## Context and speed

Measured on an R9700 at a 300 W power cap, with the launcher's defaults unless a row says otherwise: the 4-bit cache and speculative
decoding with the default drafter. "Real text" is our set of 11 chat, code and tool requests (64 to 160 new tokens
each, prompt time included); a real-text cell gives one request / four at once. Real-text speeds are the mean of two
runs in mirrored order (old, new, new, old); the long-prompt cells are one run each.

### Context per cache format

`--kv-cache` sets the format of the cache of the model's eight full-attention passes. Greedy. Each long-prompt cell
gives the first token, the facts found out of ten hidden in the text, and the generation speed after the prompt:

| `--kv-cache` | Tokens per request | Real text, tok/s | 260,049-token prompt | 522,196-token prompt | 1,038,311-token prompt |
| --- | ---: | --- | --- | --- | --- |
| `kv4` (default) | 1,048,576 | 142.7 / 240.9 | 102 s, 9 of 10 without an answer, 194 tok/s | 295 s, 10 of 10, 126 tok/s | 876 s, 8 of 10 without an answer or 10 of 10 (two texts), 104 tok/s |
| `fp8` | 558,496 | 140.4 / 237.6 | 109 s, 9 of 10, 158 tok/s | 305 s, 10 of 10, 121 tok/s | does not fit |
| `bf16` | 279,248 | 146.6 / 243.7 | 109 s, 10 of 10, 120 tok/s | does not fit | does not fit |

The 260,049-token `kv4` cell is a v1.2.0 run, on a 260,062-token text with other random facts:
greedy, the reasoning named 9 of the 10 facts and then repeated a line until the 4,000-token cap; at temperature
1.0 the reasoning also named 9 of 10 and the cap came before the answer (prompt 2,542 tok/s). v1.0.0 found all ten on a
different text. The 1,038,311-token `kv4` cell is a v1.2.0 run, on a text with other random facts: greedy, the reasoning named
8 of the 10 facts, then repeated a list until the 4,000-token cap, so no answer came. At temperature 1.0 the reply
gave 9 of 10 (875 s, 117 tok/s). v1.0.0 gives the same greedy output on this text: the same loop, 8 of 10 in the reasoning. On a second text with new random facts,
greedy gave all ten in the reply (1,190 tok/s); at temperature 1.0 its reasoning named all ten, but the 4,000-token
cap came before the answer.

- Quality against a bf16 reference in our study: `kv4` about 0.005 KL, `fp8` no change (details under [Run](#run)).
- The fp8 miss at 260,049 tokens: the reply used its whole 4,000-token budget on reasoning and never started the
  answer; the reasoning names 9 of the 10 facts.
- On the real-text set bf16 is a little faster than the 4-bit cache (3 % for one request) and fp8 a little slower
  (2 %).
  At 260,049 tokens the three read the prompt at about the same speed: 2,436 tok/s for the 4-bit cache, 2,397 for
  fp8 and 2,380 for bf16.
- The generation speeds in the long-prompt cells depend on each reply (the fp8 cell at 260,049 tokens is 4,000
  tokens of reasoning), so they do not rank the formats.
- The numbers in this section come from v1.0.0 and the build before it. v1.2.0 has the same model libraries except
  the expert library, whose prompt kernels are faster and give the same bits; the LocalMaxxing table under
  [Fast mode](#fast-mode) is from v1.2.0. A v1.2.0 run of the 1,024-token `vllm bench serve` cells with the drafter
  on came within 1 % of v1.0.0's (151.8 / 129.8 tok/s with one request, 287.7 / 296.2 with four).
  v1.3.0 reads prompts in 2,048-token steps on 32 GB cards and sets the drafts per request; its runs against
  v1.2.0 are in the [benchmarks](BENCHMARKS.md#v130-against-v120-on-a-32-gb-card).

### Speed with `vllm bench serve`

vLLM's own benchmark client from the image: 1,024-token prompts, 512 new tokens each, no prefix-cache hits; four
fresh servers in the order `--no-drafter`, default, default, `--no-drafter`. Total output tok/s, the mean of the two
runs of each setting (they agree within 1 %):

| Requests at once | Greedy, default | Greedy, `--no-drafter` | Temperature 1.0, default | Temperature 1.0, `--no-drafter` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 151.3 | 68.8 | 129.4 | 68.9 |
| 2 | 200.9 | 112.1 | 200.5 | 112.2 |
| 4 | 284.9 | 170.7 | 295.2 | 169.5 |

With one request the first token comes after 0.32 s (median), and each further token after 6.0 ms greedy and 7.2 ms
at temperature 1.0.

### Speed by prompt length

Default settings, greedy, one request, the prompt not in the prefix cache, one run per length. Up to 218,915 tokens
the reply is 320 tokens; the three longest rows are the fact checks above:

| Prompt tokens | First token | Prompt speed | Generation | Generation, `--no-drafter` |
| ---: | ---: | ---: | ---: | ---: |
| 4,285 | 1.1 s | 3,824 tok/s | 120.7 tok/s | 69.0 tok/s |
| 17,225 | 4.4 s | 3,921 tok/s | 110.8 tok/s | 68.0 tok/s |
| 71,411 | 20.3 s | 3,524 tok/s | 130.3 tok/s | 64.7 tok/s |
| 143,840 | 46.9 s | 3,068 tok/s | 106.6 tok/s | 61.2 tok/s |
| 218,915 | 80.6 s | 2,718 tok/s | 117.1 tok/s | 57.8 tok/s |
| 260,049 | 106.7 s | 2,436 tok/s | 136.1 tok/s | not run |
| 522,196 | 294.7 s | 1,772 tok/s | 125.6 tok/s | not run |
| 1,038,311 | 884.7 s | 1,174 tok/s | 122.3 tok/s | not run |

Up to 218,915 tokens, first token and prompt speed are from the run without the drafter; with it they are within
2 %, and the reply is the same text with and without the drafter. Each length has its own reply, so the generation
speed does not fall steadily with the length. Four requests of 247,027 prompt tokens each at once (988,108 tokens in
the cache together) all finish; the card's memory peaks at 29.89 of 31.86 GiB.

### Speed by drafter setting and temperature, real text

Real text (11 requests), tok/s for one request / four at once, mirrored:

| Setting | Greedy | Temperature 1.0 |
| --- | --- | --- |
| Default | 142.7 / 240.9 | 137.8 / 231.5 |
| `--drafter dspark` | 109.4 / 181.7 | 98.8 / 171.6 |
| `--no-drafter` | 66.6 / 138.6 | 66.6 / 136.7 |
| `--kv-cache fp8` | 140.4 / 237.6 | not run |
| `--kv-cache bf16` | 146.6 / 243.7 | not run |

With greedy decoding the token ids are the same with each drafter and without one, alone and four at once.

## Fast mode

`--fast` is opt-in and for 32 GB cards. It gives up part of the context for speed and leaves the output as it is:

```bash
./models/Inkling-2-Mini/serve-docker.sh --fast
```

It sets two values:

| Variable | Default | `--fast` | What it does |
| --- | --- | --- | --- |
| `PAITON_INK2_PREFILL_CHUNK` | 2048 | 4096 | prompt tokens per step |
| `PAITON_INK2_DRAFTS_1` | 5 | 4 | drafted tokens checked per step while one request runs, with the draft policy off |

Each one is an environment variable of its own, so in your own `docker run` you can set one alone or override one
with `-e NAME=value` (`serve-docker.sh` does not pass these variables on). The server prints one `fast_profile` line
with the values it uses. With the draft policy on (the default, `PAITON_INK2_DRAFT_POLICY=1`) the policy sets the
number of drafts, so `--fast` changes only the prompt steps.

Prompts of 16K to 64K tokens are read 5 to 6 % faster than with the default (a mirrored run on a development build
of v1.3.0, one request; there is no LocalMaxxing matrix for `--fast` alone). What it costs is context: 855,104
tokens per request instead of 1,048,576. Prompt steps of 4,096 tokens
need more card memory while they run; the launcher reserves that memory before vLLM sizes the cache, so less is left
for the cache.

What stays the same:

- The weights, the arithmetic and the draft check are those of the default. Greedy replies to prompts of up to 2,048
  tokens are the same tokens as with the defaults, since both read such a prompt in one step (on v1.2.0, with 512-
  and 2,048-token steps, we checked this on our 11 check requests, alone and four at once).
- Sampled replies follow the model's distribution: our distribution test (5-token replies, 2,500 seeds per prompt,
  against serving without a drafter) 0 of 12 cells differ.
- A prompt longer than 2,048 tokens is read in larger pieces, which changes the order of some sums in attention, so a
  greedy reply can part from the default's after some tokens, as after a prefix-cache hit (see
  [What it does not do yet](#what-it-does-not-do-yet)): in our v1.2.0 check (512- against 2,048-token steps) of 10 prompts from 2,063 to 32,783 tokens, 256 greedy
  tokens each, none parted; in the development build's run above (2,048- against 4,096-token steps) 10 of 10 replies
  were the same tokens. Both are valid outputs of
  the model.

LocalMaxxing's inference matrix (lmx 0.1.66: its prose prompt at temperature 1.0, 30 s per cell, one request), fresh
servers on one card, 29 November: v1.2.0 and v1.3.0 in mirrored order (old, new, new, old), then the 8-bit arms, two
runs each; the table gives the means. The super fast column is a v1.2.0 run of 26 November. Prompt speed for the
prefill cells and generation speed for the decode cells, tok/s:

| Cell | v1.2.0 | Default | `--fast --fp8-prefill` | Super fast (v1.2.0) |
| --- | ---: | ---: | ---: | ---: |
| Prefill 8K | 3,924 | 6,208 | 9,206 | 5,715 |
| Prefill 16K | 3,548 | 5,324 | 7,982 | 5,320 |
| Prefill 32K | 3,737 | 5,776 | 7,943 | 5,294 |
| Prefill 64K | 3,474 | 5,066 | 7,252 | 4,697 |
| Prefill 128K | 3,086 | 4,366 | 5,891 | 4,081 |
| Decode no context | 93.8 | 100.0 | 99.8 | 179.7 |
| Decode 4K | 102.3 | 98.8 | 99.0 | 165.6 |
| Decode 16K | 102.5 | 103.6 | 102.8 | 170.5 |
| Decode 32K | 95.9 | 105.8 | 96.0 | 161.3 |
| Decode 64K | 103.5 | 97.4 | 99.4 | 157.8 |
| Decode 128K | 97.3 | 97.9 | 91.8 | 152.8 |

- A single decode cell can move by about 10 % between two clean runs, because the number of accepted drafts varies;
  the prompt cells move far less.
- With two requests at once v1.3.0 reaches 150 to 157 tok/s in total and with four 225 to 250 (v1.2.0: 146 to 162 and
  209 to 250), over the same contexts.
- On LocalMaxxing's two short speed tests (512-token replies) v1.3.0 gives 173.9 tok/s on `code-v1` and 173.2 on
  `reasoning-v1`, v1.2.0 172.4 and 166.4 (means of two runs each).
- Ten facts hidden in a text of about 516,000 tokens, with `--fast` on v1.2.0 (2,048-token steps), one run each: greedy, the reply gave all ten
  (prompt 2,140 tok/s, generation 114.4 tok/s); at temperature 1.0 the reasoning named all ten, but the 4,000-token
  reply budget ran out before the answer started.

`vllm bench serve` with `--fast` on the v1.2.0 image (512-token replies, new prompts in every cell, one run), total
tok/s, greedy / temperature 1.0:

| Prompt tokens | 1 request | 2 at once | 4 at once | 8 sent (4 run, 4 wait) |
| ---: | --- | --- | --- | --- |
| 1,024 | 148.2 / 134.0 | 207.7 / 205.5 | 298.1 / 310.5 | 307.8 / 301.7 |
| 8,192 | 99.7 / 92.6 | 132.6 / 129.7 | 167.4 / 165.2 | 169.3 / 170.6 |
| 32,768 | 50.2 / 48.2 | 58.4 / 57.8 | 65.7 / 64.5 | 66.9 / 66.3 |

The default on the same image, one run: 151.8 / 129.8 tok/s with one request and 287.7 / 296.2 with four at
1,024-token prompts; 90.6 / 86.5 and 147.5 / 145.3 at 8,192.

## 8-bit prompt steps (`--fp8-prefill`)

`--fp8-prefill` is opt-in and for 32 GB cards. It reads prompts faster and changes the output a little: prompt steps
of more than 128 tokens run the experts, the attention projections and the probabilities of the full-attention passes
in 8 bits. It works alone or with `--fast`:

```bash
./models/Inkling-2-Mini/serve-docker.sh --fp8-prefill
./models/Inkling-2-Mini/serve-docker.sh --fast --fp8-prefill
```

Prompt speed, one request, tok/s: LocalMaxxing's prefill cells (its prose prompt), 29 November, the mean of two fresh
servers each:

| Prompt tokens | Default | `--fast --fp8-prefill` |
| --- | ---: | ---: |
| 8K | 6,208 | 9,206 |
| 16K | 5,324 | 7,982 |
| 32K | 5,776 | 7,943 |
| 64K | 5,066 | 7,252 |
| 128K | 4,366 | 5,891 |

`--fp8-prefill` alone, in a second mirrored run of LocalMaxxing's prefill cells (default, flag, flag, default; fresh
servers, one request), tok/s:

| Prompt tokens | Default | `--fp8-prefill` | Ratio |
| --- | ---: | ---: | ---: |
| 16K | 6,184 | 8,530 | 1.38 |
| 64K | 5,318 | 7,083 | 1.33 |

LocalMaxxing's client counts the first token in steps of about 0.5 s, so the default's cells of the two runs differ
at 16K.

- Output: on 26 prompts of 1K to 32K tokens (greedy, 256 tokens each), the most likely next token was the same as
  without the flag at 96.5 % of the positions both replies share, and the KL divergence over the top 20 tokens was
  0.018 on average (median 0.0009). None of the 26 replies was the same text as without the flag; they parted after
  8 to 126 tokens. Without the flag the image repeats all 26 replies exactly. Sampled replies no longer follow the
  model's own distribution exactly.
- Ten facts hidden in a 241,664-token text: all ten found with the flag and without it.
- Generation and prompt steps of up to 128 tokens run the default's code. A generation step that shares a forward
  pass with another request's longer prompt step runs in 8 bits too, so next to other requests generation is not
  exact either.
- Context: 957,248 tokens per request, 762,496 with `--fast`. The 8-bit copies of the attention
  projections take 0.60 GiB of the card.
- Only the main image has the 8-bit libraries: do not combine it with `--w3`. On a card where not every expert fits
  (a 16 GB card) the launcher stops before the download.

## Super fast (3-bit image)

Super fast is a second image, `inkling-2-mini-w3-rdna4-v1.4.1`, and `--w3` (or `PAITON_W3=1`) starts it. At the first
start it downloads its 3-bit expert files (9.6 GB) into the cache:

```bash
./models/Inkling-2-Mini/serve-docker.sh --w3
./models/Inkling-2-Mini/serve-docker.sh --w3 --download-only                     # fetch the 3-bit files first
PAITON_W3X=~/my-w3x-folder ./models/Inkling-2-Mini/serve-docker.sh   # a folder of 3-bit files of your own
```

The 3-bit image needs a 32 GB card: when the card has less than 19.8 GiB free at start, its launcher stops before
the download. On a 16 GB card use the default image ([16 GB cards](#16-gb-cards)).

Against the default it changes four things:

| Part | Default | Super fast |
| --- | --- | --- |
| Expert weights | the publisher's: 4-bit (layers 0 to 19) and 8-bit (layers 20 to 23) | 3-bit in all 24 layers, made from the publisher's checkpoint |
| Attention projections | bf16 | 8-bit rows (as `--int8-attention`) |
| Draft check at a temperature above 0 | standard | relaxed (below) |
| Drafts while one request runs | 1 to 7, set per request from its acceptance, and drafts looked up in the prompt | 4 (as `--fast` in v1.2.0) |

The first three change the output, so super fast is close to the default but not the same:

- 3-bit experts: in our quality study (teacher-forced, six groups from short prompts to 128K-token documents)
  they pick the same next token as the default 95.28 % of the time (two runs of the default that differ only in the order of some attention sums agree on 97.18 %) and add 0.019 to the KL divergence per token.
  At 256K and 512K tokens (five documents each): 94.24 % against 95.94 % and 95.01 % against 97.09 %.
- The 3-bit version gives up some accuracy for much faster replies; that is normal for 3-bit weights. This is the
  first version of the 3-bit weights, and we will improve their accuracy step by step, as with our 3-bit Qwen3.8 27B.
- 8-bit attention projections: about 0.003 next-token KL against the default.
- Relaxed draft check: a drafted token is kept when the normal check keeps it, and also when the model gives it a
  probability of at least 0.1, or of at least 0.3 times that of its most likely token when that is lower. More drafts
  pass per step, and sampled replies are sharper, as at a lower temperature. Greedy replies are not touched by it.
  Measured with the 4-bit experts: in our distribution test 10 of 12 cells differ from serving without a drafter,
  and 42 % of the sampled tokens are the most likely one, against 29 % with the standard check.
- Task set, 35 tasks: 34 of 35 greedy, as with the default. At temperature 1.0 with three seeds the default passes
  96 of 105, fast mode 99 and super fast 102. Three seeds can move such a total by about 5 (the default's arithmetic
  scored 99 on the v1.0.0 image), so these totals don't rank the versions. The next-token numbers above do, and by
  them super fast is below the other two.
- Ten-fact check: all ten facts found in a 1,038,311-token prompt at temperature 1.0: the prompt took 788.7 s (1,317 tok/s), then 125.5 tok/s of generation.

Context: 1,048,576 tokens per request, as with the default. The 3-bit experts take 5.7 GiB less (8.90 instead of 14.59 GiB)
card memory, so the cache holds 1,218,579 tokens in all, about 170K more than one full-length request.

Speed: the matrix above has a super-fast column. With two requests at once super fast reaches 235 to 287 tok/s in
total and with four 356 to 400 (v1.2.0 defaults 144 to 162 and 213 to 250). LocalMaxxing's two speed tests (512-token replies) average 194.4 tok/s on `code-v1` and 198.2 on
`reasoning-v1` over two clean runs (189.3 to 199.5 and 195.0 to 201.3).

The 3-bit expert files are `EliovpAI/Inkling-2-Mini-W3-INT3-Paiton-RDNA4` at revision `0b824fcf` (27 files, 9.6 GB). We made them from the publisher's checkpoint at
revision `7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6` (Apache-2.0, see [NOTICE.md](NOTICE.md)); everything else (the
other layers, the vision tower, the drafter) loads from the publisher's files as in the default image.
The launcher downloads them into its cache folder after the checkpoint and the drafter, checks the size and sha256
of every file against `w3x.lock.json` and reuses them afterwards; `--download-only`, `--offline` and `--verify` cover
them too. With `PAITON_W3X=<folder>` (or `--w3x DIR` in your own `docker run`) the image serves that folder instead
and downloads nothing.

## 16 GB cards

The default image also runs on a 16 GB RDNA4 card (Radeon RX 9070 XT or RX 9070). Start it as on the R9700:

```bash
./models/Inkling-2-Mini/serve-docker.sh
```

The launcher reads the free VRAM at start. When every expert fits beside a 32K-token cache with the 32 GB start's
2,048-token prompt steps (about 25.5 GiB free), it starts as on a 32 GB card. With less, as on a 16 GB card, it
keeps as many experts on the card as fit (about 9 of the
model's 14.6 GiB) and the rest in pinned host memory. When a token needs an expert that is not on the card, the server
copies it over PCIe and then computes it, so the output does not change: with greedy decoding a card held to 16 GB
gave the same tokens as the full R9700 on our 11 check requests and on prompts of up to 32,120 tokens.

On a 16 GB card the launcher sets:

| Setting | 16 GB card | 32 GB card |
| --- | --- | --- |
| Tokens per request | 65,536 | 1,048,576 |
| Requests at once | 1 (more wait in vLLM's queue) | 4 |
| Cache format | `kv4` | `kv4` |
| Prompt tokens per forward pass | 1,280 (512 with the disk prompt cache) | 2,048 |
| Image input | off (`--vision` turns it on and keeps 0.59 GiB fewer experts on the card) | on |

`--max-model-len 32768` halves the context and is about 4 % faster on prompts and 3 % faster in generation (0.27
GiB more experts stay on the card). `--fast` (about 29.3 GiB free), `--fp8-prefill` and the 3-bit image (`--w3`, 19.8 GiB)
need a 32 GB card: with less free VRAM their launcher stops before the download. The start line prints the plan: free VRAM, cache size, how many GiB of experts
stay on the card and the hit rate we measured for that size. `--dry-run 15.6` prints the plan for a card with 15.6
GiB free and exits.

### Speed on 16 GB

v1.4.0 reads prompts in steps of 1,280 tokens instead of 512 on a 16 GB card. Its cache keeps only the last
positions of the model's short-convolution state, which leaves room for the larger step, and the plan keeps 0.9 GiB
of VRAM free at the peak.
Mirrored runs with fresh servers (v1.3.0, v1.4.0, v1.4.0, v1.3.0) on an R9700 held to 15.9 GiB, one request, drafter
on, 1 December 2026 (the v1.4.0 launcher and cache code on the v1.3.0 image; the release image gave the same tokens):

| | v1.3.0 | v1.4.0 |
| --- | ---: | ---: |
| Generation, 1 request, greedy / default sampling, tok/s | 109.3 / 99.4 | 109.6 / 99.8 |
| First token after a 32,783-token prompt | 24.2 s | 13.2 s |
| Generation after that prompt, tok/s | 95.8 | 96.1 |
| Experts on the card, GiB | 8.87 | 8.90 |
| Free VRAM at the peak, GiB | 0.90 | 0.92 |

The replies were the same tokens in both versions, and the top-20 logprobs of 26 greedy replies to 1K- to 32K-token
prompts were equal at every position. From v1.4.1 on a start with the disk prompt cache (`--extend-cache disk`)
uses the same 1,280-token steps: mirrored against v1.4.0, whose disk start kept v1.3.0's 512-token steps, the first
token after the 32K prompt comes after 13.7 s instead of 25.8 s (see
[Prompt cache in RAM or on an SSD](#prompt-cache-in-ram-or-on-an-ssd-opt-in)).

The table below is from v1.3.0 (512-token steps), measured on an R9700 held to 16 GB (a second process holds the rest
of its memory; the launcher found 15.6 GiB free and kept 9.0 GiB of experts on the card), PCIe 4.0 x16, one request,
drafter on, image `inkling-2-mini-rdna4-v1.3.0`, 28 November 2026:

| | 65,536 tokens (default) | `--max-model-len 32768` |
| --- | ---: | ---: |
| Generation, 11 real-text requests, greedy, tok/s | 83.3 | 86.2 |
| The same at temperature 1.0, tok/s | 80.4 | 83.1 |
| First token after a 4,285-token prompt | 3.3 s | 3.1 s |
| First token after a 17,225-token prompt | 12.4 s | 11.7 s |
| First token after a 32,120-token prompt | 23.6 s | 22.6 s |

The [benchmarks](BENCHMARKS.md#the-bench-tools-on-16-gb) have LocalMaxxing and BetterBench runs on the same card.
A card with more free VRAM keeps more experts on the card and is a little faster. A desktop on the same card takes
VRAM, and the plan then keeps fewer experts on the card.

Long prompts are where a 16 GB card loses most. While the server reads a prompt, each prompt step needs most of the
128 experts of every layer, and the ones that are not on the card cross the PCIe link; larger steps cross it fewer
times. With every expert on the card (v1.3.0's settings on the full R9700) the 32,120-token prompt gets its first
token after 8.1 s.

We have not run the 16 GB path on a real RX 9070 XT or RX 9070. The RX 9070 XT has the R9700's GPU with the same
number of compute units (64); the RX 9070 has 56, so expect it to be slower.

### Host memory

The server pins 15.45 GiB of host memory (14.59 GiB of expert copies and 0.86 GiB for the input embedding) and uses
about 3 GiB more while it loads and serves (2.9 GiB at most in our runs).

- 48 GB or more is recommended: every expert has a host copy.
- 32 GB is the minimum. The GPU driver pins at most about half of the host's memory (GTT), about 15.5 GiB on a 32 GB
  host, which is not quite enough for every copy. The launcher then keeps one or more whole expert layers on the card,
  which need no host copy, and the start line says how many. The output is the same. With one layer kept whole we
  measured no speed change; with four, about 2 % slower generation.
- With less, the launcher stops before the download and says how much host memory and GTT it found.

### PCIe link

On PCIe 4.0 x16 we measured 27 to 28 GB/s from host to card: one NVFP4 expert (4.5 MB) takes 0.17 ms and one MXFP8
expert (8.2 MB) 0.30 ms. During generation the server copies about 0.3 GB of experts per forward step. A slower link
costs little in generation and much more on long prompts (v1.3.0, 512-token steps; v1.4.0's larger steps cross the
link less often and were measured on PCIe 4.0 x16 only):

| Link | Generation | First token after a 32,120-token prompt |
| --- | --- | --- |
| PCIe 3.0 x16, or 4.0 x8 (12 GB/s measured) | about 0.8x (estimate) | about 44 s (estimate) |
| PCIe 4.0 x16 (28 GB/s measured) | 83.3 tok/s greedy (measured) | 23.6 s (measured) |
| PCIe 5.0 x16 (50 GB/s assumed) | about 1.06x (estimate) | about 17 s (estimate) |

Only the PCIe 4.0 x16 row was run. The generation estimates come from a cost model fed with the measured copy times.
The first-token estimates take the 8.1 s that the prompt needs with every expert on the card and scale the rest
(15.5 s at PCIe 4.0 x16) by the link speed.

### Cards

| Card | GPU | Memory | Status |
| --- | --- | --- | --- |
| Radeon RX 9070 XT, RX 9070 | gfx1201 | 16 GB | runs the default image; tested on an R9700 held to 16 GB, not on the card itself |
| Radeon RX 9060 XT 16 GB | gfx1200 | 16 GB | checked at the instruction level only: the image's native code has gfx1200 builds with the same instructions as gfx1201; not run on any gfx1200 card |
| 8 GB and 12 GB cards (RX 9060 XT 8 GB, RX 9070 GRE) | | | not supported: too little memory for the model's other weights and a cache |

## Run

```bash
./models/Inkling-2-Mini/serve-docker.sh --download-only   # download and verify ahead of time
./models/Inkling-2-Mini/serve-docker.sh --offline         # start without network access
./models/Inkling-2-Mini/serve-docker.sh --verify          # hash every file again before the start
```

```bash
curl http://localhost:8042/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Explain binary search in two sentences."}],"max_tokens":512,"stream":true}'
```

The server listens on all interfaces (0.0.0.0). Set `PAITON_BIND=127.0.0.1` to keep it on this machine, and set
`PAITON_API_KEY` (the server then requires that key on `/v1`) or use a firewall if other machines can reach it.
Weights and caches stay in `~/.cache/paiton-inkling-2-mini`; `PAITON_CACHE` chooses another folder and `PAITON_PORT`
another port.

With more than one GPU in the machine, the container sees every card and the launcher plans for the one with the
least free VRAM (integrated GPUs do not count). `PAITON_GPU=renderD129 ./models/Inkling-2-Mini/serve-docker.sh`
gives it that one card; in a compose file, list `/dev/kfd` and that render node under `devices` instead of
`/dev/dri`. This lists the render nodes with their VRAM:

```bash
for d in /sys/class/drm/renderD*; do echo "$(basename $d): $(( $(cat $d/device/mem_info_vram_total) >> 30 )) GiB, $(( $(cat $d/device/mem_info_vram_used) >> 30 )) GiB used"; done
```

When the container sees no GPU (no `/dev/kfd`, no AMD render node it can open, or `ROCR_VISIBLE_DEVICES` /
`HIP_VISIBLE_DEVICES` empty or `-1`), the launcher stops before the download and says what is missing and which
docker flags fix it.

What the default start gives you on a 32 GB card (the 16 GB settings are in [16 GB cards](#16-gb-cards)):

- Up to four requests at once.
- A context of 1,048,576 tokens per request. The cache of the model's eight full-attention passes is stored in a
  4-bit format (`--kv-cache kv4`, about a quarter of the bytes of bf16); the sliding-window passes keep bf16. vLLM
  sizes the cache at start from the memory left on the card (9.7 GiB after the model, the drafter and the vision
  tower, room for 1,074,776 tokens). The longest prompt we ran has 1,038,311 tokens: first token after about
  875 s; at temperature 1.0 the reply gave 9 of the 10 facts hidden in it, greedy 8 of 10 without an answer (all ten on a second text). See [Context and speed](#context-and-speed).
- What the 4-bit cache costs: in our quality study against a bf16 reference it moves the next-token distribution by
  about 0.005 KL (0.001 from the 4-bit values, the rest from the attention arithmetic that reads them), the same from
  2K to 512K tokens, and every needle is found. The served task set scores 34 of 35 as with bf16. Greedy, one long
  check (ten facts in a 466,944-token text) ran into a loop with the 4-bit cache where fp8 answered. fp8 loops the
  same way on a 262,144-token text, where the bf16 reference picks the same tokens, so we count it as the model's
  behaviour. At the default temperature neither text loops: two of three samples answered each, and the third ran
  out of its 4,000-token budget. The 1,038,312-token check loops the same way greedy, in v1.0.0 too; at temperature
  1.0 it answered with 9 of 10. `--kv-cache fp8` (558,496 tokens) showed no change in the study.
- Tool calls (`tool_choice: "auto"`) and reasoning in a separate `reasoning` field of the reply.
- Prefix caching (vLLM's default): the start of a prompt that the server has seen before is not computed again.
  A request whose cache hit ends on blocks that the same forward pass is still writing waits one step (fixed in
  v1.3.0; earlier images could give such a request a different reply).
- Speculative decoding: the default drafter (downloaded at the first start; license in [NOTICE.md](NOTICE.md))
  proposes up to seven tokens while one request runs, as many as that request's acceptance so far pays for, and
  four each when requests run side by side; replies that copy from the prompt also get drafts looked up in the
  prompt. The model checks them in one step. `-e PAITON_INK2_DRAFT_POLICY=0` or `-e PAITON_INK2_LOOKUP=0` in your
  own `docker run` turns one of the two off (both exact). With greedy decoding the
  replies are the same tokens with and without the drafter: on our 11 check requests alone and four at once, and on
  prompts of 43 to 218,915 tokens. At a temperature above 0 the drafts are sampled too, and a distribution test
  against serving without a drafter passes. `--drafter dspark` uses the draft head in the model's own checkpoint
  instead.

## Options

Options go after the script name.

| Option | What it does |
| --- | --- |
| `--fast` | Fast mode: 4,096-token prompt steps, exact (the model's own output); 855,104 tokens per request. See [Fast mode](#fast-mode). Off by default. |
| `--fp8-prefill` | Prompt steps of more than 128 tokens in 8 bits: faster prompts, output close to the default but not the same. Alone or with `--fast`, main image only. See [8-bit prompt steps](#8-bit-prompt-steps---fp8-prefill). Off by default. |
| `--drafter dspark` | Drafts with the draft head in the model's checkpoint instead of the default drafter (no extra download): on the real-text set 109 tok/s greedy for one request instead of 143. Greedy replies are the same tokens. |
| `--no-drafter` | Serves without a drafter: 69 tok/s for one request and 171 for four (greedy, `vllm bench serve`), instead of 151 and 285. 1.5 GiB more for the cache; the context stays at 1,048,576. |
| `--kv-cache fp8`, `--kv-cache bf16` | Cache format of the full-attention passes. fp8 holds 558,496 tokens per request and showed no change in our quality study; bf16 holds 279,248. Speed and long prompts per format: [Context and speed](#context-and-speed). Both have the first-hit miss in [What it does not do yet](#what-it-does-not-do-yet). |
| `--int8-attention` | Stores the attention projections (input, output and tap projections) as 8-bit rows. Measured on v1.4.0 with `--fast --fp8-prefill`, one request on a 32 GB card: 928,640 tokens per request instead of 762,304, generation about 5 % faster (154.4 to 161.9 tok/s greedy, 151.5 to 159.3 at temperature 1.0 on our 11-request set), and prompts 10 to 12 % slower at 8K to 64K tokens. The output changes a little (next-token KL about 0.003 against the default, measured on the build of 25 November). Off by default; super fast has it on. |
| `--host-cache-gib GIB`, `--extend-cache [auto\|ram\|disk]` | Keep prompts the card's cache drops in system memory or on an SSD; see [Prompt cache in RAM or on an SSD](#prompt-cache-in-ram-or-on-an-ssd-opt-in). Off by default. |
| `--draft-cut P` | Stops a draft at the first token the drafter gives a probability below `P`. Needs vLLM's synchronous scheduling, which the launcher then sets. Not measured on this build. Off by default. |
| `--download-only`, `--offline`, `--verify` | Prepare the weights and exit; start without network access; hash every file again before the start. |
| `--dry-run [FREE_GIB]` | Prints the plan and the vLLM command, then exits without downloading. With `FREE_GIB` it plans for a card with that much free VRAM, for example `--dry-run 15.6` for a 16 GB card. |
| `--vision` | On a 16 GB card: turns image input on, for 0.59 GiB fewer experts on the card. On a 32 GB card image input is always on. |
| `--host`, `--api-key` | Bind address and API key inside the container. |

Anything else is passed on to `vllm serve`.

## Prompt cache in RAM or on an SSD (opt-in)

The card keeps the prompts it has read in its prefix cache, as far as the cache holds them (1,074,776 tokens with
the default settings). Two options keep the prompts the card drops, so a long prompt sent again is loaded instead of read again:

```bash
./models/Inkling-2-Mini/serve-docker.sh --host-cache-gib 24      # 24 GiB of pinned system memory
./models/Inkling-2-Mini/serve-docker.sh --extend-cache disk      # files on the SSD, kept across restarts
```

- `--host-cache-gib GIB` keeps them in GIB of pinned system memory. The launcher refuses a size the host cannot pin
  at start.
- For a host that serves several sessions or agents, with 64 GB of RAM or more and one GPU, we suggest
  `--host-cache-gib 20`. It adds about 13 s to every start, and a hit from RAM takes 0.06 to 0.25 s longer than a hit
  on the card. When you start without a tier and the host has room for one, the launcher prints this suggestion.
- `--extend-cache ram` pins all the memory the host can spare at start. `--extend-cache disk` writes them as files
  under the cache folder (`~/.cache/paiton-inkling-2-mini/kv-disk`), behind a 12 GiB system-memory stage.
  `--extend-cache` alone picks `ram` when the host can pin 15 GiB or more, otherwise `disk`.
- The disk tier uses at most 64 GiB or a quarter of the free space, whichever is smaller. The launcher checks this at
  each start and removes whole folders until the tier fits, other configurations' folders first. The files are
  derived from your prompts, are not encrypted and stay until you delete the folder.
- `serve-docker.sh` gives the container a private 13 GB `/dev/shm` for the disk stage. A `docker run` of your own
  needs `--ipc=private --shm-size=13g`.

With the default drafter:

- The RAM tier (`--host-cache-gib`, `--extend-cache ram`) restores prompts from v1.4.0 on. In v1.3.0 it
  did not on 32 GB cards: with the drafter on, a prompt the card had dropped was read again in full. The cause was
  the position where the cache keeps the state of the model's short convolution: with a drafter the card keeps it
  one block later, and the tier looked for it at the end of the prompt, where nothing was stored. On the 16 GB plan
  v1.3.0's tier restored.
- The SSD tier (`--extend-cache disk`) restores prompts from v1.4.1 on. In v1.3.0 and v1.4.0 it did not on 32 GB
  cards with the drafter on: replies were correct, but the prompt was read again in full. There were two causes.
  The tier moves 1,024 tokens at a time, and the state of the short convolution was not kept at the tier's
  1,024-token boundary. And when a stored piece had empty blocks, vLLM's store wrote the other blocks to the wrong
  places in it, so a restore read the wrong state. v1.4.1 keeps the state at that boundary and stores every block in
  its own place.
- On a 16 GB card a start with the SSD tier now uses the same plan as a start without it (1,280-token prompt steps);
  v1.4.0 kept v1.3.0's 512-token steps there. It restores 31,744 of 31,755 tokens after a restart, as before.
- v1.4.1 keeps its SSD files in a new folder under `kv-disk` and does not read the files v1.4.0 wrote. The launcher
  removes the old folder when the tier needs the room, or delete it yourself.

v1.4.0 on a 32 GB card, 32 GiB RAM tier, default drafter, greedy (one run, 2 December 2026):

| Prompt | Cold read | Hit on the card | Hit from RAM |
| --- | ---: | ---: | ---: |
| 32K tokens (31,936 reused) | 5.4 s | 0.18 s | 0.20 s |
| 146K tokens (146,176 reused) | 34.1 s | 0.54 s | 0.61 s |
| Image + 32K tokens (32,064 reused) | 5.6 s | 0.18 s | 0.20 s |

Every RAM hit gave the same text as the cold read, also after 318K tokens of other prompts pushed the first ones off
the card.

v1.4.1 on a 32 GB card, SSD tier, default drafter, greedy (one run on the release image, 3 December 2026; the SSD
column is a fresh server after a restart):

| Prompt | Cold read | Hit on the card | From the SSD after a restart |
| --- | ---: | ---: | ---: |
| 32K tokens (31,744 of 31,755 reused from the SSD) | 5.4 s | 0.16 s | 0.33 s |
| 146K tokens (145,408 of 146,186 reused from the SSD) | 34.0 s | 0.42 s | 1.27 s |

The 146K restore gave the same text as the cold read. The 32K restore gave the text of a 31,744-token hit, which
differs from the cold read near the end of the reply (see the note on 1,024-token pieces below). The 3-bit image
restores the same token counts, and there all three texts equal the cold read. On the 16 GB plan the restore after
a restart reuses 31,744 of 31,755 tokens with the same text as the cold read.

First token on the build of 25 November (greedy, one request at a time; source code as the prompt; bf16 cache and
the model's own draft head, a cache layout whose SSD tier restored):

| Prompt | Cold read | Hit on the card | Hit from RAM | From the SSD after a restart |
| --- | ---: | ---: | ---: | ---: |
| 32K tokens | 8.9 s | 0.16 s | 0.21 s | 0.56 s |
| 146K tokens | 51.2 s | 0.57 s | 0.81 s | 2.3 s |
| Image + 32K tokens | 9.2 s | 0.17 s | 0.23 s | not measured |

- A hit from RAM or from the SSD gives the same text as a hit on the card when both reuse the same tokens. That held
  for every RAM hit (also after 318K tokens of other prompts pushed the first ones off the card) and for the 146K SSD
  restore.
- The SSD tier reuses a prompt in 256-token pieces with the bf16 cache (1,024-token pieces with the default 4-bit
  cache), so it can recompute up to 255 (1,023) more tokens than a hit on the card.
  Its text can then differ from the card's hit for the reason in [What it does not do yet](#what-it-does-not-do-yet).
- Decode speed with a tier on stayed within 0.5 % of the speed without one.
- With the bf16 cache the SSD tier stores about 39 KB per prompt token (5.6 GB for the 146K prompt). Restores ran at about 2.6 GB/s from
  an NVMe SSD; a slower drive gives slower restores.
- Pinning system memory takes about 0.65 s per GiB at start, and while it runs the GPU driver briefly stops the GPU
  queues of every process on the host, including a server on a second card.

## Reasoning effort

The model reasons before it answers, and the chat template takes an effort level: `none`, `minimal`, `low`,
`medium`, `high` (the default), `xhigh` or `max`, or a number from 0.0 to 0.99 (the names stand for 0.0, 0.1, 0.2,
0.7, 0.9, 0.99 and 0.99). A lower effort asks the model for shorter reasoning before the answer.

```bash
curl http://localhost:8042/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 * 23?"}],"max_tokens":600,"chat_template_kwargs":{"reasoning_effort":"none"}}'
```

Reasoning and the answer share `max_tokens`. With the default effort a low limit can end the reply before the answer
starts, so give reasoning requests a few thousand tokens. The model still writes a short reasoning passage at
`none`.

## Images

Send images as OpenAI-style `image_url` content in a chat message, either a URL the server can reach or a
`data:image/png;base64,...` string. The image request we check at every build is a small chart sent as a base64
string, from which the model reads a label and a value. The vision tower loads with the model; there is no switch.

The server takes images of up to 2,704 tiles of 40 x 40 pixels, about 4.3 megapixels: for example 2,080 x 2,080, or
2,400 x 1,800 for a 4:3 photo. From v1.4.0 on, a larger image is scaled down to that size, keeping its aspect ratio,
before the model sees it (the server log shows a `[paiton.image]` line with the old and new size for each one), so
fine print in a large photo can get hard to read. Crop the part you need, or send it as several images, to keep full
detail. v1.3.0 refused these images with HTTP 400. Images that fit are passed on unchanged.

## What it runs

- Default and fast: the weights are the publisher's files, unchanged: the experts in the 4-bit and 8-bit formats the
  model was trained in, everything else in bf16. Nothing is quantized again, with one exception: the output head is
  stored as 8-bit rows when the model loads (no measurable change in our checks, see the benchmarks).
- Super fast: the experts come from our 3-bit files (all 24 layers), the attention projections are stored as
  8-bit rows when the model loads, and the rest is as above.
- Experts, attention, the small operators, the vision tower and the drafter run in Paiton's native HIP libraries for
  the R9700. One library call runs a whole forward pass. vLLM's step bookkeeping (input preparation, block tables,
  slot mapping, drafter bookkeeping) runs in native HIP too.
- Memory on the card: vLLM reports 18.49 GiB for the model with the default drafter and the vision tower (18.24 with
  `--drafter dspark`, 17.03 without a drafter, 12.14 for super fast); the rest is cache.
  The input embedding table (0.86 GiB) stays in pinned system memory, which gives about 24K more context than on the
  card and the same tokens. The vision tower's start-up buffer is freed before serving starts (0.42 GiB on a 16 GB
  card with `--vision`, which the plan gives to the experts).
- Long conversations (v1.4.0): vLLM's chat renderer turns every message into token ids again on each turn. The API
  process now keeps the ids of message parts of 4,096 characters or more between turns: in a 1.24M-token agent
  conversation a turn took 48 to 77 ms there instead of 2.2 to 2.6 s, with the same ids. It holds up to 64 million
  characters of text (about 0.1 GiB of host memory), least recently used first out;
  `-e PAITON_INK2_RENDER_CACHE_MCHARS=0` turns it off. The detokenizer also starts each reply from the end of the
  prompt instead of the whole prompt (vLLM PR 67153), which saves 377 ms per turn at 1.24M prompt tokens with the
  same streamed text.
- After warm-up the launcher keeps 1 GiB of the card free of PyTorch's allocator. With it, card memory peaked at
  30.71 GiB in BetterBench's decode run and at 30.63 GiB in its concurrency run (sampled requests, prompts of
  changing length), out of 31.86 GiB. To turn it off, start the container with your own `docker run` and
  `-e PAITON_VRAM_HEADROOM_MIB=0`; `serve-docker.sh` does not pass the variable on.

## What it does not do yet

- On very long prompts greedy decoding can fall into a repeating loop (two of our three long greedy checks on v1.2.0,
  at 260,062 and 1,038,312 tokens; v1.0.0 repeats the same way), and at temperature 1.0 the reasoning can run past
  4,000 tokens before the answer. Use the model's default sampling and give long answers a `max_tokens` above 4,000.
- On a 16 GB card the server runs one request at a time with 65,536 tokens per request, image input is off by
  default, and long prompts are slower than on a 32 GB card: the first token after a 32,783-token prompt comes after
  13.2 s (24.2 s in v1.3.0), against 8.1 s with every expert on the card at v1.3.0's
  settings. `--fast`, `--fp8-prefill` and the 3-bit image need a 32 GB card. We ran the 16 GB path only on an R9700
  held to 16 GB, not on a 16 GB card itself.
- The server runs at most four requests at once (`--max-num-seqs 4`, one on a 16 GB card); more wait in vLLM's
  queue. Our 8-user grids (1K- to 32K-token prompts) pass that way.
- Super fast changes the output (3-bit experts, 8-bit attention projections, the relaxed draft check). Use the
  default or `--fast` without `--fp8-prefill` when you need the model's own output. Its greedy replies can differ from the default's, and
  its sampled replies are sharper than the model's distribution, as at a lower temperature.
- With a drafter on (the default), vLLM refuses `min_p` and `logit_bias` with HTTP 400 ("not yet supported with
  speculative decoding"). Start with `--no-drafter` for requests that need them.
- A seeded request at a temperature above 0 repeats exactly when it runs alone. When requests run together, the
  number of draft tokens per step depends on how many requests are running at that moment, so the same seed can give
  different text from run to run (6 of 44 seeded replies differed between two runs of four requests at once). Greedy
  output is not affected. Send seeded requests one at a time when you need the same reply again. On a 32 GB card the draft
  policy also sets that number from the acceptance of the requests before, so there a sampled request with a seed
  repeats exactly only with `-e PAITON_INK2_DRAFT_POLICY=0`.
- Equal tokens alone and next to other requests are checked on 11 requests only. A longer or different mix of
  requests is not checked.
- A reply after a prefix-cache hit can differ in wording from the reply to the same prompt read cold. We saw it at
  16K and 146K tokens and with an image plus 32K tokens; one 32K prompt gave the same text. The difference starts in
  the first pass through the layers and follows the number of prompt rows a forward pass computes, which is not the
  same for a hit and a cold read. The card's own prefix cache does this without any tier, and both replies are
  valid outputs of the model. The window attention sums a prompt step of 16 tokens or fewer in 8 parts and a
  longer step in one, so a prompt that ends in a short step can also give a different reply next to other requests
  than alone: under 1 % of prompts with the 2,048-token steps of the 32 GB default, about 3 % with the 512-token
  steps of the 16 GB start.
- With `--kv-cache bf16` or `fp8`, the first request that shares a long start with an earlier, different prompt
  reads the shared part again; the request after it hits. The default 4-bit cache hits at once. vLLM keeps the state
  of the sliding-window passes only at the end of a prompt and where two prompts part.
- Time to first token on a long prompt is the model's full prefill: 48 s for 143,840 tokens, 82 s for 218,915 and
  295 s for 522,196.
- The first request after a start that asks for logprobs, a repetition penalty or a JSON schema waits one to two
  seconds while vLLM compiles that option's sampling kernel. Later requests with the option do not
  wait.
- The launcher uses a single card; a second card does not make a request faster.

## Model weights and existing downloads

This release needs `thinkingmachines/Inkling-2-Mini` at revision `7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6`: the
model file (19.5 GB), the draft head file `mtp.safetensors` (0.6 GB), the tokenizer and the configuration. With the
default drafter it also needs that drafter's checkpoint (1.0 GB; repository, revision and license in
[NOTICE.md](NOTICE.md)). The launcher downloads them on first use, checks every file
against `checkpoint.lock.json` and reuses its cache afterwards.

If the files are already in a Hugging Face cache on the host, mount that cache instead of downloading again:

```bash
PAITON_HF_CACHE="$HOME/.cache/huggingface" ./models/Inkling-2-Mini/serve-docker.sh --offline
```

The cache must hold the exact revision above. [Cache paths and Docker mounts](../../docs/MODEL_WEIGHTS.md).

Super fast needs the same files plus its 3-bit expert files: `EliovpAI/Inkling-2-Mini-W3-INT3-Paiton-RDNA4` at revision
`0b824fcf035916564fbdd9962acf5177d0ed332a` (27 files, 9.6 GB, checked against `w3x.lock.json`)..

## Requirements

- A Radeon AI PRO R9700 (gfx1201, 32 GB). The default image also runs on a 16 GB Radeon RX 9070 XT or RX 9070
  (gfx1201) with at least 32 GB of system memory, 48 GB recommended ([16 GB cards](#16-gb-cards)); the 3-bit image
  needs a 32 GB card. Other cards are not supported by these images.
- Linux with a working AMD GPU driver, and Docker.
- The image's vLLM (0.32.1.dev, ROCm 10.2 build). The plugin's Inkling code is built and tested for that vLLM only,
  not for a stock vLLM 0.32.0 install. vLLM versions after 0.32 bring their own Inkling 2 model classes under the same
  names; the plugin then leaves them in place, so its R9700 code is not used. Use the launcher and its image.
- 22 GB of disk for the weights and the drafter, and 67 GB for the image (a 23 GB download; the base layers are the same as those of
  the Qwen3.8 27B image of 24 November, so a host that has that image downloads only the last 0.1 GB or less, and so
  does a host with v1.2.0).
  The 3-bit image has the same size and shares all but its last 0.1 GB with the main image; super fast also needs
  9.6 GB of disk for its 3-bit expert files.

Licenses and provenance: [NOTICE.md](NOTICE.md). The model is Apache-2.0; the publisher's usage policy is in
[USAGE_POLICY](USAGE_POLICY).
