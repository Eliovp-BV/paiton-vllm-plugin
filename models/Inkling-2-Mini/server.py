"""Pinned Inkling 2 Mini server for one R9700: verified checkpoint, then vLLM on Paiton's native libraries."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / 'checkpoint.lock.json').read_text())
# The 3-bit image's experts (W3X folder: manifest.json and one file per 3-bit layer), downloaded and checked like the
# checkpoint when no folder of the user's is named; "w3_layers" sizes the card check before the download.
W3X_LOCK = json.loads((HERE / 'w3x.lock.json').read_text())


def prepare(offline=False, verify=False, lock=LOCK):
    """Download (unless offline) and check the files of a lock entry: the checkpoint, or a drafter of its own."""
    from huggingface_hub import snapshot_download
    started = time.perf_counter()
    snapshot = Path(snapshot_download(
        lock['model'], revision=lock['revision'],
        allow_patterns=[item['name'] for item in lock['files']],
        max_workers=2, local_files_only=offline))
    downloaded = time.perf_counter()
    receipt = Path(os.environ.get('XDG_CACHE_HOME', '/models/cache')) / 'verified' / (lock['revision'] + '.json')
    try:
        previous = json.loads(receipt.read_text())
    except (OSError, ValueError):
        previous = {}
    current = {}
    for item in lock['files']:
        path = snapshot / item['name']
        stat = path.stat()
        if stat.st_size != item['bytes']:
            raise ValueError('Checkpoint size mismatch: ' + item['name'])
        signature = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                     stat.st_dev, stat.st_ino, item['sha256']]
        if verify or previous.get(item['name']) != signature:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != item['sha256']:
                raise ValueError('Checkpoint SHA256 mismatch: ' + item['name'])
        current[item['name']] = signature
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(current))
    temporary.replace(receipt)
    print(json.dumps(dict(model=lock['model'], revision=lock['revision'],
        preparation_seconds=downloaded-started,
        verification_seconds=time.perf_counter()-downloaded)), flush=True)
    return snapshot


# The model's own drafter (DSpark, mtp.safetensors): 5 draft tokens while one request runs, 4 from two on
# (measured on image c4: 5 beats 7 at temperature 0 and at the model's default 1.0; 7 stays the upper bound).
DRAFTER = {'method': 'dspark', 'num_speculative_tokens': 7,
           'num_speculative_tokens_per_batch_size': [[1, 1, 5], [2, 4, 4]]}
# --drafter dflash2: a DFlash2 draft checkpoint of its own (checkpoint.lock.json "drafters": a third-party repository,
# fetched at its pinned revision into the same cache as the checkpoint; NOTICE.md). It always drafts a block of 7;
# the table says how many of them the server checks (mirrored on image c10: checking 7 / 6 instead of 5 / 4 is equal
# at temperature 0 and 5 % slower at the model's default 1.0). Served through the same vLLM method as the model's own
# drafter. draft_sample_method probabilistic (drafter library of ABI 2): a request at a temperature above 0 gets drafts
# drawn from the drafter's 16 candidates per token and the check accepts them with p / q, which keeps the reply's
# distribution; requests at temperature 0 get the same drafts as before.
DFLASH2 = {'method': 'dspark', 'num_speculative_tokens': 7,
           'num_speculative_tokens_per_batch_size': [[1, 1, 5], [2, 4, 4]], 'draft_sample_method': 'probabilistic'}
DEFAULT_DRAFTER = 'dflash2'  # --drafter dspark serves with the model's own drafter
DFLASH2_SO = 'PAITON_INK2_DFLASH2_SO'  # the image's DFlash2 drafter library

# 16 GB cards (RX 9070 / 9070 XT, RX 9060 XT 16 GB). Model and drafter take about 20 GiB, so the routed experts the
# card cannot hold stay in pinned host memory and a miss is fetched, never skipped: the output stays exact.
# The profile is chosen from the free VRAM, never a card name: when every expert fits beside a 32K cache in the 32 GB
# path's own setting (vision on, 512 prompt tokens per forward; about 21.5 GiB free with format 4), the experts all stay
# on the card; with less, the pool path (about 20 GiB free and under: 16 GB cards, cards shared with a desktop).
FIT_CONTEXT = 32768      # the switch: every expert beside a cache of this many tokens
# The pool path's default context. Served on an R9700 held to 15.9 GiB (27 Nov 2026, format 4, mirrored): 64K gives
# generation -3.0 % and first token at 32,120 tokens +3.8 % against 32K; --max-model-len 32768 for the larger pool.
SMALL_CONTEXT = 65536
# Prompt tokens per forward on the pool path; each 256 more cost 0.47 GiB of window cache, taken from the pool. Served on
# c16 at 15.9 GiB (26 Nov, bf16, mirrored): first token at 32,120 tokens 41.7 / 26.0 / 18.3 s at 256 / 512 / 1,024,
# decode after it 88.4 / 84.9 / 76.4 tok/s, same text. Since 1 Dec 2026 the pool path serves ConvTail blocks, which
# cost far less per 256 rows, and plans the step workspace: 1,280 rows (an R9700 held to 15.9 GiB, v1.3.0 image,
# mirrored against its 512): first token at 32K 24.19 -> 13.21 s, decode 109.3 -> 109.6 tok/s, the same tokens and
# top-20 logprobs. --prefill-chunk picks another.
SMALL_CHUNK = 1280
V130_CHUNK = 512        # the pool path's step without ConvTail (PAITON_INK2_POOL_TAIL=0, the 16 GB disk tier), as v1.3.0
FULL_CHUNK = 2048        # the 32 GB path's default --max-num-batched-tokens (command() reads it)
SMALL_HEADROOM_MIB = 0   # the pool path's allocator cap (VRAM_HEADROOM_MIB on the 32 GB path); its plan keeps the GiB free
SMALL_FIXED_GIB = 4.67   # resident besides experts and cache, drafter on: decoder, head rows, drafter, runtime, KFD headroom
# The pool path's plan counts the step workspace of the largest prefill step (native_step.reserve) and keeps
# PAITON_INK2_POOL_FREE GiB (default SMALL_FREE_GIB) free at the peak. SMALL_FIXED_GIB leaves 1.42 GiB for that
# workspace plus the free VRAM (served at 15.9 GiB, 30 Nov: 1.38 / 1.45 / 1.42 at 512 / 1,024 / 2,048 rows).
# 0.9 is the margin v1.3.0 kept (0.90 GiB at 512 rows) for a desktop that grows after the start; served 0.92.
# PAITON_INK2_POOL_FREE=0.45 on a card without a display: decode 109.6 -> 116.2 tok/s, 0.47 GiB free (1 Dec 2026).
SMALL_FREE_GIB = 0.9
SMALL_UNCLAIMED_GIB = 1.42
STEP_WS_GIB = ((506, 0.491), (1024, 0.759), (1280, 0.883), (2048, 1.256))  # (rows, GiB) as served
DRAFTER_GIB, DFLASH2_GIB, VISION_GIB = 0.69, 0.92, 0.59
EXPERTS_GIB, EMBED_GIB = 14.59, 0.86  # every expert keeps a host copy for the pool to fetch from; the embedding moves too
SERVER_HOST_GIB = 8.0    # the server's own unpinned host memory while it loads
# A host that cannot pin every copy (GTT is half the RAM: about 15.5 GiB on a 32 GB host) keeps whole NVFP4 layers on
# the card instead: such a layer never misses and needs no host copy. Order: the layers the pool already holds most of
# (replay of the c10 routes at 9.96 GiB of experts): 1 layer costs about 1 % decode, 4 about 3 %, 8 about 10 %.
RESIDENT_ORDER = (13, 10, 15, 6, 7, 11, 12, 9, 14, 16)
LAYER_GIB = 128 * 4_478_976 / 2 ** 30  # one NVFP4 layer's 128 experts
PIN_MARGIN_GIB = 0.5     # GTT the runtime takes itself (G2: 0.11 GiB over the planned copies) and other users
# Pool hit rate by GiB of experts in VRAM, drafter on and off (20 real-text requests of image c10 replayed through
# the native pool, compiler native/inkling2_pool ABI 2, two pool groups by expert format, 20 % of the bytes MXFP8).
HIT = {True: ((5.98, 0.888), (8.26, 0.952), (9.39, 0.970)), False: ((7.29, 0.948), (9.29, 0.975), (10.29, 0.983))}
MEMINFO = Path('/proc/meminfo')
EXPERT_POOL = True  # the image serves the expert pool (16 GB build); False makes the pool path stop with its plan
# The pool path keeps the native libraries it was gated with (image r16e, 28 Nov 2026: the wv1 expert library with the
# pool kernels, and the step, operator and attention libraries of v1.2.0); the 32 GB path runs the image's default set.
LIB_DIR, POOL_LIB_DIR = '/opt/paiton/inkling2/lib/', '/opt/paiton/inkling2/lib-16gb/'
POOL_LIBS = ('PAITON_INK2_STEP_SO', 'PAITON_INK2_OPS_SO', 'PAITON_INK2_ATTN_SO', 'PAITON_INK2_MOE_SO')


def amd_cards():
    """sysfs folders of the AMD GPUs on this host."""
    for dev in Path('/sys/class/drm').glob('renderD*/device'):
        try:
            if (dev / 'vendor').read_text().strip() == '0x1002':
                yield dev
        except OSError:
            continue


GPU_HELP = ('pass --device /dev/kfd and --device /dev/dri (or one render node), add --group-add video --group-add '
            'render, and leave ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES unset or naming a card')


def gpu_problem(dri=Path('/dev/dri'), kfd='/dev/kfd'):
    """A plain message when this process cannot reach an AMD GPU, else None. Without one vLLM falls back to its V1 model
    runner and stops with "Model Runner V1 does not support: dspark speculative decoding" (reported 29 Nov 2026)."""
    for name in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES'):
        if name in os.environ and os.environ[name].strip() in ('', '-1'):
            return f'no GPU visible: {name}={os.environ[name]!r} hides every card; {GPU_HELP}'
    if not os.path.exists(kfd):
        return f'no GPU visible: {kfd} is missing in this container; {GPU_HELP}'
    if not os.access(kfd, os.R_OK | os.W_OK):
        return f'no GPU visible: this user cannot open {kfd}; {GPU_HELP}'
    nodes = [dri / dev.parent.name for dev in amd_cards() if (dri / dev.parent.name).exists()]
    if not nodes:
        return f'no GPU visible: no AMD render node under {dri}; {GPU_HELP}'
    if not any(os.access(node, os.R_OK | os.W_OK) for node in nodes):
        return f'no GPU visible: this user cannot open {", ".join(map(str, nodes))}; {GPU_HELP}'
    return None


def card_free_gib(dri=Path('/dev/dri')):
    """Free VRAM of the smallest AMD card this process can open (a container has only its own render nodes).
    Integrated GPUs (under 8 GiB of VRAM, such as the one in Ryzen 7000/9000 desktop CPUs) do not count."""
    free = []
    for dev in amd_cards():
        total = int((dev / 'mem_info_vram_total').read_text())
        if (dri / dev.parent.name).exists() and total >= 8 * 2 ** 30:
            free.append(total - int((dev / 'mem_info_vram_used').read_text()))
    return min(free) / 2 ** 30 if free else None


def pool_gib(free, context, chunk, drafter, vision, kv, tail=False):
    """(GiB left for experts, cache GiB) for one request of `context` tokens with `chunk` prompt tokens per forward.
    `tail`: the conv blocks of ConvTailManager (conv_state.TAIL), as the pool path serves them."""
    from paiton_vllm_plugin.inkling2.cache_plan import cache_bytes
    dflash2, own = drafter == 'dflash2', bool(drafter)
    cache = cache_bytes(context, 1, chunk, kv=kv, drafter='dflash2' if dflash2 else own,
                        conv_tail=tail) / 2 ** 30
    rope = context * 512 / 2 ** 30 if own else 0.0
    return (free - SMALL_FIXED_GIB + (0 if own else DRAFTER_GIB) - (DFLASH2_GIB - DRAFTER_GIB if dflash2 else 0)
            - (VISION_GIB if vision else 0) - cache - rope), cache


def all_experts_fit(free, drafter, kv, experts=EXPERTS_GIB, chunk=FULL_CHUNK, cap_gib=0.0):
    """True when the 32 GB path fits: every expert (`experts` GiB) beside a 32K cache, vision on, `chunk` tokens per
    forward, `cap_gib` kept free by the allocator cap."""
    return pool_gib(free - cap_gib, FIT_CONTEXT, chunk, drafter, True, kv)[0] >= experts


def step_ws_gib(rows):
    """The step workspace of a prefill step of `rows` rows, GiB."""
    (r0, w0), (r1, w1) = next((a, b) for a, b in zip(STEP_WS_GIB, STEP_WS_GIB[1:]) if rows <= b[0] or b is STEP_WS_GIB[-1])
    return w0 + (w1 - w0) * (rows - r0) / (r1 - r0)  # shortcut: linear between served sizes; ask the library for others


def small_card(free, context, drafter, vision, kv, need_pool=True, host=None, chunk=None, disk=False):
    """(vLLM arguments, environment, plan) of the 16 GB profile; stops with the reason when it cannot run here.
    `host`: (MemAvailable GiB, GTT room GiB) to plan for instead of this host's. `disk`: the disk tier serves this start."""
    # drafter: False, True or 'dspark' (the model's own), or 'dflash2'
    # PAITON_INK2_POOL_TAIL=0: vLLM's window rule, as v1.3.0. The disk tier keeps it: with ConvTail and the drafter it
    # restored nothing (2 Dec 2026, 16 GB: 0 against v1.3.0's 31,744 tokens); the tier's own tail is RAM-only (TIER_TAIL)
    tail = os.environ.get('PAITON_INK2_POOL_TAIL', '0' if disk else '1') == '1'
    # without ConvTail the window rule's cache grows with the step: 1,280 rows left 7.18 GiB of experts on the card
    # (decode ~20 % slower), so v1.3.0's 512-row step and plan come back with it
    chunk = chunk or (SMALL_CHUNK if tail else V130_CHUNK)
    pool, cache = pool_gib(free, context, chunk, drafter, vision, kv, tail)
    ws = step_ws_gib(chunk)
    # --vision: the image encoder's startup scratch is freed at the hand-over to the step workspace (native_vision), so
    # only the tower counts (VISION_GIB in pool_gib)
    pool += SMALL_UNCLAIMED_GIB - ws - float(os.environ.get('PAITON_INK2_POOL_FREE') or SMALL_FREE_GIB)
    points = HIT[bool(drafter)]  # shortcut: the hit rates were replayed with the model's own drafter; replay with DFlash2 before the 16 GB build ships it
    hit = next((f'{a[1] + (b[1] - a[1]) * (pool - a[0]) / (b[0] - a[0]):.2f}' for a, b in zip(points, points[1:])
                if a[0] <= pool <= b[0]), f'{points[-1][1]:.2f} or more' if pool > points[-1][0] else f'under {points[0][1]:.2f}')
    note = (f'16 GB profile: {free:.1f} GiB free VRAM; cache {cache:.2f} GiB for {context} tokens, one request; '
            f'{pool:.2f} of {EXPERTS_GIB} GiB of experts on the card (replay hit rate {hit}), the rest in host memory')
    if need_pool and not EXPERT_POOL:
        raise SystemExit(f'{note}. This image keeps every expert on the card and needs about 20 GiB free; '
                         'the 16 GB build is not released yet')
    if pool < 1.0:
        raise SystemExit(f'{note}: too few experts on the card; free the card or serve a shorter --max-model-len')
    if host is None:
        meminfo = dict(line.split(':', 1) for line in MEMINFO.read_text().splitlines())
        totals = [int((dev / 'mem_info_gtt_total').read_text()) for dev in amd_cards()]
        host = (int(meminfo['MemAvailable'].split()[0]) / 2 ** 20,
                (min(totals) - sum(int((dev / 'mem_info_gtt_used').read_text()) for dev in amd_cards())) / 2 ** 30)
    avail, gtt = host[0] - SERVER_HOST_GIB, host[1]
    room = min(avail, gtt) - PIN_MARGIN_GIB
    whole = 0
    while EXPERTS_GIB + EMBED_GIB - whole * LAYER_GIB > room and whole < len(RESIDENT_ORDER):
        whole += 1
    pinned = EXPERTS_GIB + EMBED_GIB - whole * LAYER_GIB
    if pinned > room or pool - whole * LAYER_GIB < 1.0:
        raise SystemExit(f'{note}. The expert and embedding copies need {EXPERTS_GIB + EMBED_GIB:.2f} GiB of pinned host '
                         f'memory, {pinned:.2f} with {whole} layers kept whole on the card; this host has {avail:.1f} GiB '
                         f'available (less {SERVER_HOST_GIB:g} for the server) and {gtt:.1f} GiB of GTT room')
    if whole:
        note += (f'; {whole} expert layer{"s" if whole > 1 else ""} kept whole on the card, so {pinned:.2f} GiB of host copies fit this host '
                 '(a little slower; more host memory or GTT pins them all)')
    args = ['--max-model-len', str(context), '--max-num-seqs', '1', '--max-num-batched-tokens', str(chunk),
            '--kv-cache-memory-bytes', str(int(cache * 2 ** 30))]
    if not vision:
        args += ['--limit-mm-per-prompt', json.dumps({'image': 0})]
    env = dict(HSA_USERPTR_FOR_PAGED_MEM='0', PAITON_INK2_HOST_EMBED='1', PAITON_INK2_EXPERT_POOL_GIB=f'{pool:.2f}',
               PAITON_INK2_POOL_TAIL='1' if tail else '0',  # conv_state.TAIL serves what the cache was planned for
               PAITON_INK2_KV=kv,  # the format the plan sized the cache for
               # the plan already leaves 1 GiB unclaimed (SMALL_FIXED_GIB); the allocator cap read after warm-up took that
               # GiB again and the first long prompt ran out (c16 at 15.9 GiB, 26 Nov: 14.39 GiB allowed, a 376 MiB
               # prefill buffer failed)
               PAITON_VRAM_HEADROOM_MIB=str(SMALL_HEADROOM_MIB))
    if whole:
        env['PAITON_INK2_POOL_RESIDENT'] = ','.join(map(str, RESIDENT_ORDER[:whole]))
    return args, env, note


def command(snapshot, host='0.0.0.0', extra=(), drafter=True, draft_snapshot=None):
    # drafter: False, True or 'dspark' (the model's own), or 'dflash2' with the folder of its checkpoint
    config = {**DFLASH2, 'model': str(draft_snapshot)} if drafter == 'dflash2' else DRAFTER
    if os.environ.get('PAITON_INK2_DRAFTS_1'):  # FAST: drafts checked while one request runs
        table = config['num_speculative_tokens_per_batch_size']
        config = {**config, 'num_speculative_tokens_per_batch_size': [[1, 1, int(os.environ['PAITON_INK2_DRAFTS_1'])], *table[1:]]}
    if os.environ.get('PAITON_INK2_DRAFT_POLICY') == '1':  # the plugin trims 7 slots per request (draft_policy.py)
        config = {**config, 'num_speculative_tokens_per_batch_size': [[1, 1, config['num_speculative_tokens']]]}
    # Later arguments win in vLLM's parser, so `extra` (what the user adds after the image name) overrides these.
    return [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
        '--model', str(snapshot), '--served-model-name', os.environ.get('PAITON_SERVED_MODEL', 'inkling-2-mini'),
        '--host', host, '--port', '8042', '--quantization', 'inkling2', '--enforce-eager',
        '--max-model-len', MAX_MODEL_LEN, '--max-num-seqs', '4',
        '--max-num-batched-tokens', os.environ.get('PAITON_INK2_PREFILL_CHUNK') or str(FULL_CHUNK),
        '--reasoning-parser', 'inkling2', '--enable-auto-tool-choice', '--tool-call-parser', 'inkling2',
        *(['--speculative-config', json.dumps(config)] if drafter else []), *extra]


# auto: vLLM sizes the context to the cache memory the card has left (322,736 tokens on a 32 GB R9700).
MAX_MODEL_LEN = 'auto'
# The release's cache format of the 8 full-attention visits on 32 GB cards; --kv-cache or -e PAITON_INK2_KV picks another
# (bf16 is the exact choice). Format 4 (25 Nov 2026): the full 1,048,576-token context, long-prompt speed like bf16.
KV_CACHE = 'kv4'
# VRAM the allocator leaves unclaimed after warm-up (the 27B release's cap); -e PAITON_VRAM_HEADROOM_MIB=0 = off
VRAM_HEADROOM_MIB = 1024
# --fast (opt-in, 32 GB cards): the measured fast settings, exact. Each is its own environment variable, so `docker run
# -e` sets one alone or overrides it; --fast only picks the set. PAITON_INK2_PREFILL_CHUNK: prompt tokens per step
# (default 2,048 since 29 Nov 2026: with the sparse conv blocks and one step workspace it keeps the full 1,048,576-token
# auto context; 512 before, where 2,048 cost context; 4,096 = prefill +5 to +6 % at 16K-64K, auto context 859,072).
# PAITON_INK2_DRAFTS_1: drafts checked while one request runs (default 5); 4 = check steps +4.6 %.
FAST = dict(PAITON_INK2_PREFILL_CHUNK='4096', PAITON_INK2_DRAFTS_1='4')
# The 3-bit image (built with INK2_IMAGE=w3, so PAITON_INK2_IMAGE=w3): its start without flags is the fast set plus two
# lossy settings, with the routed experts as 3-bit codes from a W3X folder (--w3x DIR or PAITON_INK2_W3X).
# PAITON_RUNNER_GLUE_ACCEPT (read by the image's sampler glue): relaxed draft acceptance "eps,delta"; at a temperature
# above 0 a draft is also kept when the model gives it at least min(eps, delta x its top probability); 0.1,0.3 = prose
# +25 % at one request, distribution test against no drafter FAIL (26 Nov 2026). PAITON_INK2_PROJ=int8
# (--int8-attention): attention projections as 8-bit rows, check steps +7 % with relaxed acceptance (26 Nov 2026).
W3_FAST = dict(FAST, PAITON_INK2_PREFILL_CHUNK='2048', PAITON_RUNNER_GLUE_ACCEPT='0.1,0.3', PAITON_INK2_PROJ='int8')  # as measured
WHOLE = dict(PAITON_INK2_PREFILL_CHUNK=math.inf, PAITON_INK2_DRAFTS_1=DRAFTER['num_speculative_tokens'])  # 1 to top
FAST_PATHS = ('PAITON_INK2_W3X',)  # fast settings that name a path, so --fast cannot set them: --w3x DIR

# Prompt-cache tiers (opt-in: --host-cache-gib, --extend-cache). Blocks the card's prefix cache evicts stay in pinned
# system memory (vLLM's OffloadingConnector) and, with --extend-cache disk, go on to files (its TieringOffloadingSpec
# file tier), so a long conversation keeps its prefix after the card evicts it. Every cache group of this model is
# attention-like (full visits, 1,024-token windows, 4-token conv states as a window), which the connector takes as it
# is; it keeps window and conv chunks only before the semantic checkpoints (prompt end, shared prefix), as the card's own
# cache does. The image carries the 27B release's offload worker: with PAITON_HOST_KV_PRIVATE=1 the RAM tier is one
# exact-size hipHostMalloc allocation per tensor, and a tier that cannot be pinned stops the start instead of falling
# back to pageable copies.
SERVER_PEAK_GIB = 8.0      # the server's own unpinned host memory while it loads
HOST_RESERVE_GIB = 7.0     # the system, a desktop and what must stay available (as the 27B launcher)
GTT_MARGIN_GIB = 0.5
# The card's pool on the R9700 (25 Nov 2026, input embedding on the host): 9.9 GiB with the drafter, 11.2 GiB without.
CARD_POOL_GIB = 12.0       # the card's prefix-cache pool: a RAM tier is inclusive, so it must clearly exceed this
# The restore set of a pool-sized document: pool tokens x tier bytes per token (39.6 KB with the drafter) + ~0.3 GiB of
# window and conv chunks at the boundary; ~10.8 GiB without the drafter.
STAGING_GIB = 12.0         # disk tier: the system-memory stage every restore passes; holds a document the size of the pool
MIN_TIER_GIB = 4.0
HINT_PIN_GIB, HINT_TIER_GIB = 30.0, 20.0  # the start line suggests a tier from this pin limit (MemAvailable ~46 GiB)
DISK_MAX_GIB, DISK_FREE_SHARE = 64.0, 0.25
# vLLM's file tier writes one file per chunk. 16 blocks (256 tokens, 9 MiB files) restore 146K tokens after a restart in
# 2.2 s instead of 9.1 s with one block (576 KiB files), same disk use per token; a hit then ends up to 255 tokens
# before the prompt end instead of 15 (25 Nov 2026, R9700).
DISK_BLOCKS_PER_CHUNK = 16
DISK_ROOT = Path(os.environ.get('XDG_CACHE_HOME', '/models/cache')) / 'kv-disk'


def pin_limit_gib():
    """GiB the tier may pin now (0.5 GiB steps): MemAvailable less the server's own peak and a reserve, at most the GTT
    room the AMD GPUs have left. PAITON_HOST_PIN_LIMIT_GIB overrides it."""
    if os.environ.get('PAITON_HOST_PIN_LIMIT_GIB'):
        return float(os.environ['PAITON_HOST_PIN_LIMIT_GIB'])
    meminfo = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    room = int(meminfo['MemAvailable'].split()[0]) / 2 ** 20 - SERVER_PEAK_GIB - HOST_RESERVE_GIB
    sizes, used = [], 0
    for device in Path('/sys/class/drm').glob('renderD*/device'):
        try:
            if (device / 'vendor').read_text().strip() == '0x1002':
                sizes.append(int((device / 'mem_info_gtt_total').read_text()))
                used += int((device / 'mem_info_gtt_used').read_text())
        except (OSError, ValueError):
            continue
    if sizes:  # one TTM limit for every GPU: the smallest GTT size less what all of them use
        room = min(room, (min(sizes) - used) / 2 ** 30 - GTT_MARGIN_GIB)
    return max(0.0, math.floor(2 * room) / 2)


def disk_folder():
    """The disk tier's folder for this configuration. vLLM's own folder key (model, dtype, cache groups) does not change
    with the projection format (--int8-attention) or a new library build, which change the cached values."""
    manifest = HERE / 'lib' / 'MANIFEST.json'
    key = json.dumps([sorted((k, v) for k, v in os.environ.items() if k.startswith('PAITON_INK2')),
                      manifest.read_text() if manifest.is_file() else None])
    return DISK_ROOT / hashlib.sha256(key.encode()).hexdigest()[:16]


def folder_bytes(folder):
    return sum(f.stat().st_size for f in folder.rglob('*') if f.is_file()) if folder.is_dir() else 0


def tier_limit_gib(pinned_gib):
    """GiB the tier may pin: the host's limit less what the server pins itself, unless PAITON_HOST_PIN_LIMIT_GIB is set."""
    limit = pin_limit_gib()
    return limit if os.environ.get('PAITON_HOST_PIN_LIMIT_GIB') else max(0.0, math.floor(2 * (limit - pinned_gib)) / 2)


def auto_tier(limit):
    return 'ram' if limit >= 1.25 * CARD_POOL_GIB else 'disk'


def tier_settings(host_cache_gib, extend_cache, pinned_gib=0.0):
    """(vLLM arguments, note) of the prompt-cache tiers; sets PAITON_HOST_KV_PRIVATE for the RAM tier. `pinned_gib`: what
    the server pins itself (embedding, the 16 GB profile's expert copies), taken off the limit unless it is overridden."""
    if host_cache_gib and extend_cache:
        raise SystemExit('--extend-cache sizes the tier itself: drop --host-cache-gib or --extend-cache')
    limit = tier_limit_gib(pinned_gib)
    choice = extend_cache
    if host_cache_gib:
        if host_cache_gib > limit:
            raise SystemExit(f'--host-cache-gib {host_cache_gib:g}: this host can pin {limit:g} GiB now (MemAvailable '
                             f'less {SERVER_PEAK_GIB + HOST_RESERVE_GIB:g} GiB and the {pinned_gib:.2f} GiB the server '
                             f'pins itself, at most the free GTT less '
                             f'{GTT_MARGIN_GIB:g} GiB; PAITON_HOST_PIN_LIMIT_GIB overrides it)')
        choice = 'ram'
    elif choice == 'auto':
        choice = auto_tier(limit)
    ram = host_cache_gib or (limit if choice == 'ram' else min(limit, STAGING_GIB))
    if ram < MIN_TIER_GIB:
        raise SystemExit(f'--extend-cache: this host can pin {limit:g} GiB now, under the {MIN_TIER_GIB:g} GiB a tier needs')
    args = ['--kv-offloading-size', f'{ram:g}', '--kv-offloading-backend', 'native']
    if choice == 'ram':
        os.environ['PAITON_HOST_KV_PRIVATE'] = '1'
        os.environ['PAITON_INK2_TIER_TAIL'] = '1'  # conv_state.PLAIN: with the drafter on, the tier restores (v1.4.0)
        return args, (f'prompt-cache tier: {ram:g} GiB of system memory (--extend-cache {extend_cache}: largest this '
                      'host can pin now)' if extend_cache else f'prompt-cache tier: {ram:g} GiB of system memory')
    # Disk: the stage is a /dev/shm file (the tiering spec maps one), which a container needs room for.
    shm = shutil.disk_usage('/dev/shm').total / 2 ** 30
    if shm < ram + 0.5:
        raise SystemExit(f'--extend-cache disk stages {ram:g} GiB in /dev/shm, which holds {shm:.1f} GiB here: run the '
                         f'container with --ipc=private --shm-size={math.ceil(STAGING_GIB) + 1}g (serve-docker.sh does)')
    folder = disk_folder()
    DISK_ROOT.mkdir(parents=True, exist_ok=True)
    cap = min(DISK_MAX_GIB, DISK_FREE_SHARE * (shutil.disk_usage(DISK_ROOT).free / 2 ** 30
                                                + folder_bytes(DISK_ROOT) / 2 ** 30))
    if cap < 1.25 * CARD_POOL_GIB:
        raise SystemExit(f'--extend-cache disk: a quarter of the free space under {DISK_ROOT} is {cap:.0f} GiB, under '
                         f'{1.25 * CARD_POOL_GIB:g} GiB: free some space')
    # The file tier has no limit of its own while it runs: an over-full folder is removed here, the other
    # configurations' folders (never hit by this one) first.
    for other in sorted(DISK_ROOT.iterdir(), key=lambda p: p == folder):
        if folder_bytes(DISK_ROOT) / 2 ** 30 <= cap:
            break
        shutil.rmtree(other)
    # Files must match after a restart: a cryptographic block hash with vLLM's fixed seed.
    args += ['--prefix-caching-hash-algo', 'sha256', '--kv-transfer-config', json.dumps({
        'kv_connector': 'OffloadingConnector', 'kv_role': 'kv_both',
        'kv_connector_extra_config': {'spec_name': 'TieringOffloadingSpec', 'blocks_per_chunk': DISK_BLOCKS_PER_CHUNK,
                                      'secondary_tiers': [{'type': 'fs', 'root_dir': str(folder)}]}})]
    return args, (f'prompt-cache tier: files under {folder} (up to {cap:.0f} GiB, checked at start) behind a {ram:g} GiB '
                  'system-memory stage')


def tier_hint(pinned):
    """The RAM tier is opt-in (format 4 keeps about 1.1M tokens on the card; a tier costs about 13 s at every start).
    For a host that could hold one (one AMD GPU, so no other card's server stalls while it pins; the pin limit at
    HINT_PIN_GIB or more), one line on how to turn it on; None otherwise."""
    try:
        gpus = sum(int((dev / 'mem_info_vram_total').read_text()) >= 8 * 2 ** 30 for dev in amd_cards())
    except (OSError, ValueError):
        return None
    limit = pin_limit_gib() - (0.0 if os.environ.get('PAITON_HOST_PIN_LIMIT_GIB') else pinned)
    if gpus != 1 or limit < HINT_PIN_GIB:
        return None
    return (f'off (opt-in); this host can pin {limit:g} GiB: --host-cache-gib {HINT_TIER_GIB:g} keeps prompts the card '
            'drops in system memory for several sessions or agents (about 13 s more at start; a RAM hit is 0.06 to 0.25 s '
            'slower than a hit on the card)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Other arguments go to vLLM unchanged.')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--verify', action='store_true', help='Rehash all checkpoint files, ignoring verification receipts')
    parser.add_argument('--host', default='0.0.0.0',
                        help='address the API listens on (default 0.0.0.0, every interface; 127.0.0.1 keeps it local)')
    parser.add_argument('--api-key', default=None,
                        help='opt-in: require this key on /v1 requests (passed to vLLM as VLLM_API_KEY, never printed)')
    parser.add_argument('--max-model-len', type=int, default=None,
                        help='context in tokens (default: what the cache holds on a 32 GB card, 65,536 on a 16 GB card)')
    parser.add_argument('--dry-run', nargs='?', type=float, const=-1.0, default=None, metavar='FREE_GIB',
                        help='print the plan, the environment and the vLLM command without downloading or serving; '
                             'FREE_GIB plans for a card with that much free VRAM (15.9 for a 16 GB card)')
    parser.add_argument('--plan-host', metavar='MEM_GIB,GTT_GIB', default=None,
                        help='with --dry-run FREE_GIB: plan for a host with this much MemAvailable and GTT room '
                             '(a 32 GB host: about 26,15.5)')
    parser.add_argument('--prefill-chunk', type=int, choices=(256, 512, 1024, 1152, 1280, 1536, 2048), default=None,
                        help=f'cards that cannot hold every expert: prompt tokens per forward (default {SMALL_CHUNK}); '
                             'smaller steps read long prompts more slowly and leave a little more room for experts')
    parser.add_argument('--vision', action='store_true',
                        help='16 GB cards: load the vision tower (off there by default; 0.59 GiB less for experts)')
    parser.add_argument('--int8-attention', action='store_true',
                        help='opt-in: attention projection weights as 8-bit rows instead of bf16; about 9 %% faster '
                             'decode, a small measurable change of the output distribution (KL +0.003)')
    parser.add_argument('--fast', action='store_true',
                        help='opt-in, 32 GB cards: the measured fast settings ('
                             + ', '.join(f'{k}={v}' for k, v in FAST.items()) + '): prefill about 6 %% faster, exact, '
                             'auto context about 859K tokens instead of 1,048,576; PAITON_INK2_DRAFTS_1 only where the '
                             'draft policy is off (the policy sizes drafts per request); `docker run -e NAME=value` '
                             'sets or overrides one alone')
    parser.add_argument('--fp8-prefill', action='store_true',
                        help='opt-in, 32 GB cards: faster prefill with 8-bit prompt steps; works alone or with --fast')
    parser.add_argument('--w3x', metavar='DIR', default=None,
                        help='opt-in, not exact: routed experts as 3-bit codes from the W3X folder DIR (manifest.json '
                             'and layer files; the manifest says per layer 3-bit or the checkpoint format): 8.90 GiB '
                             f'of experts instead of {EXPERTS_GIB} when every layer is 3-bit, so more context fits')
    parser.add_argument('--kv-cache', choices=('bf16', 'fp8', 'kv4'), default=None,
                        help='cache format of the 8 full-attention visits: bf16 32,768 bytes per context token, fp8 '
                             f'half, kv4 about a quarter (default {KV_CACHE}); the window visits stay bf16')
    parser.add_argument('--drafter', choices=('dspark', 'dflash2'), default=DEFAULT_DRAFTER,
                        help='dflash2: the DFlash2 drafter '
                             f'{LOCK["drafters"]["dflash2"]["model"]} (Apache-2.0, a third-party checkpoint), '
                             'downloaded at first start (1.0 GB) and checked like the model. dspark: the drafter in '
                             'the model checkpoint. Default: %(default)s')
    parser.add_argument('--no-drafter', action='store_true',
                        help='serve without the drafter: one token per step, 1.46 GiB more memory for the cache '
                             '(DFlash2; 1.2 GiB with DSpark)')
    parser.add_argument('--draft-cut', type=float, metavar='P', default=None,
                        help='opt-in: verify only the drafts whose running probability stays above P (0.4 measured '
                             '6 %% faster for one request); the server then runs without async scheduling')
    parser.add_argument('--host-cache-gib', type=float, metavar='GIB', default=None,
                        help='opt-in: keep prompt-cache blocks the card evicts in GIB of pinned system memory, so a '
                             'long prompt sent again loads instead of being computed again')
    parser.add_argument('--extend-cache', nargs='?', const='auto', choices=('auto', 'ram', 'disk'), default=None,
                        help='opt-in: size that tier from this host: ram = all the memory it can pin now, disk = files '
                             f'under the cache folder (NVMe/SSD; also across restarts) behind a {STAGING_GIB:g} GiB stage; '
                             f'auto (the default) = ram when that holds {1.25 * CARD_POOL_GIB:g} GiB or more')
    args, extra = parser.parse_known_args()
    if args.host_cache_gib is not None and not 0 < args.host_cache_gib < math.inf:
        parser.error('--host-cache-gib must be a number of GiB greater than 0')
    from paiton_vllm_plugin.activation import activate_model_launcher
    activate_model_launcher(False, os.environ)
    drafter = False if args.no_drafter else args.drafter
    planned = args.dry_run is not None and args.dry_run >= 0
    host = None
    if args.plan_host is not None:
        try:
            host = tuple(float(x) for x in args.plan_host.split(','))
        except ValueError:
            host = ()
        if not planned or len(host) != 2 or min(host) <= 0:
            parser.error('--plan-host MEM_GIB,GTT_GIB needs --dry-run FREE_GIB and two numbers of GiB')
    w3_image = os.environ.get('PAITON_INK2_IMAGE') == 'w3'
    if args.fp8_prefill:  # before the download: without its libraries the server would stop only after it
        if w3_image:
            raise SystemExit('--fp8-prefill is for the main image; the 3-bit image has no 8-bit prompt libraries')
        missing = [path for path in (os.environ[k].replace('_gfx1201.so', '_fp8_gfx1201.so') for k in
                                     ('PAITON_INK2_OPS_SO', 'PAITON_INK2_MOE_SO', 'PAITON_INK2_ATTN_SO') if k in os.environ)
                   if not os.path.isfile(path)]
        if missing:
            raise SystemExit(f'--fp8-prefill: this image lacks {", ".join(missing)}')
    if args.w3x:
        os.environ['PAITON_INK2_W3X'] = args.w3x
    w3_download = w3_image and not os.environ.get('PAITON_INK2_W3X')  # a folder of the user's wins
    experts = EXPERTS_GIB
    if w3_download:
        from paiton_vllm_plugin.inkling2 import w3x
        experts = w3x.experts_gib(w3=set(W3X_LOCK['w3_layers']))
    elif os.environ.get('PAITON_INK2_W3X'):
        from paiton_vllm_plugin.inkling2 import w3x
        try:
            layers, experts = w3x.layers(), w3x.experts_gib()
        except ValueError as error:
            raise SystemExit(f'--w3x: {error}') from None
        print(json.dumps({'w3x': f'{len(layers)} of {w3x.LAYERS} expert layers 3-bit from {os.environ["PAITON_INK2_W3X"]}: '
                                 f'{experts:.2f} GiB of experts on the card instead of {EXPERTS_GIB}'}), flush=True)
    if not args.download_only and args.dry_run is None and (problem := gpu_problem()):
        raise SystemExit(problem)  # before the download and before vLLM: its own error names something else
    free = None if args.download_only else args.dry_run if planned else card_free_gib()
    kv = args.kv_cache or os.environ.get('PAITON_INK2_KV', KV_CACHE)
    # the switch counts the real expert bytes: smaller 3-bit experts leave the same room for the rest
    # it also counts the 32 GB start this card would get: that start's prompt step (FULL_CHUNK, the --fast set, the
    # 3-bit image's fast set, or PAITON_INK2_PREFILL_CHUNK as command() reads it) and its allocator cap
    start = W3_FAST if w3_image else FAST if args.fast else {}
    fit = dict(chunk=int(os.environ.get('PAITON_INK2_PREFILL_CHUNK') or start.get('PAITON_INK2_PREFILL_CHUNK', FULL_CHUNK)),
               cap_gib=int(os.environ.get('PAITON_VRAM_HEADROOM_MIB', VRAM_HEADROOM_MIB)) / 1024)
    if free is not None and not all_experts_fit(free, drafter, kv, experts, **fit):  # before the download: a card that cannot serve stops here
        for flag, on in (('--fast', args.fast), ('--fp8-prefill', args.fp8_prefill)):
            if on:
                raise SystemExit(f'{flag} is for 32 GB cards; this card has {free:.1f} GiB free VRAM')
        if experts < EXPERTS_GIB:
            room = pool_gib(free - fit['cap_gib'], FIT_CONTEXT, fit['chunk'], drafter, True, kv)[0]
            need = free + experts - room
            raise SystemExit(f'--w3x: 3-bit experts need {need:.1f} GiB free VRAM '
                             f'(every expert on the card), this card has {free:.1f}; the expert pool does not take them')
        seqs = [a.split('=', 1)[1] if '=' in a else b for a, b in zip(extra, [*extra[1:], ''])
                if a.split('=', 1)[0].replace('_', '-') == '--max-num-seqs']
        if seqs and int(seqs[-1]) > 1:  # later arguments win in vLLM, so this would override the plan's 1
            raise SystemExit(f'--max-num-seqs {seqs[-1]}: a card that cannot hold every expert serves one request at a time '
                             f'(this card has {free:.1f} GiB free VRAM; its cache and expert pool are planned for one '
                             "request); more requests wait in vLLM's queue")
        disk = not args.host_cache_gib and (args.extend_cache == 'disk' or args.extend_cache == 'auto'
                                            and auto_tier(tier_limit_gib(EMBED_GIB + EXPERTS_GIB)) == 'disk')
        small, env, note = small_card(free, args.max_model_len or SMALL_CONTEXT, drafter, args.vision, kv,
                                      need_pool=args.dry_run is None, host=host, chunk=args.prefill_chunk, disk=disk)
        print(json.dumps({'card_profile': note}), flush=True)
        for name, value in env.items():
            os.environ.setdefault(name, value)  # `docker run -e` wins
        for name in POOL_LIBS:  # the image's default file moves to the 16 GB set; a path set with `docker run -e` stays
            if os.environ.get(name, '').startswith(LIB_DIR):
                os.environ[name] = POOL_LIB_DIR + os.environ[name][len(LIB_DIR):]
        extra = [*small, *extra]
    elif args.max_model_len:
        extra = ['--max-model-len', str(args.max_model_len), *extra]
    snapshot = '<checkpoint>' if args.dry_run is not None else prepare(args.offline, args.verify)
    draft_snapshot = None
    if drafter == 'dflash2':
        entry = LOCK['drafters']['dflash2']
        try:
            draft_snapshot = ('<DFlash2 drafter>' if args.dry_run is not None
                              else prepare(args.offline, args.verify, entry))
        except FileNotFoundError:
            if not args.offline:
                raise
            raise SystemExit(f'--offline: the DFlash2 drafter files ({entry["model"]} at {entry["revision"]}) are not in '
                             'the cache. Start once without --offline to download them (1.0 GB), or serve with '
                             '--drafter dspark or --no-drafter') from None
    if w3_download:
        try:
            folder = '<W3X folder>' if args.dry_run is not None else prepare(args.offline, args.verify, W3X_LOCK)
        except FileNotFoundError:
            if not args.offline:
                raise
            raise SystemExit(f'--offline: the 3-bit expert files ({W3X_LOCK["model"]} at {W3X_LOCK["revision"]}) are not '
                             'in the cache. Start once without --offline to download them '
                             f'({sum(item["bytes"] for item in W3X_LOCK["files"]) / 1e9:.1f} GB), or name a W3X folder '
                             'with --w3x DIR') from None
        os.environ['PAITON_INK2_W3X'] = str(folder)
        try:
            if args.dry_run is None and set(w3x.layers()) != set(W3X_LOCK['w3_layers']):
                raise ValueError('its manifest names other 3-bit layers than w3x.lock.json')
        except ValueError as error:
            raise SystemExit(f'{W3X_LOCK["model"]} ({folder}): {error}') from None
        print(json.dumps({'w3x': f'{len(W3X_LOCK["w3_layers"])} of {w3x.LAYERS} expert layers 3-bit from '
                                 f'{W3X_LOCK["model"]} at {W3X_LOCK["revision"][:12]} ({folder}): {experts:.2f} GiB of '
                                 f'experts on the card instead of {EXPERTS_GIB}'}), flush=True)
    if args.download_only:
        return
    if drafter == 'dflash2' and args.dry_run is None and not os.path.exists(os.environ.get(DFLASH2_SO, '')):
        raise SystemExit(f'--drafter dflash2: this image has no DFlash2 drafter library ({DFLASH2_SO})')
    os.environ['HF_HUB_OFFLINE'] = '1'
    if args.draft_cut is not None:
        os.environ['PAITON_INK2_DRAFT_CUT'] = str(args.draft_cut)
        extra = ['--no-async-scheduling', *extra]
    if args.int8_attention:
        os.environ['PAITON_INK2_PROJ'] = 'int8'
    if args.fp8_prefill:  # lossy opt-in (plugin native_ops.py): prompt steps above 128 tokens in 8 bits, *_fp8_gfx1201.so
        os.environ['PAITON_INK2_FP8_PREFILL'] = '1'
    if drafter == 'dflash2' and not w3_image and not os.environ.get('PAITON_INK2_EXPERT_POOL_GIB'):
        # 32 GB defaults since 29 Nov 2026, both exact: draft length from each request's acceptance (draft_policy.py)
        # and prompt-lookup drafts for replies that copy the context (lookup library); -e NAME=0 turns one off
        os.environ.setdefault('PAITON_INK2_DRAFT_POLICY', '1')
        os.environ.setdefault('PAITON_INK2_LOOKUP', '1')
    if args.kv_cache:
        os.environ['PAITON_INK2_KV'] = args.kv_cache
    # Defaults of the release; `docker run -e NAME=value` overrides one for a comparison. PAITON_INK2_HOST_EMBED=1: the
    # input embedding in 0.86 GiB of pinned host memory (exact; about 24K more context); -e PAITON_INK2_HOST_EMBED=0
    # keeps it on the card.
    for name, value in dict(PAITON_INKLING2='1', PAITON_INK2_EXPERTS='native', PAITON_INK2_OPS='native',
                            PAITON_INK2_STEP='native', PAITON_INK2_STEP_FLAGS='7', PAITON_INK2_LMHEAD='int8',
                            PAITON_INK2_DRAFT_LOGITS='int8', PAITON_INK2_KV=KV_CACHE,
                            PAITON_INK2_HOST_EMBED='1',
                            # after warm-up PyTorch may grow only to 1 GiB short of the free VRAM: without it sampled
                            # decode with growing prompts crept to 31.39 of 31.86 GiB (c15); 0 = off
                            PAITON_VRAM_HEADROOM_MIB=str(VRAM_HEADROOM_MIB),
                            # tvm_ffi's DLPack addon build fails on this image twice per start (about 7 s each on
                            # the 27B 0.32 images, plugin 67ddb9f); without it nothing else changes
                            TVM_FFI_DISABLE_TORCH_C_DLPACK='1').items():
        os.environ.setdefault(name, value)
    policy = os.environ.get('PAITON_INK2_DRAFT_POLICY') == '1'
    if policy and os.environ.get('PAITON_INK2_DRAFTS_1'):
        print(json.dumps({'note': 'PAITON_INK2_DRAFTS_1 has no effect while the draft policy is on (32 GB default); '
                                  'PAITON_INK2_DRAFT_POLICY=0 turns the policy off'}), flush=True)
    for name, value in (W3_FAST if w3_image else FAST if args.fast else {}).items():
        if not (policy and name == 'PAITON_INK2_DRAFTS_1'):  # the policy sizes the drafts per request instead
            os.environ.setdefault(name, value)
    # the lossy settings are named too when `docker run -e` sets them on the main image (PAITON_INK2_PROJ only here)
    fast = {name: os.environ[name] for name in (*FAST, 'PAITON_RUNNER_GLUE_ACCEPT', *(('PAITON_INK2_PROJ',) if w3_image else ()),
                                                *FAST_PATHS) if os.environ.get(name)}
    for name, top in WHOLE.items():  # the glue checks its own setting
        value = fast.get(name, '1')
        if not value.isdigit() or not 1 <= int(value) <= top:
            raise SystemExit(f'{name}={value}: a whole number from 1' + (f' to {top}' if top < math.inf else ''))
    if fast:  # one line names every fast setting that is on, whether from --fast, the 3-bit image or `docker run -e`
        print(json.dumps({'fast_profile': fast, **({'image': 'w3: 3-bit experts, fast set, relaxed acceptance, 8-bit '
                                                             'attention rows (not exact)'} if w3_image else {})}), flush=True)
    pinned = ((EMBED_GIB if os.environ['PAITON_INK2_HOST_EMBED'] == '1' else 0.0)
              + (EXPERTS_GIB if os.environ.get('PAITON_INK2_EXPERT_POOL_GIB') else 0.0))
    if args.host_cache_gib or args.extend_cache:
        tier, note = tier_settings(args.host_cache_gib, args.extend_cache, pinned)  # after the PAITON_INK2 settings: disk key
        print(json.dumps({'cache_tier': note}), flush=True)
        extra = [*tier, *extra]
    elif not os.environ.get('PAITON_INK2_EXPERT_POOL_GIB') and (hint := tier_hint(pinned)):
        print(json.dumps({'cache_tier': hint}), flush=True)
    if args.api_key:
        os.environ['VLLM_API_KEY'] = args.api_key
    argv = command(snapshot, args.host, extra, drafter, draft_snapshot)
    print(json.dumps({'command': argv}), flush=True)
    # the serve log shows the variant a run used (cache format, host embedding, ...)
    print(json.dumps({'environment': {k: v for k, v in sorted(os.environ.items()) if k.startswith(('PAITON_', 'HSA_', 'TVM_FFI_'))}}),
          flush=True)
    if args.dry_run is not None:
        return
    os.execv(sys.executable, argv)


if __name__ == '__main__':
    main()
