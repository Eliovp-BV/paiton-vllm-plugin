"""Paiton Muse-Glimmer-1.5-30B on one AMD Radeon AI PRO R9700: fetch and check the pinned weights, then start vLLM.

The defaults are the measured release mode: one of the two weight sets (--weights, see --help for the default), up to 16 requests, and the drafter when the settings line shows a draft table. Options that change this are
listed in --help; anything else is refused, because it was not measured. No video. The published
sizes are for a card that no other program uses; with less free card memory the KV cache and the context get smaller.
"""
import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
import zlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAME = 'Paiton Muse-Glimmer-1.5-30B'
HERE = Path(__file__).resolve().parent
READY = Path('/tmp/paiton-ready')
SEED = '/opt/paiton/cache-seed'  # compile caches of the default command, one folder per weight set
DEV, SYSFS = Path('/dev'), Path('/sys')
R9700_PCI = ('0x1002', '0x7551')
RESERVE = 256 << 20  # card memory left free next to other programs
# Options of our other launchers that this version does not have, with the line the user gets
NOT_HERE = {
    '--kv-host': 'not in this version; --kv fp8 is the longest context',
    '--extend-cache': 'not in this version; idle conversations stay in the KV cache of the card',
    '--tp': 'not in this version; it runs on one card',
    '--vision': 'not in this version; it takes text only',
    '--fast-prefill': 'not in this version; there is one way to read prompts',
    '--exact-prefill': 'not in this version; there is one way to read prompts',
    '--low-ram': 'not needed; this model keeps no tables in host RAM',
    '--thinking': 'this model always thinks; set reasoning_effort (low, medium, high, xhigh) in the request',
}
FILLER = 'The quick brown fox jumps over the lazy dog while the river runs past the old mill. '


def bounded(name, low, high):
    def parse(value):
        try:
            n = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f'{name} must be an integer')
        if not low <= n <= high:
            raise argparse.ArgumentTypeError(f'{name} must be between {low:,} and {high:,} (validated range)')
        return n
    return parse


def host_names(value):
    """The hosts of --picture-hosts as vLLM compares them: small letters, the whole name, no port. There is no value for 'every host'."""
    hosts = value.lower().split(',')
    if not all(re.fullmatch(r'[a-z0-9]([a-z0-9.-]*[a-z0-9])?', h) for h in hosts):
        raise argparse.ArgumentTypeError('host names separated by commas, for example images.example.com,cdn.example.com; no http://, port, path or *')
    return hosts


# --without: what can be switched off to look for the cause of a problem. Each entry also switches off what needs it: tree drafts need the native sampler and step kernels.
WITHOUT = {
    'drafter': {'DRAFTER': 'vllm', 'TREE': '0'},
    'tree': {'TREE': '0'},
    'prompt-attention': {'PFATTN': '0'},
    'native-step': {'STEP': 'vllm', 'TREE': '0'},
    'native-sampler': {'SAMPLER': 'stock', 'TREE': '0'},
    'native-streaming': {'STREAM': 'vllm'},
    'read-ahead': {'READAHEAD_ONE': '0'},   # the form on the step's own hardware queue
}
FIXED = {n: 'cannot be switched off: the weight files hold the 8-bit embedding only, and it runs in the fused layer' for n in ('fused-layer', 'int8-embedding')}


def variable(k):
    return k if k.startswith('GPU_') else f'PAITON_GLIMMER_{k}'


def shipped_profile(folder=None):
    """engine-profile.json with choices.json over it: which weight set starts without a flag, and for which sets the read-ahead is on. These two lie in the image's last layer, beside the names of the
    weight repositories, so that they can change without touching anything that was tested."""
    folder = folder or HERE
    profile, choices = (json.loads((folder / n).read_text()) for n in ('engine-profile.json', 'choices.json'))
    off = {variable(k): v for k, v in WITHOUT['read-ahead'].items()}
    weights = {k: v if choices['read_ahead'][k] else {**v, 'environment': {**v.get('environment', {}), **off}} for k, v in profile['weights'].items()}
    return {**profile, 'weights': weights, 'weights_default': choices['weights_default']}


def for_weights(profile, name):
    """The engine profile of one weight set: the common values, with the set's own ones over them (one level deep, so a set names only what differs)."""
    own = profile['weights'][name]
    return {**profile, **{k: {**profile[k], **v} if isinstance(v, dict) and isinstance(profile.get(k), dict) else v for k, v in own.items() if k != 'label'}}


def without_parts(value):
    names = value.split(',')
    for n in names:
        if n not in WITHOUT:
            raise argparse.ArgumentTypeError(f'{n} {FIXED[n]}' if n in FIXED else f'{n!r}: choose from {", ".join(WITHOUT)}')
    return names


def library_hashes(folder):
    """{file: first 8 digits of its sha256} of the native libraries, for the settings line."""
    return {p.name: file_sha256(p)[:8] for p in sorted(Path(folder).glob('*.so'))}


def open_values(value, path=''):
    """Paths of every value that is still 'TBD'."""
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in open_values(v, f'{path}.{k}' if path else k)]
    return [path] if value == 'TBD' else []


# ---- weights
def file_sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify(folder, spec, stamp):
    """Sizes on every start; sha256 of every file once, then again whenever a file's size or mtime changes."""
    seen = json.loads(stamp.read_text()) if stamp.is_file() else {}
    now = {}
    for name, want in spec['files'].items():
        p = folder / name
        if not p.is_file() or p.stat().st_size != want['bytes']:
            raise SystemExit(f'Missing or wrong-size weight file: {p} (expected {want["bytes"]:,} bytes)')
        key = f'{p.stat().st_size}:{p.stat().st_mtime_ns}'
        if seen.get(name) != [key, want['sha256']]:
            print(f'Checking {name}...', flush=True)
            if file_sha256(p) != want['sha256']:
                raise SystemExit(f'Checksum mismatch: {p}')
        now[name] = [key, want['sha256']]
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(now))


def fetch(spec, cache, offline):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
    size = sum(f['bytes'] for f in spec['files'].values()) / 1e9
    print(f"Weights {spec['repository']} at {spec['revision']} ({size:.1f} GB, downloaded once)...", flush=True)
    try:
        return Path(snapshot_download(repo_id=spec['repository'], revision=spec['revision'],
                                      allow_patterns=list(spec['files']), cache_dir=str(cache / 'hub'),
                                      local_files_only=offline, max_workers=4))
    except (RepositoryNotFoundError, RevisionNotFoundError):
        raise SystemExit(f"{spec['repository']} at {spec['revision']} is not on Hugging Face, or not public.")


# ---- card
def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _sysfs_device(node, sysfs):
    try:
        st = node.stat()
        if stat.S_ISCHR(st.st_mode):  # follows the real device even if docker renamed the node path
            p = sysfs / 'dev' / 'char' / f'{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}' / 'device'
            if p.is_dir():
                return p
    except OSError:
        pass
    return sysfs / 'class' / 'drm' / node.name / 'device'


def check_gpu(dev=None, sysfs=None):
    """The sysfs folder of the one card in the container (None on WSL2, which has no render nodes). Refuses to go on when it
    is not an R9700 (PCI 1002:7551) or when there are several. Does not start HIP."""
    dri, sysfs = (dev or DEV) / 'dri', sysfs or SYSFS
    if not dri.is_dir() and ((dev or DEV) / 'dxg').exists():
        return None
    nodes = sorted(dri.glob('renderD*')) if dri.is_dir() else []
    bad = [] if nodes else [f'no render node under {dri}']
    for node in nodes:
        d = _sysfs_device(node, sysfs)
        ids = tuple((_read(d / k) or '').lower() for k in ('vendor', 'device'))
        if ids != R9700_PCI:
            bad.append(f'{node} is PCI {ids[0] or "?"}:{ids[1] or "?"}')
    if bad:
        raise SystemExit(f'{"; ".join(bad)}: this image needs an AMD Radeon AI PRO R9700 (PCI 1002:7551).\n'
                         'Render node numbers can change after a reboot: start the server with run-muse-glimmer.sh, which '
                         'finds the card by its PCI id.')
    if len(nodes) > 1:
        raise SystemExit(f'{len(nodes)} cards in the container: this version runs on one. Pass one render node with --device, '
                         'or use run-muse-glimmer.sh --gpu N.')
    return d


def card_fit(card, util, least, graphs=0.0):
    """(share of the card vLLM may use, GiB that is or None for the release share). The release share when it is free; else
    what is free now, less RESERVE, so that a card that also drives a desktop starts with a smaller KV cache. vLLM does not count
    its captured graphs (`graphs` GiB) in the share, so they come on top. Prints the free memory and stops when less than `least` GiB are free."""
    try:
        total, used = (int((card / f'mem_info_vram_{k}').read_text()) for k in ('total', 'used'))
    except (OSError, ValueError, TypeError):  # WSL2: nothing to read
        print('[paiton.card] free card memory: not known on this system', flush=True)
        return util, None
    free, gib = total - used, 2**30
    print(f'[paiton.card] {free / gib:.1f} of {total / gib:.1f} GiB of card memory free', flush=True)
    if free < least * gib:
        raise SystemExit(f'Not enough card memory: {free / gib:.1f} GiB free, this model needs at least {least} GiB. '
                         f'Other programs hold {used / gib:.1f} GiB; close them or use another card.')
    if free >= util * total + graphs * gib:
        return util, None
    util = int((free - RESERVE - graphs * gib) / total * 100) / 100
    print(f'[paiton.card] this server uses {util:.0%} of the card, so its KV cache is smaller than the published one', flush=True)
    return util, util * total / gib


def context_fits(profile, kv, room_gib, length, extra_gib):
    """Whether a conversation of `length` tokens fits beside the server in `room_gib`, with a tenth to spare. Sizes measured on the R9700, 22 Dec 2026."""
    c = profile['card']
    return room_gib - c['server_gib'] - extra_gib >= 1.1 * (length * c['bytes_per_token'][kv] / 2**30 + c['conversation_gib'])


def host_ram_gib(read=lambda p: Path(p).read_text()):
    """RAM this container can use, in GiB: MemAvailable, at most the cgroup limit minus its use; None if unknown."""
    vals = []
    try:
        vals.append(int(re.search(r'MemAvailable:\s+(\d+)', read('/proc/meminfo'))[1]) / 2**20)
        limit = read('/sys/fs/cgroup/memory.max').strip()
        if limit != 'max':
            vals.append((int(limit) - int(read('/sys/fs/cgroup/memory.current'))) / 2**30)
    except (OSError, ValueError, TypeError):
        pass
    return min(vals) if vals else None


# ---- compile cache
def runtime_cache(cache, name, seeded, dry_run, root=None):
    """The compile-cache folder of this start. Its name holds what vLLM's own cache key leaves out: weight set, KV format, the
    image's version (cache-version: plugin, libraries, settings, vLLM) and any variable the caller changed. So another image or
    another setting never loads these graphs (pictures have a folder of their own). With compile_seed in the engine profile a new folder starts as a copy of
    the seed in the image (copy, then rename: a second process sees nothing or all of it). Folders of other images stay; they can be deleted.
    PAITON_CACHE_SEED=off starts empty."""
    root = root if root is not None else os.environ.get('PAITON_CACHE_SEED', SEED)
    folder, seed = cache / 'runtime' / name, Path(root) / name
    state = 'warm' if folder.exists() else 'seeded' if seeded and str(root) != 'off' and seed.is_dir() else 'empty'
    if state == 'seeded' and not dry_run:
        tmp = folder.with_name(f'{name}.seed.{os.getpid()}')
        shutil.copytree(seed, tmp, symlinks=True)
        try:
            tmp.rename(folder)
        except OSError:  # another container was faster
            shutil.rmtree(tmp, ignore_errors=True)
    print(f'[paiton.cache] {folder}: {state}' + ('; this start compiles, later ones reuse it' if state == 'empty' else ''), flush=True)
    return {'XDG_CACHE_HOME': str(folder), 'VLLM_CACHE_ROOT': str(folder / 'vllm'),
            'TORCHINDUCTOR_CACHE_DIR': str(folder / 'inductor'), 'TRITON_CACHE_DIR': str(folder / 'triton')}


# ---- vLLM command
def capture_sizes(drafts, prompt_sizes, max_seqs):
    """One captured graph for the rows of every decode step the draft table can make (requests x (drafts + 1); one row per
    request without drafts), and for the measured prompt sizes. One list, so the table and the graphs cannot drift apart.
    A lone request with 31 drafts goes back to 15 on a long context (the plugin decides), so that step has a graph too."""
    steps = {n * (k + 1) for lo, hi, d in drafts or [[1, max_seqs, 0]] for n in range(lo, min(hi, max_seqs) + 1) for k in (d, min(d, 15))}
    return sorted(steps | set(prompt_sizes))


def draft_table(drafts, max_seqs):
    """The table cut at --max-num-seqs."""
    return [[lo, min(hi, max_seqs), d] for lo, hi, d in drafts if lo <= max_seqs]


def request(port, key, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json', **({'Authorization': f'Bearer {key}'} if key else {})})
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()


def served_length(port, key):
    """Context per request of the running server (vLLM's own number, also when it sized it itself)."""
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/models', headers={'Authorization': f'Bearer {key}'} if key else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)['data'][0]['max_model_len']


def wait_health(port, proc):
    """Until vLLM answers /health (or exits)."""
    while True:
        if proc.poll() is not None:
            raise SystemExit(proc.returncode)
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2)
            return
        except OSError:
            time.sleep(2)


def grey_png(side=280):
    """A small picture for the warm-up, as a data: URL (100 tokens)."""
    chunk = lambda k, d: struct.pack('>I', len(d)) + k + d + struct.pack('>I', zlib.crc32(k + d))  # noqa: E731
    return 'data:image/png;base64,' + base64.b64encode(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', side, side, 8, 0, 0, 0, 0))
                                                       + chunk(b'IDAT', zlib.compress((b'\0' + b'\x80' * side) * side)) + chunk(b'IEND', b'')).decode()


def warm_up(port, key, model, max_seqs, max_len, pictures=False):
    """Every request count the draft table knows, greedy and sampled, plus one prompt longer than a prefill chunk, so the
    first real requests do not wait for kernels that are prepared at their first use."""
    t0 = time.time()
    base = {'model': model, 'max_tokens': 48, 'ignore_eos': True}
    modes = ({'temperature': 0}, {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64})
    for n in range(1, max_seqs + 1):
        for mode in modes:
            bodies = [{**base, **mode, 'messages': [{'role': 'user', 'content': f'Count from {i} to {i + 40}.'}]}
                      for i in range(n)]
            with ThreadPoolExecutor(n) as pool:
                list(pool.map(lambda b: request(port, key, b), bodies))
    text = FILLER * min(640, (max_len - 1024) // 20)  # one FILLER is 18 to 19 tokens; about 12K tokens when they fit
    for mode in modes:
        request(port, key, {**base, **mode, 'max_tokens': 16,
                            'messages': [{'role': 'user', 'content': text + 'Summarise this.'}]})
        if pictures:
            request(port, key, {**base, **mode, 'max_tokens': 16, 'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': grey_png()}}, {'type': 'text', 'text': 'What is this?'}]}]})
    print(f'{NAME}: warm-up {time.time() - t0:.0f} s', flush=True)


class Parser(argparse.ArgumentParser):
    def error(self, message):  # one line instead of the whole usage text
        self.exit(2, f'{NAME}: {message} (see --help)\n')


def build_parser(profile):
    # no abbreviations: --weights-d must not pass for --weights-dir, and --vis must be refused like --vision
    ap = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument('--weights', choices=sorted(profile['weights']), default=profile['weights_default'],
                    help='weight set: ' + '; '.join(f'{k}: {v["label"]}' for k, v in sorted(profile['weights'].items())) + ' (default %(default)s)')
    ap.add_argument('--weights-dir', type=Path, help='a downloaded copy of the weight repository (skips that download)')
    ap.add_argument('--draft-dir', type=Path, help='a downloaded copy of the drafter repository (skips that download)')
    ap.add_argument('--cache', type=Path, default=Path('/models/cache'),
                    help='downloads, checksum record and compile caches (default /models/cache; mount a host folder)')
    ap.add_argument('--offline', action='store_true', help='use only what is already in --cache')
    ap.add_argument('--download-only', action='store_true', help='fetch and check the weights, then exit')
    ap.add_argument('--kv', choices=sorted(profile['kv_modes']), default=profile['kv_default'],
                    help='KV cache format of the global layers: fp8 (default, about twice the context) or bf16 (exact)')
    if profile['vision']:
        ap.add_argument('--vision', action='store_true', help=f'read pictures too, at most {profile["vision"]["pictures"]} a request; no video. The '
                        'picture part of the model takes memory from the KV cache')
        ap.add_argument('--picture-hosts', metavar='HOST[,HOST]', type=host_names,
                        help='with --vision: also open web addresses of pictures on these hosts. Without it a picture has to be in the request '
                             '(a data: URL), because an address in a request can point into your own network')
    lens, limits = profile['max_model_len'], profile['context_limit']
    top = max([v for v in limits.values() if v != 'TBD'] or [1048576])
    ap.add_argument('--max-model-len', type=bounded('--max-model-len', 4096, top),
                    help='context limit per request (' + ', '.join(f'default {v}, at most {limits[k]} with --kv {k}' for k, v in lens.items()) +
                         '; less when other programs hold memory of the card)')
    ap.add_argument('--max-num-seqs', type=bounded('--max-num-seqs', 1, profile['max_num_seqs']),
                    default=profile['max_num_seqs'], help='requests served at once (default %(default)s)')
    ap.add_argument('--prefix-cache', action=argparse.BooleanOptionalAction, default=profile['prefix_cache'],
                    help='a prompt that starts like an earlier one reuses the cached part')
    ap.add_argument('--without', metavar='PART[,PART]', type=without_parts, default=[],
                    help='switch parts of the native path off, to find the cause of a problem; not a measured setup: ' + ', '.join(WITHOUT))
    ap.add_argument('--fix-date', action='store_true',
                    help="keep today's date (UTC) in every prompt while this server runs. The model's prompt format holds the "
                         'current date, so without this a cached conversation is read again once after midnight UTC; with '
                         'it the model is told an old date on later days')
    ap.add_argument('--metrics', action='store_true',
                    help='every reply also says how many tokens it took, how many of them came from the prefix cache and how fast it ran, in a stream '
                         'too, for tools such as Llama-Swap; /load counts the requests that are running')
    ap.add_argument('--host', default='0.0.0.0', help='address the API listens on inside the container')
    ap.add_argument('--port', type=bounded('--port', 1, 65535), default=8000, help='API port (default 8000)')
    ap.add_argument('--api-key', default=os.environ.get('VLLM_API_KEY'),
                    help='require this key on API requests. The process list of the host shows command lines: run-muse-glimmer.sh '
                         'passes the key in the variable VLLM_API_KEY, which works here too')
    ap.add_argument('--no-warm-up', action='store_true', help='report ready without the start-up requests')
    ap.add_argument('--dry-run', action='store_true', help='print the settings and the vLLM command, start nothing')
    return ap


def main(argv=None, profile=None, locks=None):
    profile = profile or shipped_profile()
    if locks is None:   # what the files are, and, in a small file of its own (the image's last layer), where they are published
        names = json.loads((HERE / 'repositories.json').read_text())
        locks = {k: {**names[k], **v} for k, v in json.loads((HERE / 'checkpoint.lock.json').read_text())['models'].items()}
    ap = build_parser(profile)
    argv = sys.argv[1:] if argv is None else argv
    for flag in (x.split('=')[0] for x in argv):
        if flag in NOT_HERE and not (flag == '--vision' and profile['vision']):
            ap.error(f'{flag}: {NOT_HERE[flag]}')
    a = ap.parse_args(argv)
    profile = for_weights(profile, a.weights)
    if profile['vision'] and a.picture_hosts and not a.vision:
        ap.error('--picture-hosts needs --vision')
    limit, own_length = profile['context_limit'][a.kv], a.max_model_len is not None
    if not own_length:
        a.max_model_len = profile['max_model_len'][a.kv]
    elif limit != 'TBD' and a.max_model_len > limit:
        ap.error(f'--max-model-len: at most {limit:,} with --kv {a.kv}')

    if 'drafter' in a.without:
        profile = {**profile, 'drafts': [], 'drafts_chain': []}
    locks = {k: v for k, v in locks.items() if k == a.weights or k == 'draft' and profile['drafts']}  # the chosen set alone; no drafts: nothing to download for them
    unset = open_values({'profile': profile, 'lock': locks})
    dirs = {k: a.draft_dir if k == 'draft' else a.weights_dir for k in locks}
    if a.draft_dir and 'draft' not in locks:
        print(f'{NAME}: --draft-dir is not used: this version runs without a drafter', flush=True)
    if all(dirs.values()):  # every folder given: nothing is downloaded, so the pins are not needed
        unset = [p for p in unset if not p.startswith('lock.')]
    if unset and not a.dry_run:
        raise SystemExit('This build is not a release: no value yet for ' + ', '.join(unset))

    util = profile['arguments']['--gpu-memory-utilization']
    if profile['vision'].get('card_share') and a.vision:   # a server with pictures holds a little more beside its share
        util = profile['vision']['card_share'][a.weights]
    if a.dry_run:
        dirs = {k: v or Path(f'/models/{k}') for k, v in dirs.items()}
    else:
        a.cache.mkdir(parents=True, exist_ok=True)
        for k, given in dirs.items():
            dirs[k] = given.resolve() if given else fetch(locks[k], a.cache, a.offline)
            if locks[k]['files']:
                verify(dirs[k], locks[k], a.cache / 'verified' / f"{locks[k]['repository'].replace('/', '--')}.json")
            else:
                print(f'{NAME}: this build pins no checksums for {k}: not checked', flush=True)
        if a.download_only:
            print('Weights downloaded and checked.', flush=True)
            return 0
        tower = 4 if profile['vision'] and a.vision else 0
        util, room = card_fit(check_gpu(), float(util), profile['card_gib_min'] + tower, profile['card']['graphs_gib'])
        if room and not own_length and not context_fits(profile, a.kv, room, a.max_model_len, tower):
            a.max_model_len = -1  # vLLM takes the longest context that fits, and the server says how long that is
        have, wants = host_ram_gib(), profile['host_ram_gib'] if not tower else profile['vision'].get('host_ram_gib', profile['host_ram_gib'])
        if have is not None and have < wants:
            print(f'[paiton.ram] WARNING: {have:.1f} GiB of host RAM free, this server needs about {wants}', flush=True)

    environment, vision = profile['environment'], bool(profile['vision']) and a.vision
    opts = {**profile['arguments'], **profile['kv_modes'][a.kv],
            '--gpu-memory-utilization': str(util), '--max-model-len': str(a.max_model_len), '--max-num-seqs': str(a.max_num_seqs)}
    if vision:
        # a weight set can have its own picture code: what the 3-bit weights were tested with is vLLM's
        environment = {**environment, **profile['vision']['environment'], **profile['vision'].get('weights_environment', {}).get(a.weights, {})}
        del opts['--language-model-only']
        opts['--limit-mm-per-prompt'] = json.dumps({'image': profile['vision']['pictures']})
        # Do not tidy none.invalid away: without this option, or with an empty list, vLLM opens every address a request names, also inside
        # the user's network. .invalid is reserved, so no real host has that name.
        opts['--allowed-media-domains'] = a.picture_hosts or ['none.invalid']
    if not a.prefix_cache:
        del opts['--enable-prefix-caching'], opts['--prefix-cache-retention-interval']
        opts['--no-enable-prefix-caching'] = None
    # The tree's table may start with 31 drafts. Not with one seat: vLLM would then capture no graph for the 15 drafts of a long context.
    drafts = profile['drafts_chain'] if a.max_num_seqs == 1 else profile['drafts']
    table = draft_table(drafts, a.max_num_seqs)
    if table:   # never less than 15: vLLM reserves that many rows and one more, and the drafter's block of 8 or 16 rows must not reach beyond them
        opts['--speculative-config'] = json.dumps({**profile['speculative_config'], 'model': str(dirs['draft']), 'num_speculative_tokens':
                                                   max(15, *(d for *_, d in table)), 'num_speculative_tokens_per_batch_size': table})
    if profile['reasoning_config']:   # where this model's thinking starts and ends: thinking budgets and schemas need it
        opts['--reasoning-config'] = json.dumps(profile['reasoning_config'])
    opts['--compilation-config'] = json.dumps({'cudagraph_capture_sizes': capture_sizes(
        drafts, profile['prompt_graph_sizes'], a.max_num_seqs)})
    date = time.strftime('%Y-%m-%d', time.gmtime()) if a.fix_date else None
    if date:
        opts['--default-chat-template-kwargs'] = json.dumps({'current_date': date})
    if a.metrics:
        opts.update(dict.fromkeys(('--enable-prompt-tokens-details', '--enable-force-include-usage', '--enable-per-request-metrics', '--enable-server-load-tracking')))
    opts.update({'--host': a.host, '--port': str(a.port)})
    command = ['vllm', 'serve', str(dirs[a.weights]), *(x for k, v in opts.items() for x in ([k] if v is None else [k, *v] if isinstance(v, list) else [k, v]))]

    # The image sets none of the profile's names (checks/check_image.py), so one that is already set came from the caller.
    off = {variable(k): v for n in a.without for k, v in WITHOUT[n].items()}
    off = {k: v for k, v in off.items() if environment.get(k) != v}
    caller = {k: os.environ[k] for k in environment if k in os.environ and os.environ[k] != environment[k]}
    for text, names in ((f'--without {",".join(a.without)}', off), ('caller override', caller)):
        if names:
            print(f'[paiton.env] {text}, not a measured mode: ' + ', '.join(f'{k}={v} (release {environment[k]})' for k, v in sorted(names.items())), flush=True)
    caller = {**off, **caller}
    name = f"{a.weights}-{a.kv}{'-vision' if vision else ''}-{_read(HERE / 'cache-version') or 'dev'}"
    if caller:
        name += '-own-' + hashlib.sha256(json.dumps(caller, sort_keys=True).encode()).hexdigest()[:8]
    env = {**os.environ, **environment, **caller, 'PAITON_GLIMMER_DIR': str(dirs[a.weights] / 'trunk'),
           **runtime_cache(a.cache, name, profile['compile_seed'] and a.kv == profile['kv_default'] and not caller and not vision, a.dry_run),
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    if a.api_key:
        env['VLLM_API_KEY'] = a.api_key  # not on the command line, where every user of the host can read it

    print(f"[paiton.weights] {a.weights}: {profile['weights'][a.weights]['label']}, {locks[a.weights]['repository']} at {locks[a.weights]['revision']}"
          + (f', from the folder {a.weights_dir}' if a.weights_dir else ''), flush=True)
    if vision:
        code = env.get('PAITON_GLIMMER_VISION', 'stock')
        print(f"[paiton.pictures] {a.weights}: pictures are read by {'vLLM' if code == 'stock' else 'Paiton'}'s picture code (PAITON_GLIMMER_VISION={code})", flush=True)
    print(f'{NAME} release settings: ' + json.dumps({
        'weights': a.weights, 'kv': a.kv, 'max_model_len': a.max_model_len, 'max_num_seqs': a.max_num_seqs, 'drafts': table or 'off',
        'pictures': profile['vision']['pictures'] if vision else 'off', 'prefix_cache': a.prefix_cache, 'prompt_date': date or 'today (UTC)',
        'card_share': util, 'version': _read(HERE / 'cache-version') or 'dev', 'switches': {k[15:]: env[k] for k in sorted(environment) if k.startswith('PAITON_GLIMMER_') and k != 'PAITON_GLIMMER_LIB_DIR'},
        'libraries': library_hashes(env['PAITON_GLIMMER_LIB_DIR'])}), flush=True)
    if a.dry_run:
        if unset:
            print('no value yet: ' + ', '.join(unset))
        print(shlex.join(command))
        return 0
    READY.unlink(missing_ok=True)
    proc = subprocess.Popen(command, env=env)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, _f: proc.send_signal(s))
    wait_health(a.port, proc)
    length = served_length(a.port, a.api_key)
    if a.max_model_len == -1:
        print(f'{NAME}: context limit on this card right now: {length:,} tokens. The usual limit is {profile["max_model_len"][a.kv]:,}, but other programs hold memory of the card. '
              'A longer prompt gets an error (HTTP 400).', flush=True)
    else:
        print(f'{NAME}: context limit: {length:,} tokens per request', flush=True)
    if not a.no_warm_up:
        warm_up(a.port, a.api_key, profile['arguments']['--served-model-name'], a.max_num_seqs, length, pictures=vision)
    READY.write_text(str(a.port))
    print(f'{NAME}: ready on port {a.port}', flush=True)
    return proc.wait()


if __name__ == '__main__':
    sys.exit(main())
