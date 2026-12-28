"""Paiton Muse-Glimmer-1.5-30B on one AMD Radeon AI PRO R9700: fetch and check the pinned weights, then start vLLM.

The defaults are the measured release mode: one of the two weight sets (--weights, see --help for the default), up to 16 requests, and the drafter when the settings line shows a draft table. Options that change this are
listed in --help; anything else is refused, because it was not measured. No video. The published
sizes are for a card that no other program uses; with less free card memory the KV cache and the context get smaller.
"""
import argparse
import base64
import contextlib
import errno
import fcntl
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
    '--enable-lora': 'LoRA adapters are not supported: the Paiton kernels run the packed weights directly',
    '--lora-modules': 'LoRA adapters are not supported: the Paiton kernels run the packed weights directly',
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


def folder(value):
    if not value.strip():   # Path('') is the current folder: "$CACHE" with the variable not set
        raise argparse.ArgumentTypeError('needs the name of a folder, it is empty')
    return Path(value)


def host_names(value):
    """The hosts of --picture-hosts as vLLM compares them: small letters, the whole name, no port. There is no value for 'every host'."""
    hosts = value.lower().split(',')
    if not all(re.fullmatch(r'[a-z0-9]([a-z0-9.-]*[a-z0-9])?', h) for h in hosts):
        raise argparse.ArgumentTypeError('host names separated by commas, for example images.example.com,cdn.example.com; no http://, port, path or *')
    return hosts


# --without: what can be switched off to look for the cause of a problem. Each entry also switches off what needs it: tree drafts need the native sampler and step kernels.
WITHOUT = {
    'drafter': {'DRAFTER': 'vllm', 'DRAFTER_HEAD': 'shared', 'TREE': '0', 'DRAFTER_WIDE64_V2': '0', 'DRAFTER_WIDE32': '0', 'DRAFTER_ORDER2': '0', 'DRAFT_NOISE': '0'},
    'tree': {'TREE': '0', 'DRAFTER_WIDE64_V2': '0', 'DRAFTER_WIDE32': '0', 'DRAFTER_ORDER2': '0', 'DRAFT_NOISE': '0'},
    'prompt-attention': {'PFATTN': '0'},
    'native-step': {'STEP': 'vllm', 'TREE': '0', 'DRAFTER_WIDE64_V2': '0', 'DRAFTER_WIDE32': '0', 'DRAFTER_ORDER2': '0', 'DRAFT_NOISE': '0'},
    'native-sampler': {'SAMPLER': 'stock', 'TREE': '0', 'DRAFTER_WIDE64_V2': '0', 'DRAFTER_WIDE32': '0', 'DRAFTER_ORDER2': '0', 'DRAFT_NOISE': '0'},
    'native-streaming': {'STREAM': 'vllm'},
    'read-ahead': {'READAHEAD_ONE': '0', 'READAHEAD_ATTN': '0', 'READAHEAD_64': '0', 'END_READ': '0'},   # the form on the step's own hardware queue
}
FIXED = {n: 'cannot be switched off: the weight files hold the 8-bit embedding only, and it runs in the fused layer' for n in ('fused-layer', 'int8-embedding')}


def variable(k):
    return k if k.startswith('GPU_') else f'PAITON_GLIMMER_{k}'


def shipped_profile(folder=None):
    """engine-profile.json with choices.json over it: which weight set starts without a flag, and for which sets the read-ahead is on. These two lie in the image's last layer, beside the names of the
    weight repositories, so that they can change without touching anything that was tested."""
    folder = folder or HERE
    profile, choices = (json.loads((folder / n).read_text()) for n in ('engine-profile.json', 'choices.json'))
    off = {'PAITON_GLIMMER_READAHEAD_ONE': '0'}
    all_off = {variable(k): v for k, v in WITHOUT['read-ahead'].items()}   # a second folder sets more of it, and one part without the other does not start
    weights = {k: v if choices['read_ahead'][k] else {**v, 'environment': {**v.get('environment', {}), **off}} for k, v in profile['weights'].items()}
    forms = {k: v if choices['read_ahead'][k] else {**v, 'environment': {**v['environment'], **all_off}} for k, v in profile.get('forms', {}).items()}
    return {**profile, 'weights': weights, **({'forms': forms} if forms else {}), 'weights_default': choices['weights_default']}


def for_weights(profile, name):
    """The engine profile of one weight set: the common values, with the set's own ones over them (one level deep, so a set names only what differs)."""
    own = profile['weights'][name]
    return {**profile, **{k: {**profile[k], **v} if isinstance(v, dict) and isinstance(profile.get(k), dict) else v for k, v in own.items() if k != 'label'}}


MANIFEST = 'trunk/w3rot-manifest.json'


def other_form(profile, name, folder):
    """The second form of a weight set (profile['forms']) when the given folder is one: its manifest says so, and verify() then checks every file of that form. Any other folder has to be the published set."""
    form, file = profile.get('forms', {}).get(name), folder and folder / MANIFEST
    return form if form and file and file.is_file() and file_sha256(file) == form['files'][MANIFEST]['sha256'] else None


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


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):  # some network and shared disks have no fsync, or none for folders
            raise
    finally:
        os.close(fd)


def save(path, value):
    """Into a side file, onto the disk, then renamed: a power cut leaves the old record or the new one, never half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    side = path.with_name(f'{path.name}.{os.urandom(4).hex()}')
    try:
        side.write_text(json.dumps(value))
        sync(side)
        side.replace(path)
    except OSError:
        side.unlink(missing_ok=True)
        raise
    sync(path.parent)


def saved(path):
    """What save() wrote; {} without a file, None if it cannot be read, as a power cut could leave it in earlier versions."""
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except ValueError:
        return None
    return value if isinstance(value, dict) and all(isinstance(v, list) and len(v) == 2 for v in value.values()) else None


@contextlib.contextmanager
def cache_errors(cache):
    """A folder that is full, read-only or somebody else's ends the start with one line."""
    try:
        yield
    except OSError as e:
        raise SystemExit(f'{NAME}: {e.strerror or e}: {e.filename or cache}. The server has to read its weights and to write to its cache folder {cache}.')


def verify(folder, spec, stamp):
    """Sizes on every start; sha256 of every file once, then again whenever a file's size or mtime changes."""
    seen = saved(stamp)
    if seen is None:
        print(f'The record of checked weights {stamp} cannot be read; checking the weights again.', flush=True)
        seen = {}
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
            sync(p)  # a new download may still be in memory only; the record must not reach the disk first
        now[name] = [key, want['sha256']]
    if now != seen:
        save(stamp, now)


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
    except Exception as e:  # full, read-only, no network: each download library has its own class for it
        if offline and type(e).__name__ == 'LocalEntryNotFoundError':   # nothing was tried on the network: say the way out
            what = f"The new {spec['set'].replace('bit', '-bit')} weights ({spec['revision']})" if 'earlier' in spec else f"The weights {spec['repository']} at {spec['revision']}"
            old = (cache / 'hub' / f"models--{spec['repository'].replace('/', '--')}" / 'refs' / spec.get('earlier', '-')).is_file()
            raise SystemExit(f"{what} are not on this PC yet. Start once without --offline to download them."[:-1] + (f", or start the earlier set with --weights {spec['earlier_name']}." if old and spec.get('earlier_name') else '.'))
        raise SystemExit(f"{NAME}: {spec['repository']} could not be downloaded to {cache}: {(str(e).strip() or type(e).__name__).splitlines()[0]}")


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


def check_cpu(read=lambda p: Path(p).read_text()):
    """ROCm's libraries end with an illegal instruction on a processor without AVX, and vLLM's log does not say why."""
    flags = re.search(r'^flags\s*:(.*)', read('/proc/cpuinfo'), re.M)
    if flags and 'avx' not in flags[1].split():
        raise SystemExit(f'{NAME}: this processor has no AVX, and ROCm, which drives the card, needs it. Intel Core since 2011, AMD FX and every Ryzen have it; '
                         'some Pentium, Celeron and Atom models do not. In a virtual machine, set the processor type to "host".')


def host_ram_gib(read=lambda p: Path(p).read_text()):
    """RAM this container can use, in GiB: MemAvailable, at most the cgroup limit minus its use without the file cache (a first download fills that); None if unknown."""
    vals = []
    try:
        vals.append(int(re.search(r'MemAvailable:\s+(\d+)', read('/proc/meminfo'))[1]) / 2**20)
        limit = read('/sys/fs/cgroup/memory.max').strip()
        if limit != 'max':
            files = sum(int(n) for n in re.findall(r'^(?:in)?active_file (\d+)', read('/sys/fs/cgroup/memory.stat'), re.M))
            vals.append((int(limit) - int(read('/sys/fs/cgroup/memory.current')) + files) / 2**30)
    except (OSError, ValueError, TypeError):
        pass
    return min(vals) if vals else None


PICTURE_CACHE = (4, 1)  # GiB of pictures vLLM keeps after reading them: its own default, and what is left for it with little RAM


def picture_ram(have, wants, least, own):
    """(GiB for the pictures of all requests together, GiB of vLLM's picture cache, the line that says why).
    `wants` is the least a server with pictures needs: itself, the small cache, and `least` for the pictures of all requests."""
    much, little = PICTURE_CACHE
    if own == 0:
        return 0, much, '[paiton.pictures] --picture-ram 0: no limit for the pictures of all requests together; many large ones at once can use up the host RAM.'
    have, server, cache = have or 0, wants - least, little
    if have >= server + much - little + 2 * least:
        server, cache = server + much - little, much
    room = own or max(least, int(have - server))
    return room, cache, (f"[paiton.pictures] host RAM: {have:.1f} GiB free, the server itself needs about {server}, {cache} of it to keep pictures it has read. The pictures of all "
                         f"requests together may use {room} GiB{' (--picture-ram)' if own else ''}; a request with pictures that does not fit waits for its turn, text does not wait.")


# ---- compile cache
MARKER = '.finished.json'
CACHE_BYTES = 1 << 30  # free disk space a start needs that compiles; a finished text cache takes about 150 MB on an R9700


def lock(f, how):
    """False if another server holds the lock, or if this disk has no file locks."""
    try:
        fcntl.flock(f, how)
        return True
    except OSError:
        return False


class CompileCache:
    """The compile-cache folder of one start. A start that was cut off leaves half-written files, and PyTorch loads those. So the folder counts
    only with its marker: every file with its checksum, written when the server was ready and the files were on the disk. Servers can
    share a folder: each holds the lock for as long as it runs, and only one that is alone cleans up. A start leaves a note until it is
    ready; while another start's note is there, that one still writes, or it was cut off, and there is no new marker."""

    def __init__(self, folder):
        locks = folder.parent.parent / 'locks'  # not beside the folder: the release's start_check.py wants one entry there
        for d in (folder.parent, locks):
            d.mkdir(parents=True, exist_ok=True)
        self.folder, self.known = folder, {}  # known: the files as last read
        self.note = folder / f'{MARKER}.start-{os.urandom(4).hex()}'
        self.used = open(locks / f'{folder.name}.lock', 'a')

    def files(self, synced=False):
        """name -> [size and mtime, sha256]; a file whose size and mtime are the marker's is not read again."""
        found = {}
        for p in sorted(self.folder.rglob('*')):
            try:
                if synced:
                    sync(p)
                if p.is_file() and not p.name.startswith(MARKER):
                    name, key = str(p.relative_to(self.folder)), f'{p.stat().st_size}:{p.stat().st_mtime_ns}'
                    old = self.known.get(name)
                    found[name] = old if old and old[0] == key else [key, file_sha256(p)]
            except FileNotFoundError:  # a temporary file, gone by now
                pass
        return found

    def open(self, seed=None):
        """Clean the folder if no other server uses it; returns its state."""
        alone = lock(self.used, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not alone:
            lock(self.used, fcntl.LOCK_SH)  # waits while the other start cleans up
        state = 'warm' if self.folder.exists() else 'empty'
        if alone and state == 'warm':
            self.known = saved(self.folder / MARKER) or {}
            now = self.files()
            if self.known and all(name in now and now[name][1] == old[1] for name, old in self.known.items()):
                for p in [self.folder / name for name in now.keys() - self.known.keys()] + [*self.folder.glob(MARKER + '.*')]:
                    p.unlink()  # written after the marker, perhaps only half
            else:
                shutil.rmtree(self.folder)
                self.known, state = {}, 'not finished' if now else 'empty'
        if state != 'warm':
            disk = shutil.disk_usage(self.folder.parent)
            free = disk.free
            if disk.total and free < CACHE_BYTES:  # some network disks report 0 of 0
                raise SystemExit(f'{NAME}: {self.folder.parent} has {free >> 20:,} MiB free, compiling needs {CACHE_BYTES >> 20:,} MiB.')
            if seed and alone:
                side = Path(f'{self.folder}.seed')
                shutil.rmtree(side, ignore_errors=True)
                shutil.copytree(seed, side, symlinks=True)
                side.rename(self.folder)
                state = 'seeded'
        lock(self.used, fcntl.LOCK_SH)  # before the note: the change of lock may let another start clean up in between
        self.folder.mkdir(exist_ok=True)
        self.note.touch()
        return state if alone else 'taken as it is, because another server uses it or this disk has no file locks'

    def finish(self):
        """The server is ready, or was stopped: write the marker."""
        try:
            self.note.unlink(missing_ok=True)
            if any(self.folder.glob(MARKER + '.start-*')):  # that start still writes; it makes the marker
                return
            self.known = self.files(synced=True)
            if self.known != saved(self.folder / MARKER) and not any(self.folder.glob(MARKER + '.start-*')):
                sync(self.folder)
                sync(self.folder.parent)
                save(self.folder / MARKER, self.known)
        except OSError as e:
            print(f'[paiton.cache] {self.folder}: {e.strerror}; the next start may compile again', flush=True)


def runtime_cache(cache, name, seeded, dry_run, root=None):
    """The compile-cache folder of this start, as vLLM's variables, and its CompileCache (None in a dry run). Its name holds what vLLM's own cache key leaves out: weight set, KV format, the
    image's version (cache-version: plugin, libraries, settings, vLLM) and any variable the caller changed. So another image or
    another setting never loads these graphs (pictures have a folder of their own). With compile_seed in the engine profile a new folder starts as a copy of
    the seed in the image. Folders of other images stay; they can be deleted. PAITON_CACHE_SEED=off starts empty."""
    root = root if root is not None else os.environ.get('PAITON_CACHE_SEED', SEED)
    folder, seed = cache / 'runtime' / name, Path(root) / name
    seed = seed if seeded and str(root) != 'off' and seed.is_dir() else None
    held = None if dry_run else CompileCache(folder)
    state = held.open(seed) if held else 'warm' if folder.exists() else 'seeded' if seed else 'empty'
    print(f'[paiton.cache] {folder}: ' + {'empty': 'empty; this start compiles, later ones reuse it',
          'not finished': 'the compile cache was not finished or is damaged, compiling again, about 3 minutes'}.get(state, state), flush=True)
    return {'XDG_CACHE_HOME': str(folder), 'VLLM_CACHE_ROOT': str(folder / 'vllm'),
            'TORCHINDUCTOR_CACHE_DIR': str(folder / 'inductor'), 'TRITON_CACHE_DIR': str(folder / 'triton')}, held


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
    revs = profile.get('weights_names', {})   # a set at one of its revisions, by name
    ap.add_argument('--weights', choices=sorted(profile['weights']) + sorted(revs), default=profile['weights_default'],
                    help='weight set: ' + '; '.join(f'{k}: {v["label"]}' for k, v in [*sorted(profile['weights'].items()), *sorted(revs.items())]) + ' (default %(default)s)')
    ap.add_argument('--weights-dir', type=folder, help='a downloaded copy of the weight repository (skips that download)')
    ap.add_argument('--draft-dir', type=folder, help='a downloaded copy of the drafter repository (skips that download)')
    ap.add_argument('--cache', type=folder, default=Path('/models/cache'),
                    help='downloads, checksum record and compile caches (default /models/cache; mount a host folder)')
    ap.add_argument('--offline', action='store_true', help='use only what is already in --cache')
    ap.add_argument('--download-only', action='store_true', help='fetch and check the weights, then exit')
    ap.add_argument('--kv', choices=sorted(profile['kv_modes']), default=profile['kv_default'],
                    help='KV cache format of the global layers: fp8 (default, about twice the KV cache) or bf16 (exact)')
    if profile['vision']:
        ap.add_argument('--vision', action='store_true', help=f'read pictures too, at most {profile["vision"]["pictures"]} a request; no video. The '
                        'picture part of the model takes memory from the KV cache')
        ap.add_argument('--picture-hosts', metavar='HOST[,HOST]', type=host_names,
                        help='with --vision: also open web addresses of pictures on these hosts. Without it a picture has to be in the request '
                             '(a data: URL), because an address in a request can point into your own network')
        if 'pictures_ram_gib' in profile['vision']:   # only an image whose plug-in has picture_ram.py says so
            ap.add_argument('--picture-ram', metavar='GIB', type=bounded('--picture-ram', 0, 4096),
                            help='with --vision: host RAM the pictures of all requests together may use (default: what is free at the start, less '
                                 "the server's own need). More pictures than that wait for their turn. 0: no limit")
    lens, limits = profile['max_model_len'], profile['context_limit']
    top = max([v for v in limits.values() if v != 'TBD'] or [1048576])
    ap.add_argument('--max-model-len', type=bounded('--max-model-len', 4096, top),
                    help='context limit per request (' + ', '.join(f'default {v}, at most {limits[k]} with --kv {k}' for k, v in lens.items()) +
                         ('; at most 524288 with --vision' if top > 524288 and profile['vision'] else '') +
                         ''.join('; at most %d with --weights %s' % (v['tested_to'], k) for k, v in sorted(revs.items()) if v.get('tested_to', top) < top) + '; less when other programs hold memory of the card)')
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
    revs = profile.get('weights_names', {})
    named = revs.get(a.weights)
    pin = named or revs.get(profile.get('weights_plain', {}).get(a.weights))   # the plain name starts the revision that weights_plain names
    a.weights = named['set'] if named else a.weights
    profile = for_weights(profile, a.weights)
    form = other_form(profile, a.weights, a.weights_dir)
    if named and a.weights_dir and bool(form) != named['form']:
        ap.error(f'--weights-dir: {a.weights_dir} is not the set that --weights names')
    if not a.weights_dir:   # no folder: the form is the set to download, when it names its revision
        form = next((f for f in (profile.get('forms', {}).get(a.weights),) if f and f.get('revision') and (pin or {'form': True})['form']), None)
    if form:
        profile = {**profile, **{k: {**profile[k], **v} if isinstance(v, dict) else v for k, v in form.items() if k in ('environment', 'card', 'card_gib_min')}}
        files = locks[a.weights]['files']
        if form.get('own_trunk'):   # a set with its own file names under trunk/: its list replaces the published names there, and nothing else may lie beside them
            files = {k: v for k, v in files.items() if not k.startswith('trunk/')}
            extra = sorted({f'trunk/{p.name}' for p in (a.weights_dir / 'trunk').iterdir()} - set(form['files'])) if a.weights_dir else []   # a download fetches the listed files only
            if extra:
                raise SystemExit(f'Unknown file in the weights folder: {a.weights_dir / extra[0]}')
        locks = {**locks, a.weights: {**locks[a.weights], 'files': {**files, **form['files']}, **({} if a.weights_dir else {'revision': form['revision'], 'earlier': locks[a.weights]['revision'], 'set': a.weights, 'earlier_name': next((k for k, v in revs.items() if v['set'] == a.weights and not v['form']), None)})}}
    if profile['vision'] and a.picture_hosts and not a.vision:
        ap.error('--picture-hosts needs --vision')
    pictures_least = profile['vision'].get('pictures_ram_gib')
    if pictures_least and a.picture_ram is not None and not a.vision:
        ap.error('--picture-ram needs --vision')
    limit, own_length = profile['context_limit'][a.kv], a.max_model_len is not None
    long = limit != 'TBD' and limit > 524288
    with_pictures = bool(long and profile['vision'] and getattr(a, 'vision', False))
    earlier = next((k for k, v in revs.items() if long and not form and v['set'] == a.weights and not v['form'] and v.get('tested_to')), None)   # an earlier revision that was run up to fewer tokens only
    if with_pictures or earlier:   # the limit that was tested there stays
        limit = 524288 if with_pictures else revs[earlier]['tested_to']
    if not own_length:
        a.max_model_len = profile['max_model_len'][a.kv]
    elif limit != 'TBD' and a.max_model_len > limit:
        ap.error(f'--max-model-len: at most {limit:,} with --kv {a.kv}' + (' and --vision' if with_pictures else f' and --weights {earlier}' if earlier else ''))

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
        util = form and form.get('vision_share') or profile['vision']['card_share'][a.weights]
    if a.dry_run:
        dirs = {k: v or Path(f'/models/{k}') for k, v in dirs.items()}
    else:
        check_cpu()   # before the download
        with cache_errors(a.cache):
            a.cache.mkdir(parents=True, exist_ok=True)
        for k, given in dirs.items():
            dirs[k] = given.resolve() if given else fetch(locks[k], a.cache, a.offline)
            if locks[k]['files']:
                with cache_errors(a.cache):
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
        if have is not None and round(have, 1) < wants:
            print(f'[paiton.ram] WARNING: {have:.1f} GiB of host RAM free, this server needs about {wants}', flush=True)
        if tower and pictures_least:
            pictures_gib, keeps, why = picture_ram(have, wants, pictures_least, a.picture_ram)
            print(why, flush=True)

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
        if pictures_least:
            opts['--middleware'] = 'paiton_glimmer.picture_ram.Turn'
    if not a.prefix_cache:
        del opts['--enable-prefix-caching'], opts['--prefix-cache-retention-interval']
        opts['--no-enable-prefix-caching'] = None
    # The tree's table may start with 31 drafts. Not when all seats lie in that range: the 15 drafts of a long context would have no graph, and the drafter refuses to start.
    drafts = profile['drafts_chain'] if a.max_num_seqs <= max((hi for _, hi, d in profile['drafts'] if d > 15), default=1) else profile['vision'].get('drafts', profile['drafts']) if vision and profile['drafts'] else profile['drafts']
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
    opts.update({'--host': a.host, '--port': str(a.port), '--h11-max-incomplete-event-size': '65536'})
    command = ['vllm', 'serve', str(dirs[a.weights]), *(x for k, v in opts.items() for x in ([k] if v is None else [k, *v] if isinstance(v, list) else [k, v]))]

    # The image sets none of the profile's names (checks/check_image.py), so one that is already set came from the caller.
    off = {variable(k): v for n in a.without for k, v in WITHOUT[n].items()}
    off = {k: v for k, v in off.items() if environment.get(k, v) != v}   # a name that this start does not set is off already
    caller = {k: os.environ[k] for k in environment if k in os.environ and os.environ[k] != environment[k]}
    for text, names in ((f'--without {",".join(a.without)}', off), ('caller override', caller)):
        if names:
            print(f'[paiton.env] {text}, not a measured mode: ' + ', '.join(f'{k}={v} (release {environment[k]})' for k, v in sorted(names.items())), flush=True)
    caller = {**off, **caller}
    name = f"{a.weights}{'-' + form['name'] if form else ''}-{a.kv}{'-vision' if vision else ''}-{_read(HERE / 'cache-version') or 'dev'}"
    if caller:
        name += '-own-' + hashlib.sha256(json.dumps(caller, sort_keys=True).encode()).hexdigest()[:8]
    with cache_errors(a.cache):
        folders, compiled = runtime_cache(a.cache, name, profile['compile_seed'] and a.kv == profile['kv_default'] and not caller and not vision, a.dry_run)
    env = {**os.environ, **environment, **caller, 'PAITON_GLIMMER_DIR': str(dirs[a.weights] / 'trunk'), **folders,
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    set_to = lambda **kw: all(env.get('PAITON_GLIMMER_' + k) == v for k, v in kw.items())   # only the caller's own variables can lead here
    if set_to(PREFILL='a4', TAIL='sampled'):
        ap.error('PAITON_GLIMMER_PREFILL=a4 needs PAITON_GLIMMER_TAIL=full')
    if set_to(LOOKUP='1', TREE='2'):
        ap.error('PAITON_GLIMMER_LOOKUP=1 needs PAITON_GLIMMER_TREE=1 or 0')
    wide = env.get('PAITON_GLIMMER_DRAFTER_WIDE', '0')
    if wide != '0' and set_to(DRAFTER_ROWS='needed'):   # until one run has shown both
        ap.error(f'PAITON_GLIMMER_DRAFTER_WIDE={wide} needs PAITON_GLIMMER_DRAFTER_ROWS=all, because the two have not been tested together')
    if vision and pictures_least and not a.dry_run:   # after the cache folder's name: compiled code does not depend on it
        env['PAITON_GLIMMER_PICTURE_RAM'] = str(pictures_gib << 30)
        command += ['--mm-processor-cache-gb', str(keeps)]
    if a.api_key:
        env['VLLM_API_KEY'] = a.api_key  # not on the command line, where every user of the host can read it

    print(f"[paiton.weights] {a.weights}: {form['label']}{'' if a.weights_dir else ', ' + locks[a.weights]['repository'] + ' at ' + locks[a.weights]['revision']}" if form else f"[paiton.weights] {a.weights}: {profile['weights'][a.weights]['label']}, {locks[a.weights]['repository']} at {locks[a.weights]['revision']}"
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
    compiled.finish()
    READY.write_text(str(a.port))
    print(f'{NAME}: ready on port {a.port}', flush=True)
    code = proc.wait()
    if code == 0:  # stopped, not crashed: what was compiled after the start counts too (with pictures there is some)
        compiled.finish()
    return code


if __name__ == '__main__':
    sys.exit(main())
