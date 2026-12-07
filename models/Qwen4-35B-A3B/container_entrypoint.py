"""Paiton Qwen4-35B-A3B on one AMD Radeon AI PRO R9700: fetch and check the pinned weights, then start vLLM.

The defaults are the measured release mode: 3-bit weights, our drafter on, fp8 KV pages, a context of 499,712 tokens
per request (262,144 with the 4-bit weights), up to 8 requests, thinking off unless a request turns it on. Options that change this are listed in --help;
anything else is refused, because it was not measured. --vision (opt-in) adds image input; see vision/vision.json.
"""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEW = Path('/models/view')  # the weight repo's config.json names this folder (quantization_config.view_dir)
READY = Path('/tmp/paiton-ready')
VISION = HERE / 'vision'  # --vision: settings (vision.json) and the image processor files the weight repos do not carry
SEED = '/opt/paiton/cache-seed'  # compile caches of the default commands, one folder per weight set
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
    if spec['revision'] == 'TBD':
        raise SystemExit('This build pins no weight revision: mount the weights and pass --weights-dir')
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
    print(f"Downloading {spec['repository']} at {spec['revision']} (about 42-45 GB once)...", flush=True)
    try:
        return Path(snapshot_download(repo_id=spec['repository'], revision=spec['revision'],
                                      allow_patterns=list(spec['files']), cache_dir=str(cache / 'hub'),
                                      local_files_only=offline, max_workers=4))
    except (RepositoryNotFoundError, RevisionNotFoundError):  # e.g. a weight set whose upload has not finished
        raise SystemExit(f"{spec['repository']} is not on Hugging Face yet, or not public. "
                         'Start with --weights 3bit or --weights 4bit, or try again later.')


def build_view(repo, vision=False):
    """The runtime reads one flat folder (FORMAT.md section 1): link the repository files under the served names."""
    view_dir = json.loads((repo / 'config.json').read_text()).get('quantization_config', {}).get('view_dir')
    if view_dir != str(VIEW):
        raise SystemExit(f'{repo / "config.json"}: quantization_config.view_dir is {view_dir!r}, this image needs {VIEW}')
    if VIEW.exists():
        for p in VIEW.iterdir():
            p.unlink()
    VIEW.mkdir(parents=True, exist_ok=True)
    links = {f'L{i:02d}.safetensors': f'layers/L{i:02d}.safetensors' for i in range(40)}
    links.update({'mtp-experts.safetensors': 'mtp/mtp-experts.safetensors',
                  'mtp-vision.safetensors': 'common/bf16-mtp-vision.safetensors', 'ple-e4m3': 'common/ple-e4m3'})
    for name in ('model.safetensors', 'manifest.json', 'config.json', 'generation_config.json', 'chat_template.jinja',
                 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        links[name] = name
    for name, rel in links.items():
        (VIEW / name).symlink_to(repo / rel)
    if vision:
        for name in ('preprocessor_config.json', 'video_preprocessor_config.json'):
            (VIEW / name).symlink_to(VISION / name)
    (VIEW / 'w3rot-manifest.json').write_text('{"note": "marker only"}\n')
    return VIEW


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def seed_id(root, weights):
    """Id of one weight set's shipped seed: a hash of its MANIFEST.sha256 lines (None without a manifest)."""
    manifest = Path(root) / 'MANIFEST.sha256'
    if not manifest.is_file():
        return None
    lines = [x for x in manifest.read_text().splitlines() if x.split('  ', 1)[-1].startswith(f'{weights}/')]
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()[:16] if lines else None


def runtime_cache(cache, weights, kv, default_kv, dry_run):
    """One compile-cache folder per weight set and KV format: the KV format is not part of vLLM's cache key. A new
    folder for the default KV format starts as a copy of the shipped seed (copy, then rename, so a second process sees
    nothing or all of it). A folder seeded by another image (an r1 folder after an upgrade, which would compile again
    and start with a smaller KV cache) is replaced by this image's seed; any other existing folder is not touched.
    Only this compile-cache folder changes: weights and other files in the cache folder stay. PAITON_CACHE_SEED=off
    starts a new folder empty and never replaces one."""
    folder = cache / 'runtime' / f'{weights}-{kv}'
    root = Path(os.environ.get('PAITON_CACHE_SEED', SEED))
    seed = root / weights
    use_seed = kv == default_kv and os.environ.get('PAITON_CACHE_SEED') != 'off' and seed.is_dir()
    sid = seed_id(root, weights) if use_seed else None
    state = 'warm' if folder.exists() else 'empty'
    if state == 'empty' and use_seed:
        state = 'seeded'
    elif state == 'warm' and sid and _read(folder / '.paiton-seed-id') != sid:
        state = 'reseeded'
    if state in ('seeded', 'reseeded') and not dry_run:
        tmp = folder.with_name(f'{folder.name}.seed.{os.getpid()}')
        shutil.copytree(seed, tmp, symlinks=True)
        (tmp / '.paiton-seed').write_text(f'{seed}\n')
        if sid:
            (tmp / '.paiton-seed-id').write_text(f'{sid}\n')
        if state == 'reseeded':
            old = folder.with_name(f'{folder.name}.old.{os.getpid()}')
            folder.rename(old)
            tmp.rename(folder)
            shutil.rmtree(old, ignore_errors=True)
        else:
            tmp.rename(folder)
    print(f'[paiton.cache] {folder}: {state}', flush=True)
    return {'XDG_CACHE_HOME': str(folder), 'VLLM_CACHE_ROOT': str(folder / 'vllm'), 'TRITON_CACHE_DIR': str(folder / 'triton'),
            'TORCHINDUCTOR_CACHE_DIR': str(folder / 'inductor'), 'AITER_ROOT_DIR': str(folder / 'aiter')}


def request(port, key, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json', **({'Authorization': f'Bearer {key}'} if key else {})})
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()


def test_image(pixels):
    """A PNG data URL of about `pixels` pixels (16:9, grey bars and a grid), made with the image's Pillow."""
    import base64
    import io
    from PIL import Image, ImageDraw
    w = int((pixels * 16 / 9) ** 0.5) // 32 * 32
    h = pixels // w // 32 * 32
    img = Image.new('RGB', (w, h), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    for x in range(0, w, 64):
        draw.line([(x, 0), (x, h)], fill=(200, 200, 200))
    for i, y in enumerate(range(16, h, 48)):
        draw.rectangle([16, y, 16 + (i * 97) % (w - 32), y + 24], fill=(40 + i * 13 % 200, 90, 160))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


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


def warm_up(port, key, proc, vision_pixels=0):
    """Every request count from 1 to 8, greedy and sampled, plus one prompt longer than a prefill chunk, so the first
    real requests at any count do not wait for kernels that are prepared at their first use."""
    t0 = time.time()
    base = {'model': 'qwen4', 'max_tokens': 48, 'ignore_eos': True}
    modes = ({'temperature': 0}, {'temperature': 0.7, 'top_p': 0.95, 'top_k': 20})
    for n in range(1, 9):
        for mode in modes:
            bodies = [{**base, **mode, 'messages': [{'role': 'user', 'content': f'Count from {i} to {i + 40}.'}]}
                      for i in range(n)]
            with ThreadPoolExecutor(n) as pool:
                list(pool.map(lambda b: request(port, key, b), bodies))
    for mode in modes:
        request(port, key, {**base, **mode, 'max_tokens': 16,
                            'messages': [{'role': 'user', 'content': FILLER * 160 + 'Summarise this.'}]})
    if vision_pixels:  # first image request at the cap and a small one: the tower's GEMM shapes are prepared at first use
        for px in (vision_pixels, 256 * 256):
            request(port, key, {**base, **modes[0], 'max_tokens': 8, 'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': test_image(px)}}, {'type': 'text', 'text': 'Describe this.'}]}]})
    print(f'Paiton warm-up: {time.time() - t0:.0f} s', flush=True)


def main():
    profile = json.loads((HERE / 'engine-profile.json').read_text())
    locks = json.loads((HERE / 'checkpoint.lock.json').read_text())['models']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', choices=sorted(locks), default='3bit',
                    help='weight set (default 3bit; the -lowrefusal sets refuse fewer requests)')
    ap.add_argument('--weights-dir', type=Path, help='a downloaded copy of the weight repository (skips the download)')
    ap.add_argument('--cache', type=Path, default=Path('/models/cache'),
                    help='downloads, checksum record and compile caches (default /models/cache; mount a host folder)')
    ap.add_argument('--offline', action='store_true', help='use only what is already in --cache')
    ap.add_argument('--download-only', action='store_true', help='fetch and check the weights, then exit')
    ap.add_argument('--kv', choices=sorted(profile['kv_modes']), default=profile['kv_default'],
                    help='KV page format: fp8 (default, about twice the context capacity) or bf16 (faster per step, '
                         'about half the capacity, so a lower default --max-model-len)')
    limits = {w: int(v['--max-model-len']) for w, v in profile['per_weights'].items()}
    kv_limits = profile.get('kv_default_max_model_len', {})
    ap.add_argument('--max-model-len', type=bounded('--max-model-len', 4096, max(limits.values())),
                    help='context limit per request (default and maximum: ' +
                         ', '.join(f'{limits[w]:,} with {w}' for w in sorted(limits)) + '; default with --kv ' +
                         '; '.join(f'{k}: ' + ', '.join(f'{v[w]:,} with {w}' for w in sorted(v)) for k, v in kv_limits.items()) + ')')
    ap.add_argument('--max-num-seqs', type=bounded('--max-num-seqs', 1, profile['max_num_seqs_validated']),
                    default=profile['max_num_seqs_validated'], help='requests served at once (default %(default)s)')
    ap.add_argument('--thinking', choices=('off', 'on'), default='off',
                    help='server default for requests that do not set enable_thinking (default off)')
    ap.add_argument('--host', default='0.0.0.0', help='address the API listens on inside the container')
    ap.add_argument('--port', type=bounded('--port', 1, 65535), default=8000, help='API port (default 8000)')
    ap.add_argument('--api-key', help='require this key on API requests')
    vis = json.loads((VISION / 'vision.json').read_text())
    ap.add_argument('--vision', action='store_true',
                    help='opt-in image input (OpenAI image_url content): the vision tower is loaded and its memory comes from '
                         'the KV pool; up to %d images per request, no video; context with --vision: ' % vis['max_images_per_request'] +
                         ', '.join(f"{v['--max-model-len']:,} with {w}" for w, v in sorted(vis['per_weights'].items())))
    ap.add_argument('--vision-max-pixels', type=bounded('--vision-max-pixels', 65536, vis['max_pixels']),
                    help=f"largest image after resizing, in pixels (default and maximum {vis['max_pixels']:,} = 3840x2160); "
                         'larger images are scaled down, a lower value saves time and memory per image')
    ap.add_argument('--no-warm-up', action='store_true',
                    help='report ready without the start-up requests (the first requests at each count are then slower)')
    ap.add_argument('--dry-run', action='store_true', help='print the settings and the vLLM command, start nothing')
    a = ap.parse_args()
    if a.vision_max_pixels and not a.vision:
        ap.error('--vision-max-pixels needs --vision')
    if a.vision and a.kv != profile['kv_default']:  # 4-bit + 16-bit pages + tower is below 131,072 tokens: not measured
        ap.error(f"--vision runs with the default {profile['kv_default']} KV pages only")
    if a.vision:  # the vision tower's memory comes from the KV pool: a smaller context limit where it does not fit
        limits[a.weights] = min(limits[a.weights], vis['per_weights'][a.weights]['--max-model-len'])
        for v in kv_limits.values():
            if a.weights in v:
                v[a.weights] = min(v[a.weights], limits[a.weights])
    if a.max_model_len is None:  # 16-bit KV pages hold about half: their own default; an explicit value always wins
        a.max_model_len = kv_limits.get(a.kv, {}).get(a.weights, limits[a.weights])
    elif a.max_model_len > limits[a.weights]:
        ap.error(f'--max-model-len must be between 4,096 and {limits[a.weights]:,} with {a.weights} weights (validated range)')

    spec = locks[a.weights]
    a.cache.mkdir(parents=True, exist_ok=True)
    repo = a.weights_dir.resolve() if a.weights_dir else None
    if repo is None and not a.dry_run:
        repo = fetch(spec, a.cache, a.offline)
    if repo is not None and not a.dry_run:
        verify(repo, spec, a.cache / 'verified' / f"{spec['repository'].replace('/', '--')}.json")
        if a.download_only:
            print('Weights downloaded and checked.', flush=True)
            return
    view = build_view(repo, a.vision) if repo is not None and not a.dry_run else VIEW

    args = list(profile['arguments'])
    pw = {k: v for k, v in profile['per_weights'][a.weights].items() if k != 'env'}
    for flag, value in (*pw.items(),  # draft count and context are tuned per weight set
                        ('--max-model-len', a.max_model_len), ('--max-num-seqs', a.max_num_seqs)):
        if flag in args:
            args[args.index(flag) + 1] = str(value)
        else:  # a flag only this weight set uses (4-bit --max-cudagraph-capture-size)
            args += [flag, str(value)]
    pixels = a.vision_max_pixels or vis['max_pixels']
    if a.vision:
        args = [x for x in args if x not in vis['engine_args_drop']] + vis['engine_args_add']
        args += ['--mm-processor-kwargs', json.dumps({'max_pixels': pixels})]
        for flag, value in vis['per_weights'][a.weights].items():
            if flag != '--max-model-len':
                args[args.index(flag) + 1] = str(value)
    if a.thinking == 'off':
        args += ['--default-chat-template-kwargs', json.dumps({'enable_thinking': False})]
    args += ['--host', a.host, '--port', str(a.port)]
    if a.api_key:
        args += ['--api-key', a.api_key]
    env = dict(os.environ, **profile['environment'], **profile['kv_modes'][a.kv],
               **profile['per_weights'][a.weights].get('env', {}),
               # a set that runs another set's command (low-refusal) shares its compile cache: the seed embeds its folder path
               **runtime_cache(a.cache, profile.get('cache_as', {}).get(a.weights, a.weights), a.kv, profile['kv_default'],
                               a.dry_run))
    if a.vision:  # the plugin that keeps the vision tower native, and the pixel cap in every server process
        env.update(vis['environment'], PAITON_FN_VISION_MAX_PIXELS=str(pixels),
                   VLLM_PLUGINS=','.join([env['VLLM_PLUGINS'], *vis['plugins']]))
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    command = ['vllm', 'serve', str(view), *args]
    settings = {'weights': a.weights, 'kv': a.kv, 'max_model_len': a.max_model_len,
                'max_num_seqs': a.max_num_seqs, 'thinking_default': a.thinking, 'drafter': 'Paiton-Q4-35B-Draft',
                'vision': {'max_pixels': pixels, 'max_images_per_request': vis['max_images_per_request']} if a.vision else False}
    print('Paiton Qwen4-35B-A3B release settings: ' + json.dumps(settings), flush=True)
    if a.dry_run:
        print(shlex.join(command))
        return
    READY.unlink(missing_ok=True)
    proc = subprocess.Popen(command, env=env)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, _f: proc.send_signal(s))
    wait_health(a.port, proc)  # ready only once the server answers, with or without the warm-up
    if not a.no_warm_up:
        warm_up(a.port, a.api_key, proc, pixels if a.vision else 0)
    READY.write_text(str(a.port))
    print(f'Paiton Qwen4-35B-A3B: ready on port {a.port}', flush=True)
    return proc.wait()


if __name__ == '__main__':
    sys.exit(main())
