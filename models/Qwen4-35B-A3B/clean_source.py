"""Remove the replaced runtime from the disposable source image stage."""
from pathlib import Path
import shutil

site = Path('/usr/local/lib/python3.12/dist-packages')
prefixes = {path.name.removesuffix('_amdsmi.pth').lower() for path in site.glob('*_amdsmi.pth')}


def remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


for path in site.iterdir():
    name = path.name.lower()
    if 'paiton' in name or any(name.startswith(prefix) for prefix in prefixes):
        remove(path)
    elif path.suffix == '.pth':
        text = path.read_text(errors='replace').lower()
        if 'paiton' in text or any(prefix in text for prefix in prefixes):
            remove(path)
cache = site / '__pycache__'
if cache.exists():
    for path in cache.iterdir():
        name = path.name.lower()
        if 'paiton' in name or any(name.startswith(prefix) for prefix in prefixes):
            remove(path)
for path in Path('/usr/local/bin').glob('paiton*'):
    remove(path)
for path in ('/opt/paiton', '/loader', '/root/.cache', '/tmp', '/var/tmp'):
    remove(Path(path))
for path in ('/tmp', '/var/tmp'):
    Path(path).mkdir(mode=0o1777, exist_ok=True)
    Path(path).chmod(0o1777)
