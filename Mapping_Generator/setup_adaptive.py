"""Adaptive Windows x64 setup for AI Mapping Generator v1.0.

Only modifies the project-local .venv. No model weights are downloaded here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SUPPORTED = (10, 11, 12, 13, 14)
PROBE = """import json,platform,struct,sys,sysconfig
print(json.dumps({'exe':sys.executable,'minor':sys.version_info.minor,'major':sys.version_info.major,'bits':struct.calcsize('P')*8,'machine':platform.machine(),'impl':platform.python_implementation(),'free':bool(sysconfig.get_config_var('Py_GIL_DISABLED'))}))"""


def capture(cmd):
    return subprocess.check_output([str(x) for x in cmd], cwd=ROOT, text=True, encoding='utf-8', errors='replace', stderr=subprocess.DEVNULL).strip()


def probe(cmd):
    """Accept ordinary CPython x86-64, not ARM64 or free-threaded builds."""
    try:
        d = json.loads(capture([*cmd, '-c', PROBE]))
        if (d['major'] == 3 and d['minor'] in SUPPORTED and d['bits'] == 64
                and d['machine'].lower() in ('amd64', 'x86_64') and d['impl'] == 'CPython' and not d['free']):
            return d
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    return None


def choose_python(explicit=None):
    if explicit:
        p = probe([explicit])
        if not p:
            raise RuntimeError('Requested Python must be standard CPython 3.10–3.14 x64.')
        return p
    # Prefer the user's current interpreter; then try common supported versions.
    candidates = [[sys.executable]]
    if shutil.which('py'):
        candidates += [['py', f'-3.{n}'] for n in (13, 12, 11, 10, 14)]
    if shutil.which('python'):
        candidates.append(['python'])
    for cmd in candidates:
        p = probe(cmd)
        if p:
            return p
    raise RuntimeError('No supported Python found. Install standard CPython 3.11, 3.12 or 3.13 x64.')


def default_pair(minor):
    return ('2.9.1', '0.24.1') if minor == 14 else ('2.8.0', '0.23.0')


def run(cmd):
    print('\n> ' + subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=ROOT, check=True)


def pip(py, *args):
    run([py, '-m', 'pip', *args])


def installed_pair(py):
    snippet = """import importlib.metadata as m,json
out={}
for name in ('torch','torchvision'):
 try: out[name]=m.version(name)
 except m.PackageNotFoundError: pass
print(json.dumps(out))"""
    return json.loads(capture([py, '-c', snippet]))


def torch_specs(minor, requested=None):
    if requested == 'auto':
        return ['torch>=2.9,<3' if minor == 14 else ('torch>=2.7,<3' if minor == 13 else 'torch>=2.6,<3'), 'torchvision>=0.21,<1']
    if requested:
        # Let the official torchvision package metadata resolve the matching pair.
        # The constraints also prohibit older/insecure torch versions.
        import re
        if not re.fullmatch(r'2\.\d+\.\d+(?:\+[A-Za-z0-9.]+)?', requested):
            raise RuntimeError('Use a stable torch version such as 2.8.0 or auto.')
        n = int(requested.split('.')[1])
        floor = 9 if minor == 14 else (7 if minor == 13 else 6)
        if n < floor:
            raise RuntimeError(f'Python 3.{minor} requires torch 2.{floor} or newer in this installer.')
        return [f'torch=={requested}', 'torchvision>=0.21,<1']
    t, v = default_pair(minor)
    return [f'torch=={t}', f'torchvision=={v}']


def pair_supported(py, minor):
    floor = '2.9' if minor == 14 else ('2.7' if minor == 13 else '2.6')
    code = """from packaging.version import Version
from importlib.metadata import version
import sys
t=Version(version('torch')); v=Version(version('torchvision'))
assert Version(sys.argv[1]) <= t < Version('3') and not t.is_prerelease, f'Unsupported torch: {t}'
assert v.major==0 and v.minor==t.minor+15 and not v.is_prerelease, f'Mismatched torch/torchvision: {t}, {v}'
"""
    run([py, '-c', code, floor])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', default=os.environ.get('MAPPING_PYTHON'), help='Path to a supported Python executable')
    parser.add_argument('--torch', default=os.environ.get('MAPPING_TORCH_VERSION'), help='Exact torch version or auto; default reuses a supported installed pair')
    parser.add_argument('--index', default=os.environ.get('MAPPING_TORCH_INDEX'), help='Official PyTorch wheel index; default CPU')
    args = parser.parse_args()
    if os.name != 'nt':
        raise RuntimeError('This setup targets Windows x64 only.')
    if not (ROOT / 'app.py').is_file() or not (ROOT / 'requirements.txt').is_file():
        raise RuntimeError('Copy all patch files into the original AI Mapping Generator folder first.')
    venv = ROOT / '.venv'
    py = venv / 'Scripts' / 'python.exe'
    if venv.exists():
        p = probe([str(py)])
        if not p:
            raise RuntimeError('Existing .venv is incomplete or unsupported. Rename .venv to .venv_old and rerun; nothing was deleted.')
        if args.python:
            wanted = choose_python(args.python)
            if wanted['minor'] != p['minor']:
                raise RuntimeError('Existing .venv uses another Python version. Rename it before changing Python.')
        print('Reusing existing project virtual environment:', p['exe'], flush=True)
    else:
        p = choose_python(args.python)
        print('Selected Python:', p['exe'], flush=True)
        run([p['exe'], '-m', 'venv', venv])
    minor = p['minor']
    if minor == 14:
        print('NOTE: Python 3.14 is experimental for the existing OCR application.', flush=True)
    pip(py, 'install', '--upgrade', 'pip', 'setuptools', 'wheel', 'packaging')
    existing = installed_pair(py)
    if existing and not args.torch and not args.index:
        if len(existing) != 2:
            raise RuntimeError('Incomplete torch/torchvision pair. Set MAPPING_TORCH_VERSION and MAPPING_TORCH_INDEX explicitly, or use a fresh .venv.')
        pair_supported(py, minor)
        print('Keeping installed PyTorch pair:', existing, flush=True)
    else:
        index = args.index or 'https://download.pytorch.org/whl/cpu'
        specs = torch_specs(minor, args.torch)
        # An explicit choice may switch CPU/CUDA. Reinstall the pair together.
        flags = ['--force-reinstall'] if existing and args.index else []
        pip(py, 'install', '--only-binary=:all:', *flags, *specs, '--index-url', index)
        pair_supported(py, minor)
    # Lock the chosen pair during dependency resolution so pip cannot swap its backend.
    pair = installed_pair(py)
    constraints = ROOT / '.venv' / 'mapping-torch-constraints.txt'
    constraints.write_text(''.join(f'{k}=={v}\n' for k,v in pair.items()), encoding='utf-8')
    pip(py, 'install', '--prefer-binary', '--only-binary=numpy,opencv-python-headless,pillow,pillow-heif,onnxruntime,tokenizers,safetensors,pyclipper,shapely', '-c', constraints, '-r', ROOT / 'requirements.txt')
    pip(py, 'check')
    run([py, ROOT / 'check_environment.py'])
    run([py, '-m', 'unittest', 'discover', '-v', '-s', 'tests'])
    lock = subprocess.check_output([str(py), '-m', 'pip', 'freeze'], cwd=ROOT)
    (ROOT / 'installed-environment.txt').write_bytes(lock)
    print('\nSetup completed. Run run_windows.bat. For actual OCR test, run check_models.py using .venv\\Scripts\\python.exe.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f'\nSetup failed: {exc}', file=sys.stderr)
        sys.exit(1)
