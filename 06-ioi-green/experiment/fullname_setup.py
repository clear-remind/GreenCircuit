"""Prepare an isolated runner while reusing the cloud image's CUDA PyTorch."""

from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import venv


PACKAGE = Path(__file__).resolve().parent
REQUIREMENTS = (
    'numpy==1.26.4', 'scipy==1.15.3', 'pandas==2.2.3', 'scikit-learn==1.7.2', 'pyarrow==22.0.0',
    'PyYAML>=6', 'einops>=0.8.1', 'safetensors', 'datasets==4.5.0',
    'transformer-lens==2.17.0', 'transformers>=4.57,<4.58',
)
NUMERICAL = REQUIREMENTS[:5]


def runner_env():
    env = os.environ.copy()
    env.update({'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                'TOKENIZERS_PARALLELISM': 'false'})
    return env


def run_python(python, args, *, capture=False, env=None):
    command = [str(python), '-u', *map(str, args)]
    kwargs = {'cwd': PACKAGE, 'env': runner_env() if env is None else env, 'text': True,
              'encoding': 'utf-8', 'errors': 'replace'}
    if capture:
        return subprocess.run(command, capture_output=True, **kwargs)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def check_runner(python):
    return run_python(python, ['-c', (
        'import numpy as np, scipy.sparse, pyarrow, pandas, sklearn\n'
        'from transformers.generation import GenerationMixin\n'
        'from importlib.metadata import version\n'
        'from packaging.version import Version\n'
        'import torch\n'
        'assert Version(np.__version__).major == 1 and Version(np.__version__) >= Version("1.26")\n'
        'assert version("transformer-lens") == "2.17.0"\n'
        'assert Version("4.57") <= Version(version("transformers")) < Version("4.58")\n'
        'from fullname_backend import FullnameBackend\n'
        'print("torch", torch.__version__, "numpy", np.__version__, "transformers", version("transformers"))\n'
    )], capture=True)


def prepare_python(workspace, device):
    base = Path(sys.executable)
    torch_probe = run_python(base, ['-c', (
        'import sys, torch\n'
        'device = torch.device(sys.argv[1])\n'
        'if device.type == "cuda":\n'
        '    print(torch.cuda.get_device_name(device), torch.__version__, torch.version.cuda)\n'
        '    print(torch.ones(1, device=device).item())\n'
        'else:\n'
        '    print(device, torch.__version__)\n'
    ), device], capture=True)
    if torch_probe.returncode:
        raise RuntimeError('先切换到有 PyTorch 且能执行 CUDA 张量计算的 Jupyter 内核。\n' + torch_probe.stderr)
    print(torch_probe.stdout.strip(), flush=True)
    current = check_runner(base)
    if current.returncode == 0:
        print('复用当前内核的运行环境', current.stdout.strip(), flush=True)
        return base
    print('当前环境的依赖检查未通过，改用独立运行环境。', flush=True)

    torch_version = metadata.version('torch')
    runtime_root = workspace / '.fullname_ioi_runtime'
    major, minor = sys.version_info[:2]
    folder = runtime_root / f'py{major}{minor}-tl217-torch{torch_version}'
    python = folder / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if python.is_file():
        current = check_runner(python)
        if current.returncode == 0:
            print('复用独立运行环境', current.stdout.strip(), flush=True)
            return python
    else:
        venv.EnvBuilder(system_site_packages=True, with_pip=False).create(folder)
    # A standard venv can inherit the CUDA wheel, even on images without ensurepip.
    constraint = folder / 'reuse-torch.txt'
    constraint.write_text(f'torch=={torch_version}\n', encoding='utf-8')
    install = ['-m', 'pip', '--python', python, 'install', '--no-cache-dir', '-c', constraint]
    run_python(base, [*install, '--only-binary=:all:', '--ignore-installed', '--no-deps', *NUMERICAL])
    run_python(base, [*install, *REQUIREMENTS])
    current = check_runner(python)
    if current.returncode:
        raise RuntimeError(f'独立环境导入失败：{python}\n{current.stderr}')
    print('独立环境检查通过', current.stdout.strip(), flush=True)
    return python


def valid_checkpoint(path):
    try:
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        if [config.get(key) for key in ('n_layer', 'n_head', 'n_embd')] != [12, 12, 768]:
            return False
        return any((path / weight).is_file() and (path / weight).stat().st_size > 100_000_000
                   for weight in ('model.safetensors', 'pytorch_model.bin'))
    except (OSError, ValueError):
        return False


