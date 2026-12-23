"""Shared setup and reporting for the two-choice full-name IOI notebook."""

import hashlib
import json
from pathlib import Path


def local_checkpoint(workspace, explicit=None):
    def available(path):
        if path.is_file():
            return path.suffix.lower() in {'.pt', '.pth'} and path.stat().st_size > 100_000_000
        return (path / 'config.json').is_file() and any(
            (path / name).is_file() for name in ('model.safetensors', 'pytorch_model.bin')
        )

    if explicit:
        candidate = (workspace / Path(explicit).expanduser()).resolve()
        if not available(candidate):
            raise FileNotFoundError(f'MODEL_PATH 指向的 GPT-2 Small 权重不完整：{candidate}')
        return candidate

    project = workspace.parent
    old_weight = (
        Path.home() / 'Desktop' / '脑科学资料' / '手性' / 'OASR-main 11-4润云'
        / '2' / 'discogp_circuits' / 'gpt2_small_oasr_base_weights.pt'
    )
    candidates = [
        workspace / 'models' / 'gpt2', project / 'models' / 'gpt2',
        project / 'models' / 'gpt2_small_oasr_base_weights.pt', old_weight,
    ]
    for candidate in candidates:
        if available(candidate):
            return candidate.resolve()
    raise FileNotFoundError('没有找到完整的本地 GPT-2 Small 权重。请在首格填写 MODEL_PATH。')


def model_identity(path):
    paths = [path] if path.is_file() else [path / 'config.json', next(
        path / name for name in ('model.safetensors', 'pytorch_model.bin') if (path / name).is_file()
    )]
    identity = {}
    for file in paths:
        with file.open('rb') as stream:
            identity[file.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return identity


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def run_id(settings, dataset_dir):
    content = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for name in ('train', 'validation', 'test'):
        content.update((dataset_dir / f'{name}.jsonl').read_bytes())
    return content.hexdigest()[:12]


def paired_comparison(full, masked):
    retained = lost = gained = 0
    for original, selected in zip(full['records'], masked['records'], strict=True):
        key = ('pair_id', 'recipient_first', 'prompt', 'target_ids')
        if any(original[field] != selected[field] for field in key):
            raise ValueError('完整模型与子图的测试样本没有对齐。')
        was_right, is_right = original['pair_correct'], selected['pair_correct']
        retained += int(was_right and is_right)
        lost += int(was_right and not is_right)
        gained += int(not was_right and is_right)
    return {'retained': retained, 'lost': lost, 'gained': gained,
            'retention_of_full_correct': retained / full['pair_correct'] if full['pair_correct'] else None}


def report_row(name, metrics, edges, *, raw_edges=None, comparison=None):
    return {
        '方法': name, '有效边数': edges, '原始开边数': edges if raw_edges is None else raw_edges,
        '两步都对': f"{metrics['pair_correct']}/{metrics['n']} ({metrics['pair_accuracy']:.1%})",
        '名字正确率': f"{metrics['first_accuracy']:.1%}",
        '正确名字下姓氏正确率': f"{metrics['gold_surname_accuracy']:.1%}",
        '换姓两题都对': f"{metrics['swap_pair_both_correct']}/{metrics['swap_pair_n']}",
        '保住完整模型正确题': '—' if comparison is None else comparison['retained'],
        '原来错现在对': '—' if comparison is None else comparison['gained'],
        '原来对现在错': '—' if comparison is None else comparison['lost'],
    }
