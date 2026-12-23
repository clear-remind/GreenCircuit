"""Train and evaluate full-vocabulary question-tag edge masks on Pythia-160M."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from choice_run import model_identity, save_json
from fullname_train import train_direct
from tag_backend import PythiaTagBackend
from tag_data import data_identity, load_splits


MODEL_ID = "EleutherAI/pythia-160m"
MODEL_FILES = (
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json",
)


def _model_ready(path):
    weights = path / "model.safetensors"
    return all((path / name).is_file() for name in MODEL_FILES[:3]) and weights.stat().st_size > 100_000_000


def resolve_model(workspace, explicit_path=None):
    """Reuse a complete local checkpoint before downloading the public Pythia model."""
    workspace = Path(workspace).expanduser().resolve()
    if explicit_path:
        candidate = (workspace / Path(explicit_path).expanduser()).resolve()
        if not _model_ready(candidate):
            raise FileNotFoundError(f"MODEL_PATH 缺少 Pythia-160M 配置、分词器或 safetensors 权重。路径为 {candidate}。")
        return candidate

    local = workspace / "models" / "pythia-160m"
    previous_ioi = workspace.parent / "IOI全词表pythia" / "models" / "pythia-160m"
    shared = workspace.parent / "models" / "pythia-160m"
    for candidate in (local, previous_ioi, shared):
        if _model_ready(candidate):
            return candidate.resolve()

    from huggingface_hub import snapshot_download

    print(f"首次下载 {MODEL_ID}，保存到 {local}", flush=True)
    downloaded = Path(snapshot_download(
        MODEL_ID, allow_patterns=list(MODEL_FILES), local_dir=local, token=False,
    )).resolve()
    if not _model_ready(downloaded):
        raise FileNotFoundError(f"下载后未找到完整的 Pythia-160M 模型目录 {downloaded}。")
    return downloaded


def prepare(workspace, package, config, model_path=None, results_root=None):
    workspace = Path(workspace).expanduser().resolve()
    mode = config["mode"]
    if mode not in {"smoke", "formal"}:
        raise ValueError("MODE 应为 smoke 或 formal。")
    device = torch.device(config["device"])
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("DEVICE 应为 cuda:0 或 cpu。")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前内核无法调用 CUDA。请选用安装了 CUDA 版 PyTorch 的内核。")

    checkpoint = resolve_model(workspace, model_path)
    print(f"Pythia-160M {checkpoint}", flush=True)
    backend = PythiaTagBackend(checkpoint, device)
    if not 0 < config["edge_budget"] <= backend.edge_count:
        raise ValueError(f"EDGE_BUDGET 应在 1 到 {backend.edge_count:,} 之间。")
    data_dir = Path(package) / "data"
    splits = load_splits(data_dir, backend.tokenizer, mode=mode)
    print("样本数", {split: len(rows) for split, rows in splits.items()}, flush=True)
    print(f"候选边 {backend.edge_count:,}，预算 {config['edge_budget']:,}。", flush=True)

    tokenizer_files = {}
    for name in MODEL_FILES[2:]:
        path = checkpoint / name
        if path.is_file():
            tokenizer_files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    identity = {
        "experiment": "pythia-160m-tag-question-full-vocab-v1",
        "model": model_identity(checkpoint),
        "tokenizer": tokenizer_files,
        "data": data_identity(data_dir),
        "torch": str(torch.__version__),
        **config,
    }
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(results_root).expanduser() if results_root is not None else workspace / "results"
    output = (root / f"{mode}-{signature}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "settings.json", identity)
    save_json(output / "edge_keys.json", backend.edge_keys)
    print("结果目录", output, flush=True)
    return backend, splits, output


def validation_baseline(backend, splits, config, output):
    validation = splits["validation"]
    examples = validation[:min(2, config["batch_size"])]
    if any(parameter.requires_grad for parameter in backend.model.parameters()):
        raise RuntimeError("Pythia-160M 参数应全部冻结。")
    checks = backend.preflight(examples, config["edge_budget"])
    report = backend.evaluate(validation, batch_size=config["eval_batch_size"])
    save_json(output / "preflight.json", checks)
    save_json(output / "full_validation.json", report)
    print("预检", checks, flush=True)
    print(f"完整模型验证集两步全对 {report['pair_correct']}/{report['n']}", flush=True)
    return report


def fit(backend, splits, config, output):
    train_and_validation = {name: splits[name] for name in ("train", "validation")}
    mask, info = train_direct(
        backend, train_and_validation, config, output / "trained_fixed", epochs=config["epochs"],
    )
    print(f"验证集选中第 {info['best_epoch']} 轮，保留 {info['effective_edges']:,} 条边。", flush=True)
    return mask, info


def _validate_mask(backend, mask, budget):
    active = np.flatnonzero(mask)
    if mask.shape != (backend.edge_count,) or len(active) != budget:
        raise ValueError(f"掩码应保留 {budget} 条边。")
    if backend.topology.connected_count(active) != budget:
        raise ValueError("掩码中有未连至输入和输出的边。")


def _write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def test_all(backend, splits, config, output, trained_mask):
    budget = config["edge_budget"]
    random_scores = np.random.default_rng(config["random_seed"]).random(backend.edge_count)
    random_mask = backend.project(random_scores, budget)
    _validate_mask(backend, trained_mask, budget)
    _validate_mask(backend, random_mask, budget)
    np.save(output / "random_mask.npy", random_mask, allow_pickle=False)

    summary, by_auxiliary = [], []
    comparisons = (
        ("full", None, backend.edge_count), ("trained", trained_mask, budget), ("random", random_mask, budget),
    )
    for name, mask, edges in comparisons:
        report = backend.evaluate(splits["test"], mask, batch_size=config["eval_batch_size"])
        save_json(output / f"test_{name}.json", report)
        summary.append({
            "split": "test", "model": name, "edges": edges,
            **{key: value for key, value in report.items()
               if isinstance(value, (int, float, str, type(None)))},
        })
        for auxiliary, metrics in report["by_auxiliary"].items():
            by_auxiliary.append({"model": name, "auxiliary": auxiliary, **metrics})
        print(f"test {name} | 两步全对 {report['pair_correct']}/{report['n']}", flush=True)

    _write_table(output / "summary.csv", summary)
    _write_table(output / "by_auxiliary.csv", by_auxiliary)
    save_json(output / "summary.json", summary)
    return summary
