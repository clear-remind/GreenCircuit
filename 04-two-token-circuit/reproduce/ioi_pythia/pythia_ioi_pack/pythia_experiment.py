"""Train and evaluate two-token IOI edge masks on Pythia-160M."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from choice_run import model_identity, paired_comparison, report_row, save_json
from fullname_train import train_direct, train_union
from pythia_backend import PythiaIOIBackend
from pythia_data import load_splits


MODEL_ID = "EleutherAI/pythia-160m"
MODEL_FILES = (
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json",
)


def _model_ready(path):
    weights = path / "model.safetensors"
    return (
        all((path / name).is_file() for name in MODEL_FILES[:3])
        and weights.stat().st_size > 100_000_000
    )


def resolve_model(workspace, explicit_path=None):
    """Reuse either a local model directory or the public Hugging Face checkpoint."""
    if explicit_path:
        candidate = (workspace / Path(explicit_path).expanduser()).resolve()
        if not _model_ready(candidate):
            raise FileNotFoundError(f"MODEL_PATH 缺少 Pythia-160M 配置、分词器或 safetensors 权重，路径为 {candidate}。")
        return candidate

    local = workspace / "models" / "pythia-160m"
    shared = workspace.parent / "models" / "pythia-160m"
    for candidate in (local, shared):
        if _model_ready(candidate):
            return candidate

    from huggingface_hub import snapshot_download

    print(f"首次下载 {MODEL_ID}，保存到 {local}", flush=True)
    downloaded = Path(snapshot_download(MODEL_ID, allow_patterns=list(MODEL_FILES),
                                        local_dir=local, token=False))
    if not _model_ready(downloaded):
        raise FileNotFoundError(f"下载后未找到完整的 Pythia-160M 模型目录 {downloaded}。")
    return downloaded


def prepare(workspace, package, config, model_path=None, results_root=None):
    mode = config["mode"]
    if mode not in {"smoke", "formal"}:
        raise ValueError("MODE 应为 smoke 或 formal。")
    device = torch.device(config["device"])
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("DEVICE 应为 cuda:0 或 cpu。")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前内核无法调用 CUDA。请选用之前跑 IOI 的 CUDA PyTorch 内核。")

    checkpoint = resolve_model(workspace, model_path)
    print(f"Pythia-160M {checkpoint}", flush=True)
    backend = PythiaIOIBackend(checkpoint, device)
    if not 0 < config["edge_budget"] <= backend.edge_count:
        raise ValueError(f"EDGE_BUDGET 应在 1 到 {backend.edge_count:,} 之间。")
    splits = load_splits(package / "data", backend.tokenizer, mode)
    data_sha = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    with (checkpoint / "tokenizer.json").open("rb") as stream:
        tokenizer_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = {
        "experiment": "pythia-160m-fullname-ioi-v1",
        "model": model_identity(checkpoint),
        "tokenizer": tokenizer_sha,
        "data": data_sha,
        "torch": str(torch.__version__),
        **config,
    }
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(results_root).expanduser() if results_root is not None else workspace / "results"
    output = (root / f"{mode}-{signature}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "settings.json", identity)
    save_json(output / "edge_keys.json", backend.edge_keys)
    print("样本数", {name: len(rows) for name, rows in splits.items()}, flush=True)
    print(f"候选边 {backend.edge_count:,}，预算 {config['edge_budget']:,}。", flush=True)
    print("结果目录", output, flush=True)
    return backend, splits, output


def _evaluate(backend, rows, mask, batch_size):
    report = backend.evaluate(rows, mask, batch_size)
    for record in report["records"]:
        record["prediction"] = backend.tokenizer.decode(
            record["generated_ids"], clean_up_tokenization_spaces=False,
        )
    return report


def validation_baseline(backend, splits, config, output):
    if any(parameter.requires_grad for parameter in backend.model.parameters()):
        raise RuntimeError("Pythia-160M 参数应全部冻结。")
    validation = splits["validation"]
    checks = backend.preflight(validation[:min(2, config["batch_size"])], config["edge_budget"])
    report = _evaluate(backend, validation, None, config["eval_batch_size"])
    save_json(output / "preflight.json", checks)
    save_json(output / "full_validation.json", report)
    print("预检", checks, flush=True)
    print(f"完整模型验证集两步全对 {report['pair_correct']}/{report['n']}", flush=True)
    return report


def fit(backend, splits, config, output, *, variant="direct"):
    train_and_validation = {name: splits[name] for name in ("train", "validation")}
    if variant == "direct":
        mask, info = train_direct(
            backend, train_and_validation, config, output / "direct", epochs=config["direct_epochs"],
        )
    elif variant == "union":
        mask, info = train_union(backend, train_and_validation, config, output / "union")
    else:
        raise ValueError(f"Unknown training variant: {variant!r}")
    active = np.flatnonzero(mask)
    if (mask.shape != (backend.edge_count,) or len(active) != config["edge_budget"]
            or backend.topology.connected_count(active) != len(active)):
        raise RuntimeError("训练结束后的掩码不符合连通边预算。")
    return mask, info


def test_all(backend, splits, config, output, masks):
    test = splits["test"]
    full = _evaluate(backend, test, None, config["eval_batch_size"])
    reports = {"full": full}
    summary = [report_row("完整模型", full, backend.edge_count)]
    for name, mask in masks.items():
        report = _evaluate(backend, test, mask, config["eval_batch_size"])
        comparison = paired_comparison(full, report)
        reports[name] = {**report, "comparison_vs_full": comparison}
        label = {"direct": "直接训练", "union": "逐位置合成"}[name]
        summary.append(report_row(label, report, int(mask.sum()), comparison=comparison))
    for name, report in reports.items():
        save_json(output / f"test_{name}.json", report)
        print(f"独立测试 {name} | 两步全对 {report['pair_correct']}/{report['n']}", flush=True)

    path = output / "summary.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    temporary.replace(path)
    save_json(output / "summary.json", summary)
    return summary
