"""Local model setup and free-generation evaluation for the PID mask pilot."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter


MODEL_ID = "Qwen/Qwen3-8B"
MODEL_PATTERNS = [
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "merges.txt", "vocab.json", "special_tokens_map.json", "chat_template.jinja",
    "model.safetensors", "model.safetensors.index.json", "model-*.safetensors",
]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _model_files(directory):
    if not (directory / "config.json").is_file() or not (directory / "tokenizer_config.json").is_file():
        return []
    if not (directory / "tokenizer.json").is_file() and not all((directory / f).is_file()
                                                                for f in ("vocab.json", "merges.txt")):
        return []
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(_read_json(index)["weight_map"].values()))
        files = [directory / name for name in names]
    else:
        files = [directory / "model.safetensors"]
    return files if files and all(path.is_file() and path.stat().st_size > 0 for path in files) else []


def resolve_model(workspace, explicit=None, source="reuse"):
    workspace = Path(workspace)
    if explicit:
        path = (workspace / Path(explicit).expanduser()).resolve()
        if not _model_files(path):
            raise FileNotFoundError(f"MODEL_DIR 缺少完整的 Qwen3 权重或分词器，路径为 {path}。")
        return path
    local = workspace / "models" / "Qwen3-8B"
    for path in (local, workspace.parent / "models" / "Qwen3-8B",
                 Path("/root/autodl-tmp/models/Qwen3-8B"), Path("/root/workspace/models/Qwen3-8B")):
        if _model_files(path):
            return path.resolve()
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(MODEL_ID, "config.json")
    if isinstance(cached, str) and _model_files(Path(cached).parent):
        return Path(cached).parent
    if source == "reuse":
        raise FileNotFoundError(
            "请把 MODEL_DIR 指向之前缓存的 Qwen3-8B。需要下载时，可把 MODEL_SOURCE "
            "改为 modelscope 或 huggingface，并使用有足够空间的工作目录。"
        )
    if source not in {"modelscope", "huggingface"}:
        raise ValueError("MODEL_SOURCE 应为 reuse、modelscope 或 huggingface。")
    local.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(local).free / 1e9
    if free < 20:
        raise RuntimeError(f"模型目录分区只剩 {free:.1f} GB。请用空间充足的数据盘。")
    print(f"下载 {MODEL_ID} 到 {local}。剩余空间 {free:.1f} GB。", flush=True)
    if source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download
        snapshot_download(MODEL_ID, local_dir=str(local), allow_file_pattern=MODEL_PATTERNS)
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, local_dir=local, allow_patterns=MODEL_PATTERNS, token=False)
    if not _model_files(local):
        raise FileNotFoundError(f"下载后权重目录仍不完整 {local}。")
    return local.resolve()


def load_model(directory, device="cuda:0", dtype="bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前内核无法使用 CUDA，请选用带 CUDA PyTorch 的内核。")
    if dtype not in {"bfloat16", "float32"}:
        raise ValueError("DTYPE 应为 bfloat16 或 float32。")
    if device.type == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("这张显卡不支持 BF16，请更换训练设备。")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=getattr(torch, dtype), device_map={"": str(device)}, attn_implementation="sdpa",
    )
    if model.config.model_type != "qwen3":
        raise ValueError("当前边掩码实现要求 Qwen3 模型。")
    return model.eval().requires_grad_(False), tokenizer


def load_splits(data_dir, mode):
    if mode not in {"smoke", "formal"}:
        raise ValueError("MODE 应为 smoke 或 formal。")
    names = ("train", "validation", "test")
    splits = {}
    seen = set()
    for split in names:
        path = Path(data_dir) / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        ids = {row["plant_id"] for row in rows}
        if len(ids) != len(rows) or seen & ids:
            raise ValueError(f"{split} 含重复对象，或与其他集合重叠。")
        seen.update(ids)
        if mode == "smoke":
            selected = []
            for kind in ("first_order", "second_order"):
                selected.append(next(
                    row for row in rows if row["plant"]["plant_type"] == kind
                    and (split != "train" or row["negatives"])
                ))
            rows = selected
        splits[split] = rows
    return splits


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_run(workspace, data_dir, model_path, config):
    model_path = Path(model_path)
    files = _model_files(model_path)
    identity = {
        "experiment": "qwen3-pid-component-edge-mask-v1",
        "model": str(model_path.resolve()),
        "model_config_sha256": _sha(model_path / "config.json"),
        "tokenizer": {
            path.name: _sha(path) for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                               "vocab.json", "merges.txt")
            if (path := model_path / name).is_file()
        },
        "weights": [
            {"file": path.name, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in files
        ],
        "data": {split: _sha(Path(data_dir) / f"{split}.jsonl") for split in ("train", "validation", "test")},
        **config,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    output = Path(workspace) / "results_pid_mask" / f"{config['mode']}-{key}"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "settings.json", identity)
    return output, key


def prepare_evaluation(rows, tokenizer, max_tokens=None):
    from pid_training import encode_prompt

    encoded = []
    for row in rows:
        ids = encode_prompt(row["messages"], tokenizer, enable_thinking=False)
        if max_tokens is not None and len(ids) > max_tokens:
            raise ValueError(f"题目 {row['id']} 有 {len(ids)} token，超过 MAX_PROMPT_TOKENS。")
        encoded.append({**row, "prompt_ids": ids})
    return encoded


def validation_subset(rows, limit):
    if limit is None or limit >= len(rows):
        return rows
    if limit < 2:
        raise ValueError("VAL_CASES_PER_EPOCH 应至少为 2。")
    groups = {
        kind: [row for row in rows if row["plant"]["plant_type"] == kind]
        for kind in ("first_order", "second_order")
    }
    return groups["first_order"][:limit // 2] + groups["second_order"][:limit - limit // 2]


def _decode_seed(seed, row_id, draw):
    payload = f"{seed}/{row_id}/{draw}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _counts(records, draw_count):
    by_plant = defaultdict(list)
    failure_reasons = Counter()
    for row in records:
        evaluated = row["evaluation"]
        by_plant[row["id"]].append(evaluated["accepted"])
        if evaluated["failure_reason"]:
            failure_reasons.update(evaluated["failure_reason"].split(","))
    if not records or any(len(values) != draw_count for values in by_plant.values()):
        raise ValueError("两种或多种解码条件的每题抽样次数不一致。")
    passed = sum(sum(values) for values in by_plant.values())
    return {
        "n_cases": len(by_plant),
        "n_generations": len(records),
        "passed": passed,
        "pass_rate": passed / len(records),
        "pass_at_k": sum(any(values) for values in by_plant.values()) / len(by_plant),
        "k": draw_count,
        "parsed": sum(row["evaluation"]["parsed"] for row in records),
        "canonical": sum(row["evaluation"]["canonical_format"] for row in records),
        "failure_reasons": dict(failure_reasons),
    }


def evaluate(backend, tokenizer, cases, mask, config, *, label, output=None, draws=None):
    from pid_evaluation import evaluate_pid

    count = config["samples_per_case"] if draws is None else draws
    if type(count) is not int or count < 1:
        raise ValueError("SAMPLES_PER_CASE 应为正整数。")
    if not cases:
        raise ValueError("评估集合不能为空。")
    started = perf_counter()
    records = []
    for position, row in enumerate(cases, 1):
        for draw in range(count):
            seed = _decode_seed(config["seed"], row["id"], draw)
            tokens = backend.generate(
                row["prompt_ids"], edge_mask=mask, max_new_tokens=config["max_new_tokens"],
                temperature=config["decode_temperature"], top_p=config["top_p"],
                seed=seed, top_k=config["top_k"],
            )
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            records.append({
                "id": row["id"], "plant_id": row["plant_id"], "draw": draw, "seed": seed,
                "plant_type": row["plant"]["plant_type"], "completion": text,
                "generated_tokens": len(tokens), "evaluation": evaluate_pid(text, row["plant"]),
            })
        if position % 8 == 0 or position == len(cases):
            print(f"{label} {position}/{len(cases)} 道，累计通过 "
                  f"{sum(x['evaluation']['accepted'] for x in records)}/{len(records)} 次", flush=True)
    metrics = _counts(records, count)
    metrics["by_plant_type"] = {
        kind: _counts([row for row in records if row["plant_type"] == kind], count)
        for kind in sorted({row["plant_type"] for row in records})
    }
    metrics["seconds"] = perf_counter() - started
    report = {"metrics": metrics, "records": records}
    if output is not None:
        write_json(Path(output), report)
    return report


def _matched_changes(reference, candidate):
    left = {(row["id"], row["draw"], row["seed"]): row["evaluation"]["accepted"]
            for row in reference["records"]}
    right = {(row["id"], row["draw"], row["seed"]): row["evaluation"]["accepted"]
             for row in candidate["records"]}
    if left.keys() != right.keys():
        raise ValueError("测试比较使用了不同的题目或随机种子。")
    retained = sum(left[key] and right[key] for key in left)
    lost = sum(left[key] and not right[key] for key in left)
    gained = sum(not left[key] and right[key] for key in left)
    return {"保住完整模型通过数": retained, "原通过现在失败数": lost,
            "原失败现在通过数": gained, "原通过保留率": retained / (retained + lost) if retained + lost else None}


def save_comparison(reports, edge_counts, output):
    rows = []
    for key, label in (("full", "完整模型"), ("positive", "只用通过解"), ("paired", "加入失败解")):
        metrics = reports[key]["metrics"]
        change = _matched_changes(reports["full"], reports[key]) if key != "full" else {
            "保住完整模型通过数": None, "原通过现在失败数": None,
            "原失败现在通过数": None, "原通过保留率": None,
        }
        rows.append({
            "方法": label, "边数": edge_counts[key], "测试题数": metrics["n_cases"],
            "生成次数": metrics["n_generations"], "解析成功数": metrics["parsed"],
            "四项同时通过数": metrics["passed"], "单次通过率": metrics["pass_rate"],
            "每题至少一次通过率": metrics["pass_at_k"], "每题抽样数": metrics["k"],
            **change,
        })
    path = Path(output) / "summary.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    extra = _matched_changes(reports["positive"], reports["paired"])
    write_json(Path(output) / "summary.json", {"test": rows, "paired_vs_positive": {
        "both_pass": extra["保住完整模型通过数"], "only_positive": extra["原通过现在失败数"],
        "only_paired": extra["原失败现在通过数"],
    }})
    return rows
