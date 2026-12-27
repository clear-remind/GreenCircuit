"""Evaluate the frozen v16 GPT-2 Small circuits on the new-name IOI test set."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
VARIANTS = {"direct_25": 8123, "direct_12_5": 4061, "direct_6": 1949}
SCENES = {("store", "drink"), ("park", "book"), ("school", "pencil"), ("office", "letter")}
NAME = r"([A-Za-z]+) ([A-Za-z]+)"
PROMPT = re.compile(
    rf"When {NAME} and {NAME} went to the ([a-z]+), {NAME} gave a ([a-z]+) to"
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, content, encoding="utf-8"):
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(content, encoding=encoding, newline="")
    partial.replace(path)


def load_cases():
    path = HERE / "heldout_new_names.jsonl"
    manifest = read_json(HERE / "heldout_manifest.json")
    if sha256(path) != manifest["sha256"].lower():
        raise ValueError("The test-set checksum does not match its manifest.")
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(cases) != manifest["n_rows"] or len(cases) != 256:
        raise ValueError("Expected exactly 256 held-out prompts.")

    prompts = set()
    groups = defaultdict(list)
    scene_order = Counter()
    allowed_names = set(manifest["first_names"])
    allowed_surnames = set(manifest["surnames"])
    for case in cases:
        prompt = case["prompt"]
        match = PROMPT.fullmatch(prompt)
        if match is None or prompt in prompts:
            raise ValueError(f"Unexpected or duplicate prompt: {prompt}")
        prompts.add(prompt)
        first, surname_1, second, surname_2, place, giver, giver_surname, item = match.groups()
        scene = place, item
        if first == second or surname_1 == surname_2 or scene not in SCENES:
            raise ValueError(f"The prompt must have distinct people and a supported scene: {prompt}")
        if not {first, second} <= allowed_names or not {surname_1, surname_2} <= allowed_surnames:
            raise ValueError(f"The prompt uses names outside the new-name manifest: {prompt}")
        names = [(first, surname_1), (second, surname_2)]
        if (giver, giver_surname) not in names:
            raise ValueError(f"The giver must be one of the two introduced people: {prompt}")
        recipient = 1 - names.index((giver, giver_surname))
        order = case["recipient_first"]
        expected = " " + " ".join(names[recipient])
        if order is not (recipient == 0) or case["answer"] != expected:
            raise ValueError(f"The recipient metadata or answer does not match the prompt: {prompt}")
        if not case["prompt_ids"] or len(case["target_ids"]) != 2:
            raise ValueError(f"Expected a tokenized prompt and two target tokens: {prompt}")
        scene_order[scene, order] += 1
        groups[case["pair_id"]].append((first, second, surname_1, surname_2, scene, order))

    if len(groups) != manifest["n_pairs"] or len(groups) != 128:
        raise ValueError("Expected exactly 128 surname-swap groups.")
    signatures = set()
    for pair_id, members in groups.items():
        if len(members) != 2:
            raise ValueError(f"Expected two prompts in pair {pair_id}.")
        a, b, x, y, scene, order = members[0]
        if members[1] != (a, b, y, x, scene, order):
            raise ValueError(f"Pair {pair_id} must swap surnames only.")
        signature = (tuple(sorted((a, b))), tuple(sorted((x, y))))
        if signature in signatures:
            raise ValueError(f"Repeated unordered person/surname signature in pair {pair_id}.")
        signatures.add(signature)
    if any(scene_order[scene, order] != 32 for scene in SCENES for order in (True, False)):
        raise ValueError("Each scene and recipient-order combination must contain 32 prompts.")
    return manifest, cases


def verify_tokenization(tokenizer, cases):
    for case in cases:
        prompt = case["prompt"]
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        targets = tokenizer.encode(case["answer"], add_special_tokens=False)
        joined = tokenizer.encode(prompt + case["answer"], add_special_tokens=False)
        if prefix != case["prompt_ids"] or targets != case["target_ids"] or joined != prefix + targets:
            raise ValueError(f"Stored IDs do not match GPT-2 tokenization: {prompt}")


def load_masks(backend):
    import numpy as np

    entries = read_json(HERE / "masks.json")["masks"]
    by_id = {entry["id"]: entry for entry in entries}
    if len(entries) != len(VARIANTS) or set(by_id) != set(VARIANTS):
        raise ValueError("The mask manifest must list each v16 direct-training circuit once.")
    variants = {}
    for name, expected in VARIANTS.items():
        entry = by_id[name]
        path = (HERE / entry["file"]).resolve()
        if not path.is_relative_to(HERE) or sha256(path) != entry["sha256"].lower():
            raise ValueError(f"Invalid path or wrong checksum for mask {name}.")
        mask = np.load(path, allow_pickle=False)
        if mask.dtype != np.bool_ or mask.shape != (backend.edge_count,):
            raise ValueError(f"Wrong mask shape or dtype for {name}: {mask.shape}, {mask.dtype}.")
        active = np.flatnonzero(mask).tolist()
        connected = backend.topology.connected_count(active)
        if len(active) != expected or connected != expected or entry["edge_count"] != expected:
            raise ValueError(f"{name} must have exactly {expected} connected edges.")
        variants[name] = (entry, mask)
    return variants


def paired_metrics(baseline, candidate):
    outcomes = Counter()
    for before, after in zip(baseline, candidate, strict=True):
        if (before["prompt"], before["pair_id"]) != (after["prompt"], after["pair_id"]):
            raise RuntimeError("Predictions for the compared models are not aligned.")
        outcomes[before["pair_correct"], after["pair_correct"]] += 1
        outcomes["exact"] += before["generated_ids"] == after["generated_ids"]
    n = len(baseline)
    both_correct = outcomes[True, True]
    baseline_correct = both_correct + outcomes[True, False]
    return {
        "n": n, "baseline_correct": baseline_correct, "both_correct": both_correct,
        "lost": outcomes[True, False], "gained": outcomes[False, True],
        "both_wrong": outcomes[False, False],
        "retention": both_correct / baseline_correct if baseline_correct else None,
        "exact_agreement": outcomes["exact"], "exact_agreement_rate": outcomes["exact"] / n,
        "net_accuracy_delta": (outcomes[False, True] - outcomes[True, False]) / n,
    }


def model_fingerprint(directory):
    weight_names = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin",
                    "pytorch_model.bin.index.json")
    weights = next((directory / name for name in weight_names if (directory / name).is_file()), None)
    metadata = {"path": str(directory), "config_sha256": sha256(directory / "config.json")}
    if weights is not None:
        metadata.update({"weights_file": weights.name, "weights_bytes": weights.stat().st_size,
                         "weights_file_sha256": sha256(weights)})
    reference = read_json(HERE / "masks.json").get("reference_checkpoint", {})
    metadata["matches_reference_config_bytes"] = metadata["config_sha256"] == reference.get("model_config_sha256")
    metadata["matches_reference_weights_file_and_size"] = (
        metadata.get("weights_file") == reference.get("model_file")
        and metadata.get("weights_bytes") == reference.get("model_bytes")
    )
    return metadata


def export_csv(output, models, comparisons):
    fields = (
        "model", "edge_count", "n", "pair_correct", "pair_accuracy", "first_correct",
        "gold_surname_correct", "recipient_first_pair_correct", "recipient_second_pair_correct",
        "both_swaps_correct", "swap_pairs", "baseline_correct", "both_correct", "lost", "gained",
        "retention", "exact_agreement",
    )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for name, values in models.items():
        record = {key: values.get(key) for key in fields}
        record["model"] = name
        for order in ("recipient_first", "recipient_second"):
            record[f"{order}_pair_correct"] = values["by_order"][order]["pair_correct"]
        for key in fields:
            if key in comparisons.get(name, {}) and key != "n":
                record[key] = comparisons[name][key]
        writer.writerow(record)
    write_text(output / "metrics.csv", buffer.getvalue(), encoding="utf-8-sig")


def run(model_dir, output_dir, device, batch_size):
    from fullname_backend import FullnameBackend

    manifest, cases = load_cases()
    backend = FullnameBackend(model_dir, device, tokenizer_path=HERE / "tokenizer")
    verify_tokenization(backend.tokenizer, cases)
    variants = {"baseline": ({"label": "完整模型", "edge_count": backend.edge_count}, None)}
    variants.update(load_masks(backend))
    checkpoint = model_fingerprint(model_dir)
    if not checkpoint["matches_reference_config_bytes"] or not checkpoint["matches_reference_weights_file_and_size"]:
        print("当前权重文件或配置与原 v16 记录的文件信息有差别。请核对模型版本，详细信息见 summary.json。",
              flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    comparisons = {}
    baseline_records = None

    for name, (metadata, mask) in variants.items():
        print(f"评估 {metadata['label']}，{metadata['edge_count']:,} 条边", flush=True)
        report = backend.evaluate(cases, gates=mask, batch_size=batch_size)
        records = report.pop("records")
        for record in records:
            record["generated"] = backend.tokenizer.decode(record["generated_ids"],
                                                          clean_up_tokenization_spaces=False)
        write_text(output_dir / f"{name}_predictions.jsonl",
                   "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
        models[name] = {
            **report, "both_swaps_correct": report["swap_pair_both_correct"],
            "swap_pairs": report["swap_pair_n"], **metadata,
        }
        if baseline_records is None:
            baseline_records = records
        else:
            comparisons[name] = paired_metrics(baseline_records, records)
        print(f"两步全对 {report['pair_correct']}/{report['n']}（{report['pair_accuracy']:.1%}）",
              flush=True)

    summary = {"dataset": manifest, "checkpoint": checkpoint, "models": models, "comparisons": comparisons}
    export_csv(output_dir, models, comparisons)
    write_text(output_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"评估记录已保存至 {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    run(args.model_dir.resolve(), args.output_dir.resolve(), args.device, args.batch_size)


if __name__ == "__main__":
    main()
