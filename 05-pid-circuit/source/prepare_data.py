"""Reproduce the v1 supervised and model-generated PID candidate splits."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil

from pid_evaluation import evaluate_pid, parse_pid


SOURCE_FILE = "pid_sft_messages_40000.jsonl"
SOURCE_DOI = "10.5281/zenodo.21669697"
PLANT_TYPES = ("first_order", "second_order")
VAL_PER_TYPE = 20
TEST_PER_TYPE = 40


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def plant_key(plant):
    plant_type = plant["plant_type"]
    if plant_type == "first_order":
        lags = (float(plant["t"]),)
    elif plant_type == "second_order":
        lags = tuple(sorted((float(plant["tau1"]), float(plant["tau2"]))))
    else:
        raise ValueError(f"Unknown plant type {plant_type!r}")
    return (
        plant_type,
        float(plant["k"]),
        lags,
        float(plant["time_delay"]),
        float(plant["setpoint"]),
    )


def depth_zero_prompt(messages):
    prompt = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
    ]
    if [message["role"] for message in prompt] != ["system", "user"]:
        raise ValueError("Expected a depth-zero system and user prompt without a target.")
    return prompt


def render_gains(gains):
    values = [repr(value).removesuffix(".0") for value in gains]
    return f"P:{values[0]}; I:{values[1]}; D:{values[2]}"


def archived_cases(archive, predictions):
    predictions_by_id = defaultdict(list)
    with predictions.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            predictions_by_id[row["id"]].append(row)

    recomputed = Counter()
    cases = []
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            prompt = depth_zero_prompt(row["messages"])
            gains = parse_pid(row["reference_completion"])
            if gains is None:
                raise ValueError(f"Unparseable archived reference {row['id']}")
            positive = render_gains(gains)
            if not evaluate_pid(positive, row["plant"])["accepted"]:
                raise ValueError(f"Archived reference did not pass {row['id']}")
            if positive in prompt[-1]["content"]:
                raise ValueError(f"Reference string occurs in the prompt for {row['id']}")

            attempts = predictions_by_id.pop(row["id"])
            if len(attempts) != 10 or len({item["trial"] for item in attempts}) != 10:
                raise ValueError(f"Expected ten different archived attempts for {row['id']}")
            negative_gains = set()
            for attempt in attempts:
                recorded = attempt["evaluation"]
                recomputed["archive_attempts"] += 1
                recomputed["archive_passes"] += bool(recorded["accepted"])
                if recorded["parsed"] and not recorded["accepted"]:
                    candidate = parse_pid(attempt["completion"])
                    if candidate is not None and candidate != gains:
                        negative_gains.add(candidate)
            negatives = []
            for candidate in sorted(negative_gains):
                text = render_gains(candidate)
                result = evaluate_pid(text, row["plant"])
                if result["parsed"] and result["canonical_format"] and not result["accepted"]:
                    negatives.append(text)
                else:
                    recomputed["negative_rechecks_excluded"] += 1
            cases.append({
                "id": row["id"],
                "plant_id": row["plant_id"],
                "plant": row["plant"],
                "messages": prompt,
                "positive": positive,
                "negatives": negatives,
            })
    if predictions_by_id or len(cases) != 200:
        raise ValueError("The archived cases and predictions did not align exactly.")
    return cases, recomputed


def train_validation(cases, seed):
    rng = random.Random(seed)
    train, validation = [], []
    for kind in PLANT_TYPES:
        cohort = [case for case in cases if case["plant"]["plant_type"] == kind]
        if len(cohort) != 100:
            raise ValueError(f"Expected 100 archived plants for {kind}")
        grouped = {
            available: [row for row in cohort if bool(row["negatives"]) == available]
            for available in (False, True)
        }
        val_paired = round(VAL_PER_TYPE * len(grouped[True]) / len(cohort))
        for available, rows in grouped.items():
            rows.sort(key=lambda row: row["id"])
            rng.shuffle(rows)
            val_count = val_paired if available else VAL_PER_TYPE - val_paired
            validation.extend(rows[:val_count])
            train.extend(rows[val_count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def first_held_out(source, cases, seed):
    excluded = {plant_key(row["plant"]) for row in cases}
    old_ids = {row["plant_id"] for row in cases}
    old_lines = {int(row["id"].rsplit("-", 1)[-1]) for row in cases}
    old_prompts = {canonical_json(row["messages"]) for row in cases}
    ranked = defaultdict(list)
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line_number in old_lines:
                continue
            original = json.loads(line)
            metadata = original["metadata"]
            if metadata["feedback_depth"] != 0:
                continue
            plant = metadata["plant"]
            key = plant_key(plant)
            if key in excluded:
                continue
            raw_messages = original["messages"]
            if raw_messages[-1]["role"] != "assistant":
                raise ValueError(f"Missing final answer in original line {line_number}")
            messages = depth_zero_prompt(raw_messages[:-1])
            if canonical_json(messages) in old_prompts:
                continue
            if raw_messages[-1]["content"] in messages[-1]["content"]:
                continue
            plant_id = hashlib.sha256(canonical_json(plant).encode()).hexdigest()[:20]
            if plant_id in old_ids:
                continue
            rank = hashlib.sha256(f"{seed}:test:{line_number}".encode()).hexdigest()
            ranked[plant["plant_type"]].append((
                rank, key,
                {
                    "id": f"sft-v1-line-{line_number:06d}",
                    "plant_id": plant_id,
                    "plant": plant,
                    "messages": messages,
                },
            ))

    kept, seen_plants, seen_prompts = [], set(), set()
    for kind in PLANT_TYPES:
        count = 0
        for _, key, row in sorted(ranked[kind], key=lambda record: record[0]):
            prompt = canonical_json(row["messages"])
            if key in seen_plants or prompt in seen_prompts:
                continue
            seen_plants.add(key)
            seen_prompts.add(prompt)
            kept.append(row)
            count += 1
            if count == TEST_PER_TYPE:
                break
        if count != TEST_PER_TYPE:
            raise ValueError(f"Could not find {TEST_PER_TYPE} new {kind} plant cases")
    random.Random(seed + 1).shuffle(kept)
    return kept


def verify_splits(splits):
    seen, seen_ids, seen_prompts = set(), set(), set()
    for split_name, rows in splits.items():
        for row in rows:
            key = plant_key(row["plant"])
            prompt = canonical_json(row["messages"])
            if key in seen or row["plant_id"] in seen_ids or prompt in seen_prompts:
                raise ValueError(f"Reused physical plant, ID, or prompt in {split_name}: {row['id']}")
            seen.add(key)
            seen_ids.add(row["plant_id"])
            seen_prompts.add(prompt)
    for row in splits["test"]:
        if "positive" in row or "negatives" in row:
            raise ValueError("The independent test set must not store candidate answers.")


def split_summary(path, rows):
    info = {
        "sha256": sha256_file(path),
        "cases": len(rows),
        "by_plant_type": dict(Counter(row["plant"]["plant_type"] for row in rows)),
    }
    if "positive" in rows[0]:
        info.update({
            "positive_cases": len(rows),
            "paired_cases": sum(bool(row["negatives"]) for row in rows),
            "distinct_negative_triplets": sum(len(row["negatives"]) for row in rows),
            "paired_cases_by_plant_type": dict(Counter(
                row["plant"]["plant_type"] for row in rows if row["negatives"]
            )),
        })
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    source = args.dataset_dir / SOURCE_FILE
    cases, checks = archived_cases(args.archive, args.predictions)
    print(f"Verified {len(cases)} archived positives and "
          f"{sum(len(row['negatives']) for row in cases)} distinct negatives", flush=True)
    train, validation = train_validation(cases, args.seed)
    test = first_held_out(source, cases, args.seed)
    splits = {"train": train, "validation": validation, "test": test}
    verify_splits(splits)
    args.output.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, rows in splits.items():
        path = args.output / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(canonical_json(row) + "\n")
        result[name] = split_summary(path, rows)

    shutil.copyfile(args.dataset_dir / "LICENSE-DATA", args.output / "LICENSE-DATA")
    manifest = {
        "schema_version": 1,
        "source": {
            "title": "LLMPIDTuner Balanced SFT Dataset v1.0.0",
            "doi": SOURCE_DOI,
            "authors": [
                "Zhoupeng Shou", "Xiaodong Hong", "Congjing Ren", "Jingdai Wang",
                "Yongrong Yang", "Zuwei Liao",
            ],
            "license": "CC-BY-NC-4.0",
            "license_text": "LICENSE-DATA",
            "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
            "source_jsonl_sha256": sha256_file(source),
            "archive_sha256": sha256_file(args.archive),
            "predictions_sha256": sha256_file(args.predictions),
        },
        "seed": args.seed,
        "splits": result,
        "archive_checks": dict(checks),
        "selection": {
            "train_validation": "Archived cases, stratified by plant type and negative availability.",
            "test": "New depth-zero source cases sampled by SHA-256 rank, balanced by plant type.",
            "disjointness": "Physical plant signatures, plant IDs and original prompts checked globally.",
            "test_labels": "Test cases retain the original prompt and simulator plant only.",
            "labels": "Archive reference positives and model failure negatives re-evaluated in the simulator "
                      "after canonical formatting. Negatives deduplicated within each plant.",
        },
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (args.output / "manifest.json").write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
