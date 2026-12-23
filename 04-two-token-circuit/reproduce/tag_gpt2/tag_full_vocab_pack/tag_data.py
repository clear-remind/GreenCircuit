"""Load and validate the paired two-token tag-question dataset."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re


SPLITS = ("train", "validation", "test")
SMOKE_FAMILIES = ("can", "would")
NUMBERS = {"singular", "plural"}
PAIR_FIELDS = (
    "template_id", "family", "lemma", "singular_pronoun", "distractor_lemma",
    "distractor", "distractor_number", "relation", "predicate",
)
DISJOINT_FIELDS = ("id", "pair_id", "template_id", "prompt_body", "predicate")


def data_identity(data_dir):
    """Fingerprint the manifest that records the hashes of all input files."""
    return sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()


def _check_file(path, info):
    payload = path.read_bytes()
    if path.name != info["file"] or sha256(payload).hexdigest() != info["sha256"]:
        raise ValueError(f"{path.name} does not match the tag-question manifest.")
    return payload


def _check_token_ids(prompt, answer, target_ids, encode):
    prompt_tokens = encode(prompt)
    answer_tokens = encode(answer)
    if len(answer_tokens) != 2 or list(answer_tokens) != target_ids:
        raise ValueError("Cached answer IDs do not match a two-token GPT-2 target.")
    if encode(prompt + answer) != prompt_tokens + answer_tokens:
        raise ValueError("GPT-2 tokenization changed at the prompt/answer boundary.")
    return prompt_tokens


def _check_demonstrations(data_dir, manifest, encode):
    info = manifest["demonstrations"]
    demos = json.loads(_check_file(data_dir / "demonstrations.json", info))
    samples = demos["examples"]
    forms = manifest["answer_forms"]
    covered = set()
    for sample in samples:
        body, answer, ids = sample["prompt_body"], sample["answer"], sample["target_ids"]
        auxiliary, pronoun = answer.split()
        if (auxiliary in covered or pronoun not in {"he", "she", "they"}
                or answer != f" {auxiliary} {pronoun}" or sample["text"] != body + answer + "?"):
            raise ValueError("Invalid or repeated demonstration.")
        _check_token_ids(body, answer, ids, encode)
        if ids[0] != forms.get(auxiliary):
            raise ValueError("The demonstration auxiliary ID does not match the manifest.")
        covered.add(auxiliary)

    prefix = "\n".join(sample["text"] for sample in samples) + "\n"
    if (len(samples) != info["count"] or covered != forms.keys()
            or prefix != demos["prefix"] or len(encode(prefix)) != manifest["prefix_tokens"]):
        raise ValueError("The fixed demonstration prefix does not match the manifest.")
    words = set(re.findall(r"[a-z]+", " ".join(sample["prompt_body"] for sample in samples).lower()))
    return prefix, words


def _check_row(row, split, prefix, demo_words, forms, encode):
    number = row["number"]
    if (row["split"] != split or number not in NUMBERS or row["distractor_number"] not in NUMBERS
            or row["singular_pronoun"] not in {"he", "she"}
            or not row["pair_id"].startswith(f"{split}/{row['family']}/")
            or row["id"] != f"{row['pair_id']}/{number}"):
        raise ValueError("Inconsistent split, number or sample identifier.")

    pronoun = "they" if number == "plural" else row["singular_pronoun"]
    auxiliary = row["auxiliary"]
    negative_auxiliary = {"will": "won't", "can": "can't"}.get(auxiliary, f"{auxiliary}n't")
    body = (
        f"The {row['subject']} {row['relation']} the {row['distractor']} "
        f"{negative_auxiliary} {row['predicate']},"
    )
    prompt = prefix + body
    answer = f" {auxiliary} {pronoun}"
    if (row["main_auxiliary"] != negative_auxiliary or row["pronoun"] != pronoun
            or (row["prompt_body"], row["prompt"], row["answer"]) != (body, prompt, answer)):
        raise ValueError("The prompt or answer does not match the tag-question metadata.")
    if row["subject"] in demo_words or row["distractor"] in demo_words:
        raise ValueError("A subject or distractor appears in the demonstration sentences.")

    prompt_ids = _check_token_ids(prompt, answer, row["target_ids"], encode)
    if list(prompt_ids) != row["prompt_ids"] or row["target_ids"][0] != forms.get(auxiliary):
        raise ValueError("Cached GPT-2 prompt or auxiliary IDs do not match.")


def _check_split(rows, split, info):
    if (len(rows) != info["rows"] or len({row["id"] for row in rows}) != len(rows)
            or len({row["prompt_body"] for row in rows}) != len(rows)):
        raise ValueError(f"Unexpected row count or duplicate items in {split}.")

    groups = defaultdict(list)
    for row in rows:
        groups[row["pair_id"]].append(row)
    if len(groups) != info["pairs"]:
        raise ValueError(f"Unexpected number of pairs in {split}.")
    for pair_id, group in groups.items():
        if len(group) != 2 or {row["number"] for row in group} != NUMBERS:
            raise ValueError(f"Incomplete singular/plural pair: {pair_id}.")
        first, second = group
        if first["subject"] == second["subject"] or any(first[key] != second[key] for key in PAIR_FIELDS):
            raise ValueError(f"Singular/plural pair does not share its lexical context: {pair_id}.")

    lengths = [len(row["prompt_ids"]) for row in rows]
    counts = {
        "subject_lemmas": len({row["lemma"] for row in rows}),
        "distractor_lemmas": len({row["distractor_lemma"] for row in rows}),
        "predicates": len({row["predicate"] for row in rows}),
        "by_auxiliary": Counter(row["auxiliary"] for row in rows),
        "by_number": Counter(row["number"] for row in rows),
        "min_prompt_tokens": min(lengths),
        "max_prompt_tokens": max(lengths),
    }
    if any(value != info[key] for key, value in counts.items()):
        raise ValueError(f"The {split} split does not match the manifest statistics.")
    return groups


def _check_disjointness(splits):
    values = {}
    for name, rows in splits.items():
        subjects = {row[key] for row in rows for key in ("subject", "lemma")}
        distractors = {row[key] for row in rows for key in ("distractor", "distractor_lemma")}
        if subjects & distractors:
            raise ValueError(f"Subject and distractor vocabulary overlaps in {name}.")
        values[name] = {field: {row[field] for row in rows} for field in DISJOINT_FIELDS}
        values[name]["noun vocabulary"] = subjects | distractors

    for left, right in combinations(splits, 2):
        for field, left_values in values[left].items():
            if left_values & values[right][field]:
                raise ValueError(f"Overlapping {field} values in {left} and {right}.")


def _smoke_rows(groups):
    rows = []
    for family in SMOKE_FAMILIES:
        selected = min(pair_id for pair_id, pair in groups.items() if pair[0]["family"] == family)
        rows.extend(sorted(groups[selected], key=lambda row: row["number"] == "plural"))
    return rows


def load_splits(data_dir, tokenizer, mode="formal"):
    """Load all three validated splits, or two complete pairs per split in smoke mode."""
    if mode not in {"formal", "smoke"}:
        raise ValueError("Tag-question data mode must be 'formal' or 'smoke'.")
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["tokenizer"]["name"] != "GPT-2" or len(tokenizer) != 50257
            or len(tokenizer) != manifest["tokenizer"]["vocab_size"]):
        raise ValueError("Tag-question inputs require the standard GPT-2 tokenizer.")
    if set(manifest["splits"]) != set(SPLITS):
        raise ValueError("Expected train, validation and test in the tag-question manifest.")

    @lru_cache(maxsize=4096)
    def encode(value):
        return tuple(tokenizer.encode(value, add_special_tokens=False))

    prefix, demo_words = _check_demonstrations(data_dir, manifest, encode)
    splits, grouped = {}, {}
    for split in SPLITS:
        source = data_dir / f"{split}.jsonl"
        info = manifest["splits"][split]
        rows = []
        for line_number, line in enumerate(_check_file(source, info).splitlines(), 1):
            try:
                row = json.loads(line)
                _check_row(row, split, prefix, demo_words, manifest["answer_forms"], encode)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{source.name}:{line_number}: {error}") from error
            rows.append(row)
        splits[split] = rows
        grouped[split] = _check_split(rows, split, info)

    _check_disjointness(splits)
    if mode == "smoke":
        return {split: _smoke_rows(groups) for split, groups in grouped.items()}
    return splits
