"""Re-encode the existing full-name IOI splits with the Pythia tokenizer."""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re


SPLIT_SIZES = {"train": 1024, "validation": 256, "test": 256}
PROMPT = re.compile(
    r"When ([A-Za-z]+ [A-Za-z]+) and ([A-Za-z]+ [A-Za-z]+) went to the "
    r"([a-z]+), ([A-Za-z]+ [A-Za-z]+) gave a ([a-z]+) to"
)


def _encode_row(row, tokenizer):
    match = PROMPT.fullmatch(row["prompt"])
    if match is None or type(row["recipient_first"]) is not bool:
        raise ValueError("Unexpected full-name IOI prompt or recipient order.")
    first, second, place, subject, item = match.groups()
    recipient, giver = (first, second) if row["recipient_first"] else (second, first)
    answer = " " + recipient
    if subject != giver or row["answer"] != answer:
        raise ValueError("The answer or repeated subject disagrees with the recipient order.")

    prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
    target_ids = tokenizer.encode(answer, add_special_tokens=False)
    first_name, surname = recipient.split()
    pieces = [tokenizer.decode([token], clean_up_tokenization_spaces=False) for token in target_ids]
    if len(target_ids) != 2 or pieces != [" " + first_name, " " + surname]:
        raise ValueError(f"Pythia must encode the given name and surname as one token each: {answer!r}")
    if tokenizer.encode(row["prompt"] + answer, add_special_tokens=False) != prompt_ids + target_ids:
        raise ValueError("Tokenization changed at the prompt and answer boundary.")

    return {**row, "prompt_ids": prompt_ids, "target_ids": target_ids, "place": place, "item": item}, first.split() + second.split()


def _check_pairs(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["pair_id"]].append(row)

    for pair_id, pair in grouped.items():
        if len(pair) != 2:
            raise ValueError(f"Expected exactly two rows in surname-swap pair {pair_id}.")
        left, right = pair
        left_names = [name.split() for name in PROMPT.fullmatch(left["prompt"]).groups()[:2]]
        right_names = [name.split() for name in PROMPT.fullmatch(right["prompt"]).groups()[:2]]
        if (left["recipient_first"] != right["recipient_first"]
                or left["place"] != right["place"] or left["item"] != right["item"]
                or [name[0] for name in left_names] != [name[0] for name in right_names]
                or [name[1] for name in left_names] != [name[1] for name in reversed(right_names)]
                or left["target_ids"][0] != right["target_ids"][0]
                or left["target_ids"][1] == right["target_ids"][1]):
            raise ValueError(f"Invalid surname swap in pair {pair_id}.")
    return grouped


def _smoke_rows(grouped):
    rows_by_order = {True: [], False: []}
    for pair in grouped.values():
        sample = rows_by_order[pair[0]["recipient_first"]]
        if len(sample) < 4:
            sample.extend(pair)
    return rows_by_order[True] + rows_by_order[False]


def load_splits(data_dir, tokenizer, mode="formal"):
    if mode not in {"smoke", "formal"}:
        raise ValueError("Mode must be smoke or formal.")
    data_dir = Path(data_dir)
    splits, name_vocabularies, prompts = {}, {}, {}
    for name, expected_size in SPLIT_SIZES.items():
        path = data_dir / f"{name}.jsonl"
        rows, names = [], set()
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row, row_names = _encode_row(json.loads(line), tokenizer)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path.name}:{number}: {error}") from error
                rows.append(row)
                names.update(row_names)
        unique_prompts = {row["prompt"] for row in rows}
        if len(rows) != expected_size or len(unique_prompts) != expected_size:
            raise ValueError(f"Expected {expected_size} distinct prompts in {name}.")
        pairs = _check_pairs(rows)
        splits[name] = _smoke_rows(pairs) if mode == "smoke" else rows
        if mode == "smoke" and len(splits[name]) != 8:
            raise ValueError(f"Smoke mode needs two pairs per recipient order in {name}.")
        name_vocabularies[name], prompts[name] = names, unique_prompts

    if any(prompts[left] & prompts[right] for left, right in combinations(prompts, 2)):
        raise ValueError("IOI prompts overlap between splits.")
    if name_vocabularies["test"] & (name_vocabularies["train"] | name_vocabularies["validation"]):
        raise ValueError("The independent test set reuses training or validation names.")
    return splits
