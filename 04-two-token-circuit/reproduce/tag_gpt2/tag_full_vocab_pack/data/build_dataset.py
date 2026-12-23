"""Build the paired, GPT-2-tokenized tag-question benchmark."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import random
import re

from tokenizers import ByteLevelBPETokenizer


SEED = 14042
OUT = Path(__file__).resolve().parent

# The order and wording are fixed before constructing the splits.
DEMOS = (
    ("is", "she", "Nina isn't tired,"),
    ("are", "they", "The librarians aren't busy,"),
    ("was", "she", "Lucy wasn't cold,"),
    ("were", "they", "The passengers weren't cold,"),
    ("has", "she", "The singer hasn't finished,"),
    ("have", "they", "The workers haven't arrived,"),
    ("had", "he", "Joseph hadn't read the letter,"),
    ("do", "they", "The beans don't grow here,"),
    ("does", "he", "Charles doesn't eat meat,"),
    ("did", "he", "Peter didn't buy the book,"),
    ("can", "they", "The children can't sleep,"),
    ("could", "she", "Hannah couldn't drive,"),
    ("will", "he", "Kevin won't drive today,"),
    ("would", "they", "The cooks wouldn't share the recipe,"),
)

# A pair changes the head noun's number while keeping the nearby noun fixed.
FORMS = {
    "be_present": ("is", "isn't", "are", "aren't"),
    "be_past": ("was", "wasn't", "were", "weren't"),
    "have_present": ("has", "hasn't", "have", "haven't"),
    "have_past": ("had", "hadn't", "had", "hadn't"),
    "do_present": ("does", "doesn't", "do", "don't"),
    "do_past": ("did", "didn't", "did", "didn't"),
    "can": ("can", "can't", "can", "can't"),
    "could": ("could", "couldn't", "could", "couldn't"),
    "will": ("will", "won't", "will", "won't"),
    "would": ("would", "wouldn't", "would", "wouldn't"),
}

# A lemma's singular and plural forms stay in one split.
SUBJECTS = {
    "train": {
        "he": "man:men boy:boys father:fathers son:sons brother:brothers "
              "uncle:uncles husband:husbands grandfather:grandfathers "
              "nephew:nephews grandson:grandsons",
        "she": "woman:women girl:girls mother:mothers daughter:daughters sister:sisters "
               "aunt:aunts wife:wives grandmother:grandmothers "
               "niece:nieces granddaughter:granddaughters",
    },
    "validation": {
        "he": "king:kings prince:princes actor:actors groom:grooms stepfather:stepfathers "
              "stepbrother:stepbrothers godfather:godfathers widower:widowers",
        "she": "queen:queens princess:princesses actress:actresses bride:brides "
               "stepmother:stepmothers stepsister:stepsisters godmother:godmothers widow:widows",
    },
    "test": {
        "he": "duke:dukes baron:barons emperor:emperors headmaster:headmasters "
              "landlord:landlords monk:monks cowboy:cowboys abbot:abbots",
        "she": "duchess:duchesses baroness:baronesses empress:empresses "
               "headmistress:headmistresses landlady:landladies nun:nuns "
               "cowgirl:cowgirls hostess:hostesses",
    },
}

DISTRACTORS = {
    "train": "visitor:visitors driver:drivers tourist:tourists cashier:cashiers "
             "waiter:waiters nurse:nurses dancer:dancers cyclist:cyclists "
             "porter:porters farmer:farmers sailor:sailors pilot:pilots",
    "validation": "guard:guards mechanic:mechanics photographer:photographers "
                  "clerk:clerks musician:musicians painter:painters "
                  "writer:writers baker:bakers",
    "test": "plumber:plumbers carpenter:carpenters assistant:assistants "
            "tailor:tailors referee:referees shopper:shoppers "
            "optician:opticians florist:florists",
}

RELATIONS = ("near", "beside", "behind", "across from")

# Predicates are held out by split, so the test also changes the rest of the clause.
PREDICATES = {
    "be_present": (
        ("ready for the meeting", "on duty", "in a hurry", "able to see the entrance"),
        ("prepared for the journey", "responsible for the delay", "at the right address"),
        ("afraid of the storm", "familiar with the neighborhood", "waiting for a taxi"),
    ),
    "be_past": (
        ("asleep during the flight", "worried about the delay", "in the lobby", "close to the exit"),
        ("awake at sunrise", "visible from the street", "free that evening"),
        ("surprised by the announcement", "ready to leave", "in the main hall"),
    ),
    "have_present": (
        ("packed the bags", "seen the new schedule", "returned the keys", "heard the announcement"),
        ("read the instructions", "printed the invitation", "reached the station"),
        ("locked the front door", "checked the weather", "received a reply"),
    ),
    "have_past": (
        ("met the organizer before", "eaten anything by noon", "put away the luggage", "finished lunch"),
        ("saved the message yet", "closed the shop by then", "called for help"),
        ("visited the gallery before", "opened the gate by then", "paid the bill yet"),
    ),
    "do_present": (
        ("work in this building", "take the early train", "know the password", "live on this street"),
        ("need a seat near the aisle", "use that entrance", "object to the change"),
        ("speak French", "carry an umbrella", "eat breakfast here"),
    ),
    "do_past": (
        ("notice the sign", "leave a message", "catch the last bus", "bring a coat"),
        ("hear the bell", "find the envelope", "buy any tickets"),
        ("attend the opening", "set an alarm", "lock the side door"),
    ),
    "can": (
        ("see over the fence", "lift the package", "open the window", "find a free seat"),
        ("hear the speaker", "reach the top shelf", "read the notice from here"),
        ("swim across the pool", "fit through the doorway", "solve the puzzle alone"),
    ),
    "could": (
        ("remember the address", "see anything in the fog", "read the faded sign", "make out the street name"),
        ("move the heavy table", "hear the music outside", "understand the question"),
        ("reach the handle", "find the path in the dark", "see the stage from there"),
    ),
    "will": (
        ("come back before noon", "wait for the next bus", "arrive until tomorrow", "need the room tonight"),
        ("use the car tomorrow", "stay for the reception", "forget the appointment"),
        ("be at the ceremony", "leave before sunrise", "take a seat in the front row"),
    ),
    "would": (
        ("accept such an offer", "change the plan without asking", "want to miss the show", "take that risk"),
        ("refuse a reasonable request", "sign a blank form", "leave a guest outside"),
        ("ignore that warning", "give up so easily", "tell anyone the secret"),
    ),
}

# The entries give singular/plural pair counts, rather than individual item counts.
PAIR_COUNTS = {
    "train": dict(zip(FORMS, (73, 73, 73, 37, 73, 37, 37, 37, 36, 36), strict=True)),
    "validation": dict(zip(FORMS, (19, 18, 18, 9, 18, 9, 9, 10, 9, 9), strict=True)),
    "test": dict(zip(FORMS, (18, 19, 18, 9, 18, 9, 9, 9, 9, 10), strict=True)),
}
SIZES = {"train": 1024, "validation": 256, "test": 256}


def noun_forms(spec):
    return [tuple(item.split(":")) for item in spec.split()]


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def checked_ids(tokenizer, prompt, answer):
    prompt_ids = encode(tokenizer, prompt)
    target_ids = encode(tokenizer, answer)
    if len(target_ids) != 2 or encode(tokenizer, prompt + answer) != prompt_ids + target_ids:
        raise ValueError(f"Unstable GPT-2 answer boundary: {prompt[-130:]!r} -> {answer!r}")
    if [tokenizer.decode([token]) for token in target_ids] != [
        " " + word for word in answer.split()
    ]:
        raise ValueError(f"Answer must contain an auxiliary token and a pronoun token: {answer!r}")
    return prompt_ids, target_ids


def make_demonstrations(tokenizer):
    demos = []
    for index, (auxiliary, pronoun, body) in enumerate(DEMOS, 1):
        answer = f" {auxiliary} {pronoun}"
        _, target_ids = checked_ids(tokenizer, body, answer)
        demos.append({
            "id": f"demo/{index:02}",
            "prompt_body": body,
            "answer": answer,
            "target_ids": target_ids,
            "text": body + answer + "?",
        })
    return demos


def family_pairs(split, count, predicates, rng, offset):
    distractors = noun_forms(DISTRACTORS[split])
    groups = {}
    for pronoun, distractor_number in product(("he", "she"), ("singular", "plural")):
        options = list(product(noun_forms(SUBJECTS[split][pronoun]), distractors, RELATIONS, predicates))
        rng.shuffle(options)
        groups[(pronoun, distractor_number)] = iter(options)
    group_keys = list(groups)
    for index in range(count):
        pronoun, distractor_number = group_keys[(index + offset) % 4]
        subject, distractor, relation, predicate = next(groups[(pronoun, distractor_number)])
        yield subject, pronoun, distractor, distractor_number, relation, predicate


def make_split(split, split_index, prefix, tokenizer):
    rows = []
    rng = random.Random(SEED + split_index)
    for offset, (family, count) in enumerate(PAIR_COUNTS[split].items()):
        predicates = PREDICATES[family][split_index]
        for index, pair in enumerate(family_pairs(split, count, predicates, rng, offset), 1):
            (subject, pronoun, distractor, distractor_number, relation, predicate) = pair
            near_noun = distractor[distractor_number == "plural"]
            pair_id = f"{split}/{family}/{index:03}"
            for plural, number in enumerate(("singular", "plural")):
                auxiliary, negative = FORMS[family][2 * plural:2 * plural + 2]
                tag_pronoun = "they" if plural else pronoun
                body = f"The {subject[plural]} {relation} the {near_noun} {negative} {predicate},"
                answer = f" {auxiliary} {tag_pronoun}"
                prompt = prefix + body
                prompt_ids, target_ids = checked_ids(tokenizer, prompt, answer)
                rows.append({
                    "id": f"{pair_id}/{number}",
                    "split": split,
                    "pair_id": pair_id,
                    "template_id": f"{split}/{family}/{predicates.index(predicate) + 1}",
                    "family": family,
                    "auxiliary": auxiliary,
                    "main_auxiliary": negative,
                    "pronoun": tag_pronoun,
                    "singular_pronoun": pronoun,
                    "lemma": subject[0],
                    "subject": subject[plural],
                    "number": number,
                    "distractor_lemma": distractor[0],
                    "distractor_number": distractor_number,
                    "distractor": near_noun,
                    "relation": relation,
                    "predicate": predicate,
                    "prompt_body": body,
                    "prompt": prompt,
                    "prompt_ids": prompt_ids,
                    "answer": answer,
                    "target_ids": target_ids,
                })
    rng.shuffle(rows)
    return rows


def verify(demos, splits):
    demo_bodies = {row["prompt_body"] for row in demos}
    demo_words = set(re.findall(r"[a-z]+", " ".join(demo_bodies).lower()))
    coverage = {auxiliary for auxiliary, _, _ in DEMOS}
    if len(demos) != 14 or len(coverage) != len(demos):
        raise ValueError("Need exactly one demonstration per surface auxiliary.")
    disjoint_fields = ("id", "pair_id", "template_id", "lemma", "subject", "distractor_lemma",
                       "distractor", "predicate", "prompt_body")
    for split, rows in splits.items():
        if len(rows) != SIZES[split] or len({row["prompt_body"] for row in rows}) != len(rows):
            raise ValueError(f"Unexpected count or duplicate prompt in {split}.")
        if {row["auxiliary"] for row in rows} != coverage:
            raise ValueError(f"Missing auxiliary forms in {split}.")
        pairs = defaultdict(list)
        distractor_forms = set()
        for row in rows:
            pairs[row["pair_id"]].append(row)
            distractor_forms.add(row["distractor"])
            if row["subject"] in demo_words or row["distractor"] in demo_words:
                raise ValueError(f"A demo noun is reused in {row['id']}.")
        if {row["subject"] for row in rows} & distractor_forms:
            raise ValueError(f"Subject and distractor lexicons overlap in {split}.")
        for pair in pairs.values():
            if len(pair) != 2 or {row["number"] for row in pair} != {"singular", "plural"}:
                raise ValueError(f"Incomplete number pair: {pair[0]['pair_id']}")
            for key in ("lemma", "family", "relation", "predicate", "distractor", "distractor_number"):
                if pair[0][key] != pair[1][key]:
                    raise ValueError(f"Unexpected change of {key} in {pair[0]['pair_id']}.")
    for left, right in combinations(splits, 2):
        for field in disjoint_fields:
            if {row[field] for row in splits[left]} & {row[field] for row in splits[right]}:
                raise ValueError(f"{field} overlaps between {left} and {right}.")
        left_nouns = {row[key] for row in splits[left] for key in ("subject", "distractor")}
        right_nouns = {row[key] for row in splits[right] for key in ("subject", "distractor")}
        if left_nouns & right_nouns:
            raise ValueError(f"Cross-role noun overlap between {left} and {right}.")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", required=True, type=Path,
                        help="Directory containing the local GPT-2 vocab.json and merges.txt.")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    vocab = args.tokenizer_dir / "vocab.json"
    merges = args.tokenizer_dir / "merges.txt"
    tokenizer = ByteLevelBPETokenizer(str(vocab), str(merges))
    if tokenizer.get_vocab_size() != 50257:
        raise ValueError("Expected the original 50,257-token GPT-2 vocabulary.")
    demo_tokenizer_ids = {auxiliary: encode(tokenizer, " " + auxiliary)[0] for auxiliary, _, _ in DEMOS}
    for auxiliary, token_id in demo_tokenizer_ids.items():
        if encode(tokenizer, " " + auxiliary) != [token_id]:
            raise ValueError(f"Expected one token for {auxiliary}.")
    demos = make_demonstrations(tokenizer)
    prefix = "\n".join(demo["text"] for demo in demos) + "\n"
    splits = {
        split: make_split(split, index, prefix, tokenizer)
        for index, split in enumerate(SIZES)
    }
    verify(demos, splits)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    demo_path = args.output_dir / "demonstrations.json"
    write_json(demo_path, {"prefix": prefix, "examples": demos})
    manifest = {
        "task": "Two-token canonical tag questions, negative matrix clause and affirmative tag",
        "version": "1.0.0",
        "seed": SEED,
        "source": "Synthetic English templates and curated word lists",
        "tokenizer": {
            "name": "GPT-2",
            "vocab_size": 50257,
            "vocab_sha256": sha256(vocab),
            "merges_sha256": sha256(merges),
        },
        "answer_forms": demo_tokenizer_ids,
        "prefix_tokens": len(encode(tokenizer, prefix)),
        "demonstrations": {"file": demo_path.name, "count": len(demos), "sha256": sha256(demo_path)},
        "splits": {},
    }
    for split, rows in splits.items():
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["splits"][split] = {
            "file": path.name,
            "rows": len(rows),
            "pairs": len({row["pair_id"] for row in rows}),
            "subject_lemmas": len({row["lemma"] for row in rows}),
            "distractor_lemmas": len({row["distractor_lemma"] for row in rows}),
            "predicates": len({row["predicate"] for row in rows}),
            "by_auxiliary": dict(sorted(Counter(row["auxiliary"] for row in rows).items())),
            "by_number": dict(sorted(Counter(row["number"] for row in rows).items())),
            "min_prompt_tokens": min(len(row["prompt_ids"]) for row in rows),
            "max_prompt_tokens": max(len(row["prompt_ids"]) for row in rows),
            "sha256": sha256(path),
        }
    write_json(args.output_dir / "manifest.json", manifest)
    print(" / ".join(f"{split}: {len(rows)}" for split, rows in splits.items()))


if __name__ == "__main__":
    main()
