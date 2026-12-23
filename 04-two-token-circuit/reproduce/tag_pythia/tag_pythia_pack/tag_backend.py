"""Score two-token English question tags over the full Pythia vocabulary."""

from collections import defaultdict

import torch

from pythia_backend import PythiaIOIBackend


class PythiaTagBackend(PythiaIOIBackend):
    # Long fixed prefixes amplify float32 rounding differences between the
    # routed einsum and the unrestricted sum. Still require identical top-1s.
    preflight_atol = 1e-2
    preflight_rtol = 0.0
    preflight_match_argmax = True

    @torch.inference_mode()
    def evaluate(self, cases, gates=None, batch_size=4):
        """Decode the auxiliary and pronoun, then score the pronoun under the gold auxiliary."""
        if not cases or batch_size < 1:
            raise ValueError("Evaluation requires cases and a positive batch size.")

        runtime_masks = self._pack_runtime_masks(gates)

        def next_tokens(prefixes):
            logits = self._logits(prefixes, slots=1, runtime_masks=runtime_masks)
            return logits[:, 0].argmax(-1).tolist()

        metadata_fields = (
            "id", "pair_id", "template_id", "family", "auxiliary", "main_auxiliary",
            "pronoun", "number", "distractor_number", "prompt_body", "answer", "target_ids",
        )
        records = []
        for start in range(0, len(cases), batch_size):
            batch = cases[start:start + batch_size]
            prefixes = [list(case["prompt_ids"]) for case in batch]
            auxiliaries = next_tokens(prefixes)
            generated_prefixes = [prefix + [token] for prefix, token in zip(prefixes, auxiliaries, strict=True)]
            pronouns = next_tokens(generated_prefixes)

            gold_prefix_pronouns = pronouns.copy()
            misses = [i for i, case in enumerate(batch) if auxiliaries[i] != case["target_ids"][0]]
            if misses:
                gold_prefixes = [prefixes[i] + [batch[i]["target_ids"][0]] for i in misses]
                for i, token in zip(misses, next_tokens(gold_prefixes), strict=True):
                    gold_prefix_pronouns[i] = token

            for case, auxiliary, pronoun, gold_prefix_pronoun in zip(
                batch, auxiliaries, pronouns, gold_prefix_pronouns, strict=True,
            ):
                gold_auxiliary, gold_pronoun = case["target_ids"]
                generated_ids = [auxiliary, pronoun]
                first_correct = auxiliary == gold_auxiliary
                second_correct = pronoun == gold_pronoun
                records.append({
                    **{key: case[key] for key in metadata_fields},
                    "generated_ids": generated_ids,
                    "prediction": self.tokenizer.decode(generated_ids, clean_up_tokenization_spaces=False),
                    "gold_prefix_pronoun_id": gold_prefix_pronoun,
                    "first_correct": first_correct,
                    "second_correct": second_correct,
                    "gold_second_correct": gold_prefix_pronoun == gold_pronoun,
                    "pair_correct": first_correct and second_correct,
                })
        return self._summarize(records)

    @staticmethod
    def _summarize(records):
        def metrics(rows):
            n = len(rows)
            counts = {
                key: sum(row[key] for row in rows)
                for key in ("first_correct", "second_correct", "gold_second_correct", "pair_correct")
            }
            return {
                "n": n,
                **counts,
                "first_accuracy": counts["first_correct"] / n,
                "second_accuracy": counts["second_correct"] / n,
                "gold_second_accuracy": counts["gold_second_correct"] / n,
                "pair_accuracy": counts["pair_correct"] / n,
            }

        pairs = defaultdict(list)
        groups = {field: defaultdict(list) for field in ("auxiliary", "pronoun", "number", "family")}
        for record in records:
            pairs[record["pair_id"]].append(record)
            for field, field_groups in groups.items():
                field_groups[record[field]].append(record)

        complete_pairs = [
            rows for rows in pairs.values()
            if len(rows) == 2 and {row["number"] for row in rows} == {"singular", "plural"}
        ]
        both_correct = sum(all(row["pair_correct"] for row in rows) for rows in complete_pairs)
        return {
            **metrics(records),
            "paired_n": len(complete_pairs),
            "paired_both_correct": both_correct,
            "paired_accuracy": both_correct / len(complete_pairs) if complete_pairs else None,
            **{
                f"by_{field}": {value: metrics(rows) for value, rows in sorted(field_groups.items())}
                for field, field_groups in groups.items()
            },
            "records": records,
        }
