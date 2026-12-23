"""Two independent candidate comparisons on a fixed OASR edge mask."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformerConfig

from circuit_discovery.models.modeling_gpt import CircuitGPT
from fullname_backend import FullnameBackend


class ChoiceBackend(FullnameBackend):
    @staticmethod
    def load_model(model_path, device):
        """Load either an OASR state dict with folded layer norms or local HF GPT-2."""
        path = Path(model_path).expanduser().resolve()
        if path.is_dir():
            return FullnameBackend.load_model(path, device)
        if not path.is_file():
            raise FileNotFoundError(f'GPT-2 checkpoint not found: {path}')
        if path.suffix.lower() not in {'.pt', '.pth'}:
            raise ValueError('Pass an OASR GPT-2 Small .pt file or a local HF GPT-2 directory.')

        # These are the architecture settings for the already processed OASR
        # checkpoint. Its affine layer norms have been folded into the weights.
        config = HookedTransformerConfig(
            n_layers=12, d_model=768, n_ctx=1024, d_head=64, n_heads=12, d_mlp=3072,
            d_vocab=50257, act_fn='gelu_new', normalization_type='LNPre', eps=1e-5,
            device='cpu', dtype=torch.float32, init_weights=False,
        )
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if not isinstance(state, dict) or 'embed.W_E' not in state or 'unembed.W_U' not in state:
            raise ValueError('This file is not an OASR GPT-2 Small state dict.')
        model = CircuitGPT(config, device=str(device))
        missing = model.load_state_dict(state, strict=False).missing_keys
        missing_parameters = set(missing).intersection(dict(model.named_parameters()))
        if missing_parameters:
            raise ValueError(f'Missing OASR parameters in {path.name}: {sorted(missing_parameters)}')
        return model.eval().requires_grad_(False)

    def connected_mask(self, mask):
        """Retain only enabled edges on complete input-to-output paths."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.edge_count,):
            raise ValueError(f'Expected a flat mask of length {self.edge_count}.')
        connected = self.topology._connected(set(np.flatnonzero(mask)))
        result = np.zeros(self.edge_count, dtype=bool)
        result[list(connected)] = True
        return result

    def _candidate_ids(self, cases):
        return torch.tensor([case['candidate_ids'] for case in cases], device=self.device)

    def _choice_logits(self, prefixes, candidates, runtime_masks):
        return self._logits(
            prefixes, slots=candidates.shape[1], runtime_masks=runtime_masks,
        ).gather(-1, candidates)

    def teacher_logits(self, cases, gates=None):
        """Return [batch, 2 positions, 2 options], with the gold first name in the input."""
        prefixes = [list(case['prompt_ids']) + [case['target_ids'][0]] for case in cases]
        return self._choice_logits(prefixes, self._candidate_ids(cases), self._pack_runtime_masks(gates))

    @staticmethod
    def _chosen_ids(logits, candidates):
        return candidates.gather(-1, logits.argmax(-1, keepdim=True)).flatten().tolist()

    @torch.inference_mode()
    def evaluate(self, cases, gates=None, batch_size=16):
        """Decode first name, then surname, under the same mask and fixed candidate sets."""
        if not cases or batch_size < 1:
            raise ValueError('Evaluation requires cases and a positive batch size.')
        runtime_masks = self._pack_runtime_masks(gates)
        records = []
        for start in range(0, len(cases), batch_size):
            batch = cases[start:start + batch_size]
            options = self._candidate_ids(batch)
            prefixes = [list(case['prompt_ids']) for case in batch]
            name_logits = self._choice_logits(prefixes, options[:, :1], runtime_masks)[:, 0]
            names = self._chosen_ids(name_logits, options[:, 0])
            generated = [prefix + [name] for prefix, name in zip(prefixes, names, strict=True)]
            surname_logits = self._choice_logits(generated, options[:, 1:], runtime_masks)[:, 0]
            surnames = self._chosen_ids(surname_logits, options[:, 1])

            # The gold-prefix surname comparison is diagnostic only. Reuse the
            # actual result where the model already generated the gold first name.
            gold_surname_logits = surname_logits.clone()
            misses = [i for i, case in enumerate(batch) if names[i] != case['target_ids'][0]]
            if misses:
                gold_prefixes = [prefixes[i] + [batch[i]['target_ids'][0]] for i in misses]
                gold_surname_logits[misses] = self._choice_logits(
                    gold_prefixes, options[misses, 1:], runtime_masks,
                )[:, 0]
            gold_surnames = self._chosen_ids(gold_surname_logits, options[:, 1])
            labels = torch.tensor([case['label_indices'] for case in batch], device=self.device)
            ce = 0.5 * (
                F.cross_entropy(name_logits, labels[:, 0], reduction='none')
                + F.cross_entropy(gold_surname_logits, labels[:, 1], reduction='none')
            )
            for case, name, surname, oracle, loss in zip(
                batch, names, surnames, gold_surnames, ce.tolist(), strict=True,
            ):
                target_name, target_surname = case['target_ids']
                correct_name = name == target_name
                correct_surname = surname == target_surname
                records.append({
                    'pair_id': case['pair_id'], 'recipient_first': case['recipient_first'],
                    'prompt': case['prompt'], 'answer': case['answer'],
                    'target_ids': [target_name, target_surname], 'candidate_ids': case['candidate_ids'],
                    'place': case.get('place'), 'item': case.get('item'),
                    'generated_ids': [name, surname], 'gold_prefix_surname_id': oracle,
                    'first_correct': correct_name, 'surname_correct': correct_surname,
                    'pair_correct': correct_name and correct_surname,
                    'gold_surname_correct': oracle == target_surname, 'ce': loss,
                })
        return self._summarize(records)

    @staticmethod
    def _summarize(records):
        def summarize(items):
            counts = {key: sum(row[key] for row in items) for key in
                      ('first_correct', 'surname_correct', 'pair_correct', 'gold_surname_correct')}
            return {
                'n': len(items), **counts,
                'first_accuracy': counts['first_correct'] / len(items),
                'surname_accuracy': counts['surname_correct'] / len(items),
                'pair_accuracy': counts['pair_correct'] / len(items),
                'gold_surname_accuracy': counts['gold_surname_correct'] / len(items),
                'surname_given_correct_first': counts['pair_correct'] / counts['first_correct']
                if counts['first_correct'] else None,
                'mean_ce': sum(row['ce'] for row in items) / len(items),
            }

        swaps, by_setting, by_order = defaultdict(list), defaultdict(list), defaultdict(list)
        for row in records:
            swaps[row['pair_id']].append(row['pair_correct'])
            by_order['recipient_first' if row['recipient_first'] else 'recipient_second'].append(row)
            if row['place'] is not None:
                by_setting[f"{row['place']}/{row['item']}"].append(row)
        complete = [values for values in swaps.values() if len(values) == 2]
        both = sum(all(values) for values in complete)
        return {
            **summarize(records), 'records': records,
            'by_order': {key: summarize(rows) for key, rows in by_order.items()},
            'by_setting': {key: summarize(rows) for key, rows in by_setting.items()},
            'swap_pair_n': len(complete), 'swap_pair_both_correct': both,
            'swap_pair_accuracy': both / len(complete) if complete else None,
        }

    @torch.inference_mode(False)
    @torch.enable_grad()
    def preflight(self, cases, edge_budget):
        """Verify full-graph equivalence, autoregressive alignment, and mask gradients."""
        cases = cases[:4]
        if not cases:
            raise ValueError('Preflight requires at least one case.')
        with torch.no_grad():
            all_open = torch.ones(self.edge_count, device=self.device)
            ordinary = self.teacher_logits(cases)
            gated = self.teacher_logits(cases, all_open)
            if not torch.allclose(ordinary, gated, atol=2e-3, rtol=1e-4):
                raise RuntimeError('The all-open mask does not reproduce the full model logits.')

        sparse = self.project(np.random.default_rng(1987).random(self.edge_count), edge_budget)
        connected = int(self.connected_mask(sparse).sum())
        if int(sparse.sum()) != edge_budget or connected != edge_budget:
            raise RuntimeError('The projected sparse mask does not meet its connected edge budget.')
        gates = torch.tensor(sparse, device=self.device, dtype=torch.float32, requires_grad=True)
        slots = self.teacher_logits(cases, gates)
        with torch.no_grad():
            direct = self._choice_logits(
                [case['prompt_ids'] for case in cases],
                self._candidate_ids(cases)[:, :1],
                self._pack_runtime_masks(gates),
            )[:, 0]
            if not torch.allclose(slots[:, 0], direct, atol=2e-3, rtol=1e-4):
                raise RuntimeError('The appended gold first name influenced its own prediction.')
        labels = torch.tensor([case['label_indices'] for case in cases], device=self.device)
        loss = F.cross_entropy(slots.flatten(0, 1), labels.flatten())
        gradient, = torch.autograd.grad(loss, gates)
        nonzero = int(torch.count_nonzero(gradient))
        if not torch.isfinite(gradient).all() or nonzero == 0:
            raise RuntimeError('Sparse mask preflight found no finite, nonzero edge gradients.')
        return {
            'all_open_max_diff': (ordinary - gated).abs().max().item(),
            'causal_readout_max_diff': (slots[:, 0] - direct).abs().max().item(),
            'connected_edges': connected, 'nonzero_gate_gradients': nonzero,
            'nonzero_closed_edge_gradients': int(torch.count_nonzero(gradient[~gates.bool()])),
        }
