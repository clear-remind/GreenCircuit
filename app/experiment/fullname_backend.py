"""Run full-name IOI with the OASR GPT-2 Small edge graph."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from packaging.version import Version
from transformer_lens import HookedTransformer
from transformer_lens import loading_from_pretrained as tl_loading
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from circuit_discovery.models.modeling_gpt import CircuitGPT, GPTEdgeMasks, GPTRuntimeMasks
from ioi_topology import ConnectedTopology


def load_oasr(local_weights, device):
    from transformer_lens import HookedTransformerConfig

    local_weights = Path(local_weights)
    if not local_weights.is_file():
        raise FileNotFoundError(local_weights)
    cfg = HookedTransformerConfig(
        n_layers=12, n_heads=12, d_model=768, d_head=64, d_mlp=3072,
        d_vocab=50257, n_ctx=1024, act_fn="gelu_new", normalization_type="LNPre",
        eps=1e-5, device="cpu", dtype=torch.float32, init_weights=False,
    )
    model = CircuitGPT(cfg, device="cpu")
    state = torch.load(local_weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def load_gpt2(model_path, device):
    """Load a local HF checkpoint with the same TransformerLens processing as OASR."""
    model_path = Path(model_path).resolve()
    if model_path.is_file() and model_path.suffix.lower()==".pt":
        return load_oasr(model_path,device)
    names = ('model.safetensors', 'model.safetensors.index.json')
    safe_weights = any((model_path / name).is_file() for name in names)
    if not safe_weights and Version(torch.__version__) < Version('2.6'):
        raise RuntimeError('PyTorch < 2.6 requires GPT-2 safetensors weights.')
    hf_model = GPT2LMHeadModel.from_pretrained(
        str(model_path), use_safetensors=safe_weights, local_files_only=True, weights_only=True,
    ).eval()
    hf_config = hf_model.config
    if (hf_config.n_layer, hf_config.n_head, hf_config.n_embd, hf_config.vocab_size) != (12, 12, 768, 50257):
        raise ValueError('MODEL_DIR must contain a GPT-2 Small checkpoint.')
    config = tl_loading.get_pretrained_model_config(
        model_path.as_posix(), hf_cfg=hf_config.to_dict(), fold_ln=True,
        device='cpu', local_files_only=True,
    )
    config.tokenizer_name = None
    source = HookedTransformer(config)
    converted = tl_loading.convert_gpt2_weights(hf_model, config)
    source.load_and_process_state_dict(converted)
    del converted, hf_model

    model = CircuitGPT(config, device=str(device))
    missing = model.load_state_dict(source.state_dict(), strict=False).missing_keys
    missing = set(missing).intersection(dict(model.named_parameters()))
    if missing:
        raise RuntimeError(f'Missing OASR parameters: {sorted(missing)}')
    return model.eval().requires_grad_(False)


class FullnameBackend:
    def __init__(self, model_path, device, tokenizer_path=None):
        self.device = torch.device(device)
        tokenizer_dir = Path(tokenizer_path or model_path).resolve()
        vocab_file = tokenizer_dir / 'vocab.json'
        merges_file = tokenizer_dir / 'merges.txt'
        if vocab_file.is_file() and merges_file.is_file():
            self.tokenizer = GPT2TokenizerFast(vocab_file=str(vocab_file), merges_file=str(merges_file))
        else:
            self.tokenizer = GPT2TokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
        if len(self.tokenizer) != 50257 or self.tokenizer.eos_token_id != 50256:
            raise ValueError('The tokenizer must be the standard GPT-2 tokenizer.')

        self.model = load_gpt2(model_path, self.device)
        self._specs = self.model.edge_logit_group_specs(self.model.full_circuit)
        self._group_sizes = tuple(len(spec.keys) for spec in self._specs)
        self.edge_keys = tuple(key for spec in self._specs for key in spec.keys)
        self.edge_count = len(self.edge_keys)
        if self.edge_count != 32491 or len(set(self.edge_keys)) != self.edge_count:
            raise RuntimeError(f'Expected 32,491 distinct OASR edges, got {self.edge_count}.')
        self.topology = ConnectedTopology(self.edge_keys, min_edges=1, max_edges=self.edge_count)

    def project(self, priority, budget):
        """Select exactly budget gates that lie on complete input-to-output paths."""
        indices = self.topology.ranked_connected_mask(priority, budget)
        mask = np.zeros(self.edge_count, dtype=bool)
        mask[list(indices)] = True
        return mask

    def _pack_runtime_masks(self, gates):
        if gates is None:
            return None
        gates = torch.as_tensor(gates, device=self.device, dtype=self.model.cfg.dtype)
        if gates.shape != (self.edge_count,):
            raise ValueError(f'Expected a flat mask of length {self.edge_count}.')
        groups = {
            spec.name: part.reshape(spec.shape)
            for spec, part in zip(self._specs, gates.split(self._group_sizes), strict=True)
        }
        masks = GPTEdgeMasks(
            attention_qkv=tuple(groups[(layer, 'attention_qkv')] for layer in range(self.model.cfg.n_layers)),
            mlp=tuple(groups[(layer, 'mlp')] for layer in range(self.model.cfg.n_layers)),
            output=groups[('output',)],
        )
        return GPTRuntimeMasks(edge_masks=masks)

    def _logits(self, prefixes, *, slots, runtime_masks):
        if not prefixes or min(map(len, prefixes)) < slots:
            raise ValueError('Each input must contain enough tokens for the requested positions.')
        lengths = [len(prefix) for prefix in prefixes]
        width = max(lengths)
        padding = self.tokenizer.eos_token_id
        tokens = torch.tensor(
            [list(prefix) + [padding] * (width - len(prefix)) for prefix in prefixes],
            device=self.device, dtype=torch.long,
        )
        rows = torch.arange(len(prefixes), device=self.device)[:, None]
        offsets = torch.arange(slots, 0, -1, device=self.device)
        positions = torch.tensor(lengths, device=self.device)[:, None] - offsets
        residual = self.model(tokens, runtime_masks=runtime_masks, return_residual=True)
        hidden = self.model.ln_final(residual[rows, positions])
        return self.model.unembed(hidden).float()

    def teacher_logits(self, cases, gates=None):
        """Predict first name at the prompt end and surname at the gold first name."""
        prefixes = [list(case['prompt_ids']) + [case['target_ids'][0]] for case in cases]
        return self._logits(prefixes, slots=2, runtime_masks=self._pack_runtime_masks(gates))

    @torch.inference_mode()
    def evaluate(self, cases, gates=None, batch_size=16):
        """Greedily decode both tokens with one fixed mask and no vocabulary restriction."""
        if not cases or batch_size < 1:
            raise ValueError('Evaluation requires cases and a positive batch size.')
        runtime_masks = self._pack_runtime_masks(gates)
        records = []
        for start in range(0, len(cases), batch_size):
            batch = cases[start:start + batch_size]
            prefixes = [list(case['prompt_ids']) for case in batch]
            first = self._logits(prefixes, slots=1, runtime_masks=runtime_masks)[:, 0].argmax(-1).tolist()
            generated = [prefix + [token] for prefix, token in zip(prefixes, first, strict=True)]
            second = self._logits(generated, slots=1, runtime_masks=runtime_masks)[:, 0].argmax(-1).tolist()

            misses = [index for index, case in enumerate(batch) if first[index] != case['target_ids'][0]]
            gold_second = second.copy()
            if misses:
                gold = [prefixes[i] + [batch[i]['target_ids'][0]] for i in misses]
                isolated = self._logits(gold, slots=1, runtime_masks=runtime_masks)[:, 0].argmax(-1).tolist()
                for index, token in zip(misses, isolated, strict=True):
                    gold_second[index] = token

            for case, name, surname, oracle in zip(batch, first, second, gold_second, strict=True):
                target_name, target_surname = case['target_ids']
                records.append({
                    'pair_id': case['pair_id'], 'recipient_first': case['recipient_first'],
                    'prompt': case['prompt'], 'answer': case['answer'],
                    'target_ids': [target_name, target_surname], 'generated_ids': [name, surname],
                    'first_correct': name == target_name,
                    'pair_correct': name == target_name and surname == target_surname,
                    'gold_surname_correct': oracle == target_surname,
                })

        def summarize(items):
            counts = {key: sum(row[key] for row in items)
                      for key in ('first_correct', 'pair_correct', 'gold_surname_correct')}
            return {
                'n': len(items), **counts,
                'first_accuracy': counts['first_correct'] / len(items) if items else None,
                'pair_accuracy': counts['pair_correct'] / len(items) if items else None,
                'gold_surname_accuracy': counts['gold_surname_correct'] / len(items) if items else None,
                'surname_given_correct_first': counts['pair_correct'] / counts['first_correct']
                if counts['first_correct'] else None,
            }

        swap_groups = defaultdict(list)
        for row in records:
            swap_groups[row['pair_id']].append(row['pair_correct'])
        complete_groups = [values for values in swap_groups.values() if len(values) == 2]
        return {
            **summarize(records), 'records': records,
            'by_order': {
                'recipient_first': summarize([row for row in records if row['recipient_first']]),
                'recipient_second': summarize([row for row in records if not row['recipient_first']]),
            },
            'swap_pair_n': len(complete_groups),
            'swap_pair_both_correct': sum(all(pair) for pair in complete_groups),
        }

    @torch.inference_mode(False)
    @torch.enable_grad()
    def preflight(self, cases, edge_budget):
        """Check both readout positions, causal isolation and sparse gate gradients."""
        cases = cases[:4]
        if not cases:
            raise ValueError('Preflight requires at least one case.')
        with torch.no_grad():
            open_gates = torch.ones(self.edge_count, device=self.device)
            ordinary = self.teacher_logits(cases)
            gated = self.teacher_logits(cases, open_gates)
            if not torch.allclose(ordinary, gated, atol=2e-3, rtol=1e-4):
                raise RuntimeError('The all-open mask does not reproduce the two unrestricted readouts.')

        rng = np.random.default_rng(1987)
        sparse = self.project(rng.random(self.edge_count), edge_budget)
        connected = self.topology.connected_count(np.flatnonzero(sparse))
        if int(sparse.sum()) != edge_budget or connected != edge_budget:
            raise RuntimeError('The projected sparse mask misses its connected edge budget.')
        gates = torch.tensor(sparse, device=self.device, dtype=torch.float32, requires_grad=True)
        slots = self.teacher_logits(cases, gates)
        with torch.no_grad():
            direct = self._logits([case['prompt_ids'] for case in cases], slots=1,
                                  runtime_masks=self._pack_runtime_masks(gates))[:, 0]
            if not torch.allclose(slots[:, 0], direct, atol=2e-3, rtol=1e-4):
                raise RuntimeError('The gold first-name token changed the logits for its own prediction.')

        targets = torch.tensor([case['target_ids'] for case in cases], device=self.device)
        loss = F.cross_entropy(slots.flatten(0, 1), targets.flatten())
        gradient, = torch.autograd.grad(loss, gates)
        nonzero = int(torch.count_nonzero(gradient).item())
        if not torch.isfinite(gradient).all().item() or not nonzero:
            raise RuntimeError('Sparse mask preflight found no finite, nonzero edge gradients.')
        return {
            'all_open_max_diff': (ordinary - gated).abs().max().item(),
            'causal_readout_max_diff': (slots[:, 0] - direct).abs().max().item(),
            'connected_edges': connected,
            'nonzero_gate_gradients': nonzero,
        }
