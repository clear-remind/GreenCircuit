"""Run two-token full-name IOI with a local Pythia-160M edge graph."""

from pathlib import Path

import torch
from transformer_lens import HookedTransformer
from transformer_lens import loading_from_pretrained as tl_loading
from transformers import AutoConfig, AutoTokenizer, GPTNeoXForCausalLM

from circuit_discovery.models.modeling_pythia import (
    CircuitPythia, PythiaEdgeMasks, PythiaRuntimeMasks,
)
from fullname_backend import FullnameBackend
from ioi_topology import ConnectedTopology


EDGE_COUNT = 32_347
PYTHIA_160M_SHAPE = (12, 12, 768, 3072, 50304)


def load_pythia_tokenizer(model_path):
    """Load the fast GPT-NeoX tokenizer from the local checkpoint directory."""
    path = Path(model_path).expanduser().resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True, local_files_only=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("Pythia IOI requires a local fast tokenizer with an EOS token.")
    return tokenizer


@torch.no_grad()
def _check_hf_equivalence(model, reference, tokenizer):
    text = "When John Smith and Alice Adams went to the store, Alice Adams gave a drink to John"
    ids = tokenizer.encode(text, add_special_tokens=False)
    tokens = torch.tensor([ids], dtype=torch.long)
    hf_logits = reference(tokens, use_cache=False, logits_to_keep=2).logits.float()
    residual = model(tokens, return_residual=True)[:, -2:]
    circuit_logits = model.unembed(model.ln_final(residual)).float()

    # TransformerLens centers the unembedding, which shifts each position's
    # whole vocabulary by one constant and preserves probabilities.
    hf_logits -= hf_logits.mean(dim=-1, keepdim=True)
    circuit_logits -= circuit_logits.mean(dim=-1, keepdim=True)
    max_diff = float((hf_logits - circuit_logits).abs().max())
    if not torch.allclose(hf_logits, circuit_logits, atol=2e-3, rtol=1e-4):
        raise RuntimeError(f"CircuitPythia differs from Hugging Face after centering (max {max_diff:.6g}).")
    return max_diff


@torch.no_grad()
def _load_pythia(model_path, tokenizer, device):
    path = Path(model_path).expanduser().resolve()
    if not any((path / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")):
        raise FileNotFoundError(f"No local Pythia safetensors weights in {path}.")
    hf_config = AutoConfig.from_pretrained(str(path), local_files_only=True)
    if hf_config.model_type != "gpt_neox":
        raise ValueError("MODEL_DIR must contain a GPT-NeoX configuration for Pythia-160M.")
    shape = (
        hf_config.num_hidden_layers, hf_config.num_attention_heads, hf_config.hidden_size,
        hf_config.intermediate_size, hf_config.vocab_size,
    )
    if (shape != PYTHIA_160M_SHAPE or not hf_config.use_parallel_residual
            or max(tokenizer.get_vocab().values()) >= hf_config.vocab_size):
        raise ValueError("MODEL_DIR must contain a compatible Pythia-160M checkpoint and tokenizer.")
    reference = GPTNeoXForCausalLM.from_pretrained(
        str(path), config=hf_config, use_safetensors=True, local_files_only=True,
        attn_implementation="eager", dtype=torch.float32,
    ).eval()
    config = tl_loading.get_pretrained_model_config(
        path.as_posix(), fold_ln=True, device="cpu", local_files_only=True,
        default_prepend_bos=False, dtype=torch.float32,
    )
    config.tokenizer_name = None
    source = HookedTransformer(config)
    source.load_and_process_state_dict(tl_loading.convert_neox_weights(reference, config))

    model = CircuitPythia(config, device="cpu").eval().requires_grad_(False)
    missing = model.load_state_dict(source.state_dict(), strict=False).missing_keys
    missing_parameters = set(missing).intersection(dict(model.named_parameters()))
    if missing_parameters:
        raise RuntimeError(f"Missing CircuitPythia parameters: {sorted(missing_parameters)}")
    del source
    max_diff = _check_hf_equivalence(model, reference, tokenizer)
    del reference
    return model.to(device=device), max_diff


class PythiaIOIBackend(FullnameBackend):
    """Reuse the two full-vocabulary readouts with Pythia's parallel residual graph."""

    def __init__(self, model_path, device):
        self.device = torch.device(device)
        self.tokenizer = load_pythia_tokenizer(model_path)
        self.model, self.hf_centered_logits_max_diff = _load_pythia(model_path, self.tokenizer, self.device)
        self._specs = self.model.edge_logit_group_specs(self.model.full_circuit)
        self._group_sizes = tuple(len(spec.keys) for spec in self._specs)
        self.edge_keys = tuple(key for spec in self._specs for key in spec.keys)
        self.edge_count = len(self.edge_keys)
        if self.edge_count != EDGE_COUNT or len(set(self.edge_keys)) != self.edge_count:
            raise RuntimeError(f"Expected {EDGE_COUNT:,} distinct Pythia edges, got {self.edge_count:,}.")
        self.topology = ConnectedTopology(self.edge_keys, min_edges=1, max_edges=self.edge_count)

    def _pack_runtime_masks(self, gates):
        if gates is None:
            return None
        gates = torch.as_tensor(gates, device=self.device, dtype=self.model.cfg.dtype)
        if gates.shape != (self.edge_count,):
            raise ValueError(f"Expected a flat mask of length {self.edge_count}.")
        groups = {
            spec.name: part.reshape(spec.shape)
            for spec, part in zip(self._specs, gates.split(self._group_sizes), strict=True)
        }
        layers = range(self.model.cfg.n_layers)
        masks = PythiaEdgeMasks(
            attention_qkv=tuple(groups[(layer, "attention_qkv")] for layer in layers),
            mlp=tuple(groups[(layer, "mlp")] for layer in layers),
            output=groups[("output",)],
        )
        return PythiaRuntimeMasks(edge_masks=masks)

    def preflight(self, cases, edge_budget):
        report = super().preflight(cases, edge_budget)
        return {**report, "hf_centered_logits_max_diff": self.hf_centered_logits_max_diff}
