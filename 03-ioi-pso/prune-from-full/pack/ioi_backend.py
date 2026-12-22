"""GPT-2 small and IOI scoring using the OASR graph and zero-ablation semantics."""

from operator import index
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from datasets import load_from_disk
from packaging.version import Version
from transformer_lens import HookedTransformer
from transformer_lens import loading_from_pretrained as tl_loading
from transformers import GPT2LMHeadModel

from circuit_discovery.models.modeling_gpt import CircuitGPT, GPTEdgeMasks, GPTRuntimeMasks


def load_gpt2(model_path, device):
    """Apply the same TransformerLens processing defaults as OASR, with local weights."""
    model_path = Path(model_path).resolve()
    safe_weights = (model_path / "model.safetensors").is_file() or (
        model_path / "model.safetensors.index.json"
    ).is_file()
    if not safe_weights and Version(torch.__version__) < Version("2.6"):
        raise RuntimeError("This PyTorch build requires GPT-2 safetensors weights.")
    hf_model = GPT2LMHeadModel.from_pretrained(
        str(model_path), use_safetensors=safe_weights, local_files_only=True, weights_only=True
    ).eval()
    if (hf_model.config.n_layer, hf_model.config.n_head, hf_model.config.n_embd) != (
        12, 12, 768
    ):
        raise ValueError("MODEL_DIR must point to the GPT-2 small checkpoint.")

    config = tl_loading.get_pretrained_model_config(
        model_path.as_posix(),
        hf_cfg=hf_model.config.to_dict(),
        fold_ln=True,
        device="cpu",
        local_files_only=True,
    )
    # The provided IOI dataset already contains GPT-2 token IDs.
    config.tokenizer_name = None
    source = HookedTransformer(config)
    state = tl_loading.convert_gpt2_weights(hf_model, config)
    source.load_and_process_state_dict(state)
    del state, hf_model

    model = CircuitGPT(config, device=str(device))
    missing = model.load_state_dict(source.state_dict(), strict=False).missing_keys
    missing_parameters = set(missing).intersection(dict(model.named_parameters()))
    if missing_parameters:
        raise RuntimeError(f"Missing OASR weights: {sorted(missing_parameters)}")
    return model.eval()


class IOIBackend:
    def __init__(
        self,
        model_path,
        dataset_path,
        device=None,
        batch_size=32,
        search_size=128,
        validation_size=256,
        data_seed=42,
        full_train_search=False,
    ):
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        if not full_train_search and (search_size < 1 or validation_size < 0):
            raise ValueError("Search must have at least one row and validation size cannot be negative.")
        if not full_train_search and search_size + validation_size > 5000:
            raise ValueError("Search and validation must fit within the 5,000 training rows.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._batch_size = batch_size
        self._full_train_search = full_train_search
        self._search_batches_by_round = None
        self._rotating_search_panels = None
        dataset = load_from_disk(str(Path(dataset_path))).with_format(None)
        dataset = dataset.add_column("source_row", list(range(len(dataset))))
        splits = dataset.train_test_split(
            train_size=5000, test_size=1000, seed=data_seed, load_from_cache_file=False
        )
        train = splits["train"]
        order = np.random.default_rng(data_seed).permutation(len(train))
        subset = {"test": splits["test"]}
        if full_train_search:
            subset["search"] = train.select(order.tolist())
        else:
            subset["search"] = train.select(order[:search_size].tolist())
            if validation_size:
                subset["validation"] = train.select(
                    order[search_size:search_size + validation_size].tolist()
                )
        self._search_data = subset["search"]
        self.search_size = len(self._search_data)
        self.split_ids = {name: list(data["source_row"]) for name, data in subset.items()}
        self._batches = {name: self._cache_batches(data, 0, len(data)) for name, data in subset.items()}

        self.model = load_gpt2(model_path, self.device)
        self._specs = self.model.edge_logit_group_specs(self.model.full_circuit)
        self._group_sizes = tuple(len(spec.keys) for spec in self._specs)
        self.edge_keys = tuple(key for spec in self._specs for key in spec.keys)
        self.edge_count = len(self.edge_keys)
        if self.edge_count != 32491 or len(set(self.edge_keys)) != self.edge_count:
            raise RuntimeError(f"Expected 32,491 distinct OASR edges, got {self.edge_count}.")
        self._edge_indices = {key: index for index, key in enumerate(self.edge_keys)}

    def _cache_batches(self, data, start, stop):
        return [
            self._make_batch(data[offset:min(offset + self._batch_size, stop)])
            for offset in range(start, stop, self._batch_size)
        ]

    def prepare_search_batches(self, rounds):
        """Cache equal formal search subsets for initialization and every update round."""
        if not self._full_train_search:
            return
        if rounds < 0:
            raise ValueError("The number of update rounds must be nonnegative.")
        num_stages = rounds + 1
        stage_size, remainder = divmod(self.search_size, num_stages)
        if stage_size == 0 or remainder:
            raise ValueError(
                f"{self.search_size} training rows cannot split equally into {num_stages} stages. "
                "Choose rounds so that rounds + 1 divides the total."
            )
        if self._search_batches_by_round is not None and len(self._search_batches_by_round) == num_stages:
            return
        self._search_batches_by_round = [
            self._cache_batches(self._search_data, start, start + stage_size)
            for start in range(0, self.search_size, stage_size)
        ]
        self._batches["search"] = [
            batch for stage in self._search_batches_by_round for batch in stage
        ]

    def _search_batches(self, round_index):
        if self._rotating_search_panels is not None and round_index is not None:
            round_index = index(round_index)
            if round_index < 0:
                raise IndexError(f"Invalid search round index: {round_index}.")
            return self._rotating_search_panels[round_index % len(self._rotating_search_panels)]
        if not self._full_train_search or round_index is None:
            return self._batches["search"]
        if self._search_batches_by_round is None:
            raise RuntimeError("Call prepare_search_batches(rounds) before round scoring.")
        if not 0 <= round_index < len(self._search_batches_by_round):
            raise IndexError(f"Invalid search round index: {round_index}.")
        return self._search_batches_by_round[round_index]

    def prepare_rotating_search_batches(self, panel_size):
        """Cycle through fixed search panels without touching validation or test rows."""
        panel_size = index(panel_size)
        if panel_size < 1 or self.search_size % panel_size:
            raise ValueError("The panel size must divide the number of search rows.")
        self._rotating_search_panels = [
            self._cache_batches(self._search_data, start, start + panel_size)
            for start in range(0, self.search_size, panel_size)
        ]
        return tuple(
            tuple(self.split_ids["search"][start:start + panel_size])
            for start in range(0, self.search_size, panel_size)
        )

    def search_batch_size(self, round_index=None):
        """Return the number of examples used by a score."""
        return sum(len(batch[0]) for batch in self._search_batches(round_index))

    def _make_batch(self, data):
        lengths = data["seq_lens"]
        tokens = torch.full((len(lengths), max(lengths)), 50256, dtype=torch.long)
        for index, (ids, length) in enumerate(zip(data["input_ids"], lengths, strict=True)):
            if not 0 < length <= len(ids):
                raise ValueError(f"Invalid IOI sequence length: {length}.")
            tokens[index, :length] = torch.as_tensor(ids[:length], dtype=torch.long)
        rows = torch.arange(len(lengths), device=self.device)
        last = torch.tensor(lengths, device=self.device) - 1
        good = torch.tensor(data["target good"], device=self.device)
        bad = torch.tensor(data["target bad"], device=self.device)
        return tokens.to(self.device), rows, last, good, bad

    def _runtime_masks(self, indices):
        gates = torch.zeros(self.edge_count, device=self.device, dtype=self.model.cfg.dtype)
        where = torch.as_tensor(indices, device=self.device, dtype=torch.long)
        gates.index_fill_(0, where, 1.0)
        return self._pack_runtime_masks(gates)

    def _pack_runtime_masks(self, gates):
        # The flat order is exactly the one described by the OASR group specs.
        groups = {
            spec.name: part.reshape(spec.shape)
            for spec, part in zip(self._specs, gates.split(self._group_sizes), strict=True)
        }
        masks = GPTEdgeMasks(
            attention_qkv=tuple(
                groups[(layer, "attention_qkv")] for layer in range(self.model.cfg.n_layers)
            ),
            mlp=tuple(groups[(layer, "mlp")] for layer in range(self.model.cfg.n_layers)),
            output=groups[("output",)],
        )
        return GPTRuntimeMasks(edge_masks=masks)

    def _last_logits(self, batch, runtime_masks):
        tokens, rows, last, _, _ = batch
        residual = self.model(tokens, runtime_masks=runtime_masks, return_residual=True)
        final_hidden = self.model.ln_final(residual[rows, last][:, None, :])
        return self.model.unembed(final_hidden)[:, 0, :]

    @torch.inference_mode(False)
    @torch.enable_grad()
    def edge_importance(self, sample_counts, *, batch_size=16, progress=None):
        """Average signed all-open gate gradients over each prefix of search rows."""
        checkpoints = sorted({index(count) for count in sample_counts})
        batch_size = index(batch_size)
        if batch_size < 1:
            raise ValueError("The attribution batch size must be positive.")
        if not checkpoints or checkpoints[0] < 1 or checkpoints[-1] > len(self._search_data):
            raise ValueError("Attribution checkpoints must be within the search split.")

        weight_parameters = tuple(
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        )
        gradient_sum = torch.zeros(self.edge_count, device=self.device, dtype=torch.float32)
        snapshots = {}
        processed = 0
        try:
            for parameter in weight_parameters:
                parameter.requires_grad_(False)
            for checkpoint in checkpoints:
                while processed < checkpoint:
                    end = min(processed + batch_size, checkpoint)
                    batch = self._make_batch(self._search_data[processed:end])
                    gates = torch.ones(
                        self.edge_count, device=self.device, dtype=torch.float32, requires_grad=True,
                    )
                    masks = self._pack_runtime_masks(gates.to(dtype=self.model.cfg.dtype))
                    logits = self._last_logits(batch, masks)
                    if processed == 0:
                        with torch.no_grad():
                            unmasked = self._last_logits(batch, None)
                            if not torch.allclose(unmasked, logits, atol=1e-3, rtol=1e-4):
                                raise RuntimeError("All-open attribution gates do not reproduce unmasked logits.")
                    _, rows, _, good, bad = batch
                    margin_sum = (logits[rows, good].float() - logits[rows, bad].float()).sum()
                    gate_gradient, = torch.autograd.grad(margin_sum, gates)
                    gradient_sum.add_(gate_gradient)
                    processed = end
                    if progress is not None:
                        progress(processed, checkpoints[-1])
                scores = (gradient_sum / checkpoint).cpu().numpy()
                if not np.isfinite(scores).all():
                    raise RuntimeError(f"Nonfinite edge attribution scores at {checkpoint} samples.")
                snapshots[checkpoint] = scores
        finally:
            for parameter in weight_parameters:
                parameter.requires_grad_(True)
        return snapshots

    @torch.inference_mode()
    def scorer(self, indices, round_index=None):
        """Score a mask, or the unmasked model if indices is None, on search rows."""
        masks = None if indices is None else self._runtime_masks(indices)
        counts = []
        for batch in self._search_batches(round_index):
            logits = self._last_logits(batch, masks)
            _, rows, _, good, bad = batch
            counts.append((logits[rows, good] > logits[rows, bad]).sum())
        return int(torch.stack(counts).sum().item())

    @torch.inference_mode()
    def search_metrics(self, indices, round_index=None):
        """Return the number correct and mean two-choice logit loss for the search rows."""
        masks = None if indices is None else self._runtime_masks(indices)
        margins = []
        for batch in self._search_batches(round_index):
            logits = self._last_logits(batch, masks)
            _, rows, _, good, bad = batch
            margins.append(logits[rows, good].float() - logits[rows, bad].float())
        delta = torch.cat(margins)
        n_correct = int((delta > 0).sum().item())
        mean_logit_loss = float(torch.nn.functional.softplus(-delta).mean().item())
        return n_correct, mean_logit_loss

    @torch.inference_mode()
    def score_training_slice(self, mask, start, stop):
        """Return correct count and summed two-choice CE on search rows [start, stop)."""
        start, stop = index(start), index(stop)
        if not 0 <= start < stop <= self.search_size:
            raise ValueError(
                f"Invalid training slice [{start}, {stop}) for {self.search_size} search rows."
            )

        runtime_masks = None if mask is None else self._runtime_masks(mask)
        margins = []
        cursor = 0
        for batch in self._batches["search"]:
            tokens, rows, last, good, bad = batch
            end = cursor + len(tokens)
            if end > start:
                left = max(0, start - cursor)
                right = min(len(tokens), stop - cursor)
                if left != 0 or right != len(tokens):
                    batch = (
                        tokens[left:right],
                        rows[:right - left],
                        last[left:right],
                        good[left:right],
                        bad[left:right],
                    )
                logits = self._last_logits(batch, runtime_masks)
                _, rows, _, good, bad = batch
                margins.append(logits[rows, good].float() - logits[rows, bad].float())
            if end >= stop:
                break
            cursor = end

        delta = torch.cat(margins)
        n_correct = int((delta > 0).sum().item())
        loss_sum = float(torch.nn.functional.softplus(-delta).sum(dtype=torch.float64).item())
        return n_correct, loss_sum

    @torch.inference_mode()
    def evaluate(self, indices=None, split="test"):
        """Evaluate full model if indices is None, and zero-ablate closed edges otherwise."""
        started = perf_counter()
        masks = None if indices is None else self._runtime_masks(indices)
        correct = []
        top1 = []
        margins = []
        for batch in self._batches[split]:
            logits = self._last_logits(batch, masks)
            _, rows, _, good, bad = batch
            delta = logits[rows, good].float() - logits[rows, bad].float()
            correct.append(delta > 0)
            top1.append(logits.argmax(dim=-1) == good)
            margins.append(delta)
        answers = torch.cat(correct)
        n_correct = int(answers.sum().item())
        n_examples = answers.numel()
        delta = torch.cat(margins)
        return {
            "n_correct": n_correct,
            "n_examples": n_examples,
            "accuracy": n_correct / n_examples,
            "mean_logit_difference": float(delta.mean().item()),
            "mean_logit_loss": float(torch.nn.functional.softplus(-delta).mean().item()),
            "top1_accuracy": float(torch.cat(top1).float().mean().item()),
            "seconds": perf_counter() - started,
        }

    @torch.inference_mode()
    def check_masks(self, reference_indices=None):
        """Check mask and forward agreement over one search batch."""
        batch = self._batches["search"][0]
        unmasked = self._last_logits(batch, None)
        all_open = self._last_logits(batch, self._runtime_masks(range(self.edge_count)))
        all_off = self._last_logits(batch, self._runtime_masks(()))
        report = {
            "all_open_matches": bool(torch.allclose(
                unmasked, all_open, atol=1e-3, rtol=1e-4
            )),
            "max_abs_logit_difference": float((unmasked - all_open).abs().max().item()),
            "all_off_finite": bool(torch.isfinite(all_off).all().item()),
        }
        if reference_indices is not None:
            kept = {self.edge_keys[index] for index in reference_indices}
            circuit = self.model.full_circuit.clone()
            off = torch.tensor(False, device=self.device)
            for edge in circuit.all_edges():
                if edge.key not in kept:
                    edge.edge_mask = off
            tokens, rows, last, _, _ = batch
            original = self.model(tokens, circuit=circuit)[rows, last]
            packed = self._last_logits(batch, self._runtime_masks(reference_indices))
            report["sparse_matches"] = bool(torch.allclose(original, packed, atol=1e-3, rtol=1e-4))
            report["sparse_max_abs_logit_difference"] = float(
                (original - packed).abs().max().item()
            )
        return report

    def indices_for_edges(self, edges):
        """Convert OASR (destination, source) keys to this run's stable integer indices."""
        return tuple(sorted(self._edge_indices[(tuple(dst), tuple(src))] for dst, src in edges))

    def initial_masks(self, k, particles, seed):
        """Include one input-to-readout path per particle, then sample remaining edges."""
        if not 1 <= k <= self.edge_count or particles < 1:
            raise ValueError("K must be within the graph and particles must be positive.")
        rng = np.random.default_rng(seed)
        embed = (-1, 0, "emb")
        num_layers = self.model.cfg.n_layers
        output = (num_layers, 0, "output")
        all_indices = np.arange(self.edge_count)
        masks = []
        for _ in range(particles):
            if k == 1:
                path = (self._edge_indices[(output, embed)],)
            else:
                mlp = (int(rng.integers(num_layers)), 0, "mlp")
                path = self._edge_indices[(mlp, embed)], self._edge_indices[(output, mlp)]
            choices = np.delete(all_indices, list(path))
            remaining = rng.choice(choices, size=k - len(path), replace=False).tolist()
            masks.append(tuple(sorted((*path, *remaining))))
        return masks
