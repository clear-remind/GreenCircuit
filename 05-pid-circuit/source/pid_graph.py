"""Trainable binary residual edges between Qwen3 attention and MLP branches."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


def _sum_open(sources, active):
    if not active:
        return torch.zeros_like(sources[0])
    total = sources[active[0]].clone()
    for index in active[1:]:
        total.add_(sources[index])
    return total


class _MixEdges(torch.autograd.Function):
    """Evaluate the hard mask and differentiate the corresponding linear mix."""

    @staticmethod
    def forward(ctx, gates, active, *sources):
        ctx.save_for_backward(*sources)
        ctx.active = set(active)
        return _sum_open(sources, active)

    @staticmethod
    def backward(ctx, grad):
        sources = ctx.saved_tensors
        gate_grad = None
        if ctx.needs_input_grad[0]:
            # Accumulate in FP32, even when the stored activations are BF16.
            grad_flat = grad.reshape(-1).float()
            gate_grad = torch.stack([
                torch.dot(grad_flat, source.reshape(-1).float()) for source in sources
            ])
        # Open edges have derivative one with respect to the source activation.
        source_grads = [
            grad if i in ctx.active and ctx.needs_input_grad[i + 2] else None
            for i in range(len(sources))
        ]
        return gate_grad, None, *source_grads


class PIDGraph:
    """Wrap one frozen local Qwen3 model without copying its parameters.

    Vertices are embedding, the attention output and MLP output of each
    layer, and the final readout. An edge is one earlier residual contribution
    to the input of a destination branch, shared across every token position.
    """

    def __init__(self, model, checkpoint_layers=True, eos_token_id=None):
        if model.config.model_type != "qwen3":
            raise TypeError("PIDGraph requires a dense Qwen3ForCausalLM model.")
        if getattr(model.config, "_attn_implementation", None) not in {"sdpa", "eager", "flash_attention_2"}:
            raise ValueError("Load Qwen3 with SDPA for 8B memory use, or eager attention for short smoke tests.")
        devices = {param.device for param in model.parameters()}
        if len(devices) != 1 or any(device.type == "meta" for device in devices):
            raise ValueError("The wrapped Qwen3 model must be loaded on one device.")
        self.model = model.eval().requires_grad_(False)
        self.device = model.model.embed_tokens.weight.device
        self.checkpoint_layers = checkpoint_layers
        self.node_names = (
            "embedding",
            *(
                f"layer_{layer}.{component}"
                for layer in range(len(model.model.layers))
                for component in ("attention", "mlp")
            ),
            "output",
        )
        self.output_node = len(self.node_names) - 1
        self.edge_keys = tuple(
            (source, destination)
            for destination in range(1, self.output_node + 1)
            for source in range(destination)
        )
        self.edge_count = len(self.edge_keys)
        self._indices = {edge: i for i, edge in enumerate(self.edge_keys)}
        self._edge_slices = {
            dst: slice(dst * (dst - 1) // 2, dst * (dst + 1) // 2)
            for dst in range(1, self.output_node + 1)
        }
        eos = eos_token_id if eos_token_id is not None else model.generation_config.eos_token_id
        if eos is None:
            eos = model.config.eos_token_id
        self.eos_token_ids = frozenset([eos] if isinstance(eos, int) else eos or [])

    def project(self, scores, k):
        """Pick exactly k edges, each on at least one embedding-to-output path."""
        values = np.asarray(scores)
        if values.shape != (self.edge_count,) or not np.isfinite(values).all():
            raise ValueError("Provide one finite score per graph edge.")
        if not 1 <= k <= self.edge_count:
            raise ValueError(f"Edge budget must be in [1, {self.edge_count}].")
        selected = np.zeros(self.edge_count, dtype=bool)
        active = {0, self.output_node}
        count = 0
        for index in np.argsort(-values, kind="stable"):
            src, dst = self.edge_keys[index]
            additions = [index]
            if src not in active:
                additions.append(self._indices[0, src])
            if dst not in active:
                additions.append(self._indices[dst, self.output_node])
            additions = [i for i in additions if not selected[i]]
            if count + len(additions) <= k:
                selected[additions] = True
                count += len(additions)
                active.update((src, dst))
            if count == k:
                return selected

        # When only one slot is left and all active vertices are fully
        # connected, move the direct edge's slot to a two-edge path.
        if count == k - 1:
            direct = self._indices[0, self.output_node]
            if not selected[direct]:
                raise RuntimeError("The remaining edge budget cannot be completed.")
            candidates = [i for i in range(1, self.output_node) if i not in active]
            node = max(candidates, key=lambda i: values[self._indices[0, i]] + values[self._indices[i, self.output_node]])
            selected[direct] = False
            selected[[self._indices[0, node], self._indices[node, self.output_node]]] = True
            return selected
        raise RuntimeError("Could not fill the connected edge budget.")

    def connected_count(self, active):
        """Count selected edges that lie on complete paths."""
        edges = [self.edge_keys[index] for index in sorted(active)]
        forward = {0}
        for src, dst in edges:
            if src in forward:
                forward.add(dst)
        backward = {self.output_node}
        for src, dst in reversed(edges):
            if dst in backward:
                backward.add(src)
        return sum(src in forward and dst in backward for src, dst in edges)

    def _active_sources(self, gates):
        if gates.shape != (self.edge_count,):
            raise ValueError(f"Expected {self.edge_count} binary edge gates.")
        binary = gates.detach().cpu().numpy()
        if not np.all((binary == 0) | (binary == 1)):
            raise ValueError("Edge gate forward values must be exactly zero or one.")
        return {
            dst: tuple(np.flatnonzero(binary[slc]).tolist())
            for dst, slc in self._edge_slices.items()
        }

    def _route(self, gates, active, sources):
        if torch.is_grad_enabled() and gates.requires_grad:
            return _MixEdges.apply(gates, active, *sources)
        return _sum_open(sources, active)

    def _masked_logits(self, token_ids, gates, active, keep, cache=None):
        base = self.model.model
        embedded = base.embed_tokens(token_ids)
        offset = cache.get_seq_length() if cache is not None else 0
        positions = torch.arange(offset, offset + token_ids.shape[1], device=self.device)
        position_ids = positions.unsqueeze(0)
        mask_kwargs = dict(config=self.model.config, input_embeds=embedded, attention_mask=None,
                           cache_position=positions, past_key_values=cache, position_ids=position_ids)
        attention_masks = {"full_attention": create_causal_mask(**mask_kwargs)}
        if base.has_sliding_layers:
            attention_masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        rotary = base.rotary_emb(embedded, position_ids)
        sources = [embedded]
        checkpointing = self.checkpoint_layers and torch.is_grad_enabled() and gates.requires_grad

        for i, layer in enumerate(base.layers):
            attn_node = 1 + 2 * i
            mlp_node = attn_node + 1

            def attention(weights, *residuals, layer=layer, paths=active[attn_node]):
                mixed = self._route(weights, paths, residuals)
                result, _ = layer.self_attn(
                    hidden_states=layer.input_layernorm(mixed),
                    attention_mask=attention_masks[layer.attention_type],
                    position_ids=position_ids, position_embeddings=rotary,
                    past_key_values=cache, use_cache=cache is not None, cache_position=positions,
                )
                return result

            def mlp(weights, *residuals, layer=layer, paths=active[mlp_node]):
                mixed = self._route(weights, paths, residuals)
                return layer.mlp(layer.post_attention_layernorm(mixed))

            for destination, operation in ((attn_node, attention), (mlp_node, mlp)):
                weights = gates[self._edge_slices[destination]]
                if checkpointing:
                    value = checkpoint(operation, weights, *sources, use_reentrant=False, preserve_rng_state=False)
                else:
                    value = operation(weights, *sources)
                sources.append(value)
        output = self._route(gates[self._edge_slices[self.output_node]],
                             active[self.output_node], [source[:, -keep:] for source in sources])
        return self.model.lm_head(base.norm(output))

    def _ids(self, token_ids):
        return torch.as_tensor(token_ids, dtype=torch.long, device=self.device).reshape(1, -1)

    def sequence_score(self, prompt_ids, completion_ids, edge_mask):
        """Return log p(completion | prompt); score only response positions."""
        if len(prompt_ids) == 0 or len(completion_ids) == 0:
            raise ValueError("Both prompt and completion must contain at least one token.")
        targets = self._ids(completion_ids).flatten()
        input_ids = self._ids([*prompt_ids, *completion_ids[:-1]])
        keep = len(completion_ids)
        if edge_mask is None:
            logits = self.model(input_ids=input_ids, use_cache=False, logits_to_keep=keep).logits
        else:
            gates = torch.as_tensor(edge_mask, device=self.device, dtype=torch.float32)
            logits = self._masked_logits(input_ids, gates, self._active_sources(gates), keep)
        return -F.cross_entropy(logits.flatten(0, 1).float(), targets, reduction="sum")

    @torch.no_grad()
    def generate(self, prompt_ids, edge_mask=None, max_new_tokens=64, temperature=0.0, top_p=1.0,
                 seed=None, top_k=0):
        """Generate from the whole vocabulary with the same mask at every step."""
        if len(prompt_ids) == 0 or max_new_tokens < 1:
            raise ValueError("A prompt and positive generation limit are required.")
        if temperature < 0 or not 0 < top_p <= 1 or top_k < 0:
            raise ValueError("Require temperature >= 0, 0 < top_p <= 1 and top_k >= 0.")
        cache = DynamicCache(config=self.model.config)
        generator = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        gates = None if edge_mask is None else torch.as_tensor(edge_mask, device=self.device, dtype=torch.float32)
        active = None if gates is None else self._active_sources(gates)
        tokens = self._ids(prompt_ids)
        generated = []
        for _ in range(max_new_tokens):
            if gates is None:
                logits = self.model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            else:
                logits = self._masked_logits(tokens, gates, active, keep=1, cache=cache)
            next_logits = logits[0, -1].float()
            if temperature == 0:
                token = int(next_logits.argmax().item())
            else:
                scaled = next_logits / temperature
                if 0 < top_k < scaled.numel():
                    cutoff = scaled.topk(top_k).values[-1]
                    scaled = scaled.masked_fill(scaled < cutoff, -torch.inf)
                probs = scaled.softmax(dim=-1)
                if top_p < 1:
                    ordered, indices = probs.sort(descending=True)
                    ordered = ordered.masked_fill(ordered.cumsum(dim=-1) - ordered >= top_p, 0)
                    chosen = torch.multinomial(ordered, 1, generator=generator)
                    token = int(indices[chosen].item())
                else:
                    token = int(torch.multinomial(probs, 1, generator=generator).item())
            if token in self.eos_token_ids:
                break
            generated.append(token)
            tokens = self._ids([token])
        return generated

    def preflight(self, prompt_ids, completion_ids, edge_budget):
        """Check all-open logits, projected connectivity, and one sparse backward."""
        if len(prompt_ids) == 0 or len(completion_ids) == 0:
            raise ValueError("Preflight requires a prompt and completion.")
        tokens = self._ids([*prompt_ids, *completion_ids[:-1]])
        keep = len(completion_ids)
        with torch.no_grad():
            full = self.model(input_ids=tokens, use_cache=False, logits_to_keep=keep).logits
            ones = torch.ones(self.edge_count, device=self.device)
            routed = self._masked_logits(tokens, ones, self._active_sources(ones), keep)
            max_diff = (full.float() - routed.float()).abs().max().item()
            tolerance = {torch.bfloat16: (0.03, 0.08), torch.float16: (0.005, 0.015)}
            rtol, atol = tolerance.get(full.dtype, (2e-4, 2e-4))
            if not torch.allclose(full, routed, rtol=rtol, atol=atol):
                raise RuntimeError(f"All-open graph does not match Qwen3 logits. Max absolute difference {max_diff:.6g}.")
        del full, routed, tokens
        hard = self.project(np.random.default_rng(42).standard_normal(self.edge_count), edge_budget)
        connected = self.connected_count(np.flatnonzero(hard))
        if connected != edge_budget:
            raise RuntimeError("The projected mask contains a disconnected edge.")
        gates = torch.as_tensor(hard, device=self.device, dtype=torch.float32).requires_grad_(True)
        score = self.sequence_score(prompt_ids, completion_ids, gates)
        grad, = torch.autograd.grad(score, gates)
        nonzero = int(torch.count_nonzero(grad).item())
        if not torch.isfinite(grad).all() or nonzero == 0:
            raise RuntimeError("The projected mask did not receive finite, nonzero gradients.")
        return {"max_all_open_logit_difference": max_diff, "edge_count": self.edge_count,
                "connected_edges": connected, "nonzero_edge_gradients": nonzero}
