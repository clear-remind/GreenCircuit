"""Compare batched Q/K/V routing with the existing OASR inference paths."""

import math
from statistics import median
import time
from pathlib import Path
from types import MethodType


import torch

from export_pruned_gpt2 import ATTENTION_INPUTS, load_pruned_model


def _batched_attention(self, sources, layer, heads, zero, causal_mask):
    keys = self._qkv_source_keys[layer]
    if keys:
        stacked = torch.stack([sources[key] for key in keys], dim=0).flatten(1)
        route = getattr(self, f"_qkv_route_{layer}")
        inputs = torch.mm(route, stacked).reshape(3, len(heads), *zero.shape).permute(0, 2, 3, 1, 4)
        del stacked
    else:
        inputs = zero[None, :, :, None, :].expand(3, -1, -1, len(heads), -1)

    prefix = f"blocks.{layer}.attn."
    projected = []
    for index, letter in enumerate("QKV"):
        weight = self._weight(prefix + "W_" + letter)
        bias = self._weight(prefix + "b_" + letter)
        normalized = self._normalize(inputs[index])
        projected.append(torch.einsum("bphd,hde->bphe", normalized, weight) + bias)
        del normalized
    del inputs
    q, k, v = projected
    scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(q.shape[-1])
    pattern = scores.masked_fill(causal_mask, -1e8).softmax(dim=-1)
    attended = torch.einsum("bhqk,bkhe->bqhe", pattern, v)
    output = torch.einsum("bqhe,hed->bqhd", attended, self._weight(prefix + "W_O"))
    output = output + self._weight(prefix + "b_O") / self.original_n_heads
    for compact_index, head in enumerate(heads):
        sources[(layer, head, "attn_o")] = output[:, :, compact_index, :]


def enable_batched_qkv(model):
    """Precompute each layer's routing matrix and enable it on this model instance."""
    embedding = model._weight("embed.W_E")
    keys_by_layer = {}
    for layer, heads in enumerate(model.head_indices):
        if not heads:
            continue
        targets = [(layer, head, kind) for kind in ATTENTION_INPUTS for head in heads]
        incoming = [model.routes.get(target, ()) for target in targets]
        keys = tuple(dict.fromkeys(key for row in incoming for key in row))
        columns = {key: index for index, key in enumerate(keys)}
        route = torch.zeros((len(targets), len(keys)), dtype=embedding.dtype)
        for row, incoming_keys in enumerate(incoming):
            for key in incoming_keys:
                route[row, columns[key]] += 1
        model.register_buffer(f"_qkv_route_{layer}", route.to(embedding.device), persistent=False)
        keys_by_layer[layer] = keys
    model._qkv_source_keys = keys_by_layer
    model._attention = MethodType(_batched_attention, model)
    return model


