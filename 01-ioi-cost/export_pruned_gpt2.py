"""Export the three finalized OASR GPT-2 small circuits from the experiment notebook."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F


EXPECTED = {
    "seed_42": (1771, 497),
    "seed_43": (1788, 473),
    "seed_42_overlap_ref_seed_42": (1819, 512),
}
ATTENTION_INPUTS = ("attn_q", "attn_k", "attn_v")
ATTENTION_WEIGHTS = ("W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_O")
MLP_WEIGHTS = ("W_in", "b_in", "W_out", "b_out")
GLOBAL_WEIGHTS = ("embed.W_E", "pos_embed.W_pos", "unembed.W_U", "unembed.b_U")
FORMAT = "oasr-compact-gpt2-v1"
EMBED = (-1, 0, "emb")


def _compile_circuit(circuit, n_layers, n_heads, label):
    """Extract only the source connections in the finalized Boolean mask."""
    kept = {key for key, node in circuit.nodes.items() if node.is_kept()}
    if any(node.has_explicit_weight_masks() for node in circuit.nodes.values()):
        raise ValueError("这个导出脚本适用于只训练了边掩码的三个电路。")
    output = (n_layers, 0, "output")
    if EMBED not in kept or output not in kept:
        raise ValueError("电路缺少保留的输入或输出节点。")

    heads = []
    mlps = []
    for layer in range(n_layers):
        layer_heads = []
        for head in range(n_heads):
            group = [(layer, head, kind) for kind in (*ATTENTION_INPUTS, "attn_o")]
            kept_count = sum(key in kept for key in group)
            if kept_count == len(group):
                layer_heads.append(head)
            elif kept_count:
                raise ValueError(f"L{layer} H{head} 的 Q/K/V/O 掩码不完整。")
        heads.append(layer_heads)
        mlps.append((layer, 0, "mlp") in kept)

    routes = {}
    edge_count = 0
    for edge in circuit.all_edges():
        if edge.is_kept():
            if edge.src not in kept or edge.dst not in kept:
                raise ValueError(f"保留边引用了被屏蔽的节点 {edge.key}")
            routes.setdefault(edge.dst, []).append(edge.src)
            edge_count += 1
    if (edge_count, len(kept)) != EXPECTED[label]:
        raise ValueError(f"{label} 的掩码计数与这次实验不符，得到 {edge_count} 条边、{len(kept)} 个节点。")

    # Follow the original residual-source ordering (attention heads, then MLP).
    for sources in routes.values():
        sources.sort(key=lambda node: (node[0], node[2] == "mlp", node[1]))
    return heads, mlps, routes, edge_count


def _make_checkpoint(model, circuit, label):
    cfg = model.cfg
    if (cfg.n_layers, cfg.n_heads, cfg.d_model) != (12, 12, 768):
        raise ValueError("请传入原 Notebook 的 GPT-2 small CircuitGPT 模型。")
    if cfg.act_fn not in ("gelu_new", "gelu"):
        raise ValueError(f"不支持这个 GPT-2 MLP 激活函数 {cfg.act_fn!r}")

    heads, mlps, routes, edge_count = _compile_circuit(circuit, cfg.n_layers, cfg.n_heads, label)
    base = model.state_dict()
    if base["embed.W_E"].dtype != torch.float32:
        raise ValueError("请加载原实验使用的 FP32 模型再导出。")
    weights = {name: base[name] for name in GLOBAL_WEIGHTS}
    for layer, layer_heads in enumerate(heads):
        if layer_heads:
            prefix = f"blocks.{layer}.attn."
            indices = torch.tensor(layer_heads, dtype=torch.long, device=base[prefix + "W_Q"].device)
            for name in ATTENTION_WEIGHTS:
                weights[prefix + name] = base[prefix + name].index_select(0, indices)
            weights[prefix + "b_O"] = base[prefix + "b_O"]
        if mlps[layer]:
            prefix = f"blocks.{layer}.mlp."
            for name in MLP_WEIGHTS:
                weights[prefix + name] = base[prefix + name]

    return {
        "format": FORMAT,
        "circuit_label": label,
        "original_n_heads": cfg.n_heads,
        "eps": float(cfg.eps),
        "activation": cfg.act_fn,
        "head_indices": heads,
        "keep_mlp": mlps,
        "routes": routes,
        "num_kept_edges": edge_count,
        "weights": weights,
    }


class PrunedGPT2(nn.Module):
    """Evaluate the compact GPT-2 circuit on a [batch, positions] token tensor."""

    def __init__(self, checkpoint):
        super().__init__()
        if checkpoint["format"] != FORMAT:
            raise ValueError("无法识别这个裁剪模型文件。")
        self.head_indices = checkpoint["head_indices"]
        self.keep_mlp = checkpoint["keep_mlp"]
        self.routes = checkpoint["routes"]
        self.original_n_heads = checkpoint["original_n_heads"]
        self.eps = checkpoint["eps"]
        self.activation = checkpoint["activation"]
        self.weights = nn.ParameterDict({
            name.replace(".", "_"): nn.Parameter(tensor, requires_grad=False)
            for name, tensor in checkpoint["weights"].items()
        })

    def _weight(self, name):
        return self.weights[name.replace(".", "_")]

    def _normalize(self, x):
        centered = x - x.mean(dim=-1, keepdim=True)
        scale = (centered.square().mean(dim=-1, keepdim=True) + self.eps).sqrt()
        return centered / scale

    def _gather(self, sources, dst, zero):
        incoming = self.routes.get(dst, ())
        if not incoming:
            # Q/K/V with empty input may still have a projection bias.
            return zero
        if len(incoming) == 1:
            return sources[incoming[0]]
        return torch.stack([sources[src] for src in incoming], dim=0).sum(dim=0)

    def _attention(self, sources, layer, heads, zero, causal_mask):
        prefix = f"blocks.{layer}.attn."
        projected = []
        for kind, letter in zip(ATTENTION_INPUTS, "QKV", strict=True):
            inputs = torch.stack([
                self._gather(sources, (layer, head, kind), zero) for head in heads
            ], dim=2)
            weight = self._weight(prefix + "W_" + letter)
            bias = self._weight(prefix + "b_" + letter)
            projected.append(torch.einsum("bphd,hde->bphe", self._normalize(inputs), weight) + bias)
        q, k, v = projected
        scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(q.shape[-1])
        pattern = scores.masked_fill(causal_mask, -1e8).softmax(dim=-1)
        attended = torch.einsum("bhqk,bkhe->bqhe", pattern, v)
        output = torch.einsum("bqhe,hed->bqhd", attended, self._weight(prefix + "W_O"))
        # The reference splits the shared bias among all 12 original heads.
        output = output + self._weight(prefix + "b_O") / self.original_n_heads
        for compact_index, head in enumerate(heads):
            sources[(layer, head, "attn_o")] = output[:, :, compact_index, :]

    @torch.inference_mode()
    def forward(self, tokens):
        positions = tokens.shape[1]
        embedding = self._weight("embed.W_E")[tokens] + self._weight("pos_embed.W_pos")[:positions]
        sources = {EMBED: embedding}
        zero = torch.zeros_like(embedding)
        causal_mask = torch.ones((positions, positions), dtype=torch.bool, device=tokens.device).triu(1)

        for layer, heads in enumerate(self.head_indices):
            if heads:
                self._attention(sources, layer, heads, zero, causal_mask)
            if self.keep_mlp[layer]:
                key = (layer, 0, "mlp")
                prefix = f"blocks.{layer}.mlp."
                inputs = self._normalize(self._gather(sources, key, zero))
                hidden = inputs @ self._weight(prefix + "W_in") + self._weight(prefix + "b_in")
                approximate = "tanh" if self.activation == "gelu_new" else "none"
                hidden = F.gelu(hidden, approximate=approximate)
                sources[key] = hidden @ self._weight(prefix + "W_out") + self._weight(prefix + "b_out")

        residual = self._gather(sources, (len(self.head_indices), 0, "output"), zero)
        return self._normalize(residual) @ self._weight("unembed.W_U") + self._weight("unembed.b_U")


def load_pruned_model(path, device="cpu"):
    """Load an exported checkpoint without loading the original GPT-2 weights."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    return PrunedGPT2(checkpoint).eval()


@torch.inference_mode()
def export_pruned_models(model, circuits, sample_tokens, output_dir):
    """Verify and save three independently loadable compact FP32 models."""
    missing = set(EXPECTED) - circuits.keys()
    if missing:
        raise ValueError(f"Notebook 尚未加载这些电路 {sorted(missing)}")
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} 已存在，请为这次导出使用另一个目录名。")
    model.eval()
    tokens = sample_tokens.to(device=next(model.parameters()).device, dtype=torch.long)
    if tokens.ndim != 2 or not tokens.numel():
        raise ValueError("验证数据需要非空的 [批量, 序列长度] 词元张量。")

    results = []
    with TemporaryDirectory(prefix=".oasr_export_", dir=output_dir.parent) as staging:
        pending = Path(staging) / output_dir.name
        pending.mkdir()
        for label in EXPECTED:
            print(f"正在导出 {label}", flush=True)
            checkpoint = _make_checkpoint(model, circuits[label], label)
            checkpoint["weights"] = {
                name: tensor.detach().to(device="cpu", copy=True).contiguous()
                for name, tensor in checkpoint["weights"].items()
            }
            name = f"{label}_pruned.pt"
            path = pending / name
            torch.save(checkpoint, path)
            del checkpoint

            # Exercise the same loader that will be used with the delivered files.
            compact = load_pruned_model(path, device=tokens.device)
            expected = model(tokens, circuit=circuits[label])
            actual = compact(tokens)
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=3e-4)
            max_error = (actual - expected).abs().max().item()
            result = {
                "file": name,
                "heads": sum(map(len, compact.head_indices)),
                "mlps": sum(compact.keep_mlp),
                "edges": EXPECTED[label][0],
                "MiB": round(path.stat().st_size / 1024**2, 2),
                "max_logit_error": max_error,
            }
            results.append(result)
            print(f"{name} 已通过输出对照，最大分数差 {max_error:.6g}", flush=True)
            del compact, expected, actual
        pending.rename(output_dir)
    print(f"三个裁剪权重已保存到 {output_dir}")
    return results
