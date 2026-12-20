"""Compare batched Q/K/V routing with the existing OASR inference paths."""

import math
from statistics import median
import time
from pathlib import Path
from types import MethodType

import pandas as pd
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


def _measure(forward, tokens, device, warmup, iterations):
    for _ in range(warmup):
        output = forward(tokens)
        del output
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Initialize the events before recording the measured wall-clock interval.
    start.record()
    end.record()
    end.synchronize()
    cuda_times, wall_times = [], []
    for _ in range(iterations):
        started = time.perf_counter()
        start.record()
        output = forward(tokens)
        end.record()
        end.synchronize()
        wall_times.append((time.perf_counter() - started) * 1000)
        cuda_times.append(start.elapsed_time(end))
        del output
    peak = torch.cuda.max_memory_allocated(device)
    mib = 1024**2
    return {
        "peak_allocated_MiB": peak / mib,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved(device) / mib,
        "forward_extra_allocated_MiB": (peak - baseline) / mib,
    }, cuda_times, wall_times


@torch.inference_mode()
def run_qkv_ab(full_model, test_loader, checkpoint, *, batches=(1, 8, 32), rounds=3,
               warmup=15, iterations=50):
    """Measure fixed-input forwards, one GPU-resident model at a time."""
    if not torch.cuda.is_available():
        raise RuntimeError("此测试需要 CUDA GPU。")
    if not batches or min(*batches, rounds, warmup, iterations) < 1:
        raise ValueError("批大小、轮数、预热和计时次数均须为正。")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    inputs = next(iter(test_loader))["input_ids"][:max(batches)].detach().cpu().contiguous()
    if inputs.shape[0] != max(batches):
        raise ValueError("第一个测试批次的样本数不足。")

    parameter = next(full_model.parameters())
    original_device, dtype = parameter.device, parameter.dtype
    original_training = full_model.training
    device = original_device if original_device.type == "cuda" else torch.device("cuda", torch.cuda.current_device())
    del parameter
    variants = ("full", "pruned_original", "pruned_batched_qkv")
    round_rows = []
    timings = {(mode, batch): ([], []) for mode in variants for batch in batches}
    logit_errors = []
    gpu_name = torch.cuda.get_device_name(device)
    print(f"{gpu_name} | {dtype} | 序列长度 {inputs.shape[1]}", flush=True)

    compact = active = None
    original_attention = optimized_attention = None
    tokens = expected = actual = None
    with torch.cuda.device(device):
        try:
            full_model.to("cpu").eval()
            compact = load_pruned_model(checkpoint, device=device)
            if next(compact.parameters()).dtype != dtype:
                raise ValueError("完整版和裁剪版的权重精度不同。")
            original_attention = compact._attention
            enable_batched_qkv(compact)
            optimized_attention = compact._attention
            for batch in batches:
                tokens = inputs[:batch].to(device)
                compact._attention = original_attention
                expected = compact(tokens)
                compact._attention = optimized_attention
                actual = compact(tokens)
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=3e-4)
                error = (actual - expected).abs().max().item()
                logit_errors.append({"batch_size": batch, "max_abs_logit_diff": error})
                print(f"B{batch} 整词表对照通过，最大绝对分数差 {error:.6g}", flush=True)
                del tokens, expected, actual
            del compact._attention
            original_attention = optimized_attention = compact = None
            torch.cuda.empty_cache()

            for index in range(rounds):
                # Rotate to give each implementation each position in three rounds.
                offset = index % len(variants)
                order = variants[offset:] + variants[:offset]
                if (index // len(variants)) % 2:
                    order = order[::-1]
                for position, mode in enumerate(order, start=1):
                    if mode == "full":
                        active = full_model.to(device)
                    else:
                        active = load_pruned_model(checkpoint, device=device)
                        if mode == "pruned_batched_qkv":
                            enable_batched_qkv(active)
                    for batch in batches:
                        torch.cuda.empty_cache()
                        tokens = inputs[:batch].to(device)
                        memory, cuda_times, wall_times = _measure(active, tokens, device, warmup, iterations)
                        pooled_cuda, pooled_wall = timings[(mode, batch)]
                        pooled_cuda.extend(cuda_times)
                        pooled_wall.extend(wall_times)
                        cuda_p50 = median(cuda_times)
                        round_rows.append({
                            "mode": mode, "round": index + 1, "order_in_round": position,
                            "batch_size": batch, "latency_samples": iterations,
                            "cuda_event_p50_ms": cuda_p50,
                            "forward_wall_p50_ms": median(wall_times), **memory,
                        })
                        print(f"第 {index + 1} 轮 {mode} B{batch} | CUDA P50 {cuda_p50:.3f} ms", flush=True)
                        del tokens
                    if mode == "full":
                        full_model.to("cpu")
                    elif mode == "pruned_batched_qkv":
                        del active._attention
                    active = None
        finally:
            # A failed check or measurement can leave models referenced by a traceback.
            # Move their parameters off the GPU before restoring the full model.
            if compact is not None:
                compact.__dict__.pop("_attention", None)
                compact.to("cpu")
            if active is not None and active is not full_model:
                active.__dict__.pop("_attention", None)
                active.to("cpu")
            original_attention = optimized_attention = compact = active = None
            tokens = expected = actual = None
            full_model.to(original_device).train(original_training)

    detail = pd.DataFrame(round_rows)
    summary = []
    for (mode, batch), (cuda_times, wall_times) in timings.items():
        group = detail[(detail["mode"] == mode) & (detail["batch_size"] == batch)]
        summary.append({
            "mode": mode, "batch_size": batch, "sequence_length": inputs.shape[1],
            "gpu_name": gpu_name, "dtype": str(dtype), "latency_samples": len(cuda_times),
            "cuda_event_p50_ms": median(cuda_times),
            "forward_wall_p50_ms": median(wall_times),
            "round_cuda_p50_min_ms": group["cuda_event_p50_ms"].min(),
            "round_cuda_p50_max_ms": group["cuda_event_p50_ms"].max(),
            **group[["peak_allocated_MiB", "peak_reserved_MiB", "forward_extra_allocated_MiB"]].max().to_dict(),
        })
    return pd.DataFrame(summary), detail, pd.DataFrame(logit_errors)
