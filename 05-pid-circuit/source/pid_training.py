"""Fit one fixed-budget connected edge mask from whole PID sequences."""

import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F


def _render_prompt(messages, tokenizer, enable_thinking):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def encode_prompt(messages, tokenizer, *, enable_thinking=False):
    """Return one prompt ending at the start of the assistant turn."""
    rendered = _render_prompt(messages, tokenizer, enable_thinking)
    return tokenizer.encode(rendered, add_special_tokens=False)


def prepare_training(rows, tokenizer, max_tokens=None, *, enable_thinking=False):
    """Tokenize without dropping or truncating PID values."""
    eos = tokenizer.eos_token_id
    if not isinstance(eos, int):
        raise ValueError("A tokenizer with one EOS token is required.")

    cases = []
    for row in rows:
        rendered = _render_prompt(row["messages"], tokenizer, enable_thinking)
        prompt = tokenizer.encode(rendered, add_special_tokens=False)
        if not prompt:
            raise ValueError(f"Empty tokenized prompt for {row['id']}.")

        def completion_ids(text):
            full = tokenizer.encode(rendered + text, add_special_tokens=False)
            suffix = full[len(prompt):]
            if full[:len(prompt)] != prompt or not suffix or eos in suffix:
                raise ValueError(f"Invalid prompt-completion token boundary for {row['id']}: {text!r}.")
            return [*suffix, eos]

        positive = completion_ids(row["positive"])
        negatives = [completion_ids(text) for text in row["negatives"]]
        negatives.sort(key=lambda seq: abs(len(seq) - len(positive)))
        # Allow a one-token band above the nearest match, so ties and near
        # matches can rotate across epochs without a hard equal-length filter.
        if negatives:
            closest = abs(len(negatives[0]) - len(positive))
            negatives = [seq for seq in negatives if abs(len(seq) - len(positive)) <= closest + 1]
        longest = len(prompt) + max(map(len, [positive, *negatives]))
        if max_tokens is not None and longest > max_tokens:
            raise ValueError(f"{row['id']} needs {longest} tokens, above the configured limit {max_tokens}.")
        if positive in negatives:
            raise ValueError(f"Positive and negative token sequences match for {row['id']}.")
        cases.append({
            "id": row["id"], "prompt_ids": prompt,
            "positive_ids": positive, "negative_ids": negatives,
        })
    return cases


def _write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _write_mask(path, mask):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, mask, allow_pickle=False)
    temporary.replace(path)


def _save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _settings(config, edge_count):
    keys = ("edge_budget", "epochs", "seed", "learning_rate", "temperature", "gate_noise", "alpha")
    settings = {name: config[name] for name in keys}
    settings["grad_accumulation"] = config.get("grad_accumulation", 1)
    settings["max_updates_per_epoch"] = config.get("max_updates_per_epoch")
    if type(settings["edge_budget"]) is not int or not 1 <= settings["edge_budget"] <= edge_count:
        raise ValueError("edge_budget must be a positive integer no larger than the graph.")
    for name in ("epochs", "grad_accumulation"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer.")
    cap = settings["max_updates_per_epoch"]
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("max_updates_per_epoch must be a positive integer or None.")
    if type(settings["seed"]) is not int:
        raise ValueError("seed must be an integer.")
    for name in ("learning_rate", "temperature", "alpha"):
        if not math.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if not math.isfinite(settings["gate_noise"]) or settings["gate_noise"] < 0:
        raise ValueError("gate_noise must be finite and nonnegative.")
    return settings


def _project(backend, values, budget):
    mask = np.asarray(backend.project(values.detach().cpu().numpy(), budget), dtype=np.bool_)
    if mask.shape != (backend.edge_count,) or int(mask.sum()) != budget:
        raise RuntimeError("The training backend returned a mask outside the edge budget.")
    return mask


def _backward_case(backend, case, negative, make_gates, alpha, weight):
    prompt = case["prompt_ids"]
    positive = case["positive_ids"]
    if negative is None:
        score = backend.sequence_score(prompt, positive, make_gates())
        positive_loss = -alpha * score
        (weight * positive_loss).backward()
        return positive_loss.detach(), None, None

    # Evaluate the score gap without retaining either activation graph. Replay
    # one branch at a time with the exact analytic d(loss)/d(score), holding
    # the hard mask, its noise, and current edge scores fixed across replays.
    # This is the gradient of softplus(S- - S+) - alpha * S+.
    with torch.no_grad():
        gates = make_gates()
        pos_score = backend.sequence_score(prompt, positive, gates)
        neg_score = backend.sequence_score(prompt, negative, gates)
        gap = neg_score - pos_score
        pair_loss = F.softplus(gap)
        coefficient = torch.sigmoid(gap)
    score = backend.sequence_score(prompt, positive, make_gates())
    (-weight * (alpha + coefficient) * score).backward()
    score = backend.sequence_score(prompt, negative, make_gates())
    (weight * coefficient * score).backward()
    return -alpha * pos_score, pair_loss, (gap < 0).float()


def train_masks(backend, cases, config, output_dir, *, paired=False, validation_fn=None):
    """Train one arm and return its validation-selected hard mask and summary.

    Pass an arm-specific output directory. validation_fn(mask) must return a
    JSON-safe dict with pass_rate in [0, 1]. Without a callback the last mask
    is returned. The per-epoch checkpoint can resume an interrupted run.
    """
    if not cases:
        raise ValueError("At least one training plant is required.")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Training IDs must be unique.")
    if paired and not any(case["negative_ids"] for case in cases):
        raise ValueError("The paired arm needs at least one plant with a verified negative.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = _settings(config, backend.edge_count)
    device = torch.device(backend.device)
    backend.model.eval()
    if any(param.requires_grad or param.grad is not None for param in backend.model.parameters()):
        raise RuntimeError("The base model must be frozen with no parameter gradients before training.")
    budget, seed = settings["edge_budget"], settings["seed"]
    initial = torch.Generator(device=device).manual_seed(seed)
    scores = torch.nn.Parameter(0.01 * torch.randn(backend.edge_count, device=device, generator=initial))
    optimizer = torch.optim.Adam([scores], lr=settings["learning_rate"])
    context = {
        "settings": settings, "paired": paired, "edge_count": backend.edge_count,
        "validation_enabled": validation_fn is not None,
        "run_identity": config.get("run_identity"),
        "training_hash": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
    }
    checkpoint = output / "checkpoint.pt"
    history = []
    best_mask = best_epoch = best_key = None
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if context != state["identity"]:
            raise RuntimeError(f"Existing checkpoint has different training inputs or settings: {checkpoint}.")
        with torch.no_grad():
            scores.copy_(state["scores"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_mask, best_epoch, best_key = state["best_mask"].numpy(), state["best_epoch"], tuple(state["best_key"])
        print(f"{output.name} | 从第 {len(history)} 轮后继续", flush=True)

    for epoch in range(len(history), settings["epochs"]):
        epoch_seed = (seed + 104_729 * (epoch + 1)) % (2**63)
        sampler = random.Random(epoch_seed)
        order = list(range(len(cases)))
        sampler.shuffle(order)
        accumulation = settings["grad_accumulation"]
        cap = settings["max_updates_per_epoch"]
        if cap is not None:
            order = order[:cap * accumulation]
        noise_stream = torch.Generator(device=device).manual_seed(epoch_seed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        totals = torch.zeros(3, device=device)
        pairs = backward_tokens = no_grad_tokens = updates = 0
        first_gradients = None

        for start in range(0, len(order), accumulation):
            batch = order[start:start + accumulation]
            weight = 1.0 / len(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                uniform = torch.rand(scores.shape, device=device, generator=noise_stream)
                noise = settings["gate_noise"] * torch.logit(uniform.clamp_(1e-6, 1 - 1e-6))
                noisy = scores + noise
                hard = torch.as_tensor(_project(backend, noisy, budget), device=device, dtype=scores.dtype)
                cutoff = noisy.kthvalue(backend.edge_count - budget + 1).values

            def make_gates():
                soft = ((scores + noise - cutoff) / settings["temperature"]).sigmoid()
                return hard + (soft - soft.detach())

            for index in batch:
                case = cases[index]
                negatives = case["negative_ids"]
                negative = negatives[(seed + index + epoch) % len(negatives)] if paired and negatives else None
                pos_loss, pair_loss, better = _backward_case(
                    backend, case, negative, make_gates, settings["alpha"], weight,
                )
                positive_length = len(case["prompt_ids"]) + len(case["positive_ids"])
                backward_tokens += positive_length
                totals[0] += pos_loss
                if negative is not None:
                    negative_length = len(case["prompt_ids"]) + len(negative)
                    backward_tokens += negative_length
                    no_grad_tokens += positive_length + negative_length
                    totals[1] += pair_loss
                    totals[2] += better
                    pairs += 1
            if scores.grad is None or not torch.isfinite(scores.grad).all().item():
                raise RuntimeError("The mask scores received missing or nonfinite gradients.")
            if updates == 0:
                first_gradients = int(torch.count_nonzero(scores.grad))
                if not first_gradients:
                    raise RuntimeError("The first optimizer update produced no nonzero mask gradients.")
            optimizer.step()
            updates += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        duration = perf_counter() - started
        peak_memory = torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None
        if not torch.isfinite(totals).all().item() or not torch.isfinite(scores).all().item():
            raise RuntimeError("Nonfinite epoch loss or mask scores.")
        final_mask = _project(backend, scores, budget)
        backend.model.eval()
        if validation_fn is None:
            validation = None
            rank = (epoch + 1,)
        else:
            validation = validation_fn(final_mask)
            pass_rate = float(validation["pass_rate"])
            if not math.isfinite(pass_rate) or not 0 <= pass_rate <= 1:
                raise ValueError("validation_fn must report pass_rate as a finite fraction in [0, 1].")
            rank = (pass_rate, -(epoch + 1))
        if best_key is None or rank > best_key:
            best_mask, best_epoch, best_key = final_mask.copy(), epoch + 1, rank
        positive_sum, pair_sum, better_count = totals.tolist()
        record = {
            "epoch": epoch + 1, "train_plants": len(order), "optimizer_updates": updates,
            "paired_plants": pairs, "mean_objective_per_plant": (positive_sum + pair_sum) / len(order),
            "mean_positive_term": positive_sum / len(order),
            "mean_pair_term_on_paired_plants": pair_sum / pairs if pairs else None,
            "pair_ranking_fraction": better_count / pairs if pairs else None,
            "backward_input_tokens": backward_tokens, "extra_no_grad_input_tokens": no_grad_tokens,
            "training_seconds": duration, "peak_reserved_gib": peak_memory,
            "first_update_gradients_nonzero": first_gradients, "validation": validation,
        }
        history.append(record)
        _save_checkpoint(checkpoint, {
            "identity": context, "scores": scores.detach().cpu(), "optimizer": optimizer.state_dict(),
            "history": history, "best_mask": torch.from_numpy(best_mask), "best_epoch": best_epoch,
            "best_key": best_key,
        })
        _write_json(output / "history.json", history)
        line = (f"{output.name} | 轮次 {epoch + 1}/{settings['epochs']} | "
                f"每题损失 {record['mean_objective_per_plant']:.4f} | 更新 {updates} 次 | 配对 {pairs}")
        if validation is not None:
            line += f" | 验证通过率 {pass_rate:.2%}"
        print(line, flush=True)

    assert best_mask is not None and best_epoch is not None
    if any(param.requires_grad or param.grad is not None for param in backend.model.parameters()):
        raise RuntimeError("The base model acquired gradients during mask-only training.")
    _write_mask(output / "hard_mask.npy", best_mask)
    _write_json(output / "history.json", history)
    report = {
        "paired": paired, "best_epoch": best_epoch, "edge_count": backend.edge_count,
        "enabled_edges": budget, "best_validation": history[best_epoch - 1]["validation"],
        "optimizer_updates": sum(row["optimizer_updates"] for row in history),
        "backward_input_tokens": sum(row["backward_input_tokens"] for row in history),
        "extra_no_grad_input_tokens": sum(row["extra_no_grad_input_tokens"] for row in history),
        "training_seconds": sum(row["training_seconds"] for row in history),
    }
    _write_json(output / "training_summary.json", report)
    return best_mask, report
