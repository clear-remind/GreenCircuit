"""Train fixed-budget edge gates for GPT-2 Small full-name IOI."""

import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F


_DEFAULT_CONFIG = {
    'seed': 42,
    'batch_size': 8,
    'grad_accumulation': 4,
    'eval_batch_size': 16,
    'learning_rate': 0.05,
    'temperature': 0.5,
    'gate_noise': 0.25,
    'union_boost': 0.5,
    'stage_epochs': 4,
}
_METRICS = {0: 'first_correct', 1: 'gold_surname_correct', None: 'pair_correct'}


def _settings(backend, splits, config):
    keys = {*_DEFAULT_CONFIG, 'edge_budget'}
    settings = {**_DEFAULT_CONFIG, **{key: value for key, value in config.items() if key in keys}}
    settings['edge_budget'] = int(settings['edge_budget'])
    if not 0 < settings['edge_budget'] <= backend.edge_count:
        raise ValueError('edge_budget is outside the available model graph.')
    for key in ('batch_size', 'grad_accumulation', 'eval_batch_size', 'stage_epochs'):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    for key in ('learning_rate', 'temperature', 'gate_noise', 'union_boost'):
        if not np.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative.')
    if not settings['temperature'] or not settings['learning_rate']:
        raise ValueError('temperature and learning_rate must be positive.')
    if not splits['train'] or not splits['validation']:
        raise ValueError('Training and validation sets must both contain examples.')
    return settings


def _save_checkpoint(path, payload):
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def _write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def _train(backend, splits, config, output, *, position, epochs, epoch_offset=0, prior=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train, validation = splits['train'], splits['validation']
    device = torch.device(backend.device)
    budget, seed = config['edge_budget'], config['seed']
    batches_per_update = config['grad_accumulation']
    microbatch_size = config['batch_size']
    update_size = microbatch_size * batches_per_update
    phase = output.name
    metric = _METRICS[position]

    # Start all phases at the same scores before applying a finite union boost.
    initial_rng = torch.Generator(device=device).manual_seed(seed)
    scores = 0.01 * torch.randn(backend.edge_count, device=device, generator=initial_rng)
    if prior is not None:
        scores += config['union_boost'] * torch.as_tensor(prior, device=device)
    scores = torch.nn.Parameter(scores)
    optimizer = torch.optim.Adam([scores], lr=config['learning_rate'])
    identity = {'config': config, 'position': position, 'epochs': epochs, 'epoch_offset': epoch_offset,
                'edge_count': int(backend.edge_count),
                'data': hashlib.sha256(json.dumps([train, validation], sort_keys=True).encode()).hexdigest(),
                'prior': hashlib.sha256(prior.tobytes()).hexdigest() if prior is not None else None}
    checkpoint = output / 'checkpoint.pt'
    history = []
    best_mask, best_epoch, best_key = None, None, None
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['identity'] != identity:
            raise ValueError(f'Checkpoint configuration has changed: {checkpoint}')
        with torch.no_grad():
            scores.copy_(state['scores'])
        optimizer.load_state_dict(state['optimizer'])
        history = state['history']
        best_mask, best_epoch, best_key = state['best_mask'].numpy(), state['best_epoch'], state['best_key']
        print(f'{phase} | resumed after epoch {len(history)}/{epochs}', flush=True)

    for epoch in range(len(history), epochs):
        epoch_seed = seed + 104_729 * (epoch + epoch_offset + 1)
        order = list(range(len(train)))
        random.Random(epoch_seed).shuffle(order)
        stream = torch.Generator(device=device).manual_seed(epoch_seed)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        total_loss = torch.zeros((), device=device)
        first_gradient_count = None
        updates = 0
        for start in range(0, len(order), update_size):
            indices = order[start:start + update_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                uniform = torch.rand(scores.shape, device=device, generator=stream)
                noise = config['gate_noise'] * torch.logit(uniform.clamp_(1e-6, 1 - 1e-6))
                noisy_scores = scores + noise
                hard = backend.project(noisy_scores.cpu().numpy(), budget)
                hard_tensor = torch.as_tensor(hard, device=device, dtype=scores.dtype)
                cutoff = noisy_scores.kthvalue(backend.edge_count - budget + 1).values
            for offset in range(0, len(indices), microbatch_size):
                batch = [train[index] for index in indices[offset:offset + microbatch_size]]
                labels = torch.tensor([case['target_ids'] for case in batch], device=device)
                # Forward sees the connected binary mask. The sigmoid supplies
                # a gradient for edge scores, including scores outside the mask.
                soft = ((scores + noise - cutoff) / config['temperature']).sigmoid()
                gates = hard_tensor + (soft - soft.detach())
                logits = backend.teacher_logits(batch, gates)
                if position is None:
                    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
                else:
                    loss = F.cross_entropy(logits[:, position], labels[:, position])
                (loss * (len(batch) / len(indices))).backward()
                total_loss += loss.detach() * len(batch)
            if scores.grad is None or not torch.isfinite(scores.grad).all():
                raise RuntimeError(f'{phase}: missing or non-finite edge-gate gradients.')
            if updates == 0:
                first_gradient_count = int(torch.count_nonzero(scores.grad))
                if first_gradient_count == 0:
                    raise RuntimeError(f'{phase}: all edge-gate gradients are zero.')
            optimizer.step()
            updates += 1

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        reserved = torch.cuda.max_memory_reserved(device) / 2**30 if device.type == 'cuda' else None
        if not torch.isfinite(scores).all() or not torch.isfinite(total_loss):
            raise RuntimeError(f'{phase}: non-finite training scores or loss.')
        with torch.no_grad():
            hard = backend.project(scores.detach().cpu().numpy(), budget)
            hard_tensor = torch.as_tensor(hard, device=device, dtype=scores.dtype)
            report = backend.evaluate(validation, hard_tensor, batch_size=config['eval_batch_size'])
        summary = {key: value for key, value in report.items() if key != 'records'}
        # A relevant component metric breaks ties for the shared mask.
        # Preserve the earlier epoch when both scores tie.
        key = (int(report[metric]), int(report['first_correct'])) if position is None else (int(report[metric]),)
        if best_key is None or key > best_key:
            best_mask = hard.copy()
            best_epoch, best_key = epoch + 1, key
        history.append({'epoch': epoch + 1, 'train_cross_entropy': float(total_loss / len(train)),
                        'train_samples': len(train), 'optimizer_updates': updates,
                        'train_seconds': seconds, 'peak_reserved_gib': reserved,
                        'first_update_gradients_nonzero': first_gradient_count,
                        'hard_edges': int(hard.sum()), 'validation': summary})
        print(f'{phase} | epoch {epoch + 1}/{epochs} | CE {history[-1]["train_cross_entropy"]:.4f} | '
              f'{metric} {report[metric]}/{report["n"]} | {budget:,} edges | {seconds:.1f}s', flush=True)
        _save_checkpoint(checkpoint, {'identity': identity, 'scores': scores.detach().cpu(),
                                       'optimizer': optimizer.state_dict(), 'history': history,
                                       'best_mask': torch.from_numpy(best_mask),
                                       'best_epoch': best_epoch, 'best_key': best_key})
        _write_json(output / 'history.json', history)

    np.save(output / 'hard_mask.npy', best_mask, allow_pickle=False)
    _write_json(output / 'history.json', history)
    metadata = {'best_epoch': best_epoch, 'metric': metric, 'validation': history[best_epoch - 1]['validation'],
                'effective_edges': int(best_mask.sum()), 'train_samples': sum(row['train_samples'] for row in history),
                'optimizer_updates': sum(row['optimizer_updates'] for row in history),
                'train_seconds': sum(row['train_seconds'] for row in history)}
    _write_json(output / 'training_summary.json', metadata)
    return best_mask, metadata


def train_direct(backend, splits, config, output_dir, *, epochs=None):
    """Train a shared mask on both positions for the whole compute budget."""
    settings = _settings(backend, splits, config)
    if epochs is None:
        epochs = 3 * settings['stage_epochs']
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError('epochs must be a positive integer.')
    return _train(backend, splits, settings, output_dir, position=None, epochs=epochs)


def train_union(backend, splits, config, output_dir):
    """Learn position masks, then initialize one shared mask with their union."""
    settings = _settings(backend, splits, config)
    epochs = settings['stage_epochs']
    output = Path(output_dir)
    first, first_info = _train(backend, splits, settings, output / 'first', position=0, epochs=epochs)
    second, second_info = _train(backend, splits, settings, output / 'surname', position=1, epochs=epochs,
                                 epoch_offset=epochs)
    union = first | second
    np.save(output / 'raw_union.npy', union, allow_pickle=False)
    final, shared_info = _train(backend, splits, settings, output / 'shared', position=None,
                                epochs=epochs, epoch_offset=2 * epochs, prior=union)
    np.save(output / 'hard_mask.npy', final, allow_pickle=False)
    phases = {'first': first_info, 'surname': second_info, 'shared': shared_info}
    info = {**shared_info, 'train_samples': sum(item['train_samples'] for item in phases.values()),
            'optimizer_updates': sum(item['optimizer_updates'] for item in phases.values()),
            'train_seconds': sum(item['train_seconds'] for item in phases.values()),
            'raw_union_edges': int(union.sum()), 'intersection_edges': int((first & second).sum()),
            'final_edges_in_union': int((final & union).sum()), 'phases': phases}
    _write_json(output / 'training_summary.json', info)
    return final, info
