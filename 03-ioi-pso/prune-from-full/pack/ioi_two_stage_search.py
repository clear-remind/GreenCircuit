"""Two-stage connected IOI pruning and accuracy recovery with PSO."""

from fractions import Fraction
from math import ceil, isfinite
from operator import index
from time import perf_counter

import numpy as np


def _group_geometry(groups, edge_count):
    ids = np.empty(edge_count, dtype=np.intp)
    sizes = np.fromiter(map(len, groups), dtype=np.float32, count=len(groups))
    for group_id, group in enumerate(groups):
        ids[list(group)] = group_id
    return ids, sizes


def _positions(masks, edge_count, geometry):
    if geometry is None:
        rows = np.zeros((len(masks), edge_count), dtype=np.float32)
        for row, mask in zip(rows, masks, strict=True):
            row[list(mask)] = 1
        return rows
    ids, sizes = geometry
    rows = np.empty((len(masks), len(sizes)), dtype=np.float32)
    for row, mask in zip(rows, masks, strict=True):
        counts = np.bincount(ids[list(mask)], minlength=len(sizes))
        np.divide(counts, sizes, out=row)
    return rows


class _Swarm:
    def __init__(self, mask, size):
        self.current = [mask] * size
        self.personal = self.current.copy()
        self.leader = mask
        self.velocity = None

    def priorities(self, count, edge_count, geometry, rng):
        dimensions = edge_count if geometry is None else len(geometry[1])
        if self.velocity is None or self.velocity.shape[1] != dimensions:
            self.velocity = np.zeros((len(self.current), dimensions), dtype=np.float32)
        positions = _positions(self.current[:count], edge_count, geometry)
        personal = _positions(self.personal[:count], edge_count, geometry)
        leader = _positions([self.leader], edge_count, geometry)[0]
        velocity = self.velocity[:count]
        velocity[:] = np.clip(
            0.65 * velocity
            + 1.4 * rng.random(positions.shape, dtype=np.float32) * (personal - positions)
            + 1.4 * rng.random(positions.shape, dtype=np.float32) * (leader - positions),
            -4,
            4,
        )
        return velocity + 0.1 * rng.standard_normal(positions.shape, dtype=np.float32)

    def update(self, masks, rank, full_mask):
        self.current[:len(masks)] = masks
        for slot, mask in enumerate(masks):
            if mask != full_mask and (self.personal[slot] == full_mask or rank(mask) < rank(self.personal[slot])):
                self.personal[slot] = mask
        candidates = dict.fromkeys((self.leader, *self.personal))
        smaller = [mask for mask in candidates if mask != full_mask]
        if smaller:
            self.leader = min(smaller, key=rank)


def run_two_stage_search(
    topology,
    scorer,
    *,
    levels,
    coarse_rounds=20,
    local_rounds=12,
    seed=42,
    coarse_floor=.80,
    fallback_floor=.70,
    seed_min=1500,
    seed_max=1700,
    target_edges=2000,
    max_changes=100,
    max_drop_pp=2,
    progress=None,
):
    """Find compact IOI masks by group cuts and recover accuracy by single-edge PSO."""
    started = perf_counter()
    levels = tuple(map(index, levels))
    if len(levels) != 3 or not 0 < levels[0] < levels[1] < levels[2]:
        raise ValueError("levels must contain three increasing positive example counts")
    low, middle, full = levels
    edge_count = index(topology.edge_count)
    coarse_rounds, local_rounds, seed = index(coarse_rounds), index(local_rounds), index(seed)
    seed_min, seed_max, target_edges = index(seed_min), index(seed_max), index(target_edges)
    max_changes, max_drop_pp = index(max_changes), index(max_drop_pp)
    coarse_floor, fallback_floor = Fraction(str(coarse_floor)), Fraction(str(fallback_floor))
    if not (
        0 < seed_min <= seed_max <= target_edges <= edge_count and coarse_rounds >= 0
        and local_rounds >= 0 and max_changes >= 1 and 0 <= max_drop_pp <= 100
        and 0 <= fallback_floor <= coarse_floor <= 1
    ):
        raise ValueError("invalid edge targets, PSO rounds, or accuracy limits")

    full_mask = tuple(range(edge_count))
    rng = np.random.default_rng(seed)
    examples_before = index(scorer.examples_evaluated)
    masks_before = index(scorer.masks_evaluated)
    scores = {}
    late_cuts = {}
    coarse_history, local_history = [], []

    def score(mask, n):
        key = mask, n
        if key not in scores:
            row = scorer.score(None if mask == full_mask else mask, n)
            result = {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
            count, correct = index(result["n_examples"]), index(result["n_correct"])
            loss = float(result["mean_logit_loss"])
            if count != n or not 0 <= correct <= count or not isfinite(loss):
                raise ValueError("scorer returned an invalid evaluation tier")
            result.update(n_examples=count, n_correct=correct, accuracy=correct / count, mean_logit_loss=loss)
            scores[key] = result
        return scores[key]

    full_metrics = score(full_mask, full)

    def report_mask(mask):
        return {"edge_indices": None if mask == full_mask else list(mask), "k": len(mask), "metrics": score(mask, full)}

    def same_tier_rank(mask, n, correct_target, target_k, width):
        metrics = score(mask, n)
        return (
            max(0, abs(len(mask) - target_k) - width), metrics["n_correct"] < correct_target,
            metrics["mean_logit_loss"], -metrics["n_correct"],
        )

    def best_accuracy(mask):
        metrics = score(mask, full)
        return -metrics["n_correct"], len(mask), metrics["mean_logit_loss"]

    def compact_first(mask):
        correct, k, loss = best_accuracy(mask)
        return k, correct, loss

    def counters():
        return {
            "examples_evaluated": index(scorer.examples_evaluated) - examples_before,
            "masks_evaluated": index(scorer.masks_evaluated) - masks_before,
            "elapsed_seconds": perf_counter() - started,
        }

    def append(history, summary):
        history.append(summary)
        if progress is not None:
            progress(summary)

    # Each coarse band has its own pBest and gBest on the first scoring tier.
    rates = (.10, .15, .20)
    coarse_swarms = [_Swarm(full_mask, 8) for _ in rates]
    anchor = full_mask
    fallback_seeds = {}
    scale = 1.0
    success_streak = 0
    coarse_proposals = 0
    groups_by_stage = {}

    for round_index in range(1, coarse_rounds + 1):
        if len(anchor) <= seed_max:
            break
        scores.clear()
        before = anchor
        before_edges = set(before)
        k = len(before)
        group_name = "coarse" if k > 8000 else "medium" if k > 4000 else "fine"
        if group_name not in groups_by_stage:
            groups = topology.groups_for(group_name)
            groups_by_stage[group_name] = groups, _group_geometry(groups, edge_count), max(map(len, groups)) - 1
        groups, geometry, overshoot = groups_by_stage[group_name]
        scale_before = scale
        drops = []
        finalists = []
        candidates_seen = set()
        middle_count = 0
        for band, (rate, swarm) in enumerate(zip(rates, coarse_swarms, strict=True)):
            drop = max(1, min(round(k * rate * scale), k - seed_min - overshoot))
            drops.append(drop)
            width = max(1, drop // 3)

            def rank(mask, n=low):
                return same_tier_rank(mask, n, ceil(coarse_floor * n), k - drop, width)

            candidates = tuple(
                topology.connected_mask(topology.propose(
                    before, priority, np.random.default_rng([seed, 0, round_index, band, particle]),
                    groups=groups, reduction=drop, allow_restore=False,
                ))
                for particle, priority in enumerate(swarm.priorities(8, edge_count, geometry, rng))
            )
            if any(not candidate or len(candidate) > k or not set(candidate).issubset(before_edges) for candidate in candidates):
                raise ValueError("coarse proposals must be nonempty subgraphs of their parent")
            coarse_proposals += len(candidates)
            for mask in dict.fromkeys(candidates):
                score(mask, low)
            swarm.update(candidates, rank, full_mask)
            smaller = [mask for mask in dict.fromkeys(candidates) if seed_min <= len(mask) < k]
            candidates_seen.update(smaller)
            promoted = sorted(smaller, key=rank)[:2]
            for mask in promoted:
                score(mask, middle)
            middle_count += len(promoted)
            if promoted:
                finalist = min(promoted, key=lambda mask: rank(mask, middle))
                score(finalist, full)
                finalists.append(finalist)

        finalists = tuple(dict.fromkeys(finalists))
        full_threshold = ceil(coarse_floor * full)
        fallback_threshold = ceil(fallback_floor * full)
        accepted = [mask for mask in finalists if score(mask, full)["n_correct"] >= full_threshold]
        for mask in finalists:
            if len(mask) <= seed_max and score(mask, full)["n_correct"] >= fallback_threshold:
                fallback_seeds[mask] = (score(mask, full), tuple(sorted(before_edges.difference(mask)))[:512])
        if len(fallback_seeds) > 3:
            retained = sorted(
                fallback_seeds,
                key=lambda mask: (fallback_seeds[mask][0]["n_correct"] < full_threshold,
                                  -fallback_seeds[mask][0]["n_correct"], len(mask),
                                  fallback_seeds[mask][0]["mean_logit_loss"]),
            )[:3]
            fallback_seeds = {mask: fallback_seeds[mask] for mask in retained}
        if accepted:
            anchor = min(accepted, key=compact_first)
            removed_edges = sorted(before_edges.difference(anchor))
            for edge in removed_edges[-512:]:
                late_cuts.pop(edge, None)
                late_cuts[edge] = None
            while len(late_cuts) > 512:
                late_cuts.pop(next(iter(late_cuts)))
            success_streak += 1
            if success_streak % 2 == 0:
                scale = min(1.0, scale * 1.25)
        else:
            removed_edges = []
            success_streak = 0
            scale *= 0.5
        initial_metrics, frontier_metrics = score(before, full), score(anchor, full)
        append(coarse_history, {
            "stage": "coarse", "round_index": round_index, "grouping": group_name,
            "proposed": 24, "unique_smaller_candidates": len(candidates_seen),
            "middle_promotions": middle_count, "full_promotions": len(finalists),
            "planned_drops": drops, "step_scale": scale_before, "next_step_scale": scale,
            "frontier_edges_before": k, "frontier_edges_after": len(anchor),
            "initial_accuracy": initial_metrics["accuracy"], "initial_loss": initial_metrics["mean_logit_loss"],
            "frontier_accuracy": frontier_metrics["accuracy"], "frontier_loss": frontier_metrics["mean_logit_loss"],
            "accepted": bool(accepted), "actual_drop": k - len(anchor), "removed_edges": removed_edges,
            "finalists": [{"k": len(mask), **score(mask, full)} for mask in finalists],
            "compact_seeds": len(fallback_seeds), **counters(),
        })

    coarse_best = report_mask(anchor)
    seed_masks = sorted(
        fallback_seeds,
        key=lambda mask: (fallback_seeds[mask][0]["n_correct"] < ceil(coarse_floor * full),
                          -fallback_seeds[mask][0]["n_correct"], len(mask),
                          fallback_seeds[mask][0]["mean_logit_loss"]),
    )
    seeds = [{"edge_indices": list(mask), "k": len(mask), "metrics": fallback_seeds[mask][0]} for mask in seed_masks]
    local_proposals = 0
    best_mask = anchor
    best_metrics = coarse_best["metrics"]
    status = "no_compact_seed"

    if seed_masks:
        # Keep the best deployment-size graph found, even when its seed's search parent grows.
        local_parents = seed_masks.copy()
        local_swarms = [_Swarm(mask, 16) for mask in seed_masks]
        hints = [tuple(dict.fromkeys((*fallback_seeds[mask][1], *reversed(late_cuts))))[:512] for mask in seed_masks]
        correct_targets = {n: score(full_mask, n)["n_correct"] - max_drop_pp * n // 100 for n in levels}

        def final_rank(mask, row):
            correct, loss = row["n_correct"], row["mean_logit_loss"]
            if correct >= correct_targets[full]:
                return 0, len(mask), -correct, loss
            return 1, -correct, len(mask), loss

        best_mask = min(seed_masks, key=lambda mask: final_rank(mask, fallback_seeds[mask][0]))
        best_metrics = fallback_seeds[best_mask][0]
        for round_index in range(1, local_rounds + 1):
            scores.clear()
            base_parents = local_parents.copy()
            if round_index == 1:
                allocations = [16 // len(seed_masks) + (i < 16 % len(seed_masks)) for i in range(len(seed_masks))]
            else:
                allocations = [2] * len(seed_masks)
                favored = min(range(len(seed_masks)), key=lambda i: final_rank(base_parents[i], score(base_parents[i], full)))
                allocations[favored] += 16 - sum(allocations)

            origins = {}
            offered = []
            changes = []
            for origin, (parent, swarm, count) in enumerate(zip(base_parents, local_swarms, allocations, strict=True)):
                candidates = []
                for slot, priority in enumerate(swarm.priorities(count, edge_count, None, rng)):
                    mask = topology.connected_mask(topology.propose_local(
                        parent, priority, np.random.default_rng([seed, 1, round_index, origin, slot]),
                        max_changes=max_changes, preferred_edges=hints[origin],
                    ))
                    difference = len(set(parent).symmetric_difference(mask))
                    if not mask or difference > max_changes:
                        raise ValueError("local proposals must be nonempty and within the actual edge-change limit")
                    changes.append(difference)
                    score(mask, low)
                    candidates.append(mask)
                    if mask != parent:
                        origins.setdefault(mask, set()).add(origin)
                candidates = tuple(candidates)
                local_proposals += len(candidates)
                swarm.update(candidates, lambda mask: same_tier_rank(mask, low, correct_targets[low], len(parent), max_changes), full_mask)
                offered.append(tuple(mask for mask in dict.fromkeys(candidates) if mask != parent))

            # Give every seed one promotion when it proposed a new graph, then fill globally.
            def promote_rank(mask, n):
                row = score(mask, n)
                return row["n_correct"] < correct_targets[n], row["mean_logit_loss"], -row["n_correct"], len(mask)

            promoted = []
            for candidates in offered:
                ordered = sorted(candidates, key=lambda mask: promote_rank(mask, low))
                if ordered and ordered[0] not in promoted:
                    promoted.append(ordered[0])
            remaining = sorted((mask for mask in origins if mask not in promoted), key=lambda mask: promote_rank(mask, low))
            promoted.extend(remaining[:4 - len(promoted)])
            for mask in promoted:
                score(mask, middle)
            finalists = sorted(promoted, key=lambda mask: promote_rank(mask, middle))[:2]
            for mask in finalists:
                metrics = score(mask, full)
                for origin in origins[mask]:
                    parent = local_parents[origin]
                    if final_rank(mask, metrics) < final_rank(parent, score(parent, full)):
                        local_parents[origin] = mask
                if len(mask) <= target_edges and final_rank(mask, metrics) < final_rank(best_mask, best_metrics):
                    best_mask, best_metrics = mask, metrics

            append(local_history, {
                "stage": "local", "round_index": round_index, "proposed": 16,
                "allocations": allocations, "unique_candidates": len(origins),
                "middle_promotions": len(promoted), "full_promotions": len(finalists),
                "minimum_changes": min(changes), "maximum_changes": max(changes),
                "frontier_edges_after": len(best_mask), "frontier_accuracy": best_metrics["accuracy"],
                "frontier_loss": best_metrics["mean_logit_loss"],
                "parents": [{"k": len(mask), **score(mask, full)} for mask in local_parents],
                "finalists": [{"k": len(mask), **score(mask, full)} for mask in finalists],
                **counters(),
            })
        status = "reached_target" if best_metrics["n_correct"] >= correct_targets[full] else "local_budget"

    return {
        "method": "pso", "seed": seed, "levels": list(levels), "status": status,
        "full_metrics": full_metrics,
        "best": {"edge_indices": None if best_mask == full_mask else list(best_mask), "k": len(best_mask), "metrics": best_metrics},
        "coarse_best": coarse_best, "seeds": seeds, "coarse_history": coarse_history, "local_history": local_history,
        "proposals": coarse_proposals + local_proposals, "coarse_proposals": coarse_proposals,
        "local_proposals": local_proposals, "reached_target": status == "reached_target",
        "restorative_hints": list(reversed(late_cuts)), **counters(),
    }
