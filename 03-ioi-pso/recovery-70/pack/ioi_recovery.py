"""Calibrate diverse connected recovery starts against an IOI reference mask."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil, floor, isfinite
from operator import index
from statistics import median

import numpy as np


def _sample(values, count, rng):
    return set(rng.choice(values, size=count, replace=False).tolist())


def _replacement_edges(topology, mask, anchor, rng, max_additions=None):
    """Add a few non-reference gates whose endpoints already lie on live paths."""
    reachable, upstream = topology._reachable(mask)
    candidates = [
        edge for edge, (src, dst) in enumerate(topology._ends)
        if edge not in anchor and edge not in mask and src in reachable and dst in upstream
    ]
    room = min(len(candidates), topology.max_edges - len(mask), topology.max_swap,
               len(anchor - mask))
    if max_additions is not None:
        room = min(room, max_additions)
    if room <= 0:
        return set()
    return _sample(candidates, int(rng.integers(1, room + 1)), rng)


def _reference_proposer(topology, anchor_mask, anchor_set, rng, local_variant):
    """Use the same turn order and full-reference cuts as the v7 calibration."""
    readout = [edge for edge in anchor_mask if topology.edge_keys[edge][0][2] == "output"]
    internal = [edge for edge in anchor_mask if topology.edge_keys[edge][0][2] != "output"]
    heads = defaultdict(set)
    for edge in anchor_mask:
        for layer, head, kind in topology.edge_keys[edge]:
            if kind in ("attn_q", "attn_k", "attn_v", "attn_o"):
                heads[(layer, head)].add(edge)
    head_groups = list(heads.values())
    direct_heads = [i for i, group in enumerate(head_groups) if group.intersection(readout)]
    single_cuts = rng.permutation(readout).tolist()

    def propose(trial):
        if trial < len(single_cuts):
            return "readout_single", anchor_set - {single_cuts[trial]}

        family = (trial - len(single_cuts)) % 4
        if family == 0 and len(readout) >= 3:
            count = int(rng.integers(2, max(2, len(readout) // 2) + 1))
            return "readout_group", anchor_set - _sample(readout, count, rng)
        if family == 1 and head_groups:
            # Sample both directly read-out heads and heads feeding other heads.
            candidates = direct_heads if direct_heads and rng.random() < 0.5 else list(range(len(head_groups)))
            count = int(rng.integers(1, min(3, len(candidates)) + 1))
            cut = set().union(*(head_groups[i] for i in _sample(candidates, count, rng)))
            return "head_group", anchor_set - cut
        if family == 3:
            base = local_variant()
            if base is not None:
                return "local_variant", base

        source = internal or list(anchor_mask)
        count = max(1, round(len(source) * rng.uniform(0.05, 0.25)))
        return "internal_edges", anchor_set - _sample(source, count, rng)

    return propose


def build_recovery_starts(
    topology,
    anchor,
    scorer,
    *,
    calibration_count,
    particles,
    seed,
    max_trials=128,
    drop_range=(0.08, 0.35),
    progress=None,
):
    """Return distinct masks and aligned records from one fixed calibration panel.

    The anchor is scored once. `max_trials` bounds candidate proposals. A start
    must have strictly lower accuracy than the anchor and lie in `drop_range`.
    When the budget yields fewer starts than requested, return those available
    if at least two (or the single requested start) passed calibration.
    Progress callbacks receive a diagnostic dictionary for each scored proposal.
    """
    calibration_count = index(calibration_count)
    particles = index(particles)
    max_trials = index(max_trials)
    low, high = map(float, drop_range)
    if calibration_count < 1 or particles < 1 or max_trials < particles:
        raise ValueError("Calibration needs positive example and particle counts and sufficient trials.")
    if not (0 <= low <= high <= 1 and high > 0):
        raise ValueError("The accuracy-drop interval must lie in [0, 1] and include a positive drop.")
    anchor_mask = tuple(sorted(index(edge) for edge in anchor))
    anchor_set = set(anchor_mask)
    if (
        not topology.min_edges <= len(anchor_mask) <= topology.max_edges
        or len(anchor_set) != len(anchor_mask)
        or anchor_mask[0] < 0 or anchor_mask[-1] >= topology.edge_count
        or topology.connected_count(anchor_mask) != len(anchor_mask)
    ):
        raise ValueError("The anchor must be a connected, valid mask within the edge budget.")

    def score(mask):
        correct, mean_loss = scorer(mask)
        correct, mean_loss = index(correct), float(mean_loss)
        if not 0 <= correct <= calibration_count or not isfinite(mean_loss):
            raise ValueError("The calibration scorer returned an invalid correct count or mean loss.")
        return correct, mean_loss

    anchor_correct, _ = score(anchor_mask)
    rng = np.random.default_rng(seed)
    accepted = []
    seen = {anchor_mask}
    observed_drops = []
    num_bands = min(3, particles)
    boundaries = np.linspace(low, high, num_bands + 1)

    def local_variant():
        if not accepted:
            return None
        base = set(accepted[rng.integers(len(accepted))][0])
        if rng.random() < 0.5 and len(base) > topology.min_edges:
            cut = _sample(sorted(base), min(len(base) - 1, int(rng.integers(1, topology.max_swap + 1))), rng)
            base.difference_update(cut)
        return base

    propose = _reference_proposer(topology, anchor_mask, anchor_set, rng, local_variant)

    for trial in range(max_trials):
        family, proposed = propose(trial)
        proposed = topology._connected(proposed)
        if not proposed:
            continue
        if family == "local_variant" or (family != "readout_single" and rng.random() < 0.5):
            proposed |= _replacement_edges(topology, proposed, anchor_set, rng)
        mask = tuple(sorted(proposed))
        if not topology.min_edges <= len(mask) <= topology.max_edges or mask in seen:
            continue
        seen.add(mask)

        correct, mean_loss = score(mask)
        drop = (anchor_correct - correct) / calibration_count
        observed_drops.append(drop)
        if drop > 0 and low <= drop <= high:
            dropped = anchor_set - proposed
            band = min(num_bands - 1, int(np.searchsorted(boundaries[1:], drop, side="right")))
            record = {
                "k": len(mask),
                "n_correct": correct,
                "mean_logit_loss": mean_loss,
                "dropped_reference_edges": len(dropped),
                "additions": len(proposed - anchor_set),
                "accuracy_drop": drop,
                "calibration_accuracy": correct / calibration_count,
                "family": family,
            }
            accepted.append((mask, record, dropped, band))
        if progress is not None:
            progress({"trial": trial + 1, "scored": len(observed_drops), "in_band": len(accepted),
                      "accuracy_drop": drop, "calibration_count": calibration_count})
        if len(accepted) >= 2 * particles and len({entry[3] for entry in accepted}) == num_bands:
            break

    if len(accepted) < min(2, particles):
        observed = (f"{min(observed_drops):.1%} to {max(observed_drops):.1%}"
                    if observed_drops else "unavailable")
        raise RuntimeError(
            f"Only {len(accepted)} of {particles} distinct connected starts calibrated within "
            f"{low:.1%}–{high:.1%} accuracy drop. Tried {max_trials} proposals and scored "
            f"{len(observed_drops)} masks. Observed drops: {observed}; "
            f"anchor accuracy: {anchor_correct / calibration_count:.1%}."
        )

    selected = []
    for position in range(min(len(accepted), particles)):
        band = position % num_bands
        midpoint = (boundaries[band] + boundaries[band + 1]) / 2
        pool = [entry for entry in accepted if entry[3] == band] or accepted

        def preference(entry):
            _, record, missing, _ = entry
            overlap = max((len(missing & old[2]) / len(missing | old[2])
                           for old in selected if missing or old[2]), default=0.0)
            return overlap, abs(record["accuracy_drop"] - midpoint), len(missing)

        choice = min(pool, key=preference)
        selected.append(choice)
        accepted.remove(choice)

    return tuple(entry[0] for entry in selected), tuple(entry[1] for entry in selected)


def build_accuracy_band_starts(
    topology,
    anchor,
    calibration_score,
    verify_score,
    *,
    calibration_count,
    verify_count,
    particles,
    seed,
    accuracy_range=(.65, .70),
    calibration_accuracy_range=(.60, .75),
    max_trials=384,
    max_verifications=96,
    verified_starts=(),
    progress=None,
):
    """Screen v7 perturbations and verify a hard absolute accuracy window.

    Both callbacks return (number correct, mean loss) on a fixed example set.
    Return up to the requested number of distinct starts with aligned records,
    followed by diagnostics that cover accepted and rejected candidates.
    Verified starts are (mask, record) pairs from the same model, data and
    calibration protocol. They count toward the target without scoring again.
    """
    calibration_count, verify_count, particles = map(index, (calibration_count, verify_count, particles))
    max_trials, max_verifications = map(index, (max_trials, max_verifications))
    if min(calibration_count, verify_count, particles, max_trials, max_verifications) < 1:
        raise ValueError("example counts, particle count, and calibration limits must be positive")

    def bounds(interval, count):
        lo, hi = (Fraction(str(value)) for value in interval)
        if not 0 <= lo <= hi <= 1:
            raise ValueError("each accuracy window must be within [0, 1]")
        return lo, hi, ceil(lo * count), floor(hi * count)

    low, high, min_correct, max_correct = bounds(accuracy_range, verify_count)
    screen_low, screen_high, min_screen, max_screen = bounds(calibration_accuracy_range, calibration_count)
    target = float(max(low, high - Fraction(3, 200)))
    anchor_mask = tuple(sorted(index(edge) for edge in anchor))
    anchor_set = set(anchor_mask)
    if (
        not anchor_mask or not topology.min_edges <= len(anchor_mask) <= topology.max_edges
        or len(anchor_set) != len(anchor_mask) or anchor_mask[0] < 0 or anchor_mask[-1] >= topology.edge_count
        or topology.connected_count(anchor_mask) != len(anchor_mask)
    ):
        raise ValueError("the anchor must be a valid connected mask within the edge budget")

    def score(callback, mask, count):
        correct, loss = callback(mask)
        correct, loss = index(correct), float(loss)
        if not 0 <= correct <= count or not isfinite(loss):
            raise ValueError("the scorer returned an invalid correct count or mean loss")
        return correct, loss

    rng = np.random.default_rng(seed)
    counts = Counter()
    calibration_bins = Counter()
    verification_bins = Counter()
    screened_families = Counter()
    accepted_families = Counter()
    seen = {anchor_mask}
    weak_bases = {}
    pending = {}
    accepted = []
    accepted_missing = []
    verified_records = []
    residuals = []
    local_limit = max(1, topology.max_swap // 6)
    parent_proposals = Counter()
    parent_verifications = Counter()

    for saved_mask, saved_record in verified_starts:
        mask = tuple(sorted(index(edge) for edge in saved_mask))
        record = dict(saved_record)
        correct = index(record["verified_n_correct"])
        accuracy = correct / verify_count
        screen_accuracy = float(record["calibration_accuracy"])
        old_drop = float(record["accuracy_drop"])
        if (
            not mask or mask in seen or len(set(mask)) != len(mask)
            or mask[0] < 0 or mask[-1] >= topology.edge_count
            or not topology.min_edges <= len(mask) <= topology.max_edges
            or topology.connected_count(mask) != len(mask)
            or index(record["verified_n_examples"]) != verify_count
            or not min_correct <= correct <= max_correct
            or not isfinite(float(record["verified_mean_logit_loss"]))
            or not 0 <= screen_accuracy <= 1 or not isfinite(old_drop)
        ):
            raise ValueError("a saved start is invalid, duplicated, or outside the verified accuracy band")
        seen.add(mask)
        if len(accepted) < particles:
            record.update(
                verified_n_correct=correct, verified_n_examples=verify_count,
                verified_accuracy=accuracy, verification_status="accepted",
            )
            accepted.append((mask, record))
            accepted_missing.append(anchor_set.difference(mask))
            accepted_families[record["family"]] += 1
            weak_bases[mask] = accuracy
            residuals.append(accuracy - screen_accuracy)

    resumed = len(accepted)
    resume_parents = tuple(accepted)
    parent_order = rng.permutation(resumed).tolist() if resumed else []
    if resumed == particles:
        first_record = accepted[0][1]
        anchor_correct = round(calibration_count * (
            float(first_record["calibration_accuracy"]) + float(first_record["accuracy_drop"])
        ))
        anchor_loss = None
    else:
        anchor_correct, anchor_loss = score(calibration_score, anchor_mask, calibration_count)

    def vary_weak_start(parent, step):
        """Spend a small total edge-change budget, including every bridge."""
        base = set(parent)
        priorities = rng.standard_normal(topology.edge_count)
        modes = ["delete", "add"]
        if step >= 2:
            modes.append("exchange")
        mode = modes[rng.integers(len(modes))]
        if mode == "delete":
            limit = min(step, len(base) - topology.min_edges)
            return topology._remove_paths(base, set(), priorities, limit) if limit else base
        limit = step // 2 if mode == "exchange" else min(step, topology.max_edges - len(base))
        added = topology._add_paths(base, priorities, limit) if limit else set()
        if mode == "add":
            return base | added
        return topology._remove_paths(base, added, priorities, step - len(added))

    def local_variant():
        if not weak_bases:
            return None
        nearest = sorted(weak_bases, key=lambda mask: abs(weak_bases[mask] - target))[:8]
        original = nearest[rng.integers(len(nearest))]
        base = set(original)
        cutoff = 0.75 if weak_bases[original] > target else 0.30
        if rng.random() >= cutoff:
            reachable, upstream = topology._reachable(base)
            restorable = [
                edge for edge in sorted(anchor_set - base)
                if topology._ends[edge][0] in reachable and topology._ends[edge][1] in upstream
            ]
            room = min(local_limit, len(restorable), topology.max_edges - len(base))
            if room > 0:
                base.update(_sample(restorable, int(rng.integers(1, room + 1)), rng))
                return base
        room = min(local_limit, len(base) - topology.min_edges)
        if room > 0:
            base.difference_update(_sample(sorted(base), int(rng.integers(1, room + 1)), rng))
        return base

    propose = _reference_proposer(topology, anchor_mask, anchor_set, rng, local_variant)

    def report(phase, record):
        if progress is not None:
            progress({
                "phase": phase, "trial": counts["proposed"], "scored": counts["scored"],
                "screened": counts["screened"], "verified": len(verified_records),
                "accepted": len(accepted), "in_band": len(accepted), "calibration_count": calibration_count,
                "resumed": resumed, "newly_accepted": len(accepted) - resumed,
                "accuracy_drop": record["accuracy_drop"], "calibration_accuracy": record["calibration_accuracy"],
                "verified_accuracy": record.get("verified_accuracy"),
            })

    def verify_candidates(limit):
        limit = min(limit, max_verifications - len(verified_records), len(pending))
        for _ in range(limit):
            offset = median(residuals) if residuals else 0.0

            def preference(mask):
                record, missing = pending[mask]
                overlap = max((len(missing & prior) / len(missing | prior)
                               for prior in accepted_missing if missing or prior), default=0.0)
                distance = abs(record["calibration_accuracy"] + offset - target)
                parent = record.get("parent_index")
                imbalance = 0.002 * parent_verifications[parent] if parent is not None else 0.0
                return distance + 0.01 * overlap + imbalance, accepted_families[record["family"]]

            mask = min(pending, key=preference)
            record, missing = pending.pop(mask)
            correct, loss = score(verify_score, mask, verify_count)
            if "parent_index" in record:
                parent_verifications[record["parent_index"]] += 1
            accuracy = correct / verify_count
            weak_bases[mask] = accuracy
            residuals.append(accuracy - record["calibration_accuracy"])
            verification_bins[5 * (20 * correct // verify_count)] += 1
            status = "below" if correct < min_correct else "above" if correct > max_correct else "accepted"
            entry = {
                **record, "verified_n_correct": correct, "verified_n_examples": verify_count,
                "verified_accuracy": accuracy, "verified_mean_logit_loss": loss, "verification_status": status,
            }
            verified_records.append(entry)
            if status == "accepted":
                accepted.append((mask, entry))
                accepted_missing.append(missing)
                accepted_families[record["family"]] += 1
            report("verification", entry)
            if len(accepted) == particles:
                break

    possible = min_correct <= max_correct and min_screen <= max_screen
    if possible:
        # Rank a small window of screen results together to avoid spending full
        # verifications on the earliest masks at the edges of the broad window.
        window = 16
        for first in range(0, max_trials, window):
            if len(accepted) == particles or len(verified_records) == max_verifications:
                break
            screened_before = counts["screened"]
            for trial in range(first, min(first + window, max_trials)):
                counts["proposed"] += 1
                parent_id = None
                if resumed or (accepted and trial % 4 == 3):
                    parents = resume_parents if resumed else accepted
                    parent_id = parent_order[trial % resumed] if resumed else int(rng.integers(len(parents)))
                    parent, _ = parents[parent_id]
                    hops = parent_proposals[parent_id]
                    parent_proposals[parent_id] += 1
                    step = min(topology.max_swap, (1, 2, 4, 8)[hops % 4])
                    family = "weak_local_variant"
                    proposed = vary_weak_start(parent, step)
                else:
                    family, proposed = propose(trial)
                proposed = topology._connected(proposed)
                if parent_id is not None:
                    edge_changes = len(proposed.symmetric_difference(parent))
                    if edge_changes > step:
                        counts["invalid"] += 1
                        continue
                elif proposed and (family == "local_variant" or (family != "readout_single" and rng.random() < 0.5)):
                    cap = local_limit if family == "local_variant" else None
                    proposed |= _replacement_edges(topology, proposed, anchor_set, rng, max_additions=cap)
                if not proposed or not topology.min_edges <= len(proposed) <= topology.max_edges:
                    counts["invalid"] += 1
                    continue
                mask = tuple(sorted(proposed))
                if mask in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(mask)
                correct, loss = score(calibration_score, mask, calibration_count)
                counts["scored"] += 1
                calibration_bins[5 * (20 * correct // calibration_count)] += 1
                missing = anchor_set - proposed
                record = {
                    "k": len(mask), "n_correct": correct, "n_examples": calibration_count, "mean_logit_loss": loss,
                    "dropped_reference_edges": len(missing), "additions": len(proposed - anchor_set),
                    "accuracy_drop": (anchor_correct - correct) / calibration_count,
                    "calibration_accuracy": correct / calibration_count, "family": family,
                }
                if parent_id is not None:
                    record.update(parent_index=parent_id, edge_changes=edge_changes)
                if min_screen <= correct <= max_screen:
                    counts["screened"] += 1
                    screened_families[family] += 1
                    weak_bases[mask] = record["calibration_accuracy"]
                    pending[mask] = record, missing
                report("calibration", record)
            new_screened = counts["screened"] - screened_before
            verify_candidates(min(6, (new_screened + 1) // 2))
        if len(accepted) < particles:
            verify_candidates(len(pending))

    stop_reason = "target_reached" if len(accepted) == particles else "verification_budget" if (
        len(verified_records) == max_verifications
    ) else "trial_budget" if possible else "no_representable_score"
    diagnostics = {
        "requested_particles": particles, "accepted": len(accepted), "stop_reason": stop_reason,
        "resumed": resumed, "newly_accepted": len(accepted) - resumed,
        "max_trials": max_trials, "max_verifications": max_verifications,
        "proposals": counts["proposed"], "scored": counts["scored"], "screened": counts["screened"],
        "verified": len(verified_records), "duplicate": counts["duplicate"], "invalid": counts["invalid"],
        "screen_rejected": counts["scored"] - counts["screened"], "screen_unverified": len(pending),
        "verified_below": sum(row["verification_status"] == "below" for row in verified_records),
        "verified_above": sum(row["verification_status"] == "above" for row in verified_records),
        "calibration_count": calibration_count, "verify_count": verify_count,
        "calibration_accuracy_range": [float(screen_low), float(screen_high)],
        "accuracy_range": [float(low), float(high)],
        "calibration_correct_bounds": [min_screen, max_screen], "verified_correct_bounds": [min_correct, max_correct],
        "anchor_calibration_accuracy": anchor_correct / calibration_count, "anchor_calibration_loss": anchor_loss,
        "calibration_accuracy_bins_percent": dict(sorted(calibration_bins.items())),
        "verification_accuracy_bins_percent": dict(sorted(verification_bins.items())),
        "screened_families": dict(screened_families), "accepted_families": dict(accepted_families),
        "weak_parent_proposals": dict(sorted(parent_proposals.items())),
        "weak_parent_verifications": dict(sorted(parent_verifications.items())),
        "verified_candidates": verified_records,
    }
    return tuple(mask for mask, _ in accepted), tuple(record for _, record in accepted), diagnostics
