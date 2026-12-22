"""Calibrate diverse connected recovery starts against an IOI reference mask."""

from collections import defaultdict
from math import isfinite
from operator import index

import numpy as np


def _sample(values, count, rng):
    return set(rng.choice(values, size=count, replace=False).tolist())


def _replacement_edges(topology, mask, anchor, rng):
    """Add a few non-reference gates whose endpoints already lie on live paths."""
    reachable, upstream = topology._reachable(mask)
    candidates = [
        edge for edge, (src, dst) in enumerate(topology._ends)
        if edge not in anchor and edge not in mask and src in reachable and dst in upstream
    ]
    room = min(len(candidates), topology.max_edges - len(mask), topology.max_swap,
               len(anchor - mask))
    if room <= 0:
        return set()
    return _sample(candidates, int(rng.integers(1, room + 1)), rng)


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
    readout = [edge for edge in anchor_mask if topology.edge_keys[edge][0][2] == "output"]
    internal = [edge for edge in anchor_mask if topology.edge_keys[edge][0][2] != "output"]
    heads = defaultdict(set)
    for edge in anchor_mask:
        for layer, head, kind in topology.edge_keys[edge]:
            if kind in ("attn_q", "attn_k", "attn_v", "attn_o"):
                heads[(layer, head)].add(edge)
    head_groups = list(heads.values())
    direct_heads = [
        i for i, group in enumerate(head_groups) if group.intersection(readout)
    ]
    single_cuts = rng.permutation(readout).tolist()
    accepted = []
    seen = {anchor_mask}
    observed_drops = []
    num_bands = min(3, particles)
    boundaries = np.linspace(low, high, num_bands + 1)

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
        if family == 3 and accepted:
            base = set(accepted[rng.integers(len(accepted))][0])
            if rng.random() < 0.5 and len(base) > topology.min_edges:
                cut = _sample(sorted(base), min(len(base) - 1, int(rng.integers(1, topology.max_swap + 1))), rng)
                base.difference_update(cut)
            return "local_variant", base

        source = internal or list(anchor_mask)
        count = max(1, round(len(source) * rng.uniform(0.05, 0.25)))
        return "internal_edges", anchor_set - _sample(source, count, rng)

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
