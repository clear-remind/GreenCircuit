"""Fixed-cardinality and connected edge-mask search for deterministic scorers."""

from bisect import bisect_left
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np


@dataclass(frozen=True)
class Candidate:
    edge_indices: tuple[int, ...]
    score: int
    first_round: int
    particle_index: int


@dataclass(frozen=True)
class RoundSummary:
    """Cumulative counts at the end of a round, with initialization at round 0."""

    round_index: int
    best_score: int
    proposals: int
    unique_evaluations: int
    cache_hits: int


@dataclass(frozen=True)
class SearchResult:
    method: str
    seed: int
    num_edges: int
    k: int
    swap_count: int
    archive: tuple[Candidate, ...]
    history: tuple[RoundSummary, ...]


def run_search(
    initial_masks: Iterable[Iterable[int]],
    scorer: Callable[[tuple[int, ...]], int],
    *,
    num_edges: int,
    rounds: int,
    seed: int,
    method: str = "pso",
    progress: Callable[[RoundSummary], None] | None = None,
) -> SearchResult:
    """Score the initial pool, then propose one fixed-size swap per particle each round.

    The scorer receives sorted open-edge indices and returns the number of
    correct answers on a fixed dataset. Each unique mask is scored once per run.
    """
    num_edges = index(num_edges)
    rounds = index(rounds)
    seed = index(seed)
    if num_edges < 2 or rounds < 0:
        raise ValueError("num_edges must be at least 2 and rounds must be nonnegative")
    if method not in {"pso", "random"}:
        raise ValueError("method must be 'pso' or 'random'")

    initial = [tuple(sorted(index(edge) for edge in mask)) for mask in initial_masks]
    if not initial or not 0 < len(initial[0]) < num_edges:
        raise ValueError("provide at least one initial mask with 0 < K < num_edges")
    k = len(initial[0])
    for mask in initial:
        if len(mask) != k or len(set(mask)) != k or mask[0] < 0 or mask[-1] >= num_edges:
            raise ValueError("each initial mask must have exactly K distinct valid edge indices")

    rng = np.random.default_rng(seed)
    swap_count = min(24, (k + 19) // 20, k, num_edges - k)
    positions = np.zeros((len(initial), num_edges), dtype=np.float32)
    for particle, mask in enumerate(initial):
        positions[particle, list(mask)] = 1

    velocities = np.zeros_like(positions)
    personal_best = positions.copy()
    personal_scores = [-1] * len(initial)
    global_best = positions[0].copy()
    global_score = -1
    cache: dict[tuple[int, ...], Candidate] = {}
    history = []

    for round_index in range(rounds + 1):
        if round_index > 0:
            if method == "pso":
                personal_pull = rng.random(positions.shape, dtype=np.float32)
                global_pull = rng.random(positions.shape, dtype=np.float32)
                velocities = np.clip(
                    0.65 * velocities
                    + 1.4 * personal_pull * (personal_best - positions)
                    + 1.4 * global_pull * (global_best - positions),
                    -4,
                    4,
                )
                priorities = velocities + rng.normal(0, 0.1, size=positions.shape)
            else:
                # Random local search proposes each move from its historical best.
                positions = personal_best.copy()

            # All positions are proposed from the previous round's best records.
            for particle, position in enumerate(positions):
                active = np.flatnonzero(position)
                inactive = np.flatnonzero(position == 0)
                if method == "pso":
                    score = priorities[particle]
                    remove = active[np.argpartition(score[active], swap_count - 1)[:swap_count]]
                    add = inactive[np.argpartition(-score[inactive], swap_count - 1)[:swap_count]]
                else:
                    remove = rng.choice(active, size=swap_count, replace=False)
                    add = rng.choice(inactive, size=swap_count, replace=False)
                position[remove] = 0
                position[add] = 1

        for particle, position in enumerate(positions):
            mask = tuple(np.flatnonzero(position).tolist())
            candidate = cache.get(mask)
            if candidate is None:
                score = index(scorer(mask))
                if score < 0:
                    raise ValueError("scorer must return a nonnegative integer correct count")
                candidate = Candidate(mask, score, round_index, particle)
                cache[mask] = candidate
            if candidate.score > personal_scores[particle]:
                personal_scores[particle] = candidate.score
                personal_best[particle] = position
            if candidate.score > global_score:
                global_best = position.copy()
                global_score = candidate.score

        proposals = len(initial) * (round_index + 1)
        stats = RoundSummary(round_index, global_score, proposals, len(cache), proposals - len(cache))
        history.append(stats)
        if progress is not None:
            progress(stats)

    archive = tuple(sorted(cache.values(), key=lambda candidate: -candidate.score))
    return SearchResult(method, seed, num_edges, k, swap_count, archive, tuple(history))


@dataclass(frozen=True)
class ConnectedCandidate:
    edge_indices: tuple[int, ...]
    score: int
    logit_loss: float
    round_index: int
    full_score: int
    batch_size: int
    meets_tolerance: bool


@dataclass(frozen=True)
class ConnectedRoundSummary:
    round_index: int
    full_score: int
    full_logit_loss: float
    batch_size: int
    best_score: int
    best_logit_loss: float
    best_edge_count: int
    best_meets_tolerance: bool
    proposals: int
    score_requests: int
    unique_evaluations: int
    cache_hits: int
    full_evaluations: int


@dataclass(frozen=True)
class ConnectedSearchResult:
    method: str
    seed: int
    num_edges: int
    round_champions: tuple[ConnectedCandidate, ...]
    fixed_batch_top: tuple[ConnectedCandidate, ...]
    history: tuple[ConnectedRoundSummary, ...]
    size_representatives: tuple[ConnectedCandidate, ...] = ()
    round_proposals: tuple[tuple[tuple[int, ...], ...], ...] = ()


def connected_fitness_key(
    score: int,
    edge_count: int,
    full_score: int,
    batch_size: int,
    *,
    max_drop_pp: int = 2,
) -> tuple[int, int, int]:
    """Rank candidates whose scores were measured on the same batch."""
    if (full_score - score) * 100 <= max_drop_pp * batch_size:
        return (1, -edge_count, score)
    return (0, score, -edge_count)


def run_connected_search(
    initial_masks: Iterable[Iterable[int]],
    scorer: Callable[[tuple[int, ...] | None, int], tuple[int, float]],
    proposer: Callable[[tuple[int, ...], np.ndarray, np.random.Generator], Iterable[int]],
    *,
    num_edges: int,
    batch_size: int | Callable[[int], int],
    rounds: int,
    seed: int,
    method: str = "pso",
    max_drop_pp: int = 2,
    resample_batches: bool = True,
    edge_count_bins: Iterable[int] = (),
    record_proposals: bool = False,
    progress: Callable[[ConnectedRoundSummary], None] | None = None,
) -> ConnectedSearchResult:
    """Search variable-size masks through a caller-supplied topology operator.

    The scorer returns the two-choice correct count and mean two-choice
    cross-entropy. Only cross-entropy guides historical-best updates.
    scorer(None, round_index) evaluates the full model for batch diagnostics.
    A fixed batch must use the same examples in all rounds.
    If edge_count_bins is set, save the lowest-loss candidate per size bin
    in each round for later reranking. This does not affect particle updates.
    If record_proposals is set, record initial masks and later proposals in
    particle order, excluding historical-best reevaluations.
    """
    num_edges = index(num_edges)
    rounds = index(rounds)
    seed = index(seed)
    max_drop_pp = index(max_drop_pp)
    if num_edges < 1 or rounds < 0 or not 0 <= max_drop_pp <= 100:
        raise ValueError("invalid search dimensions, round count, or accuracy tolerance")
    if method not in {"pso", "random"}:
        raise ValueError("method must be 'pso' or 'random'")
    bins = tuple(index(bound) for bound in edge_count_bins)
    if bins and (bins[0] < 1 or tuple(sorted(set(bins))) != bins):
        raise ValueError("edge_count_bins must contain increasing positive upper limits")

    def normalize(mask):
        edges = tuple(sorted(index(edge) for edge in mask))
        if not edges or edges[0] < 0 or edges[-1] >= num_edges or len(set(edges)) != len(edges):
            raise ValueError("each mask must have distinct valid edge indices and at least one edge")
        return edges

    def binary_positions(masks):
        positions = np.zeros((len(masks), num_edges), dtype=np.float32)
        for position, mask in zip(positions, masks):
            position[list(mask)] = 1
        return positions

    def check_score(score, count):
        n_correct, logit_loss = score
        correct = index(n_correct)
        logit_loss = float(logit_loss)
        if not 0 <= correct <= count:
            raise ValueError("correct count must be between 0 and batch_size")
        if not isfinite(logit_loss) or logit_loss < 0:
            raise ValueError("logit loss must be finite and nonnegative")
        return correct, logit_loss

    current = [normalize(mask) for mask in initial_masks]
    if not current:
        raise ValueError("provide at least one initial mask")
    personal_best = current.copy()
    leader = current[0]
    rng = np.random.default_rng(seed)
    velocities = np.zeros((len(current), num_edges), dtype=np.float32)
    batch_scores: dict[tuple[int, ...], tuple[int, float]] = {}
    first_round: dict[tuple[int, ...], int] = {}
    score_requests = unique_evaluations = full_evaluations = 0
    champions = []
    size_representatives = []
    round_proposals = []
    history = []

    def evaluate(mask, round_index, count):
        nonlocal score_requests, unique_evaluations
        score_requests += 1
        if mask not in batch_scores:
            batch_scores[mask] = check_score(scorer(mask, round_index), count)
            if not resample_batches:
                first_round[mask] = round_index
            unique_evaluations += 1

    for round_index in range(rounds + 1):
        count = index(batch_size(round_index) if callable(batch_size) else batch_size)
        if count < 1:
            raise ValueError("batch_size must be positive")
        if not resample_batches and history and count != history[0].batch_size:
            raise ValueError("fixed-batch search requires the same batch size in every round")
        if round_index == 0 or resample_batches:
            batch_scores.clear()
            full_score, full_logit_loss = check_score(scorer(None, round_index), count)
            full_evaluations += 1

        def rank(mask):
            return -batch_scores[mask][1]

        if round_index == 0:
            for mask in current:
                evaluate(mask, round_index, count)
        else:
            if method == "pso":
                positions = binary_positions(current)
                best_positions = binary_positions(personal_best)
                leader_position = binary_positions([leader])[0]
                personal_pull = rng.random(positions.shape, dtype=np.float32)
                global_pull = rng.random(positions.shape, dtype=np.float32)
                velocities = np.clip(
                    0.65 * velocities
                    + 1.4 * personal_pull * (best_positions - positions)
                    + 1.4 * global_pull * (leader_position - positions),
                    -4,
                    4,
                )
                priorities = velocities + 0.1 * rng.standard_normal(positions.shape, dtype=np.float32)
            else:
                priorities = rng.standard_normal(velocities.shape, dtype=np.float32)

            current = [
                normalize(proposer(mask, priority, np.random.default_rng([seed, round_index, particle])))
                for particle, (mask, priority) in enumerate(zip(current, priorities))
            ]
            for mask in personal_best:
                evaluate(mask, round_index, count)
            for mask in current:
                evaluate(mask, round_index, count)
            if leader not in batch_scores:
                evaluate(leader, round_index, count)
            personal_best = [
                new if rank(new) > rank(old) else old
                for old, new in zip(personal_best, current)
            ]

        if record_proposals:
            round_proposals.append(tuple(current))

        # The previous leader is considered first, so ties keep the incumbent.
        leader = max([leader, *personal_best], key=rank)
        best_score, best_logit_loss = batch_scores[leader]
        meets_tolerance = (full_score - best_score) * 100 <= max_drop_pp * count
        champions.append(
            ConnectedCandidate(leader, best_score, best_logit_loss, round_index, full_score, count, meets_tolerance)
        )
        if bins:
            best_by_bin = {}
            for mask in batch_scores:
                bucket = bisect_left(bins, len(mask))
                if bucket == len(bins):
                    raise ValueError("edge_count_bins do not cover an evaluated mask")
                incumbent = best_by_bin.get(bucket)
                if incumbent is None or rank(mask) > rank(incumbent):
                    best_by_bin[bucket] = mask
            for mask in best_by_bin.values():
                score, logit_loss = batch_scores[mask]
                meets_tolerance = (full_score - score) * 100 <= max_drop_pp * count
                size_representatives.append(
                    ConnectedCandidate(mask, score, logit_loss, round_index, full_score, count, meets_tolerance)
                )
        stats = ConnectedRoundSummary(
            round_index=round_index,
            full_score=full_score,
            full_logit_loss=full_logit_loss,
            batch_size=count,
            best_score=best_score,
            best_logit_loss=best_logit_loss,
            best_edge_count=len(leader),
            best_meets_tolerance=meets_tolerance,
            proposals=len(current) * (round_index + 1),
            score_requests=score_requests,
            unique_evaluations=unique_evaluations,
            cache_hits=score_requests - unique_evaluations,
            full_evaluations=full_evaluations,
        )
        history.append(stats)
        if progress is not None:
            progress(stats)

    fixed_top = []
    if not resample_batches:
        for mask in sorted(batch_scores, key=rank, reverse=True)[:3]:
            score, logit_loss = batch_scores[mask]
            meets_tolerance = (full_score - score) * 100 <= max_drop_pp * count
            fixed_top.append(
                ConnectedCandidate(mask, score, logit_loss, first_round[mask], full_score, count, meets_tolerance)
            )
    return ConnectedSearchResult(
        method, seed, num_edges, tuple(champions), tuple(fixed_top), tuple(history), tuple(size_representatives),
        round_proposals=tuple(round_proposals),
    )
