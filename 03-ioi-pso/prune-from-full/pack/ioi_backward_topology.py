"""Grouped connected shrink and exchange proposals on the full GPT-2 DAG."""

from collections import defaultdict
from operator import index

import numpy as np

from ioi_topology import ConnectedTopology


class BackwardTopology:
    def __init__(self, edge_keys):
        keys = tuple(edge_keys)
        self._graph = ConnectedTopology(keys, min_edges=1, max_edges=len(keys))
        self.edge_keys = self._graph.edge_keys
        self.edge_count = self._graph.edge_count
        coarse = defaultdict(list)
        medium = defaultdict(list)
        for edge, (destination, source) in enumerate(self.edge_keys):
            layer, node, kind = destination
            if kind == "output":
                # Breaking multiple independent readout paths is a large move.
                coarse[("readout", edge)].append(edge)
                medium[("readout", edge)].append(edge)
                continue
            receiver = (layer, node, "qkv" if kind in ("attn_q", "attn_k", "attn_v") else kind)
            coarse[(receiver, source[0])].append(edge)
            medium[(receiver, source)].append(edge)
        self._groups = {
            "coarse": tuple(tuple(group) for group in coarse.values()),
            "medium": tuple(tuple(group) for group in medium.values()),
            "fine": tuple((edge,) for edge in range(self.edge_count)),
        }

    def groups_for(self, granularity):
        """Return a partition of global edge IDs at the given granularity."""
        return self._groups[granularity]

    def connected_mask(self, mask):
        """Retain only gates on paths from the embedding to model output."""
        selected = {index(edge) for edge in mask}
        if selected and (min(selected) < 0 or max(selected) >= self.edge_count):
            raise ValueError("Mask contains an invalid candidate edge ID.")
        return tuple(sorted(self._graph._connected(selected)))

    def _close_groups(self, active, groups, order, target, cap):
        """Close groups in priority order, including edges stranded by each cut."""
        if target < 1:
            return active
        cuts = []
        removed = set()
        for group_id in order:
            cut = active.intersection(groups[group_id])
            if cut:
                removed.update(cut)
                cuts.append(cut)
                if len(removed) >= target:
                    break
        if not cuts:
            return active
        current = self._graph._connected(active - removed)
        if len(active) - len(current) <= cap:
            return current

        # The cut can strand other gates. Find a feasible prefix with only
        # logarithmically many traversals before trying individual groups.
        left, right = 0, len(cuts)
        current = active
        while left + 1 < right:
            mid = (left + right) // 2
            removed = set().union(*cuts[:mid])
            candidate = self._graph._connected(active - removed)
            if len(active) - len(candidate) <= cap:
                left, current = mid, candidate
            else:
                right = mid

        attempts = 0
        for group_id in order:
            if len(active) - len(current) >= target:
                break
            cut = current.intersection(groups[group_id])
            if not cut or len(active) - len(current) + len(cut) > cap:
                continue
            candidate = self._graph._connected(current - cut)
            if len(active) - len(candidate) <= cap:
                current = candidate
            attempts += 1
            if attempts >= 64:
                break
        return current

    def _restore_groups(self, active, groups, order, priorities, budget):
        """Reopen positively scored groups with the minimum new-gate bridges."""
        graph = self._graph
        prefix = graph._shortest_tree(graph._source, graph._order, graph._out, active)
        suffix = graph._shortest_tree(graph._sink, reversed(graph._order), graph._in, active)
        restored = 0
        current = active.copy()
        for group_id in reversed(order):
            if priorities[group_id] <= 0 or restored == budget:
                break
            wanted = set(groups[group_id]) - current
            if not wanted or restored + len(wanted) > budget:
                continue
            opened = wanted.copy()
            for edge in sorted(wanted):
                src, dst = graph._ends[edge]
                first = graph._path_edges(graph._source, src, prefix[1])
                last = graph._path_edges(graph._sink, dst, suffix[1])
                if first is None or last is None:
                    break
                opened.update((first | last) - current)
                if restored + len(opened) > budget:
                    break
            else:
                current.update(opened)
                restored += len(opened)
                graph._update_shortest_tree(prefix, graph._out, current, opened)
                graph._update_shortest_tree(suffix, graph._in, current, opened, reverse=True)
        return current

    def propose(self, mask, priorities, rng, *, groups, reduction, allow_restore=True):
        """Propose a connected net shrink, or keep the mask if no cut fits.

        `priorities` is indexed by group. Low scores close first and positive
        scores reopen first. The nominal net reduction can undershoot by a
        quarter or exceed the target by at most one group minus one gate.
        """
        original = tuple(sorted({index(edge) for edge in mask}))
        if original and (original[0] < 0 or original[-1] >= self.edge_count):
            raise ValueError("Mask contains an invalid candidate edge ID.")
        priorities = np.asarray(priorities, dtype=float)
        if priorities.shape != (len(groups),) or not np.isfinite(priorities).all():
            raise ValueError("Expected one finite priority per group.")
        reduction = index(reduction)
        if reduction < 1:
            raise ValueError("A shrink move needs a positive nominal reduction.")
        if len(original) <= 1:
            return original

        lower = max(1, reduction - reduction // 4)
        largest_group = max(map(len, groups))
        upper = min(len(original) - 1, reduction + largest_group - 1)
        if lower > upper:
            return original
        active = set(original)
        order = np.lexsort((rng.random(len(groups)), priorities)).tolist()
        allowance = reduction // 4 if allow_restore else 0
        gross_cap = min(len(original) - 1, upper + allowance)
        candidate = self._close_groups(active, groups, order, min(reduction + allowance, gross_cap), gross_cap)
        removed = len(active) - len(candidate)
        budget = min(allowance, removed - lower)
        if budget > 0:
            candidate = self._restore_groups(candidate, groups, order, priorities, budget)
        if len(active) - len(candidate) > upper:
            candidate = self._close_groups(active, groups, order, min(reduction, upper), upper)
        if lower <= len(active) - len(candidate) <= upper:
            return tuple(sorted(candidate))
        return original
