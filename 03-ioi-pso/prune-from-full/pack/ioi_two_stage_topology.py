"""Small connected edit proposals for the two-stage whole-graph search."""

from operator import index

import numpy as np

from ioi_backward_topology import BackwardTopology


class TwoStageTopology(BackwardTopology):
    def _add_local(self, active, ordered, budget):
        """Open prioritized gates with shortest bridges charged to the budget."""
        graph = self._graph
        current = active.copy()
        prefix = graph._shortest_tree(graph._source, graph._order, graph._out, current)
        suffix = graph._shortest_tree(graph._sink, reversed(graph._order), graph._in, current)
        for edge in ordered:
            if edge in current:
                continue
            remaining = budget - (len(current) - len(active))
            if remaining == 0:
                break
            src, dst = graph._ends[edge]
            if prefix[0][src] + 1 + suffix[0][dst] > remaining:
                continue
            first = graph._path_edges(graph._source, src, prefix[1])
            last = graph._path_edges(graph._sink, dst, suffix[1])
            opened = (first | {edge} | last) - current
            current.update(opened)
            graph._update_shortest_tree(prefix, graph._out, current, opened)
            graph._update_shortest_tree(suffix, graph._in, current, opened, reverse=True)
        return current

    def _delete_local(self, active, ordered, budget, preserve):
        """Cut ranked gates and charge any gates stranded by the cut."""
        graph = self._graph
        options = [edge for edge in ordered if edge in active and edge not in preserve]
        cap = min(budget, len(options), len(active) - 1)
        if cap < 1:
            return active

        left, right = 0, cap + 1
        current = active
        while left + 1 < right:
            m = (left + right) // 2
            candidate = graph._connected(active.difference(options[:m]))
            if candidate and len(active) - len(candidate) <= budget and preserve <= candidate:
                left, current = m, candidate
            else:
                right = m
        if left:
            return current

        # The first proposed cut may be expensive even if later cuts are cheap.
        for edge in options[1:]:
            candidate = graph._connected(active - {edge})
            if candidate and len(active) - len(candidate) <= budget and preserve <= candidate:
                return candidate
        return active

    def propose_local(self, mask, priorities, rng, *, max_changes=100, preferred_edges=()):
        """Propose an add, delete, or mixed move, charging all changed gates.

        All masks use global edge IDs. Positive scores favor opening. The limit
        is on the symmetric difference, including bridges and pruned strands.
        """
        active = {index(edge) for edge in mask}
        preferred = {index(edge) for edge in preferred_edges}
        if not active or min(active | preferred) < 0 or max(active | preferred) >= self.edge_count:
            raise ValueError("A local move needs a nonempty mask and valid global edge IDs.")
        if self._graph._connected(active) != active:
            raise ValueError("The starting mask has a gate outside an embedding-to-output path.")
        max_changes = index(max_changes)
        if max_changes < 1:
            raise ValueError("The local change limit must be positive.")
        scores = np.asarray(priorities, dtype=float)
        if scores.shape != (self.edge_count,) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite priority per global edge.")
        if preferred:
            scores = scores / max(1.0, float(np.max(np.abs(scores))))
            scores[list(preferred)] += 0.25
        low_first = np.lexsort((rng.random(self.edge_count), scores)).tolist()
        high_first = low_first[::-1]
        budget = int(rng.integers(1, min(max_changes, self.edge_count) + 1))
        move = int(rng.integers(3))

        if move == 0:
            candidate = self._add_local(active, high_first, budget)
        elif move == 1:
            candidate = self._delete_local(active, low_first, budget, set())
        elif budget > 1:
            add_budget = int(rng.integers(1, budget))
            enlarged = self._add_local(active, high_first, add_budget)
            added = enlarged - active
            candidate = (self._delete_local(enlarged, low_first, budget - len(added), added)
                         if added else active)
            if not active - candidate:
                candidate = active
        else:
            candidate = active

        # Exhaust a full-budget pure move before yielding unchanged. A feasible
        # mixed move necessarily also has a feasible pure addition.
        if candidate == active:
            candidate = self._add_local(active, high_first, max_changes)
        if candidate == active:
            candidate = self._delete_local(active, low_first, max_changes, set())
        return tuple(sorted(candidate))
