"""Connected edge-mask initialization and proposals for the OASR GPT-2 graph."""

from graphlib import TopologicalSorter
from operator import index

import numpy as np


class ConnectedTopology:
    """Count stored gates on complete embedding-to-readout paths.

    Edge keys use OASR's (destination, source) order. The internal links from
    Q/K/V to a head's output have no gates and stay available for path checks.
    """

    def __init__(self, edge_keys, min_edges=1600, max_edges=2000, max_swap=24):
        self.edge_keys = tuple((tuple(dst), tuple(src)) for dst, src in edge_keys)
        self.edge_count = len(self.edge_keys)
        if not 0 < min_edges <= max_edges <= self.edge_count or max_swap < 1:
            raise ValueError("Invalid connected edge budget or move limit.")
        self.min_edges = min_edges
        self.max_edges = max_edges
        self.max_swap = max_swap
        self._edge_indices = {key: index for index, key in enumerate(self.edge_keys)}
        if len(self._edge_indices) != self.edge_count:
            raise ValueError("Duplicate OASR edge keys.")

        nodes = {node: None for edge in self.edge_keys for node in edge}
        embed, = (node for node in nodes if node[2] == "emb")
        output, = (node for node in nodes if node[2] == "output")
        self._embed = embed
        self._output = output
        self._heads_by_layer = {}
        self._mlps = []
        for node in nodes:
            if node[2] == "attn_o":
                self._heads_by_layer.setdefault(node[0], []).append(node)
            elif node[2] == "mlp":
                self._mlps.append(node)

        index = {node: i for i, node in enumerate(nodes)}
        self._source = index[embed]
        self._sink = index[output]
        self._ends = tuple((index[src], index[dst]) for dst, src in self.edge_keys)
        fixed = [
            (index[(layer, head, kind)], index[(layer, head, "attn_o")])
            for layer, head, head_kind in nodes
            if head_kind == "attn_o"
            for kind in ("attn_q", "attn_k", "attn_v")
            if (layer, head, kind) in index
        ]
        self._fixed_out = [[] for _ in nodes]
        self._fixed_in = [[] for _ in nodes]
        self._out = [[] for _ in nodes]
        self._in = [[] for _ in nodes]
        for edge, (src, dst) in enumerate(self._ends):
            self._out[src].append((dst, edge))
            self._in[dst].append((src, edge))
        for src, dst in fixed:
            self._fixed_out[src].append(dst)
            self._fixed_in[dst].append(src)
            self._out[src].append((dst, -1))
            self._in[dst].append((src, -1))
        self._order = tuple(TopologicalSorter({
            node: [parent for parent, _ in incoming]
            for node, incoming in enumerate(self._in)
        }).static_order())

    @staticmethod
    def _walk(root, adjacent):
        seen = {root}
        queue = [root]
        while queue:
            node = queue.pop()
            for neighbor in adjacent[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        return seen

    def _reachable(self, mask):
        outgoing = [links.copy() for links in self._fixed_out]
        incoming = [links.copy() for links in self._fixed_in]
        for edge in mask:
            src, dst = self._ends[edge]
            outgoing[src].append(dst)
            incoming[dst].append(src)
        return self._walk(self._source, outgoing), self._walk(self._sink, incoming)

    def _connected(self, mask):
        reachable, upstream = self._reachable(mask)
        return {edge for edge in mask
                if self._ends[edge][0] in reachable and self._ends[edge][1] in upstream}

    def connected_count(self, mask):
        """Return the number of selected gates on some complete path."""
        return len(self._connected(set(mask)))

    def initial_masks(self, sizes, seed):
        """Build one randomized connected GPT-2 scaffold per requested size."""
        rng = np.random.default_rng(seed)
        masks = []
        for size in sizes:
            if not self.min_edges <= size <= self.max_edges:
                raise ValueError(f"Initial edge count {size} is outside the search budget.")
            mask = set()
            for heads in self._heads_by_layer.values():
                for chosen in rng.choice(len(heads), size=min(4, len(heads)), replace=False):
                    layer, head, _ = node = heads[chosen]
                    mask.add(self._edge_indices[(self._output, node)])
                    for kind in ("attn_q", "attn_k", "attn_v"):
                        mask.add(self._edge_indices[((layer, head, kind), self._embed)])
            for mlp in self._mlps:
                mask.add(self._edge_indices[(mlp, self._embed)])
                mask.add(self._edge_indices[(self._output, mlp)])
            if len(mask) > size:
                raise ValueError(f"Initial edge count {size} cannot hold the {len(mask)}-edge scaffold.")
            reachable, upstream = self._reachable(mask)
            candidates = [edge for edge, (src, dst) in enumerate(self._ends)
                          if edge not in mask and src in reachable and dst in upstream]
            if len(candidates) < size - len(mask):
                raise ValueError(f"The scaffold cannot supply {size} connected edges.")
            mask.update(rng.choice(candidates, size=size - len(mask), replace=False).tolist())
            masks.append(tuple(sorted(mask)))
        return masks

    @staticmethod
    def _rank(indices, priorities, limit):
        # The priority slice plus edge order gives reproducible tie handling.
        values = priorities[indices]
        order = np.lexsort((indices, values))
        return indices[order[:limit]].tolist()

    def _shortest_tree(self, root, order, adjacent, mask):
        """Find shortest routes charging one for each newly opened gate."""
        infinity = self.edge_count + 1
        distances = [infinity] * len(self._out)
        links = [None] * len(self._out)
        distances[root] = 0
        for node in order:
            distance = distances[node]
            if distance == infinity:
                continue
            for neighbor, edge in adjacent[node]:
                cost = distance + (edge >= 0 and edge not in mask)
                if cost < distances[neighbor]:
                    distances[neighbor] = cost
                    links[neighbor] = (node, edge)
        return distances, links

    def _shortest_links(self, root, order, adjacent, mask):
        return self._shortest_tree(root, order, adjacent, mask)[1]

    def _update_shortest_tree(self, tree, adjacent, mask, opened, reverse=False):
        """Propagate only the distance decreases caused by newly free gates."""
        distances, links = tree
        pending = set()
        queue = []

        def relax(src, dst, edge, cost):
            if cost < distances[dst]:
                distances[dst] = cost
                links[dst] = (src, edge)
                if dst not in pending:
                    pending.add(dst)
                    queue.append(dst)

        for edge in sorted(opened):
            src, dst = self._ends[edge]
            if reverse:
                src, dst = dst, src
            relax(src, dst, edge, distances[src])
        while queue:
            src = queue.pop()
            pending.remove(src)
            distance = distances[src]
            for dst, edge in adjacent[src]:
                cost = distance + (edge >= 0 and edge not in mask)
                relax(src, dst, edge, cost)

    @staticmethod
    def _path_edges(root, node, links):
        path = set()
        while node != root:
            link = links[node]
            if link is None:
                return None
            node, edge = link
            if edge >= 0:
                path.add(edge)
        return path

    def ranked_connected_mask(self, priority, size):
        """Pack high-priority gates and their cheapest bridges into an exact budget.

        The size may exceed the PSO move interval when building a candidate
        pool. Every edge used by a bridge comes from this topology's edge keys.
        """
        size = index(size)
        if not 0 < size <= self.edge_count:
            raise ValueError("The connected mask size must fit the candidate edge pool.")
        priority = np.asarray(priority, dtype=float)
        if priority.shape != (self.edge_count,) or not np.isfinite(priority).all():
            raise ValueError("Expected one finite priority per candidate edge.")

        mask = set()
        prefix = self._shortest_tree(self._source, self._order, self._out, mask)
        suffix = self._shortest_tree(self._sink, reversed(self._order), self._in, mask)
        ranked = self._rank(np.arange(self.edge_count), -priority, self.edge_count)
        for edge in ranked:
            if edge in mask:
                continue
            src, dst = self._ends[edge]
            if prefix[0][src] + 1 + suffix[0][dst] > size - len(mask):
                continue
            first = self._path_edges(self._source, src, prefix[1])
            last = self._path_edges(self._sink, dst, suffix[1])
            opened = (first | {edge} | last) - mask
            mask.update(opened)
            if len(mask) == size:
                return tuple(sorted(mask))
            self._update_shortest_tree(prefix, self._out, mask, opened)
            self._update_shortest_tree(suffix, self._in, mask, opened, reverse=True)
        raise ValueError(f"The candidate pool could fill only {len(mask)} of {size} connected edges.")

    def path_initial_masks(self, sizes, seed):
        """Build independently randomized connected masks inside this pool."""
        rng = np.random.default_rng(seed)
        masks = []
        for size in sizes:
            if not self.min_edges <= size <= self.max_edges:
                raise ValueError(f"Initial edge count {size} is outside the search budget.")
            masks.append(self.ranked_connected_mask(rng.random(self.edge_count), size))
        return masks

    @staticmethod
    def _sample_bridge(node, distances, parents, mask, rng):
        """Sample an exact minimum-cost bridge, stopping at existing connectivity."""
        bridge = set()
        while distances[node]:
            choices = [
                (parent, edge) for parent, edge in parents[node]
                if distances[parent] + (edge >= 0 and edge not in mask) == distances[node]
            ]
            node, edge = choices[rng.integers(len(choices))]
            if edge >= 0 and edge not in mask:
                bridge.add(edge)
        return bridge

    def _complete_core(self, core, rng):
        mask = set(core)
        prefix = self._shortest_tree(self._source, self._order, self._out, mask)
        suffix = self._shortest_tree(self._sink, reversed(self._order), self._in, mask)
        for edge in rng.permutation(core).tolist():
            src, dst = self._ends[edge]
            if prefix[0][src] > self.edge_count or suffix[0][dst] > self.edge_count:
                raise ValueError(f"Core edge {edge} has no embedding-to-output route in this topology.")
            opened = self._sample_bridge(src, prefix[0], self._in, mask, rng)
            opened.update(self._sample_bridge(dst, suffix[0], self._out, mask, rng))
            if len(mask) + len(opened) > self.max_edges:
                return None
            if opened:
                mask.update(opened)
                self._update_shortest_tree(prefix, self._out, mask, opened)
                self._update_shortest_tree(suffix, self._in, mask, opened, reverse=True)
        return tuple(sorted(mask))

    def _connected_extensions(self, base, rng):
        """Yield fully connected additions, cheapest first with seeded ties."""
        mask = set(base)
        room = self.max_edges - len(mask)
        if room <= 0:
            return
        prefix = self._shortest_tree(self._source, self._order, self._out, mask)[0]
        suffix = self._shortest_tree(self._sink, reversed(self._order), self._in, mask)[0]
        candidates = []
        for edge in rng.permutation(self.edge_count).tolist():
            if edge in mask:
                continue
            src, dst = self._ends[edge]
            cost = prefix[src] + 1 + suffix[dst]
            if cost <= room:
                candidates.append((cost, edge))
        # Sorting only by cost preserves the seeded random order of ties.
        candidates.sort(key=lambda pair: pair[0])
        for _, edge in candidates:
            src, dst = self._ends[edge]
            added = {edge} | self._sample_bridge(src, prefix, self._in, mask, rng)
            added.update(self._sample_bridge(dst, suffix, self._out, mask, rng))
            yield tuple(sorted(mask | added))

    def shared_core_initial_masks(self, core, particles, seed):
        """Complete the same gated edge set into distinct connected starts."""
        core = tuple(sorted(index(edge) for edge in core))
        particles = index(particles)
        if not core or len(core) != len(set(core)) or core[0] < 0 or core[-1] >= self.edge_count:
            raise ValueError("The shared core must contain distinct, valid candidate edge IDs.")
        if len(core) > self.max_edges or particles < 1:
            raise ValueError("The shared core must fit the edge budget and particles must be positive.")

        rng = np.random.default_rng(seed)
        masks = []
        seen = set()

        def collect(mask):
            if mask is None:
                return
            while len(mask) < self.min_edges:
                mask = next(self._connected_extensions(mask, rng), None)
                if mask is None:
                    return
            if mask not in seen:
                seen.add(mask)
                masks.append(mask)

        if self.connected_count(core) == len(core):
            collect(core)
        else:
            for _ in range(2 * particles):
                collect(self._complete_core(core, rng))
                if len(masks) == particles:
                    return tuple(masks)

        # Enumerate simple connected additions when the cheapest bridge choices
        # are identical. Newly found starts can supply further extensions.
        for mask in masks:
            if len(masks) == particles:
                return tuple(masks)
            for extension in self._connected_extensions(mask, rng):
                collect(extension)
                if len(masks) == particles:
                    return tuple(masks)
        raise ValueError(
            f"Built {len(masks)} distinct connected masks containing all {len(core)} core edges "
            f"within [{self.min_edges}, {self.max_edges}], but {particles} particles were requested."
        )

    def _add_paths(self, mask, priorities, limit):
        is_closed = np.ones(self.edge_count, dtype=bool)
        is_closed[list(mask)] = False
        candidates = self._rank(np.flatnonzero(is_closed), -priorities, 32)
        prefix = self._shortest_links(self._source, self._order, self._out, mask)
        suffix = self._shortest_links(self._sink, reversed(self._order), self._in, mask)
        added = set()
        for edge in candidates:
            if edge in added:
                continue
            src, dst = self._ends[edge]
            first = self._path_edges(self._source, src, prefix)
            last = self._path_edges(self._sink, dst, suffix)
            if first is None or last is None:
                continue
            path = (first | last | {edge}) - mask
            if len(added | path) <= limit:
                added.update(path)
            if len(added) == limit:
                break
        return added

    def _remove_paths(self, mask, added, priorities, limit):
        current = mask | added
        indices = np.asarray(sorted(mask), dtype=np.int64)
        for edge in self._rank(indices, priorities, 32):
            if edge not in current:
                continue
            remaining = self._connected(current - {edge})
            removed = len(mask) + len(added) - len(remaining)
            if removed <= limit and len(remaining) >= self.min_edges and added <= remaining:
                current = remaining
                if removed == limit:
                    break
        return current

    def propose(self, mask, priorities, rng):
        """Propose a connected add, delete, or exchange with a bounded move size."""
        mask = set(mask)
        priorities = np.asarray(priorities)
        if priorities.shape != (self.edge_count,):
            raise ValueError("Expected one proposal priority per gated edge.")
        moves = ["exchange"]
        if len(mask) < self.max_edges:
            moves.append("add")
        if len(mask) > self.min_edges:
            moves.append("delete")
        move = moves[rng.integers(len(moves))]
        step = int(rng.integers(1, self.max_swap + 1))
        added = set()
        if move != "delete":
            add_limit = step if move == "exchange" else min(step, self.max_edges - len(mask))
            added = self._add_paths(mask, priorities, add_limit)
            if not added:
                return tuple(sorted(mask))
        if move == "add":
            return tuple(sorted(mask | added))

        minimum_drop = max(1, len(mask) + len(added) - self.max_edges)
        limit = min(max(step, minimum_drop), len(mask) + len(added) - self.min_edges)
        remaining = self._remove_paths(mask, added, priorities, limit)
        if len(mask) + len(added) - len(remaining) >= minimum_drop:
            return tuple(sorted(remaining))
        return tuple(sorted(mask))
