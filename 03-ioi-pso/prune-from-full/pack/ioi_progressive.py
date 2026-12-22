"""Cache additive training-prefix metrics for IOI mask selection."""

from math import isfinite
from operator import index


def _checked_counts(n_correct, loss_sum, n_examples):
    n_correct, loss_sum = index(n_correct), float(loss_sum)
    if not 0 <= n_correct <= n_examples or not isfinite(loss_sum) or loss_sum < 0:
        raise ValueError(f"Invalid count or CE sum for {n_examples} examples.")
    return n_correct, loss_sum


class ProgressiveScorer:
    """Evaluate only newly needed training rows when a mask is promoted."""

    def __init__(self, edge_count, score_slice, levels):
        self.edge_count = index(edge_count)
        self.levels = tuple(index(level) for level in levels)
        if self.edge_count < 1:
            raise ValueError("The graph must have at least one edge.")
        if (
            not self.levels
            or self.levels[0] < 1
            or any(left >= right for left, right in zip(self.levels, self.levels[1:]))
        ):
            raise ValueError("Training tiers must be positive and strictly increasing.")
        whole_bytes, last_bits = divmod(self.edge_count, 8)
        self._full_key = bytes([255]) * whole_bytes
        if last_bits:
            self._full_key += bytes([(1 << last_bits) - 1])
        self._score_slice = score_slice
        self._prefixes = {}
        self.examples_evaluated = 0

    @property
    def masks_evaluated(self):
        return len(self._prefixes)

    def _mask_key(self, mask):
        if mask is None:
            return self._full_key, None

        edges = set()
        packed = bytearray(len(self._full_key))
        for edge in mask:
            edge = index(edge)
            if not 0 <= edge < self.edge_count:
                raise ValueError(f"Invalid edge ID: {edge}.")
            edges.add(edge)
            byte, bit = divmod(edge, 8)
            packed[byte] |= 1 << bit

        key = bytes(packed)
        return key, None if key == self._full_key else tuple(sorted(edges))

    def score(self, mask, n):
        """Return cumulative metrics for a configured prefix of n training rows."""
        n = index(n)
        if n not in self.levels:
            raise ValueError(f"Expected a configured training tier {self.levels}, got {n}.")
        key, mask = self._mask_key(mask)
        prefixes = self._prefixes.get(key, {})
        if n not in prefixes:
            start = max(prefixes, default=0)
            correct, loss_sum = prefixes.get(start, (0, 0.0))
            for stop in self.levels:
                if start < stop <= n:
                    new_correct, new_loss_sum = _checked_counts(
                        *self._score_slice(mask, start, stop), stop - start
                    )
                    correct += new_correct
                    loss_sum += new_loss_sum
                    prefixes[stop] = (correct, loss_sum)
                    self._prefixes[key] = prefixes
                    self.examples_evaluated += stop - start
                    start = stop
                if stop == n:
                    break

        correct, loss_sum = prefixes[n]
        return {
            "n_correct": correct,
            "n_examples": n,
            "accuracy": correct / n,
            "mean_logit_loss": loss_sum / n,
        }

    def state_dict(self):
        """Serialize cumulative prefixes and packed masks to a JSON-ready object."""
        return {
            "edge_count": self.edge_count,
            "levels": list(self.levels),
            "prefixes": {
                mask.hex(): [[n, correct, loss] for n, (correct, loss) in results.items()]
                for mask, results in self._prefixes.items()
            },
        }

    def load_state_dict(self, state):
        """Restore previously evaluated rows after verifying the graph and tier layout."""
        if state["edge_count"] != self.edge_count or tuple(state["levels"]) != self.levels:
            raise ValueError("The cache graph and training tiers must match the scorer.")
        restored = {}
        examples_evaluated = 0
        for encoded, results in state["prefixes"].items():
            mask = bytes.fromhex(encoded)
            if (
                len(mask) != len(self._full_key)
                or mask[-1] & ~self._full_key[-1]
                or mask in restored
            ):
                raise ValueError("Invalid packed mask in progressive score cache.")
            if not results or tuple(item[0] for item in results) != self.levels[:len(results)]:
                raise ValueError("Cached prefixes must start with the first configured tier.")
            prefixes = {}
            old_n, old_correct, old_loss = 0, 0, 0.0
            for n, correct, loss in results:
                correct, loss = index(correct), float(loss)
                _checked_counts(correct - old_correct, loss - old_loss, n - old_n)
                prefixes[n] = (correct, loss)
                old_n, old_correct, old_loss = n, correct, loss
            restored[mask] = prefixes
            examples_evaluated += old_n
        self._prefixes = restored
        self.examples_evaluated = examples_evaluated
