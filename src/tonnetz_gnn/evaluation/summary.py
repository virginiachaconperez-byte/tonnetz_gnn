"""Shared pieces of the seed, fold and explanation summaries."""

import statistics

# The paired comparison isolates node communication: same layers, different connections.
PAIRED = ("tonnetz-gru", "node-gru")


FOLD_STD = "sample standard deviation across folds of the per-fold seed means"


def spread(values: list[float]) -> dict[str, float]:
    """Mean and sample standard deviation (n - 1)."""
    return {"mean": statistics.mean(values), "std": statistics.stdev(values)}


def per_fold(values: list[float]) -> dict:
    """One value per fold, so whole groups of pieces are the unit of comparison."""
    return {"per_fold": values, **spread(values)}
