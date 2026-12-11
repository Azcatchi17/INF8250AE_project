"""Summary statistics over independent runs."""

from __future__ import annotations

import numpy as np

N_BOOTSTRAP = 10_000


def bootstrap_ci(samples, level: float = 0.95, n_boot: int = N_BOOTSTRAP, seed: int = 0):
    """Mean and percentile-bootstrap confidence interval of the mean.

    ``samples`` has one entry per run along its first axis; further axes
    (for instance the points of a learning curve) are treated independently.
    Returns ``(mean, low, high)``.
    """
    samples = np.asarray(samples, dtype=float)
    n = samples.shape[0]
    rng = np.random.default_rng(seed)
    index = rng.integers(n, size=(n_boot, n))
    means = samples[index].mean(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail], axis=0)
    return samples.mean(axis=0), low, high


def paired_difference_ci(first, second, level: float = 0.95, seed: int = 0):
    """Bootstrap interval of the mean of ``first - second`` over paired runs."""
    return bootstrap_ci(np.asarray(first, dtype=float) - np.asarray(second, dtype=float),
                        level=level, seed=seed)
