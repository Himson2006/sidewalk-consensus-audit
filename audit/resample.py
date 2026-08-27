"""Bootstraps and the matched-null permutation.

A *cluster* bootstrap resamples groups, not rows: labels in one neighbourhood
are not independent, and resampling rows would understate every interval. A
*matched null* destroys the structure being tested and keeps everything else, so
a statistic's bias can be subtracted instead of argued about.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def boot_ci(mask: np.ndarray, n: int = 4000, seed: int = 0,
            lo: float = 2.5, hi: float = 97.5) -> tuple[float, float]:
    """Percentile interval for the mean of a boolean array."""
    if len(mask) < 20:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    r = [mask[rng.integers(0, len(mask), len(mask))].mean() for _ in range(n)]
    return float(np.percentile(r, lo)), float(np.percentile(r, hi))


def cluster_boot(d: pd.DataFrame, unit: str, statistic, n_boot: int = 5000,
                 seed: int = 0, lo: float = 2.5,
                 hi: float = 97.5) -> tuple[float, float]:
    """Percentile interval, resampling whole `unit` groups.

    `statistic` takes a resampled frame and returns a float. A group drawn twice
    contributes all its rows twice, which is the point.
    """
    rng = np.random.default_rng(seed)
    groups = {k: g.index.to_numpy() for k, g in d.groupby(unit)}
    keys = list(groups)
    if len(keys) < 3:
        return float("nan"), float("nan")
    out = []
    for _ in range(n_boot):
        rows = np.concatenate([groups[keys[i]]
                               for i in rng.integers(0, len(keys), len(keys))])
        val = statistic(d.loc[rows])
        if np.isfinite(val):
            out.append(val)
    if len(out) < n_boot // 2:
        return float("nan"), float("nan")
    return float(np.percentile(out, lo)), float(np.percentile(out, hi))


def permute_within(d: pd.DataFrame, column: str, within: str,
                   rng: np.random.Generator) -> pd.DataFrame:
    """Shuffle `column` inside each `within` group.

    The matched null: same labels, same review counts, same per-city base rate,
    no label-level structure. What a statistic scores here is what it scores on
    nothing.
    """
    d = d.copy()
    d[column] = (d.groupby(within, group_keys=False)[column]
                 .transform(lambda s: rng.permutation(s.to_numpy())))
    return d
