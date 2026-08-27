"""Scalar measures used in more than one place.

Calibration error, rank correlation that handles NaN, McNemar's exact test, and
the Spearman-Brown correction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error against hard labels.

    Section 9.1 discusses its limit: scored against a thresholded majority, it
    rewards confidence on targets near a coin flip, penalising a model for
    hedging exactly where hedging is right.
    """
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1)
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def spearman(x, y, min_n: int = 100) -> tuple[float, int]:
    """Rank correlation on complete pairs, with n alongside.

    Paired so nobody quotes a coefficient without knowing what it rests on.
    """
    a = pd.to_numeric(pd.Series(x), errors="coerce")
    b = pd.to_numeric(pd.Series(y), errors="coerce")
    ok = a.notna() & b.notna()
    if ok.sum() < min_n or a[ok].nunique() < 3 or b[ok].nunique() < 3:
        return float("nan"), int(ok.sum())
    return float(stats.spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


def spearman_brown(r: float) -> float:
    """Project a half-length reliability to full length.

    Diverges as r approaches -1. Report raw halves instead when correlations go
    strongly negative.
    """
    if not np.isfinite(r) or r <= -1:
        return float("nan")
    return 2 * r / (1 + r)


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar on paired binary calls. Returns (n01, n10, two-sided p).

    Only discordant pairs carry information; cases both regimes call the same
    way say nothing about which is more confident.
    """
    n01 = int((~a & b).sum())      # b confident, a not
    n10 = int((a & ~b).sum())      # a confident, b not
    n = n01 + n10
    if n == 0:
        return n01, n10, float("nan")
    return n01, n10, float(stats.binomtest(n10, n, 0.5).pvalue)
