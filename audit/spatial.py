"""Section 8: is what the filter removes geographically even?

Contested labels cluster, so uniform filtering gives non-uniform coverage. The
obvious objection is that regions differ in what gets labelled there and some
types are more contested, so retention is also compared against what each
region's type mix predicts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def by_region(d: pd.DataFrame, min_labels: int = 100) -> pd.DataFrame:
    """Retention per neighbourhood, with a type-composition expectation."""
    d = d[d.region_id.notna()].copy()
    by_type = d.groupby("label_type").qc_kept.mean()
    d["expected"] = d.label_type.map(by_type)

    g = d.groupby(["city", "region_id"]).agg(
        n=("qc_kept", "size"), actual=("qc_kept", "mean"),
        expected=("expected", "mean"), contested=("is_split", "mean"))
    g = g[g.n >= min_labels]
    g["excess"] = g.actual - g.expected
    return g


def overdispersion(s: pd.DataFrame) -> float:
    """How far between-region spread exceeds binomial sampling noise.

    A ratio of standard deviations, not variances -- the paper's 3.3 to 7.6 is
    on this scale.
    """
    p = s.actual.mean()
    exp_sd = np.sqrt(p * (1 - p) / s.n.mean())
    return float(s.actual.std() / exp_sd) if exp_sd > 0 else float("nan")


def report(g: pd.DataFrame, min_regions: int = 5, log=print) -> None:
    log(f"{len(g):,} regions, "
        f"{g.index.get_level_values(0).nunique()} cities\n")
    log(f"  {'city':11s} {'regions':>8} {'retention':>16} {'sd':>7} "
        f"{'vs chance':>10} {'type-adj spread':>16}")
    for c, s in g.groupby(level=0):
        if len(s) < min_regions:
            continue
        log(f"  {c:11s} {len(s):8d} "
            f"{f'{s.actual.min():.0%}-{s.actual.max():.0%}':>16} "
            f"{s.actual.std():7.3f} {overdispersion(s):9.1f}x "
            f"{s.excess.max()-s.excess.min():16.0%}")

    log(f"\n  pooled sd of type-adjusted retention: {g.excess.std():.3f}")
    n_bad = int((g.excess < -0.10).sum())
    log(f"  regions retaining >10 points below their type-expected rate: "
        f"{n_bad} of {len(g)} ({n_bad/len(g):.0%})")
