"""Section 7: what the quality filter keeps, and what it removes.

The published rule keeps a label with more than two agreements and no more than
two disagreements -- about half the record, but under a tenth of the contested
parts. To show that is the rule and not one deployment, everything is also
reported per city and under leave-one-city-out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import measures
from .resample import boot_ci


def by_city(d: pd.DataFrame, min_group: int = 20, log=print) -> pd.DataFrame:
    """Table 4: retention overall and within each contested population."""
    log(f"  {'city':11s} {'reviewed':>9} {'split%':>7} {'unsure%':>8} "
        f"{'QC all':>7} {'QC split':>9} {'QC unsure':>10}")
    rows = []
    for c, g in d.groupby("city"):
        sp, un = g[g.is_split], g[g.is_unsure]
        r = {"city": c, "n": len(g),
             "split_pct": g.is_split.mean(), "unsure_pct": g.is_unsure.mean(),
             "qc_all": g.qc_kept.mean(),
             "qc_split": sp.qc_kept.mean() if len(sp) >= min_group else np.nan,
             "qc_unsure": un.qc_kept.mean() if len(un) >= min_group else np.nan}
        rows.append(r)
        log(f"  {c:11s} {len(g):9,} {r['split_pct']:7.1%} "
            f"{r['unsure_pct']:8.1%} {r['qc_all']:7.1%} "
            f"{r['qc_split']:9.1%} {r['qc_unsure']:10.1%}")
    bc = pd.DataFrame(rows)
    n_ok = int(((bc.qc_split < bc.qc_all) & (bc.qc_unsure < bc.qc_all)).sum())
    log(f"\n  contested labels retained at a LOWER rate than average in "
        f"{n_ok}/{len(bc)} cities")
    return bc


def pooled_rates(d: pd.DataFrame, log=print) -> dict:
    """The headline retention rates, with bootstrap intervals."""
    out = {}
    for name, m in (("all labels", d.qc_kept),
                    ("split labels", d[d.is_split].qc_kept),
                    ("unsure labels", d[d.is_unsure].qc_kept)):
        arr = m.to_numpy()
        lo, hi = boot_ci(arr)
        out[name] = (float(arr.mean()), lo, hi, len(arr))
        log(f"  {name:15s} {arr.mean():6.1%}  95% CI [{lo:.1%}, {hi:.1%}]  "
            f"n={len(arr):,}")
    return out


def leave_one_city_out(d: pd.DataFrame, log=print) -> pd.DataFrame:
    """Can any single deployment be carrying the headline numbers?"""
    log(f"  {'excluded':11s} {'QC split':>9} {'QC unsure':>10}")
    rows = []
    for c in sorted(d.city.unique()):
        g = d[d.city != c]
        s, u = g[g.is_split].qc_kept.mean(), g[g.is_unsure].qc_kept.mean()
        rows.append({"excluded": c, "qc_split": s, "qc_unsure": u})
        log(f"  {c:11s} {s:9.1%} {u:10.1%}")
    r = pd.DataFrame(rows)
    worst = r.loc[r[["qc_split", "qc_unsure"]].max(axis=1).idxmax()]
    log(f"  -> worst case with any single city removed: "
        f"{max(worst.qc_split, worst.qc_unsure):.1%} "
        f"(dropping {worst.excluded})")
    return r


def ambiguous_middle(d: pd.DataFrame, log=print) -> dict:
    """The three-way split the filter implies once paired with a mirror rule."""
    pos, neg, mid = measures.consensus_split(d)
    out = {"consensus_positive": float(pos.mean()),
           "consensus_negative": float(neg.mean()),
           "ambiguous_middle": float(mid.mean())}
    log(f"  consensus-positive {out['consensus_positive']:6.1%}")
    log(f"  consensus-negative {out['consensus_negative']:6.1%}")
    log(f"  ambiguous middle   {out['ambiguous_middle']:6.1%}  "
        f"<- discarded entirely")
    return out
