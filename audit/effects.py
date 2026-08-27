"""Section 5: is a disagreement a property of the label or the reviewer?

The variance shares here describe the corpus. Whether any *single* label can be
identified as contested is a different question -- `reliability.py` answers that
one, and the two come apart.

Fit within each city. Deployments differ in who reviews and how often they
disagree, so fitting them together pushes that variation into the reviewer term
and inflates it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import keys, twoway
from .metrics import spearman

OUTCOMES = ("Unsure", "Disagree")


def per_city_variance(v: pd.DataFrame, iters: int = 25,
                      log=print) -> pd.DataFrame:
    """Table 2: label vs reviewer variance, fitted separately per city."""
    log(f"  {'city':11s} | {'Disagree lab':>12} {'rev':>6} "
        f"| {'Unsure lab':>11} {'rev':>6}")
    rows = []
    for c, g in v.groupby("city"):
        dl, dr = twoway.variance_shares(g, "Disagree", keys.UID, iters)
        ul, ur = twoway.variance_shares(g, "Unsure", keys.UID, iters)
        if np.isnan(dl) or np.isnan(ul):
            continue
        rows.append({"city": c, "dis_lab": dl, "dis_rev": dr,
                     "uns_lab": ul, "uns_rev": ur})
        log(f"  {c:11s} | {dl:12.1%} {dr:6.1%} | {ul:11.1%} {ur:6.1%}")
    r = pd.DataFrame(rows)
    if len(r):
        log(f"\n  disagreement label-dominated in "
            f"{(r.dis_lab>r.dis_rev).sum()}/{len(r)} cities")
        log(f"  uncertainty  label-dominated in "
            f"{(r.uns_lab>r.uns_rev).sum()}/{len(r)} cities")
        log(f"\n  median   Disagree  label {r.dis_lab.median():.1%} vs reviewer "
            f"{r.dis_rev.median():.1%}  "
            f"(ratio {r.dis_lab.median()/r.dis_rev.median():.1f}x)")
        log(f"           Unsure    label {r.uns_lab.median():.1%} vs reviewer "
            f"{r.uns_rev.median():.1%}  "
            f"(ratio {r.uns_lab.median()/r.uns_rev.median():.1f}x)")
        log("\n  Both are label-driven. The difference is one of degree.")
    return r


def label_table(v: pd.DataFrame, key: str = keys.UID,
                iters: int = 30, log=None) -> tuple[pd.DataFrame, dict]:
    """Per-label adjusted propensities for both outcomes, joined on `key`."""
    frames, revs = [], {}
    for outcome in OUTCOMES:
        eff, rev, shares = twoway.label_effects(v, outcome, key, iters)
        frames.append(eff)
        revs[outcome] = rev
        if log:
            log(f"\n=== {outcome} ({shares['n_reviews']:,} reviews, "
                f"{shares['n_labels']:,} labels, "
                f"{shares['n_reviewers']:,} reviewers) ===")
            log(f"  base rate                 {shares['base_rate']:6.3f}")
            log(f"  variance from the LABEL    {shares['label']:6.1%}")
            log(f"  variance from the REVIEWER {shares['reviewer']:6.1%}")
            log(f"  unexplained                {shares['unexplained']:6.1%}")
    out = frames[0].merge(frames[1], on=key, how="outer")
    return out, revs


def reordering(lab: pd.DataFrame, v: pd.DataFrame, log=print) -> dict:
    """How much does removing reviewer tendency reorder the population?

    Both ways, because the paper quotes both: keyed within city, and pooled on
    the colliding id. The gap is what pooling costs.
    """
    out = {}
    for name, key in (("city-scoped", keys.UID), ("pooled", keys.POOLED)):
        eff, _ = label_table(v, key=key)
        m = lab.merge(eff, on=key, how="inner")
        r, n = spearman(m.unsure, m.unsure_adj)
        out[name] = r
        log(f"  {name:12s} key  rho={r:+.3f}  (n={n:,})")
    log("  the gap is why the fit must be keyed within city")
    return out
