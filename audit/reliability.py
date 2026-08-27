"""Section 5.1: can either kind of disagreement be measured on ONE label?

Section 5's variance shares are fitted in sample, and with a median of three
reviews the per-label term soaks up noise with the signal. The cross-validated
version splits a label's reviewers in half, measures each half alone, and asks
whether the halves agree.

The control is the whole point. Half-splitting a rare event is biased downward
by construction: one "not sure" vote among six reviews must land in one half and
cannot land in the other, pushing the correlation below zero whatever the real
signal. So every value is read against a matched null -- same labels, same
review counts, same city base rate, votes shuffled within city. The null absorbs
the bias; the gap is what belongs to the label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import keys, twoway
from .metrics import spearman_brown
from .resample import permute_within

# Review-count strata. The corpus median is three, so the first two rows are the
# platform's operating regime and the rest show where it would have to move.
STRATA = [(3, 4), (5, 6), (7, 9), (10, 14), (15, 999)]


def half_split_r(v: pd.DataFrame, outcome: str, rng) -> float:
    """Correlation between two random halves of each label's reviewers."""
    d = v[twoway.outcome_mask(v, outcome)]
    if len(d) < 200:
        return float("nan")
    g = pd.DataFrame({"uid": d[keys.UID].to_numpy(),
                      "h": rng.integers(0, 2, len(d)),
                      "y": (d.vote == outcome).to_numpy(float)})
    m = g.groupby(["uid", "h"]).y.mean().unstack()
    if m.shape[1] < 2:
        return float("nan")
    m = m.dropna()
    if len(m) < 100 or m[0].std() < 1e-9 or m[1].std() < 1e-9:
        return float("nan")
    return float(stats.pearsonr(m[0], m[1]).statistic)


def measure(v: pd.DataFrame, outcome: str, repeats: int, seed: int,
            permute: bool) -> float:
    """Mean half-split correlation over `repeats` random halvings.

    With `permute`, votes are shuffled within city first -- the null.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(repeats):
        d = permute_within(v, "vote", "city", rng) if permute else v
        r = half_split_r(d, outcome, rng)
        if np.isfinite(r):
            out.append(r)
    return float(np.mean(out)) if out else float("nan")


def by_strata(v: pd.DataFrame, repeats: int = 20, seed: int = 0,
              corrected: bool = True, log=print) -> pd.DataFrame:
    """Table 3: observed reliability against its matched null, by review depth."""
    adjust = spearman_brown if corrected else (lambda r: r)
    hdr = (f"  {'reviews':>9} {'labels':>8} | {'unsure':>7} {'null':>7} "
           f"{'gap':>7} | {'disagree':>8} {'null':>7} {'gap':>7}")
    log(hdr)
    log("  " + "-" * (len(hdr) - 2))
    rows = []
    for lo, hi in STRATA:
        s = v[(v.n_val >= lo) & (v.n_val <= hi)]
        if s[keys.UID].nunique() < 200:
            continue
        rec = {"lo": lo, "hi": hi, "labels": int(s[keys.UID].nunique())}
        for oc, tag in (("Unsure", "unsure"), ("Disagree", "disagree")):
            obs = adjust(measure(s, oc, repeats, seed, False))
            null = adjust(measure(s, oc, repeats, seed + 1, True))
            rec[tag], rec[f"{tag}_null"] = obs, null
            rec[f"{tag}_gap"] = obs - null
        rows.append(rec)
        lbl = f"{lo}-{hi}" if hi < 999 else f"{lo}+"
        log(f"  {lbl:>9} {rec['labels']:8,} | {rec['unsure']:7.3f} "
            f"{rec['unsure_null']:7.3f} {rec['unsure_gap']:7.3f} | "
            f"{rec['disagree']:8.3f} {rec['disagree_null']:7.3f} "
            f"{rec['disagree_gap']:7.3f}")
    log("\n  the gap is the measurable per-label signal; near zero means the")
    log("  halves agree no better than chance at that review count")
    return pd.DataFrame(rows)


def by_city(v: pd.DataFrame, max_reviews: int = 6, repeats: int = 20,
            seed: int = 0, min_labels: int = 300, log=print) -> pd.DataFrame:
    """The same contrast at the operating depth, fitted per city.

    Raw half-split correlations, NOT Spearman-Brown corrected: the correction
    diverges as r approaches -1, and on the unsure channel some cities sit
    there. Raw r stays in [-1, 1].
    """
    log("  raw half-split r minus matched null; not Spearman-Brown corrected")
    log(f"  {'city':12s} {'labels':>8} {'unsure gap':>11} {'disagree gap':>13}")
    op = v[v.n_val <= max_reviews]
    rows = []
    for city, g in op.groupby("city"):
        if g[keys.UID].nunique() < min_labels:
            continue
        gaps = {}
        for oc, tag in (("Unsure", "unsure"), ("Disagree", "disagree")):
            gaps[tag] = (measure(g, oc, repeats, seed, False)
                         - measure(g, oc, repeats, seed + 1, True))
        rows.append({"city": city, "n": int(g[keys.UID].nunique()), **{
            f"{k}_gap": v_ for k, v_ in gaps.items()}})
        log(f"  {city:12s} {rows[-1]['n']:8,} {gaps['unsure']:11.3f} "
            f"{gaps['disagree']:13.3f}")
    p = pd.DataFrame(rows)
    if len(p):
        log(f"  {'median':12s} {'':8s} {p.unsure_gap.median():11.3f} "
            f"{p.disagree_gap.median():13.3f}")
        log(f"  disagree gap exceeds unsure gap in "
            f"{int((p.disagree_gap > p.unsure_gap).sum())}/{len(p)} cities")
    return p
