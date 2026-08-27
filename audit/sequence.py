"""Section 6: does more review produce consensus?

No -- and what has to be controlled first is the interesting part. Review
position must really be arrival order, so it is checked three ways. And early
reviewers are measurably more unsure-prone, so their tendency has to come out or
the comparison measures the crowd instead of the label.

Skip that and uncertainty appears to fall over a label's lifetime. It does not.
The reviewer pool changed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import keys, twoway


def order_is_sequence(v: pd.DataFrame, log=print) -> dict:
    """Three checks that `vote_index` reflects arrival, not an arbitrary sort."""
    act = v.validator_id.value_counts()
    s = v.assign(rev_activity=v.validator_id.map(act))
    r = stats.spearmanr(s.vote_index, s.rev_activity)
    log(f"  vote_index vs reviewer activity: rho={r.statistic:+.3f} "
        f"(p={r.pvalue:.1e})")

    mean_pos = v.groupby("validator_id").vote_index.mean()
    log(f"  reviewer mean positions span {mean_pos.min():.2f} to "
        f"{mean_pos.max():.2f} (arbitrary order would cluster near 0.5)")

    early, late = v[v.vote_index < 3], v[v.vote_index >= 3]
    out = {"activity_rho": float(r.statistic),
           "pos_min": float(mean_pos.min()), "pos_max": float(mean_pos.max())}
    if len(late) > 500:
        for oc in ("Unsure", "Disagree"):
            e, l = (early.vote == oc).mean(), (late.vote == oc).mean()
            out[f"{oc}_early"], out[f"{oc}_late"] = float(e), float(l)
            log(f"  {oc:9s} rate  first 3 {e:.3f}  |  later {l:.3f}")
    return out


def composition_shift(v: pd.DataFrame, rev_eff: pd.Series, outcome: str,
                      log=print) -> float:
    """Do later reviews just come from more critical reviewers?

    If the pool shifts with arrival, any trend over a label's lifetime could be
    about who showed up rather than the label.
    """
    e = v.validator_id.map(rev_eff)
    early, late = v.vote_index < 3, v.vote_index >= 3
    diff = float(e[late].mean() - e[early].mean())
    log(f"  {outcome:9s} mean reviewer effect  first 3 {e[early].mean():+.4f}"
        f"  later {e[late].mean():+.4f}  diff {diff:+.4f}")
    return diff


def resolution_by_city(v: pd.DataFrame, min_reviews: int = 6,
                       min_labels: int = 100, min_reviews_rows: int = 300,
                       log=print) -> pd.DataFrame:
    """Within-label early-vs-late, per city, reviewer-adjusted.

    Within the label, so any tendency for certain labels to attract extra review
    cannot affect it -- the same labels are on both sides. Per city, because a
    pooled delta averaging over cities that disagree in sign is not a finding.
    """
    log("    delta = later reviews minus first three, same labels\n")
    log(f"  {'city':11s} {'labels':>7} {'unsure d':>9} {'p':>9} "
        f"{'disagree d':>11} {'p':>9}")
    rows = []
    for c, g in v.groupby("city"):
        mx = g.groupby(keys.UID).vote_index.max()
        s = g[g[keys.UID].isin(mx[mx >= min_reviews - 1].index)]
        if s[keys.UID].nunique() < min_labels:
            continue
        rec = {"city": c, "n_labels": s[keys.UID].nunique()}
        for outcome in ("Unsure", "Disagree"):
            sub = s[twoway.outcome_mask(s, outcome)]
            if len(sub) < min_reviews_rows:
                rec[outcome] = rec[outcome + "_p"] = np.nan
                continue
            rev = twoway.reviewer_effects(g, outcome, keys.UID)
            b = sub.validator_id.map(rev).fillna(0.0)
            y = (sub.vote == outcome).astype(float) - b
            t = pd.DataFrame({"l": sub[keys.UID].values,
                              "late": (sub.vote_index >= 3).values,
                              "y": y.values})
            w = t.groupby(["l", "late"]).y.mean().unstack().dropna()
            if len(w) < min_labels:
                rec[outcome] = rec[outcome + "_p"] = np.nan
                continue
            rec[outcome] = w[True].mean() - w[False].mean()
            rec[outcome + "_p"] = (stats.wilcoxon(w[False], w[True]).pvalue
                                   if (w[False] != w[True]).any() else np.nan)
        rows.append(rec)
        log(f"  {c:11s} {rec['n_labels']:7,} "
            f"{rec.get('Unsure', np.nan):+9.3f} "
            f"{rec.get('Unsure_p', np.nan):9.1e} "
            f"{rec.get('Disagree', np.nan):+11.3f} "
            f"{rec.get('Disagree_p', np.nan):9.1e}")
    r = pd.DataFrame(rows)
    if len(r):
        for oc in ("Unsure", "Disagree"):
            col = r[oc].dropna()
            log(f"\n  {oc}: delta positive in {(col > 0).sum()}/{len(col)} "
                f"cities  |  median {col.median():+.3f}")
        log("\n  A finding is only general if the sign is consistent.")
    return r
