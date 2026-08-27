"""The two-way additive fit, `y ~ mu + a[label] + b[reviewer]`.

Reviewers are not interchangeable -- "not sure" rates run from 0% to 70% -- so
counting unsure votes on a label mixes up the sidewalk with whoever reviewed it.
This separates them.

Three analyses want different pieces of the same fit: label effects (Section 5),
reviewer effects to subtract (Section 6), variance shares (Table 2). `iters` is
a parameter because the paper's per-city numbers used 25 and the pooled ones 30.
The fit converges well before either, but the default is not changed silently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit(y: np.ndarray, li: np.ndarray, ri: np.ndarray,
        n_label: int, n_rev: int, iters: int = 30):
    """Alternating means. Returns (mu, label effects, reviewer effects, counts)."""
    mu = y.mean()
    a = np.zeros(n_label)
    b = np.zeros(n_rev)
    lab_n = np.bincount(li, minlength=n_label).astype(float)
    rev_n = np.bincount(ri, minlength=n_rev).astype(float)
    for _ in range(iters):
        resid = y - mu - b[ri]
        a = np.bincount(li, resid, minlength=n_label) / np.maximum(lab_n, 1)
        resid = y - mu - a[li]
        b = np.bincount(ri, resid, minlength=n_rev) / np.maximum(rev_n, 1)
        b -= b.mean()          # identifiability: reviewer effects sum to zero
    return mu, a, b, lab_n, rev_n


def shrink(a: np.ndarray, n: np.ndarray, resid_var: float) -> np.ndarray:
    """Empirical-Bayes shrinkage: trust a label in proportion to its reviews."""
    tau2 = max(a.var() - resid_var / np.maximum(n, 1).mean(), 1e-6)
    w = tau2 / (tau2 + resid_var / np.maximum(n, 1))
    return a * w


def _codes(d: pd.DataFrame, key: str):
    lcat = d[key].astype("category")
    rcat = d.validator_id.astype("category")
    return (lcat, rcat,
            lcat.cat.codes.to_numpy(), rcat.cat.codes.to_numpy())


def outcome_mask(v: pd.DataFrame, outcome: str) -> np.ndarray:
    """Which reviews count toward `outcome`.

    Disagreement counts only reviewers who took a position, so a label most
    people abstained on is not called contested because the two who answered
    differed.
    """
    if outcome == "Disagree":
        return (v.vote != "Unsure").to_numpy()
    return np.ones(len(v), dtype=bool)


def label_effects(v: pd.DataFrame, outcome: str, key: str,
                  iters: int = 30) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Per-label propensity for `outcome`, reviewer tendency removed.

    Returns (per-label frame, reviewer effects, variance shares).
    """
    d = v[outcome_mask(v, outcome)]
    y = (d.vote == outcome).to_numpy(float)
    lcat, rcat, li, ri = _codes(d, key)
    mu, a, b, lab_n, _ = fit(y, li, ri, len(lcat.cat.categories),
                             len(rcat.cat.categories), iters)
    resid_var = (y - mu - a[li] - b[ri]).var()

    var_lab, var_rev = a[li].var(), b[ri].var()
    total = var_lab + var_rev + resid_var
    shares = {"label": var_lab / total, "reviewer": var_rev / total,
              "unexplained": resid_var / total, "base_rate": mu,
              "n_reviews": len(d), "n_labels": len(lcat.cat.categories),
              "n_reviewers": len(rcat.cat.categories)}

    tag = outcome.lower()
    eff = pd.DataFrame({
        key: lcat.cat.categories,
        f"{tag}_raw": mu + a,
        f"{tag}_adj": mu + shrink(a, lab_n, resid_var),
        f"{tag}_n": lab_n,
    })
    return eff, pd.Series(b, index=rcat.cat.categories, name="rev_effect"), shares


def variance_shares(v: pd.DataFrame, outcome: str, key: str,
                    iters: int = 25, min_reviews: int = 2000):
    """Just the label/reviewer variance split -- Table 2."""
    d = v[outcome_mask(v, outcome)]
    if len(d) < min_reviews:
        return np.nan, np.nan
    _, _, shares = label_effects(d, outcome, key, iters)
    return shares["label"], shares["reviewer"]


def reviewer_effects(v: pd.DataFrame, outcome: str, key: str,
                     iters: int = 25) -> pd.Series:
    """Just the reviewer tendencies -- what Section 6 subtracts."""
    _, rev, _ = label_effects(v, outcome, key, iters)
    return rev
