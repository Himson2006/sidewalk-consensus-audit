"""The two disagreement measures, and the filter they are compared to.

`split` is how evenly the reviewers who took a position divided; `unsure` is the
share who declined to. A label can be high on either, both or neither -- that
they come apart is Section 4.

The categorical thresholds are conventions. The continuous analyses do not
depend on them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Project Sidewalk's published rule (LabelAId, CHI 2024): keep a label with more
# than two agreements and no more than two disagreements.
QC_AGREE_MIN, QC_DISAGREE_MAX = 2, 2

SPLIT_MIN, SPLIT_UNSURE_MAX = 0.6, 0.2   # "reviewers split into camps"
UNSURE_MIN = 0.34                        # "reviewers abstained"

MIN_REVIEWS = 3

# Ages are measured against this instant, not the clock. Two calibration
# features are "days since", and `(now - t).days` floors, so running on another
# day shifts some labels one more day than others, reorders ties, and moves
# Table 5 in the third decimal. This is the instant the paper's tables were
# built; pass `as_of` if you have refetched newer data.
AS_OF = pd.Timestamp("2026-08-05 19:13:19", tz="UTC")


def add_measures(df: pd.DataFrame, min_val: int = MIN_REVIEWS,
                 as_of: pd.Timestamp = AS_OF) -> pd.DataFrame:
    """Attach split, unsure, the categorical flags and the filter verdict."""
    d = df.copy()
    for c in ("agree_count", "disagree_count", "unsure_count"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(int)
    d["n_val"] = d.agree_count + d.disagree_count + d.unsure_count
    d = d[d.n_val >= min_val].copy()

    taken = (d.agree_count + d.disagree_count).clip(lower=1)
    # 1.0 when agree and disagree are equal, 0.0 when unanimous among those
    # who took a position
    d["split"] = 1 - (d.agree_count - d.disagree_count).abs() / taken
    d["unsure"] = d.unsure_count / d.n_val
    d["p_agree"] = d.agree_count / d.n_val

    d["is_split"] = (d.split > SPLIT_MIN) & (d.unsure < SPLIT_UNSURE_MAX)
    d["is_unsure"] = d.unsure >= UNSURE_MIN
    d["qc_kept"] = keeps(d)

    d = _add_ages(d, as_of)
    # `split` is biased upward by reviewer count: with more votes you are more
    # likely to see at least one dissenter even at a fixed disagreement rate.
    # Subtract the expectation under a matched null so trends across review
    # counts mean something.
    d["split_excess"] = d.split - null_split(d)
    return d


def keeps(d: pd.DataFrame) -> pd.Series:
    """The published filter: does it retain this label?"""
    return (d.agree_count > QC_AGREE_MIN) & (d.disagree_count <= QC_DISAGREE_MAX)


def consensus_split(d: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Positives, negatives, and the ambiguous middle -- Section 7.

    The published rule only selects positives: everything it keeps is a label
    the majority endorsed. A training set needs a mirror rule for the negatives,
    and what neither claims is the middle that gets discarded.
    """
    pos = (d.agree_count > QC_AGREE_MIN) & (d.disagree_count <= QC_DISAGREE_MAX)
    neg = (d.disagree_count > QC_AGREE_MIN) & (d.agree_count <= QC_DISAGREE_MAX)
    return pos, neg, ~(pos | neg)


def null_split(d: pd.DataFrame, seed: int = 0, draws: int = 4000) -> np.ndarray:
    """Expected `split` if every label shared one disagreement rate."""
    rng = np.random.default_rng(seed)
    taken = (d.agree_count + d.disagree_count).to_numpy()
    rate = d.disagree_count.sum() / max(taken.sum(), 1)
    out = np.zeros(len(d))
    for n in np.unique(taken):
        if n < 1:
            continue
        dis = rng.binomial(n, rate, draws)
        out[taken == n] = np.mean(1 - np.abs((n - dis) - dis) / n)
    return out


def _add_ages(d: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    # time_created is epoch MILLISECONDS, not a date string; parsing it as a
    # string silently produces a constant and makes the age column useless.
    if "time_created" in d:
        t = pd.to_datetime(pd.to_numeric(d.time_created, errors="coerce"),
                           unit="ms", utc=True, errors="coerce")
        d["label_age_days"] = (as_of - t).dt.days
    if "image_capture_date" in d:      # "YYYY-MM"
        ic = pd.to_datetime(d.image_capture_date, format="%Y-%m",
                            utc=True, errors="coerce")
        d["image_age_days"] = (as_of - ic).dt.days
    return d
