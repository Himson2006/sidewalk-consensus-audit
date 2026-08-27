"""Section 9: does filtering manufacture overconfidence?

Four ways of training the same model on the same features, scored on the same
held-out labels:

  filtered   consensus labels only, as a real pipeline would
  full_sub   the ambiguous middle kept, cut to the filtered set's size
  full       every reviewed label
  soft       every label, trained against the review counts, not a verdict

`full_sub` is the one that matters: the filtered set is smaller, so matching the
size while keeping the middle is what isolates composition from sample size.

The measure is the share of contested held-out labels called with p > 0.9 -- a
confident assertion about a case people could not agree on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import features, measures
from .metrics import ece

REGIMES = ("filtered", "full_sub", "full", "soft_clf", "soft")
SILENT_THRESHOLD = 0.9


def _keep_mask(d: pd.DataFrame) -> np.ndarray:
    pos, neg, _ = measures.consensus_split(d)
    return (pos | neg).to_numpy()


def run(d: pd.DataFrame, folds: int = 5, max_iter: int = 200, seed: int = 0,
        log=print) -> tuple[pd.DataFrame, dict]:
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor)
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold

    X, y = features.build(d)
    soft = features.soft_target(d)
    groups = (d.city + "_" + d.region_id.astype(str)).to_numpy()
    contested = d.is_split.to_numpy()
    keep = _keep_mask(d)

    log(f"{len(d):,} reviewed labels, {X.shape[1]} features, "
        f"{len(np.unique(groups)):,} regions")
    log(f"  filtered training set: {keep.sum():,} labels, "
        f"{y[keep].mean():.1%} correct")
    log(f"  held-out contested labels are the test: {contested.sum():,}\n")

    rng = np.random.default_rng(seed)
    preds = {k: np.full(len(d), np.nan) for k in REGIMES}
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        sub_idx = rng.choice(tr, size=min(int(keep[tr].sum()), len(tr)),
                             replace=False)
        for name in REGIMES:
            if name == "filtered":
                idx = tr[keep[tr]]
                if len(np.unique(y[idx])) < 2:
                    continue
                m = HistGradientBoostingClassifier(max_iter=max_iter,
                                                   random_state=seed)
                m.fit(X.iloc[idx], y[idx])
            elif name == "full_sub":
                m = HistGradientBoostingClassifier(max_iter=max_iter,
                                                   random_state=seed)
                m.fit(X.iloc[sub_idx], y[sub_idx])
            elif name == "full":
                m = HistGradientBoostingClassifier(max_iter=max_iter,
                                                   random_state=seed)
                m.fit(X.iloc[tr], y[tr])
            elif name == "soft_clf":
                # Genuine soft-label training for a classifier: each label
                # enters twice, as a positive weighted by its agreement rate
                # and a negative weighted by the remainder. That is exactly
                # cross-entropy against the review distribution, and it keeps
                # the comparison with the other classifiers honest -- the
                # regressor below is naturally less extreme for reasons that
                # have nothing to do with learning.
                Xd = pd.concat([X.iloc[tr], X.iloc[tr]], ignore_index=True)
                yd = np.r_[np.ones(len(tr), int), np.zeros(len(tr), int)]
                wd = np.r_[soft[tr], 1.0 - soft[tr]]
                ok = wd > 1e-6
                m = HistGradientBoostingClassifier(max_iter=max_iter,
                                                   random_state=seed)
                m.fit(Xd[ok], yd[ok], sample_weight=wd[ok])
            else:
                m = HistGradientBoostingRegressor(max_iter=max_iter,
                                                  random_state=seed)
                m.fit(X.iloc[tr], soft[tr])
                preds[name][te] = np.clip(m.predict(X.iloc[te]), 0, 1)
                continue
            preds[name][te] = m.predict_proba(X.iloc[te])[:, 1]

    log(f"{'regime':10s} {'AUROC':>7} {'Brier':>7} {'ECE':>7} "
        f"{'mean conf':>10} {'conf|contested':>15} {'p>0.9 contested':>16}")
    rows = []
    for name, p in preds.items():
        ok = ~np.isnan(p)
        conf = np.abs(p - 0.5) * 2
        c = contested & ok
        rows.append({"regime": name,
                     "auroc": roc_auc_score(y[ok], p[ok]),
                     "brier": brier_score_loss(y[ok], p[ok]),
                     "ece": ece(p[ok], y[ok].to_numpy()),
                     "mean_conf": conf[ok].mean(),
                     "conf_contested": conf[c].mean(),
                     "silent": (p[c] > SILENT_THRESHOLD).mean()})
        r = rows[-1]
        log(f"{name:10s} {r['auroc']:7.4f} {r['brier']:7.4f} {r['ece']:7.4f} "
            f"{r['mean_conf']:10.3f} {r['conf_contested']:15.3f} "
            f"{r['silent']:16.1%}")
    return pd.DataFrame(rows), {k: v[contested] for k, v in preds.items()}


def across_model_families(d: pd.DataFrame, folds: int = 3, seed: int = 0,
                          log=print) -> pd.DataFrame:
    """Is the effect specific to one learner? Same comparison, three of them."""
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = features.build(d)
    X, y = X.to_numpy(float), y.to_numpy()
    groups = (d.city + "_" + d.region_id.astype(str)).to_numpy()
    contested = d.is_split.to_numpy()
    keep = _keep_mask(d)

    models = {
        "gradboost": lambda: HistGradientBoostingClassifier(max_iter=150,
                                                            random_state=seed),
        "randforest": lambda: RandomForestClassifier(
            n_estimators=120, min_samples_leaf=20, n_jobs=-1,
            random_state=seed),
        "logistic": lambda: make_pipeline(
            SimpleImputer(), StandardScaler(),
            LogisticRegression(max_iter=1000)),
    }
    rng = np.random.default_rng(seed)
    rows = []
    log(f"  {'model':11s} {'regime':10s} {'AUROC':>7} {'p>0.9 contested':>17}")
    for mn, mk in models.items():
        P = {k: np.full(len(d), np.nan) for k in ("filtered", "full_sub")}
        for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
            sub = tr[keep[tr]]
            # matched size, drawn from the full record so the middle is present
            idx = rng.choice(tr, size=len(sub), replace=False)
            for nm, ii in (("filtered", sub), ("full_sub", idx)):
                m = mk()
                m.fit(X[ii], y[ii])
                P[nm][te] = m.predict_proba(X[te])[:, 1]
        rec = {"model": mn}
        for nm, p in P.items():
            ok = ~np.isnan(p)
            c = contested & ok
            rec[f"{nm}_auroc"] = roc_auc_score(y[ok], p[ok])
            rec[f"{nm}_silent"] = (p[c] > SILENT_THRESHOLD).mean()
            log(f"  {mn:11s} {nm:10s} {rec[f'{nm}_auroc']:7.4f} "
                f"{rec[f'{nm}_silent']:17.1%}")
        rec["gap"] = rec["filtered_silent"] - rec["full_sub_silent"]
        rows.append(rec)
        log(f"  {'':11s} {'-> gap':10s} {'':7s} {rec['gap']:+17.1%}\n")
    r = pd.DataFrame(rows)
    log(f"  gap positive in {(r.gap > 0).sum()}/{len(r)} model families; "
        f"filtered AUROC lower in "
        f"{(r.filtered_auroc < r.full_sub_auroc).sum()}/{len(r)}")
    return r
