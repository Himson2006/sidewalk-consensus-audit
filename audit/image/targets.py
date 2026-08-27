"""Per-label disagreement targets, with reviewer tendency removed.

`crops.py` joins these onto the label crops so Section 9.2 can say how much
contested material the crop subset actually holds.

  split_adj    reviewers took opposite positions -- about where the standard sits
  unsure_adj   reviewers declined to judge -- about what is visible

Section 5 covers the difference between them; Section 5.1 covers how much harder
the second is to measure on one label.

Keys are `city:label_id` throughout, for the reason in `audit.keys`.
`--compare-pooled` refits on the bare id and reports the gap.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from ..keys import add_uid
from ..twoway import label_effects

def build(lab: pd.DataFrame, val: pd.DataFrame, key: str) -> pd.DataFrame:
    """Join both adjusted propensities onto the label table.

    The fit itself is `audit.twoway`; only the joining and the `split_adj`
    derivation are specific to the crop replication.
    """
    print(f"\nfitting on `{key}`")
    frames = []
    for outcome in ("Unsure", "Disagree"):
        eff, _, sh = label_effects(val, outcome, key)
        print(f"  {outcome:9s} base={sh['base_rate']:.3f}  "
              f"label={sh['label']:5.1%}  reviewer={sh['reviewer']:5.1%}  "
              f"unexplained={sh['unexplained']:5.1%}  "
              f"({sh['n_labels']:,} labels)")
        frames.append(eff)
    eff = frames[0].merge(frames[1], on=key, how="outer")

    out = lab.merge(eff, on=key, how="inner")
    # `split` in labels.parquet is the raw vote balance; the reviewer-adjusted
    # counterpart is the disagree propensity among reviewers who took a
    # position, which is what disagree_adj already estimates.
    #
    # A label every reviewer marked "Unsure" has no position-takers, so it gets
    # no disagree effect and split_adj is undefined -- not zero. Left as 0 it
    # would read as "reviewers agreed", the opposite of the truth. Keep it NaN
    # and let each analysis drop it explicitly.
    out["split_adj"] = 1 - (out.disagree_adj - 0.5).abs() * 2
    return out


def _rho(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    """Spearman on complete pairs only, with the count kept alongside."""
    from scipy import stats

    a = pd.to_numeric(x, errors="coerce")
    b = pd.to_numeric(y, errors="coerce")
    ok = a.notna() & b.notna()
    if ok.sum() < 100 or a[ok].nunique() < 3 or b[ok].nunique() < 3:
        return float("nan"), int(ok.sum())
    return float(stats.spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


def confounders(d: pd.DataFrame) -> list[str]:
    """Image-quality covariates every association must be partialled on.

    A measure that only recovers "this crop is poor" is a resolution detector
    wearing a nicer name. `unsure_adj` is especially exposed, since bad imagery
    is the thing it is supposed to mean.
    """
    return [c for c in ("image_age_days", "label_age_days", "zoom", "severity",
                        "pano_width", "n_val") if c in d.columns]


def report(d: pd.DataFrame) -> None:
    print(f"\n=== {len(d):,} labels, {d.city.nunique()} cities ===")
    n_split = int(d.split_adj.notna().sum())
    print(f"split_adj defined on {n_split:,} labels "
          f"({n_split/len(d):.1%}); the rest drew no position-takers")
    rho, n = _rho(d.split_adj, d.unsure_adj)
    print(f"split_adj vs unsure_adj: rho={rho:+.3f} (n={n:,})")
    print("  (near zero = two phenomena; Section 4 of the paper)")

    print("\ntarget spread by label type")
    print(f"  {'type':16s} {'n':>8} {'split_adj':>10} {'unsure_adj':>11}")
    for t, g in d.groupby("label_type"):
        if len(g) < 500:
            continue
        print(f"  {str(t)[:16]:16s} {len(g):8,} {g.split_adj.mean():10.3f} "
              f"{g.unsure_adj.mean():11.3f}")

    cov = confounders(d)
    print(f"\ncovariates to partial on: {', '.join(cov)}")
    print(f"  {'covariate':16s} {'vs split_adj':>13} {'vs unsure_adj':>14}")
    for c in cov:
        r1, _ = _rho(d[c], d.split_adj)
        r2, _ = _rho(d[c], d.unsure_adj)
        print(f"  {c:16s} {r1:+13.3f} {r2:+14.3f}")
    print("  a covariate that already predicts unsure_adj is doing the work the")
    print("  model would otherwise be credited with -- partial it out first")


def compare_pooled(lab: pd.DataFrame, val: pd.DataFrame,
                   corrected: pd.DataFrame) -> None:
    """Refit the old way and quantify what the collision changed."""
    from scipy import stats

    print("\n" + "=" * 62)
    print("POOLED REFIT -- grouping on the bare label_id")
    print("=" * 62)
    dup = lab.groupby("label_id").city.nunique()
    print(f"label_ids spanning >1 city: {(dup > 1).sum():,} of {len(dup):,}")

    pooled = build(lab, val, "label_id")
    m = corrected[["uid", "label_id", "city", "unsure_adj", "split_adj"]].merge(
        pooled[["label_id", "unsure_adj", "split_adj"]],
        on="label_id", how="inner", suffixes=("_fix", "_pool"))

    print(f"\ncomparable rows: {len(m):,}")
    for t in ("unsure_adj", "split_adj"):
        a, b = m[f"{t}_fix"], m[f"{t}_pool"]
        rho, n = _rho(a, b)
        delta = (a - b).abs()
        print(f"  {t:11s} rho(fixed, pooled)={rho:+.3f} (n={n:,})   "
              f"mean|delta|={delta.mean():.4f}   max|delta|={delta.max():.4f}")
    print("\nrho well below 1 means the ranking of 'difficult' labels changes;")
    print("that gap is what Section 5 reports as 0.83 against 0.68.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--compare-pooled", action="store_true",
                    help="refit on the colliding key and report the difference")
    a = ap.parse_args()

    lab = add_uid(pd.read_parquet(a.data / "labels.parquet"))
    val = add_uid(pd.read_parquet(a.data / "reviews.parquet"))
    print(f"{len(lab):,} labels  {len(val):,} reviews  "
          f"{val.validator_id.nunique():,} reviewers")

    d = build(lab, val, "uid")
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / "targets.parquet"
    d.to_parquet(dest, index=False)
    report(d)
    print(f"\nwrote {dest} ({len(d):,} rows)")

    if a.compare_pooled:
        compare_pooled(lab, val, d)


if __name__ == "__main__":
    main()
