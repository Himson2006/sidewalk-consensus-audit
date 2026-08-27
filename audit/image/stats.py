"""Paired significance for the image calibration comparison.

calibration_image.py reports each regime's rate of silent assertions -- the
share of contested held-out labels called with p > 0.9 -- as a mean over seeds.
That is the right point estimate and the wrong uncertainty: with 78 to 201
contested labels per seed, a difference of a few points may be nothing at all,
and the paper needs to say which.

The comparison is PAIRED and must be analysed that way. Every regime within a
seed is scored on the identical held-out labels, so the informative quantity is
how often the two regimes disagree on the same label -- McNemar's setup, not two
independent proportions. Treating them as independent would overstate the
interval badly, because the regimes agree on most labels.

Two intervals are reported and they answer different questions:

  within-seed   McNemar exact on the discordant pairs, per seed. Does this
                regime call more contested labels confidently than that one, on
                these labels?
  across-seed   cluster bootstrap over REGIONS, pooled across seeds. Would the
                gap survive a different draw of neighbourhoods? Regions are the
                grouping unit of the split, so they are the unit to resample;
                bootstrapping labels would ignore that crops in one region
                share imagery, lighting and often the same street.

"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

from ..metrics import mcnemar          # noqa: E402
from ..resample import cluster_boot as _cluster_boot  # noqa: E402


def cluster_boot(d, x, y, thr, n_boot, seed=0):
    """Interval for rate(x) - rate(y), resampling regions within seed."""
    unit = "region" if "region" in d.columns else "uid"
    d = d.assign(_grp=d.seed.astype(str) + "|" + d[unit].astype(str))
    return _cluster_boot(
        d, "_grp",
        lambda s: float((s[x] > thr).mean() - (s[y] > thr).mean()),
        n_boot=n_boot, seed=seed)
REGIMES = ["filtered", "full_sub", "full", "soft"]


def attach_region(d: pd.DataFrame, data: Path) -> pd.DataFrame:
    """Recover the grouping unit of the split, which test_meta does not store.

    Without this the bootstrap below resamples individual labels, which assumes
    they are independent -- exactly what grouping the split by region was meant
    to deny. Joining it back from the manifests is cheaper than retraining to
    save one column.
    """
    parts = []
    for p in sorted(data.glob("manifest_*.parquet")):
        m = pd.read_parquet(p, columns=["uid", "city", "region_id"])
        parts.append(m)
    if not parts:
        print(f"  WARNING: no manifests in {data}; bootstrap will resample "
              f"labels, not regions, and its interval will be too narrow")
        d["region"] = d.uid
        return d
    man = pd.concat(parts, ignore_index=True).drop_duplicates("uid")
    d = d.merge(man[["uid", "region_id"]], on="uid", how="left")
    d["region"] = np.where(d.region_id.notna(),
                           d.city.astype(str) + "_" + d.region_id.astype(str),
                           "u_" + d.uid.astype(str))
    miss = d.region_id.isna().mean()
    if miss > 0.02:
        print(f"  note: {miss:.1%} of contested labels have no region; "
              f"those bootstrap as singletons")
    return d.drop(columns=["region_id"])


def load(run: Path) -> pd.DataFrame:
    """One row per (seed, contested test label) with each regime's probability."""
    frames = []
    for meta_path in sorted(run.glob("test_meta_s*.parquet")):
        seed = int(meta_path.stem.split("_s")[-1])
        m = pd.read_parquet(meta_path)
        for r in REGIMES:
            p = run / f"preds_{r}_s{seed}.npy"
            if not p.exists():
                raise SystemExit(f"missing {p.name}; re-run calibration_image.py")
            arr = np.load(p)
            if len(arr) != len(m):
                raise SystemExit(
                    f"{p.name} has {len(arr)} rows against {len(m)} in "
                    f"{meta_path.name} -- these came from different runs")
            m[r] = arr
        m["seed"] = seed
        frames.append(m)
    if not frames:
        raise SystemExit(f"no test_meta_s*.parquet in {run}")
    d = pd.concat(frames, ignore_index=True)
    return d[d.contested].reset_index(drop=True)


def prepare(run: Path, data: Path) -> pd.DataFrame:
    return attach_region(load(run), data).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=ROOT / "runs/calibration")
    ap.add_argument("--data", type=Path, default=ROOT / "data",
                    help="manifests, for recovering the region grouping")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()

    d = prepare(a.run, a.data)
    thr = a.threshold
    print(f"{len(d):,} contested held-out labels over "
          f"{d.seed.nunique()} seeds")
    print(f"  per seed: {d.groupby('seed').size().to_dict()}")
    print(f"  silent assertion = p > {thr}\n")

    print(f"  {'regime':10s} {'silent':>8}")
    for r in REGIMES:
        print(f"  {r:10s} {(d[r] > thr).mean():7.1%}")

    print(f"\npaired comparisons (McNemar exact, per seed)")
    print(f"  {'contrast':22s} {'seed':>5} {'gap':>7} {'discordant':>11} "
          f"{'p':>9}")
    rows = []
    pairs = [("filtered", "full_sub"), ("filtered", "soft"),
             ("filtered", "full"), ("full", "soft")]
    for x, y in pairs:
        for s, g in d.groupby("seed"):
            A, B = (g[x] > thr).to_numpy(), (g[y] > thr).to_numpy()
            n01, n10, p = mcnemar(A, B)
            gap = A.mean() - B.mean()
            print(f"  {x+' vs '+y:22s} {s:5d} {gap:+7.1%} "
                  f"{f'{n10}/{n01}':>11} {p:9.3g}")
            rows.append({"contrast": f"{x} vs {y}", "seed": int(s),
                         "gap": gap, "n10": n10, "n01": n01, "p": p})
        A, B = (d[x] > thr).to_numpy(), (d[y] > thr).to_numpy()
        n01, n10, p = mcnemar(A, B)
        lo, hi = cluster_boot(d, x, y, thr, a.n_boot)
        print(f"  {x+' vs '+y:22s} {'ALL':>5} {A.mean()-B.mean():+7.1%} "
              f"{f'{n10}/{n01}':>11} {p:9.3g}   "
              f"95% CI [{lo:+.1%}, {hi:+.1%}]")
        rows.append({"contrast": f"{x} vs {y}", "seed": -1,
                     "gap": float(A.mean() - B.mean()), "n10": n10,
                     "n01": n01, "p": p, "ci_lo": lo, "ci_hi": hi})
        print()

    res = pd.DataFrame(rows)
    res.to_csv(a.run / "calib_stats.csv", index=False)
    print("  n10/n01: labels the first regime calls confidently and the second")
    print("  does not, and the reverse. McNemar tests only those discordant")
    print("  pairs; labels both regimes agree on carry no information.")
    print(f"\nwrote {a.run/'calib_stats.csv'}")


if __name__ == "__main__":
    main()
