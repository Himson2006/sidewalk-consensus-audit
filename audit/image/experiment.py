"""Does quality filtering manufacture overconfidence in an IMAGE model?

sidewalk/calibration.py answers this for a metadata model, and the paper is
explicit that this is a proxy: the platform trains computer-vision models, and
whether the calibration effect transfers to one is untested. This closes that
gap by running the identical experiment on the crops themselves.

The four regimes are the paper's, unchanged:

  filtered  train only on labels a consensus filter keeps -- the published rule
            (agree>2 & disagree<=2) for positives, its mirror for negatives.
            The ambiguous middle is discarded, as a real pipeline discards it.
  full_sub  train on a random subsample of the full record, matched to the
            filtered set's size. Isolates composition from sample size: if the
            gap survives here, it is not about having fewer labels.
  full      train on every reviewed label, hard majority target.
  soft      train on every reviewed label against the review distribution.

The target is the paper's target -- whether reviewers judged the label correct,
`agree_count > disagree_count` -- not the correct/incorrect folder the release
ships, which is itself a consensus product and would smuggle the filter into
every regime including the ones meant to avoid it.

The measure is the paper's measure: among held-out labels reviewers split on,
what fraction does the model call with p > 0.9? A model that never saw a
contested case has no reason to hesitate on one.

TWO DEPARTURES FROM THE METADATA VERSION, both forced by using pixels.

**Soft targets are trained directly, not by duplication.** The metadata version
enters each label twice, weighted, because scikit-learn takes sample weights but
not soft labels. A network can take the soft label itself:
`-(s log p + (1-s) log(1-p))`. Same objective, half the passes.

**One grouped split, not five folds.** Five folds times four regimes is twenty
network trainings. The split is grouped by region exactly as the paper's is, so
the comparison is like-for-like; what is lost is the fold-averaging, and
`--seeds` recovers it more cheaply by repeating the whole comparison on
different splits.

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data

ROOT = Path(__file__).resolve().parents[2]
from ..metrics import ece
from .dataset import CropDataset

TASKS = ["nocurbramp", "obstacle", "surfaceproblem", "crosswalk"]
REGIMES = ["filtered", "full_sub", "full", "soft"]


def load_pooled(data: Path) -> pd.DataFrame:
    """All four label types in one table.

    Pooling is what makes this runnable. Per type the consensus filter leaves
    as few as 1,548 training crops, which is too thin to separate a regime
    effect from noise. Validity is the same binary question regardless of type,
    so the types share a model and `label_type` rides along as a covariate.
    """
    parts = []
    for t in TASKS:
        p = data / f"manifest_{t}.parquet"
        if not p.exists():
            print(f"  (missing {p.name}; skipping)")
            continue
        d = pd.read_parquet(p)
        d["task"] = t
        d["root"] = str(data / "hf" / t)
        parts.append(d)
    if not parts:
        raise SystemExit("no manifests; run image/data.py first")
    return pd.concat(parts, ignore_index=True)


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for c in ("agree_count", "disagree_count", "unsure_count"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(int)

    d["y"] = (d.agree_count > d.disagree_count).astype(int)
    denom = (d.agree_count + d.disagree_count).clip(lower=1)
    d["soft"] = d.agree_count / denom

    # The published rule selects positives; its mirror selects negatives.
    # Labels reviewers split on satisfy neither and are the ambiguous middle.
    qc_pos = (d.agree_count > 2) & (d.disagree_count <= 2)
    qc_neg = (d.disagree_count > 2) & (d.agree_count <= 2)
    d["keep"] = qc_pos | qc_neg
    d["qc_pos"], d["qc_neg"] = qc_pos, qc_neg

    if "is_split" in d.columns:
        d["contested"] = d.is_split.astype(bool)
    else:
        d["contested"] = d.split_adj > 0.5
    return d


def split_by_region(d: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Grouped train/val/test.

    Region, matching the paper. Panoramas sit inside regions, so grouping by
    region also prevents the same panorama appearing on both sides -- verified
    at run time rather than assumed, because if it were false the image model
    would be scored partly on near-duplicates of its training data.
    """
    d = d.copy()
    key = np.where(d.region_id.notna(),
                   d.city.astype(str) + "_" + d.region_id.astype(str),
                   "pano_" + d.pano_id.astype(str))
    d["group"] = key
    rng = np.random.default_rng(seed)
    g = d.group.unique()
    g = g[rng.permutation(len(g))]
    n_tr, n_va = int(0.70 * len(g)), int(0.85 * len(g))
    where = ({x: "train" for x in g[:n_tr]} | {x: "val" for x in g[n_tr:n_va]}
             | {x: "test" for x in g[n_va:]})
    d["split"] = d.group.map(where)

    straddle = d.groupby("pano_id").split.nunique()
    n_bad = int((straddle > 1).sum())
    if n_bad:
        bad = set(straddle[straddle > 1].index)
        d = d[~d.pano_id.isin(bad)].copy()
        print(f"  dropped {n_bad} panoramas straddling the region split")
    return d


class SoftDataset(torch.utils.data.Dataset):
    """(image, soft_target). The soft target is the agreement rate."""

    def __init__(self, ds, soft):
        self.ds, self.soft = ds, np.asarray(soft, dtype=np.float32)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, _, _ = self.ds[i]
        # float32, not a Python float: default collation turns Python floats
        # into a float64 batch, and MPS has no float64.
        return x, torch.tensor(self.soft[i], dtype=torch.float32)


class HardDataset(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y, _ = self.ds[i]
        return x, y


class MultiRoot(torch.utils.data.Dataset):
    """CropDataset assumes one root; pooled types have four."""

    def __init__(self, meta: pd.DataFrame, size: int, augment: bool):
        self.sub = [CropDataset(g, g.root.iloc[0], size, augment)
                    for _, g in meta.groupby("root", sort=True)]
        self.index = []
        for si, s in enumerate(self.sub):
            self.index += [(si, i) for i in range(len(s))]
        self.meta = pd.concat([g for _, g in meta.groupby("root", sort=True)],
                              ignore_index=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, j = self.index[i]
        return self.sub[si][j]


def train_regime(name: str, tr: pd.DataFrame, te_loader, a, dev, log=print):
    import torchvision.models as tvm

    ds = MultiRoot(tr, a.img_size, augment=True)
    meta = ds.meta
    if name == "soft":
        data = SoftDataset(ds, meta.soft.to_numpy())
    else:
        data = HardDataset(ds)
    loader = torch.utils.data.DataLoader(
        data, batch_size=a.batch, shuffle=True, num_workers=a.workers,
        pin_memory=True, drop_last=len(data) > a.batch)

    net = getattr(tvm, a.arch)(weights="IMAGENET1K_V1")
    net.fc = nn.Linear(net.fc.in_features, 2)
    net = net.to(dev)
    head = list(net.fc.parameters())
    body = [p for n, p in net.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": body, "lr": a.backbone_lr},
                             {"params": head, "lr": a.lr}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    for ep in range(a.epochs):
        net.train()
        tot = n = 0
        for x, t in loader:
            x = x.to(dev)
            opt.zero_grad()
            logits = net(x)
            if name == "soft":
                # cross-entropy against the review distribution
                logp = torch.log_softmax(logits, 1)
                s = t.to(dev).float()
                loss = -(s * logp[:, 1] + (1 - s) * logp[:, 0]).mean()
            else:
                loss = nn.functional.cross_entropy(logits, t.to(dev).long())
            loss.backward()
            opt.step()
            tot += float(loss) * len(t)
            n += len(t)
        sched.step()
        log(f"    {name:9s} epoch {ep:2d}  loss {tot/max(n,1):.4f}")

    net.eval()
    P = []
    with torch.no_grad():
        for x, _ in te_loader:
            P.append(torch.softmax(net(x.to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(P)


def run_once(d: pd.DataFrame, a, dev, seed: int, log=print) -> pd.DataFrame:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    d = split_by_region(d, seed)
    tr_all = d[d.split == "train"]
    te = d[d.split == "test"].reset_index(drop=True)

    te_ds = MultiRoot(te, a.img_size, augment=False)
    te = te_ds.meta                      # row order must match the loader
    te_loader = torch.utils.data.DataLoader(
        HardDataset(te_ds), batch_size=a.batch, shuffle=False,
        num_workers=a.workers, pin_memory=True)

    n_keep = int(tr_all.keep.sum())
    rng = np.random.default_rng(seed)
    sub = tr_all.iloc[rng.permutation(len(tr_all))[:n_keep]]

    log(f"  seed {seed}: train {len(tr_all):,}  filtered {n_keep:,}  "
        f"test {len(te):,}  contested-in-test {int(te.contested.sum()):,}")

    sets = {"filtered": tr_all[tr_all.keep], "full_sub": sub,
            "full": tr_all, "soft": tr_all}
    rows = []
    for name in REGIMES:
        s = sets[name]
        if s.y.nunique() < 2:
            log(f"    {name}: single class in training set, skipped")
            continue
        p = train_regime(name, s, te_loader, a, dev, log)
        y = te.y.to_numpy()
        c = te.contested.to_numpy()
        conf = np.abs(p - 0.5) * 2
        rows.append({
            "seed": seed, "regime": name, "n_train": len(s),
            "auroc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "ece": ece(p, y), "mean_conf": float(conf.mean()),
            "conf_contested": float(conf[c].mean()) if c.sum() else np.nan,
            "silent": float((p[c] > 0.9).mean()) if c.sum() else np.nan,
            "n_contested": int(c.sum()),
        })
        r = rows[-1]
        log(f"    {name:9s} AUROC {r['auroc']:.4f}  ECE {r['ece']:.4f}  "
            f"conf|contested {r['conf_contested']:.3f}  "
            f"p>0.9 {r['silent']:.1%}")
        np.save(a.out / f"preds_{name}_s{seed}.npy", p)
    te[["uid", "city", "task", "y", "soft", "contested", "keep"]].to_parquet(
        a.out / f"test_meta_s{seed}.parquet", index=False)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/calibration")
    ap.add_argument("--arch", default="resnet34")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--max-train", type=int, default=0,
                    help="cap the training set for a fast smoke run")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    d = prepare(load_pooled(a.data))
    print(f"{len(d):,} crops pooled over {d.task.nunique()} label types, "
          f"{d.city.nunique()} cities")
    print(f"  consensus-positive {d.qc_pos.mean():.1%}, "
          f"consensus-negative {d.qc_neg.mean():.1%}, "
          f"ambiguous middle {1 - d.keep.mean():.1%}")
    print(f"  target base rate (agree>disagree): {d.y.mean():.1%}")
    print(f"  contested labels: {int(d.contested.sum()):,} "
          f"({d.contested.mean():.1%})")

    if a.max_train:
        d = d.iloc[np.random.default_rng(0).permutation(len(d))[:a.max_train]]
        print(f"  --max-train: capped to {len(d):,} crops")

    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"  device={dev}  arch={a.arch}  epochs={a.epochs}\n")

    if a.dry_run:
        s = split_by_region(d, 0)
        for nm in ("train", "val", "test"):
            g = s[s.split == nm]
            print(f"  {nm:5s} {len(g):6,}  contested {int(g.contested.sum()):5,}"
                  f"  filtered-keeps {int(g.keep.sum()):6,}")
        print("dry run OK")
        return

    res = pd.concat([run_once(d, a, dev, s) for s in range(a.seeds)],
                    ignore_index=True)
    res.to_csv(a.out / "calibration_image.csv", index=False)

    m = res.groupby("regime").agg(["mean", "std"])
    print("\n=== pooled over seeds ===")
    print(f"{'regime':10s} {'AUROC':>8} {'ECE':>8} {'conf|cont':>10} "
          f"{'p>0.9 contested':>16}")
    for r in REGIMES:
        if r not in m.index:
            continue
        print(f"{r:10s} {m.loc[r,('auroc','mean')]:8.4f} "
              f"{m.loc[r,('ece','mean')]:8.4f} "
              f"{m.loc[r,('conf_contested','mean')]:10.3f} "
              f"{m.loc[r,('silent','mean')]:15.1%}")

    if {"filtered", "soft"} <= set(m.index):
        f = m.loc["filtered", ("silent", "mean")]
        s = m.loc["soft", ("silent", "mean")]
        sub = m.loc["full_sub", ("silent", "mean")] if "full_sub" in m.index else np.nan
        print(f"\n  filtered {f:.1%}  vs  full_sub {sub:.1%}  vs  soft {s:.1%}")
        print("  the filtered-vs-full_sub gap is the composition effect at")
        print("  matched sample size; that is the paper's headline comparison.")
    (a.out / "summary.json").write_text(res.to_json(orient="records", indent=2))
    print(f"\nwrote {a.out/'calibration_image.csv'}")


if __name__ == "__main__":
    main()
