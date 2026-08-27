#!/usr/bin/env python3
"""Figures 1-3."""
from pathlib import Path

import pandas as pd
from _common import banner, parser
from audit import figures, paths

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--out", type=Path, default=paths.FIGURES)
    a = ap.parse_args()
    paths.ensure(a.out)
    figures.style()

    banner("Figures", str(a.out))
    figures.fig1(pd.read_parquet(a.data / "labels.parquet"), a.out)
    print("  fig1_cliff.pdf")
    figures.fig2(pd.read_csv(a.data / "spatial_retention.csv"), a.out)
    print("  fig2_spatial.pdf")
    cp = a.data / "contested_preds.parquet"
    if cp.exists():
        figures.fig3(pd.read_parquet(cp), a.out)
        print("  fig3_calibration.pdf")
    else:
        print("  fig3 skipped: run 08_calibration.py first")
