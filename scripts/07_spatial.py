#!/usr/bin/env python3
"""Is removal geographically even? Section 8."""
import pandas as pd
from _common import banner, parser
from audit import spatial

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--min-labels", type=int, default=100)
    a = ap.parse_args()

    lab = pd.read_parquet(a.data / "labels.parquet")
    banner("Section 8", "retention by neighbourhood")
    g = spatial.by_region(lab, a.min_labels)
    spatial.report(g)
    g.to_csv(a.data / "spatial_retention.csv")
    print(f"\nwrote {a.data/'spatial_retention.csv'}")
