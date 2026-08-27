#!/usr/bin/env python3
"""Split-half reliability against a matched null. Section 5.1, Table 3."""
import pandas as pd
from _common import banner, parser
from audit import reliability

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    lab = pd.read_parquet(a.data / "labels.parquet")
    rev = pd.read_parquet(a.data / "reviews.parquet")
    rev = rev.merge(lab[["uid", "n_val"]].drop_duplicates("uid"),
                    on="uid", how="left")
    rev = rev[rev.n_val.notna()]

    banner("Section 5.1, Table 3", "reliability by review depth")
    print(f"{len(rev):,} reviews on {rev.uid.nunique():,} labels, "
          f"{rev.city.nunique()} cities")
    print(f"base rates: unsure {(rev.vote=='Unsure').mean():.1%}  "
          f"disagree {(rev[rev.vote!='Unsure'].vote=='Disagree').mean():.1%}\n")
    strata = reliability.by_strata(rev, a.repeats, a.seed)
    strata.to_csv(a.data / "reliability.csv", index=False)

    banner("Section 5.1", "the same contrast per city, at operating depth")
    per_city = reliability.by_city(rev, repeats=a.repeats, seed=a.seed)
    per_city.to_csv(a.data / "reliability_by_city.csv", index=False)
    print(f"\nwrote {a.data/'reliability.csv'}")
