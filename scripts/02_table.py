#!/usr/bin/env python3
"""Build the analysis tables. Sections 3 and 4."""
from _common import banner, parser
import pandas as pd

from audit import measures, paths, table

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--as-of", default=None,
                    help="reference instant for the age features; defaults to "
                         "the paper's snapshot (see measures.AS_OF)")
    a = ap.parse_args()
    paths.ensure(a.data)

    banner("Section 3", "corpus")
    as_of = pd.Timestamp(a.as_of, tz="UTC") if a.as_of else measures.AS_OF
    lab = table.build_labels(a.data / "raw", as_of=as_of)
    rev = table.explode_reviews(lab)
    lab.to_parquet(a.data / "labels.parquet", index=False)
    rev.to_parquet(a.data / "reviews.parquet", index=False)

    print(f"\n  {len(lab):,} labels with >=3 reviews, "
          f"{lab.city.nunique()} cities")
    print(f"  {len(rev):,} individual reviews from "
          f"{rev.validator_id.nunique():,} reviewers")

    banner("Section 4", "two kinds of disagreement")
    print(f"  reviewers SPLIT into camps   : {lab.is_split.sum():>7,}  "
          f"({lab.is_split.mean():5.1%})")
    print(f"  reviewers individually UNSURE: {lab.is_unsure.sum():>7,}  "
          f"({lab.is_unsure.mean():5.1%})")
    from audit.metrics import spearman
    r, n = spearman(lab.split, lab.unsure)
    print(f"  correlation between them     : rho={r:+.3f}  "
          f"(low => separate phenomena)")

    print(f"\n  {'label type':16s} {'n':>8} {'split':>8} {'unsure':>8} "
          f"{'QC keeps':>9}")
    for t, g in lab.groupby("label_type"):
        if len(g) < 200:
            continue
        print(f"  {str(t)[:16]:16s} {len(g):8,} {g.is_split.mean():8.1%} "
              f"{g.is_unsure.mean():8.1%} {g.qc_kept.mean():9.1%}")
    print(f"\nwrote {a.data/'labels.parquet'} and {a.data/'reviews.parquet'}")
