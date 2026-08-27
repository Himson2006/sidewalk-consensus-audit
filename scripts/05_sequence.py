#!/usr/bin/env python3
"""Does more review produce consensus? Section 6."""
import pandas as pd
from _common import banner, parser
from audit import keys, sequence, twoway

if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    rev = pd.read_parquet(a.data / "reviews.parquet")

    banner("Section 6", "is review position really arrival order?")
    sequence.order_is_sequence(rev)

    banner("Section 6", "does the reviewer pool shift with arrival?")
    for oc in ("Unsure", "Disagree"):
        sub = rev[twoway.outcome_mask(rev, oc)]
        sequence.composition_shift(
            sub, twoway.reviewer_effects(rev, oc, keys.UID), oc)

    banner("Section 6", "within-label early vs late, reviewer-adjusted")
    res = sequence.resolution_by_city(rev)
    if len(res):
        res.to_csv(a.data / "resolution_by_city.csv", index=False)
        print(f"\nwrote {a.data/'resolution_by_city.csv'}")
