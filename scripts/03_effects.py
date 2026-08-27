#!/usr/bin/env python3
"""Label vs reviewer effects. Section 5, Table 2."""
import pandas as pd
from _common import banner, parser
from audit import effects, keys

if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    lab = pd.read_parquet(a.data / "labels.parquet")
    rev = pd.read_parquet(a.data / "reviews.parquet")

    banner("Section 5", "label effects, keyed within city")
    eff, _ = effects.label_table(rev, key=keys.UID, log=print)
    eff.to_parquet(a.data / "label_effects.parquet", index=False)

    banner("Section 5, Table 2", "variance fitted WITHIN each city")
    per_city = effects.per_city_variance(rev)
    per_city.to_csv(a.data / "variance_by_city.csv", index=False)

    banner("Section 5", "how much does the reviewer adjustment reorder?")
    effects.reordering(lab, rev)
    print(f"\nwrote {a.data/'label_effects.parquet'}, "
          f"{a.data/'variance_by_city.csv'}")
