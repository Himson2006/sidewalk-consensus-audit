#!/usr/bin/env python3
"""What the quality filter keeps and removes. Section 7, Table 4."""
import pandas as pd
from _common import banner, parser
from audit import retention

if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    lab = pd.read_parquet(a.data / "labels.parquet")

    banner("Section 7, Table 4", "retention by city")
    bc = retention.by_city(lab)
    bc.to_csv(a.data / "by_city.csv", index=False)

    banner("Section 7", "pooled rates with bootstrap intervals")
    retention.pooled_rates(lab)

    banner("Section 7", "leave-one-city-out")
    retention.leave_one_city_out(lab)

    banner("Section 7", "the ambiguous middle")
    retention.ambiguous_middle(lab)
    print(f"\nwrote {a.data/'by_city.csv'}")
