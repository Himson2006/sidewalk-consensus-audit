#!/usr/bin/env python3
"""Does filtering manufacture overconfidence? Section 9, Table 5."""
import pandas as pd
from _common import banner, parser
from audit import calibration

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--family-folds", type=int, default=3)
    a = ap.parse_args()

    lab = pd.read_parquet(a.data / "labels.parquet")
    lab = lab[lab.region_id.notna()].reset_index(drop=True)

    banner("Section 9, Table 5", "four training regimes")
    res, contested_preds = calibration.run(lab, folds=a.folds)
    res.to_csv(a.data / "calibration.csv", index=False)
    pd.DataFrame(contested_preds).to_parquet(
        a.data / "contested_preds.parquet", index=False)

    banner("Section 9", "the same comparison across model families")
    fam = calibration.across_model_families(lab, folds=a.family_folds)
    fam.to_csv(a.data / "calibration_models.csv", index=False)
    print(f"\nwrote {a.data/'calibration.csv'}, "
          f"{a.data/'calibration_models.csv'}")
