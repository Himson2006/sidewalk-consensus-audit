"""Build the analysis tables from the raw city exports.

One table of reviewed labels with both measures attached, and one of individual
reviews. Sections 3, 4 and 7 use the first; Sections 5 and 6 need the second,
since per-reviewer records are what make the separation identifiable at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import keys, measures


def load_raw(raw: Path, log=print) -> pd.DataFrame:
    """Concatenate the per-city CSVs, tagging each row with its city."""
    files = sorted(raw.glob("*.csv"))
    if not files:
        raise SystemExit(f"no CSVs in {raw}; run the fetch step first")
    parts = []
    for f in files:
        d = pd.read_csv(f, low_memory=False)
        d["city"] = f.stem
        parts.append(d)
        log(f"  {f.stem:12s} {len(d):>8,} labels")
    return pd.concat(parts, ignore_index=True)


def build_labels(raw: Path, min_val: int = measures.MIN_REVIEWS,
                 as_of=measures.AS_OF, log=print) -> pd.DataFrame:
    return keys.add_uid(
        measures.add_measures(load_raw(raw, log), min_val, as_of))


def explode_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (label, reviewer).

    `validations` is a JSON array of reviewer records in sequence. That allows
    two things the counts do not: separating an unsure-prone reviewer from a
    genuinely unclear label, and comparing a label's first reviews to its later
    ones. Array position becomes `vote_index`; Section 6 checks it is really
    chronological before treating it as time.
    """
    rows = []
    for lid, city, raw in zip(df.label_id, df.city, df.validations):
        if not isinstance(raw, str) or len(raw) < 5:
            continue
        try:
            arr = json.loads(raw)
        except Exception:
            continue
        for i, v in enumerate(arr):
            rows.append({"label_id": lid, "city": city, "vote_index": i,
                         "validator_id": v.get("user_id"),
                         "vote": v.get("validation")})
    return keys.add_uid(pd.DataFrame(rows))
