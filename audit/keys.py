"""The label key.

`label_id` is assigned per deployment, so it is unique only within a city:
34,753 ids in our pull appear in two or more. Id 8 is a CurbRamp in Amsterdam,
a CurbRamp in Newberg and a Crosswalk in Taipei. Key on the bare id and you
fuse them into one pseudo-label.

Everything uses `uid`. The exception is Section 5's pooled contrast, which
refits on the bare id to show what that costs.
"""

from __future__ import annotations

import pandas as pd

UID = "uid"
POOLED = "label_id"


def add_uid(d: pd.DataFrame) -> pd.DataFrame:
    """Attach the city-scoped label key."""
    if "city" not in d.columns:
        raise ValueError("frame has no `city` column; cannot build a safe key")
    d = d.copy()
    d[UID] = d.city.astype(str) + ":" + d.label_id.astype(str)
    return d
