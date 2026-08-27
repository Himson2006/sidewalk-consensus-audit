"""Features known at labelling time.

Everything a pipeline could see when the label was placed: type, severity, tags,
geometry, imagery age, and the labeller's track record. Review counts are
excluded -- they are the target. The labeller history is leave-one-out, so a
label never informs its own feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TOP_TAGS = 25


def build(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    d = d.copy()
    d["tags"] = d.tags.fillna("")
    X = pd.DataFrame(index=d.index)

    X["severity"] = pd.to_numeric(d.severity, errors="coerce")
    X["zoom"] = pd.to_numeric(d.zoom, errors="coerce")
    X["canvas_w"] = pd.to_numeric(d.canvas_width, errors="coerce")
    X["canvas_h"] = pd.to_numeric(d.canvas_height, errors="coerce")
    X["heading"] = pd.to_numeric(d.heading, errors="coerce")
    X["pitch"] = pd.to_numeric(d.pitch, errors="coerce")
    X["image_age"] = d.get("image_age_days", np.nan)
    X["label_age"] = d.get("label_age_days", np.nan)
    X["n_tags"] = d.tags.str.count(",").fillna(0) + (d.tags.str.len() > 2).astype(int)
    X["has_desc"] = d.description.notna().astype(int) if "description" in d else 0

    for c in ("label_type", "city"):
        X[c] = d[c].astype("category").cat.codes

    tags = d.tags.str.strip("[]").str.split(",").explode().str.strip()
    top = tags[tags.ne("")].value_counts().head(TOP_TAGS).index
    for t in top:
        X[f"tag_{t[:18]}"] = d.tags.str.contains(t, regex=False).astype(int)

    # Labeller history, leave-one-out so a label never informs its own feature.
    ok = (d.agree_count > d.disagree_count).astype(float)
    s = ok.groupby(d.user_id).transform("sum")
    n = ok.groupby(d.user_id).transform("size")
    X["labeller_n"] = n - 1
    X["labeller_rate"] = np.where(n > 1, (s - ok) / np.maximum(n - 1, 1), np.nan)

    y = (d.agree_count > d.disagree_count).astype(int)
    return X, y


def soft_target(d: pd.DataFrame) -> np.ndarray:
    """The agreement rate among reviewers who took a position."""
    return (d.agree_count
            / (d.agree_count + d.disagree_count).clip(lower=1)).to_numpy()
