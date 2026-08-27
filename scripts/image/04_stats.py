#!/usr/bin/env python3
"""Paired intervals for the image comparison. Section 9.2."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from audit.image import stats  # noqa: E402

if __name__ == "__main__":
    stats.main()
