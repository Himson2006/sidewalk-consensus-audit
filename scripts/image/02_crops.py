#!/usr/bin/env python3
"""Fetch the published label crops and join them to the targets. Section 9.2."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from audit.image import crops  # noqa: E402

if __name__ == "__main__":
    crops.main()
