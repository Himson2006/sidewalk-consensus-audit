#!/usr/bin/env python3
"""Per-label disagreement targets for the crop replication. Section 9.2."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import parser  # noqa: E402
from audit.image import targets  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "01_targets.py"
    targets.main()
