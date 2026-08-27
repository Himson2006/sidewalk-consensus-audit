#!/usr/bin/env python3
"""The four training regimes, on crops. Section 9.2, Table 6."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from audit.image import experiment  # noqa: E402

if __name__ == "__main__":
    experiment.main()
