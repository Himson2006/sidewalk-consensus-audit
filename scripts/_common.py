"""Shared argument handling for the entry points."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit import paths  # noqa: E402


def parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--data", type=Path, default=paths.DATA,
                    help="where intermediate tables live")
    return ap


def banner(section: str, title: str) -> None:
    print(f"\n{'=' * 70}\n{section}  {title}\n{'=' * 70}")
