#!/usr/bin/env python3
"""Pull the raw label export from each city deployment."""
from _common import parser, paths
from audit import fetch

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--cities", nargs="*", default=fetch.CITIES)
    a = ap.parse_args()
    fetch.fetch_all(a.cities, a.data / "raw")
