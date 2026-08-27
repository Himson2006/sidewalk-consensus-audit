"""Pull the raw label export from each city deployment.

Each city runs its own server and exposes the same v3 endpoint. Files are
cached, so a rerun retries only what failed.

The deployments are live: a fresh pull returns more than the paper's, which
came from 2026-08-05.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

# Verified live 2026-08. Others exist; pass your own list to fetch_all.
CITIES = ["seattle", "columbus", "chicago", "cdmx", "spgg", "newberg",
          "oradell", "pittsburgh", "amsterdam", "zurich", "taipei", "burnaby"]

URL = ("https://sidewalk-{city}.cs.washington.edu/v3/api/rawLabels"
       "?filetype=csv")

MIN_BYTES = 1000


def fetch_city(city: str, dest: Path, timeout: int = 300, log=print) -> bool:
    out = dest / f"{city}.csv"
    if out.exists() and out.stat().st_size > MIN_BYTES:
        log(f"  {city:12s} cached ({out.stat().st_size/1e6:.1f} MB)")
        return True
    try:
        t0 = time.time()
        req = urllib.request.Request(
            URL.format(city=city),
            headers={"User-Agent": "research-script/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        if len(data) < MIN_BYTES:
            log(f"  {city:12s} FAILED (response only {len(data)} bytes)")
            return False
        out.write_bytes(data)
        log(f"  {city:12s} {len(data)/1e6:6.1f} MB  ({time.time()-t0:.0f}s)")
        return True
    except Exception as e:
        log(f"  {city:12s} FAILED ({type(e).__name__}: {e})")
        return False


def fetch_all(cities: list[str], dest: Path, log=print) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    log(f"downloading {len(cities)} cities -> {dest}")
    ok = [c for c in cities if fetch_city(c, dest, log=log)]
    total = sum(f.stat().st_size for f in dest.glob("*.csv"))
    log(f"\n{len(ok)}/{len(cities)} cities, {total/1e6:.0f} MB on disk")
    if len(ok) < len(cities):
        log("re-run to retry failures; existing files are reused")
    return ok
