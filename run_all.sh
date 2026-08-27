#!/usr/bin/env bash
# Reproduces the audit half of the paper, in order. CPU only, ~30 minutes.
# The image half (Section 9.2) needs a GPU -- see README.
set -euo pipefail
cd "$(dirname "$0")"

for s in scripts/0[1-9]_*.py; do
  echo
  echo "### $s"
  python "$s"
done

echo
echo "done. tables in data/, figures in figures/"
