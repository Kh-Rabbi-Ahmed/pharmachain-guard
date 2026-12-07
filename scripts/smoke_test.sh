#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -q
pharmachain-guard run --data tests/data/synthetic_scms.csv --out results/smoke --quick
