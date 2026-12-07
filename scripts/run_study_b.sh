#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SCMS_CSV="${1:?usage: scripts/run_study_b.sh path/to/SCMS_Delivery_History_Dataset.csv}"
python studies/study_b/main_pipeline.py
python studies/study_b/baseline_tuning.py
pharmachain-guard run --data "$SCMS_CSV" --out results/study_b_revision
