#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../studies/study_a"
export SCM_DATA="${1:?usage: scripts/run_study_a.sh path/to/dataset}"
export SCM_DATA="${SCM_DATA%/}/"
mkdir -p results/tables results/figures
python run_sk.py main
python run_nn.py main 0,1,2,3,4 reg,clf full,no_graph,no_temporal,no_fusion,mlp
python run_sk.py early
python run_nn.py early 0,1,2 reg,clf full,no_graph,no_temporal,no_fusion,mlp
FEATSET=all9 python run_sk.py main
FEATSET=all9 python run_nn.py main 0,1,2 reg,clf full,mlp
python tune_A.py
python calib.py
python calib_eval.py
python vsr.py
python chain.py
python diag_A.py
FEATSET=all9 python val_all9.py
python val_all9.py
python inclusion.py
python aggregate.py
python agg2.py
