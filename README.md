# PharmaChain-Guard

Code, split definitions, random seeds, order-date imputation steps, per-shipment outputs, and results for the article

> PharmaChain-Guard: Calibrated Uncertainty and Hash-Chained Auditing for Pharmaceutical Supply Chain Risk Scoring

PharmaChain-Guard couples a graph and temporal risk predictor (a two-layer graph network over an entity graph and a GRU over the vendor history) with split-conformal prediction intervals, Platt-scaled probabilities, and a SHA-256 hash-chained scoring record that an auditor can replay.

## Repository layout

```
src/pharmachain_guard/    library and command line interface for the Study B analyses
    config.py             seeds, window, split quantiles, tuned baseline parameters, model configurations
    data.py               reading, column mapping, date parsing, delay and label
    context.py            order-date rules, purged chronological split, features, graph
    tabular.py, neural.py baselines and the graph-temporal network
    conformal.py          split, rolling, adaptive, and quantile-regression intervals; probabilities
    chain.py, audit.py    hash chain, scoring record, replay, tamper scenarios
    experiments/          one function per analysis
studies/study_b/          original Study B pipeline and baseline tuning
studies/study_a/          Study A pipeline, leakage audit, and variable-inclusion analysis
scripts/                  shell entry points
results/                  results of the reported runs
tests/                    unit tests and synthetic data
docs/reproducibility.md   split, seed, imputation, and output definitions
data/README.md            where to obtain the data
```

## Installation

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pip install networkx
```

The reported runs used Python 3.13, PyTorch 2.14.1 (CPU), XGBoost 3.4.1, scikit-learn 1.6.1, NumPy 2.4.6, and pandas 2.2.3 on a two-core Intel Xeon CPU at 2.20 GHz with 12 GB of memory. No GPU is needed.

## Data

The data are public and are not redistributed here; see `data/README.md`.

## Quick check

```
bash scripts/smoke_test.sh
```

runs the unit tests and a reduced run (two seeds, short training) on synthetic data. The synthetic run checks that the code executes and reproduces no number of the article.

## Reproducing Study B

```
bash scripts/run_study_b.sh /path/to/SCMS_Delivery_History_Dataset.csv
```

This runs the original pipeline, the baseline tuning, and all analyses of the revision. The analyses can also be run separately:

```
pharmachain-guard list
pharmachain-guard run --data SCMS_Delivery_History_Dataset.csv --out results/study_b_revision
pharmachain-guard run --data SCMS_Delivery_History_Dataset.csv --only seed_runs intervals_and_probabilities shipment_tables
```

Some analyses use the stored predictions of earlier ones: `bootstrap_holm`, `intervals_and_probabilities`, `replay_tamper_and_timing`, and `shipment_tables` need `seed_runs` in the same invocation.

## Reproducing Study A

```
bash scripts/run_study_a.sh /path/to/dataset
```

## Verifying a replay record on another machine

```
pharmachain-guard verify-replay --data SCMS_Delivery_History_Dataset.csv --artifacts results/study_b_revision/replay_artifacts --output replay_cross_runtime_result.json
```

recomputes every score, interval, probability, and digest of the stored records and reports the largest score difference against the tolerance of 0.001 days.

## Results included

| Folder | Content |
| --- | --- |
| `results/study_b_main/` | Principal Study B run (five seeds), leakage sensitivity, baseline tuning |
| `results/study_b_revision/` | Equal-history comparison, 20-seed statistics, intervals, probabilities, tamper study, order-date robustness, rolling origins, purchase-order diagnostics, and the replay record |
| `results/study_a/` | Study A runs, calibration, verifiable scoring, variable diagnostics, and the variable-inclusion analysis |

`docs/reproducibility.md` lists the definition of every output file.

## Tests

```
python -m pytest -q
```

The tests cover the hash chain and its tamper behavior, the conformal quantile and its coverage under exchangeability, the order-date rules, the purged split, the grouped split, and the replay audit. The replay tests need PyTorch.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
