# Reproducibility reference

## Partitions (Study B)

| Item | Definition |
| --- | --- |
| Rows | Lines with both a scheduled and a delivered date (the file has 10,324 lines) |
| Order date | The recorded purchase-order date when it precedes the scheduled delivery date, otherwise the scheduled date minus the median planned lead time (`MED_LEAD`, the median of the positive differences between scheduled date and purchase-order date) |
| Alternatives | Scheduled date minus 60 or 150 days (`minus60`, `minus150`), vendor median lead time (`vendor_median`), date of the first price quotation (`pq_date`), the subset with a recorded order date (`subset="recorded"`), and a split grouped by purchase order (`grouped=True`) |
| Ordering | Rows are sorted by order date |
| Cut points | Quantiles 0.6 and 0.8 of the order date (`SPLIT_Q` in `config.py`) |
| Train | Order date before the first cut point and delivery before the first cut point |
| Validation | Order date between the cut points and delivery before the second cut point |
| Test | Order date at or after the second cut point |
| Purged | All other rows |
| Expected sizes | 5,908 / 1,648 / 2,065 (train / validation / test) |

The cut dates, the partition sizes, and the seeds are written to `split_definition.json`; the label of every shipment is written to `shipments_default_split.csv`; the order date of every shipment under every rule is written to `order_dates.csv`.

## Target and features

- Delay: delivered date minus scheduled date, in days. Late: delay greater than zero.
- Regression target: the delay winsorized at the 1st and 99th percentiles of the training rows.
- History features: for each of four entity groups (vendor, destination country, manufacturing site, vendor-country lane), the number of deliveries, the late rate, and the mean delay in the 180 days before the order date, using only shipments delivered before the order date, shrunk toward the training mean with a prior weight of 5.
- Sequence input: the last `K = 10` shipments of the same vendor delivered before the order date.
- Categorical levels with fewer than 30 training rows are merged into `other`. All scalers are fitted on the training rows.
- Graph: nodes are destination countries, vendors, and manufacturing sites; edges come from the co-occurrence in training shipments.

## Seeds

| Use | Seeds |
| --- | --- |
| Tables with mean and standard deviation | 0, 1, 2, 3, 4 |
| Seed statistics, ensembles, intervals, probabilities | 0 to 19 |
| Paired bootstrap | 2,000 resamples, generator seed 0 |
| Replay audit and cross-runtime test | seed 0 |

The neural models use early stopping on the validation loss with a patience of 10 epochs and at most 100 epochs, a batch size of 128, and the Adam optimizer with a learning rate of 0.001.

## Outputs of `pharmachain-guard run`

| File | Content |
| --- | --- |
| `r0_reproduction_check.csv` | Two-seed check of the principal models |
| `r1_equal_history_tabular.csv`, `r1_equal_history_neural.csv`, `r1_nn_tuning_grid.csv` | Equal-history comparison and neural tuning |
| `r1_k_sweep.csv`, `r1_architectures.csv` | Window length, temporal encoders, and graph variants |
| `r4_all_seeds.csv`, `r4_seed_statistics.csv`, `r4_bootstrap_holm.csv` | Twenty-seed results, confidence intervals, bootstrap, Welch tests, Hedges g, Holm correction |
| `r6_intervals.csv`, `r7_group_coverage.csv` | Static, rolling, adaptive, and quantile-regression intervals and coverage by group |
| `r8_probabilities.csv`, `x2_probability_calibration.csv`, `r_epistemic.csv` | Probabilities, Platt scaling, seed disagreement |
| `r9_replay_tamper.csv`, `r9_replay_timing.csv`, `r9_replay_numeric_repro.csv`, `replay_artifacts/` | Tamper study, timing, numerical reproducibility, and the stored record and weights |
| `r5_rolling_origin.csv`, `r2_order_date_robustness.csv`, `r3_targets.csv` | Rolling origins, order-date rules and grouped split, target definitions |
| `x1_po_diagnostics.json`, `x1_grouped_split_check.json` | Purchase-order diagnostics |
| `shipments_default_split.csv`, `order_dates.csv`, `split_definition.json`, `test_predictions.csv` | Per-shipment split labels, order dates, and test-period predictions with intervals |
| `results.json` | Configuration, partition sizes, hardware, and the list of failed experiments |

## Replay record

`results/study_b_revision/replay_artifacts/record_full_seed0.json` holds the 2,065 hash-chained scoring records of the test period (score, interval, probability, input digest, model digest, calibration-state digest, and chain hash), the anchored head, and the recorded environment. `full_seed0.pt` and `full_seed0_norm.json` hold the weights and the target normalization of the scored model. On another machine, run

```
pharmachain-guard verify-replay --data SCMS_Delivery_History_Dataset.csv --artifacts results/study_b_revision/replay_artifacts --output replay_cross_runtime_result.json
```

to recompute every score, interval, probability, and digest and to report the largest score difference against the tolerance of 0.001 days.
