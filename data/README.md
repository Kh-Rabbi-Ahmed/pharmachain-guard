# Data

The data are public and are not redistributed in this repository.

## Study B: USAID SCMS Delivery History (principal study)

- Source: USAID, Supply Chain Shipment Pricing Data (SCMS Delivery History Dataset), https://data.amerigeoss.org/dataset/supply-chain-shipment-pricing-data
- Expected file name: `SCMS_Delivery_History_Dataset.csv` (10,324 lines)
- Pass the path with `--data`, or set the environment variable `SCMS_CSV`.

## Study A: Global Supply Chain Disruption dataset (Kaggle)

- Source: https://www.kaggle.com/datasets/kuldeepjangra/global-supply-chain-disruption-dataset-20152026
- Required files: `weekly_route_operations.csv`, `trade_routes.csv`, `commodity_market.csv`, `country_metadata.csv`
- Pass the folder with the files as the first argument of `scripts/run_study_a.sh`, or set `SCM_DATA` (with a trailing slash).

## Synthetic data for tests

`tests/data/synthetic_scms.csv` has the same columns as the SCMS file and contains randomly generated values. It is used only by the tests and by the smoke run, and it reproduces no result of the article.
