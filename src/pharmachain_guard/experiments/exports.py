import json

import numpy as np

from .. import state
from ..conformal import interval_sets
from ..config import ALPHA, OUT, SEEDS_STAT, SPLIT_Q
from ..context import order_date
from ..state import STORE, experiment

ORDER_DATE_MODES = ["default", "minus60", "minus150", "vendor_median", "pq_date"]
PREDICTION_MODELS = [("full", "reg"), ("full", "clf"), ("xgb_hist", "reg"), ("xgb_hist", "clf"), ("logistic_hist", "clf")]


def split_labels(ctx):
    labels = np.full(len(ctx.df), "purged", dtype=object)
    labels[ctx.tr] = "train"
    labels[ctx.va] = "validation"
    labels[ctx.te] = "test"
    return labels


@experiment("Per-shipment tables: order dates, split labels, and test-period predictions")
def shipment_tables():
    ctx = state.BASE
    frame = ctx.df
    columns = ["src_row", "po", "vendor", "country", "mode", "group", "site", "sched", "deliv", "ref", "po_known", "delay", "delay_w", "late"]
    table = frame[columns].copy()
    table["split"] = split_labels(ctx)
    table.to_csv(f"{OUT}/shipments_default_split.csv", index=False)

    base = state.df0
    dates = base[["src_row", "po_date", "pq_date", "sched"]].copy()
    dates["order_date_recorded"] = base.po_date.notna() & (base.po_date < base.sched)
    for mode in ORDER_DATE_MODES:
        imputed, _ = order_date(base, mode)
        dates[f"order_date_{mode}"] = imputed
    dates.to_csv(f"{OUT}/order_dates.csv", index=False)

    first_test = frame.ref.iloc[ctx.te].min()
    definition = {
        "split_quantiles_of_order_date": list(SPLIT_Q),
        "train_end_order_date": str(frame.ref.quantile(SPLIT_Q[0])),
        "validation_end_order_date": str(frame.ref.quantile(SPLIT_Q[1])),
        "first_test_order_date": str(first_test),
        "purge_rule": "a training row needs a delivery date before the end of training; a validation row needs a delivery date before the end of validation",
        "target_winsorization_percentiles": [1, 99],
        "target_winsorization_fit_on": "training rows",
        "median_planned_lead_days_for_imputation": state.MED_LEAD,
        "order_date_rule": "recorded purchase-order date if it precedes the scheduled delivery date, otherwise the scheduled date minus the median planned lead time",
        "partition_sizes": {"train": int(len(ctx.tr)), "validation": int(len(ctx.va)), "test": int(len(ctx.te))},
        "seeds": state.R["config"]["seeds"],
        "seeds_statistics": state.R["config"]["seeds_stat"],
    }
    with open(f"{OUT}/split_definition.json", "w") as handle:
        json.dump(definition, handle, indent=1)

    test = table.iloc[ctx.te].reset_index(drop=True)
    for label, task in PREDICTION_MODELS:
        keys = [(label, task, s) for s in SEEDS_STAT if (label, task, s) in STORE]
        if keys:
            test[f"pred_{label}_{task}"] = np.mean([STORE[k][1] for k in keys], axis=0)
    for label in ["full", "xgb_hist"]:
        if (label, "reg", 0) in STORE:
            validation_pred, test_pred = STORE[(label, "reg", 0)]
            for method, (low, high) in interval_sets(ctx, validation_pred, test_pred, ALPHA).items():
                test[f"{label}_{method}_lower"] = low
                test[f"{label}_{method}_upper"] = high
    test.to_csv(f"{OUT}/test_predictions.csv", index=False)
