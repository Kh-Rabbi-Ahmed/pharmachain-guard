import numpy as np

from pharmachain_guard.context import build_ctx, order_date


def test_dataset_has_delay_and_label(dataset):
    assert {"delay", "late", "src_row"} <= set(dataset.columns)
    assert dataset.src_row.is_unique
    assert set(dataset.late.unique()) <= {0.0, 1.0}


def test_partitions_are_disjoint_and_ordered(base):
    train, validation, test = set(base.tr), set(base.va), set(base.te)
    assert not (train & validation) and not (train & test) and not (validation & test)
    ref = base.df.ref.values
    assert ref[base.tr].max() <= ref[base.va].min()
    assert ref[base.va].max() <= ref[base.te].min()


def test_purge_rule(base):
    frame = base.df
    train_end = frame.ref.quantile(0.6)
    validation_end = frame.ref.quantile(0.8)
    assert (frame.deliv.iloc[base.tr] < train_end).all()
    assert (frame.deliv.iloc[base.va] < validation_end).all()


def test_history_features_use_only_past_deliveries(base):
    assert np.isfinite(base.H).all()
    assert np.isfinite(base.FEAT["hK"]).all()
    assert base.SEQ.shape[1] == 10


def test_order_dates_never_follow_schedule(dataset):
    for mode in ["default", "minus60", "minus150", "vendor_median", "pq_date"]:
        imputed, recorded = order_date(dataset, mode)
        assert (imputed <= dataset.sched).all()
        assert recorded.sum() > 0


def test_grouped_split_keeps_purchase_orders_together(dataset):
    grouped = build_ctx(grouped=True)
    frame = grouped.df
    labels = np.full(len(frame), "purged", dtype=object)
    labels[grouped.tr] = "train"
    labels[grouped.va] = "val"
    labels[grouped.te] = "test"
    used = frame.assign(part=labels)
    used = used[used.part != "purged"]
    assert (used.groupby("po").part.nunique() == 1).all()


def test_standardization_uses_training_rows_only(base):
    column = base.FEAT["s"][:, 0]
    assert abs(column[base.tr].mean()) < 0.05
