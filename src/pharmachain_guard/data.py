import os
import re

import numpy as np
import pandas as pd

from . import state
from .config import ALIAS, CATEGORICAL_COLUMNS, DATE_COLUMNS, NUMERIC_COLUMNS, REQUIRED


def read_csv(path):
    for encoding in ["utf-8", "latin-1", "cp1252"]:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"could not read {path}")


def normalize_name(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def map_columns(columns):
    mapping = {}
    for key, candidates in ALIAS.items():
        hit = [c for c in columns if c in candidates] or [
            c for c in columns if any(c.startswith(x) for x in candidates)
        ]
        mapping[key] = hit[0] if hit else None
    missing = [k for k in REQUIRED if mapping[k] is None]
    if missing:
        raise SystemExit(f"required columns not found: {missing}; columns in file: {list(columns)}")
    return mapping


def parse_dates(series):
    parsed = pd.to_datetime(series, format="%d-%b-%y", errors="coerce")
    if parsed.isna().mean() > 0.9:
        parsed = pd.to_datetime(series, errors="coerce")
    return parsed


def prepare(path=None):
    path = path or os.environ.get("SCMS_CSV", "SCMS_Delivery_History_Dataset.csv")
    raw = read_csv(path)
    raw.columns = [normalize_name(c) for c in raw.columns]
    mapping = map_columns(list(raw.columns))
    df = pd.DataFrame({k: (raw[v] if v else np.nan) for k, v in mapping.items()})
    df["src_row"] = np.arange(len(df))
    for key in DATE_COLUMNS:
        df[key] = parse_dates(df[key])
    for key in NUMERIC_COLUMNS:
        df[key] = pd.to_numeric(df[key], errors="coerce")
    for key in CATEGORICAL_COLUMNS:
        df[key] = df[key].astype(str).str.strip().replace({"nan": "unknown", "None": "unknown", "": "unknown"})
    state.R["data"] = {"rows_in_file": int(len(df)), "column_mapping": mapping}
    base = df.dropna(subset=["sched", "deliv"]).reset_index(drop=True)
    base["delay"] = (base.deliv - base.sched).dt.days.astype(float)
    base["late"] = (base.delay > 0).astype(float)
    lead = (base.sched - base.po_date).dt.days
    state.MED_LEAD = float(lead[lead > 0].median())
    state.df0 = base
    return base
