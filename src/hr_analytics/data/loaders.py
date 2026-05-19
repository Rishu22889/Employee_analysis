"""Dataset loaders and basic cleanup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hr_analytics.constants import CONSTANT_COLUMNS, ID_COLUMNS


def load_hr_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalize UTF-8 BOM if present in source files.
    if "\ufeffAge" in df.columns:
        df = df.rename(columns={"\ufeffAge": "Age"})
    return df


def drop_non_informative_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = [c for c in CONSTANT_COLUMNS + ID_COLUMNS if c in df.columns]
    return df.drop(columns=cols_to_drop)


def compute_iqr_outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=np.number)
    rows: list[dict[str, float | str]] = []
    for col in numeric.columns:
        q1 = numeric[col].quantile(0.25)
        q3 = numeric[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            outliers = 0
            pct = 0.0
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask = (numeric[col] < lower) | (numeric[col] > upper)
            outliers = int(mask.sum())
            pct = float(mask.mean() * 100)
        rows.append({"feature": col, "outlier_count": outliers, "outlier_pct": pct})
    return pd.DataFrame(rows).sort_values("outlier_count", ascending=False)


def add_synthetic_timeline(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "EmployeeNumber" in out.columns:
        rank = out["EmployeeNumber"].rank(method="dense").astype(int)
    else:
        rank = pd.Series(range(1, len(out) + 1), index=out.index)
    base = pd.Timestamp("2021-01-01")
    out["SyntheticMonth"] = [base + pd.DateOffset(months=int(i % 48)) for i in rank]
    return out
