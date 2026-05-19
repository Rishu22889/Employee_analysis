"""Reusable preprocessing for tabular models."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from hr_analytics.encoding.target_encoder import OOFMeanTargetEncoder


@dataclass
class TabularPreprocessor:
    high_card_cols: list[str]
    low_card_cols: list[str]
    numeric_cols: list[str]
    onehot_columns: list[str]
    target_encoder: OOFMeanTargetEncoder


def _split_columns(df: pd.DataFrame, high_card_cols: list[str]) -> tuple[list[str], list[str]]:
    cat_cols = [c for c in df.columns if df[c].dtype == "object"]
    low_card = [c for c in cat_cols if c not in high_card_cols]
    numeric = [c for c in df.columns if c not in cat_cols]
    return low_card, numeric


def fit_preprocessor(
    X: pd.DataFrame,
    y: pd.Series,
    high_card_cols: list[str],
) -> tuple[TabularPreprocessor, pd.DataFrame]:
    X = X.copy()
    high = [c for c in high_card_cols if c in X.columns]
    low_card, numeric = _split_columns(X, high)

    te = OOFMeanTargetEncoder(cols=high, n_splits=5, random_state=42)
    te_oof = te.fit_transform_oof(X[high], y) if high else pd.DataFrame(index=X.index)

    low_df = pd.get_dummies(X[low_card], drop_first=False) if low_card else pd.DataFrame(index=X.index)
    numeric_df = X[numeric].astype(float)

    transformed = pd.concat([numeric_df, te_oof, low_df], axis=1)
    transformed = transformed.fillna(0.0)

    pre = TabularPreprocessor(
        high_card_cols=high,
        low_card_cols=low_card,
        numeric_cols=numeric,
        onehot_columns=list(low_df.columns),
        target_encoder=te,
    )
    return pre, transformed


def transform_with_preprocessor(X: pd.DataFrame, pre: TabularPreprocessor) -> pd.DataFrame:
    X = X.copy()

    te_df = (
        pre.target_encoder.transform(X[pre.high_card_cols])
        if pre.high_card_cols
        else pd.DataFrame(index=X.index)
    )

    low_df = (
        pd.get_dummies(X[pre.low_card_cols], drop_first=False)
        if pre.low_card_cols
        else pd.DataFrame(index=X.index)
    )
    low_df = low_df.reindex(columns=pre.onehot_columns, fill_value=0)

    numeric_df = X[pre.numeric_cols].astype(float)
    transformed = pd.concat([numeric_df, te_df, low_df], axis=1)
    transformed = transformed.fillna(0.0)
    return transformed
