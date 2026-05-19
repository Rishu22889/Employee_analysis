"""Data split helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class AttritionSplits:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame


def stratified_train_val_test(
    df: pd.DataFrame,
    target_col: str,
    random_state: int = 42,
) -> AttritionSplits:
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=random_state,
        stratify=df[target_col],
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_df[target_col],
    )

    return AttritionSplits(train_df=train_df, val_df=val_df, test_df=test_df)
