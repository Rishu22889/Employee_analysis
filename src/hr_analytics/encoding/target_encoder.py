"""OOF target encoder for high-cardinality categoricals."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import StratifiedKFold


@dataclass
class TargetEncodingModel:
    mappings: dict[str, dict[str, float]]
    global_mean: float


class OOFMeanTargetEncoder:
    """Out-of-fold mean target encoding with smoothing-free global fallback."""

    def __init__(self, cols: list[str], n_splits: int = 5, random_state: int = 42):
        self.cols = cols
        self.n_splits = n_splits
        self.random_state = random_state
        self.model_: TargetEncodingModel | None = None

    def fit_transform_oof(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        X = X.copy()
        y = y.reset_index(drop=True)
        X = X.reset_index(drop=True)

        global_mean = float(y.mean())
        out = pd.DataFrame(index=X.index)

        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        for col in self.cols:
            enc = pd.Series(index=X.index, dtype=float)
            for tr_idx, va_idx in skf.split(X, y):
                means = y.iloc[tr_idx].groupby(X.iloc[tr_idx][col]).mean()
                enc.iloc[va_idx] = X.iloc[va_idx][col].map(means).fillna(global_mean)
            out[f"te_{col}"] = enc.fillna(global_mean)

        self.fit(X, y)
        return out

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "OOFMeanTargetEncoder":
        global_mean = float(y.mean())
        mappings: dict[str, dict[str, float]] = {}

        for col in self.cols:
            means = y.groupby(X[col]).mean().to_dict()
            mappings[col] = {str(k): float(v) for k, v in means.items()}

        self.model_ = TargetEncodingModel(mappings=mappings, global_mean=global_mean)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.model_ is None:
            raise RuntimeError("Encoder must be fitted before transform.")

        out = pd.DataFrame(index=X.index)
        for col in self.cols:
            mapping = self.model_.mappings.get(col, {})
            out[f"te_{col}"] = (
                X[col].astype(str).map(mapping).fillna(self.model_.global_mean).astype(float)
            )
        return out
