"""Performance rating model (Ridge regression)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class PerformanceModelBundle:
    pipeline: Any
    metrics: dict[str, float]
    best_params: dict[str, Any]


def build_pipeline(X: pd.DataFrame, alpha: float) -> Pipeline:
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    return Pipeline(
        steps=[
            ("pre", pre),
            ("model", Ridge(alpha=alpha, random_state=42)),
        ]
    )


def tune_ridge(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 50) -> dict[str, Any]:
    def objective(trial: optuna.Trial) -> float:
        alpha = trial.suggest_float("alpha", 1e-3, 100.0, log=True)
        pipe = build_pipeline(X_train, alpha=alpha)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_squared_error")
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def train_and_evaluate_ridge(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_params: dict[str, Any],
) -> PerformanceModelBundle:
    pipe = build_pipeline(X_train, alpha=float(best_params.get("alpha", 1.0)))
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
    }

    return PerformanceModelBundle(pipeline=pipe, metrics=metrics, best_params=best_params)
