"""Attrition model training with XGBoost and LightGBM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from hr_analytics.constants import HIGH_CARDINALITY_COLS
from hr_analytics.modeling.preprocessing import fit_preprocessor, transform_with_preprocessor


@dataclass
class AttritionModelBundle:
    model_name: str
    model: Any
    preprocessor: Any
    feature_columns: list[str]
    threshold: float
    metrics: dict[str, float]
    best_params: dict[str, Any]


def _make_xgb(params: dict[str, Any], scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=int(params.get("n_estimators", 300)),
        max_depth=int(params.get("max_depth", 5)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        subsample=float(params.get("subsample", 0.9)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        min_child_weight=float(params.get("min_child_weight", 1.0)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        reg_alpha=float(params.get("reg_alpha", 0.0)),
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
    )


def _make_lgbm(params: dict[str, Any], scale_pos_weight: float) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=int(params.get("n_estimators", 300)),
        max_depth=int(params.get("max_depth", -1)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        num_leaves=int(params.get("num_leaves", 31)),
        subsample=float(params.get("subsample", 0.9)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        reg_alpha=float(params.get("reg_alpha", 0.0)),
        random_state=42,
        n_jobs=-1,
        class_weight=None,
        scale_pos_weight=scale_pos_weight,
        verbose=-1,
    )


def _search_space(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    common = {
        "n_estimators": trial.suggest_int("n_estimators", 150, 500),
        "learning_rate": trial.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    }
    if model_name == "xgboost":
        common["max_depth"] = trial.suggest_int("max_depth", 3, 8)
        common["min_child_weight"] = trial.suggest_float("min_child_weight", 1, 8)
    else:
        common["max_depth"] = trial.suggest_int("max_depth", 3, 12)
        common["num_leaves"] = trial.suggest_int("num_leaves", 16, 128)
    return common


def _build_model(model_name: str, params: dict[str, Any], scale_pos_weight: float):
    if model_name == "xgboost":
        return _make_xgb(params, scale_pos_weight)
    if model_name == "lightgbm":
        return _make_lgbm(params, scale_pos_weight)
    raise ValueError(f"Unsupported model name: {model_name}")


def tune_attrition_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    n_trials: int = 50,
) -> dict[str, Any]:
    y_bin = y_train.astype(int)
    pos = float(y_bin.sum())
    neg = float(len(y_bin) - pos)
    scale_pos_weight = neg / max(pos, 1.0)

    def objective(trial: optuna.Trial) -> float:
        params = _search_space(trial, model_name)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        aucs: list[float] = []

        for tr_idx, va_idx in skf.split(X_train, y_bin):
            X_tr = X_train.iloc[tr_idx].reset_index(drop=True)
            y_tr = y_bin.iloc[tr_idx].reset_index(drop=True)
            X_va = X_train.iloc[va_idx].reset_index(drop=True)
            y_va = y_bin.iloc[va_idx].reset_index(drop=True)

            pre, X_tr_t = fit_preprocessor(X_tr, y_tr, HIGH_CARDINALITY_COLS)
            X_va_t = transform_with_preprocessor(X_va, pre)

            smote = SMOTE(random_state=42)
            X_res, y_res = smote.fit_resample(X_tr_t, y_tr)

            model = _build_model(model_name, params, scale_pos_weight)
            model.fit(X_res, y_res)
            proba = model.predict_proba(X_va_t)[:, 1]
            aucs.append(roc_auc_score(y_va, proba))

        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def train_and_evaluate_attrition(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    best_params: dict[str, Any],
) -> AttritionModelBundle:
    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    scale_pos_weight = neg / max(pos, 1.0)

    pre, X_train_t = fit_preprocessor(X_train, y_train, HIGH_CARDINALITY_COLS)
    X_test_t = transform_with_preprocessor(X_test, pre)

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_t, y_train)

    model = _build_model(model_name, best_params, scale_pos_weight)
    model.fit(X_res, y_res)

    proba = model.predict_proba(X_test_t)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "auc": float(roc_auc_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
    }

    return AttritionModelBundle(
        model_name=model_name,
        model=model,
        preprocessor=pre,
        feature_columns=list(X_train_t.columns),
        threshold=0.5,
        metrics=metrics,
        best_params=best_params,
    )


def predict_attrition_proba(bundle: AttritionModelBundle, X: pd.DataFrame) -> np.ndarray:
    X_t = transform_with_preprocessor(X, bundle.preprocessor)
    return bundle.model.predict_proba(X_t)[:, 1]
