"""SHAP explainability helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import RegressorMixin

from hr_analytics.modeling.attrition import AttritionModelBundle
from hr_analytics.modeling.preprocessing import transform_with_preprocessor
from hr_analytics.utils.io import ensure_dir


def save_attrition_shap_summary(
    bundle: AttritionModelBundle,
    X_ref: pd.DataFrame,
    output_path: Path,
    max_display: int = 15,
) -> None:
    X_t = transform_with_preprocessor(X_ref, bundle.preprocessor)
    explainer = shap.TreeExplainer(bundle.model)
    shap_values = explainer.shap_values(X_t)

    ensure_dir(output_path.parent)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_t, show=False, max_display=max_display)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def compute_attrition_shap_for_row(bundle: AttritionModelBundle, X_row: pd.DataFrame) -> dict[str, float]:
    X_t = transform_with_preprocessor(X_row, bundle.preprocessor)
    explainer = shap.TreeExplainer(bundle.model)
    shap_values = explainer.shap_values(X_t)
    values = shap_values[0] if isinstance(shap_values, np.ndarray) else shap_values[0]
    return {col: float(val) for col, val in zip(X_t.columns, values)}


def save_ridge_shap_summary(
    model: RegressorMixin,
    X_ref: pd.DataFrame,
    output_path: Path,
    max_display: int = 15,
) -> None:
    transformed = model.named_steps["pre"].transform(X_ref)
    feature_names = model.named_steps["pre"].get_feature_names_out()
    X_df = pd.DataFrame(transformed, columns=feature_names)

    explainer = shap.LinearExplainer(model.named_steps["model"], X_df)
    shap_values = explainer.shap_values(X_df)

    ensure_dir(output_path.parent)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_df, show=False, max_display=max_display)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_cluster_surrogate_shap_summary(
    surrogate,
    X_ref: pd.DataFrame,
    output_path: Path,
    max_display: int = 15,
) -> None:
    explainer = shap.TreeExplainer(surrogate)
    shap_values = explainer.shap_values(X_ref)

    ensure_dir(output_path.parent)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_ref, show=False, max_display=max_display)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
