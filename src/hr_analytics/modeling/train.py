"""Main training entrypoint for all models and artifacts."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import silhouette_score

from hr_analytics.config import settings
from hr_analytics.constants import TARGET_ATTRITION, TARGET_PERFORMANCE
from hr_analytics.data.loaders import add_synthetic_timeline, drop_non_informative_columns, load_hr_dataset
from hr_analytics.features.engineering import add_composite_features, add_risk_index
from hr_analytics.features.split import stratified_train_val_test
from hr_analytics.modeling.attrition import (
    predict_attrition_proba,
    train_and_evaluate_attrition,
    tune_attrition_model,
)
from hr_analytics.modeling.clustering import train_engagement_clustering
from hr_analytics.modeling.explainability import (
    save_attrition_shap_summary,
    save_cluster_surrogate_shap_summary,
    save_ridge_shap_summary,
)
from hr_analytics.modeling.performance import train_and_evaluate_ridge, tune_ridge
from hr_analytics.tracking.mlflow_utils import log_artifact_if_exists, log_metrics, log_params, setup_mlflow
from hr_analytics.utils.io import ensure_dir, save_joblib, save_json


def _prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    df = add_synthetic_timeline(df)
    df = add_composite_features(df)

    train_income_p25 = df["MonthlyIncome"].quantile(0.25)
    df = add_risk_index(df, income_threshold=float(train_income_p25))
    return df, float(train_income_p25)


def run_training_pipeline(output_dir: Path | None = None) -> dict[str, float]:
    output_dir = output_dir or settings.artifact_dir
    model_dir = settings.model_dir
    shap_dir = ensure_dir(output_dir / "shap")
    figures_dir = ensure_dir(output_dir / "figures")
    report_dir = ensure_dir(output_dir / "reports")
    ensure_dir(model_dir)

    raw_df = load_hr_dataset(settings.dataset_path)
    model_df = drop_non_informative_columns(raw_df)
    model_df, income_p25 = _prepare_data(model_df)

    model_df["AttritionBinary"] = (model_df[TARGET_ATTRITION] == "Yes").astype(int)

    splits = stratified_train_val_test(model_df, target_col=TARGET_ATTRITION)
    train_df = splits.train_df
    val_df = splits.val_df
    test_df = splits.test_df

    train_val = pd.concat([train_df, val_df], axis=0).reset_index(drop=True)

    attrition_features = [
        c
        for c in train_val.columns
        if c not in [TARGET_ATTRITION, TARGET_PERFORMANCE, "AttritionBinary", "SyntheticMonth"]
    ]
    X_train_attr = train_val[attrition_features]
    y_train_attr = train_val["AttritionBinary"]
    X_test_attr = test_df[attrition_features]
    y_test_attr = test_df["AttritionBinary"]

    setup_mlflow()
    with mlflow.start_run(run_name="full_training_pipeline"):
        mlflow.log_param("dataset_rows", len(model_df))
        mlflow.log_param("dataset_cols", model_df.shape[1])
        mlflow.log_param("attrition_rate", float(model_df["AttritionBinary"].mean()))
        mlflow.log_param("income_p25", float(income_p25))

        xgb_params = tune_attrition_model(X_train_attr, y_train_attr, model_name="xgboost", n_trials=50)
        lgbm_params = tune_attrition_model(X_train_attr, y_train_attr, model_name="lightgbm", n_trials=50)

        xgb_bundle = train_and_evaluate_attrition(
            X_train=X_train_attr,
            y_train=y_train_attr,
            X_test=X_test_attr,
            y_test=y_test_attr,
            model_name="xgboost",
            best_params=xgb_params,
        )
        lgbm_bundle = train_and_evaluate_attrition(
            X_train=X_train_attr,
            y_train=y_train_attr,
            X_test=X_test_attr,
            y_test=y_test_attr,
            model_name="lightgbm",
            best_params=lgbm_params,
        )

        selected_bundle = xgb_bundle if xgb_bundle.metrics["auc"] >= lgbm_bundle.metrics["auc"] else lgbm_bundle

        perf_features = [
            c
            for c in train_val.columns
            if c not in [TARGET_ATTRITION, TARGET_PERFORMANCE, "AttritionBinary", "SyntheticMonth"]
        ]
        X_train_perf = train_val[perf_features]
        y_train_perf = train_val[TARGET_PERFORMANCE]
        X_test_perf = test_df[perf_features]
        y_test_perf = test_df[TARGET_PERFORMANCE]

        ridge_params = tune_ridge(X_train_perf, y_train_perf, n_trials=50)
        ridge_bundle = train_and_evaluate_ridge(
            X_train=X_train_perf,
            y_train=y_train_perf,
            X_test=X_test_perf,
            y_test=y_test_perf,
            best_params=ridge_params,
        )

        cluster_bundle, cluster_labels = train_engagement_clustering(model_df, n_clusters=4)

        log_params("xgb", xgb_bundle.best_params)
        log_params("lgbm", lgbm_bundle.best_params)
        log_params("ridge", ridge_bundle.best_params)

        log_metrics("xgb", xgb_bundle.metrics)
        log_metrics("lgbm", lgbm_bundle.metrics)
        log_metrics("ridge", ridge_bundle.metrics)
        log_metrics(
            "cluster",
            {
                "silhouette": cluster_bundle.silhouette,
                "inertia": cluster_bundle.inertia,
            },
        )

        attrition_shap_png = shap_dir / "attrition_shap_summary.png"
        ridge_shap_png = shap_dir / "performance_shap_summary.png"
        cluster_shap_png = shap_dir / "cluster_shap_summary.png"

        save_attrition_shap_summary(selected_bundle, X_test_attr.head(300), attrition_shap_png)
        save_ridge_shap_summary(ridge_bundle.pipeline, X_test_perf.head(300), ridge_shap_png)
        save_cluster_surrogate_shap_summary(
            cluster_bundle.surrogate,
            model_df[cluster_bundle.cluster_columns].head(300),
            cluster_shap_png,
        )

        save_joblib(selected_bundle, model_dir / "attrition_model.joblib")
        save_joblib(ridge_bundle, model_dir / "performance_model.joblib")
        save_joblib(cluster_bundle, model_dir / "cluster_model.joblib")

        dashboard_df = model_df.copy()
        dashboard_df["AttritionProbability"] = predict_attrition_proba(
            selected_bundle, dashboard_df[attrition_features]
        )
        dashboard_df["PredictedPerformance"] = ridge_bundle.pipeline.predict(
            dashboard_df[perf_features]
        )
        dashboard_df["EngagementCluster"] = cluster_labels

        scaled = cluster_bundle.pipeline.named_steps["scaler"].transform(
            dashboard_df[cluster_bundle.cluster_columns]
        )
        pca_values = cluster_bundle.pca.transform(scaled)
        dashboard_df["PCA1"] = pca_values[:, 0]
        dashboard_df["PCA2"] = pca_values[:, 1]

        dash_path = output_dir / "dashboard_dataset.csv"
        ensure_dir(dash_path.parent)
        dashboard_df.to_csv(dash_path, index=False)

        summary = {
            "selected_attrition_model": selected_bundle.model_name,
            "xgb_auc": xgb_bundle.metrics["auc"],
            "lgbm_auc": lgbm_bundle.metrics["auc"],
            "ridge_rmse": ridge_bundle.metrics["rmse"],
            "cluster_silhouette": cluster_bundle.silhouette,
            "records": len(model_df),
        }
        save_json(summary, report_dir / "training_summary.json")

        log_artifact_if_exists(attrition_shap_png)
        log_artifact_if_exists(ridge_shap_png)
        log_artifact_if_exists(cluster_shap_png)
        log_artifact_if_exists(dash_path)
        log_artifact_if_exists(report_dir / "training_summary.json")

    return summary
