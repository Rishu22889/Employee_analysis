"""MLflow helper utilities."""

from __future__ import annotations

from pathlib import Path

import mlflow

from hr_analytics.config import settings


def setup_mlflow(experiment_name: str = "hr_analytics") -> None:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_metrics(prefix: str, metrics: dict[str, float]) -> None:
    for k, v in metrics.items():
        mlflow.log_metric(f"{prefix}_{k}", float(v))


def log_params(prefix: str, params: dict[str, object]) -> None:
    for k, v in params.items():
        mlflow.log_param(f"{prefix}_{k}", v)


def log_artifact_if_exists(path: Path) -> None:
    if path.exists():
        mlflow.log_artifact(str(path))
