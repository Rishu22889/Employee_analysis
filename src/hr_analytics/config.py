"""Runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    app_name: str = _env("APP_NAME", "HR Analytics Platform")
    app_host: str = _env("APP_HOST", "0.0.0.0")
    app_port: int = int(_env("APP_PORT", "8000"))

    secret_key: str = _env("SECRET_KEY", "change-me")
    token_expire_minutes: int = int(_env("ACCESS_TOKEN_EXPIRE_MINUTES", "120"))

    database_url: str = _env(
        "DATABASE_URL", "sqlite:///./artifacts/hr_analytics_local.db"
    )
    redis_url: str = _env("REDIS_URL", "redis://localhost:6379/0")

    dataset_path: Path = Path(
        _env(
            "DATASET_PATH",
            "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        )
    )
    mlflow_tracking_uri: str = _env("MLFLOW_TRACKING_URI", "file:./mlruns")
    model_dir: Path = Path(_env("MODEL_DIR", "artifacts/models"))
    artifact_dir: Path = Path(_env("ARTIFACT_DIR", "artifacts"))

    default_username: str = _env("DEFAULT_USERNAME", "admin")
    default_password: str = _env("DEFAULT_PASSWORD", "admin123")


settings = Settings()
