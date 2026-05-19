"""CLI script for full training pipeline."""

from __future__ import annotations

from hr_analytics.modeling.train import run_training_pipeline


if __name__ == "__main__":
    metrics = run_training_pipeline()
    print("Training completed")
    for key, value in metrics.items():
        print(f"{key}: {value}")
