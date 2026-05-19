"""Prediction service wrapping model artifacts."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from hr_analytics.api.schemas import EmployeeInput
from hr_analytics.config import settings
from hr_analytics.features.engineering import add_composite_features, add_risk_index
from hr_analytics.modeling.attrition import AttritionModelBundle, predict_attrition_proba
from hr_analytics.modeling.clustering import ClusterBundle
from hr_analytics.modeling.performance import PerformanceModelBundle
from hr_analytics.utils.io import load_joblib


class ModelService:
    def __init__(self) -> None:
        self.attrition_bundle: AttritionModelBundle = load_joblib(
            settings.model_dir / "attrition_model.joblib"
        )
        self.performance_bundle: PerformanceModelBundle = load_joblib(
            settings.model_dir / "performance_model.joblib"
        )
        self.cluster_bundle: ClusterBundle = load_joblib(settings.model_dir / "cluster_model.joblib")

    def _to_feature_frame(self, employee: EmployeeInput) -> pd.DataFrame:
        data = employee.model_dump()
        df = pd.DataFrame([data])
        df = add_composite_features(df)

        income_threshold = float(df["MonthlyIncome"].quantile(0.25))
        df = add_risk_index(df, income_threshold=income_threshold)
        return df

    def predict_all(self, employee: EmployeeInput) -> dict:
        df = self._to_feature_frame(employee)

        attrition_features = self.attrition_bundle.preprocessor.numeric_cols + self.attrition_bundle.preprocessor.low_card_cols + self.attrition_bundle.preprocessor.high_card_cols
        attrition_features = [c for c in attrition_features if c in df.columns]

        attrition_prob = float(
            predict_attrition_proba(self.attrition_bundle, df[attrition_features])[0]
        )
        predicted_attrition = int(attrition_prob >= self.attrition_bundle.threshold)

        performance_pred = float(self.performance_bundle.pipeline.predict(df)[0])

        cluster_cols = self.cluster_bundle.cluster_columns
        engagement_cluster = int(self.cluster_bundle.pipeline.predict(df[cluster_cols])[0])

        risk_index = float(df["RiskIndex"].iloc[0])
        high_risk = int(df["HighRisk"].iloc[0])

        recommendation = self._recommendation(attrition_prob, risk_index, performance_pred)

        return {
            "attrition_probability": attrition_prob,
            "predicted_attrition": predicted_attrition,
            "risk_index": risk_index,
            "high_risk": high_risk,
            "recommendation": recommendation,
            "predicted_performance_rating": performance_pred,
            "engagement_cluster": engagement_cluster,
        }

    @staticmethod
    def _recommendation(attrition_prob: float, risk_index: float, performance_pred: float) -> str:
        if attrition_prob >= 0.6 and risk_index >= 0.6:
            return "High urgency: retention interview, workload rebalance, and compensation review."
        if attrition_prob >= 0.45:
            return "Medium risk: manager check-in and targeted engagement plan within 30 days."
        if performance_pred < 3.2:
            return "Development focus: assign mentor and quarterly learning goals."
        return "Stable: maintain recognition cadence and monitor quarterly."


@lru_cache(maxsize=1)
def get_model_service() -> ModelService:
    return ModelService()
