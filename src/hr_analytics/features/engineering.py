"""Feature engineering functions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_composite_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["EngagementScore"] = (
        out["JobSatisfaction"] + out["EnvironmentSatisfaction"] + out["RelationshipSatisfaction"]
    ) / 3.0

    tenure_ratio = np.divide(
        out["YearsAtCompany"],
        out["Age"],
        out=np.zeros(len(out), dtype=float),
        where=out["Age"] != 0,
    )
    out["TenureRatio"] = np.clip(tenure_ratio, a_min=0, a_max=np.inf)

    out["PromotionLag"] = (out["YearsAtCompany"] - out["YearsSinceLastPromotion"]).clip(lower=0)
    return out


def add_risk_index(
    df: pd.DataFrame,
    income_threshold: float,
    satisfaction_threshold: float = 2.0,
) -> pd.DataFrame:
    out = df.copy()
    out["OvertimeFlag"] = (out["OverTime"] == "Yes").astype(int)
    out["LowSatisfactionFlag"] = (out["EngagementScore"] <= satisfaction_threshold).astype(int)
    out["LowIncomeFlag"] = (out["MonthlyIncome"] <= income_threshold).astype(int)

    out["RiskIndex"] = (
        0.5 * out["OvertimeFlag"]
        + 0.3 * out["LowSatisfactionFlag"]
        + 0.2 * out["LowIncomeFlag"]
    )
    out["HighRisk"] = (out["RiskIndex"] >= 0.6).astype(int)
    return out
