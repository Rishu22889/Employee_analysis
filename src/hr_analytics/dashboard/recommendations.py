"""Rule-based retention recommendations."""

from __future__ import annotations

import pandas as pd


def generate_retention_recommendations(df: pd.DataFrame) -> list[str]:
    recs: list[str] = []

    if "AttritionProbability" in df.columns and not df.empty:
        top_risk = df.nlargest(min(10, len(df)), "AttritionProbability")
        if top_risk["AttritionProbability"].mean() > 0.55:
            recs.append(
                "Run immediate manager-led retention interviews for top 10 high-risk employees."
            )

    if "OverTime" in df.columns:
        overtime_risk = df[df["OverTime"] == "Yes"]
        if not overtime_risk.empty and overtime_risk.get("AttritionProbability", pd.Series([0])).mean() > 0.45:
            recs.append("Reduce sustained overtime in critical teams through staffing rebalance.")

    if "EngagementScore" in df.columns and df["EngagementScore"].mean() < 2.7:
        recs.append("Launch engagement action plan focused on manager coaching and recognition.")

    if "MonthlyIncome" in df.columns and "HighRisk" in df.columns:
        low_income_high_risk = df[(df["MonthlyIncome"] <= df["MonthlyIncome"].quantile(0.25)) & (df["HighRisk"] == 1)]
        if len(low_income_high_risk) > 0:
            recs.append("Review compensation for low-income employees flagged as high risk.")

    if not recs:
        recs.append("Retention indicators are stable; continue quarterly monitoring and targeted check-ins.")

    return recs
