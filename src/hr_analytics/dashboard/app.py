"""Streamlit dashboard for HR analytics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import shap
import streamlit as st

from hr_analytics.config import settings
from hr_analytics.dashboard.recommendations import generate_retention_recommendations
from hr_analytics.data.loaders import add_synthetic_timeline, drop_non_informative_columns, load_hr_dataset
from hr_analytics.features.engineering import add_composite_features, add_risk_index
from hr_analytics.services.predict_service import get_model_service


st.set_page_config(page_title="HR Analytics Dashboard", layout="wide")
st.title("HR Analytics Platform Dashboard")


@st.cache_data
def load_dashboard_data() -> pd.DataFrame:
    dash_path = settings.artifact_dir / "dashboard_dataset.csv"
    if dash_path.exists():
        df = pd.read_csv(dash_path, parse_dates=["SyntheticMonth"])
        return df

    raw = load_hr_dataset(settings.dataset_path)
    df = add_synthetic_timeline(drop_non_informative_columns(raw))
    df = add_composite_features(df)
    df = add_risk_index(df, income_threshold=float(df["MonthlyIncome"].quantile(0.25)))
    df["AttritionProbability"] = (df["Attrition"] == "Yes").astype(float)
    df["PredictedPerformance"] = df["PerformanceRating"].astype(float)
    df["EngagementCluster"] = 0
    df["PCA1"] = 0.0
    df["PCA2"] = 0.0
    return df


df = load_dashboard_data()

st.sidebar.header("Filters")
departments = sorted(df["Department"].dropna().unique().tolist())
selected_departments = st.sidebar.multiselect("Department", departments, default=departments)

min_date = pd.to_datetime(df["SyntheticMonth"]).min().date()
max_date = pd.to_datetime(df["SyntheticMonth"]).max().date()
date_range = st.sidebar.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

filtered = df[
    (df["Department"].isin(selected_departments))
    & (pd.to_datetime(df["SyntheticMonth"]).dt.date >= start_date)
    & (pd.to_datetime(df["SyntheticMonth"]).dt.date <= end_date)
].copy()

if filtered.empty:
    st.warning("No data available for selected filters.")
    st.stop()

attrition_rate = float((filtered["Attrition"] == "Yes").mean() * 100)
avg_engagement = float(filtered["EngagementScore"].mean())
high_risk_count = int(filtered["HighRisk"].sum())

col1, col2, col3 = st.columns(3)
col1.metric("Attrition Rate", f"{attrition_rate:.2f}%")
col2.metric("Avg Engagement Score", f"{avg_engagement:.2f}")
col3.metric("High Risk Employees", f"{high_risk_count}")

st.subheader("Attrition Trend (Monthly)")
trend = (
    filtered.assign(Month=pd.to_datetime(filtered["SyntheticMonth"]).dt.to_period("M").dt.to_timestamp())
    .groupby("Month", as_index=False)["Attrition"]
    .apply(lambda s: (s == "Yes").mean())
    .rename(columns={"Attrition": "AttritionRate"})
)
fig_trend = px.line(trend, x="Month", y="AttritionRate", markers=True)
fig_trend.update_yaxes(tickformat=".0%")
st.plotly_chart(fig_trend, use_container_width=True)

st.subheader("Department Attrition Breakdown")
dep_break = (
    filtered.groupby("Department", as_index=False)["Attrition"]
    .apply(lambda s: (s == "Yes").mean())
    .rename(columns={"Attrition": "AttritionRate"})
    .sort_values("AttritionRate")
)
fig_dept = px.bar(dep_break, x="AttritionRate", y="Department", orientation="h")
fig_dept.update_xaxes(tickformat=".0%")
st.plotly_chart(fig_dept, use_container_width=True)

st.subheader("Risk Heatmap (Department x Job Role)")
heat = filtered.pivot_table(
    index="Department",
    columns="JobRole",
    values="AttritionProbability",
    aggfunc="mean",
).fillna(0)
fig_heat = px.imshow(heat, aspect="auto", color_continuous_scale="Reds")
st.plotly_chart(fig_heat, use_container_width=True)

st.subheader("Engagement Clusters (PCA 2D)")
fig_cluster = px.scatter(
    filtered,
    x="PCA1",
    y="PCA2",
    color=filtered["EngagementCluster"].astype(str),
    hover_data=["Department", "JobRole", "EngagementScore"],
)
st.plotly_chart(fig_cluster, use_container_width=True)

st.subheader("SHAP Waterfall (Individual Employee)")
employee_idx = st.selectbox("Select employee index", filtered.index.tolist())

try:
    service = get_model_service()
    row = filtered.loc[[employee_idx]].copy()
    attr_cols = (
        service.attrition_bundle.preprocessor.numeric_cols
        + service.attrition_bundle.preprocessor.low_card_cols
        + service.attrition_bundle.preprocessor.high_card_cols
    )
    row = row[[c for c in attr_cols if c in row.columns]]

    from hr_analytics.modeling.preprocessing import transform_with_preprocessor

    row_t = transform_with_preprocessor(row, service.attrition_bundle.preprocessor)
    explainer = shap.TreeExplainer(service.attrition_bundle.model)
    shap_values = explainer.shap_values(row_t)
    base_val = explainer.expected_value

    if isinstance(shap_values, list):
        values = shap_values[1][0]
        expected = base_val[1]
    else:
        values = shap_values[0]
        expected = base_val

    explanation = shap.Explanation(
        values=values,
        base_values=expected,
        data=row_t.iloc[0],
        feature_names=row_t.columns.tolist(),
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    st.pyplot(fig)
    plt.close(fig)
except Exception as exc:  # noqa: BLE001
    st.info(f"SHAP waterfall requires trained artifacts. Details: {exc}")

st.subheader("Retention Recommendation Panel")
recommendations = generate_retention_recommendations(filtered)
for rec in recommendations:
    st.write(f"- {rec}")
