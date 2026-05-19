# 3-Minute Loom Walkthrough Script

## 0:00 - 0:20 Problem framing
"This project is an HR analytics platform built on the IBM HR dataset. It predicts attrition risk, estimates performance trends, clusters engagement patterns, and converts model output into retention recommendations."

## 0:20 - 0:50 Data and EDA
"The source dataset has 1,470 employees and 35 features with a 16.12% attrition rate. In the notebook, I analyze imbalance, salary and overtime impact, outliers via IQR, feature correlations, and mutual information baselines."

## 0:50 - 1:30 Modeling pipeline
"I engineered composite signals: EngagementScore, TenureRatio, PromotionLag, and a weighted RiskIndex. Attrition is modeled with tuned XGBoost and LightGBM using stratified CV and SMOTE. Performance uses tuned Ridge regression. Engagement segmentation uses KMeans with four clusters."

## 1:30 - 2:05 Explainability and tracking
"I added SHAP explainability across classification, regression, and cluster-surrogate models. MLflow logs parameters, metrics, and artifacts so experiments are reproducible and comparable."

## 2:05 - 2:40 API + batch processing
"The FastAPI layer exposes /predict/attrition, /predict/performance, /cluster/engagement, and /report. JWT secures endpoints. SQLAlchemy persists employee and prediction history in PostgreSQL. Celery plus Redis runs nightly batch scoring."

## 2:40 - 3:00 Dashboard and business value
"The Streamlit dashboard provides department/date filtering, KPI cards, trend charts, risk heatmaps, SHAP waterfall explanations, cluster scatter plots, and actionable retention recommendations. This makes HR strategy data-driven and operationally usable."
