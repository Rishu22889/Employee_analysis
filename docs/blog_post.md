# How I Built an HR Analytics System with ML + FastAPI

I built this project to answer a common HR challenge: **which employees are at risk of leaving, and what can we do early enough to retain them?**

I used the IBM HR dataset (1,470 rows, 35 columns) and designed an end-to-end analytics stack:
- EDA + feature engineering notebook
- Predictive ML models for attrition and performance
- Engagement clustering for segmentation
- FastAPI service with authentication and persistence
- Streamlit dashboard for decision support

## 1) Data Exploration
The first observation was class imbalance: attrition is around 16%. I explored salary, overtime, satisfaction, and tenure signals, and added a correlation heatmap plus mutual information rankings.

## 2) Feature Engineering
I created business-friendly features:
- EngagementScore
- TenureRatio
- PromotionLag
- Weighted RiskIndex based on overtime, satisfaction, and income percentile

These features aligned model behavior with HR interpretability.

## 3) Modeling
For attrition, I trained XGBoost and LightGBM with stratified 5-fold CV and imbalance handling through SMOTE and class weighting. For performance forecasting, I used Ridge regression. For engagement personas, I used KMeans (k=4).

I tuned each model with Optuna (50 trials) and logged all experiments in MLflow.

## 4) Explainability
I integrated SHAP to explain attrition risk drivers and performance predictions at both global and individual levels.

## 5) Productization
I exposed predictions through FastAPI endpoints and secured them with JWT auth. Predictions and employee payloads are stored in PostgreSQL. A Celery nightly job scores all employees in batch and logs job status.

## 6) Dashboard
The Streamlit dashboard includes:
- Attrition and engagement KPIs
- Department/date filters
- Monthly attrition trend (synthetic timeline for demo)
- Risk heatmap and cluster scatter
- SHAP waterfall for individual explainability
- Retention recommendation panel

## Final Thoughts
This project helped me bridge pure data science and production engineering. The biggest lesson: high model accuracy alone is not enough. Decision support, explainability, and operational deployment are what make analytics truly useful.
