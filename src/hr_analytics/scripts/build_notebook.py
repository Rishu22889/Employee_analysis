"""Generate the end-to-end Jupyter notebook artifact."""

from __future__ import annotations

import json
from pathlib import Path


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def main() -> None:
    notebook = {
        "cells": [
            md("# HR Analytics Platform - IBM Attrition Dataset\n\nEnd-to-end EDA, feature engineering, modeling, and explainability workflow."),
            code(
                "import warnings\n"
                "warnings.filterwarnings('ignore')\n"
                "\n"
                "import numpy as np\n"
                "import pandas as pd\n"
                "import seaborn as sns\n"
                "import matplotlib.pyplot as plt\n"
                "import plotly.express as px\n"
                "import plotly.graph_objects as go\n"
                "\n"
                "from sklearn.model_selection import train_test_split, StratifiedKFold\n"
                "from sklearn.feature_selection import mutual_info_classif\n"
                "from sklearn.metrics import roc_auc_score, classification_report\n"
                "from sklearn.cluster import KMeans\n"
                "from sklearn.decomposition import PCA\n"
                "from sklearn.linear_model import Ridge\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.compose import ColumnTransformer\n"
                "from sklearn.pipeline import Pipeline\n"
                "from sklearn.preprocessing import OneHotEncoder\n"
                "\n"
                "from xgboost import XGBClassifier\n"
                "from lightgbm import LGBMClassifier\n"
                "from imblearn.over_sampling import SMOTE\n"
                "\n"
                "import shap\n"
                "import optuna\n"
                "import mlflow\n"
                "\n"
                "sns.set_theme(style='whitegrid')\n"
                "SEED = 42\n"
            ),
            code(
                "DATA_PATH = '../data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv'\n"
                "df = pd.read_csv(DATA_PATH)\n"
                "if '\\ufeffAge' in df.columns:\n"
                "    df = df.rename(columns={'\\ufeffAge':'Age'})\n"
                "df.shape\n"
            ),
            code("df.head()"),
            md("## Data quality checks"),
            code(
                "print('Nulls:', int(df.isna().sum().sum()))\n"
                "print('Constant columns:', [c for c in df.columns if df[c].nunique() == 1])\n"
                "print('ID-like columns:', [c for c in df.columns if df[c].nunique() == len(df)])\n"
            ),
            md("## Attrition distribution and class imbalance"),
            code(
                "attr_counts = df['Attrition'].value_counts()\n"
                "attr_rate = attr_counts['Yes'] / len(df)\n"
                "print(attr_counts)\n"
                "print(f'Attrition rate: {attr_rate:.4f}')\n"
                "\n"
                "fig = px.pie(df, names='Attrition', title='Attrition Class Distribution')\n"
                "fig.show()\n"
            ),
            code(
                "plt.figure(figsize=(7,4))\n"
                "sns.countplot(data=df, x='Attrition', palette='Set2')\n"
                "plt.title('Attrition Count')\n"
                "plt.show()\n"
            ),
            md("## Univariate and bivariate analysis"),
            code(
                "plt.figure(figsize=(8,5))\n"
                "sns.boxplot(data=df, x='Attrition', y='MonthlyIncome', palette='coolwarm')\n"
                "plt.title('Monthly Income vs Attrition')\n"
                "plt.show()\n"
            ),
            code(
                "overtime_attr = pd.crosstab(df['OverTime'], df['Attrition'], normalize='index')\n"
                "fig = px.bar(overtime_attr, barmode='group', title='OverTime vs Attrition (Rate)')\n"
                "fig.show()\n"
            ),
            code(
                "plt.figure(figsize=(8,5))\n"
                "sns.histplot(data=df, x='Age', hue='Attrition', bins=20, kde=True, stat='density', common_norm=False)\n"
                "plt.title('Age Distribution by Attrition')\n"
                "plt.show()\n"
            ),
            code(
                "fig = px.violin(df, x='Attrition', y='YearsAtCompany', color='Attrition', box=True, title='YearsAtCompany vs Attrition')\n"
                "fig.show()\n"
            ),
            md("## Correlation heatmap and mutual information"),
            code(
                "num_df = df.select_dtypes(include=np.number)\n"
                "plt.figure(figsize=(14,10))\n"
                "sns.heatmap(num_df.corr(), cmap='RdBu_r', center=0)\n"
                "plt.title('Correlation Heatmap')\n"
                "plt.show()\n"
            ),
            code(
                "tmp = df.copy()\n"
                "tmp['AttritionBinary'] = (tmp['Attrition'] == 'Yes').astype(int)\n"
                "tmp = pd.get_dummies(tmp.drop(columns=['Attrition']), drop_first=False)\n"
                "mi = mutual_info_classif(tmp, df['Attrition'].map({'No':0,'Yes':1}), random_state=SEED)\n"
                "mi_df = pd.DataFrame({'feature': tmp.columns, 'mi': mi}).sort_values('mi', ascending=False).head(20)\n"
                "fig = px.bar(mi_df.sort_values('mi'), x='mi', y='feature', orientation='h', title='Mutual Information Baseline')\n"
                "fig.show()\n"
            ),
            md("## Outlier analysis (IQR method)"),
            code(
                "def iqr_outliers(s):\n"
                "    q1, q3 = s.quantile(0.25), s.quantile(0.75)\n"
                "    iqr = q3 - q1\n"
                "    if iqr == 0:\n"
                "        return 0\n"
                "    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr\n"
                "    return int(((s < lo) | (s > hi)).sum())\n"
                "\n"
                "outlier_summary = pd.DataFrame({\n"
                "    'feature': num_df.columns,\n"
                "    'outliers': [iqr_outliers(num_df[c]) for c in num_df.columns]\n"
                "}).sort_values('outliers', ascending=False)\n"
                "outlier_summary.head(10)\n"
            ),
            code(
                "fig = px.bar(outlier_summary.head(15), x='feature', y='outliers', title='Top 15 Outlier-Prone Features')\n"
                "fig.show()\n"
            ),
            md("## Feature engineering"),
            code(
                "df_model = df.copy()\n"
                "df_model = df_model.drop(columns=['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'])\n"
                "\n"
                "df_model['EngagementScore'] = (\n"
                "    df_model['JobSatisfaction'] + df_model['EnvironmentSatisfaction'] + df_model['RelationshipSatisfaction']\n"
                ") / 3\n"
                "df_model['TenureRatio'] = (df_model['YearsAtCompany'] / df_model['Age']).clip(lower=0)\n"
                "df_model['PromotionLag'] = (df_model['YearsAtCompany'] - df_model['YearsSinceLastPromotion']).clip(lower=0)\n"
                "\n"
                "income_p25 = df_model['MonthlyIncome'].quantile(0.25)\n"
                "df_model['OvertimeFlag'] = (df_model['OverTime'] == 'Yes').astype(int)\n"
                "df_model['LowSatisfactionFlag'] = (df_model['EngagementScore'] <= 2.0).astype(int)\n"
                "df_model['LowIncomeFlag'] = (df_model['MonthlyIncome'] <= income_p25).astype(int)\n"
                "df_model['RiskIndex'] = 0.5*df_model['OvertimeFlag'] + 0.3*df_model['LowSatisfactionFlag'] + 0.2*df_model['LowIncomeFlag']\n"
                "df_model['HighRisk'] = (df_model['RiskIndex'] >= 0.6).astype(int)\n"
                "\n"
                "df_model.head()\n"
            ),
            code(
                "fig = px.histogram(df_model, x='RiskIndex', color='Attrition', nbins=20, title='Risk Index by Attrition')\n"
                "fig.show()\n"
            ),
            code(
                "fig = px.scatter(df_model, x='EngagementScore', y='MonthlyIncome', color='Attrition',\n"
                "                 title='Engagement vs Income by Attrition')\n"
                "fig.show()\n"
            ),
            md("## Stratified split (70/15/15)"),
            code(
                "y = (df_model['Attrition'] == 'Yes').astype(int)\n"
                "train_df, temp_df = train_test_split(df_model, test_size=0.30, stratify=y, random_state=SEED)\n"
                "val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=(temp_df['Attrition']=='Yes').astype(int), random_state=SEED)\n"
                "print(train_df.shape, val_df.shape, test_df.shape)\n"
                "\n"
                "for name, split_df in [('train', train_df), ('val', val_df), ('test', test_df)]:\n"
                "    rate = (split_df['Attrition'] == 'Yes').mean()\n"
                "    print(name, 'attrition rate', round(rate, 4))\n"
            ),
            md("## Attrition models (XGBoost + LightGBM) with SMOTE and 5-fold CV\n\nNotebook version intentionally keeps concise training steps. Production pipeline lives in `src/hr_analytics/modeling/train.py`."),
            code(
                "# Simplified notebook training demo\n"
                "feature_cols = [c for c in df_model.columns if c not in ['Attrition', 'PerformanceRating']]\n"
                "X = pd.get_dummies(df_model[feature_cols], drop_first=False)\n"
                "y = (df_model['Attrition'] == 'Yes').astype(int)\n"
                "\n"
                "skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)\n"
                "xgb_aucs, lgbm_aucs = [], []\n"
                "\n"
                "for tr_idx, va_idx in skf.split(X, y):\n"
                "    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]\n"
                "    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]\n"
                "\n"
                "    sm = SMOTE(random_state=SEED)\n"
                "    X_res, y_res = sm.fit_resample(X_tr, y_tr)\n"
                "\n"
                "    xgb = XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.05, random_state=SEED, eval_metric='logloss')\n"
                "    xgb.fit(X_res, y_res)\n"
                "    xgb_aucs.append(roc_auc_score(y_va, xgb.predict_proba(X_va)[:,1]))\n"
                "\n"
                "    lgbm = LGBMClassifier(n_estimators=250, learning_rate=0.05, random_state=SEED)\n"
                "    lgbm.fit(X_res, y_res)\n"
                "    lgbm_aucs.append(roc_auc_score(y_va, lgbm.predict_proba(X_va)[:,1]))\n"
                "\n"
                "print('XGB mean AUC:', np.mean(xgb_aucs))\n"
                "print('LGBM mean AUC:', np.mean(lgbm_aucs))\n"
            ),
            md("## Performance prediction (Ridge)"),
            code(
                "target_perf = df_model['PerformanceRating']\n"
                "X_perf = df_model.drop(columns=['PerformanceRating', 'Attrition'])\n"
                "cat_cols = [c for c in X_perf.columns if X_perf[c].dtype == 'object']\n"
                "num_cols = [c for c in X_perf.columns if c not in cat_cols]\n"
                "\n"
                "ridge_pipe = Pipeline([\n"
                "    ('pre', ColumnTransformer([\n"
                "        ('num', StandardScaler(), num_cols),\n"
                "        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)\n"
                "    ])),\n"
                "    ('model', Ridge(alpha=1.0))\n"
                "])\n"
                "ridge_pipe.fit(X_perf, target_perf)\n"
                "pred_perf = ridge_pipe.predict(X_perf)\n"
                "print('Sample predictions:', pred_perf[:5])\n"
            ),
            md("## Engagement clustering (KMeans, k=4)"),
            code(
                "cluster_features = ['JobSatisfaction','EnvironmentSatisfaction','RelationshipSatisfaction','WorkLifeBalance','JobInvolvement','EngagementScore']\n"
                "X_cluster = df_model[cluster_features]\n"
                "\n"
                "scaler = StandardScaler()\n"
                "X_scaled = scaler.fit_transform(X_cluster)\n"
                "kmeans = KMeans(n_clusters=4, random_state=SEED, n_init=20)\n"
                "clusters = kmeans.fit_predict(X_scaled)\n"
                "df_model['EngagementCluster'] = clusters\n"
                "\n"
                "pca = PCA(n_components=2, random_state=SEED)\n"
                "p2 = pca.fit_transform(X_scaled)\n"
                "df_model['PCA1'] = p2[:,0]\n"
                "df_model['PCA2'] = p2[:,1]\n"
                "\n"
                "fig = px.scatter(df_model, x='PCA1', y='PCA2', color=df_model['EngagementCluster'].astype(str),\n"
                "                 title='Engagement Clusters (PCA Projection)')\n"
                "fig.show()\n"
            ),
            md("## SHAP explainability (all models)"),
            code(
                "# Attrition SHAP\n"
                "explainer_xgb = shap.TreeExplainer(xgb)\n"
                "sample = X.sample(200, random_state=SEED)\n"
                "shap_values = explainer_xgb.shap_values(sample)\n"
                "shap.summary_plot(shap_values, sample, max_display=15)\n"
            ),
            code(
                "# Ridge SHAP\n"
                "X_transformed = ridge_pipe.named_steps['pre'].transform(X_perf.sample(200, random_state=SEED))\n"
                "feat_names = ridge_pipe.named_steps['pre'].get_feature_names_out()\n"
                "X_transformed = pd.DataFrame(X_transformed, columns=feat_names)\n"
                "explainer_ridge = shap.LinearExplainer(ridge_pipe.named_steps['model'], X_transformed)\n"
                "sv_ridge = explainer_ridge.shap_values(X_transformed)\n"
                "shap.summary_plot(sv_ridge, X_transformed, max_display=15)\n"
            ),
            md("## MLflow and Optuna\n\nUse production training script for full experiment tracking and 50-trial tuning:\n\n```bash\nuv run python -m hr_analytics.scripts.train_models\n```"),
            md("## Next steps\n- Run FastAPI app for serving predictions\n- Run Streamlit dashboard\n- Generate PDF report with `/report` endpoint"),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path = Path("notebooks/hr_analytics_end_to_end.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
