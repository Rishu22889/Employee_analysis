"""Employee engagement clustering."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hr_analytics.constants import SATISFACTION_COLUMNS


@dataclass
class ClusterBundle:
    pipeline: Pipeline
    silhouette: float
    inertia: float
    cluster_columns: list[str]
    surrogate: RandomForestClassifier
    pca: PCA


def train_engagement_clustering(df: pd.DataFrame, n_clusters: int = 4) -> tuple[ClusterBundle, pd.Series]:
    cluster_cols = [c for c in SATISFACTION_COLUMNS + ["EngagementScore"] if c in df.columns]
    X = df[cluster_cols].copy()

    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=n_clusters, random_state=42, n_init=20)),
        ]
    )
    labels = pipe.fit_predict(X)

    scaled = pipe.named_steps["scaler"].transform(X)
    silhouette = float(silhouette_score(scaled, labels))
    inertia = float(pipe.named_steps["kmeans"].inertia_)

    surrogate = RandomForestClassifier(n_estimators=200, random_state=42)
    surrogate.fit(X, labels)

    pca = PCA(n_components=2, random_state=42)
    pca.fit(scaled)

    bundle = ClusterBundle(
        pipeline=pipe,
        silhouette=silhouette,
        inertia=inertia,
        cluster_columns=cluster_cols,
        surrogate=surrogate,
        pca=pca,
    )

    return bundle, pd.Series(labels, index=df.index, name="EngagementCluster")
