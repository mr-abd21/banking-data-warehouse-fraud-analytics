"""Task C: customer segmentation with K-Means.

Features per customer (whole year, completed transactions only):
  * txn_per_month   transaction frequency
  * avg_amount      average transaction amount
  * total_volume    total transaction volume
They are log-transformed (amounts are heavily skewed) and standardised so
each feature contributes equally to the Euclidean distance used by K-Means.
k is chosen by the best silhouette score between 3 and 5 (more clusters
were hard to describe in business terms).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from dwfraud import config

FEATURES = ["txn_per_month", "avg_amount", "total_volume"]


def customer_features(df: pd.DataFrame) -> pd.DataFrame:
    done = df[df["transaction_status"] == "COMPLETED"]
    months = df["transaction_datetime"].dt.to_period("M").nunique()
    agg = done.groupby("customer_key")["transaction_amount"].agg(["count", "mean", "sum"])
    return pd.DataFrame({
        "txn_per_month": agg["count"] / months,
        "avg_amount": agg["mean"],
        "total_volume": agg["sum"],
    })


def name_segments(centers: pd.DataFrame, overall_median: pd.Series) -> dict[int, str]:
    """Names each cluster by comparing its centre with the median customer."""
    names = {}
    for cid, row in centers.iterrows():
        freq = "Frequent" if row["txn_per_month"] >= overall_median["txn_per_month"] else "Occasional"
        value = "high-value" if row["avg_amount"] >= overall_median["avg_amount"] else "low-value"
        names[cid] = f"{freq}, {value}"
    # If two clusters land in the same group, tell them apart by total volume.
    by_name: dict[str, list[int]] = {}
    for cid, name in names.items():
        by_name.setdefault(name, []).append(cid)
    for name, ids in by_name.items():
        if len(ids) > 1:
            ranked = sorted(ids, key=lambda c: -centers.loc[c, "total_volume"])
            labels = ["top volume", "mid volume", "lower volume", "lowest volume"]
            for rank, cid in enumerate(ranked):
                names[cid] = f"{name} ({labels[min(rank, len(labels) - 1)]})"
    return names


def run(df: pd.DataFrame, seed: int = config.RANDOM_SEED, k_range=range(3, 6)) -> tuple[pd.DataFrame, dict]:
    feats = customer_features(df)
    x = StandardScaler().fit_transform(np.log1p(feats[FEATURES]))

    scores = {}
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
        scores[k] = float(silhouette_score(x, labels))
    best_k = max(scores, key=scores.get)

    km = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit(x)
    feats = feats.assign(cluster_id=km.labels_)
    centers = feats.groupby("cluster_id")[FEATURES].mean()
    names = name_segments(centers, feats[FEATURES].median())
    feats["segment_name"] = feats["cluster_id"].map(names)

    profile = feats.groupby("segment_name").agg(
        customers=("cluster_id", "size"),
        txn_per_month=("txn_per_month", "mean"),
        avg_amount=("avg_amount", "mean"),
        total_volume=("total_volume", "mean"),
    ).round(2)
    summary = {
        "silhouette_by_k": {str(k): round(v, 4) for k, v in scores.items()},
        "chosen_k": best_k,
        "segments": profile.reset_index().to_dict(orient="records"),
    }
    return feats.reset_index(), summary
