"""Customer risk score (0-100) for the test period (Oct-Dec).

A simple, explainable weighted score, NOT a validated credit/fraud model:

    risk = 100 * (0.60 * max fraud probability of the customer's Q4 transactions
                + 0.25 * min(1, 5 * share of Q4 transactions flagged as anomalous)
                + 0.15 * min(1, 5 * share of Q4 transactions declined))

Bands: LOW < 30 <= MEDIUM < 60 <= HIGH.
"""
from __future__ import annotations

import pandas as pd

from dwfraud import config

WEIGHTS = {"fraud": 0.60, "anomaly": 0.25, "declined": 0.15}


def band(score: float) -> str:
    if score >= 60:
        return "HIGH"
    if score >= 30:
        return "MEDIUM"
    return "LOW"


def run(features_df: pd.DataFrame, fraud_proba: pd.Series, anomalies: pd.DataFrame) -> pd.DataFrame:
    q4 = features_df[features_df["transaction_datetime"] >= pd.Timestamp(config.TEST_PERIOD_START)]
    df = pd.DataFrame({
        "customer_key": q4["customer_key"],
        "fraud_probability": fraud_proba.reindex(q4.index).fillna(0.0),
        "anomalous": ((anomalies.loc[q4.index, "is_statistical_outlier"] == 1)
                      | (anomalies.loc[q4.index, "is_isolation_outlier"] == 1)).astype(int),
        "declined": (q4["transaction_status"] == "DECLINED").astype(int),
    })
    agg = df.groupby("customer_key").agg(
        max_fraud_probability=("fraud_probability", "max"),
        anomaly_rate=("anomalous", "mean"),
        declined_rate=("declined", "mean"),
    )
    score = 100 * (WEIGHTS["fraud"] * agg["max_fraud_probability"]
                   + WEIGHTS["anomaly"] * (5 * agg["anomaly_rate"]).clip(upper=1)
                   + WEIGHTS["declined"] * (5 * agg["declined_rate"]).clip(upper=1))
    agg["risk_score"] = score.round(1)
    agg["risk_band"] = agg["risk_score"].map(band)
    return agg.reset_index()[["customer_key", "risk_score", "risk_band", "max_fraud_probability",
                              "anomaly_rate", "declined_rate"]]
