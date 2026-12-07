"""Task B: unsupervised anomaly detection (does NOT use the fraud labels).

1. Statistical rule: robust z-score of the amount against the customer's own
   median and MAD (median absolute deviation). |z| > 3.5 is an outlier.
   Median/MAD are used instead of mean/std because outliers inflate the std.
2. Isolation Forest on the behavioural features: isolates points that are
   easy to separate from the rest (few random splits needed).

The fraud labels are used only afterwards, to measure how useful the flags are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from dwfraud import config
from dwfraud.features import model_matrix

Z_THRESHOLD = 3.5
CONTAMINATION = 0.02


def robust_zscore(df: pd.DataFrame) -> pd.Series:
    grp = df.groupby("customer_key")["transaction_amount"]
    median = grp.transform("median")
    mad = grp.transform(lambda s: (s - s.median()).abs().median())
    # 0.6745 makes MAD comparable to a standard deviation for normal data.
    z = 0.6745 * (df["transaction_amount"] - median) / mad.replace(0, np.nan)
    return z.fillna(0.0)


def run(features_df: pd.DataFrame, seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, dict]:
    out = pd.DataFrame(index=features_df.index)
    # Amounts are log-normal, so the z-score is computed on log(amount).
    log_df = features_df.assign(transaction_amount=np.log1p(features_df["transaction_amount"]))
    out["robust_z"] = robust_zscore(log_df)
    out["is_statistical_outlier"] = (out["robust_z"].abs() > Z_THRESHOLD).astype(int)

    iso = IsolationForest(n_estimators=200, contamination=CONTAMINATION, random_state=seed)
    out["is_isolation_outlier"] = (iso.fit_predict(model_matrix(features_df)) == -1).astype(int)

    y = features_df["is_fraud"]
    summary = {}
    for col in ("is_statistical_outlier", "is_isolation_outlier"):
        flagged = out[col] == 1
        summary[col] = {
            "flagged": int(flagged.sum()),
            "flagged_share": round(float(flagged.mean()), 4),
            "fraud_among_flagged": round(float(y[flagged].mean()) if flagged.any() else 0.0, 4),
            "share_of_all_fraud_caught": round(float(flagged[y == 1].mean()), 4),
        }
    summary["base_fraud_rate"] = round(float(y.mean()), 4)
    return out, summary
