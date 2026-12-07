"""Reads the star schema back from the warehouse and builds per-transaction features.

All behavioural features look only at the customer's EARLIER transactions
(shift/expanding windows), so a transaction's own label or future activity
never leaks into its features.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from dwfraud import config

FACT_QUERY = """
SELECT f.transaction_key, f.customer_key, f.transaction_datetime, f.transaction_hour,
       f.transaction_amount, f.transaction_type, f.channel, f.transaction_status, f.is_fraud,
       t.weekday_number, t.is_weekend, t.month, t.quarter,
       b.city AS branch_city, c.home_city
FROM FactTransactions f
JOIN DimTime t     ON t.time_key = f.time_key
JOIN DimBranch b   ON b.branch_key = f.branch_key
JOIN DimCustomer c ON c.customer_key = f.customer_key
"""

NUMERIC_FEATURES = [
    "log_amount", "transaction_hour", "is_night", "weekday_number", "is_weekend",
    "away_from_home", "amount_vs_history", "log_secs_since_prev", "txns_prev_24h",
]
CATEGORICAL_FEATURES = ["channel", "transaction_type"]


def load_transactions(db_path: Path = config.WAREHOUSE_PATH) -> pd.DataFrame:
    with closing(sqlite3.connect(db_path)) as conn:
        df = pd.read_sql_query(FACT_QUERY, conn)
    df["transaction_datetime"] = pd.to_datetime(df["transaction_datetime"])
    return df.sort_values(["customer_key", "transaction_datetime", "transaction_key"]).reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds model features. Input must be sorted by customer and time."""
    df = df.copy()
    grp = df.groupby("customer_key", sort=False)

    df["log_amount"] = np.log1p(df["transaction_amount"])
    df["is_night"] = df["transaction_hour"].between(0, 4).astype(int)
    df["away_from_home"] = ((df["branch_city"] != df["home_city"]) & (df["home_city"] != "Unknown")).astype(int)

    # Mean of the customer's previous amounts (excludes the current row).
    prev_mean = grp["transaction_amount"].transform(lambda s: s.shift(1).expanding().mean())
    df["amount_vs_history"] = (df["transaction_amount"] / prev_mean).fillna(1.0)

    # Time since the customer's previous transaction (large value for the first one).
    secs = grp["transaction_datetime"].diff().dt.total_seconds()
    df["log_secs_since_prev"] = np.log1p(secs.fillna(30 * 24 * 3600))

    # Number of the customer's transactions in the previous 24 hours.
    def count_prev_24h(times: pd.Series) -> pd.Series:
        values = times.to_numpy("datetime64[ns]")
        left = np.searchsorted(values, values - np.timedelta64(24, "h"), side="left")
        return pd.Series(np.arange(len(values)) - left, index=times.index)

    df["txns_prev_24h"] = grp["transaction_datetime"].transform(count_prev_24h)
    return df


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric features plus one-hot encoded categoricals (fixed column set)."""
    dummies = pd.get_dummies(df[CATEGORICAL_FEATURES].astype(str), dtype=int)
    expected = [f"channel_{c}" for c in ("ATM", "BRANCH", "ONLINE", "POS")] + \
               [f"transaction_type_{t}" for t in ("BILL_PAYMENT", "DEPOSIT", "PURCHASE", "TRANSFER", "WITHDRAWAL")]
    dummies = dummies.reindex(columns=expected, fill_value=0)
    return pd.concat([df[NUMERIC_FEATURES].astype(float), dummies], axis=1)


def chronological_split(df: pd.DataFrame, test_start: str = config.TEST_PERIOD_START):
    """Train on earlier months, test on later months (no shuffling across time)."""
    cutoff = pd.Timestamp(test_start)
    is_test = df["transaction_datetime"] >= cutoff
    return df[~is_test], df[is_test]
