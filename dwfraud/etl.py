"""Extract - Transform - Load: raw CSV files -> cleaned star schema in SQLite.

Steps
  1. Extract   read the four raw CSV files
  2. Clean     remove duplicates; reject rows with missing/non-positive amounts,
               invalid timestamps or unknown accounts (kept in a rejects file
               with the reason); standardise text; fill missing city
  3. Transform build the four dimensions with surrogate keys and the fact table
               by looking up each natural key in its dimension
  4. Load      create the schema from sql/star_schema.sql and insert all rows
  5. Report    write reports/etl_quality_report.json

Run:  python -m dwfraud.etl
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from dwfraud import config

VALID_CHANNELS = {"BRANCH", "ATM", "POS", "ONLINE"}
VALID_STATUSES = {"COMPLETED", "DECLINED", "REVERSED"}


@dataclass
class StarSchema:
    dim_customer: pd.DataFrame
    dim_account: pd.DataFrame
    dim_time: pd.DataFrame
    dim_branch: pd.DataFrame
    fact: pd.DataFrame
    rejects: pd.DataFrame
    quality: dict = field(default_factory=dict)


# ----------------------------------------------------------------- extract

def extract(raw_dir: Path = config.RAW_DIR) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_csv(raw_dir / f"{name}.csv", dtype=str, keep_default_na=True)
        for name in ("customers", "accounts", "branches", "transactions")
    }


# ------------------------------------------------------------------- clean

def clean_transactions(tx: pd.DataFrame, known_accounts: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (clean rows, rejected rows with a 'reject_reason' column, counts)."""
    stats = {"raw_rows": len(tx)}
    tx = tx.copy()

    # 1. Exact duplicates (same transaction loaded twice)
    before = len(tx)
    tx = tx.drop_duplicates()
    stats["duplicates_removed"] = before - len(tx)

    # 2. Standardise text columns: trim + upper case
    for col in ("channel", "transaction_type", "status", "account_id", "branch_id"):
        tx[col] = tx[col].str.strip().str.upper()

    # 3. Convert types; invalid values become NaN / NaT
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    tx["transaction_datetime"] = pd.to_datetime(tx["transaction_datetime"], format="%Y-%m-%d %H:%M:%S",
                                                errors="coerce")
    tx["is_fraud"] = pd.to_numeric(tx["is_fraud"], errors="coerce")

    # 4. Validation rules, checked in order; the first failing rule is the reason.
    rules = [
        ("missing_amount", tx["amount"].isna()),
        ("non_positive_amount", tx["amount"] <= 0),
        ("invalid_timestamp", tx["transaction_datetime"].isna()),
        ("unknown_account", ~tx["account_id"].isin(known_accounts)),
        ("invalid_channel", ~tx["channel"].isin(VALID_CHANNELS)),
        ("invalid_status", ~tx["status"].isin(VALID_STATUSES)),
        ("invalid_fraud_flag", ~tx["is_fraud"].isin([0, 1])),
    ]
    reason = pd.Series(pd.NA, index=tx.index, dtype="object")
    for name, mask in rules:
        reason = reason.mask(reason.isna() & mask.fillna(False), name)

    rejects = tx[reason.notna()].assign(reject_reason=reason[reason.notna()])
    clean = tx[reason.isna()].copy()
    clean["is_fraud"] = clean["is_fraud"].astype(int)

    # 5. The same transaction_id must not appear twice with different content.
    dup_ids = clean["transaction_id"].duplicated(keep="first")
    rejects = pd.concat([rejects, clean[dup_ids].assign(reject_reason="conflicting_duplicate_id")])
    clean = clean[~dup_ids]

    stats["rejected_rows"] = len(rejects)
    stats["rejected_by_reason"] = rejects["reject_reason"].value_counts().to_dict()
    stats["clean_rows"] = len(clean)
    return clean.reset_index(drop=True), rejects.reset_index(drop=True), stats


def clean_customers(customers: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    customers = customers.drop_duplicates(subset="customer_id").copy()
    missing_city = int(customers["home_city"].isna().sum())
    customers["home_city"] = customers["home_city"].fillna("Unknown").str.strip()
    return customers, {"customers_missing_city_filled": missing_city}


# --------------------------------------------------------------- dimensions

def _age_band(age: int) -> str:
    for upper, label in [(24, "18-24"), (34, "25-34"), (44, "35-44"), (54, "45-54"), (64, "55-64")]:
        if age <= upper:
            return label
    return "65+"


def build_dim_customer(customers: pd.DataFrame) -> pd.DataFrame:
    ref_year = pd.Timestamp(config.PERIOD_END).year
    df = customers.sort_values("customer_id").reset_index(drop=True)
    birth = df["birth_year"].astype(int)
    tenure = ref_year - pd.to_datetime(df["customer_since"]).dt.year
    return pd.DataFrame({
        "customer_key": range(1, len(df) + 1),
        "customer_id": df["customer_id"],
        "gender": df["gender"],
        "birth_year": birth,
        "age_band": (ref_year - birth).map(_age_band),
        "income_band": df["income_band"],
        "home_city": df["home_city"],
        "customer_since": df["customer_since"],
        "tenure_band": pd.cut(tenure, [-1, 2, 7, 200], labels=["<3 yrs", "3-7 yrs", "8+ yrs"]).astype(str),
    })


def build_dim_account(accounts: pd.DataFrame) -> pd.DataFrame:
    df = accounts.drop_duplicates(subset="account_id").sort_values("account_id").reset_index(drop=True)
    return pd.DataFrame({
        "account_key": range(1, len(df) + 1),
        "account_id": df["account_id"],
        "account_type": df["account_type"],
        "open_date": df["open_date"],
        "home_branch_id": df["branch_id"],
    })


def build_dim_branch(branches: pd.DataFrame) -> pd.DataFrame:
    df = branches.sort_values("branch_id").reset_index(drop=True)
    return pd.DataFrame({
        "branch_key": range(1, len(df) + 1),
        "branch_id": df["branch_id"],
        "branch_name": df["branch_name"],
        "city": df["city"],
        "province": df["province"],
    })


def build_dim_time(start: str = config.PERIOD_START, end: str = config.PERIOD_END) -> pd.DataFrame:
    """One row per calendar day, including days with no transactions."""
    days = pd.date_range(start, end, freq="D")
    return pd.DataFrame({
        "time_key": days.strftime("%Y%m%d").astype(int),
        "full_date": days.strftime("%Y-%m-%d"),
        "day_of_month": days.day,
        "month": days.month,
        "month_name": days.strftime("%B"),
        "quarter": days.quarter,
        "year": days.year,
        "weekday_number": days.day_of_week + 1,
        "weekday_name": days.strftime("%A"),
        "is_weekend": (days.day_of_week >= 5).astype(int),
    })


# --------------------------------------------------------------------- fact

def build_fact(tx: pd.DataFrame, accounts: pd.DataFrame, dim_customer, dim_account, dim_branch) -> pd.DataFrame:
    df = tx.merge(accounts[["account_id", "customer_id"]], on="account_id", how="left")
    df = df.merge(dim_customer[["customer_id", "customer_key"]], on="customer_id", how="left")
    df = df.merge(dim_account[["account_id", "account_key"]], on="account_id", how="left")
    df = df.merge(dim_branch[["branch_id", "branch_key"]], on="branch_id", how="left")
    missing = df[["customer_key", "account_key", "branch_key"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} fact rows have no matching dimension row")
    df = df.sort_values(["transaction_datetime", "transaction_id"]).reset_index(drop=True)
    return pd.DataFrame({
        "transaction_key": range(1, len(df) + 1),
        "transaction_id": df["transaction_id"],
        "customer_key": df["customer_key"].astype(int),
        "account_key": df["account_key"].astype(int),
        "time_key": df["transaction_datetime"].dt.strftime("%Y%m%d").astype(int),
        "branch_key": df["branch_key"].astype(int),
        "transaction_datetime": df["transaction_datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "transaction_hour": df["transaction_datetime"].dt.hour,
        "transaction_amount": df["amount"].round(2),
        "transaction_type": df["transaction_type"],
        "channel": df["channel"],
        "transaction_status": df["status"],
        "is_fraud": df["is_fraud"],
    })


def transform(raw: dict[str, pd.DataFrame]) -> StarSchema:
    customers, cust_stats = clean_customers(raw["customers"])
    accounts = raw["accounts"].drop_duplicates(subset="account_id")
    tx, rejects, tx_stats = clean_transactions(raw["transactions"], set(accounts["account_id"]))
    dim_customer = build_dim_customer(customers)
    dim_account = build_dim_account(accounts)
    dim_branch = build_dim_branch(raw["branches"])
    dim_time = build_dim_time()
    fact = build_fact(tx, accounts, dim_customer, dim_account, dim_branch)
    if not fact["time_key"].isin(dim_time["time_key"]).all():
        raise ValueError("Transactions fall outside DimTime range")
    quality = {**tx_stats, **cust_stats, "fact_rows_loaded": len(fact),
               "fraud_rate_in_fact": round(float(fact["is_fraud"].mean()), 5)}
    return StarSchema(dim_customer, dim_account, dim_time, dim_branch, fact, rejects, quality)


# --------------------------------------------------------------------- load

def load_warehouse(star: StarSchema, db_path: Path = config.WAREHOUSE_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(config.SCHEMA_SQL.read_text(encoding="utf-8"))
        conn.execute("PRAGMA foreign_keys = ON")
        for table, df in [("DimCustomer", star.dim_customer), ("DimAccount", star.dim_account),
                          ("DimTime", star.dim_time), ("DimBranch", star.dim_branch),
                          ("FactTransactions", star.fact)]:
            df.to_sql(table, conn, if_exists="append", index=False)
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise ValueError(f"Foreign key violations after load: {violations[:5]}")


def run(raw_dir: Path = config.RAW_DIR, db_path: Path = config.WAREHOUSE_PATH,
        reports_dir: Path = config.REPORTS_DIR) -> StarSchema:
    star = transform(extract(raw_dir))
    load_warehouse(star, db_path)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "etl_quality_report.json").write_text(json.dumps(star.quality, indent=2), encoding="utf-8")
    star.rejects.to_csv(db_path.parent / "rejected_transactions.csv", index=False)
    return star


def main() -> None:
    star = run()
    print(json.dumps(star.quality, indent=2))


if __name__ == "__main__":
    main()
