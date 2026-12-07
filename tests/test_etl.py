import sqlite3
from contextlib import closing

import pandas as pd

from dwfraud import etl, generate_data


def test_generator_is_deterministic_and_labelled():
    a = generate_data.generate(n_customers=30, seed=1)["transactions"]
    b = generate_data.generate(n_customers=30, seed=1)["transactions"]
    pd.testing.assert_frame_equal(a, b)
    assert set(a["is_fraud"].unique()) <= {0, 1}
    assert 0.005 < a["is_fraud"].mean() < 0.05


def test_cleaning_removes_each_kind_of_bad_row():
    tx = pd.DataFrame({
        "transaction_id": ["T1", "T1", "T2", "T3", "T4", "T5", "T6"],
        "account_id": ["A1", "A1", "A1", "A1", "A9", "A1", " a1 "],
        "branch_id": ["BR01"] * 7,
        "transaction_datetime": ["2023-01-01 10:00:00"] * 3 + ["N/A"] + ["2023-01-01 10:00:00"] * 3,
        "amount": ["10.5", "10.5", "-3", "4", "5", None, "7"],
        "transaction_type": ["PURCHASE"] * 7,
        "channel": ["POS", "POS", "POS", "POS", "POS", "POS", " pos "],
        "status": ["COMPLETED"] * 7,
        "is_fraud": ["0"] * 7,
    })
    clean, rejects, stats = etl.clean_transactions(tx, known_accounts={"A1"})
    assert stats["duplicates_removed"] == 1
    assert sorted(clean["transaction_id"]) == ["T1", "T6"]
    assert clean.loc[clean.transaction_id == "T6", "channel"].item() == "POS"   # trimmed + upper-cased
    assert clean.loc[clean.transaction_id == "T6", "account_id"].item() == "A1"
    reasons = dict(zip(rejects["transaction_id"], rejects["reject_reason"]))
    assert reasons == {"T2": "non_positive_amount", "T3": "invalid_timestamp",
                       "T4": "unknown_account", "T5": "missing_amount"}


def test_dim_time_attributes():
    dim = etl.build_dim_time("2023-03-15", "2023-03-19").set_index("time_key")
    row = dim.loc[20230315]
    assert row["weekday_name"] == "Wednesday" and row["weekday_number"] == 3
    assert row["quarter"] == 1 and row["month_name"] == "March" and row["is_weekend"] == 0
    assert dim.loc[20230318, "is_weekend"] == 1  # Saturday


def test_surrogate_keys_are_unique_and_contiguous(warehouse):
    _, star = warehouse
    for df, key in [(star.dim_customer, "customer_key"), (star.dim_account, "account_key"),
                    (star.dim_branch, "branch_key"), (star.fact, "transaction_key")]:
        assert df[key].is_unique
        assert df[key].min() == 1 and df[key].max() == len(df)


def test_every_fact_row_joins_to_every_dimension(warehouse):
    db, star = warehouse
    with closing(sqlite3.connect(db)) as conn:
        joined = conn.execute("""
            SELECT COUNT(*) FROM FactTransactions f
            JOIN DimCustomer c ON c.customer_key = f.customer_key
            JOIN DimAccount a  ON a.account_key = f.account_key
            JOIN DimTime t     ON t.time_key = f.time_key
            JOIN DimBranch b   ON b.branch_key = f.branch_key""").fetchone()[0]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert joined == len(star.fact)


def test_fact_contains_only_valid_rows(warehouse):
    _, star = warehouse
    assert (star.fact["transaction_amount"] > 0).all()
    assert star.fact["transaction_id"].is_unique
    assert star.quality["raw_rows"] == (star.quality["clean_rows"] + star.quality["rejected_rows"]
                                        + star.quality["duplicates_removed"])
