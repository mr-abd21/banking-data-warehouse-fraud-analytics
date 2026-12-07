"""Static PNG charts built from the warehouse with matplotlib.

These are previews of the analysis for the README. They are NOT the Power BI
dashboard; see powerbi/POWERBI_SETUP.md for that.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from dwfraud import config  # noqa: E402


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def monthly_trend(conn, out_dir: Path) -> None:
    df = pd.read_sql_query("""
        SELECT t.month, COUNT(*) AS transactions, SUM(f.transaction_amount) / 1e6 AS amount_m
        FROM FactTransactions f JOIN DimTime t ON t.time_key = f.time_key
        GROUP BY t.month ORDER BY t.month""", conn)
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(df["month"], df["transactions"], color="#9db4d0", label="Transactions")
    ax1.set_xlabel("Month (2023, synthetic data)")
    ax1.set_ylabel("Transactions")
    ax2 = ax1.twinx()
    ax2.plot(df["month"], df["amount_m"], color="#c0504d", marker="o", label="Amount (PKR m)")
    ax2.set_ylabel("Amount (PKR million)")
    ax1.set_xticks(range(1, 13))
    ax1.set_title("Monthly transaction count and amount")
    _save(fig, out_dir / "monthly_trend.png")


def fraud_heatmap(conn, out_dir: Path) -> None:
    df = pd.read_sql_query("""
        SELECT b.city || ' - ' || b.branch_name AS branch, t.month, AVG(f.is_fraud) * 100 AS fraud_pct
        FROM FactTransactions f
        JOIN DimTime t ON t.time_key = f.time_key
        JOIN DimBranch b ON b.branch_key = f.branch_key
        GROUP BY branch, t.month""", conn)
    pivot = df.pivot(index="branch", columns="month", values="fraud_pct").sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(pivot.values, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("Month (2023)")
    ax.set_title("Fraud rate (%) by branch and month - synthetic data")
    fig.colorbar(im, ax=ax, label="% of transactions labelled fraud")
    _save(fig, out_dir / "fraud_heatmap_branch_month.png")


def segments(conn, out_dir: Path) -> None:
    df = pd.read_sql_query("SELECT * FROM CustomerSegment", conn)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, g in df.groupby("segment_name"):
        ax.scatter(g["txn_per_month"], g["avg_amount"], s=12, label=f"{name} ({len(g)})", alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(plain)
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Transactions per month (log)")
    ax.set_ylabel("Average amount, PKR (log)")
    ax.set_title("K-Means customer segments")
    ax.legend(fontsize=8)
    _save(fig, out_dir / "customer_segments.png")


def risk_distribution(conn, out_dir: Path) -> None:
    df = pd.read_sql_query("SELECT risk_score FROM CustomerRiskScore", conn)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["risk_score"], bins=25, color="#8064a2")
    for x in (30, 60):
        ax.axvline(x, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Customer risk score (Q4)")
    ax.set_ylabel("Customers")
    ax.set_title("Customer risk score distribution (bands at 30 and 60)")
    _save(fig, out_dir / "risk_score_distribution.png")


def confusion_matrix_plot(cm: dict, title: str, path: Path) -> None:
    values = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(values, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{values[i][j]:,}", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], ["Pred: legit", "Pred: fraud"])
    ax.set_yticks([0, 1], ["Actual: legit", "Actual: fraud"])
    ax.set_title(title)
    _save(fig, path)


def feature_importance_plot(importances: pd.Series, path: Path) -> None:
    top = importances.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(top.index, top.values, color="#4f81bd")
    ax.set_title("Random Forest feature importance")
    _save(fig, path)


def build_all(db_path: Path = config.WAREHOUSE_PATH, out_dir: Path = config.FIGURES_DIR) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        monthly_trend(conn, out_dir)
        fraud_heatmap(conn, out_dir)
        segments(conn, out_dir)
        risk_distribution(conn, out_dir)
