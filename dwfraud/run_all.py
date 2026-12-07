"""Runs the complete pipeline:

raw data -> ETL -> star schema -> data mining -> results written back to the
warehouse -> CSV exports for Power BI -> report JSON files and preview charts.

Run:  python -m dwfraud.run_all            (re-uses data/raw if present)
      python -m dwfraud.run_all --regenerate
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
import time
from pathlib import Path

import pandas as pd

from dwfraud import (anomaly_detection, config, etl, features, figures, fraud_detection, generate_data,
                     risk_scores, segmentation)

EXPORT_TABLES = ["FactTransactions", "DimCustomer", "DimAccount", "DimTime", "DimBranch",
                 "TransactionScore", "CustomerSegment", "CustomerRiskScore"]


def write_back(db_path: Path, feats: pd.DataFrame, rf_proba: pd.Series, anomalies: pd.DataFrame,
               segments_df: pd.DataFrame, risk_df: pd.DataFrame) -> None:
    scores = pd.DataFrame({
        "transaction_key": feats["transaction_key"],
        "fraud_probability": rf_proba.reindex(feats.index).round(4),
        "is_statistical_outlier": anomalies["is_statistical_outlier"],
        "is_isolation_outlier": anomalies["is_isolation_outlier"],
    })
    seg = segments_df[["customer_key", "cluster_id", "segment_name", "txn_per_month",
                       "avg_amount", "total_volume"]].round(2)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        for table, df in [("TransactionScore", scores), ("CustomerSegment", seg), ("CustomerRiskScore", risk_df)]:
            conn.execute(f"DELETE FROM {table}")
            df.to_sql(table, conn, if_exists="append", index=False)


def export_for_powerbi(db_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        for table in EXPORT_TABLES:
            pd.read_sql_query(f"SELECT * FROM {table}", conn).to_csv(out_dir / f"{table}.csv", index=False)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def run(regenerate: bool = False) -> dict:
    started = time.time()
    if regenerate or not (config.RAW_DIR / "transactions.csv").exists():
        print("1/7 Generating synthetic raw data ...")
        generate_data.write_raw(generate_data.generate())
    print("2/7 ETL into star schema ...")
    star = etl.run()

    print("3/7 Building features ...")
    feats = features.add_features(features.load_transactions())

    print("4/7 Fraud detection ...")
    fraud_metrics, rf_proba, importances = fraud_detection.run(feats)
    print("5/7 Anomaly detection and segmentation ...")
    anomalies, anomaly_summary = anomaly_detection.run(feats)
    segments_df, segment_summary = segmentation.run(feats)
    risk_df = risk_scores.run(feats, rf_proba, anomalies)

    print("6/7 Writing results to warehouse and exporting CSVs for Power BI ...")
    write_back(config.WAREHOUSE_PATH, feats, rf_proba, anomalies, segments_df, risk_df)
    export_for_powerbi(config.WAREHOUSE_PATH, config.POWERBI_DATA_DIR)

    print("7/7 Reports and charts ...")
    reports = config.REPORTS_DIR
    _write_json(reports / "fraud_detection_metrics.json", fraud_metrics)
    _write_json(reports / "anomaly_detection_summary.json", anomaly_summary)
    _write_json(reports / "segmentation_summary.json", segment_summary)
    _write_json(reports / "risk_score_summary.json", {
        "customers_scored": len(risk_df),
        "band_counts": risk_df["risk_band"].value_counts().to_dict(),
        "top_10": risk_df.sort_values("risk_score", ascending=False).head(10).to_dict(orient="records"),
    })
    for name, m in fraud_metrics["models"].items():
        figures.confusion_matrix_plot(m["confusion_matrix"], name.replace("_", " ").title(),
                                      config.FIGURES_DIR / f"confusion_matrix_{name}.png")
    figures.feature_importance_plot(importances, config.FIGURES_DIR / "feature_importance_random_forest.png")
    figures.build_all()

    summary = {"etl": star.quality, "fraud": fraud_metrics["models"],
               "segments_k": segment_summary["chosen_k"], "seconds": round(time.time() - started, 1)}
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regenerate", action="store_true", help="re-create the synthetic raw data")
    run(parser.parse_args().regenerate)


if __name__ == "__main__":
    main()
