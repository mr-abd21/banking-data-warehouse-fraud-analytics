# Project context

Notes for future maintainers (and AI coding sessions).

## What this is

December 2026 reconstruction of a 2024 **Data Warehousing and Data Mining** course
project (NUST, grade A). Keep it at undergraduate level: pandas + scikit-learn +
SQLite, no deep learning, no cloud services.

## Layout

| Path | Purpose |
|---|---|
| `dwfraud/config.py` | Paths, seed, data period, train/test cut-off (2023-10-01) |
| `dwfraud/generate_data.py` | Seeded synthetic data with injected fraud and dirty rows |
| `dwfraud/etl.py` | Clean, build dimensions with surrogate keys, build fact, load SQLite |
| `dwfraud/features.py` | Reads the star schema back; leak-free per-transaction features |
| `dwfraud/fraud_detection.py` | Logistic Regression + Random Forest, chronological split |
| `dwfraud/anomaly_detection.py` | Robust z-score + Isolation Forest |
| `dwfraud/segmentation.py` | K-Means (k 3-5 by silhouette), segment naming |
| `dwfraud/risk_scores.py` | Weighted heuristic risk score for Q4 |
| `dwfraud/figures.py` | Matplotlib preview charts |
| `dwfraud/run_all.py` | Whole pipeline; writes results back and exports Power BI CSVs |
| `sql/star_schema.sql`, `sql/olap_queries.sql` | DDL and example analytical queries |
| `powerbi/` | DAX measures and setup guide (no PBIX) |
| `reports/` | Committed outputs of the default run (JSON metrics, PNG charts) |
| `tests/` | pytest suite using a small generated dataset |

## Key decisions

- Synthetic data because suitable public datasets need a Kaggle login and lack
  branch/customer dimensions. Always label it as synthetic.
- Fact grain = one transaction; `DimTime` at day grain; full timestamp kept in the fact.
- Rejected rows are kept with a reason, not silently dropped.
- Features only use past behaviour; train Jan-Sep, test Oct-Dec.
- Mining outputs are stored in separate tables (`TransactionScore`, `CustomerSegment`,
  `CustomerRiskScore`) rather than altering dimensions.

## Status

- Pipeline runs end to end in ~15 s; 13/13 tests pass.
- Power BI dashboard not built (Power BI Desktop unavailable); setup files provided.

## Possible future work

- Build and commit the PBIX once Power BI Desktop is available, with screenshots.
- Tune the fraud threshold on a validation month instead of using 0.5.
