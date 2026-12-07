# Architecture and schema diagrams

## Pipeline

```mermaid
flowchart LR
    G["generate_data.py<br/>synthetic raw CSVs"] --> E["etl.py<br/>extract, clean, transform"]
    E -->|rejects + quality report| Q[("rejected_transactions.csv<br/>etl_quality_report.json")]
    E --> W[("SQLite warehouse<br/>star schema")]
    W --> F["features.py"]
    F --> A["fraud_detection.py<br/>LogReg + Random Forest"]
    F --> B["anomaly_detection.py<br/>robust z-score + Isolation Forest"]
    F --> C["segmentation.py<br/>K-Means"]
    A --> R["risk_scores.py"]
    B --> R
    A & B & C & R -->|write back| W
    W --> P["powerbi/data/*.csv"] --> PBI["Power BI dashboard"]
    W --> FIG["reports/figures/*.png"]
```

`python -m dwfraud.run_all` runs every step in this order.

## Star schema

```mermaid
erDiagram
    DimCustomer ||--o{ FactTransactions : customer_key
    DimAccount  ||--o{ FactTransactions : account_key
    DimTime     ||--o{ FactTransactions : time_key
    DimBranch   ||--o{ FactTransactions : branch_key
    FactTransactions ||--o| TransactionScore : transaction_key
    DimCustomer ||--o| CustomerSegment : customer_key
    DimCustomer ||--o| CustomerRiskScore : customer_key

    FactTransactions {
        int transaction_key PK
        text transaction_id "degenerate dimension"
        int customer_key FK
        int account_key FK
        int time_key FK
        int branch_key FK
        text transaction_datetime
        int transaction_hour
        real transaction_amount "measure"
        text transaction_type
        text channel
        text transaction_status
        int is_fraud
    }
    DimCustomer {
        int customer_key PK
        text customer_id
        text gender
        text age_band
        text income_band
        text home_city
        text tenure_band
    }
    DimAccount {
        int account_key PK
        text account_id
        text account_type
        text open_date
    }
    DimTime {
        int time_key PK "YYYYMMDD"
        text full_date
        int day_of_month
        int month
        int quarter
        int year
        text weekday_name
        int is_weekend
    }
    DimBranch {
        int branch_key PK
        text branch_id
        text branch_name
        text city
        text province
    }
```
