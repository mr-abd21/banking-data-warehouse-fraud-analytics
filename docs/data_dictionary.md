# Data dictionary

All data is **synthetic** (see README, "Dataset"). Money is in Pakistani rupees (PKR).

## Raw source files (`data/raw/`, produced by `dwfraud.generate_data`)

| File | Columns |
|---|---|
| `customers.csv` | `customer_id`, `gender` (F/M), `birth_year`, `home_city` (some missing on purpose), `home_branch_id`, `income_band` (LOW/MIDDLE/HIGH), `customer_since` (YYYY-MM-DD) |
| `accounts.csv` | `account_id`, `customer_id`, `account_type` (SAVINGS/CURRENT), `branch_id`, `open_date` |
| `branches.csv` | `branch_id`, `branch_name`, `city`, `province` |
| `transactions.csv` | `transaction_id`, `account_id`, `branch_id`, `transaction_datetime` (YYYY-MM-DD HH:MM:SS), `amount`, `transaction_type`, `channel`, `is_fraud` (0/1), `status` |

## Warehouse tables (`data/warehouse/bank_dw.sqlite`, DDL in `sql/star_schema.sql`)

### FactTransactions (grain: one row per transaction)

| Column | Type | Description |
|---|---|---|
| `transaction_key` | INTEGER PK | Surrogate key |
| `transaction_id` | TEXT | Source transaction id (degenerate dimension) |
| `customer_key` | INTEGER FK | to DimCustomer |
| `account_key` | INTEGER FK | to DimAccount |
| `time_key` | INTEGER FK | to DimTime (YYYYMMDD) |
| `branch_key` | INTEGER FK | to DimBranch, branch where the transaction happened |
| `transaction_datetime` | TEXT | Full timestamp, used for intra-day features |
| `transaction_hour` | INTEGER | 0-23 |
| `transaction_amount` | REAL | Amount in PKR, always > 0 (measure) |
| `transaction_type` | TEXT | DEPOSIT, WITHDRAWAL, TRANSFER, PURCHASE, BILL_PAYMENT |
| `channel` | TEXT | BRANCH, ATM, POS, ONLINE |
| `transaction_status` | TEXT | COMPLETED, DECLINED, REVERSED |
| `is_fraud` | INTEGER | Fraud label from the generator (0/1) |

### DimCustomer

| Column | Description |
|---|---|
| `customer_key` | Surrogate key |
| `customer_id` | Source id |
| `gender`, `birth_year` | Demographics |
| `age_band` | Age on 2023-12-31: 18-24, 25-34, 35-44, 45-54, 55-64, 65+ |
| `income_band` | LOW / MIDDLE / HIGH |
| `home_city` | City of home branch; `Unknown` if missing in source |
| `customer_since` | First relationship date |
| `tenure_band` | <3 yrs, 3-7 yrs, 8+ yrs (at end of 2023) |

### DimAccount

`account_key` (surrogate), `account_id`, `account_type`, `open_date`, `home_branch_id`.

### DimTime (one row per day of 2023, including days without transactions)

`time_key` (YYYYMMDD), `full_date`, `day_of_month`, `month`, `month_name`, `quarter`,
`year`, `weekday_number` (1 = Monday), `weekday_name`, `is_weekend`.

### DimBranch

`branch_key` (surrogate), `branch_id`, `branch_name`, `city`, `province`.

### Data-mining output tables

| Table | Grain | Columns |
|---|---|---|
| `TransactionScore` | transaction | `fraud_probability` (Random Forest, Oct-Dec only, NULL before), `is_statistical_outlier`, `is_isolation_outlier` |
| `CustomerSegment` | customer | `cluster_id`, `segment_name`, `txn_per_month`, `avg_amount`, `total_volume` |
| `CustomerRiskScore` | customer | `risk_score` (0-100), `risk_band`, `max_fraud_probability`, `anomaly_rate`, `declined_rate` (Oct-Dec) |

## Model features (`dwfraud/features.py`)

| Feature | Meaning |
|---|---|
| `log_amount` | log(1 + amount) |
| `transaction_hour`, `is_night` | hour, and 1 if 00:00-04:59 |
| `weekday_number`, `is_weekend` | from DimTime |
| `away_from_home` | 1 if the branch city differs from the customer's home city |
| `amount_vs_history` | amount / mean of the customer's previous amounts (1.0 for the first) |
| `log_secs_since_prev` | log seconds since the customer's previous transaction |
| `txns_prev_24h` | number of the customer's transactions in the previous 24 hours |
| `channel_*`, `transaction_type_*` | one-hot encoded categories |
