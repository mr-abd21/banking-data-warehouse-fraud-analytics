# Power BI dashboard: setup guide

> **Status:** this repository does **not** contain a `.pbix` file. Power BI Desktop
> was not available on the machine used for the 2026 reconstruction, so the
> dashboard was not built or verified here. Everything needed to build it is
> provided: the data exports, the model relationships, the DAX measures and the
> page layout below. The PNG charts in `reports/figures/` are matplotlib previews
> of the same analysis, not Power BI screenshots.

## 1. Produce the data

```powershell
python -m dwfraud.run_all
```

This writes eight CSV files to `powerbi/data/` (git-ignored because they are generated):

| File | Type | Rows (default run) |
|---|---|---|
| `FactTransactions.csv` | fact | 83,332 |
| `DimCustomer.csv`, `DimAccount.csv`, `DimTime.csv`, `DimBranch.csv` | dimensions | 600 / 770 / 365 / 12 |
| `TransactionScore.csv` | mining output, one row per transaction | 83,332 |
| `CustomerSegment.csv`, `CustomerRiskScore.csv` | mining output, one row per customer | 600 |

## 2. Load into Power BI Desktop

1. **Home > Get data > Text/CSV**, load each of the eight files.
2. In Power Query, set types: keys and counts = Whole number, `transaction_amount` and
   scores = Decimal number, `full_date` = Date, `transaction_datetime` = Date/Time.
3. In `DimTime`, rename `full_date` to `Date`, then **Table tools > Mark as date table**
   using `Date`.

Alternative: connect directly to `data/warehouse/bank_dw.sqlite` through a SQLite ODBC
driver (**Get data > ODBC**). The CSV route needs no extra driver.

## 3. Relationships (Model view)

All single direction, from the fact (many) to the dimension (one):

| From | To |
|---|---|
| `FactTransactions[customer_key]` | `DimCustomer[customer_key]` |
| `FactTransactions[account_key]` | `DimAccount[account_key]` |
| `FactTransactions[time_key]` | `DimTime[time_key]` |
| `FactTransactions[branch_key]` | `DimBranch[branch_key]` |
| `TransactionScore[transaction_key]` | `FactTransactions[transaction_key]` (one-to-one) |
| `CustomerSegment[customer_key]` | `DimCustomer[customer_key]` (one-to-one) |
| `CustomerRiskScore[customer_key]` | `DimCustomer[customer_key]` (one-to-one) |

This is the star schema: every filter flows from a dimension into the fact table.

## 4. Measures

Create the measures in [`measures.dax`](measures.dax).

## 5. Dashboard pages

| # | Page | Visuals |
|---|---|---|
| 1 | Overall summary | Cards: Total Transactions, Total Amount, Average Amount, Active Customers, Completed Rate %. Donut: amount by `channel`. Slicers: `DimTime[quarter]`, `DimBranch[province]` |
| 2 | Transaction trends | Line + clustered column: Total Transactions and Total Amount by `DimTime[month_name]` (sort by `month`). Line: Amount YTD. Card: Amount MoM Change % |
| 3 | Fraud and suspicious activity | Cards: Fraud Transactions, Fraud Rate %, Fraud Amount, Flagged Anomalies, Model Alerts (Q4). Column: Fraud Rate % by `transaction_hour`. Stacked bar: fraud by `channel` and `transaction_type` |
| 4 | Branch heatmap | Matrix: rows `DimBranch[city]` > `branch_name`, columns `DimTime[month_name]`, values Fraud Rate %, background conditional formatting (white to red). Filled map: Total Amount by `DimBranch[city]` |
| 5 | Customer segmentation | Scatter: X `CustomerSegment[txn_per_month]`, Y `CustomerSegment[avg_amount]`, legend `segment_name`, details `customer_key`. Table: segment, Customers in Segment, Segment Volume Share % |
| 6 | Customer risk scores | Column chart on binned `risk_score`, donut: customers by `risk_band`, table: top 20 customers by `risk_score` with `home_city`, `segment_name`, `max_fraud_probability` |
| 7 | Volume and amount analysis | Column: Total Amount by `transaction_type`; clustered bar: Amount per Customer by `DimCustomer[income_band]`; card: Large Transactions (>100k); decomposition tree: Total Amount by province > city > channel |

Add a text box on every page: "Synthetic data generated for coursework; not real
bank transactions."
