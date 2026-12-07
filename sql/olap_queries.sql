-- =====================================================================
-- Example analytical (OLAP-style) queries on the star schema.
-- Each query joins the fact table to the dimensions it needs.
-- Statements end with a semicolon and are all executed by tests/test_olap.py.
-- =====================================================================

-- Q1. Roll-up: transaction count and amount by quarter and month
SELECT t.year, t.quarter, t.month, t.month_name,
       COUNT(*)                         AS transactions,
       ROUND(SUM(f.transaction_amount), 2) AS total_amount,
       ROUND(AVG(f.transaction_amount), 2) AS avg_amount
FROM FactTransactions f
JOIN DimTime t ON t.time_key = f.time_key
GROUP BY t.year, t.quarter, t.month, t.month_name
ORDER BY t.year, t.month;

-- Q2. Branch x quarter fraud rate (source of the fraud heatmap)
SELECT b.city, b.branch_name, t.quarter,
       COUNT(*)                          AS transactions,
       SUM(f.is_fraud)                   AS fraud_transactions,
       ROUND(100.0 * AVG(f.is_fraud), 2) AS fraud_rate_pct
FROM FactTransactions f
JOIN DimBranch b ON b.branch_key = f.branch_key
JOIN DimTime t   ON t.time_key = f.time_key
GROUP BY b.city, b.branch_name, t.quarter
ORDER BY fraud_rate_pct DESC;

-- Q3. Slice: night-time (00:00-04:59) ONLINE transactions only, by weekday
SELECT t.weekday_name,
       COUNT(*)                          AS transactions,
       ROUND(100.0 * AVG(f.is_fraud), 2) AS fraud_rate_pct
FROM FactTransactions f
JOIN DimTime t ON t.time_key = f.time_key
WHERE f.channel = 'ONLINE' AND f.transaction_hour BETWEEN 0 AND 4
GROUP BY t.weekday_number, t.weekday_name
ORDER BY t.weekday_number;

-- Q4. Dice: channel x transaction type for HIGH income customers in Q4
SELECT f.channel, f.transaction_type,
       COUNT(*) AS transactions,
       ROUND(SUM(f.transaction_amount), 2) AS total_amount
FROM FactTransactions f
JOIN DimCustomer c ON c.customer_key = f.customer_key
JOIN DimTime t     ON t.time_key = f.time_key
WHERE c.income_band = 'HIGH' AND t.quarter = 4
GROUP BY f.channel, f.transaction_type
ORDER BY total_amount DESC;

-- Q5. Drill-down: from province to city to branch (volume of completed transactions)
SELECT b.province, b.city, b.branch_name,
       COUNT(*) AS transactions,
       ROUND(SUM(f.transaction_amount), 2) AS total_amount
FROM FactTransactions f
JOIN DimBranch b ON b.branch_key = f.branch_key
WHERE f.transaction_status = 'COMPLETED'
GROUP BY b.province, b.city, b.branch_name
ORDER BY b.province, b.city, total_amount DESC;

-- Q6. Top 10 riskiest customers with their segment (uses data-mining output tables)
SELECT c.customer_id, c.home_city, c.income_band, s.segment_name,
       r.risk_score, r.risk_band, ROUND(r.max_fraud_probability, 3) AS max_fraud_probability
FROM CustomerRiskScore r
JOIN DimCustomer c          ON c.customer_key = r.customer_key
LEFT JOIN CustomerSegment s ON s.customer_key = r.customer_key
ORDER BY r.risk_score DESC
LIMIT 10;

-- Q7. Segment profile: customer-level averages from CustomerSegment, joined to a
--     separate transaction-level fraud rate (two aggregates, so no join fan-out)
SELECT p.segment_name, p.customers, p.avg_txn_per_month, p.avg_amount, fr.fraud_rate_pct
FROM (
    SELECT segment_name,
           COUNT(*)                      AS customers,
           ROUND(AVG(txn_per_month), 2)  AS avg_txn_per_month,
           ROUND(AVG(avg_amount), 2)     AS avg_amount
    FROM CustomerSegment
    GROUP BY segment_name
) p
JOIN (
    SELECT s.segment_name, ROUND(100.0 * AVG(f.is_fraud), 2) AS fraud_rate_pct
    FROM CustomerSegment s
    JOIN FactTransactions f ON f.customer_key = s.customer_key
    GROUP BY s.segment_name
) fr ON fr.segment_name = p.segment_name
ORDER BY p.customers DESC;
