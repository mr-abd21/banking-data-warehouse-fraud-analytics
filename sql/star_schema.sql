-- =====================================================================
-- Banking data warehouse: star schema (SQLite dialect; standard SQL types)
--
-- Grain of FactTransactions: ONE ROW PER BANKING TRANSACTION.
-- Every dimension uses an integer surrogate key (…_key); the natural key
-- from the source system (…_id) is kept as an attribute.
-- =====================================================================

DROP TABLE IF EXISTS FactTransactions;
DROP TABLE IF EXISTS DimCustomer;
DROP TABLE IF EXISTS DimAccount;
DROP TABLE IF EXISTS DimTime;
DROP TABLE IF EXISTS DimBranch;
DROP TABLE IF EXISTS CustomerSegment;
DROP TABLE IF EXISTS CustomerRiskScore;
DROP TABLE IF EXISTS TransactionScore;

CREATE TABLE DimCustomer (
    customer_key        INTEGER PRIMARY KEY,         -- surrogate key
    customer_id         TEXT    NOT NULL UNIQUE,     -- natural key from source
    gender              TEXT    NOT NULL,
    birth_year          INTEGER NOT NULL,
    age_band            TEXT    NOT NULL,            -- e.g. '25-34' (age on 2023-12-31)
    income_band         TEXT    NOT NULL,            -- LOW / MIDDLE / HIGH
    home_city           TEXT    NOT NULL,            -- 'Unknown' when missing in source
    customer_since      TEXT    NOT NULL,            -- YYYY-MM-DD
    tenure_band         TEXT    NOT NULL             -- '<3 yrs', '3-7 yrs', '8+ yrs'
);

CREATE TABLE DimAccount (
    account_key         INTEGER PRIMARY KEY,
    account_id          TEXT    NOT NULL UNIQUE,
    account_type        TEXT    NOT NULL,            -- SAVINGS / CURRENT
    open_date           TEXT    NOT NULL,
    home_branch_id      TEXT    NOT NULL
);

CREATE TABLE DimTime (
    time_key            INTEGER PRIMARY KEY,         -- YYYYMMDD (smart key, one row per day)
    full_date           TEXT    NOT NULL UNIQUE,
    day_of_month        INTEGER NOT NULL,
    month               INTEGER NOT NULL,
    month_name          TEXT    NOT NULL,
    quarter             INTEGER NOT NULL,
    year                INTEGER NOT NULL,
    weekday_number      INTEGER NOT NULL,            -- 1 = Monday ... 7 = Sunday
    weekday_name        TEXT    NOT NULL,
    is_weekend          INTEGER NOT NULL
);

CREATE TABLE DimBranch (
    branch_key          INTEGER PRIMARY KEY,
    branch_id           TEXT    NOT NULL UNIQUE,
    branch_name         TEXT    NOT NULL,
    city                TEXT    NOT NULL,
    province            TEXT    NOT NULL
);

CREATE TABLE FactTransactions (
    transaction_key       INTEGER PRIMARY KEY,
    transaction_id        TEXT    NOT NULL UNIQUE,   -- degenerate dimension
    customer_key          INTEGER NOT NULL REFERENCES DimCustomer (customer_key),
    account_key           INTEGER NOT NULL REFERENCES DimAccount (account_key),
    time_key              INTEGER NOT NULL REFERENCES DimTime (time_key),
    branch_key            INTEGER NOT NULL REFERENCES DimBranch (branch_key),
    transaction_datetime  TEXT    NOT NULL,          -- kept for intra-day features (bursts)
    transaction_hour      INTEGER NOT NULL,
    transaction_amount    REAL    NOT NULL CHECK (transaction_amount > 0),
    transaction_type      TEXT    NOT NULL,          -- DEPOSIT, WITHDRAWAL, TRANSFER, PURCHASE, BILL_PAYMENT
    channel               TEXT    NOT NULL,          -- BRANCH, ATM, POS, ONLINE
    transaction_status    TEXT    NOT NULL,          -- COMPLETED, DECLINED, REVERSED
    is_fraud              INTEGER NOT NULL CHECK (is_fraud IN (0, 1))
);

CREATE INDEX ix_fact_customer ON FactTransactions (customer_key);
CREATE INDEX ix_fact_time     ON FactTransactions (time_key);
CREATE INDEX ix_fact_branch   ON FactTransactions (branch_key);

-- ---------------------------------------------------------------------
-- Data-mining results, written back so the BI layer can use them.
-- ---------------------------------------------------------------------

CREATE TABLE TransactionScore (
    transaction_key       INTEGER PRIMARY KEY REFERENCES FactTransactions (transaction_key),
    fraud_probability     REAL,                      -- Random Forest, test period only (Oct-Dec)
    is_statistical_outlier INTEGER NOT NULL,         -- robust z-score rule
    is_isolation_outlier  INTEGER NOT NULL           -- Isolation Forest
);

CREATE TABLE CustomerSegment (
    customer_key          INTEGER PRIMARY KEY REFERENCES DimCustomer (customer_key),
    cluster_id            INTEGER NOT NULL,
    segment_name          TEXT    NOT NULL,
    txn_per_month         REAL    NOT NULL,
    avg_amount            REAL    NOT NULL,
    total_volume          REAL    NOT NULL
);

CREATE TABLE CustomerRiskScore (
    customer_key          INTEGER PRIMARY KEY REFERENCES DimCustomer (customer_key),
    risk_score            REAL    NOT NULL CHECK (risk_score BETWEEN 0 AND 100),
    risk_band             TEXT    NOT NULL,          -- LOW / MEDIUM / HIGH
    max_fraud_probability REAL    NOT NULL,
    anomaly_rate          REAL    NOT NULL,
    declined_rate         REAL    NOT NULL
);
