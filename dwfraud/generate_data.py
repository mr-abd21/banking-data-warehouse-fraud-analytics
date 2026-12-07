"""Generates a SYNTHETIC banking dataset (no real people, accounts or transactions).

Why synthetic: the public fraud datasets suited to this project (e.g. PaySim,
Bank Account Fraud) require a Kaggle login to download and do not contain
branch or customer dimensions. A seeded generator keeps the project fully
reproducible and lets us document exactly how fraud was injected.

The generator also injects common data-quality problems (duplicates, missing
and negative amounts, unknown accounts, invalid timestamps, inconsistent text)
so the ETL step has real cleaning work to do.

Run:  python -m dwfraud.generate_data
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dwfraud import config

BRANCHES = [
    ("BR01", "Blue Area", "Islamabad", "Islamabad Capital Territory"),
    ("BR02", "F-10 Markaz", "Islamabad", "Islamabad Capital Territory"),
    ("BR03", "Saddar", "Rawalpindi", "Punjab"),
    ("BR04", "Gulberg", "Lahore", "Punjab"),
    ("BR05", "Mall Road", "Lahore", "Punjab"),
    ("BR06", "Clifton", "Karachi", "Sindh"),
    ("BR07", "Saddar", "Karachi", "Sindh"),
    ("BR08", "University Road", "Peshawar", "Khyber Pakhtunkhwa"),
    ("BR09", "Kohinoor", "Faisalabad", "Punjab"),
    ("BR10", "Cantt", "Multan", "Punjab"),
    ("BR11", "Jinnah Road", "Quetta", "Balochistan"),
    ("BR12", "Hussainabad", "Hyderabad", "Sindh"),
]

CHANNEL_TYPES = {
    "BRANCH": ["DEPOSIT", "WITHDRAWAL", "TRANSFER"],
    "ATM": ["WITHDRAWAL"],
    "POS": ["PURCHASE"],
    "ONLINE": ["TRANSFER", "BILL_PAYMENT", "PURCHASE"],
}
CHANNELS = list(CHANNEL_TYPES)
CHANNEL_P = [0.15, 0.25, 0.35, 0.25]


def _customers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    home = rng.integers(0, len(BRANCHES), n)
    since = pd.to_datetime("2010-01-01") + pd.to_timedelta(rng.integers(0, 365 * 13, n), unit="D")
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
        "gender": rng.choice(["F", "M"], n),
        "birth_year": rng.integers(1955, 2004, n),
        "home_city": [BRANCHES[h][2] for h in home],
        "home_branch_id": [BRANCHES[h][0] for h in home],
        "income_band": rng.choice(["LOW", "MIDDLE", "HIGH"], n, p=[0.4, 0.45, 0.15]),
        "customer_since": since.strftime("%Y-%m-%d"),
    })


def _accounts(rng: np.random.Generator, customers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = 1
    for cust in customers.itertuples():
        for _ in range(rng.choice([1, 2], p=[0.7, 0.3])):
            opened = pd.Timestamp(cust.customer_since) + pd.Timedelta(days=int(rng.integers(0, 400)))
            opened = min(opened, pd.Timestamp("2022-12-31"))
            rows.append({
                "account_id": f"A{n:06d}",
                "customer_id": cust.customer_id,
                "account_type": rng.choice(["SAVINGS", "CURRENT"], p=[0.65, 0.35]),
                "branch_id": cust.home_branch_id,
                "open_date": opened.strftime("%Y-%m-%d"),
            })
            n += 1
    return pd.DataFrame(rows)


def _normal_transactions(rng, customers, accounts) -> pd.DataFrame:
    start = pd.Timestamp(config.PERIOD_START)
    days = (pd.Timestamp(config.PERIOD_END) - start).days + 1
    # Each customer has their own activity level and typical amount.
    profile = customers.set_index("customer_id")
    income_scale = {"LOW": 7.6, "MIDDLE": 8.3, "HIGH": 9.2}  # log PKR
    activity = dict(zip(customers.customer_id, rng.gamma(2.0, 4.0, len(customers)) + 1))
    branch_ids = [b[0] for b in BRANCHES]
    frames = []
    for acc in accounts.itertuples():
        cust = profile.loc[acc.customer_id]
        count = rng.poisson(activity[acc.customer_id] * 12)
        if count == 0:
            continue
        day = rng.integers(0, days, count)
        # Daytime-heavy hour distribution.
        hour = rng.choice(24, count, p=_hour_probabilities())
        minute = rng.integers(0, 60, count)
        second = rng.integers(0, 60, count)
        ts = start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour, unit="h") \
            + pd.to_timedelta(minute, unit="m") + pd.to_timedelta(second, unit="s")
        channel = rng.choice(CHANNELS, count, p=CHANNEL_P)
        ttype = [rng.choice(CHANNEL_TYPES[c]) for c in channel]
        amount = np.round(np.exp(rng.normal(income_scale[cust.income_band], 0.7, count)), 2)
        away = rng.random(count) < 0.08
        branch = np.where(away, rng.choice(branch_ids, count), acc.branch_id)
        frames.append(pd.DataFrame({
            "account_id": acc.account_id,
            "branch_id": branch,
            "transaction_datetime": ts,
            "amount": amount,
            "transaction_type": ttype,
            "channel": channel,
            "is_fraud": 0,
        }))
    return pd.concat(frames, ignore_index=True)


def _hour_probabilities() -> np.ndarray:
    weights = np.array([1, 0.5, 0.3, 0.3, 0.4, 1, 3, 6, 9, 10, 10, 10,
                        10, 9, 9, 9, 9, 9, 8, 7, 6, 4, 3, 2], dtype=float)
    return weights / weights.sum()


def _inject_fraud(rng, tx: pd.DataFrame, accounts: pd.DataFrame, rate: float = 0.012) -> pd.DataFrame:
    """Turns a sample of transactions into fraud.

    70% are 'pattern' fraud: much larger amount, night-time, ONLINE/ATM, at a
    branch away from home, sometimes followed by a quick burst of more fraud.
    30% are 'stealth' fraud that look almost normal, so a perfect classifier
    is not possible (closer to reality).
    """
    tx = tx.copy()
    idx = rng.choice(tx.index, int(len(tx) * rate), replace=False)
    branch_ids = [b[0] for b in BRANCHES]
    burst_rows = []
    for i in idx:
        tx.at[i, "is_fraud"] = 1
        if rng.random() < 0.7:
            ts = tx.at[i, "transaction_datetime"].normalize() + pd.Timedelta(
                hours=int(rng.integers(0, 5)), minutes=int(rng.integers(0, 60)))
            channel = rng.choice(["ONLINE", "ATM"])
            tx.at[i, "transaction_datetime"] = ts
            tx.at[i, "channel"] = channel
            tx.at[i, "transaction_type"] = "WITHDRAWAL" if channel == "ATM" else "TRANSFER"
            tx.at[i, "amount"] = round(float(tx.at[i, "amount"]) * rng.uniform(4, 12), 2)
            tx.at[i, "branch_id"] = rng.choice(branch_ids)
            if rng.random() < 0.3:
                for k in range(int(rng.integers(1, 4))):
                    burst = tx.loc[i].copy()
                    burst["transaction_datetime"] = ts + pd.Timedelta(minutes=int(rng.integers(2, 30)) * (k + 1))
                    burst["amount"] = round(float(burst["amount"]) * rng.uniform(0.5, 1.0), 2)
                    burst_rows.append(burst)
        else:
            tx.at[i, "channel"] = "ONLINE"
            tx.at[i, "transaction_type"] = rng.choice(["TRANSFER", "PURCHASE"])
            tx.at[i, "amount"] = round(float(tx.at[i, "amount"]) * rng.uniform(1.0, 2.5), 2)
    if burst_rows:
        tx = pd.concat([tx, pd.DataFrame(burst_rows)], ignore_index=True)
    return tx


def _finalise(rng, tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.sort_values("transaction_datetime").reset_index(drop=True)
    n = len(tx)
    # Fraud is declined more often than normal activity, but most still completes.
    declined_p = np.where(tx["is_fraud"] == 1, 0.15, 0.02)
    roll = rng.random(n)
    tx["status"] = np.where(roll < declined_p, "DECLINED",
                            np.where(roll < declined_p + 0.01, "REVERSED", "COMPLETED"))
    tx.insert(0, "transaction_id", [f"T{i:07d}" for i in range(1, n + 1)])
    tx["transaction_datetime"] = tx["transaction_datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return tx


def _inject_quality_issues(rng, tx: pd.DataFrame, customers: pd.DataFrame):
    """Adds realistic dirt that the ETL must clean. Returns (transactions, customers)."""
    tx = tx.copy()
    n = len(tx)

    def pick(rate):
        return rng.choice(n, max(1, int(n * rate)), replace=False)

    tx["amount"] = tx["amount"].astype(object)
    tx.loc[pick(0.003), "amount"] = np.nan                                  # missing amount
    neg = pick(0.002)
    tx.loc[neg, "amount"] = -tx.loc[neg, "amount"].astype(float)            # sign error
    tx.loc[pick(0.001), "account_id"] = "A999999"                           # unknown account
    tx.loc[pick(0.001), "transaction_datetime"] = "N/A"                     # invalid timestamp
    messy = pick(0.05)
    tx.loc[messy, "channel"] = tx.loc[messy, "channel"].str.lower() + " "   # inconsistent text
    dupes = tx.loc[pick(0.005)]
    tx = pd.concat([tx, dupes], ignore_index=True)                          # duplicate rows
    tx = tx.sample(frac=1.0, random_state=int(rng.integers(0, 10_000))).reset_index(drop=True)

    customers = customers.copy()
    customers.loc[rng.choice(len(customers), max(1, len(customers) // 50), replace=False), "home_city"] = None
    return tx, customers


def generate(n_customers: int = 600, seed: int = config.RANDOM_SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    customers = _customers(rng, n_customers)
    accounts = _accounts(rng, customers)
    tx = _normal_transactions(rng, customers, accounts)
    tx = _inject_fraud(rng, tx, accounts)
    tx = _finalise(rng, tx)
    tx, customers = _inject_quality_issues(rng, tx, customers)
    branches = pd.DataFrame(BRANCHES, columns=["branch_id", "branch_name", "city", "province"])
    return {"customers": customers, "accounts": accounts, "branches": branches, "transactions": tx}


def write_raw(data: dict[str, pd.DataFrame], out_dir=config.RAW_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in data.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)


def main() -> None:
    data = generate()
    write_raw(data)
    tx = data["transactions"]
    print(f"Wrote synthetic raw data to {config.RAW_DIR}: "
          f"{len(data['customers'])} customers, {len(data['accounts'])} accounts, "
          f"{len(tx)} transaction rows (fraud rate {tx['is_fraud'].mean():.2%})")


if __name__ == "__main__":
    main()
