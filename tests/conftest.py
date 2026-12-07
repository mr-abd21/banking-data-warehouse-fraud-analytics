"""Shared fixtures: a small synthetic dataset pushed through the real ETL into a temp warehouse."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dwfraud import etl, features, generate_data  # noqa: E402


@pytest.fixture(scope="session")
def raw_small():
    return generate_data.generate(n_customers=80, seed=7)


@pytest.fixture(scope="session")
def warehouse(tmp_path_factory, raw_small):
    base = tmp_path_factory.mktemp("dw")
    raw_dir = base / "raw"
    generate_data.write_raw(raw_small, raw_dir)
    db = base / "warehouse" / "test_dw.sqlite"
    star = etl.run(raw_dir=raw_dir, db_path=db, reports_dir=base / "reports")
    return db, star


@pytest.fixture(scope="session")
def feats(warehouse):
    db, _ = warehouse
    return features.add_features(features.load_transactions(db))
