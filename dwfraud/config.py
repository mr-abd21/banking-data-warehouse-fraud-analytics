"""Paths and constants shared by all pipeline steps."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
WAREHOUSE_PATH = ROOT / "data" / "warehouse" / "bank_dw.sqlite"
POWERBI_DATA_DIR = ROOT / "powerbi" / "data"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SCHEMA_SQL = ROOT / "sql" / "star_schema.sql"
OLAP_SQL = ROOT / "sql" / "olap_queries.sql"

RANDOM_SEED = 42

# Synthetic data period. The fraud model trains on Jan-Sep and is tested on Oct-Dec.
PERIOD_START = "2023-01-01"
PERIOD_END = "2023-12-31"
TEST_PERIOD_START = "2023-10-01"
