"""Project-wide paths and constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ANSWERS_DIR = ROOT / "answers"
REPORTS_DIR = ROOT / "reports"

SEED = 42

COUNTRIES = ["US", "DE", "FR", "IN", "GB"]
COUNTRY_NAMES = {
    "US": "United States",
    "DE": "Germany",
    "FR": "France",
    "IN": "India",
    "GB": "United Kingdom",
}
CATEGORIES = ["Electronics", "Home", "Toys", "Sports", "Books"]
SEGMENTS = ["Consumer", "SMB", "Enterprise"]
SOURCE_SYSTEMS = ["US_SHOP", "EU_SHOP", "WEB"]
CURRENCIES = ["USD", "EUR"]
STATUSES = ["completed", "refunded", "cancelled"]

START_DATE = "2024-01-01"
END_DATE = "2025-12-31"
YEARS = [2024, 2025]
MONTHS = [f"{y}-{m:02d}" for y in YEARS for m in range(1, 13)]
FIRST_MONTH = MONTHS[0]
LAST_MONTH = MONTHS[-1]

# PLANTED faults (never change with seed or mess_scale)
FX_MISSING_MONTHS = ["2024-08", "2025-05"]
FINANCE_ALTERED = {"2024-03": 1.09, "2025-03": 1.12, "2025-09": 1.07}
FINANCE_MISSING_MONTH = "2024-11"

LB_TO_KG = 0.45359237

MONEY_TOL = 0.01
RATIO_TOL = 1e-6
FINANCE_TOL = 1.0
MESS_CAP = 0.15

ALL_PERIOD = {"kind": "all"}
NO_PERIOD_ASSUMPTION = (
    "No time period was given, so the whole data range 2024-01 to 2025-12 was used (rule 16)."
)


def workers() -> int:
    """Number of parallel workers: min(4, cpu) unless PDA_WORKERS is set."""
    env = os.environ.get("PDA_WORKERS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    return min(4, os.cpu_count() or 1)
