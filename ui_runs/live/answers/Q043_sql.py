# Q043: What was the total revenue in Germany in 2025?
# implementation: hand-written SQL (sqlite3)
# intent: total_revenue
# params: {"currency": "USD", "filters": {"country": "DE"}, "period": {"kind": "year", "year": 2025}}

"""Standalone cleaning rules (data_dictionary.md rules 1-20).

This module only imports pandas, numpy and the stdlib. Its full source is embedded
verbatim in every generated answer script, so it must have no side effects on import.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_START_MONTH = "2024-01"
DATA_END_MONTH = "2025-12"
DATA_START_DATE = "2024-01-01"
DATA_END_DATE = "2025-12-31"
LB_TO_KG = 0.45359237
DATE_FORMATS = {"US_SHOP": "%m/%d/%Y", "EU_SHOP": "%d/%m/%Y", "WEB": "%Y-%m-%d"}


def log(msg):
    """Log to stderr so stdout carries only the final JSON line."""
    print(msg, file=sys.stderr)


def all_months():
    """List of YYYY-MM strings covering the data range."""
    months = pd.period_range(DATA_START_MONTH, DATA_END_MONTH, freq="M")
    return [str(p) for p in months]


def read_table(path):
    """Read a CSV as strings; only empty cells become missing."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")


def rate_table(fx):
    """Month -> USD per EUR over the full range, carrying forward the latest earlier month."""
    known = {}
    for m, r in zip(fx["month"].astype(str).str.strip(), fx["usd_per_unit"].astype(float)):
        known[m] = float(r)
    out = {}
    last = None
    first_known = known[sorted(known)[0]] if known else None
    for m in all_months():
        if m in known:
            last = known[m]
        out[m] = last if last is not None else first_known
    return out


def parse_dates(dates, sources):
    """Parse order_date strings according to the source_system format (rule 3)."""
    result = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    for source, fmt in DATE_FORMATS.items():
        mask = sources == source
        if mask.any():
            result[mask] = pd.to_datetime(dates[mask].str.strip(), format=fmt, errors="coerce")
    other = ~sources.isin(list(DATE_FORMATS))
    if other.any():
        result[other] = pd.to_datetime(dates[other].str.strip(), format="%Y-%m-%d", errors="coerce")
    return result


def load_clean(data_dir):
    """Load all tables and apply the business rules. Returns a dict of DataFrames plus notes and stats."""
    d = Path(data_dir)
    notes = []
    stats = {}

    raw = read_table(d / "orders.csv")
    stats["raw_order_rows"] = int(len(raw))
    raw["order_id"] = raw["order_id"].str.strip()
    raw_status = raw["status"].fillna("")
    raw["status"] = raw_status.str.strip().str.lower()
    stats["status_normalized_rows"] = int((raw_status != raw["status"]).sum())
    orders = raw.drop_duplicates(subset="order_id", keep="first").copy()
    stats["dup_order_rows"] = int(len(raw) - len(orders))
    notes.append(f"{stats['dup_order_rows']} duplicate order rows removed (rule 1)")
    notes.append(f"{stats['status_normalized_rows']} status values normalized with strip().lower() (rule 2)")

    customers_raw = read_table(d / "customers.csv")
    customers_raw["customer_id"] = customers_raw["customer_id"].str.strip()
    customers = customers_raw.drop_duplicates(subset="customer_id", keep="first").reset_index(drop=True)
    stats["dup_customer_rows"] = int(len(customers_raw) - len(customers))
    notes.append(f"{stats['dup_customer_rows']} duplicate customer rows removed (rule 8)")

    products = read_table(d / "products.csv")
    products["list_price_usd"] = products["list_price_usd"].astype(float)
    products["weight"] = products["weight"].astype(float)
    unit = products["weight_unit"].str.strip().str.lower()
    products["weight_kg"] = np.where(unit == "lb", products["weight"] * LB_TO_KG, products["weight"])
    stats["mixed_weight_unit_products"] = int((unit == "lb").sum())
    notes.append(f"{stats['mixed_weight_unit_products']} product weights converted from lb to kg (rule 9)")

    fx = read_table(d / "fx_rates.csv")
    rates = rate_table(fx)
    fx_months = set(fx["month"].astype(str).str.strip())
    stats["fx_missing_months"] = sorted(m for m in all_months() if m not in fx_months)
    if stats["fx_missing_months"]:
        notes.append("FX rate missing for " + ", ".join(stats["fx_missing_months"])
                     + "; carried forward the latest earlier month (rule 6)")

    payments = read_table(d / "payments.csv")
    payments["amount"] = payments["amount"].astype(float)
    finance = read_table(d / "finance_summary.csv")
    finance["month"] = finance["month"].str.strip()
    finance["reported_revenue_usd"] = finance["reported_revenue_usd"].astype(float)

    # dates (rule 3)
    orders["source_system"] = orders["source_system"].str.strip()
    orders["order_date"] = parse_dates(orders["order_date"].fillna(""), orders["source_system"])
    bad = orders["order_date"].isna()
    stats["unparseable_date_rows"] = int(bad.sum())
    if bad.any():
        notes.append(f"{int(bad.sum())} orders with unparseable dates dropped from all results")
    orders = orders[~bad].copy()

    # prices (rule 4)
    orders["currency"] = orders["currency"].str.strip().str.upper()
    orders["quantity"] = orders["quantity"].astype(int)
    orders["unit_price"] = orders["unit_price"].astype(float)
    list_price = orders["product_id"].map(dict(zip(products["product_id"], products["list_price_usd"])))
    missing = orders["unit_price"].isna()
    fillable = missing & (orders["currency"] == "USD")
    orders["price_filled"] = fillable
    orders.loc[fillable, "unit_price"] = list_price[fillable]
    stats["price_filled_rows"] = int(fillable.sum())
    stats["price_unfilled_rows"] = int((missing & ~fillable).sum())
    notes.append(f"{stats['price_filled_rows']} missing USD unit prices filled from list_price_usd (rule 4)")
    if stats["price_unfilled_rows"]:
        notes.append(f"{stats['price_unfilled_rows']} non-USD orders with missing price excluded from money sums (rule 4)")

    # periods and FX (rule 6)
    orders["order_month"] = orders["order_date"].dt.strftime("%Y-%m")
    orders["order_year"] = orders["order_date"].dt.year.astype(int)
    orders["order_quarter"] = orders["order_date"].dt.quarter.astype(int)
    is_eur = orders["currency"] == "EUR"
    orders["usd_rate"] = np.where(is_eur, orders["order_month"].map(rates), 1.0).astype(float)
    orders["fx_carried"] = is_eur & ~orders["order_month"].isin(fx_months)
    orders["revenue_usd"] = orders["quantity"] * orders["unit_price"] * orders["usd_rate"]

    # customers (rule 8)
    has_cust = orders["customer_id"].notna() & (orders["customer_id"].str.strip() != "")
    stats["missing_customer_rows"] = int((~has_cust).sum())
    notes.append(f"{stats['missing_customer_rows']} orders have no customer_id; country and segment set to Unknown (rule 8)")
    orders["country"] = orders["customer_id"].map(dict(zip(customers["customer_id"], customers["country"]))).fillna("Unknown")
    orders["segment"] = orders["customer_id"].map(dict(zip(customers["customer_id"], customers["segment"]))).fillna("Unknown")
    orders["category"] = orders["product_id"].map(dict(zip(products["product_id"], products["category"])))
    orders["product_name"] = orders["product_id"].map(dict(zip(products["product_id"], products["product_name"])))

    cols = ["order_id", "customer_id", "product_id", "quantity", "unit_price", "currency", "order_date",
            "source_system", "status", "usd_rate", "revenue_usd", "order_month", "order_year", "order_quarter",
            "country", "segment", "category", "product_name", "fx_carried", "price_filled"]
    orders = orders[cols].reset_index(drop=True)
    stats["clean_order_rows"] = int(len(orders))

    return {"orders": orders, "customers": customers, "products": products, "payments": payments,
            "fx": fx, "finance": finance, "rates": rates, "notes": notes, "stats": stats}


def period_mask(orders, period):
    """Boolean mask for a period dict: all, year, quarter or month."""
    kind = (period or {}).get("kind", "all")
    if kind == "all":
        return pd.Series(True, index=orders.index)
    mask = orders["order_year"] == int(period["year"])
    if kind == "quarter":
        mask = mask & (orders["order_quarter"] == int(period["q"]))
    elif kind == "month":
        mask = mask & (orders["order_month"] == f"{int(period['year'])}-{int(period['month']):02d}")
    elif kind != "year":
        raise ValueError(f"unknown period kind: {kind}")
    return mask


def period_months(period):
    """YYYY-MM months covered by a period."""
    kind = (period or {}).get("kind", "all")
    months = all_months()
    if kind == "all":
        return months
    y = int(period["year"])
    if kind == "year":
        return [m for m in months if m.startswith(f"{y}-")]
    if kind == "quarter":
        q = int(period["q"])
        return [f"{y}-{m:02d}" for m in range(3 * q - 2, 3 * q + 1)]
    return [f"{y}-{int(period['month']):02d}"]


def period_label(period):
    """Human readable period label."""
    kind = (period or {}).get("kind", "all")
    if kind == "all":
        return "2024-01 to 2025-12"
    if kind == "year":
        return str(period["year"])
    if kind == "quarter":
        return f"Q{period['q']} {period['year']}"
    return f"{int(period['year'])}-{int(period['month']):02d}"


def apply_filters(orders, filters):
    """Boolean mask for optional country/category/segment filters."""
    mask = pd.Series(True, index=orders.index)
    for key in ("country", "category", "segment"):
        val = (filters or {}).get(key)
        if val:
            mask = mask & (orders[key] == val)
    return mask


def completed(orders):
    """Mask of completed orders (rule 5)."""
    return orders["status"] == "completed"


def monthly_completed_revenue(orders):
    """Month -> completed revenue in USD."""
    comp = orders[completed(orders)]
    return comp.groupby("order_month")["revenue_usd"].sum()


def finance_conflicts(orders, finance, tol=1.0):
    """Sorted finance months where reported differs from computed completed revenue by more than tol."""
    computed = monthly_completed_revenue(orders)
    out = []
    for m, rep in zip(finance["month"], finance["reported_revenue_usd"]):
        comp = float(computed.get(m, 0.0))
        if abs(float(rep) - comp) > tol:
            out.append(str(m))
    return sorted(out)


def money_caveats(orders, scope, finance):
    """Quantified caveats over the completed orders in scope (D1)."""
    sel = orders[scope & completed(orders)]
    months = set(sel["order_month"])
    conflicts = [m for m in finance_conflicts(orders, finance) if m in months]
    no_cust = sel["customer_id"].isna() | (sel["customer_id"].astype(str).str.strip() == "")
    return {
        "rows_in_scope": int(len(sel)),
        "fx_carried_rows": int(sel["fx_carried"].sum()),
        "price_filled_rows": int(sel["price_filled"].sum()),
        "unknown_customer_rows": int(no_cust.sum()),
        "finance_conflict_months": sorted(conflicts),
    }


def next_rate_table(fx):
    """Alternative FX reading: a missing month uses the NEXT available month rate."""
    known = dict(zip(fx["month"].astype(str).str.strip(), fx["usd_per_unit"].astype(float)))
    out = {}
    nxt = None
    for m in reversed(all_months()):
        if m in known:
            nxt = known[m]
        out[m] = nxt
    carry = rate_table(fx)
    return {m: (out[m] if out[m] is not None else carry[m]) for m in all_months()}


def to_currency(orders, values_usd, currency, rates):
    """Convert per-order USD values to the requested currency (rule 10)."""
    if currency == "EUR":
        return values_usd / orders["order_month"].map(rates).astype(float)
    return values_usd


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 2)
    if obj is None:
        return None
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    try:
        missing = bool(pd.isna(obj))
    except (TypeError, ValueError):
        missing = False
    return None if missing else obj


def emit_result(value, unit=None, details=None):
    """Print exactly one final JSON line to stdout."""
    payload = {"value": _clean_json(value), "unit": unit, "details": _clean_json(details or {})}
    sys.stdout.write(json.dumps(payload, sort_keys=True, ensure_ascii=True) + "\n")
    sys.stdout.flush()


import argparse
import sqlite3

DEFAULT_DATA_DIR = "C:\\Users\\yckin\\HKNEX\\data"
PARAMS_JSON = "{\"currency\": \"USD\", \"filters\": {\"country\": \"DE\"}, \"period\": {\"kind\": \"year\", \"year\": 2025}}"

REV = "o.quantity * o.unit_price * o.usd_rate"
GROUP_COLUMNS = {"country": "o.country", "category": "o.category", "segment": "o.segment",
                 "month": "o.order_month", "product": "o.product_name"}


def to_db(con, name, df):
    """Load a DataFrame into sqlite with ISO text dates and plain Python values."""
    df = df.copy()
    for col in df.columns:
        if str(df[col].dtype).startswith("datetime64"):
            df[col] = df[col].dt.strftime("%Y-%m-%d")
        elif str(df[col].dtype) == "bool":
            df[col] = df[col].astype(int)
        df[col] = df[col].astype(object).where(df[col].notna(), None)
    df.to_sql(name, con, index=False)


def period_sql(period):
    """WHERE fragment and bound parameters for a period dict."""
    kind = period.get("kind", "all")
    if kind == "all":
        return "1 = 1", []
    if kind == "year":
        return "o.order_year = ?", [int(period["year"])]
    if kind == "quarter":
        return "o.order_year = ? AND o.order_quarter = ?", [int(period["year"]), int(period["q"])]
    return "o.order_month = ?", ["%04d-%02d" % (int(period["year"]), int(period["month"]))]


def filter_sql(filters):
    """WHERE fragment and bound parameters for country/category/segment filters."""
    parts, args = [], []
    for key in ("country", "category", "segment"):
        if filters.get(key):
            parts.append("o." + key + " = ?")
            args.append(filters[key])
    return (" AND ".join(parts) or "1 = 1"), args


def scalar(con, sql, args=()):
    return con.execute(sql, list(args)).fetchone()[0]


def revenue_sql(con, period, only_completed=True):
    clause, args = period_sql(period)
    status = "o.status = 'completed'" if only_completed else "1 = 1"
    return scalar(con, "SELECT COALESCE(SUM(" + REV + "), 0.0) FROM orders o WHERE " + status + " AND " + clause, args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = ap.parse_args()
    P = json.loads(PARAMS_JSON)
    d = load_clean(args.data_dir)
    con = sqlite3.connect(":memory:")
    to_db(con, "orders", d["orders"])
    to_db(con, "customers", d["customers"])
    to_db(con, "products", d["products"])
    to_db(con, "payments", d["payments"])
    to_db(con, "finance", d["finance"])
    to_db(con, "rates", pd.DataFrame({"month": list(d["rates"]), "rate": list(d["rates"].values())}))

    pc, pa = period_sql(P["period"])
    fc, fa = filter_sql(P["filters"])
    value = scalar(
        con,
        "SELECT COALESCE(SUM(" + REV + " / CASE WHEN ? = 'EUR' THEN r.rate ELSE 1.0 END), 0.0) "
        "FROM orders o JOIN rates r ON r.month = o.order_month "
        "WHERE o.status = 'completed' AND " + pc + " AND " + fc,
        [P["currency"]] + pa + fa)
    emit_result(value, P["currency"], {"engine": "sqlite3"})


if __name__ == "__main__":
    main()
