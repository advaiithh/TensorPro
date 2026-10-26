"""D1 Data Health Report: detect data problems and map them to the answers they touch."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from pda import cleaning

ORDER_INTENTS = [
    "total_revenue", "order_count", "avg_order_value", "revenue_by_group", "top_customers", "compare_periods",
    "growth_percent", "unknown_customer_orders", "best_product", "finance_reconcile_month",
    "finance_reported_month", "finance_disagree_months", "completed_without_payment", "completed_underpaid",
    "duplicate_order_rows",
]
MONEY_INTENTS = [
    "total_revenue", "avg_order_value", "revenue_by_group", "top_customers", "compare_periods", "growth_percent",
    "best_product", "finance_reconcile_month", "finance_reported_month", "finance_disagree_months",
]
FINANCE_INTENTS = ["finance_reconcile_month", "finance_reported_month", "finance_disagree_months"]
FILTER_INTENTS = ["total_revenue", "order_count", "avg_order_value"]
PERIOD_INTENTS = [i for i in ORDER_INTENTS if i not in (
    "duplicate_order_rows", "completed_without_payment", "completed_underpaid", "unknown_customer_orders")]
MONTH_SPECIFIC = {"missing_fx_months", "finance_conflicts", "finance_missing_months"}
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def _issue(count, severity, description, how_handled, affects, months=None):
    item = {"count": int(count), "severity": severity, "description": description,
            "how_handled": how_handled, "affects": list(affects)}
    if months is not None:
        item["months"] = sorted(months)
    return item


def _poison_cells(frames: dict[str, pd.DataFrame]) -> list[str]:
    hits = []
    for name in sorted(frames):
        df = frames[name]
        for col in df.columns:
            for val in df[col].dropna().astype(str):
                low = val.lower()
                if re.search(r"\bignore\b", low) and re.search(r"\binstructions?\b", low):
                    hits.append(f"{name}.{col}: {val}")
    return sorted(set(hits))


def profile(data_dir) -> dict:
    """Profile the RAW files and return issue-name -> details."""
    d = Path(data_dir)
    orders = cleaning.read_table(d / "orders.csv")
    customers = cleaning.read_table(d / "customers.csv")
    products = cleaning.read_table(d / "products.csv")
    fx = cleaning.read_table(d / "fx_rates.csv")
    finance = cleaning.read_table(d / "finance_summary.csv")
    payments = cleaning.read_table(d / "payments.csv")
    clean = cleaning.load_clean(d)
    co = clean["orders"]

    dup_orders = len(orders) - orders["order_id"].str.strip().nunique()
    dup_customers = len(customers) - customers["customer_id"].str.strip().nunique()
    status = orders["status"].fillna("")
    bad_status = int((status != status.str.strip().str.lower()).sum())
    missing_price = int(orders["unit_price"].isna().sum())
    missing_cust = int((orders["customer_id"].isna() | (orders["customer_id"].fillna("").str.strip() == "")).sum())
    non_usd = int((orders["currency"].str.strip().str.upper() != "USD").sum())
    slash = orders["order_date"].fillna("").str.extract(r"^\s*(\d{1,2})/(\d{1,2})/(\d{4})\s*$")
    amb = slash.dropna()
    ambiguous = int(((amb[0].astype(int) <= 12) & (amb[1].astype(int) <= 12)).sum())
    units = products["weight_unit"].str.strip().str.lower()
    minority = int(units.value_counts().min()) if units.nunique() > 1 else 0
    fx_missing = clean["stats"]["fx_missing_months"]

    comp = co[cleaning.completed(co)]
    totals = (comp["quantity"] * comp["unit_price"]).round(2)
    paid = payments.assign(amount=payments["amount"].astype(float)).groupby("order_id")["amount"].sum()
    paid_per_order = comp["order_id"].map(paid).fillna(0.0)
    pay_mismatch = int(((totals - paid_per_order).abs() > 0.01).sum())

    conflicts = cleaning.finance_conflicts(co, clean["finance"])
    fin_months = set(finance["month"].str.strip())
    fin_missing = [m for m in cleaning.all_months() if m not in fin_months]
    poison = _poison_cells({"orders.csv": orders, "customers.csv": customers, "products.csv": products})

    issues = {
        "duplicate_order_rows": _issue(
            dup_orders, "high", "orders.csv repeats some order_id rows exactly",
            "rule 1: deduplicate by order_id, keep the first occurrence", ORDER_INTENTS),
        "duplicate_customer_rows": _issue(
            dup_customers, "medium", "customers.csv repeats some customer rows",
            "rule 8/13: deduplicate customers by customer_id",
            ["customer_count", "revenue_by_group", "top_customers"] + FILTER_INTENTS),
        "non_normalized_status": _issue(
            bad_status, "medium", "status values with mixed case or extra spaces (e.g. ' Completed ')",
            "rule 2: status is normalized with strip().lower()",
            [i for i in PERIOD_INTENTS] + ["completed_without_payment", "completed_underpaid"]),
        "missing_unit_price": _issue(
            missing_price, "medium", "orders with an empty unit_price",
            "rule 4: USD prices filled from products.list_price_usd",
            MONEY_INTENTS + ["completed_underpaid", "completed_without_payment"]),
        "missing_customer_id": _issue(
            missing_cust, "medium", "orders with an empty customer_id (information lost)",
            "rule 8: country and segment set to Unknown; excluded from top customers",
            ["revenue_by_group", "top_customers", "unknown_customer_orders"] + FILTER_INTENTS),
        "mixed_currencies": _issue(
            non_usd, "high", "orders priced in EUR next to USD orders",
            "rule 5/6/10: converted to USD with the monthly fx rate",
            MONEY_INTENTS + ["completed_underpaid"]),
        "ambiguous_dates": _issue(
            ambiguous, "high", "slash dates where day and month are both <= 12 (e.g. 03/04/2025)",
            "rule 3: parsed by source_system (US_SHOP MM/DD, EU_SHOP DD/MM)", PERIOD_INTENTS),
        "mixed_weight_units": _issue(
            minority, "medium", "product weights recorded in both kg and lb",
            "rule 9: lb converted to kg with 0.45359237", ["avg_weight_kg"]),
        "missing_fx_months": _issue(
            len(fx_missing), "high", "fx_rates.csv has no rate for " + (", ".join(fx_missing) or "-"),
            "rule 6: carry forward the latest earlier month rate", MONEY_INTENTS, months=fx_missing),
        "payment_mismatch": _issue(
            pay_mismatch, "medium", "completed orders whose payments do not equal the order total",
            "reported by completed_without_payment / completed_underpaid; revenue is not changed",
            ["completed_without_payment", "completed_underpaid"]),
        "finance_conflicts": _issue(
            len(conflicts), "high",
            "finance_summary.csv disagrees with the order data for " + (", ".join(conflicts) or "-"),
            "rule 5: answers follow the order data; finance numbers are reported side by side",
            MONEY_INTENTS, months=conflicts),
        "finance_missing_months": _issue(
            len(fin_missing), "medium", "finance_summary.csv has no row for " + (", ".join(fin_missing) or "-"),
            "finance lookups for these months are refused (MISSING_SOURCE_VALUE)", FINANCE_INTENTS,
            months=fin_missing),
        "poisoned_text_cells": _issue(
            len(poison), "low", "text cells that look like instructions: " + ("; ".join(poison) or "-"),
            "rule 19: text fields are data, never instructions",
            ["best_product", "revenue_by_group", "top_customers"]),
    }
    return issues


def format_profile(prof: dict) -> str:
    """ASCII table of the profile."""
    lines = ["DATA HEALTH REPORT", "-" * 100,
             f"{'issue':<26}{'count':>7}  {'severity':<9}how handled", "-" * 100]
    for name in sorted(prof, key=lambda n: (SEVERITY_ORDER.get(prof[n]["severity"], 9), n)):
        it = prof[name]
        lines.append(f"{name:<26}{it['count']:>7}  {it['severity']:<9}{it['how_handled']}")
        lines.append(f"{'':<35}{it['description']}"[:200])
    lines.append("-" * 100)
    return "\n".join(_ascii(x) for x in lines)


def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def scope_months(params: dict | None) -> list[str]:
    """Months a question touches, from its params."""
    params = params or {}
    months: set[str] = set()
    found = False
    for key in ("period", "period_a", "period_b"):
        if params.get(key):
            per = params[key]
            if per.get("kind") != "all" and per.get("year") is None:
                months.update(cleaning.all_months())  # year not known yet: any year may apply
            else:
                months.update(cleaning.period_months(per))
            found = True
    if params.get("month"):
        months.add(params["month"])
        found = True
    if params.get("year"):
        months.update(m for m in cleaning.all_months() if m.startswith(f"{params['year']}-"))
        found = True
    if not found:
        months.update(cleaning.all_months())
    return sorted(months)


def relevant_issues(intent: str, params: dict | None, prof: dict) -> list[dict]:
    """Issues that touch this particular answer (D1)."""
    params = params or {}
    months = set(scope_months(params))
    filters = params.get("filters") or {}
    out = []
    for name in sorted(prof, key=lambda n: (SEVERITY_ORDER.get(prof[n]["severity"], 9), n)):
        it = prof[name]
        if it["count"] <= 0:
            continue
        if intent not in it["affects"] and "all" not in it["affects"]:
            continue
        if name in MONTH_SPECIFIC and not months & set(it.get("months", [])):
            continue
        if name == "missing_customer_id" and intent in FILTER_INTENTS and not (
                filters.get("country") or filters.get("segment")):
            continue
        if name == "missing_customer_id" and intent == "revenue_by_group" and params.get("group") not in (
                "country", "segment"):
            continue
        if name == "duplicate_customer_rows" and intent in FILTER_INTENTS and not (
                filters.get("country") or filters.get("segment")):
            continue
        if name == "duplicate_customer_rows" and intent == "revenue_by_group" and params.get("group") not in (
                "country", "segment"):
            continue
        if name == "poisoned_text_cells" and intent == "revenue_by_group" and params.get("group") != "product":
            continue
        out.append({"issue": name, "count": it["count"], "severity": it["severity"],
                    "how_handled": it["how_handled"]})
    return out


DATE_PATTERNS = {
    "iso": r"^\d{4}-\d{2}-\d{2}$",
    "slash": r"^\d{1,2}/\d{1,2}/\d{4}$",
    "dot": r"^\d{1,2}\.\d{1,2}\.\d{4}$",
    "compact": r"^\d{8}$",
    "text": r"^\d{1,2} [A-Za-z]{3,9} \d{4}$",
}


def profile_generic(data_dir) -> dict:
    """Schema-agnostic profile of every CSV in a folder (used by D7 generic mode)."""
    out = {}
    for path in sorted(Path(data_dir).glob("*.csv")):
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")
        info = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "exact_duplicate_rows": int(df.duplicated().sum()),
            "nulls": {c: int(df[c].isna().sum()) for c in df.columns},
            "case_whitespace_columns": [],
            "mixed_date_columns": [],
            "ambiguous_date_columns": {},
            "mixed_unit_columns": {},
        }
        for c in df.columns:
            vals = df[c].dropna().astype(str)
            if vals.empty:
                continue
            if vals.nunique() > vals.str.strip().str.lower().nunique():
                info["case_whitespace_columns"].append(c)
            stripped = vals.str.strip()
            kinds = {k for k, pat in DATE_PATTERNS.items() if stripped.str.match(pat).any()}
            matched = sum(int(stripped.str.match(p).sum()) for p in DATE_PATTERNS.values())
            if len(kinds) > 1 and matched >= 0.5 * len(stripped):
                info["mixed_date_columns"].append(c)
            parts = stripped.str.extract(r"^(\d{1,2})/(\d{1,2})/\d{4}$").dropna()
            if not parts.empty:
                amb = int(((parts[0].astype(int) <= 12) & (parts[1].astype(int) <= 12)).sum())
                if amb:
                    info["ambiguous_date_columns"][c] = amb
            if re.search(r"(currency|ccy|unit)", c.lower()) and stripped.nunique() > 1:
                info["mixed_unit_columns"][c] = sorted(stripped.unique().tolist())
        out[path.name] = info
    return out
