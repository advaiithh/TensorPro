"""Intent -> standalone hand-written SQL (sqlite3) script text (D3, implementation 2)."""
from __future__ import annotations

import json

from pda.codegen import CLEANING_PATH, comment_block

PROLOGUE = '''

import argparse
import sqlite3

DEFAULT_DATA_DIR = {data_dir}
PARAMS_JSON = {params}

REV = "o.quantity * o.unit_price * o.usd_rate"
GROUP_COLUMNS = {{"country": "o.country", "category": "o.category", "segment": "o.segment",
                 "month": "o.order_month", "product": "o.product_name"}}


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
    to_db(con, "rates", pd.DataFrame({{"month": list(d["rates"]), "rate": list(d["rates"].values())}}))

'''

EPILOGUE = '''

if __name__ == "__main__":
    main()
'''

SQL: dict[str, str] = {}

SQL["total_revenue"] = '''
    pc, pa = period_sql(P["period"])
    fc, fa = filter_sql(P["filters"])
    value = scalar(
        con,
        "SELECT COALESCE(SUM(" + REV + " / CASE WHEN ? = 'EUR' THEN r.rate ELSE 1.0 END), 0.0) "
        "FROM orders o JOIN rates r ON r.month = o.order_month "
        "WHERE o.status = 'completed' AND " + pc + " AND " + fc,
        [P["currency"]] + pa + fa)
    emit_result(value, P["currency"], {"engine": "sqlite3"})
'''

SQL["order_count"] = '''
    pc, pa = period_sql(P["period"])
    fc, fa = filter_sql(P["filters"])
    sql = "SELECT COUNT(DISTINCT o.order_id) FROM orders o WHERE " + pc + " AND " + fc
    bound = pa + fa
    if P["status"]:
        sql += " AND o.status = ?"
        bound = bound + [P["status"]]
    emit_result(scalar(con, sql, bound), "orders", {"engine": "sqlite3"})
'''

SQL["avg_order_value"] = '''
    pc, pa = period_sql(P["period"])
    fc, fa = filter_sql(P["filters"])
    row = con.execute(
        "SELECT SUM(" + REV + "), COUNT(DISTINCT o.order_id) FROM orders o "
        "WHERE o.status = 'completed' AND " + pc + " AND " + fc, pa + fa).fetchone()
    value = row[0] / row[1] if row[1] else None
    emit_result(value, "USD", {"engine": "sqlite3"})
'''

SQL["customer_count"] = '''
    value = scalar(con, "SELECT COUNT(*) FROM customers c WHERE (? IS NULL OR c.country = ?)",
                   [P["country"], P["country"]])
    emit_result(value, "customers", {"engine": "sqlite3"})
'''

SQL["revenue_by_group"] = '''
    pc, pa = period_sql(P["period"])
    key = GROUP_COLUMNS[P["group"]]
    rows = con.execute(
        "SELECT " + key + " AS k, SUM(" + REV + ") AS v FROM orders o "
        "WHERE o.status = 'completed' AND " + pc + " GROUP BY k ORDER BY v DESC, k ASC", pa).fetchall()
    ranked = [[str(k), float(v)] for k, v in rows]
    emit_result(ranked[0] if P["top1"] else ranked, "USD", {"engine": "sqlite3"})
'''

SQL["top_customers"] = '''
    pc, pa = period_sql(P["period"])
    rows = con.execute(
        "SELECT o.customer_id AS k, SUM(" + REV + ") AS v FROM orders o "
        "WHERE o.status = 'completed' AND o.customer_id IS NOT NULL AND " + pc +
        " GROUP BY k ORDER BY v DESC, k ASC LIMIT ?", pa + [int(P["n"])]).fetchall()
    emit_result([[str(k), float(v)] for k, v in rows], "USD", {"engine": "sqlite3"})
'''

SQL["compare_periods"] = '''
    value = revenue_sql(con, P["period_b"]) - revenue_sql(con, P["period_a"])
    emit_result(value, "USD", {"engine": "sqlite3"})
'''

SQL["growth_percent"] = '''
    a, b = revenue_sql(con, P["period_a"]), revenue_sql(con, P["period_b"])
    emit_result((b - a) * 100.0 / a if a else None, "percent", {"engine": "sqlite3"})
'''

SQL["avg_weight_kg"] = '''
    value = scalar(con, "SELECT AVG(p.weight_kg) FROM products p WHERE (? IS NULL OR p.category = ?)",
                   [P["category"], P["category"]])
    emit_result(value, "kg", {"engine": "sqlite3"})
'''

SQL["duplicate_order_rows"] = '''
    raw = read_table(Path(args.data_dir) / "orders.csv")
    to_db(con, "raw_orders", raw)
    value = scalar(con, "SELECT COUNT(*) - COUNT(DISTINCT TRIM(order_id)) FROM raw_orders")
    emit_result(value, "rows", {"engine": "sqlite3"})
'''

SQL["completed_without_payment"] = '''
    value = scalar(
        con,
        "SELECT COUNT(*) FROM orders o WHERE o.status = 'completed' "
        "AND NOT EXISTS (SELECT 1 FROM payments p WHERE p.order_id = o.order_id)")
    emit_result(value, "orders", {"engine": "sqlite3"})
'''

SQL["completed_underpaid"] = '''
    value = scalar(
        con,
        "SELECT COUNT(*) FROM ("
        " SELECT o.order_id, ROUND(o.quantity * o.unit_price, 2) AS total, SUM(p.amount) AS paid"
        " FROM orders o JOIN payments p ON p.order_id = o.order_id"
        " WHERE o.status = 'completed' GROUP BY o.order_id) t WHERE t.total - t.paid > 0.01")
    emit_result(value, "orders", {"engine": "sqlite3"})
'''

_FIN_COMPUTED = '''
    month = P["month"]
    computed = scalar(
        con, "SELECT COALESCE(SUM(" + REV + "), 0.0) FROM orders o "
        "WHERE o.status = 'completed' AND o.order_month = ?", [month])
    row = con.execute("SELECT f.reported_revenue_usd FROM finance f WHERE f.month = ?", [month]).fetchone()
    reported = row[0] if row else None
'''

SQL["finance_reconcile_month"] = _FIN_COMPUTED + '''
    emit_result(reported - computed if reported is not None else None, "USD", {"engine": "sqlite3"})
'''

SQL["finance_reported_month"] = _FIN_COMPUTED + '''
    emit_result(reported, "USD", {"engine": "sqlite3"})
'''

SQL["finance_disagree_months"] = '''
    year = None if P["year"] is None else str(P["year"])
    value = scalar(
        con,
        "SELECT COUNT(*) FROM finance f WHERE (? IS NULL OR f.month LIKE ? || '-%') AND ABS(f.reported_revenue_usd"
        " - COALESCE((SELECT SUM(" + REV + ") FROM orders o"
        " WHERE o.status = 'completed' AND o.order_month = f.month), 0.0)) > 1.0",
        [year, year])
    emit_result(value, "months", {"engine": "sqlite3"})
'''

SQL["unknown_customer_orders"] = '''
    value = scalar(
        con, "SELECT COUNT(DISTINCT o.order_id) FROM orders o WHERE o.customer_id IS NULL OR TRIM(o.customer_id) = ''")
    emit_result(value, "orders", {"engine": "sqlite3"})
'''

SQL["best_product"] = '''
    pc, pa = period_sql(P["period"])
    col = "o.quantity" if P["metric"] == "units" else REV
    row = con.execute(
        "SELECT o.product_name AS k, SUM(" + col + ") AS v FROM orders o "
        "WHERE o.status = 'completed' AND " + pc + " GROUP BY k ORDER BY v DESC, k ASC LIMIT 1", pa).fetchone()
    emit_result([str(row[0]), float(row[1])] if row else None,
                "USD" if P["metric"] == "revenue" else "units", {"engine": "sqlite3"})
'''


def build_sql_script(intent: str, params: dict, data_dir_hint: str, header: str) -> str:
    """Return a complete standalone sqlite3 script that answers the intent with hand-written SQL."""
    if intent not in SQL:
        raise ValueError(f"unknown intent: {intent}")
    head = comment_block(header)
    head += f"\n# implementation: hand-written SQL (sqlite3)\n# intent: {intent}\n# params: "
    head += json.dumps(params, sort_keys=True).replace("\n", " ") + "\n"
    cleaning_src = CLEANING_PATH.read_text(encoding="utf-8")
    prologue = PROLOGUE.format(data_dir=json.dumps(str(data_dir_hint)),
                               params=json.dumps(json.dumps(params, sort_keys=True)))
    return head + "\n" + cleaning_src.rstrip("\n") + "\n" + prologue + SQL[intent].strip("\n") + "\n" + EPILOGUE
