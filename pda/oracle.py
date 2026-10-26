"""Independent ground-truth calculator. Reads ONLY the _truth tables; never imports cleaning."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from pda import config

TRUTH_DIRNAME = "_truth"


def load_truth(data_dir) -> dict:
    """Load the clean truth tables written by datagen."""
    t = Path(data_dir) / TRUTH_DIRNAME
    orders = pd.read_csv(t / "orders_true.csv", dtype={"customer_id": str, "order_id": str},
                         keep_default_na=False, encoding="utf-8")
    customers = pd.read_csv(t / "customers_true.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    products = pd.read_csv(t / "products_true.csv", dtype={"product_id": str}, keep_default_na=False,
                           encoding="utf-8")
    payments = pd.read_csv(t / "payments_true.csv", dtype={"order_id": str}, encoding="utf-8")
    fx = pd.read_csv(t / "fx_true.csv", dtype={"month": str}, encoding="utf-8")
    finance = pd.read_csv(t / "finance_true.csv", dtype={"month": str}, encoding="utf-8")
    planted = pd.read_csv(t / "planted.csv", encoding="utf-8")

    orders["month"] = orders["order_date"].str[:7]
    orders["year"] = orders["order_date"].str[:4].astype(int)
    orders["quarter"] = (orders["order_date"].str[5:7].astype(int) - 1) // 3 + 1
    cmap = customers.set_index("customer_id")
    orders["country"] = orders["customer_id"].map(cmap["country"]).fillna("Unknown")
    orders["segment"] = orders["customer_id"].map(cmap["segment"]).fillna("Unknown")
    pmap = products.set_index("product_id")
    orders["category"] = orders["product_id"].map(pmap["category"])
    orders["product_name"] = orders["product_id"].map(pmap["product_name"])

    carry = dict(zip(fx["month"], fx["usd_per_unit"]))
    in_file = dict(zip(fx["month"], fx["in_file"].astype(str) == "True"))
    nxt, rate = {}, None
    for m in reversed(config.MONTHS):
        if in_file[m]:
            rate = carry[m]
        nxt[m] = rate if rate is not None else carry[m]
    return {"orders": orders, "customers": customers, "products": products, "payments": payments,
            "carry": carry, "next": nxt, "finance": dict(zip(finance["month"], finance["reported_revenue_usd"])),
            "planted": dict(zip(planted["key"], planted["value"].astype(int)))}


# ---------- scope helpers ----------

def _in_period(o: pd.DataFrame, period: dict | None) -> pd.Series:
    period = period or {"kind": "all"}
    kind = period["kind"]
    if kind == "all":
        return pd.Series(True, index=o.index)
    m = o["year"] == period["year"]
    if kind == "quarter":
        m &= o["quarter"] == period["q"]
    if kind == "month":
        m &= o["month"] == f"{period['year']}-{period['month']:02d}"
    return m


def _scope(T, period=None, filters=None, statuses=("completed",)) -> pd.DataFrame:
    o = T["orders"]
    m = _in_period(o, period)
    if statuses is not None:
        m &= o["status"].isin(statuses)
    for k, v in (filters or {}).items():
        if v:
            m &= o[k] == v
    return o[m]


def _revenue(T, rows: pd.DataFrame, currency="USD", rates="carry") -> float:
    """Revenue of rows; rates='carry' uses the truth usd_rate, 'next' the next-month alternative."""
    if rows.empty:
        return 0.0
    table = T[rates]
    month_rate = rows["month"].map(table).astype(float)
    if rates == "carry":
        usd = rows["revenue_usd"]
    else:
        usd = rows["quantity"] * rows["unit_price"] * rows["currency"].map({"USD": 1.0}).fillna(month_rate)
    if currency == "EUR":
        usd = usd / month_rate
    return float(usd.sum())


def _rank(series: pd.Series) -> list:
    items = sorted(((str(k), float(v)) for k, v in series.items()), key=lambda kv: (-kv[1], kv[0]))
    return [[k, round(v, 2)] for k, v in items]


# ---------- one function per intent ----------

def total_revenue(T, p):
    rows = _scope(T, p.get("period"), p.get("filters"))
    return round(_revenue(T, rows, p.get("currency", "USD")), 2)


def order_count(T, p):
    st = p.get("status")
    rows = _scope(T, p.get("period"), p.get("filters"), statuses=(st,) if st else None)
    return int(rows["order_id"].nunique())


def avg_order_value(T, p):
    rows = _scope(T, p.get("period"), p.get("filters"))
    n = rows["order_id"].nunique()
    return round(_revenue(T, rows) / n, 2) if n else None


def customer_count(T, p):
    c = T["customers"]
    if p.get("country"):
        c = c[c["country"] == p["country"]]
    return int(len(c))


def revenue_by_group(T, p):
    rows = _scope(T, p.get("period"))
    key = {"product": "product_name", "month": "month"}.get(p["group"], p["group"])
    ranked = _rank(rows.groupby(key)["revenue_usd"].sum())
    return ranked[0] if p.get("top1") else ranked


def top_customers(T, p):
    rows = _scope(T, p.get("period"))
    rows = rows[rows["customer_id"].str.strip() != ""]
    return _rank(rows.groupby("customer_id")["revenue_usd"].sum())[: int(p["n"])]


def _rev_period(T, period):
    return _revenue(T, _scope(T, period))


def compare_periods(T, p):
    return round(_rev_period(T, p["period_b"]) - _rev_period(T, p["period_a"]), 2)


def growth_percent(T, p):
    a, b = _rev_period(T, p["period_a"]), _rev_period(T, p["period_b"])
    return None if a == 0 else round((b - a) / a * 100, 2)


def avg_weight_kg(T, p):
    pr = T["products"]
    if p.get("category"):
        pr = pr[pr["category"] == p["category"]]
    return round(float(pr["weight_kg"].mean()), 2)


def duplicate_order_rows(T, p):
    return int(T["planted"]["dup_order_rows"])


def _completed_paid(T):
    comp = _scope(T, None)
    paid = T["payments"].groupby("order_id")["amount"].sum()
    total = (comp["quantity"] * comp["unit_price"]).round(2)
    return comp, comp["order_id"].map(paid), total


def completed_without_payment(T, p):
    comp, paid, _ = _completed_paid(T)
    return int(paid.isna().sum())


def completed_underpaid(T, p):
    comp, paid, total = _completed_paid(T)
    return int(((total - paid) > 0.01 + 1e-6).sum())


def _computed_month(T, month):
    return _revenue(T, _scope(T, {"kind": "month", "year": int(month[:4]), "month": int(month[5:])}))


def finance_reconcile_month(T, p):
    rep = T["finance"].get(p["month"])
    return None if rep is None else round(rep - _computed_month(T, p["month"]), 2)


def finance_reported_month(T, p):
    rep = T["finance"].get(p["month"])
    return None if rep is None else round(float(rep), 2)


def finance_disagree_months(T, p):
    months = [m for m in sorted(T["finance"]) if not p.get("year") or m.startswith(f"{p['year']}-")]
    return int(sum(abs(T["finance"][m] - _computed_month(T, m)) > config.FINANCE_TOL for m in months))


def unknown_customer_orders(T, p):
    o = T["orders"]
    return int(o.loc[o["customer_id"].str.strip() == "", "order_id"].nunique())


def best_product(T, p):
    rows = _scope(T, p.get("period"))
    col = "revenue_usd" if p["metric"] == "revenue" else "quantity"
    return _rank(rows.groupby("product_name")[col].sum())[0]


INTENT_FUNCS = {f.__name__: f for f in [
    total_revenue, order_count, avg_order_value, customer_count, revenue_by_group, top_customers,
    compare_periods, growth_percent, avg_weight_kg, duplicate_order_rows, completed_without_payment,
    completed_underpaid, finance_reconcile_month, finance_reported_month, finance_disagree_months,
    unknown_customer_orders, best_product]}


def expected(intent: str, params: dict, T: dict):
    """Canonical expected answer value for an intent."""
    return INTENT_FUNCS[intent](T, params)


def revenue_alternatives(T, period, currency="USD", filters=None) -> list[dict]:
    """Expected D2 alternatives for total_revenue."""
    gross = _revenue(T, _scope(T, period, filters, statuses=None), currency)
    out = [{"label": "gross sales including refunded and cancelled orders", "value": round(gross, 2)}]
    rows = _scope(T, period, filters)
    if (rows["currency"] == "EUR").any():
        out.append({"label": "revenue if the FX carry-forward months used the next available month rate instead",
                    "value": round(_revenue(T, rows, currency, rates="next"), 2)})
    return out
