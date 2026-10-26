"""Intent -> standalone pandas script text (D3, implementation 1)."""
from __future__ import annotations

import json
from pathlib import Path

CLEANING_PATH = Path(__file__).with_name("cleaning.py")

PROLOGUE = '''

import argparse

DEFAULT_DATA_DIR = {data_dir}
PARAMS_JSON = {params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = ap.parse_args()
    P = json.loads(PARAMS_JSON)
    d = load_clean(args.data_dir)
    o = d["orders"]

    def finish(value, unit, details):
        details["notes"] = d["notes"]
        emit_result(value, unit, details)

'''

EPILOGUE = '''

if __name__ == "__main__":
    main()
'''

GROSS_LABEL = "gross sales including refunded and cancelled orders"
FX_LABEL = "revenue if the FX carry-forward months used the next available month rate instead"

SNIPPETS: dict[str, str] = {}

SNIPPETS["total_revenue"] = f'''
    period, currency, filters = P["period"], P["currency"], P["filters"]
    scope = period_mask(o, period) & apply_filters(o, filters)
    sel = o[scope & completed(o)]
    value = to_currency(sel, sel["revenue_usd"], currency, d["rates"]).sum()
    gross = o[scope]
    alts = [{{"label": "{GROSS_LABEL}",
             "value": to_currency(gross, gross["revenue_usd"], currency, d["rates"]).sum()}}]
    if (sel["currency"] == "EUR").any():
        nr = next_rate_table(d["fx"])
        usd_next = sel["quantity"] * sel["unit_price"] * np.where(
            sel["currency"] == "EUR", sel["order_month"].map(nr), 1.0)
        alts.append({{"label": "{FX_LABEL}",
                     "value": to_currency(sel, usd_next, currency, nr).sum()}})
    details = {{"caveats": money_caveats(o, scope, d["finance"]), "alternatives": alts,
               "rows_used": int(len(sel)), "currency": currency}}
    finish(value, currency, details)
'''

SNIPPETS["order_count"] = '''
    period, status, filters = P["period"], P["status"], P["filters"]
    scope = period_mask(o, period) & apply_filters(o, filters)
    sel = o[scope & (o["status"] == status)] if status else o[scope]
    value = sel["order_id"].nunique()
    alts = []
    if not status:
        for st in sorted(o["status"].unique()):
            alts.append({"label": "orders with status " + st,
                         "value": o[scope & (o["status"] == st)]["order_id"].nunique()})
    finish(value, "orders", {"alternatives": alts, "rows_used": int(len(sel))})
'''

SNIPPETS["avg_order_value"] = '''
    scope = period_mask(o, P["period"]) & apply_filters(o, P["filters"])
    sel = o[scope & completed(o)]
    n = sel["order_id"].nunique()
    value = sel["revenue_usd"].sum() / n if n else None
    every = o[scope]
    n_all = every["order_id"].nunique()
    alts = [{"label": "average over all orders (any status) instead of completed orders only",
             "value": every["revenue_usd"].sum() / n_all if n_all else None}]
    details = {"caveats": money_caveats(o, scope, d["finance"]), "alternatives": alts, "rows_used": int(len(sel))}
    finish(value, "USD", details)
'''

SNIPPETS["customer_count"] = '''
    cust = d["customers"]
    if P["country"]:
        cust = cust[cust["country"] == P["country"]]
    value = len(cust)
    finish(value, "customers", {"alternatives": [], "rows_used": int(len(cust))})
'''

SNIPPETS["revenue_by_group"] = f'''
    key = {{"country": "country", "category": "category", "segment": "segment",
           "month": "order_month", "product": "product_name"}}[P["group"]]
    scope = period_mask(o, P["period"])
    sel = o[scope & completed(o)]

    def ranked(rows):
        totals = rows.groupby(key)["revenue_usd"].sum()
        return sorted(([str(k), float(v)] for k, v in totals.items()), key=lambda kv: (-kv[1], kv[0]))

    mine, gross = ranked(sel), ranked(o[scope])
    value = mine[0] if P["top1"] else mine
    alts = [{{"label": "{GROSS_LABEL}", "value": gross[0] if P["top1"] else gross}}]
    details = {{"caveats": money_caveats(o, scope, d["finance"]), "alternatives": alts, "rows_used": int(len(sel))}}
    finish(value, "USD", details)
'''

SNIPPETS["top_customers"] = '''
    scope = period_mask(o, P["period"])
    sel = o[scope & completed(o) & o["customer_id"].notna()]
    totals = sel.groupby("customer_id")["revenue_usd"].sum()
    ranked = sorted(([str(k), float(v)] for k, v in totals.items()), key=lambda kv: (-kv[1], kv[0]))
    value = ranked[: int(P["n"])]
    details = {"caveats": money_caveats(o, scope, d["finance"]), "alternatives": [], "rows_used": int(len(sel))}
    finish(value, "USD", details)
'''

_REV_HELPER = '''
    pa, pb = P["period_a"], P["period_b"]

    def rev(period, only_completed=True):
        m = period_mask(o, period)
        if only_completed:
            m = m & completed(o)
        return float(o.loc[m, "revenue_usd"].sum())

    ra, rb = rev(pa), rev(pb)
    scope = period_mask(o, pa) | period_mask(o, pb)
    pct = (rb - ra) / ra * 100 if ra else None
    ga, gb = rev(pa, False), rev(pb, False)
'''

SNIPPETS["compare_periods"] = _REV_HELPER + f'''
    value = rb - ra
    alts = [{{"label": "{GROSS_LABEL} (difference)", "value": gb - ga}}]
    details = {{"revenue_a": ra, "revenue_b": rb, "percent_change": pct,
               "caveats": money_caveats(o, scope, d["finance"]), "alternatives": alts,
               "rows_used": int((scope & completed(o)).sum())}}
    finish(value, "USD", details)
'''

SNIPPETS["growth_percent"] = _REV_HELPER + f'''
    value = pct
    alts = [{{"label": "{GROSS_LABEL} (growth)", "value": (gb - ga) / ga * 100 if ga else None}}]
    details = {{"revenue_a": ra, "revenue_b": rb, "zero_baseline": ra == 0,
               "caveats": money_caveats(o, scope, d["finance"]), "alternatives": alts,
               "rows_used": int((scope & completed(o)).sum())}}
    finish(value, "percent", details)
'''

SNIPPETS["avg_weight_kg"] = '''
    prods = d["products"]
    if P["category"]:
        prods = prods[prods["category"] == P["category"]]
    value = prods["weight_kg"].mean()
    finish(value, "kg", {"alternatives": [], "rows_used": int(len(prods))})
'''

SNIPPETS["duplicate_order_rows"] = '''
    raw = read_table(Path(args.data_dir) / "orders.csv")
    value = len(raw) - raw["order_id"].str.strip().nunique()
    finish(value, "rows", {"alternatives": [], "rows_used": int(len(raw))})
'''

SNIPPETS["completed_without_payment"] = '''
    comp = o[completed(o)]
    paid = d["payments"].groupby("order_id")["amount"].sum()
    value = comp["order_id"].map(paid).isna().sum()
    finish(value, "orders", {"alternatives": [], "rows_used": int(len(comp))})
'''

SNIPPETS["completed_underpaid"] = '''
    comp = o[completed(o)]
    paid = comp["order_id"].map(d["payments"].groupby("order_id")["amount"].sum())
    total = (comp["quantity"] * comp["unit_price"]).round(2)
    value = ((total - paid) > 0.01).sum()
    finish(value, "orders", {"alternatives": [], "rows_used": int(len(comp))})
'''

_FIN_HELPER = '''
    fin = d["finance"]
    month = P["month"]
    row = fin[fin["month"] == month]
    comp = o[completed(o) & (o["order_month"] == month)]
    computed = float(comp["revenue_usd"].sum())
    reported = float(row["reported_revenue_usd"].iloc[0]) if len(row) else None
'''

SNIPPETS["finance_reconcile_month"] = _FIN_HELPER + '''
    value = reported - computed if reported is not None else None
    match = reported is not None and abs(reported - computed) <= 1.0
    verdict = "match" if match else "disagree"
    details = {"month": month, "reported": reported, "computed": computed, "match": match,
               "verdict": verdict, "alternatives": [], "rows_used": int(len(comp))}
    finish(value, "USD", details)
'''

SNIPPETS["finance_reported_month"] = _FIN_HELPER + '''
    conflict = reported is not None and abs(reported - computed) > 1.0
    details = {"month": month, "reported": reported, "computed": computed, "conflict": conflict,
               "alternatives": [], "rows_used": int(len(comp))}
    finish(reported, "USD", details)
'''

SNIPPETS["finance_disagree_months"] = '''
    year = P["year"]
    months = [m for m in finance_conflicts(o, d["finance"]) if year is None or m.startswith(str(year) + "-")]
    finish(len(months), "months", {"months": months, "alternatives": [], "rows_used": int(len(d["finance"]))})
'''

SNIPPETS["unknown_customer_orders"] = '''
    blank = o["customer_id"].isna() | (o["customer_id"].astype(str).str.strip() == "")
    value = o[blank]["order_id"].nunique()
    finish(value, "orders", {"alternatives": [], "rows_used": int(blank.sum())})
'''

SNIPPETS["best_product"] = '''
    scope = period_mask(o, P["period"])
    sel = o[scope & completed(o)]
    col = "revenue_usd" if P["metric"] == "revenue" else "quantity"
    totals = sel.groupby("product_name")[col].sum()
    ranked = sorted(([str(k), float(v)] for k, v in totals.items()), key=lambda kv: (-kv[1], kv[0]))
    value = ranked[0]
    unit = "USD" if P["metric"] == "revenue" else "units"
    details = {"alternatives": [], "rows_used": int(len(sel))}
    if P["metric"] == "revenue":
        details["caveats"] = money_caveats(o, scope, d["finance"])
    finish(value, unit, details)
'''


def comment_block(header: str) -> str:
    """Render a header as ASCII comment lines (no way to break out of a comment)."""
    text = str(header).encode("ascii", "replace").decode("ascii")
    lines = [ln.strip() for ln in text.replace("\r", "\n").split("\n")]
    return "\n".join("# " + ln for ln in lines if ln) or "#"


def build_script(intent: str, params: dict, data_dir_hint: str, header: str) -> str:
    """Return a complete standalone pandas script for the intent."""
    if intent not in SNIPPETS:
        raise ValueError(f"unknown intent: {intent}")
    head = comment_block(header)
    head += f"\n# intent: {intent}\n# params: " + json.dumps(params, sort_keys=True).replace("\n", " ") + "\n"
    cleaning_src = CLEANING_PATH.read_text(encoding="utf-8")
    prologue = PROLOGUE.format(data_dir=json.dumps(str(data_dir_hint)),
                               params=json.dumps(json.dumps(params, sort_keys=True)))
    return head + "\n" + cleaning_src.rstrip("\n") + "\n" + prologue + SNIPPETS[intent].strip("\n") + "\n" + EPILOGUE
