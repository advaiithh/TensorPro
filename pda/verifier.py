"""Fresh-process re-verification, comparison rules and data invariants."""
from __future__ import annotations

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pda import cleaning, config
from pda.executor import run_script


def values_equal(a, b, unit: str | None = None) -> bool:
    """Recursive comparison: numbers within tolerance, everything else exact."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        tol = config.RATIO_TOL if unit == "percent" else config.MONEY_TOL
        return abs(a - b) <= tol
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k], unit) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(values_equal(x, y, unit) for x, y in zip(a, b))
    return a == b


def resolve(path) -> Path:
    """Script paths in records are absolute or relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else config.ROOT / p


def _fresh_run(path, data_dir) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        return run_script(resolve(path), Path(data_dir).resolve(), cwd=tmp)


def verify_record(record: dict, data_dir) -> dict:
    """Re-run the pandas script(s) in a fresh process from another cwd and compare with the claim."""
    jobs = []
    if record.get("code_path"):
        jobs.append(("answer", record["code_path"], record.get("answer_value"), record.get("unit"),
                     record.get("alternatives")))
    for c in record.get("conditional_answers") or []:
        if c.get("code_path"):
            jobs.append((c.get("label", "conditional"), c["code_path"], c.get("value"), c.get("unit"), None))
    if not jobs:
        return {"verified": None, "reproduced_value": None, "message": "no code to verify"}
    problems, reproduced = [], None
    for name, path, claimed, unit, alts in jobs:
        res = _fresh_run(path, data_dir)
        if name == "answer":
            reproduced = res["value"]
        if not res["ok"]:
            problems.append(f"{name}: re-run failed ({res['details'].get('error')})")
            continue
        if not values_equal(res["value"], claimed, unit):
            problems.append(f"{name}: claimed {claimed!r} but re-run gave {res['value']!r}")
        if alts is not None and not values_equal(res["details"].get("alternatives", []), alts, unit):
            problems.append(f"{name}: alternatives differ on re-run")
    if problems:
        return {"verified": False, "reproduced_value": reproduced, "message": "; ".join(problems)}
    return {"verified": True, "reproduced_value": reproduced,
            "message": f"re-ran {len(jobs)} script(s) in fresh processes; all values reproduced"}


def verify_crosscheck(record: dict, data_dir) -> dict:
    """Re-run the SQL implementation and compare with the pandas answer."""
    if not record.get("sql_code_path"):
        return {"agree": None, "sql_value": None, "message": "no SQL implementation"}
    res = _fresh_run(record["sql_code_path"], data_dir)
    if not res["ok"]:
        return {"agree": False, "sql_value": None, "message": f"SQL script failed ({res['details'].get('error')})"}
    if values_equal(res["value"], record.get("answer_value"), record.get("unit")):
        return {"agree": True, "sql_value": res["value"], "message": "pandas and SQL implementations agree"}
    return {"agree": False, "sql_value": res["value"],
            "message": f"pandas gave {record.get('answer_value')!r} but SQL gave {res['value']!r}"}


def _load_records(answers_dir) -> list[dict]:
    records = []
    for path in sorted(Path(answers_dir).glob("Q*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(rec, dict) and "id" in rec:
            records.append(rec)
    return records


def verify_all(answers_dir, data_dir) -> dict:
    """Verify every answered / clarification record in answers_dir (parallel)."""
    records = [r for r in _load_records(answers_dir) if r.get("status") in ("answered", "needs_clarification")]

    def one(rec):
        v = verify_record(rec, data_dir)
        c = verify_crosscheck(rec, data_dir) if rec.get("status") == "answered" else {"agree": None}
        return rec["id"], v, c

    with ThreadPoolExecutor(max_workers=config.workers()) as pool:
        out = list(pool.map(one, records))
    answered = [r for r in records if r["status"] == "answered"]
    verify_failed = sorted(i for i, v, _ in out if v["verified"] is False)
    cross_failed = sorted(i for i, _, c in out if c["agree"] is False)
    return {
        "total_records": len(_load_records(answers_dir)),
        "checked": len(records),
        "answered": len(answered),
        "verified": sum(1 for i, v, _ in out if v["verified"] is True),
        "verify_failed": verify_failed,
        "crosschecked": sum(1 for i, _, c in out if c["agree"] is True),
        "crosscheck_failed": cross_failed,
        "results": {i: {"verification": v, "crosscheck": c} for i, v, c in out},
        "ok": not verify_failed and not cross_failed,
    }


def check_invariants(data_dir) -> dict:
    """In-process sanity checks on the cleaned data: name -> {pass, message}."""
    d = cleaning.load_clean(data_dir)
    o = d["orders"]
    raw = cleaning.read_table(Path(data_dir) / "orders.csv")
    comp = o[cleaning.completed(o)]
    total = float(comp["revenue_usd"].sum())
    by_country = float(comp.groupby("country")["revenue_usd"].sum().sum())
    by_month = float(comp.groupby("order_month")["revenue_usd"].sum().sum())
    distinct = int(raw["order_id"].str.strip().nunique())
    out_of_range = int(((o["order_date"] < config.START_DATE) | (o["order_date"] > config.END_DATE + " 23:59:59")).sum())
    checks = {
        "clean_rows_equal_distinct_order_ids": (
            len(o) == distinct, f"clean rows {len(o)} vs raw distinct order_ids {distinct}"),
        "revenue_by_country_sums_to_total": (
            abs(by_country - total) <= 0.01, f"by country {by_country:.2f} vs total {total:.2f}"),
        "revenue_by_month_sums_to_total": (
            abs(by_month - total) <= 0.01, f"by month {by_month:.2f} vs total {total:.2f}"),
        "no_nan_usd_rate": (int(o["usd_rate"].isna().sum()) == 0, f"{int(o['usd_rate'].isna().sum())} NaN usd_rate"),
        "dates_within_range": (out_of_range == 0, f"{out_of_range} orders outside {config.START_DATE}..{config.END_DATE}"),
        "revenue_non_negative": (int((o["revenue_usd"].dropna() < 0).sum()) == 0,
                                 f"{int((o['revenue_usd'].dropna() < 0).sum())} negative revenue rows"),
    }
    return {name: {"pass": bool(ok), "message": msg} for name, (ok, msg) in checks.items()}
