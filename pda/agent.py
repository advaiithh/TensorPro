"""The agent: parse -> guard -> codegen -> execute -> crosscheck -> verify -> record."""
from __future__ import annotations

import calendar
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pda import cleaning, config, hybrid, llm, profiler, verifier
from pda.codegen import build_script
from pda.executor import run_many
from pda.intents import FINANCE_INTENTS, SINGLE_PERIOD, fill_year, parse
from pda.reasons import CLEAR_REFUSAL_CATEGORIES, REASONS, format_message
from pda.sqlgen import build_sql_script

MONEY_INTENTS = {"total_revenue", "avg_order_value", "revenue_by_group", "top_customers", "compare_periods",
                 "growth_percent", "best_product", "finance_reconcile_month", "finance_reported_month"}
TABLES = {
    "total_revenue": ["orders.csv", "fx_rates.csv", "customers.csv", "products.csv"],
    "order_count": ["orders.csv", "customers.csv", "products.csv"],
    "avg_order_value": ["orders.csv", "fx_rates.csv", "customers.csv", "products.csv"],
    "customer_count": ["customers.csv"],
    "revenue_by_group": ["orders.csv", "fx_rates.csv", "customers.csv", "products.csv"],
    "top_customers": ["orders.csv", "fx_rates.csv", "customers.csv"],
    "compare_periods": ["orders.csv", "fx_rates.csv"],
    "growth_percent": ["orders.csv", "fx_rates.csv"],
    "avg_weight_kg": ["products.csv"],
    "duplicate_order_rows": ["orders.csv"],
    "completed_without_payment": ["orders.csv", "payments.csv"],
    "completed_underpaid": ["orders.csv", "payments.csv"],
    "finance_reconcile_month": ["orders.csv", "fx_rates.csv", "finance_summary.csv"],
    "finance_reported_month": ["orders.csv", "fx_rates.csv", "finance_summary.csv"],
    "finance_disagree_months": ["orders.csv", "fx_rates.csv", "finance_summary.csv"],
    "unknown_customer_orders": ["orders.csv"],
    "best_product": ["orders.csv", "fx_rates.csv", "products.csv"],
}


# ---------- text helpers ----------

def money(v) -> str:
    return f"{float(v):,.2f}"


def whole(v) -> str:
    return f"{int(round(float(v))):,}"


def period_text(p: dict | None) -> str:
    kind = (p or {}).get("kind", "all")
    if kind == "all":
        return "the whole data range (2024-01 to 2025-12)"
    if kind == "year":
        return str(p["year"])
    if kind == "quarter":
        return f"Q{p['q']} {p['year']}"
    return f"{calendar.month_name[int(p['month'])]} {p['year']}"


def filter_text(filters: dict | None) -> str:
    names = {"country": "country", "category": "category", "segment": "segment"}
    parts = []
    for k in ("country", "category", "segment"):
        v = (filters or {}).get(k)
        if v:
            parts.append(f"{names[k]} {config.COUNTRY_NAMES.get(v, v)}" if k == "country" else f"{names[k]} {v}")
    return ", ".join(parts)


def scope_text(params: dict) -> str:
    text = period_text(params.get("period"))
    f = filter_text(params.get("filters"))
    if params.get("country"):
        f = f"country {config.COUNTRY_NAMES.get(params['country'], params['country'])}"
    return text + (f" ({f})" if f else "")


def ranked_text(items: list, unit: str, limit: int = 12) -> str:
    shown = [f"{n} ({money(v)} {unit})" for n, v in items[:limit]]
    more = f"; and {len(items) - limit} more" if len(items) > limit else ""
    return "; ".join(shown) + more


def answer_text(intent: str, params: dict, value, unit: str, details: dict) -> str:
    """Human readable sentence for an answered question."""
    s = scope_text(params)
    if intent == "total_revenue":
        return f"Total revenue in {s} was {money(value)} {unit} (completed orders only)."
    if intent == "order_count":
        st = params.get("status")
        what = f"{st} orders" if st else "orders (all statuses, distinct order_id)"
        return f"There were {whole(value)} {what} in {s}."
    if intent == "avg_order_value":
        return f"The average order value in {s} was {money(value)} USD (completed orders only)."
    if intent == "customer_count":
        return f"There are {whole(value)} registered customers in {s}." if params.get("country") else (
            f"There are {whole(value)} registered customers in total (after removing duplicate rows).")
    if intent == "revenue_by_group":
        g = params["group"]
        if params.get("top1"):
            return f"The {g} with the highest revenue in {s} was {value[0]} with {money(value[1])} USD."
        return f"Revenue by {g} in {s}: " + ranked_text(value, "USD") + "."
    if intent == "top_customers":
        return f"Top {params['n']} customers by revenue in {s}: " + ranked_text(value, "USD") + "."
    if intent == "compare_periods":
        pct = details.get("percent_change")
        tail = f" ({pct:+.2f}%)" if pct is not None else ""
        return (f"Revenue in {period_text(params['period_b'])} was {money(details['revenue_b'])} USD versus "
                f"{money(details['revenue_a'])} USD in {period_text(params['period_a'])}: a difference of "
                f"{money(value)} USD{tail}.")
    if intent == "growth_percent":
        return (f"Revenue growth from {period_text(params['period_a'])} to {period_text(params['period_b'])} was "
                f"{value:.2f} percent ({money(details['revenue_a'])} USD to {money(details['revenue_b'])} USD).")
    if intent == "avg_weight_kg":
        cat = f" for {params['category']}" if params.get("category") else " across all products"
        return f"The average product weight{cat} is {value:.2f} kg (plain mean over products, lb converted to kg)."
    if intent == "duplicate_order_rows":
        return f"The orders data contains {whole(value)} duplicate order rows (raw rows minus distinct order_id)."
    if intent == "completed_without_payment":
        return f"{whole(value)} completed orders have no payment record."
    if intent == "completed_underpaid":
        return f"{whole(value)} completed orders were underpaid (payments below the order total by more than 0.01)."
    if intent in ("finance_reconcile_month", "finance_reported_month"):
        rep, comp = details["reported"], details["computed"]
        diff = rep - comp
        if abs(diff) > config.FINANCE_TOL:
            return (f"Finance summary reports {money(rep)} for {details['month']}, but the order data computes "
                    f"{money(comp)} (difference {money(diff)}). The two sources disagree.")
        return (f"Finance summary reports {money(rep)} for {details['month']} and the order data agrees "
                f"(computed {money(comp)}, difference {money(diff)}). The two sources match.")
    if intent == "finance_disagree_months":
        months = details.get("months", [])
        where = f"in {params['year']}" if params.get("year") else "over the whole data range"
        listing = ": " + ", ".join(months) if months else ""
        return (f"The finance summary disagrees with the order data in {len(months)} months {where}{listing} "
                f"(difference above 1.00 USD).")
    if intent == "unknown_customer_orders":
        return f"{whole(value)} orders have no customer_id (unknown customer)."
    if intent == "best_product":
        what = f"{money(value[1])} USD revenue" if params["metric"] == "revenue" else f"{whole(value[1])} units"
        return f"The best selling product by {params['metric']} in {s} is {value[0]} with {what}."
    return f"Answer: {value} {unit}"


def assumptions_for(intent: str, params: dict, parse_assumptions: list | None) -> list[str]:
    out = []
    if intent in MONEY_INTENTS - {"finance_reconcile_month", "finance_reported_month"}:
        out.append("Revenue counts completed orders only; refunded and cancelled orders are excluded (rule 5)")
        out.append("EUR orders are converted to USD with the monthly FX rate; missing months carry forward the "
                   "latest earlier rate (rule 6)")
    if intent == "total_revenue":
        out.append("Amounts are in USD (rule 10)" if params.get("currency", "USD") == "USD" else
                   "Amounts are converted to EUR by dividing each order's USD revenue by that order's month rate "
                   "(rule 10)")
    if intent in ("order_count", "avg_order_value", "customer_count", "unknown_customer_orders"):
        out.append("Orders are distinct order_ids after removing duplicate rows (rules 1 and 7)")
    if intent == "customer_count":
        out.append("Customers are registered customers after removing duplicate rows, whether or not they ordered "
                   "(rule 13)")
    if intent == "avg_order_value":
        out.append("Average order value = revenue / distinct completed orders in scope (rule 14)")
    if intent == "avg_weight_kg":
        out.append("Weights are compared in kg (lb x 0.45359237); plain mean over products (rule 9)")
    if intent in ("revenue_by_group", "top_customers", "best_product"):
        out.append("Ties in rankings are broken by name or id ascending (rule 20)")
    if intent == "top_customers":
        out.append("Orders with an unknown customer are excluded from the ranking")
    if intent in FINANCE_INTENTS:
        out.append("A difference above 1.00 USD counts as disagreement; the order data follows rules 1-6 and is "
                   "the reference")
    if intent in ("completed_without_payment", "completed_underpaid"):
        out.append("Underpaid means the payments for the order sum to less than the order total (order currency) "
                   "by more than 0.01; orders with no payment row are counted separately")
    if "period" in params or "period_a" in params:
        out.append("Order dates are parsed with the source system format (rule 3)")
    return out + list(parse_assumptions or [])


def _alt_text(alt_list: list) -> list[dict]:
    return [{"label": a.get("label", ""), "value": a.get("value")} for a in alt_list or []]


class Agent:
    """Answers questions with proof-carrying code (pandas + SQL) and refuses when it cannot be sure."""

    def __init__(self, data_dir="data", answers_dir="answers", use_llm: bool = False, use_hybrid: bool = False,
                 hybrid_client=None, generic: bool = False):
        self.data_dir = Path(data_dir).resolve()
        self.answers_dir = Path(answers_dir)
        self.answers_dir.mkdir(parents=True, exist_ok=True)
        self.use_llm = use_llm
        self.use_hybrid = use_hybrid          # local-LLM fallback for questions the rules cannot map
        self.hybrid_client = hybrid_client    # None = OllamaClient from the environment
        self.generic = generic                # uploaded data in its own format: answered only by the local AI
        self._profile: dict | None = None
        self._lock = threading.Lock()
        self._counter_lock = threading.Lock()

    # ---------- plumbing ----------

    def profile(self) -> dict:
        """Data health profile, computed once; empty if the data cannot be read."""
        with self._lock:
            if self._profile is None:
                try:
                    self._profile = profiler.profile(self.data_dir)
                except Exception:  # noqa: BLE001 - a missing folder must not crash the agent
                    self._profile = {}
            return self._profile

    def _rec_path(self, path: Path) -> str:
        p = Path(path).resolve()
        try:
            return p.relative_to(config.ROOT).as_posix()
        except ValueError:
            return str(p)

    def _next_id(self) -> str:
        with self._counter_lock:
            nums = [int(m.group(1)) for f in self.answers_dir.glob("Q*.json")
                    if (m := re.match(r"Q(\d+)$", f.stem))]
            return f"Q{(max(nums) + 1 if nums else 1):03d}"

    def _blank(self, qid: str, text: str) -> dict:
        return {
            "id": qid, "question": text, "status": "refused", "answer_value": None, "unit": None,
            "answer_text": "", "reason_code": None, "remedy": None, "clarification_options": [],
            "conditional_answers": [], "alternatives": [], "assumptions": [], "data_quality_notes": [],
            "health": [], "caveats": {}, "evidence": {"tables": [], "rows_used": 0, "filters": "none"},
            "code_path": None, "sql_code_path": None,
            "verification": {"verified": None, "reproduced_value": None, "message": "no code was run"},
            "crosscheck": {"agree": None, "sql_value": None, "message": "no SQL implementation was run"},
            "confidence": "high",
        }

    def _save(self, rec: dict) -> dict:
        path = self.answers_dir / f"{rec['id']}.json"
        path.write_text(json.dumps(rec, indent=2, ensure_ascii=True), encoding="utf-8")
        return rec

    # ---------- refusals ----------

    def _refuse(self, rec: dict, code: str, detail: str = "", message: str | None = None) -> dict:
        info = REASONS[code]
        msg = message or format_message(code, detail)
        rec.update(status="refused", answer_value=None, unit=None, reason_code=code, remedy=info["remedy"],
                   answer_text=f"I can't determine this from the data: {msg}. To make this answerable: "
                               f"{info['remedy']}",
                   confidence="high" if info["category"] in CLEAR_REFUSAL_CATEGORIES else "medium")
        return rec

    # ---------- main entry ----------

    def answer(self, question_text: str, qid: str | None = None) -> dict:
        """Answer one question; never raises and never returns a guessed number."""
        qid = qid or self._next_id()
        rec = self._blank(qid, question_text if isinstance(question_text, str) else str(question_text))
        try:
            rec = self._answer(rec, question_text)
        except Exception as exc:  # noqa: BLE001 - last line of defence
            rec = self._refuse(self._blank(qid, rec["question"]), "EXECUTION_FAILED",
                               f"internal error: {type(exc).__name__}: {exc}")
        return self._save(rec)

    def answer_batch(self, items: list[tuple[str, str]]) -> list[dict]:
        """Answer many (id, text) pairs in parallel; the profile is computed before threads start."""
        self.profile()
        with ThreadPoolExecutor(max_workers=config.workers()) as pool:
            return list(pool.map(lambda it: self.answer(it[1], it[0]), items))

    def _answer(self, rec: dict, text: str) -> dict:
        if self.generic:   # the 17 rule-based analyses and their keyword guards are specific to the demo format
            return self._hybrid(rec, text, None)
        res = parse(text)
        if res.status == "refused" and res.reason_code == "UNSUPPORTED_QUESTION" and self.use_llm:
            alt = llm.llm_parse(text)
            if alt is not None and alt.status == "answered":
                res = alt
        rec["health"] = []
        if res.status == "refused":
            if res.reason_code == "UNSUPPORTED_QUESTION" and self.use_hybrid:
                return self._hybrid(rec, text, res)
            return self._refuse(rec, res.reason_code, message=res.message)
        if res.status == "needs_clarification":
            return self._clarify(rec, res)
        return self._answered(rec, res)

    # ---------- answered ----------

    def _finance_month_missing(self, intent: str, params: dict) -> bool:
        if intent not in ("finance_reconcile_month", "finance_reported_month"):
            return False
        try:
            fin = cleaning.read_table(self.data_dir / "finance_summary.csv")
        except Exception:  # noqa: BLE001 - the script will report the real error
            return False
        return params["month"] not in set(fin["month"].str.strip())

    def _write_scripts(self, rec: dict, intent: str, params: dict) -> tuple[Path, Path]:
        header = f"{rec['id']}: {rec['question']}"
        py = self.answers_dir / f"{rec['id']}.py"
        sql = self.answers_dir / f"{rec['id']}_sql.py"
        py.write_text(build_script(intent, params, str(self.data_dir), header), encoding="utf-8")
        sql.write_text(build_sql_script(intent, params, str(self.data_dir), header), encoding="utf-8")
        return py, sql

    def _answered(self, rec: dict, res) -> dict:
        intent, params = res.intent, res.params
        if self._finance_month_missing(intent, params):
            return self._refuse(rec, "MISSING_SOURCE_VALUE",
                                f"finance_summary.csv has no row for {params['month']}")
        py, sql = self._write_scripts(rec, intent, params)
        rec["code_path"], rec["sql_code_path"] = self._rec_path(py), self._rec_path(sql)
        r_py, r_sql = run_many([py, sql], self.data_dir)
        if not r_py["ok"] or not r_sql["ok"]:
            bad = r_py if not r_py["ok"] else r_sql
            which = "pandas" if not r_py["ok"] else "SQL"
            return self._refuse(rec, "EXECUTION_FAILED", f"{which} script: {bad['details'].get('error')}")
        value, unit, details = r_py["value"], r_py["unit"], r_py["details"]
        if intent == "growth_percent" and details.get("zero_baseline"):
            return self._refuse(rec, "ZERO_BASELINE", f"revenue in {period_text(params['period_a'])} is zero")
        if value is None:
            return self._refuse(rec, "EXECUTION_FAILED", "there are no matching orders, so the value is undefined")

        rec.update(status="answered", answer_value=value, unit=unit)
        rec["answer_text"] = answer_text(intent, params, value, unit, details)
        rec["alternatives"] = _alt_text(details.get("alternatives"))
        rec["assumptions"] = assumptions_for(intent, params, res.assumptions)
        rec["data_quality_notes"] = list(details.get("notes", []))
        rec["health"] = profiler.relevant_issues(intent, params, self.profile())
        caveats = details.get("caveats") or {"rows_in_scope": details.get("rows_used", 0)}
        rec["caveats"] = caveats
        rec["evidence"] = {"tables": TABLES[intent], "rows_used": details.get("rows_used", 0),
                           "filters": json.dumps(params, sort_keys=True)}
        months = caveats.get("finance_conflict_months") or []
        if months and intent in MONEY_INTENTS and intent not in ("finance_reconcile_month", "finance_reported_month"):
            rec["data_quality_notes"].append(
                f"finance_summary disagrees with the order data for {', '.join(months)}; this answer follows "
                f"the order data (rule 5).")

        # verification: fresh-process re-run, then SQL crosscheck
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ver = pool.submit(verifier.verify_record, rec, self.data_dir)
            f_chk = pool.submit(verifier.verify_crosscheck, rec, self.data_dir)
            rec["verification"], rec["crosscheck"] = f_ver.result(), f_chk.result()
        if rec["verification"]["verified"] is not True:
            return self._refuse(rec, "NOT_REPRODUCIBLE", rec["verification"]["message"])
        if rec["crosscheck"]["agree"] is not True:
            return self._refuse(rec, "CROSSCHECK_MISMATCH",
                                f"pandas value {value!r}, SQL value {rec['crosscheck']['sql_value']!r}")

        rows = caveats.get("rows_in_scope", 0) or 0
        affected = sum(caveats.get(k, 0) or 0 for k in ("fx_carried_rows", "price_filled_rows", "unknown_customer_rows"))
        no_period = any("No time period" in a for a in rec["assumptions"])
        high = affected < 0.05 * rows and not no_period if rows else not no_period
        rec["confidence"] = "high" if high else "medium"
        return rec

    # ---------- hybrid (local LLM fallback) ----------

    def _verify_pair(self, py_path: Path, sql_path: Path, value, unit) -> tuple[dict, dict]:
        """Fresh-process re-run of the pandas script and SQL crosscheck, as for rule-based answers."""
        probe = {"code_path": self._rec_path(py_path), "sql_code_path": self._rec_path(sql_path),
                 "answer_value": value, "unit": unit}
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ver = pool.submit(verifier.verify_record, probe, self.data_dir)
            f_chk = pool.submit(verifier.verify_crosscheck, probe, self.data_dir)
            return f_ver.result(), f_chk.result()

    AI_REMEDY = ("Rephrase the question more precisely (name the measure, period and currency) or ask one of the "
                 "supported questions; an AI answer is shown only when two independent programs agree.")

    def _ai_refusal(self, rec: dict, code: str, detail: str) -> dict:
        """A refusal for a failed AI attempt, with a remedy that fits AI failures (not the data-folder hint)."""
        rec = self._refuse(rec, code, detail)
        rec["remedy"] = self.AI_REMEDY
        rec["answer_text"] = rec["answer_text"].split(" To make this answerable:")[0] + \
            " To make this answerable: " + self.AI_REMEDY
        return rec

    def _hybrid(self, rec: dict, text: str, res) -> dict:
        """The rules could not map the question: a local LLM writes pandas and SQL; only verified agreement counts."""
        solver = hybrid.HybridSolver(self.data_dir, self.answers_dir, self.hybrid_client, generic=self.generic)
        out = solver.solve(text, rec["id"])
        rec.update(engine=f"hybrid ({out.model})", ai_trace=out.trace)
        if out.status == "unavailable":
            if res is None:
                return self._refuse(rec, "UNSUPPORTED_QUESTION", "data in its own format is answered only by the "
                                                                 f"local AI, which is not available: {out.why_not}")
            rec = self._refuse(rec, res.reason_code, message=res.message)
            rec["data_quality_notes"] = [f"The local AI fallback was not used: {out.why_not}."]
            return rec
        if out.status == "timeout":
            return self._ai_refusal(rec, "EXECUTION_FAILED", out.why_not)
        if out.status == "not_answerable":
            return self._refuse(rec, "UNSUPPORTED_QUESTION", f"the local AI model also found no way to answer it "
                                                             f"from the data: {out.why_not}")
        readings = out.readings
        agreed = [r for r in readings if r.agreed]
        if len(readings) > 1 and len(agreed) == len(readings) and \
                all(verifier.values_equal(r.py_value, agreed[0].py_value, r.unit) for r in agreed):
            readings = agreed[:1]          # the readings differ in wording only
        unit_of = {"number": None, "count": None}
        built_by = (f"The code was written by the local model {out.model}. It is shown only because an independent "
                    "pandas program and SQL program agreed and both re-ran in fresh processes.")
        rec["confidence"] = "medium"

        if len(readings) == 1:
            r = readings[0]
            rec["code_path"], rec["sql_code_path"] = self._rec_path(r.py_path), self._rec_path(r.sql_path)
            rec["evidence"] = {"tables": [], "rows_used": 0, "filters": r.text}
            if not r.agreed:
                if r.error:
                    side = r.error.split(":", 1)[0]
                    detail = f"the AI-written {side} program still failed after repairs: " \
                             f"{r.error.strip().splitlines()[-1][:200]}"
                    code = "EXECUTION_FAILED"
                else:
                    detail = f"AI-written pandas gave {r.py_value!r}, AI-written SQL gave {r.sql_value!r}"
                    code = "CROSSCHECK_MISMATCH"
                rec["crosscheck"] = {"agree": False, "sql_value": r.sql_value, "message": detail}
                return self._ai_refusal(rec, code, detail)
            rec["verification"], rec["crosscheck"] = self._verify_pair(r.py_path, r.sql_path, r.py_value, r.unit)
            if rec["verification"]["verified"] is not True:
                return self._refuse(rec, "NOT_REPRODUCIBLE", rec["verification"]["message"])
            if rec["crosscheck"]["agree"] is not True:
                return self._refuse(rec, "CROSSCHECK_MISMATCH", rec["crosscheck"]["message"])
            unit = unit_of.get(r.unit, r.unit)
            shown = money(r.py_value) if isinstance(r.py_value, float) else whole(r.py_value)
            cleaning_note = ("The generic cleaning (trimmed text, missing-value words, -999 codes, duplicates, number "
                             "and date columns) was applied before the AI-written code ran; see the Data health tab."
                             if self.generic else "The cleaning rules (duplicates, dates, currencies, missing prices) "
                             "were applied before the AI-written code ran.")
            rec.update(status="answered", answer_value=r.py_value, unit=unit,
                       answer_text=f"{shown} {unit or ''}".strip() + f" (reading used: {r.text}). Answered by the "
                                   "local AI fallback; pandas and SQL agreed."
                                   + (f" Note: {out.notes[0]}" if out.notes else ""),
                       assumptions=[f"Reading used: {r.text}", built_by],
                       data_quality_notes=[cleaning_note] + list(out.notes))
            solver.remember(text, r)   # verified: the same question on the same data is instant next time
            return rec

        conds = []
        for k, r in enumerate(readings, start=1):
            c = {"label": f"reading {k}", "assumption": r.text, "value": r.py_value if r.agreed else None,
                 "unit": unit_of.get(r.unit, r.unit), "code_path": self._rec_path(r.py_path),
                 "sql_code_path": self._rec_path(r.sql_path), "verified": False}
            if r.agreed:
                ver, chk = self._verify_pair(r.py_path, r.sql_path, r.py_value, r.unit)
                c["verified"] = ver["verified"] is True and chk["agree"] is True
            conds.append(c)
        if not any(c["verified"] for c in conds):
            return self._ai_refusal(rec, "CROSSCHECK_MISMATCH", "for no reading of the question did the "
                                                                "AI-written pandas and SQL programs agree")
        lines = [f"{c['label']}: {self._fmt_value(c) if c['verified'] else 'not verified'} ({c['assumption']})"
                 for c in conds]
        rec.update(status="needs_clarification", reason_code="AMBIGUOUS_METRIC", conditional_answers=conds,
                   remedy="Say which reading you mean, then ask again.",
                   clarification_options=[c["assumption"] for c in conds], assumptions=[built_by],
                   answer_text="I need a clarification before answering: the question can be read in more than one "
                               "way, and the readings give different numbers. Verified answers for each reading: "
                               + " | ".join(lines))
        ok = all(c["verified"] for c in conds)
        rec["verification"] = {"verified": ok, "reproduced_value": None,
                               "message": "every reading's pandas and SQL scripts re-ran and agreed" if ok
                               else "only some readings produced agreeing, re-runnable scripts"}
        return rec

    # ---------- clarification ----------

    def _conditional_specs(self, res) -> list[tuple[str, str, str, dict]]:
        """(label, assumption, intent, params) per plausible interpretation (section 10)."""
        code, intent, params = res.reason_code, res.intent, res.params
        specs = []
        if code == "AMBIGUOUS_YEAR" and intent and params:
            for y in config.YEARS:
                specs.append((f"assuming the year {y}", f"The missing year is taken as {y}.",
                              intent, fill_year(params, y)))
        elif code == "RELATIVE_DATE_NO_REFERENCE" and (params or {}).get("relative_phrase") == "last quarter" \
                and intent in SINGLE_PERIOD and len(params) > 1:
            p = {k: v for k, v in params.items() if k != "relative_phrase"}
            p["period"] = {"kind": "quarter", "year": 2025, "q": 4}
            specs.append(("last quarter = Q4 2025",
                          "Assuming 'now' is the end of the data (2025-12-31), last quarter is Q4 2025.", intent, p))
        elif code == "AMBIGUOUS_METRIC":
            period = (params or {}).get("period", dict(config.ALL_PERIOD))
            for metric, label in (("revenue", "by revenue"), ("units", "by units")):
                specs.append((label, f"Best selling is measured {label} over {period_text(period)}.",
                              "best_product", {"metric": metric, "period": period}))
        elif code == "AMBIGUOUS_TOP_N":
            period = (params or {}).get("period", dict(config.ALL_PERIOD))
            for n in (3, 5, 10):
                specs.append((f"top {n}", f"'Top customers' means the top {n} customers by revenue over "
                                          f"{period_text(period)}.", "top_customers", {"n": n, "period": period}))
        return specs

    def _clarify(self, rec: dict, res) -> dict:
        info = REASONS[res.reason_code]
        rec.update(status="needs_clarification", answer_value=None, unit=None, reason_code=res.reason_code,
                   remedy=info["remedy"], clarification_options=list(res.options or []), confidence="medium")
        specs = self._conditional_specs(res)
        paths = []
        for i, (label, assumption, intent, params) in enumerate(specs, start=1):
            path = self.answers_dir / f"{rec['id']}_c{i}.py"
            header = f"{rec['id']} conditional {i} ({label}): {rec['question']}"
            path.write_text(build_script(intent, params, str(self.data_dir), header), encoding="utf-8")
            paths.append(path)
        results = run_many(paths, self.data_dir)
        conds = []
        for (label, assumption, intent, params), path, r in zip(specs, paths, results):
            conds.append({"label": label, "assumption": assumption, "value": r["value"] if r["ok"] else None,
                          "unit": r["unit"] if r["ok"] else None, "code_path": self._rec_path(path),
                          "verified": False})
        rec["conditional_answers"] = conds
        if conds:
            def check_one(c):
                probe = {"code_path": c["code_path"], "answer_value": c["value"], "unit": c["unit"]}
                return verifier.verify_record(probe, self.data_dir)

            with ThreadPoolExecutor(max_workers=config.workers()) as pool:
                checks = list(pool.map(check_one, conds))
            for c, chk in zip(conds, checks):
                c["verified"] = chk["verified"] is True and c["value"] is not None
            ok = all(c["verified"] for c in conds)
            rec["verification"] = {
                "verified": ok, "reproduced_value": None,
                "message": ("all conditional scripts re-ran in fresh processes and reproduced their values" if ok
                            else "; ".join(chk["message"] for chk in checks if chk["verified"] is not True))}
        opts = ", ".join(rec["clarification_options"])
        text = f"I need a clarification before answering: {res.message}. {info['remedy']}"
        if opts:
            text += f" Options: {opts}."
        if conds:
            lines = [f"{c['label']}: {self._fmt_value(c)} ({c['assumption']})" for c in conds]
            text += " Verified answers for each interpretation: " + " | ".join(lines)
        rec["answer_text"] = text
        rec["assumptions"] = list(res.assumptions or [])
        rec["health"] = profiler.relevant_issues(res.intent, res.params or {}, self.profile()) if res.intent else []
        return rec

    @staticmethod
    def _fmt_value(c: dict) -> str:
        v, unit = c["value"], c.get("unit") or ""
        if isinstance(v, list) and v and isinstance(v[0], list):
            return f"{len(v)} customers, first {v[0][0]} {money(v[0][1])}, total {money(sum(x[1] for x in v))} {unit}"
        if isinstance(v, list):
            return f"{v[0]} ({money(v[1])} {unit})"
        if v is None:
            return "unavailable"
        return f"{money(v) if isinstance(v, float) else whole(v)} {unit}".strip()
