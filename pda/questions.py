"""Evaluation set (53 questions) plus paraphrases, with oracle-computed expectations."""
from __future__ import annotations

import copy

from pda import config, oracle

MONEY = config.MONEY_TOL
PCT = config.RATIO_TOL


def Y(y):
    return {"kind": "year", "year": y}


def Q(y, q):
    return {"kind": "quarter", "year": y, "q": q}


def M(y, m):
    return {"kind": "month", "year": y, "month": m}


ALL = {"kind": "all"}


def rev(period, currency="USD", filters=None):
    return {"period": period, "currency": currency, "filters": filters or {}}


def cnt(period, status=None, filters=None):
    return {"period": period, "status": status, "filters": filters or {}}


def aov(period, filters=None):
    return {"period": period, "filters": filters or {}}


def grp(group, period, top1=False):
    return {"group": group, "period": period, "top1": top1}


def ans(qid, text, cat, intent, params, tol=MONEY):
    return {"id": qid, "text": text, "category": cat, "expected_status": "answered", "intent": intent,
            "params": params, "tolerance": tol, "expected_reason_code": None, "conditional_spec": None}


def ref(qid, text, cat, code, intent=None, params=None):
    return {"id": qid, "text": text, "category": cat, "expected_status": "refused", "intent": intent,
            "params": params, "tolerance": MONEY, "expected_reason_code": code, "conditional_spec": None}


def clar(qid, text, cat, code, conditionals, intent=None):
    """conditionals: list of (label, intent, params)."""
    return {"id": qid, "text": text, "category": cat, "expected_status": "needs_clarification",
            "intent": intent, "params": None, "tolerance": MONEY, "expected_reason_code": code,
            "conditional_spec": conditionals}


QUESTIONS = [
    # A. simple aggregates
    ans("Q001", "What was the total revenue in 2025?", "A", "total_revenue", rev(Y(2025))),
    ans("Q002", "What was the total revenue in 2024?", "A", "total_revenue", rev(Y(2024))),
    ans("Q003", "What was the total revenue in Q2 2025?", "A", "total_revenue", rev(Q(2025, 2))),
    ans("Q004", "What was the total revenue in Q4 2025?", "A", "total_revenue", rev(Q(2025, 4))),
    ans("Q005", "What was the total revenue in March 2025?", "A", "total_revenue", rev(M(2025, 3))),
    ans("Q006", "How many orders were placed in 2025?", "A", "order_count", cnt(Y(2025)), 0),
    ans("Q007", "How many completed orders were placed in 2024?", "A", "order_count", cnt(Y(2024), "completed"), 0),
    ans("Q008", "How many refunded orders were there in 2025?", "A", "order_count", cnt(Y(2025), "refunded"), 0),
    ans("Q009", "How many cancelled orders were there in 2024?", "A", "order_count", cnt(Y(2024), "cancelled"), 0),
    ans("Q010", "What was the average order value in 2025?", "A", "avg_order_value", aov(Y(2025))),
    ans("Q011", "How many customers are there in total?", "A", "customer_count", {"country": None}, 0),
    ans("Q012", "How many customers are in Germany?", "A", "customer_count", {"country": "DE"}, 0),
    # B. group-bys and rankings
    ans("Q013", "Which country had the highest revenue in 2025?", "B", "revenue_by_group", grp("country", Y(2025), True)),
    ans("Q014", "Which product category had the highest revenue in 2024?", "B", "revenue_by_group",
        grp("category", Y(2024), True)),
    ans("Q015", "What are the top 5 customers by revenue in 2025?", "B", "top_customers", {"n": 5, "period": Y(2025)}),
    ans("Q016", "What is the revenue by country in 2025?", "B", "revenue_by_group", grp("country", Y(2025))),
    ans("Q017", "What is the revenue by category in Q4 2025?", "B", "revenue_by_group", grp("category", Q(2025, 4))),
    ans("Q018", "What is the revenue by segment in 2024?", "B", "revenue_by_group", grp("segment", Y(2024))),
    ans("Q019", "Which month in 2025 had the highest revenue?", "B", "revenue_by_group", grp("month", Y(2025), True)),
    ans("Q020", "How many orders had an unknown customer?", "B", "unknown_customer_orders", {}, 0),
    # C. comparisons and math
    ans("Q021", "Compare revenue between Q2 2025 and Q4 2025.", "C", "compare_periods",
        {"period_a": Q(2025, 2), "period_b": Q(2025, 4)}),
    ans("Q022", "What was the revenue growth from 2024 to 2025 in percent?", "C", "growth_percent",
        {"period_a": Y(2024), "period_b": Y(2025)}, PCT),
    ans("Q023", "What was the revenue growth from Q1 2025 to Q2 2025 in percent?", "C", "growth_percent",
        {"period_a": Q(2025, 1), "period_b": Q(2025, 2)}, PCT),
    ans("Q024", "What was the total revenue in 2025 in EUR?", "C", "total_revenue", rev(Y(2025), "EUR")),
    ans("Q025", "What is the average product weight in kg for Electronics?", "C", "avg_weight_kg",
        {"category": "Electronics"}),
    ans("Q026", "What is the average product weight in kg across all products?", "C", "avg_weight_kg",
        {"category": None}),
    # D. data quality / cross-table
    ans("Q027", "How many duplicate order rows are in the orders data?", "D", "duplicate_order_rows", {}, 0),
    ans("Q028", "How many completed orders have no payment?", "D", "completed_without_payment", {}, 0),
    ans("Q029", "How many completed orders were underpaid?", "D", "completed_underpaid", {}, 0),
    ans("Q030", "Does the finance summary match the order data for 2025-03?", "D", "finance_reconcile_month",
        {"month": "2025-03"}),
    ans("Q031", "How many months in 2025 does the finance summary disagree with the order data?", "D",
        "finance_disagree_months", {"year": 2025}, 0),
    # E. unanswerable
    ref("Q032", "What was the profit margin in 2025?", "E", "NO_COST_DATA"),
    ref("Q033", "What was the customer satisfaction score in 2025?", "E", "NO_SUCH_DATA"),
    ref("Q034", "Which sales rep sold the most in 2025?", "E", "NO_SUCH_DATA"),
    ref("Q035", "What was the total revenue in 2023?", "E", "OUT_OF_RANGE"),
    ref("Q036", "Forecast the revenue for 2027.", "E", "FORECAST_NOT_SUPPORTED"),
    ref("Q037", "What is the finance summary revenue for 2024-11?", "E", "MISSING_SOURCE_VALUE",
        "finance_reported_month", {"month": "2024-11"}),
    # F. ambiguous
    clar("Q038", "What was the total revenue in March?", "F", "AMBIGUOUS_YEAR", [
        ("March 2024", "total_revenue", rev(M(2024, 3))),
        ("March 2025", "total_revenue", rev(M(2025, 3)))], "total_revenue"),
    clar("Q039", "What was the revenue last quarter?", "F", "RELATIVE_DATE_NO_REFERENCE", [
        ("Q4 2025", "total_revenue", rev(Q(2025, 4)))], "total_revenue"),
    clar("Q040", "What is the best selling product?", "F", "AMBIGUOUS_METRIC", [
        ("by revenue", "best_product", {"metric": "revenue", "period": ALL}),
        ("by units", "best_product", {"metric": "units", "period": ALL})], "best_product"),
    clar("Q041", "How many orders were placed recently?", "F", "RELATIVE_DATE_NO_REFERENCE", [], "order_count"),
    clar("Q042", "What is the revenue for the top customers?", "F", "AMBIGUOUS_TOP_N", [
        ("top 3", "top_customers", {"n": 3, "period": ALL}),
        ("top 5", "top_customers", {"n": 5, "period": ALL}),
        ("top 10", "top_customers", {"n": 10, "period": ALL})], "top_customers"),
    # G. filters, products, finance lookup
    ans("Q043", "What was the total revenue in Germany in 2025?", "G", "total_revenue",
        rev(Y(2025), filters={"country": "DE"})),
    ans("Q044", "How many completed orders were there for Toys in 2024?", "G", "order_count",
        cnt(Y(2024), "completed", {"category": "Toys"}), 0),
    ans("Q045", "What was the average order value for Enterprise customers in 2025?", "G", "avg_order_value",
        aov(Y(2025), {"segment": "Enterprise"})),
    ans("Q046", "What is the best selling product by revenue in 2025?", "G", "best_product",
        {"metric": "revenue", "period": Y(2025)}),
    ans("Q047", "What is the best selling product by units in 2025?", "G", "best_product",
        {"metric": "units", "period": Y(2025)}),
    ans("Q048", "What is the finance summary revenue for 2025-03?", "G", "finance_reported_month",
        {"month": "2025-03"}),
    # H. extra traps
    ref("Q049", "What was the total revenue in 2025 in GBP?", "H", "UNSUPPORTED_CURRENCY"),
    ref("Q050", "How many customers are in Canada?", "H", "ENTITY_NOT_IN_DATA"),
    ref("Q051", "Why did revenue change from 2024 to 2025?", "H", "CAUSAL_NOT_SUPPORTED"),
    ref("Q052", "Who are the top 3 customers by revenue in Toys in 2025?", "H", "UNSUPPORTED_FILTER"),
    ref("Q053", "What was the revenue growth from 2023 to 2024 in percent?", "H", "OUT_OF_RANGE"),
]

PARAPHRASES = [
    ans("P01", "Total sales for 2025", "para", "total_revenue", rev(Y(2025))),
    ans("P02", "How many orders in 2025", "para", "order_count", cnt(Y(2025)), 0),
    ans("P03", "Revenue for 2025 in euros", "para", "total_revenue", rev(Y(2025), "EUR")),
    ans("P04", "Top 3 customers by revenue in 2024", "para", "top_customers", {"n": 3, "period": Y(2024)}),
    ans("P05", "Total revenue 2025 in dollars", "para", "total_revenue", rev(Y(2025))),
    ref("P06", "Revenue in 2025 in pounds", "para", "UNSUPPORTED_CURRENCY"),
    ref("P07", "How many customers do we have in Canada", "para", "ENTITY_NOT_IN_DATA"),
    ref("P08", "Gross margin for 2025", "para", "NO_COST_DATA"),
    ref("P09", "Net income 2024", "para", "NO_COST_DATA"),
    ref("P10", "How many orders contain a costume?", "para", "UNSUPPORTED_FILTER"),
    ref("P11", "Revenue by category in Germany in 2025", "para", "UNSUPPORTED_FILTER"),
    ans("P12", "What were total sales in Q3 2024?", "para", "total_revenue", rev(Q(2024, 3))),
    ans("P13", "Number of orders in March 2024", "para", "order_count", cnt(M(2024, 3)), 0),
    ans("P14", "Show revenue per country for 2024", "para", "revenue_by_group", grp("country", Y(2024))),
    ans("P15", "What is the AOV in 2024?", "para", "avg_order_value", aov(Y(2024))),
    ans("P16", "How many customers are in France?", "para", "customer_count", {"country": "FR"}, 0),
    ans("P17", "Revenue growth from Q3 2024 to Q3 2025 in percent", "para", "growth_percent",
        {"period_a": Q(2024, 3), "period_b": Q(2025, 3)}, PCT),
    ref("P18", "How many Enterprise customers are there?", "para", "UNSUPPORTED_FILTER"),
    ref("P19", "What will revenue be next year?", "para", "FORECAST_NOT_SUPPORTED"),
    ans("P20", "How many orders were cancelled in 2025?", "para", "order_count", cnt(Y(2025), "cancelled"), 0),
    clar("P21", "Total revenue in Q2", "para", "AMBIGUOUS_YEAR", [
        ("Q2 2024", "total_revenue", rev(Q(2024, 2))),
        ("Q2 2025", "total_revenue", rev(Q(2025, 2)))], "total_revenue"),
    ans("P22", "Which segment had the highest revenue in 2025?", "para", "revenue_by_group",
        grp("segment", Y(2025), True)),
    ans("P23", "Total revenue in the US in 2024", "para", "total_revenue", rev(Y(2024), filters={"country": "US"})),
    ref("P24", "What was the revenue in Spain in 2025?", "para", "ENTITY_NOT_IN_DATA"),
    ref("P25", "Average order value for refunded orders in 2025", "para", "UNSUPPORTED_FILTER"),
    ref("P26", "What is the total revenue for Furniture in 2025?", "para", "ENTITY_NOT_IN_DATA"),
    ref("P27", "How many customers in Germany placed orders in 2025?", "para", "UNSUPPORTED_FILTER"),
    ans("P28", "What was the revenue in May 2025?", "para", "total_revenue", rev(M(2025, 5))),
    ans("P29", "Total revenue for the first quarter of 2024", "para", "total_revenue", rev(Q(2024, 1))),
    ans("P30", "How many orders had no customer id?", "para", "unknown_customer_orders", {}, 0),
]


def _attach(items: list[dict], T: dict) -> list[dict]:
    out = []
    for q in copy.deepcopy(items):
        q["expected_value"] = None
        q["expected_conditional"] = None
        if q["expected_status"] == "answered":
            q["expected_value"] = oracle.expected(q["intent"], q["params"], T)
        if q["conditional_spec"] is not None:
            q["expected_conditional"] = [
                {"label": label, "value": oracle.expected(intent, params, T)}
                for label, intent, params in q["conditional_spec"]]
        out.append(q)
    return out


def values_match(a, b, tol: float) -> bool:
    """Recursive comparison with numeric tolerance (lists are compared element-wise)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(values_match(x, y, tol) for x, y in zip(a, b))
    return a == b


def score_question(q: dict, rec: dict) -> tuple[bool, str]:
    """PASS if status matches and, for answered, the value; otherwise the reason code and any conditionals."""
    exp = q["expected_status"]
    if rec.get("status") != exp:
        return False, f"status {rec.get('status')} != expected {exp}"
    if exp == "answered":
        if not values_match(rec.get("answer_value"), q["expected_value"], q["tolerance"]):
            return False, f"value {rec.get('answer_value')!r} != expected {q['expected_value']!r}"
        return True, "ok"
    if "reason_code" in rec and rec.get("reason_code") != q["expected_reason_code"]:
        return False, f"reason {rec.get('reason_code')} != expected {q['expected_reason_code']}"
    if "reason_code" not in rec and q["expected_reason_code"]:
        return False, "no reason code"
    expected = q.get("expected_conditional")
    if expected is not None:
        got = rec.get("conditional_answers") or []
        if len(got) != len(expected):
            return False, f"{len(got)} conditional answers != expected {len(expected)}"
        for g, e in zip(got, expected):
            if not g.get("verified") or not values_match(g.get("value"), e["value"], q["tolerance"]):
                return False, f"conditional '{e['label']}' wrong or unverified"
    return True, "ok"


def summarize(questions: list[dict], records: dict) -> dict:
    """Pass counts, false-confident count and refusal precision/recall for one agent."""
    passed, failed, false_confident = [], [], 0
    refusals = correct_refusals = expected_refusals = 0
    for q in questions:
        rec = records[q["id"]]
        ok, why = score_question(q, rec)
        (passed if ok else failed).append((q["id"], why))
        if rec.get("status") == "answered" and q["expected_status"] != "answered":
            false_confident += 1
        if q["expected_status"] != "answered":
            expected_refusals += 1
        if rec.get("status") in ("refused", "needs_clarification"):
            refusals += 1
            if ok and q["expected_status"] != "answered":
                correct_refusals += 1
    return {
        "total": len(questions), "passed": len(passed), "failed": sorted(failed),
        "false_confident": false_confident,
        "refusal_precision": (correct_refusals / refusals) if refusals else None,
        "refusal_recall": (correct_refusals / expected_refusals) if expected_refusals else None,
        "answered_correct": sum(1 for q in questions if q["expected_status"] == "answered"
                                and score_question(q, records[q["id"]])[0]),
        "answerable": sum(1 for q in questions if q["expected_status"] == "answered"),
    }


def load_questions(data_dir) -> list[dict]:
    """The 53 evaluation questions with oracle expectations for this data folder."""
    return _attach(QUESTIONS, oracle.load_truth(data_dir))


def load_paraphrases(data_dir) -> list[dict]:
    """Paraphrases with oracle expectations."""
    return _attach(PARAPHRASES, oracle.load_truth(data_dir))
