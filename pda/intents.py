"""Deterministic question parser: text -> intent, refusal or clarification (section 8.0)."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from pda import config
from pda.reasons import format_message

INTENT_NAMES = [
    "total_revenue", "order_count", "avg_order_value", "customer_count", "revenue_by_group", "top_customers",
    "compare_periods", "growth_percent", "avg_weight_kg", "duplicate_order_rows", "completed_without_payment",
    "completed_underpaid", "finance_reconcile_month", "finance_reported_month", "finance_disagree_months",
    "unknown_customer_orders", "best_product",
]
NO_PERIOD_INTENTS = {"customer_count", "avg_weight_kg", "duplicate_order_rows", "completed_without_payment",
                     "completed_underpaid", "unknown_customer_orders"}
FINANCE_INTENTS = {"finance_reconcile_month", "finance_reported_month", "finance_disagree_months"}
FILTER_INTENTS = {"total_revenue", "order_count", "avg_order_value"}
COMPLETED_ONLY = {"total_revenue", "avg_order_value", "revenue_by_group", "top_customers", "compare_periods",
                  "growth_percent", "best_product", "completed_without_payment", "completed_underpaid"}
SINGLE_PERIOD = {"total_revenue", "order_count", "avg_order_value", "revenue_by_group", "top_customers",
                 "best_product"}

MONTH_NAMES = {"january": 1, "february": 2, "march": 3, "april": 4, "june": 6, "july": 7, "august": 8,
               "september": 9, "october": 10, "november": 11, "december": 12, "may": 5,
               "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
               "oct": 10, "nov": 11, "dec": 12}
ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10}

COUNTRY_WORDS = [
    ("united states", "US"), ("united kingdom", "GB"), ("great britain", "GB"), ("germany", "DE"),
    ("france", "FR"), ("india", "IN"), ("usa", "US"), ("us", "US"), ("america", "US"), ("uk", "GB"),
    ("britain", "GB"),
]
CATEGORY_WORDS = {"electronics": "Electronics", "home": "Home", "toys": "Toys", "toy": "Toys",
                  "sports": "Sports", "books": "Books"}
SEGMENT_WORDS = {"consumer": "Consumer", "consumers": "Consumer", "smb": "SMB", "enterprise": "Enterprise"}
STATUS_WORDS = {"completed": "completed", "refunded": "refunded", "cancelled": "cancelled",
                "canceled": "cancelled"}

COST_WORDS = ["profit", "profits", "margin", "margins", "cost", "costs", "cogs", "expense", "expenses",
              "net income", "ebitda", "earnings"]
NO_DATA_WORDS = ["satisfaction", "nps", "rating", "ratings", "review", "reviews", "sentiment", "churn",
                 "inventory", "stock level", "employee", "employees", "sales rep", "salesperson", "rep", "reps"]
FORECAST_WORDS = ["forecast", "predict", "projection", "next year", "will be"]
CAUSAL_WORDS = ["why", "cause", "caused", "reason for", "due to", "because", "driver", "drivers"]
UNSUPPORTED_CCY = ["gbp", "pound", "pounds", "sterling", "inr", "rupee", "rupees", "jpy", "yen", "cad", "aud",
                   "chf", "cny", "yuan", "canadian dollar", "canadian dollars", "australian dollar",
                   "australian dollars"]
ABSENT_COUNTRIES = ["canada", "mexico", "brazil", "china", "japan", "australia", "spain", "italy",
                    "netherlands", "russia", "turkey", "poland", "sweden", "norway", "denmark", "ireland",
                    "portugal", "switzerland", "austria", "belgium", "argentina", "chile", "egypt", "nigeria",
                    "kenya", "south africa", "singapore", "korea", "indonesia", "thailand", "vietnam",
                    "new zealand"]
ABSENT_CATEGORIES = ["furniture", "clothing", "grocery", "groceries", "beauty", "software", "jewelry",
                     "jewellery", "apparel", "automotive", "garden", "pet supplies"]
RELATIVE_WORDS = ["last quarter", "last month", "last year", "recently", "this year", "current", "yesterday",
                  "today", "lately"]


@dataclass
class ParseResult:
    status: str  # "answered" (parseable), "refused" or "needs_clarification"
    intent: str | None = None
    params: dict | None = None
    reason_code: str | None = None
    message: str | None = None
    options: list | None = None
    assumptions: list | None = None
    entities: dict = field(default_factory=dict)


def normalize(text: str) -> str:
    """Lowercase, replace punctuation by spaces, keep hyphens between digits (YYYY-MM)."""
    t = (text or "").lower()
    t = re.sub(r"[^a-z0-9\-%\s]", " ", t)
    t = re.sub(r"(?<!\d)-|-(?!\d)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def has_word(t: str, word: str) -> bool:
    """Word-boundary match (never a raw substring)."""
    return re.search(rf"\b{re.escape(word)}\b", t) is not None


def find_any(t: str, words: list[str]) -> str | None:
    for w in words:
        if has_word(t, w):
            return w
    return None


def _refuse(code: str, detail: str = "", **kw) -> ParseResult:
    return ParseResult(status="refused", reason_code=code, message=format_message(code, detail), **kw)


def _clarify(code: str, detail: str, options: list, **kw) -> ParseResult:
    return ParseResult(status="needs_clarification", reason_code=code, message=format_message(code, detail),
                       options=options, **kw)


# ---------- entity extraction ----------

def extract_periods(t: str) -> list[dict]:
    """All periods in order of appearance; a missing year is None."""
    tokens = []
    for m in re.finditer(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", t):
        tokens.append((m.start(), m.end(), "ym", (int(m.group(1)), int(m.group(2)))))
    taken = [(s, e) for s, e, _, _ in tokens]

    def free(s, e):
        return not any(s < te and e > ts for ts, te in taken)

    for m in re.finditer(r"\bq([1-4])\b|\b(first|second|third|fourth|1st|2nd|3rd|4th) quarter\b", t):
        q = int(m.group(1)) if m.group(1) else ORDINALS[m.group(2)]
        tokens.append((m.start(), m.end(), "quarter", q))
        taken.append((m.start(), m.end()))
    for m in re.finditer(r"\b(" + "|".join(sorted(MONTH_NAMES, key=len, reverse=True)) + r")\b", t):
        if not free(m.start(), m.end()):
            continue
        if m.group(1) == "may" and not (re.search(r"\b(in|of|for|during)\s+may\b", t)
                                        or re.search(r"\bmay\s+(19|20|21)\d{2}\b", t)):
            continue
        tokens.append((m.start(), m.end(), "month", MONTH_NAMES[m.group(1)]))
        taken.append((m.start(), m.end()))
    for m in re.finditer(r"\b(?:19|20|21)\d{2}\b", t):
        if free(m.start(), m.end()):
            tokens.append((m.start(), m.end(), "year", int(m.group(0))))
    tokens.sort(key=lambda x: x[0])

    consumed: set[int] = set()
    periods = []
    for i, (s, e, kind, val) in enumerate(tokens):
        if kind in ("quarter", "month"):
            year = None
            if i + 1 < len(tokens) and tokens[i + 1][2] == "year" and (i + 1) not in consumed:
                gap = t[e:tokens[i + 1][0]].strip()
                if gap in ("", "of"):
                    year = tokens[i + 1][3]
                    consumed.add(i + 1)
            if year is None and i > 0 and tokens[i - 1][2] == "year" and (i - 1) not in consumed:
                if t[tokens[i - 1][1]:s].strip() == "":
                    year = tokens[i - 1][3]
                    consumed.add(i - 1)
                    # the year was already emitted as a year period: remove it
                    periods = [p for p in periods if not (p.get("_idx") == i - 1)]
            if kind == "quarter":
                periods.append({"kind": "quarter", "year": year, "q": val, "_idx": i})
            else:
                periods.append({"kind": "month", "year": year, "month": val, "_idx": i})
        elif kind == "ym":
            periods.append({"kind": "month", "year": val[0], "month": val[1], "_idx": i})
        elif i not in consumed:
            periods.append({"kind": "year", "year": val, "_idx": i})
    for p in periods:
        p.pop("_idx", None)
    return periods


US_PRONOUN_BEFORE = re.compile(r"(show|tell|give|let|help|send|get|bring|email|provide|remind|teach)")
US_COUNTRY_AFTER = re.compile(r"(customers?|clients?|orders?|revenue|sales|market|based|shop|store|region)")


def _us_is_country(t: str) -> bool:
    """'us' is the country unless it is the pronoun ('show us ...'); 'US revenue' is always the country."""
    for m in re.finditer(r"\bus\b", t):
        before, after = t[:m.start()].split()[-1:], t[m.end():].split()[:1]
        if after and US_COUNTRY_AFTER.fullmatch(after[0]):
            return True
        if before and US_PRONOUN_BEFORE.fullmatch(before[0]):
            continue
        return True
    return False


def _find_countries(t: str) -> list[str]:
    t2 = re.sub(r"\bus dollars?\b", " ", t)
    found = []
    for word, code in COUNTRY_WORDS:
        if word == "us" and not _us_is_country(t2):
            continue
        if has_word(t2, word) and code not in found:
            found.append(code)
    return sorted(found)


# Conditions no rule-based analysis can honour. Ignoring them would silently answer a different question,
# so the rules refuse (UNSUPPORTED_QUESTION) and, in hybrid mode, hand the question to the local AI.
UNMODELLED = re.compile(
    r"\b(excluding|exclude|excludes|except|other than|not in|apart from|aside from|besides|"
    r"per (customer|client|order|product|day|week|unit)|share of|proportion|ratio|half|h1|h2|"
    r"over|above|under|below|more than|less than|at least|at most|greater than|fewer than|"
    r"paid (by|with|via|using)|credit card|debit card|bank transfer|paypal)\b")
GROWTH_WORDS = re.compile(r"\b(growth|grew|grow|growing|change)\b")


def unmodelled_condition(raw: str, t: str) -> str | None:
    """The first condition in the question that the rule-based analyses cannot apply, or None."""
    m = UNMODELLED.search(t)
    if m:
        return m.group(0)
    if re.search(r"\b(percent|percentage)\b|%", t) and not GROWTH_WORDS.search(t):
        return "a percentage or share"
    if re.search(r"[$€]\s?\d", raw or ""):
        return "an amount threshold"
    return None


def _find_map(t: str, mapping: dict) -> list[str]:
    return sorted({v for k, v in mapping.items() if has_word(t, k)})


def _find_currencies(t: str) -> list[str]:
    out = set()
    if re.search(r"\b(eur|euro|euros)\b", t):
        out.add("EUR")
    if re.search(r"\b(usd|dollar|dollars|us dollars?)\b", t):
        out.add("USD")
    return sorted(out)


def _top_n(t: str) -> int | None:
    m = re.search(r"\b(?:top|best|biggest|largest)\s+(\d+)\b", t)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(?:top|best|biggest|largest)\s+(" + "|".join(NUMBER_WORDS) + r")\b", t)
    return NUMBER_WORDS[m.group(1)] if m else None


def _group(t: str) -> str | None:
    m = re.search(r"\b(?:by|per)\s+(country|category|segment|month|product)\b", t)
    if not m:
        m = re.search(r"\bwhich\s+(?:product\s+)?(country|category|segment|month|product)\b", t)
    return m.group(1) if m else None


# ---------- intent scoring ----------

def _score_intents(t: str, n_periods: int) -> dict[str, int]:
    s = {name: 0 for name in INTENT_NAMES}
    finance = has_word(t, "finance") or has_word(t, "finance summary")
    verdict = re.search(r"\b(match|matches|agree|agrees|disagree|disagrees|differ|differs|reconcile|"
                        r"reconciles|discrepancy|discrepancies)\b", t)
    if finance:
        if re.search(r"\b(how many|which) months\b", t) and verdict:
            s["finance_disagree_months"] = 20
        elif verdict:
            s["finance_reconcile_month"] = 20
        else:
            s["finance_reported_month"] = 20
    if re.search(r"\b(unknown|missing|no) customers?\b|\bwithout (a )?customer\b", t):
        s["unknown_customer_orders"] = 12
    if re.search(r"\b(no payment|without payment|unpaid|not paid|missing payment)\b", t):
        s["completed_without_payment"] = 12
    if re.search(r"\b(underpaid|under paid|partially paid)\b", t):
        s["completed_underpaid"] = 12
    if has_word(t, "duplicate") or has_word(t, "duplicates"):
        s["duplicate_order_rows"] = 12
    if re.search(r"\b(compare|compared|comparison|versus|vs|difference between)\b", t):
        s["compare_periods"] = 9
    if re.search(r"\b(growth|grew|grow|growing|percent change|percentage change)\b", t):
        s["growth_percent"] = 10
    if has_word(t, "weight") or has_word(t, "weights"):
        s["avg_weight_kg"] = 12
    if re.search(r"\b(how many|number of|count of|total) customers\b|\bcustomer count\b|\bcustomers are there\b", t):
        s["customer_count"] = 7
    if re.search(r"\b(top|best|biggest|largest)\b(?:\s+\w+){0,2}\s+customers?\b", t):
        s["top_customers"] = 10
    if re.search(r"\b(average|avg|mean) order value\b|\baov\b", t):
        s["avg_order_value"] = 10
    if re.search(r"\bhow many\b.*\borders?\b|\b(number|count) of orders?\b", t):
        s["order_count"] = 6
    if re.search(r"\b(revenue|sales|turnover)\b", t):
        s["total_revenue"] = 4
        if has_word(t, "total"):
            s["total_revenue"] = 5
        if _group(t):
            s["revenue_by_group"] = 9
    return s


def _best_intent(scores: dict[str, int]) -> str | None:
    best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return best[0] if best[1] >= 4 else None


# ---------- parameter building ----------

def _drop(entity: str, intent: str, alternatives: str) -> ParseResult:
    detail = f"{entity} cannot be applied by '{intent}' and would be silently ignored; {alternatives}"
    return _refuse("UNSUPPORTED_FILTER", detail)


def _build(intent: str, ent: dict, t: str) -> ParseResult:
    """Entity-consumption check (D6) and parameter building."""
    periods = ent["periods"]
    filters = {}
    countries, categories, segments = ent["countries"], ent["categories"], ent["segments"]
    statuses, currencies = ent["statuses"], ent["currencies"]
    nondefault_ccy = [c for c in currencies if c != "USD"]
    alt = "country, category and segment filters work only on total revenue, order count and average order value"

    if ent["contents"]:
        return _drop(f"the order-contents condition '{ent['contents']}'", intent, "line-item contents are not queryable")
    if len(countries) > 1 or len(categories) > 1 or len(segments) > 1 or len(statuses) > 1:
        return _drop("multiple values of the same filter", intent, "ask about one value at a time")
    if len(set(currencies)) > 1:
        return _drop("two currencies", intent, "ask in USD or in EUR")

    if intent == "customer_count":
        if categories or segments:
            return _drop("the " + ("category" if categories else "segment") + " filter", intent,
                         "only a country filter is supported on customer counts")
    elif intent == "avg_weight_kg":
        if countries or segments:
            return _drop("the " + ("country" if countries else "segment") + " filter", intent,
                         "only a category filter is supported on average weight")
    elif intent in FILTER_INTENTS:
        pass
    else:
        for name, vals in (("country", countries), ("category", categories), ("segment", segments)):
            if vals:
                return _drop(f"the {name} filter '{vals[0]}'", intent, alt)

    if statuses and intent != "order_count":
        if not (statuses[0] == "completed" and intent in COMPLETED_ONLY):
            return _drop(f"the status '{statuses[0]}'", intent, "status filters work only on order counts")
    if nondefault_ccy and intent != "total_revenue":
        return _drop(f"the currency {nondefault_ccy[0]}", intent, "EUR is supported only on total revenue")
    if ent["n"] is not None and intent != "top_customers":
        return _drop(f"'top {ent['n']}'", intent, "a top-N list is supported only for customers")
    if ent["group"] and intent != "revenue_by_group":
        return _drop(f"the grouping by {ent['group']}", intent, "grouping is supported only on revenue")

    assumptions: list[str] = []
    params: dict
    if intent in NO_PERIOD_INTENTS:
        if periods:
            return _drop("the time period", intent, "this question is about the whole dataset, not a period")
        if intent == "customer_count":
            params = {"country": countries[0] if countries else None}
        elif intent == "avg_weight_kg":
            params = {"category": categories[0] if categories else None}
        else:
            params = {}
        return ParseResult(status="answered", intent=intent, params=params, assumptions=assumptions)

    if intent in FINANCE_INTENTS:
        if intent == "finance_disagree_months":
            if len(periods) > 1 or (periods and periods[0]["kind"] != "year"):
                return _drop("the time period", intent, "ask for one calendar year, e.g. 'in 2025'")
            year = periods[0]["year"] if periods else None
            if year is None:
                assumptions.append(config.NO_PERIOD_ASSUMPTION)
            params = {"year": year}
        else:
            if len(periods) != 1 or periods[0]["kind"] != "month":
                return _refuse("UNSUPPORTED_QUESTION", "this finance question needs exactly one month such as 2025-03")
            p = periods[0]
            params = {"month": f"{p['year']}-{p['month']:02d}"}
        return ParseResult(status="answered", intent=intent, params=params, assumptions=assumptions)

    if intent in ("compare_periods", "growth_percent"):
        if len(periods) < 2:
            return _refuse("UNSUPPORTED_QUESTION", "this analysis needs two periods, e.g. 'from 2024 to 2025'")
        if len(periods) > 2:
            return _drop("a third period", intent, "compare exactly two periods")
        return ParseResult(status="answered", intent=intent, params={"period_a": periods[0], "period_b": periods[1]},
                           assumptions=assumptions)

    if len(periods) > 1:
        return _drop("the second period", intent, "ask one period at a time, or use compare_periods wording")
    period = periods[0] if periods else dict(config.ALL_PERIOD)
    if not periods:
        assumptions.append(config.NO_PERIOD_ASSUMPTION)
    if intent == "total_revenue":
        filters = {k: v[0] for k, v in (("country", countries), ("category", categories), ("segment", segments)) if v}
        params = {"period": period, "currency": nondefault_ccy[0] if nondefault_ccy else "USD", "filters": filters}
    elif intent == "order_count":
        filters = {k: v[0] for k, v in (("country", countries), ("category", categories), ("segment", segments)) if v}
        params = {"period": period, "status": statuses[0] if statuses else None, "filters": filters}
    elif intent == "avg_order_value":
        filters = {k: v[0] for k, v in (("country", countries), ("category", categories), ("segment", segments)) if v}
        params = {"period": period, "filters": filters}
    elif intent == "revenue_by_group":
        top1 = bool(re.search(r"\bwhich\b|\b(highest|most|top|best|largest|biggest)\b", t))
        if re.search(r"\b(by|per)\s+(country|category|segment|month|product)\b", t) and not re.search(r"\bwhich\b", t):
            top1 = False
        params = {"group": ent["group"], "period": period, "top1": top1}
    elif intent == "top_customers":
        params = {"n": ent["n"], "period": period}
    else:
        params = {"period": period}
    return ParseResult(status="answered", intent=intent, params=params, assumptions=assumptions)


def _entities(t: str) -> dict:
    contents = re.search(r"\b(?:contain|contains|containing|include|includes|including)\s+(?:a |an |the )?(\w+)", t)
    return {
        "periods": extract_periods(t),
        "countries": _find_countries(t),
        "categories": _find_map(t, CATEGORY_WORDS),
        "segments": _find_map(t, SEGMENT_WORDS),
        "statuses": _find_map(t, STATUS_WORDS),
        "currencies": _find_currencies(t),
        "n": _top_n(t),
        "group": _group(t),
        "contents": contents.group(1) if contents else None,
    }


def fill_year(params: dict | None, year: int) -> dict | None:
    """Copy of params with every missing period year set to year (used for AMBIGUOUS_YEAR conditionals)."""
    if params is None:
        return None
    out = copy.deepcopy(params)

    def fix(p):
        if isinstance(p, dict) and p.get("kind") in ("year", "quarter", "month") and p.get("year") is None:
            p["year"] = year

    for key in ("period", "period_a", "period_b"):
        fix(out.get(key))
    return out


def _soft_intent(t: str, ent: dict) -> tuple[str | None, dict | None]:
    """Best-effort intent and params for clarification results (used to build conditional answers)."""
    intent = _best_intent(_score_intents(t, len(ent["periods"])))
    if intent is None:
        return None, None
    res = _build(intent, ent, t)
    if res.status == "answered":
        return res.intent, res.params
    return intent, None


def check_text_guards(text: str) -> ParseResult | None:
    """Decision steps 1-5 (empty, out of scope, currency, year range, absent entities); None if all pass."""
    t = normalize(text if isinstance(text, str) else "")
    if not t or not re.search(r"[a-z]", t):
        return _refuse("UNSUPPORTED_QUESTION", "the text is empty or is not a question")

    w = find_any(t, COST_WORDS)
    if w:
        return _refuse("NO_COST_DATA", f"'{w}' needs cost data")
    w = find_any(t, NO_DATA_WORDS)
    if w:
        return _refuse("NO_SUCH_DATA", f"'{w}' is not recorded")
    w = find_any(t, FORECAST_WORDS)
    if w:
        return _refuse("FORECAST_NOT_SUPPORTED", f"'{w}' asks about the future")
    w = find_any(t, CAUSAL_WORDS)
    if w:
        return _refuse("CAUSAL_NOT_SUPPORTED", f"'{w}' asks for a cause")

    w = find_any(t, UNSUPPORTED_CCY)
    if w:
        return _refuse("UNSUPPORTED_CURRENCY", f"'{w}' is not USD or EUR")

    bad_years = sorted({y for y in re.findall(r"\b((?:19|20|21)\d{2})\b", t) if int(y) not in config.YEARS})
    if bad_years:
        return _refuse("OUT_OF_RANGE", "requested " + ", ".join(bad_years))

    w = find_any(t, ABSENT_COUNTRIES + ABSENT_CATEGORIES)
    if w:
        return _refuse("ENTITY_NOT_IN_DATA", f"'{w}' does not appear in the data")
    return None


def parse(text: str) -> ParseResult:
    """Parse a question following the decision order in section 8.0."""
    refusal = check_text_guards(text)
    if refusal is not None:
        return refusal
    t = normalize(text)
    cond = unmodelled_condition(text, t)
    if cond:
        return _refuse("UNSUPPORTED_QUESTION", f"the condition '{cond}' is not supported by the rule-based analyses")
    ent = _entities(t)
    soft_intent, soft_params = _soft_intent(t, ent)

    w = find_any(t, RELATIVE_WORDS)
    if w:
        params = copy.deepcopy(soft_params) if soft_params else None
        return _clarify("RELATIVE_DATE_NO_REFERENCE", f"'{w}' has no reference date",
                        ["name an explicit period such as Q4 2025"], intent=soft_intent,
                        params=dict(params or {}, relative_phrase=w) if params is not None else {"relative_phrase": w})

    missing = [p for p in ent["periods"] if p.get("year") is None]
    if missing:
        return _clarify("AMBIGUOUS_YEAR", "available years are " + ", ".join(map(str, config.YEARS)),
                        [str(y) for y in config.YEARS], intent=soft_intent, params=soft_params)

    best = re.search(r"\b(best selling|bestselling|best seller|top selling|best product|top product|"
                     r"top products|best products)\b", t)
    if best:
        by_rev = re.search(r"\bby (revenue|sales)\b", t)
        by_units = re.search(r"\bby (units|quantity|volume|units sold)\b", t)
        if not (by_rev or by_units):
            return _clarify("AMBIGUOUS_METRIC", "", ["by revenue", "by units"], intent="best_product",
                            params={"period": ent["periods"][0] if ent["periods"] else dict(config.ALL_PERIOD)})
        metric = "revenue" if by_rev else "units"
        sub = dict(ent)
        sub["n"] = None
        if (ent["countries"] or ent["categories"] or ent["segments"]):
            return _drop("the filter", "best_product", "best product supports only a period")
        return _build_best(metric, sub, t)

    if re.search(r"\b(top|best|biggest|largest)\b(?:\s+\w+){0,2}\s+customers?\b", t) and ent["n"] is None:
        return _clarify("AMBIGUOUS_TOP_N", "", ["top 3", "top 5", "top 10"], intent="top_customers",
                        params={"period": ent["periods"][0] if ent["periods"] else dict(config.ALL_PERIOD)})

    intent = _best_intent(_score_intents(t, len(ent["periods"])))
    if intent is None:
        return _refuse("UNSUPPORTED_QUESTION", "no supported analysis matches the wording")
    res = _build(intent, ent, t)
    res.entities = ent
    return res


def _build_best(metric: str, ent: dict, t: str) -> ParseResult:
    periods = ent["periods"]
    if len(periods) > 1:
        return _drop("the second period", "best_product", "ask one period at a time")
    assumptions = []
    period = periods[0] if periods else dict(config.ALL_PERIOD)
    if not periods:
        assumptions.append(config.NO_PERIOD_ASSUMPTION)
    if ent["statuses"] and ent["statuses"][0] != "completed":
        return _drop(f"the status '{ent['statuses'][0]}'", "best_product", "best product counts completed orders")
    return ParseResult(status="answered", intent="best_product", params={"metric": metric, "period": period},
                       assumptions=assumptions)


def _valid_period(p) -> dict | None:
    if not isinstance(p, dict):
        return None
    kind = p.get("kind")
    if kind == "all":
        return {"kind": "all"}
    year = p.get("year")
    if kind not in ("year", "quarter", "month") or year not in config.YEARS or isinstance(year, bool):
        return None
    if kind == "year":
        return {"kind": "year", "year": year}
    if kind == "quarter":
        return {"kind": "quarter", "year": year, "q": p["q"]} if p.get("q") in (1, 2, 3, 4) else None
    return {"kind": "month", "year": year, "month": p["month"]} if p.get("month") in range(1, 13) else None


def _valid_filters(f) -> dict | None:
    if f is None:
        return {}
    allowed = {"country": config.COUNTRIES, "category": config.CATEGORIES, "segment": config.SEGMENTS}
    if not isinstance(f, dict) or not set(f) <= set(allowed):
        return None
    out = {}
    for k, v in f.items():
        if v in (None, ""):
            continue
        if v not in allowed[k]:
            return None
        out[k] = v
    return out


def validate_params(intent: str, params) -> dict | None:
    """Schema-validate and normalize intent params (used for LLM output); None if invalid."""
    if intent not in INTENT_NAMES or not isinstance(params, dict):
        return None
    allowed = {
        "total_revenue": {"period", "currency", "filters"}, "order_count": {"period", "status", "filters"},
        "avg_order_value": {"period", "filters"}, "customer_count": {"country"},
        "revenue_by_group": {"group", "period", "top1"}, "top_customers": {"n", "period"},
        "compare_periods": {"period_a", "period_b"}, "growth_percent": {"period_a", "period_b"},
        "avg_weight_kg": {"category"}, "duplicate_order_rows": set(), "completed_without_payment": set(),
        "completed_underpaid": set(), "finance_reconcile_month": {"month"}, "finance_reported_month": {"month"},
        "finance_disagree_months": {"year"}, "unknown_customer_orders": set(),
        "best_product": {"metric", "period"},
    }[intent]
    if not set(params) <= allowed:
        return None
    out: dict = {}
    if "period" in allowed:
        out["period"] = _valid_period(params.get("period", {"kind": "all"}))
        if out["period"] is None:
            return None
    if "period_a" in allowed:
        for k in ("period_a", "period_b"):
            out[k] = _valid_period(params.get(k))
            if out[k] is None or out[k]["kind"] == "all":
                return None
    if "filters" in allowed:
        out["filters"] = _valid_filters(params.get("filters"))
        if out["filters"] is None:
            return None
    if intent == "total_revenue":
        out["currency"] = params.get("currency", "USD")
        if out["currency"] not in ("USD", "EUR"):
            return None
    if intent == "order_count":
        out["status"] = params.get("status")
        if out["status"] not in (None, "completed", "refunded", "cancelled"):
            return None
    if intent == "customer_count":
        out["country"] = params.get("country")
        if out["country"] not in [None] + config.COUNTRIES:
            return None
    if intent == "avg_weight_kg":
        out["category"] = params.get("category")
        if out["category"] not in [None] + config.CATEGORIES:
            return None
    if intent == "revenue_by_group":
        out["group"] = params.get("group")
        out["top1"] = bool(params.get("top1", False))
        if out["group"] not in ("country", "category", "segment", "month", "product"):
            return None
    if intent == "top_customers":
        n = params.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 100:
            return None
        out["n"] = n
    if intent in ("finance_reconcile_month", "finance_reported_month"):
        month = params.get("month")
        if month not in config.MONTHS:
            return None
        out["month"] = month
    if intent == "finance_disagree_months":
        out["year"] = params.get("year")
        if out["year"] not in [None] + config.YEARS:
            return None
    if intent == "best_product":
        out["metric"] = params.get("metric")
        if out["metric"] not in ("revenue", "units"):
            return None
    return out


def parse_with_proposal(text: str, intent: str, params) -> ParseResult:
    """Accept an externally proposed (intent, params) only if it passes guards 2-5, the schema and step 11."""
    refusal = check_text_guards(text)
    if refusal is not None:
        return refusal
    clean = validate_params(intent, params)
    if clean is None:
        return _refuse("UNSUPPORTED_QUESTION", "the proposed analysis did not match the intent schema")
    t = normalize(text)
    built = _build(intent, _entities(t), t)
    if built.status == "refused" and built.reason_code == "UNSUPPORTED_FILTER":
        return built
    assumptions = [config.NO_PERIOD_ASSUMPTION] if (
        "period" in clean and clean["period"] == {"kind": "all"} and intent not in NO_PERIOD_INTENTS) else []
    return ParseResult(status="answered", intent=intent, params=clean, assumptions=assumptions)
