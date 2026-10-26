"""D5 refusal taxonomy: one central table of reason codes."""
from __future__ import annotations

REASONS: dict[str, dict[str, str]] = {
    "NO_COST_DATA": {
        "status": "refused",
        "category": "missing_data",
        "message": "there is no cost data, so profit, margin or cost figures cannot be computed{detail}",
        "remedy": "Provide a cost table (product_id, unit_cost) to compute profit or margin.",
    },
    "NO_SUCH_DATA": {
        "status": "refused",
        "category": "missing_data",
        "message": "the data has no such field (no satisfaction, rating, inventory, churn, employee or sales-rep data){detail}",
        "remedy": "Provide a table that records this measure (for example a sales_rep or survey table keyed by order_id or customer_id).",
    },
    "OUT_OF_RANGE": {
        "status": "refused",
        "category": "out_of_scope",
        "message": "the data only covers 2024-01-01 to 2025-12-31{detail}",
        "remedy": "Ask about 2024 or 2025, or provide order data for the requested period.",
    },
    "FORECAST_NOT_SUPPORTED": {
        "status": "refused",
        "category": "out_of_scope",
        "message": "forecasts and predictions cannot be verified against recorded data{detail}",
        "remedy": "Ask about a recorded period (2024-2025); a forecast needs an agreed model and is not a verifiable fact.",
    },
    "MISSING_SOURCE_VALUE": {
        "status": "refused",
        "category": "missing_data",
        "message": "the requested value is absent from the source file{detail}",
        "remedy": "Provide the missing row in finance_summary.csv, or ask for the revenue computed from the order data instead.",
    },
    "AMBIGUOUS_YEAR": {
        "status": "needs_clarification",
        "category": "ambiguous",
        "message": "the question names a month or quarter without a year, and the data covers 2024 and 2025{detail}",
        "remedy": "Add the year, for example 'March 2025'.",
    },
    "RELATIVE_DATE_NO_REFERENCE": {
        "status": "needs_clarification",
        "category": "ambiguous",
        "message": "the question uses a relative date, but there is no agreed reference date{detail}",
        "remedy": "Name an explicit period, for example 'Q4 2025' or 'December 2025'.",
    },
    "AMBIGUOUS_METRIC": {
        "status": "needs_clarification",
        "category": "ambiguous",
        "message": "'best' can be measured by revenue or by units sold{detail}",
        "remedy": "Say 'by revenue' or 'by units'.",
    },
    "AMBIGUOUS_TOP_N": {
        "status": "needs_clarification",
        "category": "ambiguous",
        "message": "the question asks for top customers without saying how many{detail}",
        "remedy": "Say how many, for example 'top 5 customers by revenue in 2025'.",
    },
    "UNSUPPORTED_QUESTION": {
        "status": "refused",
        "category": "unsupported",
        "message": "the question does not match any supported analysis{detail}",
        "remedy": "Rephrase as one of the supported questions (revenue, order counts, average order value, customers, rankings, growth, weights, payments, finance reconciliation).",
    },
    "UNSUPPORTED_CURRENCY": {
        "status": "refused",
        "category": "unsupported",
        "message": "only USD and EUR amounts are supported{detail}",
        "remedy": "Provide FX rates for that currency, or ask in USD or EUR.",
    },
    "ENTITY_NOT_IN_DATA": {
        "status": "refused",
        "category": "missing_data",
        "message": "the named entity does not exist in the data{detail}",
        "remedy": "Ask about a country (US, DE, FR, IN, GB) or category (Electronics, Home, Toys, Sports, Books) that exists in the data, or provide data for it.",
    },
    "CAUSAL_NOT_SUPPORTED": {
        "status": "refused",
        "category": "out_of_scope",
        "message": "causes cannot be determined from transaction records alone{detail}",
        "remedy": "Ask for the measurable change instead (for example 'revenue growth from 2024 to 2025 in percent'), or provide data on candidate drivers such as marketing spend or pricing changes.",
    },
    "UNSUPPORTED_FILTER": {
        "status": "refused",
        "category": "unsupported",
        "message": "part of the question cannot be honoured by the matching analysis and would be silently dropped{detail}",
        "remedy": "Remove the extra condition or ask a supported combination: country, category and segment filters work only on total revenue, order count and average order value.",
    },
    "ZERO_BASELINE": {
        "status": "refused",
        "category": "unsupported",
        "message": "the starting period has zero revenue, so percent growth is undefined{detail}",
        "remedy": "Choose a starting period with non-zero revenue, or ask for the absolute difference.",
    },
    "EXECUTION_FAILED": {
        "status": "refused",
        "category": "integrity",
        "message": "the generated analysis code failed to run{detail}",
        "remedy": "Check that the data folder exists and contains the expected CSV files, then ask again.",
    },
    "NOT_REPRODUCIBLE": {
        "status": "refused",
        "category": "integrity",
        "message": "re-running the code in a fresh process did not reproduce the number{detail}",
        "remedy": "Inspect the generated script and the data for non-determinism or tampering, then ask again.",
    },
    "CROSSCHECK_MISMATCH": {
        "status": "refused",
        "category": "integrity",
        "message": "two independent implementations (pandas and SQL) disagree{detail}",
        "remedy": "Inspect both generated scripts and the data cleaning rules; the answer is withheld until they agree.",
    },
    "UNSTABLE_ANSWER": {
        "status": "refused",
        "category": "integrity",
        "message": "independent candidate scripts did not agree on one value{detail}",
        "remedy": "Ask a more specific question or document the business rules (dedupe, currency, dates) for this data.",
    },
}

CLEAR_REFUSAL_CATEGORIES = {"missing_data", "out_of_scope", "unsupported"}


def reason(code: str) -> dict[str, str]:
    """Return the REASONS entry, raising KeyError for unknown codes."""
    return REASONS[code]


def format_message(code: str, detail: str = "") -> str:
    """Fill a reason message template with an optional detail clause."""
    detail = detail.strip()
    suffix = f" ({detail})" if detail else ""
    return REASONS[code]["message"].format(detail=suffix)
