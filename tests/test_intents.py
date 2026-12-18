import pytest

from pda.intents import parse
from pda.questions import PARAPHRASES, QUESTIONS

AGENT_TIME_CODES = {"MISSING_SOURCE_VALUE", "ZERO_BASELINE"}


def _check(q):
    res = parse(q["text"])
    exp = q["expected_status"]
    code = q["expected_reason_code"]
    if code in AGENT_TIME_CODES:
        assert res.status == "answered", (q["id"], res)
        assert res.intent == q["intent"], q["id"]
        return
    assert res.status == exp, (q["id"], q["text"], res)
    if exp != "answered":
        assert res.reason_code == code, (q["id"], q["text"], res.reason_code)
        assert res.message and res.message.isascii()
    if q.get("intent"):
        assert res.intent == q["intent"], (q["id"], res.intent)
    if exp == "answered":
        assert res.params == q["params"], (q["id"], res.params, q["params"])


@pytest.mark.parametrize("q", QUESTIONS, ids=[q["id"] for q in QUESTIONS])
def test_evaluation_questions(q):
    _check(q)


@pytest.mark.parametrize("q", PARAPHRASES, ids=[q["id"] for q in PARAPHRASES])
def test_paraphrases(q):
    _check(q)


def test_no_period_assumption():
    res = parse("How many orders were cancelled?")
    assert res.status == "answered" and res.params["period"] == {"kind": "all"}
    assert res.assumptions and "2024-01 to 2025-12" in res.assumptions[0]


def test_empty_and_garbage():
    for text in ["", "   ", "???", None, "12345", "hello there"]:
        res = parse(text)
        assert res.status == "refused" and res.reason_code == "UNSUPPORTED_QUESTION", text


def test_ambiguous_year_carries_intent():
    res = parse("What was the total revenue in March?")
    assert res.intent == "total_revenue" and res.options == ["2024", "2025"]
    assert res.params["period"]["year"] is None


# Regression: phrasings found in the audit that used to get a confident answer to a different question.
import pytest  # noqa: E402

from pda.intents import parse  # noqa: E402


@pytest.mark.parametrize("text", [
    "What was the total revenue in 2025 excluding Germany?",
    "What was the average revenue per customer in 2025?",
    "How many orders over $500 were placed in 2025?",
    "What percentage of revenue came from Germany in 2025?",
    "What was the total revenue in 2025 from orders paid by credit card?",
    "What was the revenue in the first half of 2025?",
    "How many orders above 1000 were placed in 2025?",
])
def test_unmodelled_conditions_are_refused_not_ignored(text):
    r = parse(text)
    assert r.status == "refused" and r.reason_code == "UNSUPPORTED_QUESTION", (text, r)


@pytest.mark.parametrize("text,country", [
    ("Show us the total revenue in 2025", None),
    ("Tell us how many orders were placed in 2025", None),
    ("What was US revenue in 2025?", "US"),
    ("Total revenue in the US in 2024", "US"),
    ("What was the total revenue from US customers in 2025?", "US"),
])
def test_us_pronoun_is_not_the_country(text, country):
    r = parse(text)
    assert r.status == "answered", (text, r)
    assert (r.params.get("filters") or {}).get("country") == country, (text, r.params)


def test_growth_in_percent_still_works():
    assert parse("What was the revenue growth from 2024 to 2025 in percent?").intent == "growth_percent"
