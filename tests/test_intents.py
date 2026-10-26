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
