from pda.reasons import REASONS, format_message

EXPECTED_CODES = {
    "NO_COST_DATA", "NO_SUCH_DATA", "OUT_OF_RANGE", "FORECAST_NOT_SUPPORTED",
    "MISSING_SOURCE_VALUE", "AMBIGUOUS_YEAR", "RELATIVE_DATE_NO_REFERENCE",
    "AMBIGUOUS_METRIC", "AMBIGUOUS_TOP_N", "UNSUPPORTED_QUESTION",
    "UNSUPPORTED_CURRENCY", "ENTITY_NOT_IN_DATA", "CAUSAL_NOT_SUPPORTED",
    "UNSUPPORTED_FILTER", "ZERO_BASELINE", "EXECUTION_FAILED", "NOT_REPRODUCIBLE",
    "CROSSCHECK_MISMATCH", "UNSTABLE_ANSWER",
}
CATEGORIES = {"missing_data", "out_of_scope", "ambiguous", "contradiction", "unsupported", "integrity"}


def test_exact_code_set():
    assert set(REASONS) == EXPECTED_CODES


def test_every_code_has_message_and_remedy():
    for code, entry in REASONS.items():
        assert entry["status"] in {"refused", "needs_clarification"}, code
        assert entry["category"] in CATEGORIES, code
        assert entry["message"].strip(), code
        assert len(entry["remedy"].strip()) > 15, code
        assert entry["message"].isascii() and entry["remedy"].isascii(), code


def test_specific_remedies():
    assert REASONS["NO_COST_DATA"]["remedy"] == "Provide a cost table (product_id, unit_cost) to compute profit or margin."
    assert REASONS["UNSUPPORTED_CURRENCY"]["remedy"] == "Provide FX rates for that currency, or ask in USD or EUR."


def test_format_message():
    assert format_message("OUT_OF_RANGE", "2023 requested").endswith("(2023 requested)")
    assert "{" not in format_message("NO_COST_DATA")


def test_expected_and_parser_codes_exist():
    from pda.questions import PARAPHRASES, QUESTIONS
    from pda.intents import parse

    for q in QUESTIONS + PARAPHRASES:
        if q.get("expected_reason_code"):
            assert q["expected_reason_code"] in REASONS
        res = parse(q["text"])
        if res.reason_code:
            assert res.reason_code in REASONS
