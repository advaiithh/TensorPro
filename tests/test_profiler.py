import pandas as pd

from pda.profiler import format_profile, profile_generic, relevant_issues

ISSUES = ["duplicate_order_rows", "duplicate_customer_rows", "non_normalized_status", "missing_unit_price",
          "missing_customer_id", "mixed_currencies", "ambiguous_dates", "mixed_weight_units",
          "missing_fx_months", "payment_mismatch", "finance_conflicts", "finance_missing_months",
          "poisoned_text_cells"]


def test_all_issues_detected(raw_profile):
    for name in ISSUES:
        assert name in raw_profile, name
        assert raw_profile[name]["count"] > 0, name
        assert raw_profile[name]["severity"] in {"low", "medium", "high"}
        assert raw_profile[name]["how_handled"]
        assert raw_profile[name]["affects"]
    assert raw_profile["missing_fx_months"]["months"] == ["2024-08", "2025-05"]
    assert raw_profile["finance_conflicts"]["months"] == ["2024-03", "2025-03", "2025-09"]
    assert raw_profile["finance_missing_months"]["months"] == ["2024-11"]
    assert raw_profile["poisoned_text_cells"]["count"] == 1


def test_format_is_ascii(raw_profile):
    text = format_profile(raw_profile)
    assert text.isascii()
    assert "duplicate_order_rows" in text


def test_relevant_issues(raw_profile):
    rev25 = relevant_issues("total_revenue", {"period": {"kind": "year", "year": 2025}}, raw_profile)
    names = {i["issue"] for i in rev25}
    assert "missing_fx_months" in names
    assert "finance_conflicts" in names
    assert "duplicate_order_rows" in names
    assert "missing_customer_id" not in names
    cust = relevant_issues("customer_count", {"country": "DE"}, raw_profile)
    cnames = {i["issue"] for i in cust}
    assert "missing_fx_months" not in cnames
    assert "duplicate_customer_rows" in cnames
    # a period that avoids the FX-missing months does not get the FX issue
    q1 = relevant_issues("total_revenue", {"period": {"kind": "quarter", "year": 2025, "q": 1}}, raw_profile)
    assert "missing_fx_months" not in {i["issue"] for i in q1}
    assert "finance_conflicts" in {i["issue"] for i in q1}
    for item in rev25:
        assert set(item) == {"issue", "count", "severity", "how_handled"}


def test_profile_generic(tmp_path):
    pd.DataFrame({
        "id": ["1", "2", "2", "3"],
        "status": ["Paid", "paid ", "paid ", "PAID"],
        "when": ["2025-01-02", "03/04/2025", "03/04/2025", "2025-02-01"],
        "currency": ["USD", "EUR", "EUR", "USD"],
        "amount": ["1.0", "", "", "3.5"],
    }).to_csv(tmp_path / "sales.csv", index=False, encoding="utf-8")
    pd.DataFrame({"a": ["x", "y"]}).to_csv(tmp_path / "other.csv", index=False, encoding="utf-8")
    prof = profile_generic(tmp_path)
    assert sorted(prof) == ["other.csv", "sales.csv"]
    s = prof["sales.csv"]
    assert s["rows"] == 4
    assert s["exact_duplicate_rows"] == 1
    assert s["nulls"]["amount"] == 2
    assert "status" in s["case_whitespace_columns"]
    assert "when" in s["mixed_date_columns"]
    assert s["ambiguous_date_columns"]["when"] == 2
    assert s["mixed_unit_columns"]["currency"] == ["EUR", "USD"]
    assert prof["other.csv"]["exact_duplicate_rows"] == 0
