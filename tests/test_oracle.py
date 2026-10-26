import pandas as pd
import pytest

from pda import config, oracle
from pda.questions import PARAPHRASES, QUESTIONS, load_questions


@pytest.fixture()
def tiny(tmp_path):
    """Hand-made truth tables with known answers."""
    t = tmp_path / "_truth"
    t.mkdir()
    pd.DataFrame([
        # order_id, customer, product, qty, price, cur, date, src, status, rate, revenue
        ["O1", "C1", "P1", 2, 10.0, "USD", "2025-01-05", "WEB", "completed", 1.0, 20.0],
        ["O2", "C2", "P2", 1, 50.0, "EUR", "2025-02-10", "EU_SHOP", "completed", 1.1, 55.0],
        ["O3", "C1", "P2", 3, 5.0, "USD", "2025-04-01", "US_SHOP", "refunded", 1.0, 15.0],
        ["O4", "", "P1", 1, 100.0, "USD", "2024-12-31", "WEB", "completed", 1.0, 100.0],
        ["O5", "C2", "P1", 4, 10.0, "EUR", "2025-05-03", "WEB", "completed", 1.2, 48.0],
    ], columns=["order_id", "customer_id", "product_id", "quantity", "unit_price", "currency", "order_date",
                "source_system", "status", "usd_rate", "revenue_usd"]).to_csv(t / "orders_true.csv", index=False)
    pd.DataFrame([["C1", "A", "DE", "SMB", "2023-01-01"], ["C2", "B", "FR", "Consumer", "2023-01-01"],
                  ["C3", "C", "DE", "SMB", "2023-01-01"]],
                 columns=["customer_id", "name", "country", "segment", "signup_date"]).to_csv(
        t / "customers_true.csv", index=False)
    pd.DataFrame([["P1", "Alpha", "Toys", 10.0, 1.0, "kg", 1.0], ["P2", "Beta", "Books", 5.0, 2.0, "lb", 0.90718474]],
                 columns=["product_id", "product_name", "category", "list_price_usd", "weight", "weight_unit",
                          "weight_kg"]).to_csv(t / "products_true.csv", index=False)
    pd.DataFrame([["PAY1", "O1", 20.0, "USD", "2025-01-06", "card"], ["PAY2", "O2", 45.0, "EUR", "2025-02-11", "card"]],
                 columns=["payment_id", "order_id", "amount", "currency", "paid_date", "method"]).to_csv(
        t / "payments_true.csv", index=False)
    rates = {m: 1.1 for m in config.MONTHS}
    rates["2025-05"] = 1.2
    in_file = {m: True for m in config.MONTHS}
    pd.DataFrame({"month": config.MONTHS, "usd_per_unit": [rates[m] for m in config.MONTHS],
                  "in_file": [in_file[m] for m in config.MONTHS]}).to_csv(t / "fx_true.csv", index=False)
    pd.DataFrame([["2025-01", 20.0], ["2025-02", 70.0]], columns=["month", "reported_revenue_usd"]).to_csv(
        t / "finance_true.csv", index=False)
    pd.DataFrame([["dup_order_rows", 7]], columns=["key", "value"]).to_csv(t / "planted.csv", index=False)
    return oracle.load_truth(tmp_path)


def test_spot_checks(tiny):
    y25 = {"kind": "year", "year": 2025}
    assert oracle.total_revenue(tiny, {"period": y25}) == 123.0
    assert oracle.total_revenue(tiny, {"period": {"kind": "all"}}) == 223.0
    assert oracle.total_revenue(tiny, {"period": y25, "filters": {"country": "FR"}}) == 103.0
    # EUR: 20/1.1 + 50 + 40
    assert oracle.total_revenue(tiny, {"period": y25, "currency": "EUR"}) == round(20 / 1.1 + 90, 2)
    assert oracle.order_count(tiny, {"period": y25}) == 4
    assert oracle.order_count(tiny, {"period": y25, "status": "refunded"}) == 1
    assert oracle.avg_order_value(tiny, {"period": y25}) == 41.0
    assert oracle.customer_count(tiny, {"country": "DE"}) == 2
    assert oracle.revenue_by_group(tiny, {"group": "country", "period": {"kind": "all"}}) == [
        ["FR", 103.0], ["Unknown", 100.0], ["DE", 20.0]]
    assert oracle.revenue_by_group(tiny, {"group": "month", "period": y25, "top1": True}) == ["2025-02", 55.0]
    assert oracle.top_customers(tiny, {"n": 1, "period": {"kind": "all"}}) == [["C2", 103.0]]
    assert oracle.compare_periods(tiny, {"period_a": {"kind": "year", "year": 2024}, "period_b": y25}) == 23.0
    assert oracle.growth_percent(tiny, {"period_a": {"kind": "year", "year": 2024}, "period_b": y25}) == 23.0
    assert oracle.avg_weight_kg(tiny, {"category": None}) == round((1.0 + 0.90718474) / 2, 2)
    assert oracle.duplicate_order_rows(tiny, {}) == 7
    assert oracle.completed_without_payment(tiny, {}) == 2
    assert oracle.completed_underpaid(tiny, {}) == 1
    assert oracle.finance_reconcile_month(tiny, {"month": "2025-02"}) == 15.0
    assert oracle.finance_reported_month(tiny, {"month": "2024-11"}) is None
    assert oracle.finance_disagree_months(tiny, {"year": 2025}) == 1
    assert oracle.unknown_customer_orders(tiny, {}) == 1
    assert oracle.best_product(tiny, {"metric": "units", "period": {"kind": "all"}}) == ["Alpha", 7.0]
    assert oracle.best_product(tiny, {"metric": "revenue", "period": {"kind": "all"}}) == ["Alpha", 168.0]


def test_ties_broken_by_name(tiny):
    tiny["orders"].loc[tiny["orders"]["order_id"] == "O5", "revenue_usd"] = 35.0
    assert oracle.best_product(tiny, {"metric": "revenue", "period": {"kind": "year", "year": 2025}}) == [
        "Alpha", 55.0]


def test_question_set_shape():
    assert len(QUESTIONS) == 53
    assert [q["id"] for q in QUESTIONS] == [f"Q{i:03d}" for i in range(1, 54)]
    assert len(PARAPHRASES) >= 20
    for q in QUESTIONS + PARAPHRASES:
        assert q["text"].isascii()
        assert q["expected_status"] in {"answered", "refused", "needs_clarification"}
        if q["expected_status"] != "answered":
            assert q["expected_reason_code"]


def test_expected_values_on_generated_data(data_dir):
    qs = {q["id"]: q for q in load_questions(data_dir)}
    for q in qs.values():
        if q["expected_status"] == "answered":
            assert q["expected_value"] is not None, q["id"]
    assert qs["Q031"]["expected_value"] == 2
    assert qs["Q027"]["expected_value"] > 0
    assert len(qs["Q038"]["expected_conditional"]) == 2
    assert len(qs["Q042"]["expected_conditional"]) == 3
    assert qs["Q041"]["expected_conditional"] == []
    # finance reported value for an altered month differs from computed revenue
    assert abs(qs["Q048"]["expected_value"] / qs["Q005"]["expected_value"] - 1.12) < 1e-4
    assert abs(qs["Q030"]["expected_value"] - (qs["Q048"]["expected_value"] - qs["Q005"]["expected_value"])) <= 0.011
    # by-country revenue sums to total revenue
    total = sum(v for _, v in qs["Q016"]["expected_value"])
    assert abs(total - qs["Q001"]["expected_value"]) < 0.05
