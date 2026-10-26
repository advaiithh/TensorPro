import json

from pda.agent import Agent

REQUIRED = ["id", "question", "status", "answer_value", "unit", "answer_text", "reason_code", "remedy",
            "clarification_options", "conditional_answers", "alternatives", "assumptions", "data_quality_notes",
            "health", "caveats", "evidence", "code_path", "sql_code_path", "verification", "crosscheck", "confidence"]


def test_all_records_have_required_fields(batch):
    _, recs, answers = batch
    assert len(recs) == 53
    for qid, r in recs.items():
        assert all(k in r for k in REQUIRED), qid
        assert (answers / f"{qid}.json").exists()
        assert json.loads((answers / f"{qid}.json").read_text(encoding="utf-8"))["id"] == qid


def test_refusals_have_reason_and_remedy_but_no_code(batch):
    _, recs, _ = batch
    refused = [r for r in recs.values() if r["status"] == "refused"]
    assert len(refused) == 11
    for r in refused:
        assert r["code_path"] is None and r["answer_value"] is None
        assert r["reason_code"] and r["remedy"]
        assert r["answer_text"].startswith("I can't determine this from the data:")


def test_profit_margin_text(batch):
    r = batch[1]["Q032"]
    assert "no cost data" in r["answer_text"] and "cost table (product_id, unit_cost)" in r["answer_text"]


def test_clarifications_have_verified_conditionals(batch):
    _, recs, _ = batch
    for qid, n in (("Q038", 2), ("Q039", 1), ("Q040", 2), ("Q041", 0), ("Q042", 3)):
        r = recs[qid]
        assert r["status"] == "needs_clarification" and r["answer_value"] is None
        assert len(r["conditional_answers"]) == n, qid
        assert all(c["verified"] and c["assumption"] and c["code_path"] for c in r["conditional_answers"])


def test_revenue_records_carry_alternatives_health_caveats(batch):
    r = batch[1]["Q001"]
    assert r["status"] == "answered" and r["alternatives"] and r["health"]
    assert r["caveats"]["rows_in_scope"] > 0 and "fx_carried_rows" in r["caveats"]
    assert r["code_path"] and r["sql_code_path"] and r["verification"]["verified"] and r["crosscheck"]["agree"]
    assert "USD (completed orders only)" in r["answer_text"] and "," in r["answer_text"]


def test_contradiction_text(batch):
    t = batch[1]["Q048"]["answer_text"]
    assert "Finance summary reports" in t and "2025-03" in t and "disagree" in t
    assert any("finance_summary disagrees" in n for n in batch[1]["Q005"]["data_quality_notes"])


def test_no_period_assumption(data_dir, tmp_path):
    r = Agent(data_dir=data_dir, answers_dir=tmp_path).answer("What is the total revenue?")
    assert r["status"] == "answered"
    assert any("No time period" in a for a in r["assumptions"])
    assert r["confidence"] == "medium"


def test_execution_failed_when_data_missing(tmp_path):
    agent = Agent(data_dir=tmp_path / "nope", answers_dir=tmp_path / "ans")
    r = agent.answer("What was the total revenue in 2025?")
    assert r["status"] == "refused" and r["reason_code"] == "EXECUTION_FAILED" and r["answer_value"] is None


def test_auto_ids(data_dir, tmp_path):
    agent = Agent(data_dir=data_dir, answers_dir=tmp_path)
    assert agent.answer("What was the profit margin?")["id"] == "Q001"
    assert agent.answer("What was the profit margin?")["id"] == "Q002"


def test_never_crashes_on_odd_input(data_dir, tmp_path):
    agent = Agent(data_dir=data_dir, answers_dir=tmp_path)
    for text in ["", "   ", 'quote " and """ triple', "éè revenue?"]:
        assert agent.answer(text)["status"] in ("refused", "needs_clarification", "answered")
