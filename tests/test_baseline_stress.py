import pytest

from pda.baseline import NaiveAgent
from pda.questions import load_questions, summarize
from pda.stress import run_stress


def test_naive_is_worse_and_overconfident(data_dir, batch):
    questions, recs, _ = batch
    naive = NaiveAgent(data_dir)
    nrecs = {q["id"]: naive.answer(q["text"]) for q in questions}
    ours, theirs = summarize(questions, recs), summarize(questions, nrecs)
    assert ours["passed"] == 53 and ours["false_confident"] == 0
    assert theirs["passed"] < ours["passed"]
    assert theirs["false_confident"] >= 5
    assert all(r["status"] == "answered" for r in nrecs.values())


def test_naive_is_deterministic(data_dir):
    a, b = NaiveAgent(data_dir), NaiveAgent(data_dir)
    assert a.answer("What was the total revenue in 2025?") == b.answer("What was the total revenue in 2025?")


def test_stress_small(tmp_path):
    res = run_stress([42, 7], [1.0], tmp_path / "work", tmp_path / "stress.json")
    assert (tmp_path / "stress.json").exists()
    assert len(res["runs"]) == 2 and res["ours_all_passed"]
    for r in res["runs"]:
        assert r["ours_passed"] == r["total"] == 53 and r["naive_passed"] < r["ours_passed"]
        assert r["crosscheck_disagreements"] == 0 and r["verification_failures"] == 0


@pytest.mark.slow
def test_stress_extended(tmp_path):
    res = run_stress([42, 43, 44, 45, 46], [1.0, 2.0], tmp_path / "work")
    assert res["ours_all_passed"] and len(res["runs"]) == 10
