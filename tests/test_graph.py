"""LangGraph mode must give exactly the same answers and refusals as the plain Agent, plus pause-and-resume."""
from __future__ import annotations

import pytest

pytest.importorskip("langgraph")

from pda.graph import GraphAgent, _pick_index, sqlite_checkpointer  # noqa: E402

# fields that decide what the user is told; every one must match the plain Agent
SAME = ("status", "reason_code", "remedy", "answer_value", "unit", "answer_text", "clarification_options",
        "assumptions", "alternatives", "confidence")

NOT_IN_DATA = {
    "How many employees do we have?": "NO_SUCH_DATA",
    "What is our profit margin?": "NO_COST_DATA",
    "What was revenue in 2023?": "OUT_OF_RANGE",
    "What was the total revenue in yen?": "UNSUPPORTED_CURRENCY",
}


@pytest.fixture(scope="module")
def graph_batch(data_dir, batch, tmp_path_factory):
    questions, _, _ = batch
    agent = GraphAgent(data_dir=data_dir, answers_dir=tmp_path_factory.mktemp("graph_answers"))
    return {r["id"]: r for r in agent.answer_batch([(q["id"], q["text"]) for q in questions])}


def test_graph_matches_plain_agent_on_every_question(batch, graph_batch):
    questions, plain, _ = batch
    assert len(graph_batch) == len(questions)
    for q in questions:
        p, g = plain[q["id"]], graph_batch[q["id"]]
        for key in SAME:
            assert g[key] == p[key], f"{q['id']} {key}: graph {g[key]!r} != plain {p[key]!r}"
        assert g["verification"]["verified"] == p["verification"]["verified"], q["id"]
        assert g["crosscheck"]["agree"] == p["crosscheck"]["agree"], q["id"]
        assert [c["value"] for c in g["conditional_answers"]] == [c["value"] for c in p["conditional_answers"]]


@pytest.mark.parametrize("question,code", list(NOT_IN_DATA.items()))
def test_graph_says_no_when_data_is_not_there(data_dir, tmp_path, question, code):
    rec = GraphAgent(data_dir, tmp_path).answer(question)
    assert rec["status"] == "refused"
    assert rec["reason_code"] == code
    assert rec["answer_value"] is None
    assert rec["answer_text"].startswith("I can't determine this from the data")


def test_clarification_pauses_then_resumes_to_a_verified_answer(data_dir, tmp_path, batch):
    _, plain, _ = batch
    expected = next(r for r in plain.values() if r["reason_code"] == "AMBIGUOUS_YEAR")
    agent = GraphAgent(data_dir, tmp_path)

    step = agent.start(expected["question"], thread_id="t-year")
    assert step["waiting"] is True
    assert step["record"]["status"] == "needs_clarification"
    assert step["options"] == [c["label"] for c in expected["conditional_answers"]]

    done = agent.resume("t-year", "2")  # pick the second interpretation
    rec = done["record"]
    assert done["waiting"] is False
    assert rec["status"] == "answered"
    assert rec["answer_value"] == expected["conditional_answers"][1]["value"]
    assert rec["verification"]["verified"] is True
    assert rec["crosscheck"]["agree"] is True
    assert rec["assumptions"][-1].startswith("User chose:")


def test_invalid_choice_keeps_the_clarification_and_guesses_nothing(data_dir, tmp_path, batch):
    _, plain, _ = batch
    question = next(r for r in plain.values() if r["reason_code"] == "AMBIGUOUS_YEAR")["question"]
    agent = GraphAgent(data_dir, tmp_path)
    agent.start(question, thread_id="t-bad")
    rec = agent.resume("t-bad", "banana")["record"]
    assert rec["status"] == "needs_clarification"
    assert rec["answer_value"] is None


def test_clarification_without_interpretations_does_not_pause(data_dir, tmp_path, batch):
    _, plain, _ = batch
    q = next(r for r in plain.values() if r["status"] == "needs_clarification" and not r["conditional_answers"])
    step = GraphAgent(data_dir, tmp_path).start(q["question"], thread_id="t-none")
    assert step["waiting"] is False
    assert step["record"]["status"] == "needs_clarification"


def test_paused_run_survives_a_restart_with_sqlite(data_dir, tmp_path, batch):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    _, plain, _ = batch
    expected = next(r for r in plain.values() if r["reason_code"] == "AMBIGUOUS_YEAR")
    db = tmp_path / "checkpoints.sqlite"

    first = GraphAgent(data_dir, tmp_path / "a", checkpointer=sqlite_checkpointer(db))
    assert first.start(expected["question"], thread_id="t-restart")["waiting"] is True
    del first  # "restart": a brand-new agent and a new database connection

    second = GraphAgent(data_dir, tmp_path / "a", checkpointer=sqlite_checkpointer(db))
    rec = second.resume("t-restart", "1")["record"]
    assert rec["status"] == "answered"
    assert rec["answer_value"] == expected["conditional_answers"][0]["value"]


def test_pick_index():
    opts = ["assuming the year 2024", "assuming the year 2025"]
    assert _pick_index("1", opts) == 0
    assert _pick_index("2", opts) == 1
    assert _pick_index(1, opts) == 1
    assert _pick_index("Assuming the year 2025", opts) == 1
    assert _pick_index("3", opts) is None
    assert _pick_index("", opts) is None
    assert _pick_index(True, opts) is None
