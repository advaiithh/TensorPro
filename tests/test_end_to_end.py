import re
from pathlib import Path

from pda import config, verifier
from pda.questions import load_questions, score_question

ALLOWED = {"datagen.py", "oracle.py", "questions.py", "stress.py"}


def test_all_questions_match_expectations(data_dir, batch):
    questions, recs, _ = batch
    assert len(questions) == 53
    bad = [(q["id"], score_question(q, recs[q["id"]])[1]) for q in questions if not score_question(q, recs[q["id"]])[0]]
    assert bad == []


def test_answered_are_verified_and_crosschecked(batch, data_dir):
    _, recs, answers = batch
    summary = verifier.verify_all(answers, data_dir)
    answered = [r for r in recs.values() if r["status"] == "answered"]
    assert len(answered) == 37
    assert all(r["verification"]["verified"] is True and r["crosscheck"]["agree"] is True for r in answered)
    assert summary["ok"]


def test_paraphrases_through_agent(data_dir, tmp_path):
    from pda.agent import Agent
    from pda.questions import load_paraphrases

    ps = [p for p in load_paraphrases(data_dir) if p["id"] in {"P01", "P03", "P06", "P08", "P10", "P21"}]
    agent = Agent(data_dir=data_dir, answers_dir=tmp_path)
    recs = agent.answer_batch([(p["id"], p["text"]) for p in ps])
    for p, r in zip(ps, recs):
        ok, why = score_question(p, r)
        assert ok, (p["id"], why)


def test_truth_only_in_allowed_modules():
    root = config.ROOT
    offenders = []
    for path in list((root / "pda").glob("*.py")) + [root / "run_demo.py"]:
        if path.name not in ALLOWED and "_truth" in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert offenders == []


def test_source_hygiene():
    root = config.ROOT
    files = list((root / "pda").glob("*.py")) + [root / "run_demo.py"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "TODO" not in text, path.name
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if re.search(r"(read_text|write_text|read_csv|to_csv)\(|open\(", line) and "def " not in line:
                window = " ".join(lines[i:i + 3])
                assert "encoding" in window, (path.name, i + 1, line.strip())
    cleaning = (root / "pda" / "cleaning.py").read_text(encoding="utf-8")
    assert "from __future__" not in cleaning and "import pda" not in cleaning and "from pda" not in cleaning
