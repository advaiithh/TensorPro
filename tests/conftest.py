"""Session-scoped fixtures shared by the test suite."""
from __future__ import annotations

import pytest

from pda.datagen import generate


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """Generated data with the default seed and mess level."""
    d = tmp_path_factory.mktemp("data42")
    generate(d, seed=42, mess_scale=1.0)
    return d


@pytest.fixture(scope="session")
def clean(data_dir):
    from pda.cleaning import load_clean

    return load_clean(data_dir)


@pytest.fixture(scope="session")
def truth(data_dir):
    from pda.oracle import load_truth

    return load_truth(data_dir)


@pytest.fixture(scope="session")
def raw_profile(data_dir):
    from pda.profiler import profile

    return profile(data_dir)


@pytest.fixture(scope="session")
def batch(data_dir, tmp_path_factory):
    """Full evaluation batch: (questions with expectations, records by id, answers dir)."""
    from pda.agent import Agent
    from pda.questions import load_questions

    answers = tmp_path_factory.mktemp("answers")
    questions = load_questions(data_dir)
    agent = Agent(data_dir=data_dir, answers_dir=answers)
    records = agent.answer_batch([(q["id"], q["text"]) for q in questions])
    return questions, {r["id"]: r for r in records}, answers
