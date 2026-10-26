import json
import pandas as pd
import pytest

from pda import generic


class Resp:
    def __init__(self, text):
        self.content = [type("B", (), {"text": text})()]


class MockClient:
    """Scripted client: gate reply first, then one script per candidate; never touches the network."""

    def __init__(self, gate, scripts):
        self.gate, self.scripts, self.calls = gate, list(scripts), 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        prompt = kw["messages"][0]["content"]
        if "STEP:ANSWERABLE" in prompt:
            return Resp(self.gate)
        return Resp("```python\n" + self.scripts.pop(0) + "\n```")


class Exploding:
    def __init__(self):
        self.messages = self

    def create(self, **kw):
        raise RuntimeError("network down")


@pytest.fixture()
def folder(tmp_path):
    d = tmp_path / "gen"
    d.mkdir()
    pd.DataFrame({"id": [1, 2, 2, 3], "amt": [10, 20, 20, 30]}).to_csv(d / "t.csv", index=False, encoding="utf-8")
    return d


def script(expr):
    return ("df = pd.read_csv(DATA_DIR + '/t.csv').drop_duplicates()\n"
            f"emit_result({expr}, 'units', {{}})")


OK = json.dumps({"answerable": True})


def test_three_agreeing_candidates(folder, tmp_path):
    c = MockClient(OK, [script("int(df['amt'].sum())")] * 3)
    r = generic.answer_generic("total amount?", folder, c, answers_dir=tmp_path / "a")
    assert r["status"] == "answered" and r["answer_value"] == 60 and r["mode"] == "generic"
    assert r["confidence"] == "medium" and r["code_path"]


def test_two_of_three_agree(folder, tmp_path):
    c = MockClient(OK, [script("60"), script("999"), script("60")])
    assert generic.answer_generic("q", folder, c, answers_dir=tmp_path / "a")["answer_value"] == 60


def test_disagreeing_candidates_refuse(folder, tmp_path):
    c = MockClient(OK, [script("1"), script("2"), script("3")])
    r = generic.answer_generic("q", folder, c, answers_dir=tmp_path / "a")
    assert r["status"] == "refused" and r["reason_code"] == "UNSTABLE_ANSWER" and r["answer_value"] is None
    assert "1" in r["answer_text"] and "3" in r["answer_text"]


def test_not_answerable(folder, tmp_path):
    gate = json.dumps({"answerable": False, "reason_code": "NO_COST_DATA", "remedy": "add costs"})
    r = generic.answer_generic("profit?", folder, MockClient(gate, []), answers_dir=tmp_path / "a")
    assert r["status"] == "refused" and r["reason_code"] == "NO_COST_DATA" and r["remedy"] == "add costs"


def test_client_exception_is_graceful(folder, tmp_path):
    r = generic.answer_generic("q", folder, Exploding(), answers_dir=tmp_path / "a")
    assert r["status"] == "refused" and r["reason_code"] == "EXECUTION_FAILED" and r["mode"] == "generic"


def test_bad_scripts_refuse(folder, tmp_path):
    r = generic.answer_generic("q", folder, MockClient(OK, ["raise SystemExit(3)"] * 3), answers_dir=tmp_path / "a")
    assert r["status"] == "refused" and r["reason_code"] == "UNSTABLE_ANSWER"
