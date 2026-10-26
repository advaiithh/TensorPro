"""D3: pandas and SQL implementations agree on every answerable evaluation question."""
import pytest

from pda.codegen import build_script
from pda.executor import run_many
from pda.questions import load_questions
from pda.sqlgen import build_sql_script


def _agree(a, b, tol=0.011):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_agree(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_agree(a[k], b[k], tol) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= tol
    return a == b


def test_agreement_on_all_answerable_questions(data_dir, tmp_path):
    questions = [q for q in load_questions(data_dir) if q["expected_status"] == "answered"]
    assert len(questions) == 53 - 11 - 5  # 11 refused and 5 needs_clarification
    paths = []
    for q in questions:
        p1, p2 = tmp_path / f"{q['id']}.py", tmp_path / f"{q['id']}_sql.py"
        p1.write_text(build_script(q["intent"], q["params"], str(data_dir), q["id"]), encoding="utf-8")
        p2.write_text(build_sql_script(q["intent"], q["params"], str(data_dir), q["id"]), encoding="utf-8")
        paths += [p1, p2]
    results = run_many(paths, data_dir, cwd=tmp_path)
    for i, q in enumerate(questions):
        pandas_res, sql_res = results[2 * i], results[2 * i + 1]
        assert pandas_res["ok"] and sql_res["ok"], (q["id"], pandas_res.get("details"), sql_res.get("details"))
        tol = q["tolerance"]
        if q["intent"] == "growth_percent":
            tol = 1e-6
        assert _agree(pandas_res["value"], sql_res["value"], max(tol, 1e-6)), (q["id"], pandas_res["value"], sql_res["value"])
        assert _agree(pandas_res["value"], q["expected_value"], max(tol, 1e-6)), (q["id"], pandas_res["value"], q["expected_value"])


@pytest.mark.parametrize("a,b,ok", [
    (1.0, 1.005, True), (1.0, 1.02, False), ([["a", 1.0]], [["a", 1.001]], True),
    ([["a", 1.0]], [["b", 1.0]], False), ({"x": 1}, {"x": 1.0}, True), (None, None, True), (1, None, False),
])
def test_agree_helper(a, b, ok):
    assert _agree(a, b) is ok
