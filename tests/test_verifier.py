import copy
import json

import pytest

from pda import verifier


def _tampered(rec, tmp_path, key, old, new):
    """Copy a record's script to tmp_path with one text replacement and point a record copy at it."""
    src = verifier.resolve(rec[key])
    text = src.read_text(encoding="utf-8")
    assert old in text
    dst = tmp_path / src.name
    dst.write_text(text.replace(old, new, 1), encoding="utf-8")
    out = copy.deepcopy(rec)
    out[key] = str(dst)
    return out


def test_positive_verification_and_crosscheck(batch, data_dir):
    _, recs, _ = batch
    rec = recs["Q001"]
    v = verifier.verify_record(rec, data_dir)
    c = verifier.verify_crosscheck(rec, data_dir)
    assert v["verified"] is True and v["reproduced_value"] == pytest.approx(rec["answer_value"], abs=0.01)
    assert c["agree"] is True


def test_tamper_script_constant(batch, data_dir, tmp_path):
    rec = _tampered(batch[1]["Q001"], tmp_path, "code_path", '\\"year\\": 2025', '\\"year\\": 2024')
    assert verifier.verify_record(rec, data_dir)["verified"] is False


def test_tamper_claimed_value(batch, data_dir):
    rec = copy.deepcopy(batch[1]["Q001"])
    rec["answer_value"] += 5.0
    res = verifier.verify_record(rec, data_dir)
    assert res["verified"] is False and "claimed" in res["message"]


def test_tamper_sql_script(batch, data_dir, tmp_path):
    rec = _tampered(batch[1]["Q001"], tmp_path, "sql_code_path", '\\"year\\": 2025', '\\"year\\": 2024')
    assert verifier.verify_crosscheck(rec, data_dir)["agree"] is False


def test_records_without_code(batch, data_dir):
    rec = batch[1]["Q032"]
    assert verifier.verify_record(rec, data_dir)["verified"] is None
    assert verifier.verify_crosscheck(rec, data_dir)["agree"] is None


def test_verify_all_summary(batch, data_dir):
    summary = verifier.verify_all(batch[2], data_dir)
    assert summary["ok"] and summary["verify_failed"] == [] and summary["crosscheck_failed"] == []
    assert summary["crosschecked"] == summary["answered"] == 37


def test_invariants_pass(data_dir):
    inv = verifier.check_invariants(data_dir)
    assert len(inv) == 6
    assert all(v["pass"] for v in inv.values()), inv


@pytest.mark.parametrize("a,b,unit,ok", [
    (1.0, 1.009, None, True), (1.0, 1.02, None, False), (1.0, 1.00001, "percent", False),
    ([["a", 1.0]], [["a", 1.005]], None, True), ([["a", 1]], [["b", 1]], None, False),
    ({"x": [1.0]}, {"x": [1.004]}, None, True), ("abc", "abc", None, True), (True, 1, None, True),
])
def test_values_equal(a, b, unit, ok):
    assert verifier.values_equal(a, b, unit) is ok
