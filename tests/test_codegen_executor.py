import json
import subprocess
import sys

import pytest

from pda import oracle
from pda.codegen import build_script
from pda.executor import run_many, run_script
from pda.intents import INTENT_NAMES
from pda.sqlgen import build_sql_script

Y25 = {"kind": "year", "year": 2025}
SAMPLE = [
    ("total_revenue", {"period": Y25, "currency": "USD", "filters": {}}),
    ("total_revenue", {"period": Y25, "currency": "EUR", "filters": {"country": "DE"}}),
    ("order_count", {"period": Y25, "status": None, "filters": {"category": "Toys"}}),
    ("avg_order_value", {"period": Y25, "filters": {"segment": "Enterprise"}}),
    ("customer_count", {"country": "DE"}),
    ("revenue_by_group", {"group": "month", "period": Y25, "top1": False}),
    ("top_customers", {"n": 4, "period": {"kind": "all"}}),
    ("compare_periods", {"period_a": {"kind": "quarter", "year": 2025, "q": 2},
                         "period_b": {"kind": "quarter", "year": 2025, "q": 4}}),
    ("growth_percent", {"period_a": {"kind": "year", "year": 2024}, "period_b": Y25}),
    ("avg_weight_kg", {"category": None}),
    ("duplicate_order_rows", {}),
    ("completed_without_payment", {}),
    ("completed_underpaid", {}),
    ("finance_reconcile_month", {"month": "2025-03"}),
    ("finance_reported_month", {"month": "2025-03"}),
    ("finance_disagree_months", {"year": 2025}),
    ("unknown_customer_orders", {}),
    ("best_product", {"metric": "units", "period": Y25}),
]


def test_sample_covers_every_intent():
    assert {i for i, _ in SAMPLE} == set(INTENT_NAMES)


def test_script_text_is_standalone(tmp_path):
    for intent, params in SAMPLE:
        for builder in (build_script, build_sql_script):
            text = builder(intent, params, "data", "Q000: test")
            assert "import pda" not in text and "from pda" not in text
            assert "from __future__" not in text
            assert "json.loads(" in text
            compile(text, "<generated>", "exec")
            assert "SNIPPET" not in text


@pytest.fixture(scope="module")
def scripts(data_dir, tmp_path_factory):
    d = tmp_path_factory.mktemp("scripts")
    paths = []
    for i, (intent, params) in enumerate(SAMPLE):
        p1, p2 = d / f"S{i:02d}.py", d / f"S{i:02d}_sql.py"
        p1.write_text(build_script(intent, params, str(data_dir), f"S{i}"), encoding="utf-8")
        p2.write_text(build_sql_script(intent, params, str(data_dir), f"S{i}"), encoding="utf-8")
        paths.append((p1, p2))
    flat = [p for pair in paths for p in pair]
    results = run_many(flat, data_dir, cwd=d)
    return d, paths, {str(p): r for p, r in zip(flat, results)}


def _close(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 0.011
    return a == b


def test_generated_scripts_run_and_match_oracle(data_dir, scripts, truth):
    _, paths, results = scripts
    for (intent, params), (p1, p2) in zip(SAMPLE, paths):
        r1, r2 = results[str(p1)], results[str(p2)]
        assert r1["ok"], (intent, r1)
        assert r2["ok"], (intent, r2)
        exp = oracle.expected(intent, params, truth)
        assert _close(r1["value"], exp), (intent, r1["value"], exp)
        assert _close(r2["value"], exp), (intent, r2["value"], exp)
        assert r1["unit"] == r2["unit"]


def test_money_details(scripts):
    _, paths, results = scripts
    r = results[str(paths[0][0])]
    assert set(r["details"]["caveats"]) == {"rows_in_scope", "fx_carried_rows", "price_filled_rows",
                                            "unknown_customer_rows", "finance_conflict_months"}
    labels = [a["label"] for a in r["details"]["alternatives"]]
    assert any("gross sales" in lb for lb in labels) and any("next available" in lb for lb in labels)
    assert r["details"]["notes"]


def test_run_from_other_cwd_without_pda(scripts, data_dir, tmp_path):
    _, paths, _ = scripts
    import os

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for script in paths[0]:
        proc = subprocess.run([sys.executable, str(script), "--data-dir", str(data_dir)], cwd=tmp_path,
                              capture_output=True, encoding="utf-8", errors="replace", env=env)
        assert proc.returncode == 0, proc.stderr
        last = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        assert "value" in json.loads(last)
        assert proc.stdout.isascii()


def test_injection_in_header_and_params(tmp_path, data_dir):
    evil = 'Q9: What\'s """revenue"""?\nimport os; os.system("echo hacked")\n# \' " \\'
    params = {"period": {"kind": "year", "year": 2025}, "currency": "USD",
              "filters": {"country": "DE'); DROP TABLE orders; --"}}
    for builder, name in ((build_script, "i.py"), (build_sql_script, "i_sql.py")):
        text = builder("total_revenue", params, str(data_dir), evil)
        assert "\nimport os; os.system" not in text
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        res = run_script(path, data_dir)
        assert res["ok"], res
        assert res["value"] == 0


def test_executor_failure_paths(tmp_path, data_dir):
    missing = run_script(tmp_path / "nope.py", data_dir)
    assert missing["ok"] is False and missing["details"]["error"]
    bad = tmp_path / "bad.py"
    bad.write_text("print('not json')\n", encoding="utf-8")
    assert run_script(bad, data_dir)["ok"] is False
    boom = tmp_path / "boom.py"
    boom.write_text("raise SystemExit(3)\n", encoding="utf-8")
    assert run_script(boom, data_dir)["returncode"] == 3
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ntime.sleep(5)\n", encoding="utf-8")
    assert run_script(slow, data_dir, timeout=1)["ok"] is False
    # script with the data dir missing fails cleanly
    path = tmp_path / "t.py"
    path.write_text(build_script("customer_count", {"country": None}, "x", "t"), encoding="utf-8")
    res = run_script(path, tmp_path / "does_not_exist")
    assert res["ok"] is False and res["stderr"] is not None


def test_unknown_intent_raises():
    with pytest.raises(ValueError):
        build_script("nope", {}, "data", "h")
    with pytest.raises(ValueError):
        build_sql_script("nope", {}, "data", "h")
