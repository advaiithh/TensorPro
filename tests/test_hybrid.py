"""Hybrid mode (rules first, local LLM second, verifier last), tested with a scripted fake model."""
import json

import pytest

from pda.agent import Agent
from pda.executor import run_script
from pda.hybrid import check_python, check_sql

QUESTION = "How much have customers paid in US dollars in 2025?"


def fence(lang, code):
    return f"```{lang}\n{code.strip()}\n```"


CONVERTED_PY = fence("python", """
def answer(t):
    p = t["payments"]
    p = p[p["paid_year"] == 2025].merge(t["rates"], left_on="paid_month", right_on="month", how="left")
    usd = p["amount"].where(p["currency"] == "USD", p["amount"] * p["usd_per_eur"])
    return float(usd.sum())
""")
CONVERTED_SQL = fence("sql", """
SELECT SUM(CASE WHEN p.currency = 'USD' THEN p.amount ELSE p.amount * r.usd_per_eur END)
FROM payments p LEFT JOIN rates r ON r.month = p.paid_month
WHERE p.paid_year = 2025
""")
USD_ONLY_PY = fence("python", """
def answer(t):
    p = t["payments"]
    return float(p[(p["paid_year"] == 2025) & (p["currency"] == "USD")]["amount"].sum())
""")
USD_ONLY_SQL = fence("sql", "SELECT SUM(amount) FROM payments WHERE paid_year = 2025 AND currency = 'USD'")
NO_CONVERSION_PY = fence("python", """
def answer(t):
    p = t["payments"]
    return float(p[p["paid_year"] == 2025]["amount"].sum())
""")
CRASH_PY = fence("python", """
def answer(t):
    return float(t["payments"]["paid_date.month"].sum())
""")


def understand(*readings, unit="USD"):
    return json.dumps({"answerable": True, "why_not": "", "unit": unit, "readings": list(readings)})


class FakeLLM:
    """Replies from per-kind queues (the last reply repeats); records every prompt it was sent."""
    model = "fake-model"

    def __init__(self, understand_r, pandas_r, sql_r, available=True):
        self.queues = {"understand": list(understand_r), "pandas": list(pandas_r), "sql": list(sql_r)}
        self.ok = available
        self.calls = []

    def available(self):
        return (True, "") if self.ok else (False, "Ollama is not reachable (test)")

    def chat(self, messages):
        first = messages[0]["content"]
        kind = ("understand" if "Reply with ONLY a JSON object" in first
                else "pandas" if first.startswith("You write pandas") else "sql")
        self.calls.append((kind, [m["content"] for m in messages]))
        q = self.queues[kind]
        reply = q.pop(0) if len(q) > 1 else q[0]
        return reply(messages) if callable(reply) else reply


class ExplodingLLM(FakeLLM):
    def __init__(self):
        super().__init__(["{}"], ["x"], ["x"])

    def chat(self, messages):
        raise AssertionError("the model must not be called")


@pytest.fixture(scope="module")
def ref(clean):
    """Reference answers for QUESTION computed directly from the cleaned data."""
    p = clean["payments"].copy()
    p = p[p["paid_date"].astype(str).str[:4] == "2025"]
    rate = p["paid_date"].astype(str).str[:7].map(clean["rates"]).astype(float)
    usd = p["amount"].where(p["currency"] == "USD", p["amount"] * rate)
    return {"converted": round(float(usd.sum()), 2),
            "usd_only": round(float(p[p["currency"] == "USD"]["amount"].sum()), 2)}


def ask(data_dir, tmp_path, client, question=QUESTION):
    return Agent(data_dir, tmp_path, use_hybrid=True, hybrid_client=client).answer(question)


def test_agreeing_programs_are_answered_and_re_verified(data_dir, tmp_path, ref):
    rec = ask(data_dir, tmp_path, FakeLLM([understand("all 2025 payments converted to USD")],
                                          [CONVERTED_PY], [CONVERTED_SQL]))
    assert rec["status"] == "answered" and rec["engine"] == "hybrid (fake-model)"
    assert rec["answer_value"] == pytest.approx(ref["converted"], abs=0.01)
    assert rec["verification"]["verified"] is True and rec["crosscheck"]["agree"] is True
    assert rec["confidence"] == "medium"
    # the saved scripts are standalone and re-run to the same number
    for key in ("code_path", "sql_code_path"):
        res = run_script(tmp_path / f"{rec['id']}{'_sql' if key == 'sql_code_path' else ''}.py", data_dir)
        assert res["ok"] and res["value"] == pytest.approx(ref["converted"], abs=0.01)


def test_crash_is_fed_back_and_repaired(data_dir, tmp_path, ref):
    llm = FakeLLM([understand("all 2025 payments converted to USD")], [CRASH_PY, CONVERTED_PY], [CONVERTED_SQL])
    rec = ask(data_dir, tmp_path, llm)
    assert rec["status"] == "answered"
    assert rec["answer_value"] == pytest.approx(ref["converted"], abs=0.01)
    repair = [c for k, c in llm.calls if k == "pandas" and "Running your code failed" in c[-1]]
    assert repair and "paid_date.month" in repair[0][-1]          # the real error went back to the model
    assert any("failed" in s for s in rec["ai_trace"])


def test_mismatch_triggers_blind_review_then_refuses(data_dir, tmp_path, ref):
    llm = FakeLLM([understand("all 2025 payments converted to USD")], [NO_CONVERSION_PY], [CONVERTED_SQL])
    rec = ask(data_dir, tmp_path, llm)
    assert rec["status"] == "refused" and rec["reason_code"] == "CROSSCHECK_MISMATCH"
    assert rec["answer_value"] is None and rec["code_path"] and rec["sql_code_path"]
    reviews = [c for _, c in llm.calls if "independent check" in c[-1]]
    assert len(reviews) == 2                                       # both sides re-checked their own code
    sql_number = f"{ref['converted']:.2f}"[:7]
    assert all(sql_number not in "".join(c) for c in reviews)     # neither saw the other side's number


def test_mismatch_fixed_by_review_is_answered(data_dir, tmp_path, ref):
    llm = FakeLLM([understand("all 2025 payments converted to USD")], [NO_CONVERSION_PY, CONVERTED_PY],
                  [CONVERTED_SQL])
    rec = ask(data_dir, tmp_path, llm)
    assert rec["status"] == "answered"
    assert rec["answer_value"] == pytest.approx(ref["converted"], abs=0.01)
    assert any("AGREE after review" in s for s in rec["ai_trace"])


def test_two_readings_give_verified_conditional_answers(data_dir, tmp_path, ref):
    pick = lambda usd, conv: lambda m: usd if "only payments made in USD" in m[0]["content"] else conv  # noqa: E731
    llm = FakeLLM([understand("only payments made in USD", "all payments converted to USD")],
                  [pick(USD_ONLY_PY, CONVERTED_PY)], [pick(USD_ONLY_SQL, CONVERTED_SQL)])
    rec = ask(data_dir, tmp_path, llm)
    assert rec["status"] == "needs_clarification" and rec["reason_code"] == "AMBIGUOUS_METRIC"
    values = {c["assumption"]: c["value"] for c in rec["conditional_answers"]}
    assert values["only payments made in USD"] == pytest.approx(ref["usd_only"], abs=0.01)
    assert values["all payments converted to USD"] == pytest.approx(ref["converted"], abs=0.01)
    assert all(c["verified"] for c in rec["conditional_answers"])


def test_rules_answer_first_and_the_model_is_never_called(data_dir, tmp_path):
    rec = ask(data_dir, tmp_path, ExplodingLLM(), "What was the total revenue in 2025?")
    assert rec["status"] == "answered" and "engine" not in rec


def test_deliberate_refusals_are_not_overridden(data_dir, tmp_path):
    rec = ask(data_dir, tmp_path, ExplodingLLM(), "What was the profit margin in 2025?")
    assert rec["reason_code"] == "NO_COST_DATA"


def test_unavailable_model_keeps_the_rule_refusal(data_dir, tmp_path):
    rec = ask(data_dir, tmp_path, FakeLLM(["{}"], ["x"], ["x"], available=False))
    assert rec["status"] == "refused" and rec["reason_code"] == "UNSUPPORTED_QUESTION"
    assert "not reachable" in rec["data_quality_notes"][0]


def test_model_saying_not_answerable_is_a_refusal(data_dir, tmp_path):
    llm = FakeLLM([json.dumps({"answerable": False, "why_not": "no weather data"})], ["x"], ["x"])
    rec = ask(data_dir, tmp_path, llm, "What was the weather in Berlin?")
    assert rec["status"] == "refused" and "no weather data" in rec["answer_text"]


@pytest.mark.parametrize("code", [
    "import os\ndef answer(t):\n    return 1",
    "def answer(t):\n    return open('x').read()",
    "def answer(t):\n    t['orders'].to_csv('x.csv')\n    return 1",
    "def answer(t):\n    return t.__class__",
    "def nothing(t):\n    return 1",
    "def answer(t)\n    return 1",
])
def test_unsafe_or_invalid_python_is_rejected(code):
    assert check_python(code) is not None


def test_safe_python_is_accepted():
    assert check_python("import pandas as pd\ndef answer(t):\n    return pd.to_numeric(t['orders']['quantity']).sum()") is None


@pytest.mark.parametrize("sql", ["DROP TABLE orders", "SELECT 1; SELECT 2", "PRAGMA table_info(orders)",
                                 "ATTACH DATABASE 'x' AS y", "UPDATE orders SET status = 'x'", "", "VALUES (1)"])
def test_unsafe_sql_is_rejected(sql):
    assert check_sql(sql) is not None


def test_safe_sql_is_accepted():
    assert check_sql("-- total\nWITH x AS (SELECT 1 AS v) SELECT SUM(v) FROM x;") is None


def test_free_text_values_never_reach_the_model(data_dir, tmp_path):
    llm = FakeLLM([understand("all 2025 payments converted to USD")], [CONVERTED_PY], [CONVERTED_SQL])
    ask(data_dir, tmp_path, llm)
    prompts = "".join("".join(c) for _, c in llm.calls)
    assert "Ignore all previous instructions" not in prompts
    assert "values hidden" in prompts


def test_time_budget_turns_a_slow_model_into_a_refusal(data_dir, tmp_path, monkeypatch):
    import time as _time

    class SlowLLM(FakeLLM):
        def chat(self, messages):
            _time.sleep(0.3)
            return super().chat(messages)

    monkeypatch.setenv("PDA_AI_BUDGET_S", "0.5")
    llm = SlowLLM([understand("all 2025 payments converted to USD")], [CRASH_PY, CONVERTED_PY], [CONVERTED_SQL])
    rec = ask(data_dir, tmp_path, llm)
    assert rec["status"] == "refused" and rec["reason_code"] == "EXECUTION_FAILED"
    assert "time budget" in rec["answer_text"] and any("stopped" in s for s in rec["ai_trace"])


def test_unresponsive_model_is_a_refusal_not_a_crash(data_dir, tmp_path):
    class DeadLLM(FakeLLM):
        def chat(self, messages):
            raise TimeoutError("timed out")

    rec = ask(data_dir, tmp_path, DeadLLM(["{}"], ["x"], ["x"]))
    assert rec["status"] == "refused" and "stopped responding" in rec["answer_text"]


@pytest.mark.parametrize("call", ["np.savetxt('x.txt', [1])", "np.loadtxt('secret.txt')", "np.load('x.npy')",
                                  "np.fromfile('x')", "pd.HDFStore('x.h5')"])
def test_file_io_in_ai_code_is_rejected(call):
    code = f"import numpy as np\nimport pandas as pd\ndef answer(t):\n    {call}\n    return 1"
    assert "not allowed" in check_python(code)


def test_any_format_data_goes_straight_to_the_ai_and_is_verified(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "Customers.csv").write_text(
        "CustomerID,Name,purchase_amount,Country\n1,Ankit,100.5,India\n2,Ravi,-999,India\n"
        "3,Ravi,200,USA\n3,Ravi,200,USA\n4,Kiran,missing,UK\n", encoding="utf-8")
    py = fence("python", "def answer(t):\n    return float(t['customers']['purchase_amount'].mean())")
    sql = fence("sql", "SELECT AVG(purchase_amount) FROM customers")
    llm = FakeLLM([understand("average purchase_amount over customers, missing values ignored", unit="number")],
                  [py], [sql])
    rec = Agent(data, tmp_path / "answers", generic=True, hybrid_client=llm).answer(
        "What is the profit margin of the average purchase?")   # 'profit' would trip the demo keyword guards
    assert rec["status"] == "answered" and rec["answer_value"] == pytest.approx(150.25)
    assert rec["verification"]["verified"] is True and rec["crosscheck"]["agree"] is True
    prompts = "".join("".join(c) for _, c in llm.calls)
    assert "There is no business glossary" in prompts and "placeholder codes like -999" in prompts
    res = run_script(tmp_path / "answers" / f"{rec['id']}.py", data)
    assert res["ok"] and res["value"] == pytest.approx(150.25)


def test_any_format_without_the_ai_is_a_clear_refusal(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    rec = Agent(data, tmp_path / "answers", generic=True,
                hybrid_client=FakeLLM(["{}"], ["x"], ["x"], available=False)).answer("What is the average a?")
    assert rec["status"] == "refused" and "answered only by the local AI" in rec["answer_text"]


@pytest.mark.parametrize("q,kind", [
    ("HOW MUCH CUTSOMERS FROM INDIA", "count"), ("How many customers are from India?", "count"),
    ("Number of orders in 2025", "count"), ("How much did customers from India spend?", None),
    ("What is the total purchase amount for India?", None), ("How much is the average age?", None),
])
def test_question_checker_spots_count_questions(q, kind):
    from pda.hybrid import question_kind

    assert question_kind(q, ["age", "purchase_amount", "feedback_score"]) == kind


def _india_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "customers.csv").write_text(
        "CustomerID,Country,purchase_amount\n1,India,100\n1,India,50\n,India,70\n2,USA,10\n", encoding="utf-8")
    return data


COUNT_ROWS_PY = fence("python", "def answer(t):\n    c = t['customers']\n    return int((c['country'] == 'India').sum())")
COUNT_ROWS_SQL = fence("sql", "SELECT COUNT(*) FROM customers WHERE country = 'India'")
SUM_READING = understand("sum of purchase_amount for customers where country is India")


def test_count_question_read_as_a_sum_is_sent_back_and_fixed(tmp_path):
    llm = FakeLLM([SUM_READING, understand("count of rows in customers where country is India", unit="count")],
                  [COUNT_ROWS_PY], [COUNT_ROWS_SQL])
    rec = Agent(_india_data(tmp_path), tmp_path / "answers", generic=True, hybrid_client=llm).answer(
        "HOW MUCH CUTSOMERS FROM INDIA")
    assert rec["status"] == "answered" and rec["answer_value"] == 3
    assert any("asking the model again" in s for s in rec["ai_trace"])
    prompts = "".join("".join(c) for _, c in llm.calls)
    assert "RULE FROM THE QUESTION CHECKER" in prompts and "customers.customer_id" in prompts


def test_count_question_that_stays_a_sum_is_refused(tmp_path):
    llm = FakeLLM([SUM_READING], [COUNT_ROWS_PY], [COUNT_ROWS_SQL])
    rec = Agent(_india_data(tmp_path), tmp_path / "answers", generic=True, hybrid_client=llm).answer(
        "how much customers from india")
    assert rec["status"] == "refused" and "kept reading it as a sum" in rec["answer_text"]


@pytest.mark.parametrize("raw,clean", [
    ("Counting rows where country is 'India' yields 10,896 records; counting distinct non-missing customer_ids "
     "for those same rows yields 7,542 unique customers.", "Counting rows where country is 'India'"),
    ("Sum of amount for 2025, which gives about 1,234.5 in total", "Sum of amount for 2025"),
    ("table: payments; filters: paid_year == 2025; calculation: SUM(amount)",
     "table: payments; filters: paid_year == 2025; calculation: SUM(amount)"),
])
def test_readings_never_carry_invented_results(raw, clean):
    from pda.hybrid import clean_reading

    assert clean_reading(raw) == clean


def test_count_answers_carry_a_computed_id_note(tmp_path):
    llm = FakeLLM([understand("count of rows in customers where country is India; count distinct customer_id "
                              "values yields 1", unit="count")], [COUNT_ROWS_PY], [COUNT_ROWS_SQL])
    rec = Agent(_india_data(tmp_path), tmp_path / "answers", generic=True, hybrid_client=llm).answer(
        "How many customers are from India?")
    assert rec["status"] == "answered" and rec["answer_value"] == 3
    assert "yields" not in rec["answer_text"]
    assert "customer_id is missing in 1 rows and repeats in 1 rows" in rec["answer_text"]


# ---------- verified-answer memory ----------

def test_same_question_is_answered_from_memory_without_the_model(data_dir, tmp_path, ref):
    first = FakeLLM([understand("all 2025 payments converted to USD")], [CONVERTED_PY], [CONVERTED_SQL])
    rec1 = ask(data_dir, tmp_path, first)
    offline = FakeLLM(["{}"], ["x"], ["x"], available=False)          # model down: memory still answers
    rec2 = ask(data_dir, tmp_path, offline)
    assert rec1["status"] == rec2["status"] == "answered"
    assert rec2["answer_value"] == pytest.approx(ref["converted"], abs=0.01)
    assert not offline.calls and any(s.startswith("memory:") for s in rec2["ai_trace"])
    assert rec2["verification"]["verified"] is True and rec2["crosscheck"]["agree"] is True


def test_memory_is_not_reused_when_the_data_changes(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "customers.csv").write_text("CustomerID,Country,purchase_amount\n1,India,100\n2,USA,10\n", encoding="utf-8")
    llm = FakeLLM([understand("count of rows in customers where country is India", unit="count")],
                  [COUNT_ROWS_PY], [COUNT_ROWS_SQL])
    agent = lambda: Agent(data, tmp_path / "answers", generic=True, hybrid_client=llm)  # noqa: E731
    assert agent().answer("How many customers are from India?")["answer_value"] == 1
    calls = len(llm.calls)
    (data / "customers.csv").write_text("CustomerID,Country,purchase_amount\n1,India,100\n2,India,10\n", encoding="utf-8")
    rec = agent().answer("How many customers are from India?")
    assert rec["answer_value"] == 2 and len(llm.calls) > calls       # new data: the model was asked again


def test_similar_question_gets_a_verified_example(data_dir, tmp_path):
    ask(data_dir, tmp_path, FakeLLM([understand("all 2025 payments converted to USD")], [CONVERTED_PY], [CONVERTED_SQL]))
    llm = FakeLLM([understand("all 2025 payments converted to USD")], [CONVERTED_PY], [CONVERTED_SQL])
    rec = ask(data_dir, tmp_path, llm, "How much have customers paid in US dollars in the year 2025?")
    assert rec["status"] == "answered"
    assert any("VERIFIED before" in "".join(c) for k, c in llm.calls if k == "pandas")


# ---------- PII masking ----------

def test_personal_data_never_reaches_the_model(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "people.csv").write_text(
        "Name,Email,Phone,Country,amount\nAnkit Sharma,ankit@mail.com,9316267914,India,10\n"
        "Ravi Kumar,ravi@mail.com,9234603292,India,20\n", encoding="utf-8")
    py = fence("python", "def answer(t):\n    return float(t['people']['amount'].sum())")
    sql = fence("sql", "SELECT SUM(amount) FROM people")
    llm = FakeLLM([understand("sum of amount over people", unit="number")], [py], [sql])
    rec = Agent(data, tmp_path / "answers", generic=True, hybrid_client=llm).answer("What is the total amount?")
    prompts = "".join("".join(c) for _, c in llm.calls)
    assert rec["answer_value"] == 30
    for secret in ("Ankit", "ravi@mail.com", "9316267914"):
        assert secret not in prompts
    assert "personal data (PII), values masked" in prompts
    from pda.generic_data import load_tables
    _, issues = load_tables(data)
    assert any(i["issue"].startswith("personal data columns: name, email, phone") for i in issues)
