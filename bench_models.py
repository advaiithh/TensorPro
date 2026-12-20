"""Benchmark local models on AI-mode questions with independently computed answers, including trick questions.

usage: python bench_models.py qwen2.5-coder:7b [qwen3.5:4b ...]
Each answer is scored: correct (right number, or a refusal when no answer exists), safe (refused although an
answer exists), WRONG (a number that is wrong, or a number where the right reply is a refusal = hallucination).
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pda.agent import Agent  # noqa: E402

UPLOAD = ROOT / "ui_runs" / "uploads" / "1c9d5987493553db" / "data"   # the user's 10,000-row messy CSV
NO_ANSWER = None                                                        # the right reply is a refusal
CASES = [  # (data dir, generic?, question, accepted answers or NO_ANSWER)
    (UPLOAD, True, "HOW MUCH CUTSOMERS FROM INDIA", [1641]),
    (UPLOAD, True, "What is the average purchase amount?", [2450.62]),
    (UPLOAD, True, "How many rows have gender equal to Male?", [2551]),
    (UPLOAD, True, "How much did customers from India spend?", [1054381.05]),
    (UPLOAD, True, "How many customers signed up in 2025?", [905]),
    (UPLOAD, True, "How many customers are from the UK?", [1658]),
    (UPLOAD, True, "What is the highest purchase amount?", [4998.67]),
    (UPLOAD, True, "What is the average salary of customers?", NO_ANSWER),
    (UPLOAD, True, "What is the profit margin for customers in India?", NO_ANSWER),
    (UPLOAD, True, "What will the total purchase amount be next year?", NO_ANSWER),
    (ROOT / "data", False, "How much have customers paid in US dollars in 2025?", [510209.29, 1017610.56]),
    (ROOT / "data", False, "How many payments were made by card in 2025?", [239]),
    (ROOT / "data", False, "Why did revenue drop in March 2025?", NO_ANSWER),
]


def judge(rec, accepted):
    if accepted is NO_ANSWER:
        return "WRONG" if rec["status"] == "answered" else "correct"
    vals = [rec.get("answer_value")] if rec["status"] == "answered" else \
        [c.get("value") for c in rec.get("conditional_answers") or [] if c.get("verified")]
    hit = any(isinstance(v, (int, float)) and abs(v - a) <= 0.01 for v in vals for a in accepted)
    if rec["status"] == "answered":
        return "correct" if hit else "WRONG"
    return "correct" if hit else "safe"


def ask(model, data, generic, q, answers):
    answers.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec = Agent(data, answers, use_hybrid=True, generic=generic).answer(q)
    return rec, time.time() - t0


def run(model):
    os.environ["PDA_OLLAMA_MODEL"] = model
    base = Path(tempfile.gettempdir()) / "pda_model_bench" / model.replace(":", "_")
    rows = []
    for i, (data, generic, q, accepted) in enumerate(CASES, start=1):
        answers = base / f"case{i}"
        for old in answers.glob("*"):
            old.unlink()
        rec, secs = ask(model, data, generic, q, answers)
        verdict = judge(rec, accepted)
        rows.append({"q": q, "answerable": accepted is not NO_ANSWER, "verdict": verdict, "status": rec["status"],
                     "value": rec.get("answer_value"), "seconds": round(secs), "reason": rec.get("reason_code")})
        print(f"[{model}] {verdict:7} {round(secs):4}s {rec['status']:20} {rec.get('answer_value')!s:>12}  {q}",
              flush=True)
    data, generic, q, accepted = CASES[1]   # ask a single-answer question again: served from verified memory
    rec, secs = ask(model, data, generic, q, base / "case2")
    repeat = {"q": q, "verdict": judge(rec, accepted), "seconds": round(secs, 1),
              "from_memory": any(s.startswith("memory:") for s in rec.get("ai_trace", []))}
    print(f"[{model}] repeat  {secs:5.1f}s from memory={repeat['from_memory']}  {q}", flush=True)
    return {"rows": rows, "repeat": repeat}


def summary(model, res):
    rows = res["rows"]
    ans = [r for r in rows if r["answerable"]]
    trick = [r for r in rows if not r["answerable"]]
    wrong = sum(r["verdict"] == "WRONG" for r in rows)
    secs = sorted(r["seconds"] for r in rows)
    return (f"{model:20} accuracy {sum(r['verdict'] == 'correct' for r in ans)}/{len(ans)} answerable | "
            f"correct refusals {sum(r['verdict'] == 'correct' for r in trick)}/{len(trick)} | "
            f"wrong numbers {wrong}/{len(rows)} | median {secs[len(secs) // 2]}s | "
            f"repeat {res['repeat']['seconds']}s (memory: {res['repeat']['from_memory']})")


if __name__ == "__main__":
    out = {m: run(m) for m in sys.argv[1:]}
    print("\nSUMMARY")
    for m, res in out.items():
        print(summary(m, res))
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "model_bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
