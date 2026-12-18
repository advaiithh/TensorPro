"""Compare local models on AI-mode questions with independently computed answers.

usage: python bench_models.py qwen3.5:4b qwen2.5-coder:7b
Scores: correct (answered, value matches), safe (refused / needs clarification), WRONG (answered, value wrong).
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
CASES = [  # (data dir, generic?, question, accepted answers)
    (UPLOAD, True, "HOW MUCH CUTSOMERS FROM INDIA", [1641]),
    (UPLOAD, True, "What is the average purchase amount?", [2450.62]),
    (UPLOAD, True, "How many rows have gender equal to Male?", [2551]),
    (UPLOAD, True, "How much did customers from India spend?", [1054381.05]),
    (UPLOAD, True, "How many customers signed up in 2025?", [905]),
    (ROOT / "data", False, "How much have customers paid in US dollars in 2025?", [510209.29, 1017610.56]),
    (ROOT / "data", False, "How many payments were made by card in 2025?", [239]),
]


def judge(rec, accepted):
    vals = [rec.get("answer_value")] if rec["status"] == "answered" else \
        [c.get("value") for c in rec.get("conditional_answers") or [] if c.get("verified")]
    hit = any(isinstance(v, (int, float)) and abs(v - a) <= 0.01 for v in vals for a in accepted)
    if rec["status"] == "answered":
        return "correct" if hit else "WRONG"
    return "correct" if hit else "safe"


def run(model):
    os.environ["PDA_OLLAMA_MODEL"] = model
    rows = []
    base = Path(tempfile.gettempdir()) / "pda_model_bench" / model.replace(":", "_")
    for i, (data, generic, q, accepted) in enumerate(CASES, start=1):
        answers = base / f"case{i}"
        answers.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rec = Agent(data, answers, use_hybrid=True, generic=generic).answer(q)
        secs = time.time() - t0
        verdict = judge(rec, accepted)
        rows.append({"q": q, "verdict": verdict, "status": rec["status"], "value": rec.get("answer_value"),
                     "seconds": round(secs), "reason": rec.get("reason_code")})
        print(f"[{model}] {verdict:7} {round(secs):4}s {rec['status']:20} {rec.get('answer_value')!s:>12}  {q}", flush=True)
    return rows


if __name__ == "__main__":
    out = {m: run(m) for m in sys.argv[1:]}
    print("\nSUMMARY")
    for m, rows in out.items():
        n = {k: sum(r["verdict"] == k for r in rows) for k in ("correct", "safe", "WRONG")}
        print(f"{m:22} correct {n['correct']}/{len(rows)}  safe {n['safe']}  WRONG {n['WRONG']}  "
              f"median {sorted(r['seconds'] for r in rows)[len(rows) // 2]}s")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "model_bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
