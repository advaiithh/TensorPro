"""D4: multi-seed / multi-fault-level evaluation of our agent against the naive baseline."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from pda import config
from pda.agent import Agent
from pda.baseline import NaiveAgent
from pda.datagen import generate
from pda.questions import load_questions, summarize


def run_one(seed: int, mess: float, work_dir) -> dict:
    """Generate data for (seed, mess), answer the full question set with both agents and score them."""
    run = Path(work_dir) / f"seed{seed}_mess{mess:g}"
    if run.exists():
        shutil.rmtree(run)
    data, answers = run / "data", run / "answers"
    generate(data, seed=seed, mess_scale=mess)
    questions = load_questions(data)
    ours = Agent(data_dir=data, answers_dir=answers).answer_batch([(q["id"], q["text"]) for q in questions])
    ours = {r["id"]: r for r in ours}
    naive_agent = NaiveAgent(data)
    naive = {q["id"]: naive_agent.answer(q["text"]) for q in questions}
    s_ours, s_naive = summarize(questions, ours), summarize(questions, naive)
    answered = [r for r in ours.values() if r["status"] == "answered"]
    return {
        "seed": seed, "mess_scale": mess, "total": len(questions),
        "ours_passed": s_ours["passed"], "naive_passed": s_naive["passed"],
        "ours_failed": [i for i, _ in s_ours["failed"]],
        "ours_false_confident": s_ours["false_confident"], "naive_false_confident": s_naive["false_confident"],
        "refusal_precision": s_ours["refusal_precision"], "refusal_recall": s_ours["refusal_recall"],
        "answered_correct": f"{s_ours['answered_correct']}/{s_ours['answerable']}",
        "crosscheck_disagreements": sum(1 for r in ours.values() if r.get("reason_code") == "CROSSCHECK_MISMATCH"),
        "verification_failures": sum(1 for r in ours.values() if r.get("reason_code") == "NOT_REPRODUCIBLE"),
        "answered": len(answered),
    }


def run_stress(seeds, mess_scales, work_dir, out_path=None) -> dict:
    """Run every (seed, mess_scale) combination; optionally write the JSON report."""
    runs = [run_one(int(s), float(m), work_dir) for s in seeds for m in mess_scales]
    result = {
        "runs": runs,
        "ours_all_passed": all(r["ours_passed"] == r["total"] for r in runs),
        "ours_total": sum(r["ours_passed"] for r in runs), "naive_total": sum(r["naive_passed"] for r in runs),
        "questions_total": sum(r["total"] for r in runs),
    }
    if out_path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def format_stress(result: dict) -> str:
    """ASCII table of a stress result."""
    head = f"{'seed':>5} {'mess':>5} {'ours':>7} {'naive':>7} {'false-conf(naive)':>18} {'xcheck':>7} {'verify':>7}"
    lines = [head, "-" * len(head)]
    for r in result["runs"]:
        lines.append(f"{r['seed']:>5} {r['mess_scale']:>5g} {r['ours_passed']:>3}/{r['total']:<3} "
                     f"{r['naive_passed']:>3}/{r['total']:<3} {r['naive_false_confident']:>18} "
                     f"{r['crosscheck_disagreements']:>7} {r['verification_failures']:>7}")
    lines.append(f"TOTAL ours {result['ours_total']}/{result['questions_total']}, "
                 f"naive {result['naive_total']}/{result['questions_total']}")
    return "\n".join(lines)


DEFAULT_OUT = config.REPORTS_DIR / "stress.json"
