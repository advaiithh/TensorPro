"""One command: generate data, profile, answer all questions, verify, score vs baseline, report."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from pda import config, profiler, report, stress, verifier
from pda.agent import Agent
from pda.cli import load_records
from pda.datagen import generate
from pda.questions import load_questions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress", action="store_true", help="also run a 3-seed stress test")
    args = ap.parse_args()
    data, answers = config.DATA_DIR, config.ANSWERS_DIR

    if not (data / "orders.csv").exists():
        print("1. Generating data ...")
        generate(data)
    print("2. Data Health Report")
    print(profiler.format_profile(profiler.profile(data)))

    print("3. Answering the evaluation questions ...")
    questions = load_questions(data)
    for old in answers.glob("Q*"):
        old.unlink()
    Agent(data, answers).answer_batch([(q["id"], q["text"]) for q in questions])

    print("4. Verifying (fresh re-runs + SQL crosscheck) ...")
    summary = verifier.verify_all(answers, data)
    invariants = verifier.check_invariants(data)
    bad_inv = [k for k, v in invariants.items() if not v["pass"]]

    print("5. Scoring against the oracle and the naive baseline ...")
    card = report.write_scorecard(data, load_records(answers))
    ours, naive = card["ours"], card["naive"]

    stress_result = None
    if args.stress:
        print("6. Stress test (3 seeds x mess 1.0, 2.0) ...")
        with tempfile.TemporaryDirectory() as tmp:
            stress_result = stress.run_stress([42, 43, 44], [1.0, 2.0], tmp, stress.DEFAULT_OUT)
        print(stress.format_stress(stress_result))
    report_path = report.write_report(data, answers)
    print(f"Report written to {Path(report_path)}")

    recs = load_records(answers)
    answered_ids = [i for i, r in recs.items() if r["status"] == "answered"]
    ver_ok = sum(1 for i in answered_ids if summary["results"][i]["verification"]["verified"] is True)
    n = ours["total"]
    failures = [i for i, _ in ours["failed"]] + list(card["missing"])
    ok = (not failures and summary["ok"] and not bad_inv
          and ver_ok == len(answered_ids) and summary["crosschecked"] == summary["answered"]
          and (stress_result is None or stress_result["ours_all_passed"]))
    if ok:
        print(f"ALL CHECKS PASSED ({ours['passed']}/{n} questions correct, {ver_ok}/{len(answered_ids)} "
              f"verified, {summary['crosschecked']}/{summary['answered']} crosschecked, "
              f"naive baseline {naive['passed']}/{n})")
        return 0
    print("CHECKS FAILED")
    print(f"failing questions: {failures}")
    print(f"verify failures: {summary['verify_failed']}, crosscheck failures: {summary['crosscheck_failed']}, "
          f"invariant failures: {bad_inv}")
    if stress_result is not None and not stress_result["ours_all_passed"]:
        print("stress: not every run passed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
