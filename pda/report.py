"""Self-contained HTML report (inline CSS only) plus scorecard JSON."""
from __future__ import annotations

import html
import json
from pathlib import Path

from pda import config, profiler
from pda.baseline import NaiveAgent
from pda.questions import load_questions, summarize
from pda.reasons import REASONS
from pda.verifier import resolve

CSS = """body{font-family:Arial,sans-serif;margin:24px;color:#222}h1,h2{color:#12355b}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #bbb;padding:4px 8px;text-align:left;font-size:13px}
th{background:#e8eef5}details{border:1px solid #ccc;margin:6px 0;padding:6px}summary{cursor:pointer;font-weight:bold}
pre{background:#f4f4f4;padding:8px;overflow:auto;font-size:12px;max-height:320px}
.answered{color:#17692f}.refused{color:#a02020}.needs_clarification{color:#8a5a00}"""


def e(x) -> str:
    return html.escape(str(x), quote=True)


def table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def read_script(path) -> str:
    try:
        return resolve(path).read_text(encoding="utf-8")
    except OSError:
        return "(script not found)"


def scorecard(data_dir, records: dict) -> dict:
    """Ours vs naive baseline on the evaluation set."""
    questions = load_questions(data_dir)
    naive_agent = NaiveAgent(data_dir)
    naive = {q["id"]: naive_agent.answer(q["text"]) for q in questions}
    missing = [q["id"] for q in questions if q["id"] not in records]
    ours = {q["id"]: records.get(q["id"], {"status": "missing"}) for q in questions}
    per_question = []
    for q in questions:
        from pda.questions import score_question

        ok, why = score_question(q, ours[q["id"]])
        nok, _ = score_question(q, naive[q["id"]])
        per_question.append({"id": q["id"], "text": q["text"], "expected_status": q["expected_status"],
                             "ours_status": ours[q["id"]].get("status"), "ours_pass": ok, "why": why,
                             "naive_pass": nok})
    return {"ours": summarize(questions, ours), "naive": summarize(questions, naive), "per_question": per_question,
            "missing": missing}


def write_scorecard(data_dir, records: dict, path=None) -> dict:
    card = scorecard(data_dir, records)
    out = Path(path or config.REPORTS_DIR / "scorecard.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    return card


def build_html(data_dir, records: dict, card: dict, stress: dict | None = None) -> str:
    prof = profiler.profile(data_dir)
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>Proof-Carrying Data Analyst</title>"
             f"<style>{CSS}</style></head><body><h1>Proof-Carrying Data Analyst - report</h1>"]
    parts.append("<h2>1. Data Health Report</h2>")
    parts.append(table(["issue", "count", "severity", "how handled", "description"],
                       [[k, v["count"], v["severity"], v["how_handled"], v["description"]]
                        for k, v in sorted(prof.items())]))
    o, n = card["ours"], card["naive"]
    parts.append("<h2>2. Scorecard (ours vs naive baseline)</h2>")
    pct = lambda x: "n/a" if x is None else f"{x:.2%}"  # noqa: E731
    parts.append(table(["metric", "ours", "naive baseline"], [
        ["questions passed", f"{o['passed']}/{o['total']}", f"{n['passed']}/{n['total']}"],
        ["false-confident answers", o["false_confident"], n["false_confident"]],
        ["refusal precision", pct(o["refusal_precision"]), pct(n["refusal_precision"])],
        ["refusal recall", pct(o["refusal_recall"]), pct(n["refusal_recall"])],
        ["answerable questions correct", f"{o['answered_correct']}/{o['answerable']}",
         f"{n['answered_correct']}/{n['answerable']}"]]))
    parts.append("<p>The naive baseline is a deterministic imitation of common agent mistakes, not a real LLM.</p>")
    counts: dict[str, int] = {}
    for r in records.values():
        if r.get("reason_code"):
            counts[r["reason_code"]] = counts.get(r["reason_code"], 0) + 1
    parts.append("<h2>3. Refusal Taxonomy</h2>")
    parts.append(table(["reason code", "status", "times used", "remedy"],
                       [[c, REASONS[c]["status"], counts.get(c, 0), REASONS[c]["remedy"]] for c in sorted(REASONS)]))
    if stress:
        parts.append("<h2>4. Stress results</h2>")
        parts.append(table(["seed", "mess", "ours", "naive", "naive false-confident", "crosscheck disagreements",
                            "verification failures"],
                           [[r["seed"], r["mess_scale"], f"{r['ours_passed']}/{r['total']}",
                             f"{r['naive_passed']}/{r['total']}", r["naive_false_confident"],
                             r["crosscheck_disagreements"], r["verification_failures"]] for r in stress["runs"]]))
    parts.append("<h2>5. Questions</h2>")
    for qid in sorted(records):
        parts.append(question_block(records[qid]))
    parts.append("</body></html>")
    return "".join(parts)


def question_block(r: dict) -> str:
    st = r.get("status", "")
    out = [f"<details><summary>{e(r.get('id'))}: {e(r.get('question'))} - <span class='{e(st)}'>{e(st)}</span>"
           f"</summary><p><b>Answer:</b> {e(r.get('answer_text'))}</p>"]
    if r.get("reason_code"):
        out.append(f"<p><b>Reason:</b> {e(r['reason_code'])}<br><b>Remedy:</b> {e(r.get('remedy'))}</p>")
    if r.get("assumptions"):
        out.append("<b>Assumptions</b><ul>" + "".join(f"<li>{e(a)}</li>" for a in r["assumptions"]) + "</ul>")
    if r.get("alternatives"):
        out.append(table(["alternative reading", "value"], [[a["label"], a["value"]] for a in r["alternatives"]]))
    if r.get("conditional_answers"):
        out.append(table(["interpretation", "assumption", "value", "verified"],
                         [[c["label"], c["assumption"], c["value"], c["verified"]] for c in r["conditional_answers"]]))
    if r.get("health"):
        out.append(table(["health issue", "count", "severity", "how handled"],
                         [[h["issue"], h["count"], h["severity"], h["how_handled"]] for h in r["health"]]))
    if r.get("caveats"):
        out.append(f"<p><b>Caveats:</b> {e(json.dumps(r['caveats'], sort_keys=True))}</p>")
    out.append(f"<p><b>Verification:</b> {e(r.get('verification', {}).get('message'))}<br>"
               f"<b>Crosscheck:</b> {e(r.get('crosscheck', {}).get('message'))}</p>")
    for label, key in (("pandas script", "code_path"), ("SQL script", "sql_code_path")):
        if r.get(key):
            out.append(f"<b>{label}</b> ({e(r[key])})<pre>{e(read_script(r[key]))}</pre>")
    out.append("</details>")
    return "".join(out)


def write_report(data_dir, answers_dir, out_path=None, stress_path=None) -> Path:
    """Write reports/report.html from the records in answers_dir."""
    from pda.verifier import _load_records

    records = {r["id"]: r for r in _load_records(answers_dir) if str(r["id"]).startswith("Q")}
    card = write_scorecard(data_dir, records)
    sp = Path(stress_path or config.REPORTS_DIR / "stress.json")
    stress = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
    out = Path(out_path or config.REPORTS_DIR / "report.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(data_dir, records, card, stress), encoding="utf-8")
    return out
