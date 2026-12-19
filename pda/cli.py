"""Command line interface: python -m pda.cli <command>."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from pda import config, profiler, report, stress, verifier
from pda.agent import Agent
from pda.baseline import NaiveAgent
from pda.datagen import generate
from pda.questions import load_questions, score_question, summarize


def ascii_safe(text) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


def out(text="") -> None:
    print(ascii_safe(text))


def ensure_data(data_dir) -> None:
    if not (data_dir / "orders.csv").exists():
        generate(data_dir)


def show_record(r: dict) -> None:
    """Print an answer record in plain ASCII."""
    out(f"[{r['id']}] {r['question']}")
    out(f"Status: {r['status']}   Confidence: {r['confidence']}")
    out(f"Answer: {r['answer_text']}")
    if r.get("reason_code"):
        out(f"Reason code: {r['reason_code']}")
        out(f"Remedy: {r['remedy']}")
    for title, key in (("Assumptions", "assumptions"), ("Data quality notes", "data_quality_notes")):
        if r.get(key):
            out(f"{title}:")
            for a in r[key]:
                out(f"  - {a}")
    if r.get("alternatives"):
        out("Alternative readings:")
        for a in r["alternatives"]:
            out(f"  - {a['label']}: {a['value']}")
    if r.get("conditional_answers"):
        out("Conditional answers:")
        for c in r["conditional_answers"]:
            out(f"  - {c['label']}: {c['value']} [{'verified' if c['verified'] else 'NOT verified'}] "
                f"({c['assumption']}) code: {c['code_path']}")
    if r.get("health"):
        out("Data health items touching this answer:")
        for h in r["health"]:
            out(f"  - {h['issue']}: {h['count']} ({h['severity']}) handled by {h['how_handled']}")
    if r.get("caveats"):
        out(f"Caveats: {json.dumps(r['caveats'], sort_keys=True)}")
    if r.get("code_path"):
        out(f"pandas script: {r['code_path']}")
        out(f"SQL script:    {r['sql_code_path']}")
    out(f"Verification: {r['verification']['message']}")
    out(f"Crosscheck:   {r['crosscheck']['message']}")
    if r.get("ai_trace"):
        out(f"AI agent steps ({r.get('engine')}):")
        for step in r["ai_trace"]:
            out(f"  - {step}")


def cmd_generate(a) -> int:
    generate(a.data_dir, seed=a.seed, mess_scale=a.mess)
    out(f"Generated data in {a.data_dir} (seed {a.seed}, mess {a.mess})")
    return 0


def cmd_profile(a) -> int:
    ensure_data(a.data_dir)
    out(profiler.format_profile(profiler.profile(a.data_dir)))
    return 0


def make_agent(a, **kw):
    """Plain Agent by default; GraphAgent (LangGraph) only when --graph is given."""
    if getattr(a, "graph", False):
        from pda.graph import GraphAgent  # optional dependency, imported only when asked for

        return GraphAgent(a.data_dir, a.answers_dir, **kw)
    return Agent(a.data_dir, a.answers_dir, **kw)


def cmd_ask(a) -> int:
    ensure_data(a.data_dir)
    if getattr(a, "graph", False) and a.hybrid:
        out("--graph and --hybrid cannot be combined yet (the LangGraph flow runs the rule-based path only).")
        return 2
    if getattr(a, "interactive", False):
        return ask_interactive(a)
    kw = {"use_llm": a.llm, **({"use_hybrid": True} if a.hybrid else {})}
    show_record(make_agent(a, **kw).answer(a.question))
    return 0


def ask_interactive(a) -> int:
    """--graph --interactive: pause at a clarification, ask the user, resume the same run."""
    from pda.graph import GraphAgent

    agent = GraphAgent(a.data_dir, a.answers_dir, use_llm=a.llm)
    step = agent.start(a.question, thread_id="cli")
    while step["waiting"]:
        out(step["record"]["answer_text"])
        for i, label in enumerate(step["options"], start=1):
            out(f"  {i}. {label}")
        try:
            choice = input("Pick an option (number or label, empty to stop): ").strip()
        except EOFError:
            choice = ""
        if not choice:
            break
        step = agent.resume("cli", choice)
    show_record(step["record"])
    return 0


def cmd_batch(a) -> int:
    ensure_data(a.data_dir)
    questions = load_questions(a.data_dir)
    recs = make_agent(a).answer_batch([(q["id"], q["text"]) for q in questions])
    for r in recs:
        out(f"{r['id']} {r['status']:<20} {r['answer_text'][:90]}")
    return 0


def cmd_verify(a) -> int:
    summary = verifier.verify_all(a.answers_dir, a.data_dir)
    out(f"checked {summary['checked']} records: verified {summary['verified']}, "
        f"crosschecked {summary['crosschecked']} of {summary['answered']} answered")
    inv = verifier.check_invariants(a.data_dir)
    for name, r in inv.items():
        out(f"invariant {name}: {'PASS' if r['pass'] else 'FAIL'} ({r['message']})")
    ok = summary["ok"] and all(r["pass"] for r in inv.values())
    if summary["verify_failed"] or summary["crosscheck_failed"]:
        out(f"FAILED verify: {summary['verify_failed']} crosscheck: {summary['crosscheck_failed']}")
    return 0 if ok else 1


def load_records(answers_dir) -> dict:
    return {r["id"]: r for r in verifier._load_records(answers_dir) if str(r["id"]).startswith("Q")}


def cmd_score(a) -> int:
    records = load_records(a.answers_dir)
    card = report.write_scorecard(a.data_dir, records)
    for p in card["per_question"]:
        out(f"{p['id']} {'PASS' if p['ours_pass'] else 'FAIL'} (naive {'PASS' if p['naive_pass'] else 'FAIL'}) "
            f"{p['text']}" + ("" if p["ours_pass"] else f"  -> {p['why']}"))
    o, n = card["ours"], card["naive"]
    fmt = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
    out("")
    out(f"{'':28}{'OURS':>10}{'NAIVE':>10}")
    out(f"{'questions passed':28}{str(o['passed']) + '/' + str(o['total']):>10}{str(n['passed']) + '/' + str(n['total']):>10}")
    out(f"{'false-confident answers':28}{o['false_confident']:>10}{n['false_confident']:>10}")
    out(f"{'refusal precision':28}{fmt(o['refusal_precision']):>10}{fmt(n['refusal_precision']):>10}")
    out(f"{'refusal recall':28}{fmt(o['refusal_recall']):>10}{fmt(n['refusal_recall']):>10}")
    return 0 if o["passed"] == o["total"] and not card["missing"] else 1


def cmd_stress(a) -> int:
    scales = [float(x) for x in a.mess.split(",") if x.strip()]
    with tempfile.TemporaryDirectory() as tmp:
        result = stress.run_stress(range(config.SEED, config.SEED + a.seeds), scales, tmp, stress.DEFAULT_OUT)
    out(stress.format_stress(result))
    return 0 if result["ours_all_passed"] else 1


def cmd_report(a) -> int:
    path = report.write_report(a.data_dir, a.answers_dir)
    out(f"Wrote {path}")
    return 0


def cmd_repl(a) -> int:
    ensure_data(a.data_dir)
    agent = Agent(a.data_dir, a.answers_dir)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            return 0
        if line.lower() in ("quit", "exit"):
            return 0
        if line:
            show_record(agent.answer(line))


def cmd_ask_generic(a) -> int:
    from pda import generic, llm

    client = llm._make_client()
    if client is None:
        out("ask-generic needs ANTHROPIC_API_KEY and the anthropic package.")
        return 1
    show_record(generic.answer_generic(a.question, a.generic_dir, client, answers_dir=a.answers_dir))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pda", description="Proof-Carrying Data Analyst")
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--answers-dir", type=Path, default=config.ANSWERS_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--seed", type=int, default=config.SEED)
    g.add_argument("--mess", type=float, default=1.0)
    g.set_defaults(fn=cmd_generate)
    for name in ("profile", "health"):
        sub.add_parser(name).set_defaults(fn=cmd_profile)
    s = sub.add_parser("ask")
    s.add_argument("question")
    s.add_argument("--llm", action="store_true")
    s.add_argument("--hybrid", action="store_true",
                   help="if the rules cannot map the question, let a local Ollama model write pandas + SQL")
    s.add_argument("--graph", action="store_true", help="run through the LangGraph flow (needs langgraph)")
    s.add_argument("--interactive", action="store_true", help="with --graph: ask when a clarification is needed")
    s.set_defaults(fn=cmd_ask)
    b = sub.add_parser("batch")
    b.add_argument("--graph", action="store_true", help="run through the LangGraph flow (needs langgraph)")
    b.set_defaults(fn=cmd_batch)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    st = sub.add_parser("stress")
    st.add_argument("--seeds", type=int, default=5)
    st.add_argument("--mess", default="1.0,2.0")
    st.set_defaults(fn=cmd_stress)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    sub.add_parser("repl").set_defaults(fn=cmd_repl)
    ag = sub.add_parser("ask-generic")
    ag.add_argument("question")
    ag.add_argument("--data-dir", dest="generic_dir", required=True)
    ag.set_defaults(fn=cmd_ask_generic)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
