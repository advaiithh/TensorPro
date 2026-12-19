"""Optional LangGraph orchestration for the agent (python -m pda.cli ask --graph).

The graph only re-wires the agent's existing steps; every decision is still made by the same functions in
agent.py, so answers, refusals and reason codes are identical to the plain Agent. What the graph adds:

* an explicit flow:  parse -> route -> refuse | clarify | answer
* human-in-the-loop clarification: with interactive=True the run pauses at a clarification (LangGraph
  interrupt), the user picks one interpretation, and the same run resumes to a fully verified answer
  (pandas + SQL crosscheck + fresh re-run), or a refusal with a reason code.
* a checkpointer (in memory by default, SQLite optional) so a paused run survives until it is resumed.

LangGraph is an optional dependency: pip install langgraph langgraph-checkpoint-sqlite
"""
from __future__ import annotations

import dataclasses
import sqlite3
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from pda import llm
from pda.agent import Agent
from pda.intents import ParseResult, parse


class State(TypedDict, total=False):
    text: str            # the question
    rec: dict            # the answer record being built (same shape as Agent records)
    res: dict            # ParseResult as a plain dict (so checkpoints can be serialised)
    choice: int | None   # index of the interpretation the user picked (interactive mode)


def _to_res(d: dict) -> ParseResult:
    return ParseResult(**d)


def build_graph(agent: Agent, interactive: bool = False):
    """Return an uncompiled StateGraph whose nodes call the agent's existing methods."""

    def parse_node(state: State) -> State:
        text = state["text"]
        res = parse(text)
        # same LLM fallback rule as Agent._answer
        if res.status == "refused" and res.reason_code == "UNSUPPORTED_QUESTION" and agent.use_llm:
            alt = llm.llm_parse(text)
            if alt is not None and alt.status == "answered":
                res = alt
        rec = state["rec"]
        rec["health"] = []
        return {"res": dataclasses.asdict(res), "rec": rec}

    def route(state: State) -> str:
        status = state["res"]["status"]
        if status == "refused":
            return "refuse"
        if status == "needs_clarification":
            return "clarify"
        return "answer"

    def refuse_node(state: State) -> State:
        res = state["res"]
        return {"rec": agent._refuse(state["rec"], res["reason_code"], message=res["message"])}

    def clarify_node(state: State) -> State:
        return {"rec": agent._clarify(state["rec"], _to_res(state["res"]))}

    def answer_node(state: State) -> State:
        return {"rec": agent._answered(state["rec"], _to_res(state["res"]))}

    def after_clarify(state: State) -> str:
        if interactive and state["rec"].get("conditional_answers"):
            return "ask_human"
        return END

    def ask_human_node(state: State) -> State:
        conds = state["rec"]["conditional_answers"]
        options = [c["label"] for c in conds]
        picked = interrupt({"question": state["text"], "message": state["rec"]["answer_text"], "options": options})
        return {"choice": _pick_index(picked, options)}

    def after_human(state: State) -> str:
        return "answer_chosen" if state.get("choice") is not None else END

    def answer_chosen_node(state: State) -> State:
        """Answer the interpretation the user picked, through the normal verified answer path."""
        res = _to_res(state["res"])
        label, assumption, intent, params = agent._conditional_specs(res)[state["choice"]]
        chosen = ParseResult(status="answered", intent=intent, params=params,
                             assumptions=list(res.assumptions or []) + [f"User chose: {label}. {assumption}"])
        rec = agent._blank(state["rec"]["id"], state["text"])
        return {"rec": agent._answered(rec, chosen)}

    g = StateGraph(State)
    g.add_node("parse", parse_node)
    g.add_node("refuse", refuse_node)
    g.add_node("clarify", clarify_node)
    g.add_node("answer", answer_node)
    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", route, {"refuse": "refuse", "clarify": "clarify", "answer": "answer"})
    g.add_edge("refuse", END)
    g.add_edge("answer", END)
    if interactive:
        g.add_node("ask_human", ask_human_node)
        g.add_node("answer_chosen", answer_chosen_node)
        g.add_conditional_edges("clarify", after_clarify, {"ask_human": "ask_human", END: END})
        g.add_conditional_edges("ask_human", after_human, {"answer_chosen": "answer_chosen", END: END})
        g.add_edge("answer_chosen", END)
    else:
        g.add_edge("clarify", END)
    return g


def _pick_index(picked: Any, options: list[str]) -> int | None:
    """Accept a 1-based number, a 0-based int, or the option label; anything else means 'no choice'."""
    if isinstance(picked, bool):
        return None
    if isinstance(picked, int):
        return picked if 0 <= picked < len(options) else None
    if isinstance(picked, str):
        s = picked.strip()
        if s.isdigit() and 1 <= int(s) <= len(options):
            return int(s) - 1
        for i, label in enumerate(options):
            if s.lower() == label.lower():
                return i
    return None


def sqlite_checkpointer(path: str):
    """A SQLite checkpointer so paused runs survive a restart (needs langgraph-checkpoint-sqlite)."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


class GraphAgent(Agent):
    """Drop-in Agent that runs the same steps through LangGraph.

    answer() / answer_batch() behave exactly like Agent. start() / resume() add pause-and-ask clarification.
    """

    def __init__(self, data_dir="data", answers_dir="answers", use_llm: bool = False, checkpointer=None):
        super().__init__(data_dir, answers_dir, use_llm=use_llm)
        self._plain = build_graph(self, interactive=False).compile()
        self._interactive = build_graph(self, interactive=True).compile(checkpointer=checkpointer or InMemorySaver())

    # Agent.answer() calls _answer() inside its own try/except and saves the record, so only this changes.
    def _answer(self, rec: dict, text: str) -> dict:
        return self._plain.invoke({"text": text, "rec": rec})["rec"]

    def start(self, question_text: str, thread_id: str, qid: str | None = None) -> dict:
        """Run until done or until a clarification is needed. Returns {record, waiting, options}."""
        qid = qid or self._next_id()
        rec = self._blank(qid, str(question_text))
        cfg = {"configurable": {"thread_id": thread_id}}
        return self._run(lambda: self._interactive.invoke({"text": str(question_text), "rec": rec}, cfg), rec, cfg)

    def resume(self, thread_id: str, choice) -> dict:
        """Continue a paused run with the user's choice (1-based number or option label)."""
        cfg = {"configurable": {"thread_id": thread_id}}
        rec = self._interactive.get_state(cfg).values.get("rec") or self._blank("Q000", "")
        return self._run(lambda: self._interactive.invoke(Command(resume=choice), cfg), rec, cfg)

    def _run(self, call, rec: dict, cfg: dict) -> dict:
        try:
            out = call()
        except Exception as exc:  # noqa: BLE001 - same last line of defence as Agent.answer
            rec = self._refuse(self._blank(rec["id"], rec["question"]), "EXECUTION_FAILED",
                               f"internal error: {type(exc).__name__}: {exc}")
            return {"record": self._save(rec), "waiting": False, "options": []}
        pending = out.get("__interrupt__") or []
        record = self._save(out["rec"])
        if pending:
            return {"record": record, "waiting": True, "options": list(pending[0].value["options"])}
        return {"record": record, "waiting": False, "options": []}
