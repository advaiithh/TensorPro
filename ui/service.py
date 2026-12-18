"""Logic behind the web UI. Reads the existing project; writes only under ui_runs/. ASCII only."""
from __future__ import annotations

import copy
import csv
import difflib
import json
import math
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True  # never create __pycache__ inside the existing project

UI_DIR = Path(__file__).resolve().parent
ROOT = UI_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pda import config, hybrid, profiler, questions as Qmod, report, verifier  # noqa: E402
from pda.agent import Agent  # noqa: E402
from pda.baseline import NaiveAgent  # noqa: E402

DATA_DIR = config.DATA_DIR.resolve()
REPORTS_DIR = config.REPORTS_DIR.resolve()
RAW_FILES = ["customers.csv", "products.csv", "orders.csv", "fx_rates.csv", "payments.csv", "finance_summary.csv"]
RAW_LIMIT = 200

ISSUE_FILES = {
    "duplicate_order_rows": ["orders.csv"], "duplicate_customer_rows": ["customers.csv"],
    "non_normalized_status": ["orders.csv"], "missing_unit_price": ["orders.csv", "products.csv"],
    "missing_customer_id": ["orders.csv", "customers.csv"], "mixed_currencies": ["orders.csv", "fx_rates.csv"],
    "ambiguous_dates": ["orders.csv"], "mixed_weight_units": ["products.csv"],
    "missing_fx_months": ["fx_rates.csv", "orders.csv"], "payment_mismatch": ["payments.csv", "orders.csv"],
    "finance_conflicts": ["finance_summary.csv", "orders.csv"], "finance_missing_months": ["finance_summary.csv"],
    "poisoned_text_cells": ["products.csv"],
}


def clean_json(o):
    """Make numpy / pandas values JSON safe (NaN and inf become null)."""
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean_json(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, (pd.Timestamp, Path)):
        return str(o)
    if o is None or isinstance(o, (bool, int, str)):
        return o
    return str(o)


def inside(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


class Service:
    """All state of one UI server. Every write goes below runs_dir (ui_runs/)."""

    def __init__(self, runs_dir=None):
        self.runs_dir = Path(runs_dir or ROOT / "ui_runs").resolve()
        self.answers_dir = self.runs_dir / "answers"
        self.demo_dir = self.runs_dir / "demo" / "answers"
        self.tamper_dir = self.runs_dir / "tamper"
        self.live_dir = self.runs_dir / "live"
        self.lock = threading.Lock()  # guards agents (they number records from files)
        self._agent: Agent | None = None
        self._ai_agent: Agent | None = None
        self._demo_agent: Agent | None = None
        self._naive: NaiveAgent | None = None
        self._profile: dict | None = None
        self.records: dict[str, dict] = {}
        self.demo_records: dict[str, dict] = {}
        self.counter = 0
        self.live = {"state": "idle", "done": 0, "total": 0, "error": None, "started": None}

    # ---------- helpers ----------

    def _guard(self, path: Path) -> Path:
        if not inside(path, self.runs_dir):
            raise ValueError("refusing to write outside ui_runs")
        return path

    def agent(self) -> Agent:
        if self._agent is None:
            self._agent = Agent(data_dir=DATA_DIR, answers_dir=self._guard(self.answers_dir))
        return self._agent

    def ai_agent(self) -> Agent:
        """Same agent, plus the local-LLM fallback for questions the rules cannot map."""
        if self._ai_agent is None:
            self._ai_agent = Agent(data_dir=DATA_DIR, answers_dir=self._guard(self.answers_dir), use_hybrid=True)
        return self._ai_agent

    @staticmethod
    def ai_status() -> dict:
        client = hybrid.OllamaClient()
        ok, why = client.available()
        return {"available": ok, "model": client.model, "why": why}

    def naive(self) -> NaiveAgent:
        if self._naive is None:
            self._naive = NaiveAgent(DATA_DIR)
        return self._naive

    @staticmethod
    def read_script(path) -> str | None:
        if not path:
            return None
        try:
            return verifier.resolve(path).read_text(encoding="utf-8")
        except OSError:
            return None

    # ---------- examples ----------

    def examples(self) -> dict:
        pick = {
            "Basic": ["Q001", "Q006", "Q010", "Q012", "Q013", "Q015", "Q043"],
            "Trap questions (refusals)": ["Q032", "Q033", "Q035", "Q036", "Q049", "Q050", "Q051", "Q052"],
            "Ambiguous": ["Q038", "Q039", "Q040", "Q041", "Q042"],
            "Messy data": ["Q024", "Q027", "Q028", "Q029", "Q030", "Q031", "Q037", "Q048"],
        }
        by_id = {q["id"]: q for q in Qmod.QUESTIONS}
        return {"groups": [{"name": n, "questions": [{"id": i, "text": by_id[i]["text"]} for i in ids]}
                           for n, ids in pick.items()]}

    # ---------- ask ----------

    def ask(self, text: str, compare: bool = False, ai: bool = False) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("Please type a question.")
        if len(text) > 500:
            raise ValueError("Question is too long (500 characters at most).")
        t0 = time.time()
        with self.lock:
            agent = self.ai_agent() if ai else self.agent()
            if self.counter == 0:
                nums = [int(m.group(1)) for f in self.answers_dir.glob("A*.json")
                        if (m := re.match(r"A(\d+)$", f.stem))]
                self.counter = max(nums) if nums else 0
            self.counter += 1
            qid = f"A{self.counter:03d}"
            rec = agent.answer(text, qid)
            self.records[qid] = rec
            naive = None
            if compare:
                try:
                    naive = self.naive().answer(text)
                except Exception as exc:  # noqa: BLE001 - the naive agent must not break the page
                    naive = {"status": "error", "answer_value": None, "error": str(exc)}
        return clean_json({
            "record": rec, "elapsed": round(time.time() - t0, 2),
            "pandas_code": self.read_script(rec.get("code_path")), "sql_code": self.read_script(rec.get("sql_code_path")),
            "naive": naive,
            "naive_label": "a naive baseline that imitates common mistakes (not a real LLM)" if compare else None})

    def rerun(self, qid: str, kind: str) -> dict:
        rec = self.records.get(qid)
        if rec is None:
            raise ValueError("Unknown record id (ask the question first).")
        path = rec.get("sql_code_path" if kind == "sql" else "code_path")
        if kind not in ("pandas", "sql") or not path:
            raise ValueError("This answer has no such script.")
        script = verifier.resolve(path)
        if not inside(script, self.runs_dir):
            raise ValueError("Script is outside ui_runs.")
        t0 = time.time()
        res = verifier._fresh_run(script, DATA_DIR)  # fresh process, other working directory
        claimed = rec.get("answer_value")
        return clean_json({
            "ok": res["ok"], "value": res["value"], "unit": res["unit"], "claimed": claimed,
            "match": bool(res["ok"] and verifier.values_equal(res["value"], claimed, rec.get("unit"))),
            "error": None if res["ok"] else res["details"].get("error"), "seconds": round(time.time() - t0, 2)})

    # ---------- health and raw data ----------

    def health(self) -> dict:
        with self.lock:
            if self._profile is None:
                self._profile = profiler.profile(DATA_DIR)
            prof = self._profile
        order = {"high": 0, "medium": 1, "low": 2}
        rows = []
        for name, v in prof.items():
            rows.append({"issue": name, "count": v["count"], "severity": v["severity"],
                         "description": v["description"], "how_handled": v["how_handled"],
                         "affects": v.get("affects", []), "files": ISSUE_FILES.get(name, [])})
        rows.sort(key=lambda r: (order.get(r["severity"], 3), -r["count"], r["issue"]))
        return clean_json({"issues": rows})

    def raw_files(self) -> dict:
        return {"files": RAW_FILES}

    def raw(self, name: str) -> dict:
        if name not in RAW_FILES:  # whitelist: no paths, no other names
            raise PermissionError("File not allowed.")
        path = DATA_DIR / name
        rows, total, header = [], 0, []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
            for row in reader:
                total += 1
                if total <= RAW_LIMIT:
                    rows.append(row)
        return {"file": name, "columns": header, "rows": rows, "total_rows": total, "shown": len(rows)}

    # ---------- scoreboard ----------

    @staticmethod
    def _read_json(path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def scoreboard(self) -> dict:
        saved = self._read_json(REPORTS_DIR / "scorecard.json")
        live = self._read_json(self.live_dir / "scorecard.json")
        return clean_json({"saved": saved, "live": live, "stress": self._read_json(REPORTS_DIR / "stress.json"),
                           "job": self.live_status()})

    def live_status(self) -> dict:
        j = dict(self.live)
        if j.get("started"):
            j["elapsed"] = round(time.time() - j["started"], 1)
        return j

    def live_start(self) -> dict:
        with self.lock:
            if self.live["state"] == "running":
                return {"started": False, "job": self.live_status()}
            self.live = {"state": "running", "done": 0, "total": 0, "error": None, "started": time.time()}
        threading.Thread(target=self._live_job, daemon=True).start()
        return {"started": True, "job": self.live_status()}

    def _live_job(self) -> None:
        try:
            ans = self._guard(self.live_dir / "answers")
            if ans.exists():
                shutil.rmtree(ans)
            qs = Qmod.load_questions(DATA_DIR)
            agent = Agent(data_dir=DATA_DIR, answers_dir=ans)
            agent.profile()  # computed once before threads start, like answer_batch
            self.live["total"] = len(qs)

            def one(q):
                r = agent.answer(q["text"], q["id"])
                self.live["done"] += 1
                return r

            with ThreadPoolExecutor(max_workers=config.workers()) as pool:
                recs = list(pool.map(one, qs))
            card = report.scorecard(DATA_DIR, {r["id"]: r for r in recs})
            card = clean_json(card)
            self._guard(self.live_dir / "scorecard.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
            self.live["state"] = "done"
        except Exception as exc:  # noqa: BLE001 - report to the page, keep the server alive
            self.live["state"] = "error"
            self.live["error"] = f"{type(exc).__name__}: {exc}"

    # ---------- verifier demo ----------

    @staticmethod
    def mutations(params) -> list[tuple[str, object]]:
        """Possible single-value tamperings of a params dict: (description, new params)."""
        out: list[tuple[str, object]] = []
        cyc = {"country": config.COUNTRIES, "category": config.CATEGORIES, "segment": config.SEGMENTS}

        def walk(node, path):
            if isinstance(node, dict):
                for k in sorted(node):
                    walk(node[k], path + [k])
                return
            if node is None or not path:
                return
            k = path[-1]
            new = None
            if k == "year" and node in (2024, 2025):
                new = 2024 if node == 2025 else 2025
            elif k == "q" and isinstance(node, int):
                new = node % 4 + 1
            elif k == "month" and isinstance(node, int):
                new = node % 12 + 1
            elif k == "month" and isinstance(node, str) and re.match(r"^\d{4}-\d\d$", node):
                new = node[:5] + f"{int(node[5:]) % 12 + 1:02d}"
            elif k == "n" and isinstance(node, int):
                new = node + 1
            elif k in cyc and node in cyc[k]:
                lst = cyc[k]
                new = lst[(lst.index(node) + 1) % len(lst)]
            elif k == "metric" and node in ("revenue", "units"):
                new = "units" if node == "revenue" else "revenue"
            elif k == "status" and isinstance(node, str):
                new = "refunded" if node != "refunded" else "completed"
            elif k == "currency" and node in ("USD", "EUR"):
                new = "EUR" if node == "USD" else "USD"
            if new is not None:
                p = copy.deepcopy(params)
                cur = p
                for key in path[:-1]:
                    cur = cur[key]
                cur[k] = new
                out.append((f"changed {'.'.join(path)}: {node!r} -> {new!r}", p))

        walk(params, [])
        return out

    def demo_candidates(self) -> dict:
        items = [{"id": q["id"], "text": q["text"]} for q in Qmod.QUESTIONS
                 if q["expected_status"] == "answered" and q["params"] and self.mutations(q["params"])]
        return {"questions": items}

    def demo_run(self, qid: str) -> dict:
        q = next((x for x in Qmod.QUESTIONS if x["id"] == qid and x["expected_status"] == "answered"), None)
        if q is None or not q["params"]:
            raise ValueError("Pick one of the listed answered questions.")
        with self.lock:
            if self._demo_agent is None:
                self._demo_agent = Agent(data_dir=DATA_DIR, answers_dir=self._guard(self.demo_dir))
            rec = self.demo_records.get(qid)
            if rec is None:
                rec = self._demo_agent.answer(q["text"], qid)
                self.demo_records[qid] = rec
        if rec["status"] != "answered":
            raise ValueError(f"The agent did not answer this question ({rec.get('reason_code')}).")
        original = verifier.resolve(rec["code_path"])
        text = original.read_text(encoding="utf-8")
        step1 = verifier.verify_record(rec, DATA_DIR)
        m = re.search(r'^PARAMS_JSON = (".*")$', text, re.M)
        if not m:
            raise ValueError("Could not find the parameter line in the generated script.")
        params = json.loads(json.loads(m.group(1)))
        self._guard(self.tamper_dir).mkdir(parents=True, exist_ok=True)
        chosen = None
        for desc, new in self.mutations(params):
            new_line = "PARAMS_JSON = " + json.dumps(json.dumps(new, sort_keys=True))
            tampered = text[:m.start()] + new_line + text[m.end():]
            tpath = self._guard(self.tamper_dir / f"{qid}.py")
            tpath.write_text(tampered, encoding="utf-8")
            trec = dict(rec, code_path=str(tpath))
            ver = verifier.verify_record(trec, DATA_DIR)
            chosen = (desc, tampered, tpath, ver)
            if ver["verified"] is False:
                break  # the tamper changed the number: this is the demonstration
        if chosen is None:
            raise ValueError("No tamperable value in this script.")
        desc, tampered, tpath, ver = chosen
        sql_value = (rec.get("crosscheck") or {}).get("sql_value")
        diff = [ln.rstrip("\n") for ln in difflib.unified_diff(
            text.splitlines(), tampered.splitlines(), "original script", "tampered copy", n=0, lineterm="")]
        return clean_json({
            "question": q["text"], "claimed_value": rec["answer_value"], "unit": rec["unit"],
            "step1": {"verified": step1["verified"], "reproduced_value": step1["reproduced_value"],
                      "message": step1["message"], "script": str(original.name)},
            "step2": {"description": desc, "verified": ver["verified"], "reproduced_value": ver["reproduced_value"],
                      "message": ver["message"], "tampered_copy": f"ui_runs/tamper/{tpath.name}",
                      "sql_value": sql_value,
                      "sql_disagrees": (not verifier.values_equal(sql_value, ver["reproduced_value"], rec["unit"]))
                      if ver["reproduced_value"] is not None else None},
            "diff": diff, "original_untouched": True})
