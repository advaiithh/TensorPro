"""Logic behind the web UI. Reads the existing project; writes only under ui_runs/. ASCII only."""
from __future__ import annotations

import copy
import csv
import difflib
import io
import json
import math
import re
import secrets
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

from pda import cleaning, config, hybrid, profiler, questions as Qmod, report, verifier  # noqa: E402
from pda.agent import Agent  # noqa: E402
from pda.baseline import NaiveAgent  # noqa: E402
from pda.generic_data import ID_LIKE, load_tables, snake  # noqa: E402

DATA_DIR = config.DATA_DIR.resolve()
REPORTS_DIR = config.REPORTS_DIR.resolve()
RAW_FILES = ["customers.csv", "products.csv", "orders.csv", "fx_rates.csv", "payments.csv", "finance_summary.csv"]
RAW_LIMIT = 200
REQUIRED_COLUMNS = {
    "orders.csv": ["order_id", "customer_id", "product_id", "quantity", "unit_price", "currency", "order_date",
                   "source_system", "status"],
    "customers.csv": ["customer_id", "name", "country", "segment", "signup_date"],
    "products.csv": ["product_id", "product_name", "category", "list_price_usd", "weight", "weight_unit"],
    "payments.csv": ["payment_id", "order_id", "amount", "currency", "paid_date", "method"],
    "fx_rates.csv": ["month", "currency", "usd_per_unit"],
    "finance_summary.csv": ["month", "reported_revenue_usd"],
}
MAX_UPLOAD_FILE_BYTES = 10_000_000
DATASET_RE = re.compile(r"[a-f0-9]{16}")
MAX_GENERIC_FILES = 10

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
        self.uploads_dir = self.runs_dir / "uploads"
        self.lock = threading.Lock()  # guards agents (they number records from files)
        self._plock = threading.Lock()  # guards profiles (kept apart so a long ask does not block the Health tab)
        self._agents: dict[tuple[str, bool], Agent] = {}
        self._demo_agent: Agent | None = None
        self._naives: dict[str, NaiveAgent] = {}
        self._profiles: dict[str, dict] = {}
        self.records: dict[str, dict] = {}
        self.record_data: dict[str, Path] = {}
        self.demo_records: dict[str, dict] = {}
        self.counter = 0
        self.live = {"state": "idle", "done": 0, "total": 0, "error": None, "started": None}

    # ---------- helpers ----------

    def _guard(self, path: Path) -> Path:
        if not inside(path, self.runs_dir):
            raise ValueError("refusing to write outside ui_runs")
        return path

    def dataset_dir(self, dataset: str | None) -> Path:
        """'demo' (or empty) is the built-in data; anything else must be an uploaded dataset id."""
        if not dataset or dataset == "demo":
            return DATA_DIR
        if not DATASET_RE.fullmatch(str(dataset)):
            raise ValueError("Unknown dataset.")
        d = self.uploads_dir / dataset / "data"
        if not (self.uploads_dir / dataset / "meta.json").is_file() or not d.is_dir():
            raise ValueError("Unknown dataset.")
        return d

    def is_generic(self, dataset: str | None) -> bool:
        """True for an upload in its own format (answered by the local AI only)."""
        if not dataset or dataset == "demo":
            return False
        self.dataset_dir(dataset)
        meta = self._read_json(self.uploads_dir / dataset / "meta.json") or {}
        return meta.get("format") == "generic"

    def agent(self, dataset: str | None = None, ai: bool = False) -> Agent:
        """One agent per (dataset, AI on/off); uploaded datasets keep their answers in their own folder."""
        key = (dataset or "demo", bool(ai))
        if key not in self._agents:
            data = self.dataset_dir(key[0])
            answers = self.answers_dir if key[0] == "demo" else self.uploads_dir / key[0] / "answers"
            generic = self.is_generic(key[0])
            self._agents[key] = Agent(data_dir=data, answers_dir=self._guard(answers), use_hybrid=key[1] or generic,
                                      generic=generic)
        return self._agents[key]

    @staticmethod
    def ai_status() -> dict:
        client = hybrid.OllamaClient()
        ok, why = client.available()
        return {"available": ok, "model": client.model, "why": why}

    def naive(self, dataset: str | None = None) -> NaiveAgent:
        key = dataset or "demo"
        if key not in self._naives:
            self._naives[key] = NaiveAgent(self.dataset_dir(key))
        return self._naives[key]

    @staticmethod
    def read_script(path) -> str | None:
        if not path:
            return None
        try:
            return verifier.resolve(path).read_text(encoding="utf-8")
        except OSError:
            return None

    # ---------- examples ----------

    def examples(self, dataset: str | None = None) -> dict:
        if self.is_generic(dataset):
            return {"groups": [{"name": "Suggested for your data (answered by the local AI)",
                                "questions": [{"id": f"G{i}", "text": t}
                                              for i, t in enumerate(self._suggest(dataset), start=1)]}]}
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

    def ask(self, text: str, compare: bool = False, ai: bool = False, dataset: str | None = None) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("Please type a question.")
        if len(text) > 500:
            raise ValueError("Question is too long (500 characters at most).")
        t0 = time.time()
        with self.lock:
            agent = self.agent(dataset, ai)
            if self.counter == 0:
                nums = [int(m.group(1)) for f in self.runs_dir.rglob("A*.json")
                        if (m := re.match(r"A(\d+)$", f.stem))]
                self.counter = max(nums) if nums else 0
            self.counter += 1
            qid = f"A{self.counter:03d}"
            rec = agent.answer(text, qid)
            self.records[qid] = rec
            self.record_data[qid] = agent.data_dir
            naive = None
            if compare and not self.is_generic(dataset):
                try:
                    naive = self.naive(dataset).answer(text)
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
        res = verifier._fresh_run(script, self.record_data.get(qid, DATA_DIR))  # fresh process, other cwd
        claimed = rec.get("answer_value")
        return clean_json({
            "ok": res["ok"], "value": res["value"], "unit": res["unit"], "claimed": claimed,
            "match": bool(res["ok"] and verifier.values_equal(res["value"], claimed, rec.get("unit"))),
            "error": None if res["ok"] else res["details"].get("error"), "seconds": round(time.time() - t0, 2)})

    # ---------- health and raw data ----------

    def health(self, dataset: str | None = None) -> dict:
        key = dataset or "demo"
        data = self.dataset_dir(key)
        with self._plock:
            if key not in self._profiles:
                self._profiles[key] = (self._generic_health(data) if self.is_generic(key)
                                       else self._health_rows(profiler.profile(data)))
            rows = self._profiles[key]
        return clean_json({"issues": rows})

    @staticmethod
    def _generic_health(data: Path) -> list[dict]:
        _, issues = load_tables(data)
        order = {"high": 0, "medium": 1, "low": 2}
        rows = [{"issue": i["issue"], "count": i["count"], "severity": i["severity"], "description": "",
                 "how_handled": i["how_handled"], "affects": [], "files": [i["file"]]} for i in issues]
        return sorted(rows, key=lambda r: (order.get(r["severity"], 3), -r["count"], r["issue"]))

    @staticmethod
    def _health_rows(prof: dict) -> list[dict]:
        order = {"high": 0, "medium": 1, "low": 2}
        rows = []
        for name, v in prof.items():
            rows.append({"issue": name, "count": v["count"], "severity": v["severity"],
                         "description": v["description"], "how_handled": v["how_handled"],
                         "affects": v.get("affects", []), "files": ISSUE_FILES.get(name, [])})
        rows.sort(key=lambda r: (order.get(r["severity"], 3), -r["count"], r["issue"]))
        return rows

    def raw_files(self, dataset: str | None = None) -> dict:
        if self.is_generic(dataset):
            return {"files": sorted(f.name for f in self.dataset_dir(dataset).glob("*.csv"))}
        return {"files": RAW_FILES}

    def raw(self, name: str, dataset: str | None = None) -> dict:
        if name not in self.raw_files(dataset)["files"]:  # whitelist: no paths, no other names
            raise PermissionError("File not allowed.")
        path = self.dataset_dir(dataset) / name
        rows, total, header = [], 0, []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
            for row in reader:
                total += 1
                if total <= RAW_LIMIT:
                    rows.append(row)
        return {"file": name, "columns": header, "rows": rows, "total_rows": total, "shown": len(rows)}

    # ---------- uploads ----------

    def datasets(self) -> dict:
        items = [{"id": "demo", "name": "Built-in demo data (generated, has an answer key)"}]
        for meta_path in sorted(self.uploads_dir.glob("*/meta.json")):
            m = self._read_json(meta_path)
            if m and DATASET_RE.fullmatch(str(m.get("id", ""))):
                kind = "any format, AI answers" if m.get("format") == "generic" else "demo format"
                items.append({"id": m["id"], "name": f"{m['name']} ({kind}, uploaded {m['created']})",
                              "format": m.get("format", "demo"), "warnings": m.get("warnings", [])})
        return {"datasets": items, "required": REQUIRED_COLUMNS, "max_mb": MAX_UPLOAD_FILE_BYTES // 1_000_000}

    @staticmethod
    def _check_files(files) -> None:
        """Names, sizes and header columns; raises ValueError listing every problem."""
        if not isinstance(files, dict) or not files:
            raise ValueError("Choose the six CSV files to upload.")
        unknown = sorted(set(files) - set(REQUIRED_COLUMNS))
        if unknown:
            raise ValueError(f"Unexpected file name(s): {', '.join(unknown)}. Expected: {', '.join(RAW_FILES)}.")
        missing = [f for f in RAW_FILES if f not in files]
        if missing:
            raise ValueError(f"Missing file(s): {', '.join(missing)}. All six files are needed.")
        problems = []
        for fname, text in files.items():
            if not isinstance(text, str):
                problems.append(f"{fname}: not a text file")
                continue
            if len(text.encode("utf-8")) > MAX_UPLOAD_FILE_BYTES:
                problems.append(f"{fname}: larger than {MAX_UPLOAD_FILE_BYTES // 1_000_000} MB")
                continue
            rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
            header = [c.strip() for c in (rows[0] if rows else [])]
            lacking = [c for c in REQUIRED_COLUMNS[fname] if c not in header]
            if lacking:
                problems.append(f"{fname}: missing column(s) {', '.join(lacking)}")
            elif len(rows) < 2:
                problems.append(f"{fname}: no data rows")
        if problems:
            raise ValueError("The files do not match the required format: " + "; ".join(problems) + ".")

    def upload(self, name: str, files) -> dict:
        """The six demo-format files get the rule-based path; any other CSV files the generic (AI) path."""
        if not isinstance(files, dict) or not files:
            raise ValueError("Choose at least one CSV file to upload.")
        demo_names = set(files) & set(REQUIRED_COLUMNS)
        if len(demo_names) >= 3 and set(files) != set(REQUIRED_COLUMNS):
            missing = [f for f in RAW_FILES if f not in files]
            raise ValueError(f"These look like the demo format, but file(s) are missing: {', '.join(missing)}. "
                             "Upload all six, or rename the files to use any-format mode.")
        if set(files) != set(REQUIRED_COLUMNS):
            return self.upload_generic(name, files)
        return self.upload_demo_format(name, files)

    def upload_generic(self, name: str, files) -> dict:
        """Any CSV files: names made safe, sizes and parsing checked, generic cleaning run once and reported."""
        if len(files) > MAX_GENERIC_FILES:
            raise ValueError(f"At most {MAX_GENERIC_FILES} files per upload.")
        safe, problems = {}, []
        for fname, text in files.items():
            base = Path(str(fname)).name
            if not base.lower().endswith(".csv"):
                problems.append(f"{base}: only .csv files are supported (save Excel sheets as CSV)")
                continue
            if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_UPLOAD_FILE_BYTES:
                problems.append(f"{base}: not text, or larger than {MAX_UPLOAD_FILE_BYTES // 1_000_000} MB")
                continue
            rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
            if len(rows) < 2 or not any(c.strip() for c in rows[0]):
                problems.append(f"{base}: needs a header row and at least one data row")
                continue
            safe_name = snake(base[:-4]) + ".csv"
            while safe_name in safe:
                safe_name = safe_name[:-4] + "_2.csv"
            safe[safe_name] = text.lstrip("\ufeff")
        if problems:
            raise ValueError("Some files could not be used: " + "; ".join(problems) + ".")
        ds = secrets.token_hex(8)
        base_dir = self._guard(self.uploads_dir / ds)
        data = base_dir / "data"
        data.mkdir(parents=True)
        try:
            for fname, text in safe.items():
                (data / fname).write_text(text, encoding="utf-8", newline="")
            try:
                tables, issues = load_tables(data)
            except Exception as exc:  # noqa: BLE001 - a file pandas cannot read is a format problem for the user
                raise ValueError(f"The files could not be read as CSV ({type(exc).__name__}: {exc}).") from exc
        except Exception:
            shutil.rmtree(base_dir, ignore_errors=True)
            raise
        warnings = [f"{i['file']}: {i['issue']} ({i['count']}) - {i['how_handled']}" for i in issues
                    if i["severity"] == "high"]
        meta = {"id": ds, "name": (name or "").strip()[:60] or "My data", "created": time.strftime("%Y-%m-%d %H:%M"),
                "format": "generic",
                "rows": {f"{t} rows": int(len(df)) for t, df in tables.items()},
                "tables": {t: list(map(str, df.columns)) for t, df in tables.items()},
                "date_range": None, "warnings": warnings}
        (base_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        with self._plock:
            self._profiles[ds] = self._generic_health(data)
        return clean_json(dict(meta, health=self._profiles[ds]))

    def _suggest(self, dataset: str) -> list[str]:
        """Example one-number questions built from the uploaded columns."""
        tables, _ = load_tables(self.dataset_dir(dataset))
        out = []
        for tname, df in list(tables.items())[:2]:
            label = tname.replace("_", " ")
            out.append(f"How many rows are in the {label} table?")
            for col in [c for c in df.columns if str(df[c].dtype).startswith(("float", "int"))][:3]:
                out.append(f"What is the average {col.replace('_', ' ')}?")
            cats = [c for c in df.columns if not ID_LIKE.search(c)
                    and str(df[c].dtype).startswith(("str", "object", "string"))
                    and 2 <= df[c].nunique() <= 12 and df[c].nunique() < df[c].notna().sum()]
            if cats:
                col = min(cats, key=lambda c: df[c].nunique())
                out.append(f"How many rows have {col.replace('_', ' ')} equal to {df[col].value_counts().index[0]}?")
            for col in [c for c in df.columns if str(df[c].dtype).startswith("datetime")][:1]:
                year = int(df[col].dropna().dt.year.mode().iloc[0]) if df[col].notna().any() else None
                if year:
                    out.append(f"How many rows have a {col.replace('_', ' ')} in {year}?")
        return out[:8]

    def upload_demo_format(self, name: str, files) -> dict:
        """Validate, store in a new workspace, clean once and profile. Nothing is kept if anything fails."""
        self._check_files(files)
        ds = secrets.token_hex(8)
        base = self._guard(self.uploads_dir / ds)
        data = base / "data"
        data.mkdir(parents=True)
        try:
            for fname, text in files.items():
                (data / fname).write_text(text.lstrip("\ufeff"), encoding="utf-8", newline="")
            try:
                clean = cleaning.load_clean(data)
                prof = profiler.profile(data)
            except Exception as exc:  # noqa: BLE001 - any cleaning failure is a format problem for the user
                raise ValueError(f"The files could not be cleaned ({type(exc).__name__}: {exc}). "
                                 "Compare the formats with the demo files on the Raw data tab.") from exc
            o = clean["orders"]
            if not len(o):
                raise ValueError("No usable orders after cleaning: check order_date formats and source_system "
                                 "values (US_SHOP = MM/DD/YYYY, EU_SHOP = DD/MM/YYYY, WEB = YYYY-MM-DD).")
            lo, hi = o["order_date"].min(), o["order_date"].max()
            if lo < pd.Timestamp(config.START_DATE) or hi > pd.Timestamp(config.END_DATE):
                raise ValueError(f"Order dates run from {lo:%Y-%m-%d} to {hi:%Y-%m-%d}; this version supports "
                                 f"{config.START_DATE} to {config.END_DATE} only.")
        except Exception:
            shutil.rmtree(base, ignore_errors=True)
            raise
        warnings = []
        for col, allowed, label in (("country", config.COUNTRIES, "Countries"),
                                    ("category", config.CATEGORIES, "Categories"),
                                    ("segment", config.SEGMENTS, "Segments")):
            extra = sorted(set(o[col].dropna().astype(str)) - set(allowed) - {"Unknown"})
            if extra:
                warnings.append(f"{label} {', '.join(extra[:8])} are not known to the rule-based parser; "
                                "questions that filter on them need the local AI switch.")
        warnings += [n for n in clean["notes"] if "dropped" in n or "unsupported" in n]
        meta = {"id": ds, "name": (name or "").strip()[:60] or "My data", "created": time.strftime("%Y-%m-%d %H:%M"),
                "format": "demo",
                "rows": {"orders (after cleaning)": int(len(o)), "customers": int(len(clean["customers"])),
                         "products": int(len(clean["products"])), "payments": int(len(clean["payments"]))},
                "date_range": [f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}"], "warnings": warnings}
        (base / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        with self._plock:
            self._profiles[ds] = self._health_rows(prof)
        return clean_json(dict(meta, health=self._profiles[ds]))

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
