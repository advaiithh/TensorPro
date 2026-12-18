# TensorPro: Project Audit

Audited: branch `hybrid-llm`, commit `aad9023` (2026-12-18). Everything below comes from reading the code and from
commands run during this audit. Numbers marked "measured" were produced on this laptop (Windows 11, Python 3.12.10,
pandas 3.1.2, numpy 2.5.5, pytest 9.2.0, Ollama 0.40.22 with `qwen3.5:4b`). No code was changed during the audit.

> **Status (branch `audit-fixes`):** fixed F1 (parser guard + "us" pronoun, 13 regression tests), F3 (cross-site
> POSTs refused, test added), F4 (file I/O blocked in AI code checks; OS sandbox still open), F5 (minimal env), F7/F8
> (unknown currency, invalid quantity), F11 (time budget), F13 (spinner), F14 (isolation test replaces the
> machine-specific manifest test), F15 (generated `ui_runs/` untracked), F16 (broken gitlink removed), F17 (pinned
> versions), F18 (GitHub Actions), F25 (payments normalized); F2 documented in the README. Open: F2 (true
> independence), F6, F9, F10, F12, F19-F24, F26.

---

## 1. Executive summary

- **Health score: 6 / 10.** The engineering is careful (typed modules, 232 passing tests, escaped HTML, CSP, a real
  answer key, bound SQL parameters). The weak spot is the gap between the project's promise and what it
  actually guarantees.
- **Top risk 1, 🔴 confident wrong answers from the parser.** 6 of 8 everyday phrasings probed were answered
  confidently with a different question's number. Examples:
  - "Show **us** the total revenue in 2025" gave US-only revenue: 252,323.12 instead of 1,070,425.86.
  - "...**excluding** Germany" gave *Germany's* revenue.
  - "orders **over $500**" gave all 870 orders, with confidence **high**.

  This contradicts the core claim "never returns a guessed number" (`pda/agent.py:256`).
- **Top risk 2, 🔴 the cross-check cannot catch risk 1 or cleaning bugs.** The pandas and SQL scripts share:
  - the same parsed intent,
  - the same `load_clean()` (`pda/codegen.py:22`, `pda/sqlgen.py:70`),
  - and even the pandas-computed FX column (`pda/sqlgen.py:16`).

  So "two independent implementations" only checks the final aggregation step.
- **Top risk 3, 🟠 the local web server runs requests from any website** (CSRF, confirmed with a probe). With the AI
  switch on, such a request makes the LLM write code that is then executed. The static checks on that code have
  gaps (`np.savetxt` and `np.loadtxt` pass).
- **Evaluation is self-graded:** the 53 questions and 30 paraphrases are the same set the parser was tuned on,
  with no held-out split, and the stress test reuses the same question texts on new data.
- **Repo hygiene:**
  - 222 of 278 tracked files (80%) are generated outputs in `ui_runs/`, carrying another machine's paths.
  - There is a broken submodule entry, `TensorPro/`.
  - The UI rewrites tracked files every time it is used.
- **Setup:**
  - No pinned dependencies and no Python version declared.
  - No CI.
  - One UI test fails on every machine except the original author's.
- **Hybrid LLM mode (new):**
  - It works (measured: 61 s, 134 s and 158 s per question).
  - It is correctly gated behind the rules and the cross-check.
  - It inherits risk 2 (both programs follow one model-written "reading").
  - It has no overall time budget.

---

## 2. Project overview and architecture

**What it is:** an analyst agent for business questions over messy multi-table CSV data (orders, customers,
products, payments, FX rates, finance summary). Every number ships with two re-runnable scripts (pandas and SQL).
The agent answers, asks for clarification, or refuses with one of 19 reason codes. Its audience is hackathon judges
and interviewers. As a product it would be a "trustworthy BI assistant" for non-technical users.

**Stack:**
- Python 3.12, pandas, numpy, sqlite3 (stdlib), pytest.
- A standard-library `http.server` UI with vanilla JS and CSS.
- Optional Ollama (`qwen3.5:4b`) for hybrid mode, and optional Anthropic for the old `--llm` / `ask-generic` modes.
- `requirements.txt` only gives lower bounds.

**Core flow (rules path):**

```mermaid
flowchart LR
    Q[Question] --> G[intents.check_text_guards<br/>cost / forecast / causal / currency / year / absent entity]
    G -->|refuse| R[Refusal + reason code + remedy]
    G --> P[intents.parse<br/>keyword scoring -> 17 intents + params]
    P -->|ambiguous| C[needs_clarification<br/>+ verified conditional answers]
    P -->|UNSUPPORTED_QUESTION and --hybrid| H[hybrid.HybridSolver<br/>Ollama: reading -> pandas + SQL<br/>repair on error, blind review on mismatch]
    P --> CG[codegen.build_script<br/>sqlgen.build_sql_script]
    CG --> S1[answers/Qnnn.py<br/>cleaning.py embedded + pandas]
    CG --> S2[answers/Qnnn_sql.py<br/>cleaning.py embedded + sqlite]
    S1 & S2 --> X[executor.run_many<br/>subprocess, 60 s timeout]
    H --> X
    X --> V[verifier.verify_record = fresh re-run<br/>verifier.verify_crosscheck = pandas vs SQL]
    V -->|agree| A[Answered record JSON<br/>+ assumptions, health, caveats]
    V -->|disagree| R
    D[(data/*.csv)] --> S1 & S2
    T[(data/_truth/*.csv)] --> O[oracle.py answer key] --> SC[report / stress / tests]
```

**Note:** both S1 and S2 call the same `load_clean()`. Independence starts *after* cleaning (see F2).

**Evaluation harness:**
- `datagen.py` plants traps and writes clean truth tables.
- `oracle.py` computes expected answers from the truth tables only (genuinely independent, which is good).
- `questions.py` holds 53 questions and 30 paraphrases with expectations.
- `baseline.py` is a naive imitation agent.
- `stress.py` runs seeds × mess levels.

**Install, run and test (measured this session):**

| Command | Result |
|---|---|
| `py -3.12 -m venv .venv` + `pip install -r requirements.txt` | Installed pandas 3.1.2 / numpy 2.5.5 (unpinned) |
| `python -m pytest -q` | **232 passed**, 1 deselected, 315.9 s |
| `python -m pytest -q -m slow` | 1 passed, 280 s (run on `main` before the hybrid change) |
| `python -m pytest -q ui/tests` | **13 passed, 1 failed** (`test_nothing_outside_ui_and_ui_runs_was_touched`, see F14) |
| `python run_demo.py --stress` | ALL CHECKS PASSED: 53/53, 37/37 verified, 37/37 cross-checked; stress 318/318 vs naive 19/318 |
| `python -m pda.cli ask --hybrid "..."` | Answered 510,209.29 in 61 s and 134 s; one live UI run refused after 158 s (pandas never ran) |

**AI/ML parts:**
- No training is involved.
- `llm.py` (Anthropic) maps a question onto the fixed intents.
- `generic.py` (Anthropic) has the model write 3 scripts for unknown CSVs and accepts an answer when 2 agree.
- `hybrid.py` (Ollama) states a reading, writes pandas and SQL separately, repairs from errors, does a blind
  review, and accepts an answer only on agreement.

**Unclear or half-built:**
- `generic.py` / `ask-generic` were only ever tested with a mock client.
- `llm.py` (the `--llm` flag) has never been run against a real API in this repo.
- `SPEC_v2.md` is referenced, but the original `SPEC.md` is absent (README "Decisions").
- The purpose of the `TensorPro/` gitlink is unknown.

---

## 3. Issues table

| # | Sev | File:Line | Issue | Fix | Effort |
|---|---|---|---|---|---|
| F1 | 🔴 | `pda/intents.py:34-37,164-170,237-243,341` | Keyword parser silently answers a different question ("us" pronoun becomes the US filter; "excluding", "per customer", "percentage", "over $500", "first half" and "paid by card" are ignored) | Refuse on unmodelled modifiers, make "us" context-sensitive, echo the reading | M |
| F2 | 🔴 | `pda/codegen.py:22,249`, `pda/sqlgen.py:16,70,240` | pandas and SQL share the parse, `load_clean()` and the FX column, so the cross-check cannot detect parse or cleaning errors | Raw-data SQL path or a second cleaning implementation; mutation tests; state the limit | L |
| F3 | 🟠 | `ui/server.py:58-66,76-85` | No Origin or Content-Type check: cross-site POSTs run `/api/ask` (with AI), `/api/live/start` and `/api/demo/run` (probe confirmed) | Require `application/json` and a same-origin `Origin` | S |
| F4 | 🟠 | `pda/hybrid.py:39-44,104-129` | AST denylist misses file I/O (`np.savetxt`, `np.loadtxt`, `np.save/load`, `pd.HDFStore` ...) | Allowlist of attribute names, plus OS sandbox (container / no network / read-only FS) | M |
| F5 | 🟠 | `pda/executor.py:13-16,27-30` | LLM-written scripts inherit the whole environment (API keys) and have no CPU/memory limits | Minimal env for generated code; Job Object / container limits | S–M |
| F6 | 🟠 | `pda/generic.py:109-116,131` | Generic mode executes LLM scripts with no static check and marks them `verified: True` without a fresh re-run | Reuse `hybrid.check_python`; run `verify_record`; label as agreement, not verification | S |
| F7 | 🟠 | `pda/cleaning.py:139-142` | Any currency other than EUR gets `usd_rate = 1.0` (a GBP order counted as dollars; probe confirmed) | Refuse or flag unknown currencies in the profiler and cleaning | S |
| F8 | 🟠 | `pda/cleaning.py:122` | One empty `quantity` cell makes `load_clean` raise, so every question fails (probe confirmed) | Coerce with `pd.to_numeric(errors="coerce")`, drop and report rows | S |
| F9 | 🟠 | `pda/questions.py:60,147`, `pda/stress.py:22-23` | Eval set = development set; stress reuses the same 53 texts; no held-out questions | Frozen held-out set written after a code freeze; report it separately | M |
| F10 | 🟡 | `ui/service.py:152-167,194-195,246-248,335` | One lock held for the whole `ask` (up to minutes in AI mode) blocks the Health, Live and Demo tabs | Per-agent locks; run AI asks as background jobs with polling | M |
| F11 | 🟡 | `pda/hybrid.py:66,337,353,364-391` | No total time or LLM-call budget: up to 21 calls × 600 s timeout per question | Deadline passed through the solver; cap calls; stream progress | S |
| F12 | 🟡 | `pda/hybrid.py:254-265`, `pda/agent.py:380-400` | Both AI programs implement the same model-written reading, so "agreement" inherits a misread (same as F2) | Show the reading prominently (done); optional second reading from a different model | M |
| F13 | 🟡 | `ui/static/app.css:50` | `.spinner-wrap{display:inline-flex}` overrides `[hidden]`: the spinner is always visible and the page looks busy when idle | `[hidden]{display:none!important}` | S |
| F14 | 🟡 | `ui/tests/test_ui.py:133-139`, `ui_runs/_manifest_before.json` | Manifest test compares against the original author's machine and fails everywhere else | Delete it, or build the manifest at test start | S |
| F15 | 🟡 | repo: `ui_runs/**` (222 files), `ui_runs/live/answers/Q001.py:310` | Generated outputs are committed with `C:\Users\yckin\...` paths; the UI rewrites tracked files on every use | Untrack `ui_runs/` outputs, add them to `.gitignore` | S |
| F16 | 🟡 | repo: `TensorPro` (mode 160000, no `.gitmodules`) | Broken submodule entry committed by accident | `git rm --cached TensorPro` | S |
| F17 | 🟡 | `requirements.txt:1-4` | Unpinned lower bounds; no Python version; tested combo pandas 3.1.2 not recorded | Lock file / exact pins; `python_requires` | S |
| F18 | 🟡 | repo root | No CI; tests only run by hand | GitHub Actions: pytest + `run_demo.py` | S |
| F19 | 🟡 | `config.py:28-31`, `intents.py:425-427` | Years 2024–2025, countries and categories hard-coded, so any new dataset is refused as `OUT_OF_RANGE` | Derive the range and entity lists from the loaded data | M |
| F20 | 🟢 | `ui/server.py:92-94` | 500 responses echo raw exception text (paths) to the client | Log server-side, return a generic message | S |
| F21 | 🟢 | `ui/server.py:32-33` | All request logging disabled; no audit trail of questions or AI runs | Structured log file (question, route, status, ms) | S |
| F22 | 🟢 | `ui/service.py:264-266` | `self.live["done"] += 1` from worker threads is not atomic (progress counter only) | Use a lock or `itertools.count` | S |
| F23 | 🟢 | `pda/generic.py:87`, `pda/cli.py:165` | `ask-generic` always uses id `G001` and overwrites the previous answer | Number like the agent does | S |
| F24 | 🟢 | `tests/test_agent.py:12,22` | Tests hard-code 53 records and 11 refusals, so any new question breaks unrelated tests | Derive the counts from `QUESTIONS` | S |
| F25 | 🟢 | `pda/cleaning.py:105-106` | Payment currency and date are not normalised like order fields (fine for generated data, fragile for real data) | Same `strip().upper()` and date parsing as orders | S |
| F26 | 🟢 | `pda/llm.py:46-53` | Broad `except` returns `None` with no logging, so API failures are invisible | Log the exception type | S |

---

## 4. Detailed findings

### F1 🔴 Parser answers questions it did not understand
`intents.parse` scores keywords (`intents.py:203-243`) and builds params from whatever entities it finds
(`intents.py:361-373`). Anything it does not model is ignored. Probe output (measured):

| Question | Parsed as | Answer given |
|---|---|---|
| Show **us** the total revenue in 2025 | revenue, filter country=US | 252,323.12 (true: 1,070,425.86) |
| Total revenue in 2025 **excluding** Germany | revenue, filter country=DE | 88,620.68 (Germany's own revenue) |
| **Average revenue per customer** in 2025 | total revenue | 1,070,425.86 |
| How many orders **over $500** in 2025 | order count, no filter | 870, confidence **high** |
| What **percentage** of revenue came from Germany | revenue, DE | an absolute amount, not a % |
| Revenue in the **first half** of 2025 | revenue, full year | full-year number |
| Revenue from orders **paid by credit card** | revenue, no filter | unfiltered number |

**Why it matters:** this is exactly the "confident wrong number" the project exists to prevent, and it passes
the verifier (F2). The README claims a "silent-drop guard" (D6), but it only covers known entity types
(`intents.py:253-297`), not negation, thresholds, ratios or per-entity averages.

**Partial mitigation already present:** the answer text echoes the scope ("country United States"), so an
attentive reader can notice.

**Fix (S/M):**

```python
# intents.py, inside parse() before scoring
UNMODELLED = re.compile(
    r"\b(excluding|except|without|other than|not in|apart from|per (customer|order|product)|"
    r"percent(age)?|share of|proportion|ratio|half|over|above|under|below|more than|less than|"
    r"at least|at most|paid (by|with|via))\b|\$\s?\d")
m = UNMODELLED.search(t)
if m:
    return _refuse("UNSUPPORTED_FILTER", f"the condition '{m.group(0)}' cannot be applied")

# _find_countries: treat "us" as a country only in a location context
if word == "us" and not re.search(r"\b(in|from|for|to|across)\s+(the\s+)?us\b", t2):
    continue
```

Run the paraphrase tests after this change, because words like "over" also appear in "growth over 2024".
Add every probe question above as a regression test with `expected_status="refused"`. With hybrid mode on, these
refusals become `UNSUPPORTED_QUESTION`-style hand-offs to the AI, which is the right place for them.

### F2 🔴 "Independent" implementations share most of the risk
Both generated scripts embed and call the same `load_clean()` (`codegen.py:249`, `sqlgen.py:240`; called at
`codegen.py:22` and `sqlgen.py:70`). The SQL side then sums `o.quantity * o.unit_price * o.usd_rate`
(`sqlgen.py:16`), where `usd_rate` was computed by pandas in `cleaning.py:140`. Both scripts are built from the
same `ParseResult`. What the cross-check actually verifies is that two aggregation queries over one cleaned
DataFrame agree. It cannot see a misparse (F1), a dedup bug, an FX bug or a date-format bug.

The ground-truth `oracle.py` *is* independent (it reads only `_truth/`), but it exists only for generated data.

**Fix:**
- **S, honest wording.** README and UI: "two independent aggregations over one cleaning pipeline; the parse is
  shared".
- **M, mutation tests.** Deliberately break `cleaning.py` and `intents.py` (drop the dedup, swap the date formats,
  mis-assign the country) and report how many mutations the cross-check catches. Expect low numbers for cleaning
  mutations, which turns a weakness into a measured, explained limit.
- **L, real independence.** Let the SQL script load the *raw* CSVs into sqlite and do dedup, status
  normalisation, date parsing and FX carry-forward in SQL:

```sql
-- sketch: dedup + FX in SQL from raw tables
WITH o AS (SELECT * FROM raw_orders GROUP BY TRIM(order_id)),           -- first-row semantics need ROW_NUMBER()
     r AS (SELECT month, CAST(usd_per_unit AS REAL) rate FROM raw_fx)
SELECT SUM(quantity * unit_price * COALESCE(r.rate, (SELECT rate FROM r r2 WHERE r2.month < o.m ORDER BY r2.month DESC LIMIT 1)))
FROM o LEFT JOIN r ON r.month = o.m WHERE LOWER(TRIM(status)) = 'completed' ...
```

### F3 🟠 CSRF on the local UI server
`_body` (`server.py:58-66`) parses any body as JSON regardless of `Content-Type`, and `_dispatch`
(`server.py:76-85`) checks only `Host`. A web page the user visits can send
`fetch("http://127.0.0.1:8765/api/ask", {method: "POST", body: '{"question":"...","ai":true}'})` as a
"simple request" (`text/plain`, no preflight). The browser sends `Host: 127.0.0.1:8765`, so the check passes.

The probe with `Origin: http://evil.example` and `Content-Type: text/plain` returned 200 and created record
`A034` (since deleted). The response is unreadable cross-origin, but the side effects happen: an LLM run and
script execution, a multi-minute CPU job (`/api/live/start`), and file writes.

```python
def _same_origin(self) -> bool:
    origin = self.headers.get("Origin")
    return origin is None or origin in (f"http://127.0.0.1:{self.server.server_port}",
                                        f"http://localhost:{self.server.server_port}")
# in _api, for POST:
if self.headers.get("Content-Type", "").split(";")[0] != "application/json" or not self._same_origin():
    raise PermissionError("Cross-site request refused.")
```

### F4 🟠 Static check on AI code is a denylist with holes
`check_python` (`hybrid.py:104-129`) blocks imports outside pandas/numpy/math/datetime/re, some builtins,
dunder attributes, and `read_*` / `to_*` methods. The probe showed `np.savetxt('x.txt', ...)` and
`np.loadtxt('C:/secret.txt')` pass. So do `np.save`, `np.load`, `np.fromfile`, `np.memmap`, `pd.HDFStore` and
`pd.ExcelWriter`. A denylist can't be complete.

**Fix:**
- **S.** Switch attribute checks to an allowlist of DataFrame, Series and numpy reductions the prompts actually
  need. Reject any string literal containing a path separator.
- **M.** Run generated code in an OS sandbox: a Docker container with `--network none --read-only
  --memory 512m`, mounting only the data folder read-only. Treat the AST check as defence in depth.

### F5 🟠 Generated code inherits secrets and has no resource limits
`executor._env` (`executor.py:13-16`) copies `os.environ` (including `ANTHROPIC_API_KEY` if set) into every
generated script. `run_script` (`executor.py:27-30`) enforces only a 60 s timeout, with no memory cap.

```python
SAFE_ENV_KEYS = {"SYSTEMROOT", "PATH", "TEMP", "TMP", "PYTHONIOENCODING"}
def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() in SAFE_ENV_KEYS}
    env["PYTHONIOENCODING"] = "utf-8"
    return env
```

### F6 🟠 Generic mode is weaker than it claims
`generic.py:109-116` writes model output straight into a script and runs it, with no static check. It also puts
5 raw sample rows (including free text) in the prompt (`generic.py:53-58`), so a poisoned CSV cell can steer the
generated code. `generic.py:131` records `verified: True` from candidate agreement without a fresh re-run.

**Fix (S):** call `hybrid.check_python` on each candidate, hide free-text sample values, run
`verifier.verify_record`, and rename the message to "k of n candidates agree".

### F7 🟠 Unknown currencies silently treated as USD
`cleaning.py:139-140`: `usd_rate = np.where(is_eur, rate, 1.0)`. The probe added a GBP order, and after
cleaning it had `usd_rate 1.0` and `revenue_usd 1522.78`.

```python
known = orders["currency"].isin(["USD", "EUR"])
stats["unknown_currency_rows"] = int((~known).sum())
if stats["unknown_currency_rows"]:
    notes.append(f"{stats['unknown_currency_rows']} orders in unsupported currencies excluded from money sums")
orders.loc[~known, "unit_price"] = np.nan
```

Also add a profiler issue for it.

### F8 🟠 One bad cell crashes everything
`cleaning.py:122` `orders["quantity"].astype(int)`: the probe blanked one quantity and `load_clean` raised
`ValueError: cannot convert float NaN to integer`. Every question then becomes `EXECUTION_FAILED`.

```python
q = pd.to_numeric(orders["quantity"], errors="coerce")
bad_q = q.isna() | (q <= 0)
stats["bad_quantity_rows"] = int(bad_q.sum())
orders = orders[~bad_q].copy(); orders["quantity"] = q[~bad_q].astype(int)
```

Do the same for `unit_price`, `amount`, `list_price_usd` and `weight`.

### F9 🟠 Self-graded evaluation
`QUESTIONS` (53) and `PARAPHRASES` (30) in `questions.py` were written alongside the parser. `stress.run_one`
(`stress.py:22-23`) varies the data but not the questions. So 53/53 and 318/318 measure the dev set. F1 shows
what happens just outside it.

**Fix (M):** write 40+ new questions after a code freeze (have someone else write half), store them in
`tests/heldout_questions.py`, report held-out accuracy and false-confidence separately, and never tune on them.

### F10 🟡 One global lock freezes the UI during AI questions
`Service.ask` holds `self.lock` for the whole `agent.answer` (`service.py:152-167`). In AI mode that measured
134–158 s. `health()` (`:194-195`), `live_start()` (`:246-248`) and `demo_run()` (`:335`) wait on the same lock.

**Fix (M):** separate locks per resource, and move AI asks to a background job:
`POST /api/ask` returns a job id, and the page polls `/api/jobs/<id>`, which also enables live step streaming.

### F11 🟡 No overall budget for hybrid mode
`OllamaClient` timeout is 600 s per call (`hybrid.py:66`). One reading can use 1 + 2×3 + 2×2 = 11 calls, and two
readings 21. There is no deadline, so a slow model can hold the UI (F10) for a very long time.

```python
class HybridSolver:
    def __init__(..., deadline_s: int = 240): self.deadline = time.time() + deadline_s
    def _left(self): return self.deadline - time.time()
# before each chat(): if self._left() <= 0: raise TimeoutError("AI budget exhausted")
```

Map the timeout to a refusal with a clear remedy.

### F12 🟡 AI agreement inherits the model's reading
Both AI programs are told the same `READING TO IMPLEMENT` (the reading from the understand step). If that
reading is wrong, both agree on the wrong thing. The measured run read "paid in US dollars" as USD-only payments
and did not flag the alternative. The reading is shown in the answer and the trace, which is the right mitigation.

**Next steps (M):**
- Ask a second, different model to write its own reading and compare.
- Or always compute the common ambiguity pairs (currency phrase, status scope) as conditional answers.

### F13 🟡 Spinner never hides
`app.css:50` gives `.spinner-wrap` `display:inline-flex`, which overrides the `hidden` attribute (no `[hidden]`
rule exists in `app.css`). It looks busy when idle and confused live testing during this session. The fix is one
line: `[hidden]{display:none !important}`.

### F14–F18 🟡 Repo hygiene and setup
- **F14:** `test_nothing_outside_ui_and_ui_runs_was_touched` (`ui/tests/test_ui.py:133-139`) hashes the whole
  repo, including `.git`, against a snapshot from the original machine. It can never pass on a fresh clone.
- **F15:** 222 tracked files under `ui_runs/` are generated outputs. For example
  `ui_runs/live/answers/Q001.py:310` has `DEFAULT_DATA_DIR = "C:\\Users\\yckin\\HKNEX\\data"`. Using the UI or
  running the UI tests rewrites them (85 files modified in this session), so the working tree is always dirty.
- **F16:** `git ls-files -s TensorPro` shows `160000 0eb5a6a...` with no `.gitmodules`. This is a nested repo
  committed by accident in `b8861dc`.
- **F17:** `requirements.txt` has only `>=` bounds. This audit used pandas 3.1.2 (a major version above the
  `>=2.0` the code was written for). It works today, but it isn't reproducible.
- **F18:** no CI; the 5-minute suite only runs when someone remembers.

```gitignore
# .gitignore additions
ui_runs/answers/
ui_runs/live/
ui_runs/demo/
ui_runs/tamper/
```

### F19 🟡 Dataset-specific constants block new data
`config.py:28-31` fixes 2024–2025, and `intents.py:425-427` refuses other years. Country, category and segment
words are hard-coded (`intents.py:34-41`). The product can't take another company's data without code changes.
This is the main blocker for the upload feature.

### F20–F26 🟢 Minor
See the table. Each is a one-to-few-line change.

### What is already good (briefly)
- HTML report escapes everything (`report.py:21-28`).
- The front end only uses `textContent` (`app.js:2-17`).
- CSP and `nosniff` headers are set (`server.py:45-47`).
- The Host header check stops DNS rebinding (`server.py:37-39`).
- Static and raw-file access is contained or whitelisted (`server.py:128-131`, `service.py:212-213`).
- All SQL values are bound with `?`, and group columns come from a whitelist.
- `oracle.py` is a genuinely independent answer key.
- `Agent.answer` never raises (`agent.py:255-264`).
- The 19 reason codes each come with a message and a remedy.

---

## 5. Prioritized fix roadmap

**Quick wins (under 1 hour each):**
1. F13: `[hidden]` CSS rule (5 min).
2. F3: Origin + Content-Type check (20 min, with a test).
3. F5: minimal environment for generated scripts (15 min).
4. F16: remove the broken `TensorPro` gitlink (5 min).
5. F15 + F14: untrack generated `ui_runs/` outputs, delete or rebuild the manifest test (30 min).
6. F17 + F18: pin the tested versions; add a GitHub Actions workflow running pytest (30 min).
7. F7 + F8: unknown currency and bad numeric cells handled and reported (45 min, with tests).
8. F11: deadline for hybrid mode (30 min).

**Critical fixes (this is where the project's credibility comes from):**

9. **F1 (M):** unmodelled-modifier guard, context-sensitive "us", and the probe questions as regression tests.
10. **F2 (S + M):** honest wording now; mutation tests that measure what the cross-check catches.
11. **F9 (M):** frozen held-out question set, reported separately.
12. **F4 + F6 (M):** allowlist checks; reuse them in generic mode; container sandbox for AI code.

**Structural refactors:**

13. F10: background jobs for asks, with live step streaming in the UI.
14. F2 (L): raw-data SQL implementation for true independence.
15. F19: data-driven config (years and entities derived from data), the prerequisite for uploads.

---

## 6. Feature proposals

| # | Feature | Why it adds value | How | Difficulty | Label |
|---|---|---|---|---|---|
| 1 | **Semantic layer / definitions file** | Each company defines "revenue", "active customer" and so on once; both the rules and the AI must follow it | `metrics.yaml` (MetricFlow-style); `pda/semantic.py` compiles a metric + filters into pandas and SQL; prompts include it | Medium | 🧠 AI/ML upgrade |
| 2 | **Data upload workspaces** | Different companies upload their own CSV/Excel | `POST /api/upload` with size/type limits; a folder (or DuckDB file) per workspace; generic profiler; F19 config from data | Hard | 🚀 Impact |
| 3 | **Held-out eval + risk/coverage dashboard** | Turns "53/53" into a defensible number: accuracy on answered, coverage, false-confidence, refusal precision/recall, mutation-catch rate | `tests/heldout_questions.py`, `pda/evalreport.py`, a UI tab with a coverage-vs-risk chart | Medium | 🧠 AI/ML upgrade |
| 4 | **Mutation testing of the verifier** | Measures what the cross-check really catches (F2) | Script that applies N code mutations to `cleaning.py` / `intents.py` / `sqlgen.py`, reruns, counts detections | Medium | 🔒 Robustness |
| 5 | **Verified-query memory (RAG over metadata)** | Saved question → SQL pairs that passed agreement are retrieved as examples, so the system gets faster and more accurate with use | Embed questions (local `nomic-embed-text` via Ollama); store in SQLite; top-k few-shot in hybrid prompts | Medium | 🧠 AI/ML upgrade |
| 6 | **Background jobs + live agent-step streaming** | No frozen UI; users watch the agent think, repair and verify | Job queue in `service.py`, `GET /api/jobs/<id>`, incremental trace in the page | Medium | 🎨 UX |
| 7 | **Sandboxed execution backend** | Safe to run model-written code from real users | `SandboxBackend` interface: local subprocess (dev) and Docker `--network none --read-only` (prod) | Medium | 🔒 Security |
| 8 | **MCP server** | Exposes `ask`, `profile` and `verify` as tools any agent (Claude Desktop, IDEs) can call; very relevant for agentic-AI interviews | FastMCP; read-only tools returning the structured record | Easy–Medium | 🚀 Impact |
| 9 | **DuckDB backend** | Fast analytics on millions of rows; one file per workspace | Load cleaned tables into DuckDB; the SQL side runs there instead of sqlite in-memory | Medium | 📈 Scalability |
| 10 | **Charts for grouped answers** | "Revenue by month" as a bar chart is easier to read than a table | Small SVG renderer in `app.js` (no new dependency) | Easy | 🎨 UX |
| 11 | **Tracing + cost/latency metrics** | Every run logged with step timings, model and tokens; p50/p95 latency | OpenTelemetry-style JSON log per request; a metrics tab | Easy–Medium | 📈 Scalability |
| 12 | **Docker + one-command demo** | Judges and reviewers run it in one step | `Dockerfile` (python:3.12-slim), `docker compose` with an Ollama service | Easy | 🚀 Impact |

**What makes it stand out (hackathon, interview, final-year review):**
- **Show the failure analysis, not just 53/53.** Put the F1 probe table and the mutation-catch rate (#4) in the
  README and explain the fixes. Measuring your own blind spots is rare, and reviewers remember it.
- **Show the "rules → AI → verifier" story live:** a supported question (instant), an unsupported one (the AI
  writes, crashes, repairs, agrees), a mismatch (refusal), and a trap (refusal with remedy).
- **A held-out score with coverage and risk (#3)** is the single most credible number you can add.
- **The MCP server (#8)** connects the project to the current agent ecosystem in about a day of work.

---

## 7. Open questions for you

1. **Who is the real user?** A demo for interviews, or a tool companies would upload data to? That decides
   whether F19 and feature #2 come before or after F1, F2 and F9.
2. **Should the rule-based parser stay strict?** Fixing F1 makes it refuse more often. With hybrid mode on, those
   refusals can hand off to the AI. Is that the behaviour you want?
3. **Is the `TensorPro/` gitlink intentional** (for example a teammate's repo), or can it be removed?
4. **Can generated `ui_runs/` outputs be untracked?** Some may be used as committed demo evidence.
5. **Which branch should fixes land on?** `hybrid-llm` (current), or `main` first for the non-AI fixes?
6. **Is Docker acceptable on your laptop** for the sandbox (#7)? Disk space is tight (about 8 GB free).
