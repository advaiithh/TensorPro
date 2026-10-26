# Web UI for the Proof-Carrying Data Analyst

Start (Windows): `.venv\Scripts\python ui\server.py`  (add `--no-browser` to skip opening the browser)
Tests: `.venv\Scripts\python -m pytest ui/tests -q -p no:cacheprovider`

The server binds to 127.0.0.1 only, tries ports 8765..8775, prints its URL and opens the browser.
It needs nothing beyond the standard library, pandas and numpy that are already in `.venv`; the front end is
plain HTML, CSS and JavaScript and works offline.

## Read-only guarantee
Everything that existed before (pda/, tests/, data/, answers/, reports/, .venv/, run_demo.py, README.md, ...) is
only read. The UI writes only under `ui_runs/`:

| Path | Content |
|------|---------|
| `ui_runs/answers/` | records and scripts of questions asked on the Ask tab (ids A001, A002, ...) |
| `ui_runs/demo/answers/` | records and scripts used by the Verifier demo |
| `ui_runs/tamper/` | tampered COPIES of scripts (the originals are never edited) |
| `ui_runs/live/` | live scoreboard run (answers + scorecard.json) |
| `ui_runs/_manifest_before.json` | SHA-256 manifest of the project taken before the UI was built |

`ui_runs/_manifest_tool.py` rebuilds the manifest and compares it (`python -B ui_runs/_manifest_tool.py compare`).
`Service._guard` refuses any write outside `ui_runs/`, and a UI test recomputes the manifest.

## Layout
`ui/server.py` (HTTP, routing, static files), `ui/service.py` (logic using `pda.*`), `ui/static/` (page),
`ui/tests/` (tests).

## Decisions
- The Agent is created with `data_dir=data/` and `answers_dir=ui_runs/answers`; calls are serialised by a lock.
- The naive baseline is `pda.baseline.NaiveAgent`, labelled as a naive imitation of common mistakes, not a real LLM.
- Live scoreboard: the same approach as `Agent.answer_batch` (profile once, thread pool), but into `ui_runs/live`.
  When a live result exists it is shown in preference to the saved `reports/scorecard.json`.
- Verifier demo: the tamper edits the `PARAMS_JSON` line of a COPY (a year, quarter, month, n, filter, metric or
  currency) and uses `pda.verifier.verify_record`. If a change leaves the number identical, the next change is tried.
- Raw data: only the six CSV files in `data/` (exact names); no paths, no `_truth`, no data_dictionary.md.
- Security: Host header must be 127.0.0.1 or localhost; static files only from `ui/static/`; a CSP forbids inline
  scripts and styles; the page never uses innerHTML, so the prompt-injection product name is shown as plain text.
- Python bytecode writing is disabled (`sys.dont_write_bytecode`) so no `__pycache__` appears in `pda/`.
