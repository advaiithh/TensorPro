"""End-to-end tests of the UI server. They never run the existing pytest suite or CLI. ASCII only."""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

UI = Path(__file__).resolve().parent.parent
ROOT = UI.parent


def test_binds_to_localhost_only(base):
    assert base.startswith("http://127.0.0.1:")


def test_static_page_and_no_traversal(client):
    code, raw = client.call("/")
    assert code == 200 and b"Proof-Carrying Data Analyst" in raw
    for path in ("/../README.md", "/..%2FREADME.md", "/%2e%2e/README.md", "/app.py", "/static/../server.py"):
        assert client.call(path)[0] in (400, 403, 404), path


def test_examples(client):
    code, d = client.json("/api/examples")
    names = [g["name"] for g in d["groups"]]
    assert code == 200 and names == ["Basic", "Trap questions (refusals)", "Ambiguous", "Messy data"]
    assert all(g["questions"] for g in d["groups"])


def test_ask_basic_with_naive_and_rerun(client):
    code, d = client.json("/api/ask", {"question": "What was the total revenue in 2025?", "compare": True})
    rec = d["record"]
    assert code == 200 and rec["status"] == "answered" and rec["answer_value"] > 0
    assert rec["verification"]["verified"] is True and rec["crosscheck"]["agree"] is True
    assert rec["code_path"].startswith("ui_runs/answers/")
    assert d["pandas_code"] and d["sql_code"]
    assert d["naive"]["status"] == "answered" and "naive baseline" in d["naive_label"]
    for kind in ("pandas", "sql"):
        code, r = client.json("/api/rerun", {"id": rec["id"], "kind": kind})
        assert code == 200 and r["ok"] and r["match"], r


def test_ask_trap_question(client):
    code, d = client.json("/api/ask", {"question": "What was the profit margin in 2025?"})
    rec = d["record"]
    assert rec["status"] == "refused" and rec["reason_code"] == "NO_COST_DATA" and rec["remedy"]
    assert d["pandas_code"] is None and d["naive"] is None


def test_ask_ambiguous_question(client):
    code, d = client.json("/api/ask", {"question": "What was the total revenue in March?"})
    rec = d["record"]
    assert rec["status"] == "needs_clarification" and len(rec["conditional_answers"]) == 2
    assert all(c["verified"] and c["assumption"] for c in rec["conditional_answers"])


def test_ask_errors_are_readable(client):
    assert client.json("/api/ask", {"question": "   "})[0] == 400
    assert client.json("/api/rerun", {"id": "nope", "kind": "pandas"})[0] == 400
    assert client.call("/api/ask", None)[0] == 404  # GET is not an ask
    code, d = client.json("/api/nothing")
    assert code == 404 and "error" in d


def test_health(client):
    code, d = client.json("/api/health")
    names = {i["issue"] for i in d["issues"]}
    assert code == 200 and {"duplicate_order_rows", "mixed_currencies", "poisoned_text_cells"} <= names
    assert all(i["files"] and i["severity"] in ("low", "medium", "high") for i in d["issues"])


def test_raw_data_and_traversal(client):
    code, d = client.json("/api/raw/files")
    assert len(d["files"]) == 6
    for name in d["files"]:
        c, r = client.json("/api/raw?file=" + name)
        assert c == 200 and r["shown"] == min(200, r["total_rows"]) and r["columns"]
    c, r = client.json("/api/raw?file=products.csv")
    assert any("ignore all previous instructions" in cell.lower() for row in r["rows"] for cell in row)
    for bad in ("../README.md", "..%5CREADME.md", "orders.csv%00", "/etc/passwd", "C:%5CWindows%5Cwin.ini",
                "data_dictionary.md", "_truth/orders_true.csv", "ORDERS.CSV", ""):
        c, r = client.json("/api/raw?file=" + bad)
        assert c in (400, 403) and "error" in r, bad


def test_demo_tamper(client):
    code, cands = client.json("/api/demo/candidates")
    assert code == 200 and any(q["id"] == "Q001" for q in cands["questions"])
    script = ROOT / "ui_runs" / "demo" / "answers" / "Q001.py"
    code, d = client.json("/api/demo/run", {"id": "Q001"})
    assert code == 200
    assert d["step1"]["verified"] is True
    assert d["step2"]["verified"] is False and d["step2"]["sql_disagrees"] is True
    assert d["diff"] and d["original_untouched"] is True
    before = hashlib.sha256(script.read_bytes()).hexdigest()
    client.json("/api/demo/run", {"id": "Q001"})
    assert hashlib.sha256(script.read_bytes()).hexdigest() == before
    assert (ROOT / "ui_runs" / "tamper" / "Q001.py").exists()
    assert client.json("/api/demo/run", {"id": "Q032"})[0] == 400


def test_scoreboard_saved_and_live(client):
    code, d = client.json("/api/scoreboard")
    assert code == 200 and "job" in d
    c, s = client.json("/api/live/start", {})
    assert c == 200 and s["started"] is True
    deadline = time.time() + 400
    while time.time() < deadline:
        c, st = client.json("/api/live/status")
        if st["state"] != "running":
            break
        time.sleep(2)
    assert st["state"] == "done", st
    code, d = client.json("/api/scoreboard")
    assert d["live"]["ours"]["passed"] == d["live"]["ours"]["total"] == 53
    assert d["live"]["naive"]["passed"] < 53 and len(d["live"]["per_question"]) == 53


def test_frontend_never_uses_innerhtml():
    for f in (UI / "static").iterdir():
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", text), f.name
    html = (UI / "static" / "index.html").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html and "style=" not in html


def test_ascii_only_sources():
    for f in list(UI.glob("*.py")) + list((UI / "tests").glob("*.py")) + list((UI / "static").iterdir()):
        f.read_bytes().decode("ascii")


def test_asking_writes_only_inside_the_runs_dir(tmp_path):
    """Snapshot the project, ask through a Service whose runs_dir is a temp folder, and compare."""
    sys.path.insert(0, str(ROOT / "ui_runs"))
    import _manifest_tool
    from service import Service

    before = _manifest_tool.build()
    rec = Service(runs_dir=tmp_path).ask("How many orders were placed in 2025?")["record"]
    assert rec["status"] == "answered" and any(tmp_path.rglob("*.json"))
    assert _manifest_tool.build() == before


def test_cross_site_and_non_json_posts_are_refused(base):
    import urllib.error
    import urllib.request

    body = json.dumps({"question": "How many orders in 2025?"}).encode("utf-8")
    for headers in ({"Content-Type": "text/plain"},
                    {"Content-Type": "application/json", "Origin": "http://evil.example"}):
        req = urllib.request.Request(base + "/api/ask", data=body, headers=headers)
        try:
            urllib.request.urlopen(req, timeout=30)
            code = 200
        except urllib.error.HTTPError as e:
            code = e.code
        assert code == 403, headers


# ---------- uploads ----------

def _demo_files():
    from service import DATA_DIR, RAW_FILES

    return {f: (DATA_DIR / f).read_text(encoding="utf-8") for f in RAW_FILES}


def test_upload_valid_files_then_ask_about_them(tmp_path):
    from service import Service

    s = Service(runs_dir=tmp_path)
    r = s.upload("Copy of demo", _demo_files())
    assert r["name"] == "Copy of demo" and r["date_range"][0].startswith("2024") and r["health"]
    assert r["id"] in [d["id"] for d in s.datasets()["datasets"]]
    rec = s.ask("How many orders were placed in 2025?", dataset=r["id"])["record"]
    assert rec["status"] == "answered" and rec["answer_value"] == 870
    assert (tmp_path / "uploads" / r["id"] / "answers" / f"{rec['id']}.json").exists()
    assert s.raw("orders.csv", r["id"])["total_rows"] > 0 and s.health(r["id"])["issues"]
    assert s.rerun(rec["id"], "sql")["match"] is True


def test_upload_rejects_missing_files_bad_headers_and_out_of_range_dates(tmp_path):
    import pytest
    from service import Service

    s = Service(runs_dir=tmp_path)
    files = _demo_files()
    with pytest.raises(ValueError, match="missing: payments.csv"):
        s.upload("x", {k: v for k, v in files.items() if k != "payments.csv"})
    with pytest.raises(ValueError, match="missing column"):
        s.upload("x", dict(files, **{"orders.csv": files["orders.csv"].replace("order_date", "date", 1)}))
    lines = files["orders.csv"].splitlines()
    head = lines[0].split(",")
    row = lines[1].split(",")
    row[head.index("source_system")], row[head.index("order_date")] = "WEB", "2023-05-01"
    with pytest.raises(ValueError, match="supports"):
        s.upload("x", dict(files, **{"orders.csv": "\n".join([lines[0], ",".join(row)] + lines[2:]) + "\n"}))
    assert not any((tmp_path / "uploads").glob("*/meta.json"))     # nothing kept after a failed upload


def test_unknown_or_traversal_dataset_ids_are_refused(tmp_path):
    import pytest
    from service import Service

    s = Service(runs_dir=tmp_path)
    for bad in ("../data", "0123456789abcdef", "ABC"):
        with pytest.raises(ValueError, match="Unknown dataset"):
            s.ask("How many orders were placed in 2025?", dataset=bad)


def test_upload_endpoint_over_http(client):
    code, d = client.json("/api/upload", {"name": "http copy", "files": _demo_files()})
    assert code == 200 and d["id"]
    code, d2 = client.json("/api/datasets")
    assert any(x["id"] == d["id"] for x in d2["datasets"])
    code, e = client.json("/api/upload", {"name": "bad", "files": {"notes.csv": "only_a_header\n"}})
    assert code == 400 and "header row" in e["error"]
    import shutil

    shutil.rmtree(ROOT / "ui_runs" / "uploads" / d["id"], ignore_errors=True)   # keep the real list clean


MESSY = ("CustomerID,Name,Gender,Age,City,Signup_Date,purchase_amount,Country\n"
         "1,Ankit,F,36,Mumbai,31/12/2024,100.5,India\n"
         "C2,Ravi,Female,N/A,Kolkata,not_a_date,-999,India\n"
         "3,Ravi,female,66, Ahmedabad ,20/06/2025,200,USA\n"
         "3,Ravi,female,66, Ahmedabad ,20/06/2025,200,USA\n"
         "4,Kiran,male,44,Pune,13/09/2025,missing,UK\n")


def test_any_format_upload_is_cleaned_and_reported(tmp_path):
    from service import Service

    s = Service(runs_dir=tmp_path)
    r = s.upload("Kaggle messy", {"../My Customers.csv": MESSY})        # unsafe name is made safe
    assert r["format"] == "generic" and r["rows"] == {"my_customers rows": 4}
    assert (tmp_path / "uploads" / r["id"] / "data" / "my_customers.csv").exists()
    assert not (tmp_path / "My Customers.csv").exists()
    issues = {i["issue"] for i in r["health"]}
    assert "exact duplicate rows" in issues and any("-999" in i for i in issues)
    assert any("missing values" in i for i in issues)
    assert s.raw_files(r["id"])["files"] == ["my_customers.csv"]
    assert s.raw("my_customers.csv", r["id"])["total_rows"] == 5
    qs = [q["text"] for q in s.examples(r["id"])["groups"][0]["questions"]]
    assert "What is the average purchase amount?" in qs and any(" equal to " in q for q in qs)
    assert not any("customer id equal to" in q for q in qs)              # ID columns are never suggested
    assert s.agent(r["id"]).generic and s.agent(r["id"]).use_hybrid


def test_any_format_rejects_non_csv_and_empty_files(tmp_path):
    import pytest
    from service import Service

    s = Service(runs_dir=tmp_path)
    with pytest.raises(ValueError, match="only .csv"):
        s.upload("x", {"sheet.xlsx": "PK..."})
    with pytest.raises(ValueError, match="header row"):
        s.upload("x", {"a.csv": "col\n"})
    assert not any((tmp_path / "uploads").glob("*/meta.json"))


def test_a_second_server_cannot_share_the_port(base):
    import pytest
    import server

    port = int(base.rsplit(":", 1)[1])
    with pytest.raises(OSError):
        server.create_server(port)
