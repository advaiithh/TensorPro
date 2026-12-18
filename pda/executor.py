"""Run generated scripts in subprocesses and parse their final JSON line."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from pda import config


SAFE_ENV_KEYS = {"PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
                 "LANG", "LC_ALL", "PDA_WORKERS"}


def _env() -> dict:
    """Minimal environment for generated (possibly LLM-written) scripts: no API keys or other secrets."""
    env = {k: v for k, v in os.environ.items() if k.upper() in SAFE_ENV_KEYS}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _fail(msg: str, stderr: str = "", returncode: int | None = None) -> dict:
    return {"ok": False, "value": None, "unit": None, "details": {"error": msg}, "stderr": stderr,
            "returncode": returncode}


def run_script(path, data_dir, timeout: int = 60, cwd=None) -> dict:
    """Run one script; never raises. Returns {ok, value, unit, details, stderr, returncode}."""
    try:
        proc = subprocess.run(
            [sys.executable, str(path), "--data-dir", str(data_dir)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=timeout,
            cwd=str(cwd) if cwd else None, env=_env())
    except subprocess.TimeoutExpired:
        return _fail(f"timeout after {timeout}s")
    except Exception as exc:  # noqa: BLE001 - executor must never raise
        return _fail(f"could not start script: {exc}")
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0:
        last = stderr.splitlines()[-1] if stderr else "no error text"
        return _fail(f"script exited with code {proc.returncode}: {last}", stderr, proc.returncode)
    if not lines:
        return _fail("script printed no output", stderr, proc.returncode)
    try:
        payload = json.loads(lines[-1])
        return {"ok": True, "value": payload.get("value"), "unit": payload.get("unit"),
                "details": payload.get("details") or {}, "stderr": stderr, "returncode": proc.returncode}
    except (ValueError, AttributeError):
        return _fail("last output line is not valid JSON", stderr, proc.returncode)


def run_many(paths, data_dir, timeout: int = 60, cwd=None) -> list[dict]:
    """Run scripts in parallel; results keep the input order."""
    paths = list(paths)
    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=config.workers()) as pool:
        return list(pool.map(lambda p: run_script(p, data_dir, timeout, cwd), paths))
