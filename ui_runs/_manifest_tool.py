"""Builds / compares a SHA-256 manifest of the existing project files (ASCII only)."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".venv", "__pycache__", ".pytest_cache", "ui", "ui_runs"}


def build() -> dict:
    out = {}
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if any(part in SKIP for part in rel.parts) or not p.is_file():
            continue
        out[rel.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


if __name__ == "__main__":
    path = ROOT / "ui_runs" / "_manifest_before.json"
    if sys.argv[1:] == ["write"]:
        path.write_text(json.dumps(build(), indent=1, sort_keys=True), encoding="utf-8")
        print("manifest written:", len(build()), "files")
    else:
        before = json.loads(path.read_text(encoding="utf-8"))
        now = build()
        added = sorted(set(now) - set(before))
        removed = sorted(set(before) - set(now))
        changed = sorted(k for k in before if k in now and before[k] != now[k])
        print("IDENTICAL" if not (added or removed or changed) else "DIFFERENT")
        print("files:", len(before), "added:", added, "removed:", removed, "changed:", changed)
