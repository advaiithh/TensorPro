r"""Local web server for the Proof-Carrying Data Analyst UI.

Start with:  .venv\Scripts\python ui\server.py
Binds to 127.0.0.1 only. Static files come only from ui/static/. ASCII only.
"""
from __future__ import annotations

import json
import mimetypes
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from service import Service, clean_json, inside  # noqa: E402

STATIC = (Path(__file__).resolve().parent / "static").resolve()
HOST = "127.0.0.1"
PORTS = list(range(8765, 8776))
MAX_BODY = 20000
MAX_UPLOAD_BODY = 64_000_000   # six CSV files of up to 10 MB each, as JSON


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PDAUI/1.0"

        def log_message(self, fmt, *args):  # keep the console quiet and ASCII
            return

        # ---------- plumbing ----------

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0].lower()
            return host in ("127.0.0.1", "localhost")

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            body = json.dumps(clean_json(obj), ensure_ascii=True).encode("ascii")
            self._send(code, body, "application/json; charset=utf-8")

        def _error(self, code: int, msg: str) -> None:
            self._json(code, {"error": msg})

        def _same_origin(self) -> bool:
            """Block cross-site requests: JSON content type (forces a CORS preflight) and our own Origin."""
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            origin = self.headers.get("Origin")
            port = self.server.server_address[1]
            allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
            return ctype == "application/json" and (origin is None or origin in allowed)

        def _body(self, limit: int = MAX_BODY) -> dict:
            if not self._same_origin():
                raise PermissionError("Cross-site or non-JSON request refused.")
            n = int(self.headers.get("Content-Length") or 0)
            if n < 0 or n > limit:
                raise ValueError("Request too large.")
            raw = self.rfile.read(n) if n else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            return data

        # ---------- routing ----------

        def do_GET(self):  # noqa: N802
            self._dispatch("GET")

        def do_POST(self):  # noqa: N802
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            try:
                if not self._host_ok():
                    return self._error(403, "Bad Host header.")
                url = urlparse(self.path)
                if url.path.startswith("/api/"):
                    return self._api(method, url.path, parse_qs(url.query))
                if method != "GET":
                    return self._error(405, "Method not allowed.")
                return self._static(url.path)
            except ConnectionError:
                return  # the browser closed the connection; nothing to answer
            except PermissionError as exc:
                self._error(403, str(exc))
            except (ValueError, KeyError) as exc:
                self._error(400, str(exc) or "Bad request.")
            except Exception as exc:  # noqa: BLE001 - the server must keep running
                try:
                    self._error(500, f"Internal error: {type(exc).__name__}: {exc}")
                except OSError:
                    pass

        def _api(self, method: str, path: str, q: dict) -> None:
            s = service
            ds = (q.get("dataset") or ["demo"])[0]
            if method == "GET":
                routes = {
                    "/api/examples": lambda: s.examples(ds),
                    "/api/health": lambda: s.health(ds),
                    "/api/raw/files": lambda: s.raw_files(ds),
                    "/api/raw": lambda: s.raw((q.get("file") or [""])[0], ds),
                    "/api/datasets": lambda: s.datasets(),
                    "/api/scoreboard": lambda: s.scoreboard(),
                    "/api/live/status": lambda: s.live_status(),
                    "/api/demo/candidates": lambda: s.demo_candidates(),
                    "/api/ai/status": lambda: s.ai_status(),
                }
            else:
                body = self._body(MAX_UPLOAD_BODY if path == "/api/upload" else MAX_BODY)
                routes = {
                    "/api/ask": lambda: s.ask(str(body.get("question", "")), bool(body.get("compare")),
                                              bool(body.get("ai")), str(body.get("dataset") or "demo")),
                    "/api/upload": lambda: s.upload(str(body.get("name", "")), body.get("files")),
                    "/api/rerun": lambda: s.rerun(str(body.get("id", "")), str(body.get("kind", ""))),
                    "/api/live/start": lambda: s.live_start(),
                    "/api/demo/run": lambda: s.demo_run(str(body.get("id", ""))),
                }
            fn = routes.get(path)
            if fn is None:
                return self._error(404, "Unknown endpoint.")
            self._json(200, fn())

        def _static(self, path: str) -> None:
            if path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (STATIC / rel).resolve()
            if not inside(target, STATIC) or not target.is_file():
                return self._error(404, "Not found.")
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript",):
                ctype += "; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)

    return Handler


class ExclusiveServer(ThreadingHTTPServer):
    """No SO_REUSEADDR: on Windows it lets a second server bind the same port and silently take requests."""
    allow_reuse_address = False


def create_server(port: int = 0, service: Service | None = None) -> ThreadingHTTPServer:
    """Bind to 127.0.0.1 (port 0 = any free port) and return the server without starting it."""
    srv = ExclusiveServer((HOST, port), make_handler(service or Service()))
    srv.daemon_threads = True
    srv.handle_error = lambda request, client_address: None  # dropped connections are not errors
    return srv


def bind_first_free() -> ThreadingHTTPServer:
    last = None
    for port in PORTS:
        try:
            return create_server(port)
        except OSError as exc:
            last = exc
    raise SystemExit(f"No free port between {PORTS[0]} and {PORTS[-1]}: {last}")


def main() -> None:
    srv = bind_first_free()
    url = f"http://{HOST}:{srv.server_address[1]}/"
    print(f"Proof-Carrying Data Analyst UI running at {url}")
    print("Press Ctrl+C to stop.")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Stopping.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
