"""Test setup: start the real server on a free port. ASCII only."""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(UI))

import server  # noqa: E402


@pytest.fixture(scope="session")
def base():
    srv = server.create_server(0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


class Client:
    def __init__(self, base):
        self.base = base

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def json(self, path, body=None):
        code, raw = self.call(path, body)
        return code, json.loads(raw.decode("utf-8"))


@pytest.fixture(scope="session")
def client(base):
    return Client(base)
