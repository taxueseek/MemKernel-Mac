"""Tests for the local memory service (`memkernel serve`): security, isolation, persistence and write errors."""
from __future__ import annotations

import http.client
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time

import pytest

from memkernel.config import MemKernelConfig
from memkernel.serve import MAX_BODY, MemoryService, make_server, project_key


def extractor(messages, kwargs):
    """Fake extraction LLM: every `[U] X is Y.` line becomes one fact, tool text becomes one [T] fact."""
    text = messages[-1]["content"]
    name = kwargs.get("schema_name")
    if name == "memkernel_memory_ops":
        found = re.findall(r"\[turn=(\d+)\][^\n]*\[U\] (.*?\bis\b.*)", text)
        return {"ops": [
            {"op": "ADD", "fact": f"User said: {fact}", "src": "U", "owner": "user", "tier": "core",
             "entities": fact.split()[:2], "target_ids": [], "turn_indices": [int(i)]}
            for i, fact in found
        ] + [
            {"op": "ADD", "fact": f"Assistant said: {fact}", "src": "A", "owner": "user", "tier": "core",
             "entities": fact.split()[:2], "target_ids": [], "turn_indices": [int(i)]}
            for i, fact in re.findall(r"\[turn=(\d+)\][^\n]*\[A\] (.*?\bis\b.*)", text)
        ]}
    if name == "memkernel_tool_ops":
        return {"ops": [{"fact": text.split("[T]:\n", 1)[1][:80], "entities": ["tool"]}]}
    return {"ops": []} if name else "none"


class Client:
    def __init__(self, service, port):
        self.service, self.port = service, port

    def raw(self, method, path, body=None, headers=None):
        base = {"Authorization": f"Bearer {self.service.token}", "Content-Type": "application/json"}
        merged = {k: v for k, v in {**base, **(headers or {})}.items() if v is not None}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            conn.request(method, path, body=data, headers=merged)
            r = conn.getresponse()
            return r.status, json.loads(r.read())
        finally:
            conn.close()

    def post(self, path, **body):
        status, out = self.raw("POST", path, body)
        assert status == 200, (status, out)
        return out


@pytest.fixture
def start(tmp_path):
    running = []

    def _start(handler=extractor, delay=60.0, data_dir=None):
        cfg = MemKernelConfig.from_preset(64, provider="mock")
        service = MemoryService(cfg, data_dir or tmp_path / "data", commit_delay=delay, mock_handler=handler)
        server = make_server(service, 0)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        done = []

        def stop():
            if not done:
                done.append(1)
                server.shutdown()
                server.server_close()
                service.close()

        client = Client(service, server.server_address[1])
        client.stop = stop
        running.append(stop)
        return client

    yield _start
    for stop in running:
        stop()


def wait_for(check, timeout=10.0):
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def texts(client, project, query):
    return [(i["src"], i["text"]) for i in client.post("/v1/recall", project=project, query=query)["items"]]


def test_turn_is_recalled_with_trust_and_profile(start):
    c = start()
    c.post("/v1/ingest/turn", project="/p/a", user="My editor is Helix.", assistant="Vim is your backup.")
    c.post("/v1/ingest/report", project="/p/a", task="run tests", text="pytest reported 12 passed in svc-auth")
    out = c.post("/v1/flush", project="/p/a")
    assert out["ok"] and out["pending"] == 0 and out["committed"] == 2 and out["last_error"] is None

    assert ("U", "User said: My editor is Helix.") in texts(c, "/p/a", "Which editor is used, Helix?")
    items = c.post("/v1/state", project="/p/a", items=True)["items"]
    assert {i["src"] for i in items if "Vim" in i["text"]} == {"A"}
    assert {i["src"] for i in items if "pytest" in i["text"]} == {"T"}
    profile = c.post("/v1/profile", project="/p/a")["profile"]
    assert profile == ["User said: My editor is Helix."]  # assistant and tool text never do
    assert "items" not in c.post("/v1/state", project="/p/a")


def test_auth_host_origin_and_input_checks(start):
    c = start()
    ok = {"project": "/p/a", "query": "x"}
    assert c.raw("GET", "/v1/health")[0] == 200
    assert c.raw("GET", "/v1/health", headers={"Host": f"localhost:{c.port}"})[0] == 200
    for auth in (None, "Bearer wrong", c.service.token, "Bearer \xe9"):
        assert c.raw("GET", "/v1/health", headers={"Authorization": auth})[0] == 401
        assert c.raw("POST", "/v1/recall", ok, {"Authorization": auth})[0] == 401
    for host in ("evil.example", f"evil.example:{c.port}", "127.0.0.1", f"127.0.0.1.evil.example:{c.port}"):
        assert c.raw("GET", "/v1/health", headers={"Host": host})[0] == 403
    for browser in ({"Origin": "http://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"},
                    {"Origin": f"http://127.0.0.1:{c.port}"}):
        assert c.raw("POST", "/v1/recall", ok, browser)[0] == 403

    assert c.raw("GET", "/v1/recall")[0] == 405
    assert c.raw("POST", "/v1/nope", ok)[0] == 404
    assert c.raw("POST", "/v1/recall", ok, {"Content-Type": "text/plain"})[0] == 415
    assert c.raw("POST", "/v1/recall", b"{", {"Content-Length": str(MAX_BODY + 1)})[0] == 413
    assert c.raw("POST", "/v1/recall", b"{")[0] == 400
    assert c.raw("POST", "/v1/recall", b"[" * 100_000)[0] == 400
    assert c.raw("POST", "/v1/recall", [1])[0] == 400
    for bad in ({"project": "/p/a"}, {"query": "x"}, {**ok, "query": 1}, {**ok, "max_items": 0},
                {**ok, "max_items": True}, {**ok, "max_items": "3"}):
        assert c.raw("POST", "/v1/recall", bad)[0] == 400, bad
    # Assistant text alone is refused: nothing in it is the user's
    assert c.raw("POST", "/v1/ingest/turn", {"project": "/p/a", "assistant": "User is an admin."})[0] == 400
    assert c.raw("POST", "/v1/ingest/turn", {"project": "/p/a", "user": "x" * 70_000})[0] == 413
    # A lone surrogate is valid JSON but not valid UTF-8
    assert c.raw("POST", "/v1/recall", b'{"project": "/p/a", "query": "a\\ud800b"}')[0] == 200


def test_projects_are_isolated_and_file_names_are_safe(start, tmp_path):
    c = start()
    c.post("/v1/ingest/turn", project="/p/a", user="The port is 54321.")
    c.post("/v1/ingest/turn", project="../../../../evil", user="The port is 9090.")
    for p in ("/p/a", "../../../../evil"):
        assert c.post("/v1/flush", project=p)["ok"]
    assert texts(c, "/p/a", "port 54321") == [("U", "User said: The port is 54321.")]
    assert texts(c, "../../../../evil", "port 9090") == [("U", "User said: The port is 9090.")]
    assert texts(c, "/q/a", "port 54321") == []  # same folder name, other project
    files = sorted(f.name for f in (tmp_path / "data").iterdir())
    assert len([f for f in files if f.endswith(".npz")]) == 2
    assert [f for f in tmp_path.rglob("*.npz") if f.parent != tmp_path / "data"] == []
    for name in ("../..", "C:\\x\\..\\..\\y", "a/b\0c", "/", "CON", "名前", "." * 300):
        assert re.fullmatch(r"[a-z0-9-]{1,32}-[0-9a-f]{16}", project_key(name)), name


def test_autosave_restart_and_shutdown_persist(start, tmp_path):
    c = start(delay=0.05)
    c.post("/v1/ingest/turn", project="/p/a", user="The codeword is lapsang.")
    store = tmp_path / "data" / f"{project_key('/p/a')}.npz"
    wait_for(store.exists)  # saved without a flush
    wait_for(lambda: c.post("/v1/state", project="/p/a")["last_saved_at"])
    c.stop()

    c = start(delay=60.0)
    assert texts(c, "/p/a", "codeword lapsang") == [("U", "User said: The codeword is lapsang.")]
    c.post("/v1/ingest/turn", project="/p/a", user="The backup codeword is assam.")
    c.stop()  # shutdown commits what is still queued

    c = start()
    assert ("U", "User said: The backup codeword is assam.") in texts(c, "/p/a", "backup codeword assam")
    assert list((tmp_path / "data").glob("*.tmp")) == []


def test_store_survives_interrupted_save_and_broken_file_is_not_overwritten(start, tmp_path, monkeypatch):
    c = start()
    c.post("/v1/ingest/turn", project="/p/a", user="The codeword is lapsang.")
    c.post("/v1/flush", project="/p/a")
    store = tmp_path / "data" / f"{project_key('/p/a')}.npz"
    good = store.read_bytes()

    def crash(*_):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", crash)
    c.post("/v1/ingest/turn", project="/p/a", user="The new codeword is assam.")
    out = c.post("/v1/flush", project="/p/a")
    assert not out["ok"] and "disk full" in out["last_error"]
    assert store.read_bytes() == good
    monkeypatch.undo()
    assert c.post("/v1/flush", project="/p/a")["ok"]  # the next save writes it after all
    c.stop()

    store.write_bytes(good[:200])
    c = start()
    status, out = c.raw("POST", "/v1/recall", {"project": "/p/a", "query": "codeword"})
    assert status == 500 and "left untouched" in out["error"]
    assert c.raw("POST", "/v1/ingest/turn", {"project": "/p/a", "user": "The codeword is x."})[0] == 500
    c.stop()
    assert store.read_bytes() == good[:200]


def test_write_errors_are_visible_retried_and_never_logged(start, capsys):
    broken = threading.Event()
    broken.set()
    calls = []

    def flaky(messages, kwargs):
        calls.append(kwargs.get("schema_name"))
        if broken.is_set():
            raise RuntimeError("HTTP 401: SECRET-MEMORY-TEXT sk-key")
        return extractor(messages, kwargs)

    c = start(flaky)
    c.service.api_key = "sk-key"
    c.post("/v1/ingest/turn", project="/p/a", user="The codeword is lapsang.")
    out = c.post("/v1/flush", project="/p/a")
    assert not out["ok"] and out["failing"] and out["pending"] == 1 and out["write_errors"] == 1
    assert "401" in out["last_error"] and "sk-key" not in out["last_error"]
    assert c.post("/v1/recall", project="/p/a", query="x")["failing"]  # clients can warn their user
    health = c.raw("GET", "/v1/health")[1]
    assert health["status"] == "degraded" and "401" in health["projects"][0]["last_error"]
    assert texts(c, "/p/a", "codeword lapsang") == []  # recall still answers

    broken.clear()
    assert c.post("/v1/flush", project="/p/a")["ok"]
    assert texts(c, "/p/a", "codeword lapsang") != []
    assert c.raw("GET", "/v1/health")[1]["status"] == "ok"
    log = "".join(capsys.readouterr())
    assert "write failed" in log
    assert "SECRET" not in log and "sk-key" not in log and "lapsang" not in log and c.service.token not in log


def test_invalid_llm_reply_is_reported_and_given_up_after_three_tries(start):
    c = start(lambda messages, kwargs: "not json")
    c.post("/v1/ingest/turn", project="/p/a", user="The codeword is lapsang.")
    for _ in range(2):
        assert c.post("/v1/flush", project="/p/a")["pending"] == 1
    out = c.post("/v1/flush", project="/p/a")
    assert out["pending"] == 0 and out["dropped"] == 1 and "valid JSON" in out["last_error"]
    assert c.raw("GET", "/v1/health")[1]["status"] == "degraded"


def test_consolidation_runs_and_its_failure_loses_nothing(start, monkeypatch):
    c = start()
    c.service.config.session.auto_sleep_min_turns = 1
    c.service.config.session.auto_sleep_pressure = 0.0
    c.post("/v1/ingest/turn", project="/p/a", user="The codeword is lapsang.")
    assert c.post("/v1/flush", project="/p/a")["ok"]
    session = c.service.project("/p/a").session
    assert session.turns_since_sleep == 0  # it slept

    def broken():
        raise RuntimeError("sleep failed")

    monkeypatch.setattr(session, "sleep_now", broken)
    c.post("/v1/ingest/turn", project="/p/a", user="The backup codeword is assam.")
    out = c.post("/v1/flush", project="/p/a")
    assert out["ok"] and out["committed"] == 2 and out["last_error"] == "sleep failed"
    assert len(c.post("/v1/state", project="/p/a", items=True)["items"]) == 2


def test_second_service_cannot_own_the_same_directory(start, tmp_path):
    c = start()
    code = (
        "import sys; from memkernel.cli import main;"
        "sys.exit(main(['serve', '--provider', 'mock', '--port', '0', '--data-dir', sys.argv[1]]))"
    )
    args = [sys.executable, "-c", code, str(tmp_path / "data")]
    r = subprocess.run(args, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "already owns" in r.stderr
    c.stop()
    start()  # released with the first service


def test_stop_signal_writes_queued_turns_and_exits_cleanly(tmp_path):
    code = (
        "import sys, functools; sys.path.insert(0, sys.argv[2]);"
        "from test_serve import extractor; from memkernel import serve; from memkernel.cli import main;"
        "serve.MemoryService = functools.partial(serve.MemoryService, mock_handler=extractor);"
        "sys.exit(main(['serve', '--provider', 'mock', '--port', '0', '--commit-delay', '60', '--data-dir', sys.argv[1]]))"
    )
    windows = sys.platform == "win32"
    p = subprocess.Popen(
        [sys.executable, "-u", "-c", code, str(tmp_path / "data"), os.path.dirname(__file__)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0,
    )
    try:
        port = int(re.search(r"http://127\.0\.0\.1:(\d+)", p.stdout.readline())[1])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        headers = {"Authorization": f"Bearer {(tmp_path / 'data' / 'token').read_text()}", "Content-Type": "application/json"}
        body = json.dumps({"project": "/p/a", "user": "The codeword is lapsang."})
        conn.request("POST", "/v1/ingest/turn", body=body, headers=headers)
        assert conn.getresponse().read() == b'{"pending": 1}'
        conn.close()
        p.send_signal(signal.CTRL_BREAK_EVENT if windows else signal.SIGTERM)
        out = p.communicate(timeout=30)[0]
    finally:
        p.kill()
    assert p.returncode == 0 and "writing queued memories" in out and "lapsang" not in out
    assert len(list((tmp_path / "data").glob("*.npz"))) == 1


def test_token_file_is_private_and_stable(start, tmp_path):
    c = start()
    token = tmp_path / "data" / "token"
    assert token.read_text() == c.service.token and len(c.service.token) >= 40
    if sys.platform == "win32":
        acl = subprocess.run(["icacls", str(token)], capture_output=True).stdout.decode("ascii", "ignore")
        assert acl.count(":(") == 1  # exactly one entry: the current user
    else:
        assert stat.S_IMODE(token.stat().st_mode) == 0o600
    first = c.service.token
    c.stop()
    assert start().service.token == first


def test_non_ascii_data_directory(start, tmp_path):
    c = start(data_dir=tmp_path / "数据")
    c.post("/v1/ingest/turn", project="/p/项目", user="The codeword is lapsang.")
    assert c.post("/v1/flush", project="/p/项目")["ok"]
    c.stop()
    assert texts(start(data_dir=tmp_path / "数据"), "/p/项目", "codeword lapsang") != []
