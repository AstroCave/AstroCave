"""The assistant's Claude account backend (web sign-in, not an API key): Claude Code runs with
none of its own tools, only AstroCave's (through mcp_server.py), and the rules as its system prompt."""

from __future__ import annotations

import http.server
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.assistant import Assistant, actions, rules
from acave_api.assistant.core import CLI_TOOLS, MCP_SERVER
from acave_devices.errors import DeviceError

FAKE_CLAUDE = r'''#!{py}
import json, sys, os
open(os.environ["FAKE_ARGS"], "w").write(json.dumps(sys.argv[1:]))
sid = sys.argv[sys.argv.index("--session-id") + 1] if "--session-id" in sys.argv else sys.argv[sys.argv.index("--resume") + 1]
for ev in [{{"type": "system", "subtype": "init", "session_id": sid, "mcp_servers": [{{"name": "astrocave", "status": "connected"}}]}},
           {{"type": "assistant", "message": {{"model": "claude-opus-5-5", "content": [{{"type": "text", "text": "The mount is parked."}}]}}}},
           {{"type": "result", "subtype": "success", "is_error": False, "result": "The mount is parked.", "total_cost_usd": 0.02, "num_turns": 2}}]:
    print(json.dumps(ev), flush=True)
'''


class Cli:
    def __init__(self, exe, signed=True):
        self.exe, self.signed = exe, signed
        self.tool_url, self.tool_token = "http://127.0.0.1:1/api/assistant/tool", "tool-token-xyz"

    def find(self):
        return self.exe

    def signed_in(self):
        return self.signed

    def env(self):
        return dict(os.environ)


class Account(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        root = Path(self.d.name)
        self.exe = root / "claude"
        self.exe.write_text(FAKE_CLAUDE.format(py=sys.executable))
        self.exe.chmod(0o755)
        self.args_file = root / "args.json"
        os.environ["FAKE_ARGS"] = str(self.args_file)
        self.calls = []
        self.a = Assistant(root / "state", "astrocave", "0.13.283",
                           lambda m, p, b: (self.calls.append((m, p, b)) or (200, {"state": "idle"})),
                           cli=Cli(str(self.exe)))
        (root / "state").mkdir(exist_ok=True)

    def wait(self):
        end = time.time() + 10
        while self.a.running() and time.time() < end:
            time.sleep(0.02)

    def test_the_account_backend_is_the_default_and_needs_no_key(self):
        self.assertEqual(self.a.settings["backend"], "claude-account")
        self.assertFalse(self.a.paid())
        self.a.send("how is it?")
        self.wait()
        self.assertEqual([e["kind"] for e in self.a.transcript], ["user", "assistant"])
        self.assertEqual(self.a.transcript[-1]["text"], "The mount is parked.")
        self.assertEqual(self.a.spent_today(), 0.0)   # the owner's plan: the daily limit does not count it

    def test_claude_code_gets_only_astrocaves_tools_and_the_rules(self):
        self.a.send("hi")
        self.wait()
        argv = json.loads(self.args_file.read_text())
        self.assertEqual(argv[argv.index("--tools") + 1], "")   # none of its own tools
        self.assertIn("--strict-mcp-config", argv)
        self.assertEqual(argv[argv.index("--allowedTools") + 1], ",".join(CLI_TOOLS))
        self.assertEqual(argv[argv.index("--permission-mode") + 1], "dontAsk")
        self.assertTrue(argv[argv.index("--system-prompt") + 1].startswith(rules.RULES))
        self.assertNotIn("--dangerously-skip-permissions", argv)
        cfg = Path(argv[argv.index("--mcp-config") + 1])
        self.assertEqual(stat.S_IMODE(cfg.stat().st_mode), 0o600)   # it holds the tool token
        conf = json.loads(cfg.read_text())
        self.assertEqual(list(conf["mcpServers"]), ["astrocave"])
        self.assertEqual(conf["mcpServers"]["astrocave"]["args"], [str(MCP_SERVER)])

    def test_the_next_message_resumes_the_same_conversation(self):
        self.a.send("one")
        self.wait()
        sid = self.a.session_id
        self.a.send("two")
        self.wait()
        argv = json.loads(self.args_file.read_text())
        self.assertEqual(argv[argv.index("--resume") + 1], sid)
        self.a.new_chat()
        self.assertEqual(self.a.session_id, "")

    def test_not_installed_or_not_signed_in_is_refused(self):
        self.a.cli = Cli(None)
        with self.assertRaises(DeviceError) as cm:
            self.a.send("hi")
        self.assertIn("not installed", str(cm.exception))
        self.a.cli = Cli(str(self.exe), signed=False)
        with self.assertRaises(DeviceError) as cm:
            self.a.send("hi")
        self.assertIn("sign in", str(cm.exception))

    def test_tool_calls_go_through_the_same_checks(self):
        self.assertTrue(self.a.tool_call("read_rig", {"path": "/api/status"})["is_error"])   # nothing running
        self.a._thread = threading.Thread(target=lambda: time.sleep(0.5))   # noqa: SLF001 - a message in progress
        self.a._thread.start()   # noqa: SLF001
        out = self.a.tool_call("read_rig", {"path": "/api/assistant"})
        self.assertTrue(out["is_error"])
        self.assertIn("not readable", out["text"])
        out = self.a.tool_call("request_action", {"action": "roof_open", "why": "x"})
        self.assertTrue(out["is_error"])
        self.assertFalse([c for c in self.calls if c[0] == "POST"])


class McpServer(unittest.TestCase):
    """mcp_server.py speaks MCP over stdio and hands every call to AstroCave."""

    def test_initialize_list_and_call(self):
        got = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                got.append((self.headers.get("Authorization"), self.path, body))
                out = json.dumps({"text": "parked", "is_error": False}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        with tempfile.TemporaryDirectory() as d:
            specs = Path(d) / "tools.json"
            specs.write_text(json.dumps(actions.tool_specs()))
            env = {**os.environ, "ACAVE_TOOL_URL": f"http://127.0.0.1:{srv.server_port}/api/assistant/tool",
                   "ACAVE_TOOL_TOKEN": "tok", "ACAVE_TOOL_SPECS": str(specs)}
            p = subprocess.Popen([sys.executable, str(MCP_SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 text=True, env=env)
            self.addCleanup(p.kill)

            def ask(msg):
                p.stdin.write(json.dumps(msg) + "\n")
                p.stdin.flush()
                return json.loads(p.stdout.readline()) if "id" in msg else None
            init = ask({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"protocolVersion": "2025-06-18", "capabilities": {}}})
            self.assertEqual(init["result"]["serverInfo"]["name"], "astrocave")
            ask({"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools = ask({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
            self.assertEqual({t["name"] for t in tools}, {"read_rig", "request_action"})
            r = ask({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                     "params": {"name": "read_rig", "arguments": {"path": "/api/status"}}})
            self.assertEqual(r["result"]["content"][0]["text"], "parked")
            self.assertEqual(got, [("Bearer tok", "/api/assistant/tool", {"name": "read_rig",
                                                                          "input": {"path": "/api/status"}})])
            r = ask({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "Bash", "arguments": {}}})
            self.assertTrue(r["result"]["isError"])
            self.assertEqual(len(got), 1)   # never passed on


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class ToolTokenWall(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.server.token = "s3cret"
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)

    def tearDown(self):
        self.f.close()

    def test_the_tool_token_opens_only_the_tool_path(self):
        t = {"Authorization": f"Bearer {self.app.state.assistant_tool_token}"}
        for method, path in (("GET", "/api/status"), ("POST", "/api/mount/park"), ("GET", "/api/assistant"),
                             ("POST", "/api/assistant/answer")):
            self.assertEqual(self.c.request(method, path, headers=t, json={}).status_code, 403, path)
        r = self.c.post("/api/assistant/tool", headers=t, json={"name": "read_rig", "input": {"path": "/api/status"}})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["is_error"])   # no message in progress: nothing runs

    def test_the_users_token_cannot_call_tools_directly(self):
        r = self.c.post("/api/assistant/tool", headers={"Authorization": "Bearer s3cret"},
                        json={"name": "read_rig", "input": {"path": "/api/status"}})
        self.assertEqual(r.status_code, 403)


if __name__ == "__main__":
    unittest.main()
