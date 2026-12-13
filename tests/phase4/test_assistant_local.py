"""The advisor on a local model: OpenAI-style servers (Ollama, LM Studio), own network only."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.assistant import brains
from acave_api.assistant.core import Assistant
from acave_devices.errors import ConfigError, DeviceError


class Translation(unittest.TestCase):
    def test_claude_form_to_openai_and_back(self):
        msgs = [{"role": "user", "content": "trim M 101"},
                {"role": "assistant", "content": [{"type": "text", "text": "reading"},
                                                  {"type": "tool_use", "id": "c1", "name": "read_rig",
                                                   "input": {"path": "/api/sequence"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "{}"}]}]
        out = brains.LocalBrain.to_openai("RULES", msgs)
        self.assertEqual(out[0], {"role": "system", "content": "RULES"})
        self.assertEqual(out[2]["tool_calls"][0]["function"]["name"], "read_rig")
        self.assertEqual(json.loads(out[2]["tool_calls"][0]["function"]["arguments"]), {"path": "/api/sequence"})
        self.assertEqual(out[3], {"role": "tool", "tool_call_id": "c1", "content": "{}"})
        content, stop = brains.LocalBrain.from_openai({"message": {"content": "", "tool_calls": [
            {"id": "x", "function": {"name": "request_action", "arguments": '{"action": "plan_change"}'}}]},
            "finish_reason": "tool_calls"})
        self.assertEqual(stop, "tools")
        self.assertEqual(content[0]["input"], {"action": "plan_change"})
        content, stop = brains.LocalBrain.from_openai({"message": {"content": "done"}, "finish_reason": "stop"})
        self.assertEqual((content, stop), ([{"type": "text", "text": "done"}], "end"))

    def test_only_addresses_on_the_users_own_network(self):
        for ok in ("http://192.168.1.5:11434/v1", "http://127.0.0.1:11434/v1", "http://pc.local:1234/v1",
                   "http://192.168.1.4:8080/v1"):
            self.assertTrue(brains.private_url(ok), ok)
        for bad in ("https://api.example.com/v1", "http://8.8.8.8:11434/v1", "ftp://10.0.0.1/", "nonsense"):
            self.assertFalse(brains.private_url(bad), bad)
        with self.assertRaises(brains.BrainError):
            brains.LocalBrain("https://api.example.com/v1", "m")


class LocalBackend(unittest.TestCase):
    def test_no_key_no_cost_and_settings_checked(self):
        with tempfile.TemporaryDirectory() as d:
            seen = []

            class Brain:
                def turn(self, system, tools, messages):
                    return brains.Reply([{"type": "text", "text": "hello"}], "end", ["hello"], [], 0.0, "local: m")

            a = Assistant(Path(d), "rig", "0.13.339", lambda m, p, b: (200, {}),
                          brain_factory=lambda *args: (seen.append(args), Brain())[1])
            a.update_settings({"backend": "local"})
            with self.assertRaises(DeviceError):
                a.send("hi")                                   # no address or model yet
            with self.assertRaises(ConfigError):
                a.update_settings({"local_url": "https://api.example.com/v1"})
            a.update_settings({"local_url": "http://192.168.1.5:11434/v1", "local_model": "qwen3-coder-next"})
            self.assertFalse(a.status()["paid"])
            a.send("hi")
            end = time.time() + 5
            while a.running() and time.time() < end:
                time.sleep(0.01)
            self.assertEqual(seen[0][:3], ("local", "http://192.168.1.5:11434/v1", "qwen3-coder-next"))
            self.assertTrue(any(e.get("text") == "hello" for e in a.transcript))


if __name__ == "__main__":
    unittest.main()


class ForumLibrary(unittest.TestCase):
    """The advisor reads the AstroIntel forum library (read_rig /forum/search?q=...)."""

    def setUp(self):
        import threading  # noqa: PLC0415
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: PLC0415
        self.seen = []
        seen = self.seen

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):  # noqa: N802
                seen.append(self.path)
                data = json.dumps({"query": "q", "results": [{"kind": "forum_post", "title": "Backfocus",
                                   "source": "https://forum.example.org/topic/1/", "author": "member",
                                   "text": "55 mm worked; my Pi is 10.1.2.3"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.a = Assistant(Path(tempfile.mkdtemp()), "test", "0", lambda m, p, b: (200, {}))

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def read(self):
        return self.a._tool({"id": "t", "name": "read_rig", "input": {"path": "/forum/search?q=reducer backfocus&limit=3"}})

    def test_off_until_set_and_local_only_by_default(self):
        self.assertIn("no forum library", self.read()["content"])
        self.a.update_settings({"knowledge_url": f"http://127.0.0.1:{self.srv.server_port}"})
        self.assertIn("local model only", self.read()["content"])    # Claude (the default): not without the person's say
        self.assertEqual(self.seen, [])
        self.a.update_settings({"backend": "local", "local_url": "http://127.0.0.1:1/v1", "local_model": "m"})
        out = self.read()["content"]
        self.assertIn("forum.example.org/topic/1", out)
        self.assertIn("(address hidden)", out)
        self.assertNotIn("10.1.2.3", out)
        self.assertTrue(self.seen[0].startswith("/search?q=reducer+backfocus&limit=3"))

    def test_cloud_when_the_user_allows_it_and_address_checked(self):
        self.a.update_settings({"knowledge_url": f"http://127.0.0.1:{self.srv.server_port}", "knowledge_with_cloud": True})
        self.assertIn("member", self.read()["content"])
        with self.assertRaises(ConfigError):
            self.a.update_settings({"knowledge_url": "https://example.com:8792"})
