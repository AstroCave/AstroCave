"""Signing the AI tools in from the web page: the tool's own sign-in runs in a pseudo-terminal."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.ailogin import AiSignIn
from acave_api.guidetune import AiAdvisor
from acave_devices.errors import DeviceError

FAKE = """#!{py}
import os, sys
mark = os.environ["FAKE_MARK"]
if sys.argv[1:3] == ["auth", "status"]:
    print('{{"loggedIn": %s}}' % ("true" if os.path.exists(mark) else "false")); sys.exit(0)
if sys.argv[1:3] == ["auth", "logout"]:
    os.path.exists(mark) and os.remove(mark); sys.exit(0)
print("Opening browser to sign in...")
print("If the browser didn't open, visit: https://claude.example/oauth/authorize?code=true&state=abc")
sys.stdout.write("\\x1b[1mPaste code here if prompted >\\x1b[0m "); sys.stdout.flush()
code = sys.stdin.readline().strip()
if code == "good-code":
    open(mark, "w").write("x"); print("Login successful.")
else:
    print("Invalid code"); sys.exit(1)
"""


class SignInTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        exe = self.d / "claude"
        exe.write_text(FAKE.format(py=sys.executable))
        exe.chmod(0o755)
        os.environ["FAKE_MARK"] = str(self.d / "signed")
        ai = AiAdvisor(self.d)
        ai.find = staticmethod(lambda name: str(exe) if name == "claude" else None)
        self.s = AiSignIn(ai, home=self.d)

    def tearDown(self):
        self.s.cancel()
        os.environ.pop("FAKE_MARK", None)
        shutil.rmtree(self.d, ignore_errors=True)

    def wait(self, cond, what):
        for _ in range(200):
            if cond():
                return
            time.sleep(0.05)
        self.fail(f"{what}: {self.s.status()}")

    def test_link_shown_code_passed_back_and_signed_in(self):
        self.assertFalse(self.s.signed_in("claude"))
        self.s.start("claude")
        self.wait(lambda: self.s.status()["waiting_for_code"], "asks for the code")
        st = self.s.status()
        self.assertEqual(st["links"], ["https://claude.example/oauth/authorize?code=true&state=abc"])
        self.assertNotIn("\x1b", st["output"])                       # terminal codes cleaned for the page
        with self.assertRaises(DeviceError):
            self.s.send("two\nlines")
        self.s.send("good-code")
        self.wait(lambda: self.s.state != "running", "finished")
        self.assertEqual(self.s.state, "done", self.s.status())
        self.assertTrue(self.s.signed_in("claude"))
        self.s.sign_out("claude")
        self.assertFalse(self.s.signed_in("claude"))

    def test_wrong_code_and_cancel(self):
        self.s.start("claude")
        self.wait(lambda: self.s.status()["waiting_for_code"], "asks for the code")
        self.s.send("bad")
        self.wait(lambda: self.s.state != "running", "finished")
        self.assertEqual(self.s.state, "failed")
        self.s.start("claude")
        self.wait(lambda: self.s.status()["waiting_for_code"], "asks again")
        self.s.cancel()
        self.assertEqual(self.s.state, "cancelled")
        self.s.start("claude")                                      # straight away: the old one's output stays out
        self.wait(lambda: self.s.status()["waiting_for_code"], "asks once more")
        self.assertEqual(self.s.status()["output"].count("Opening browser"), 1)
        with self.assertRaisesRegex(DeviceError, "not installed"):
            self.s.start("gemini")

    def test_gemini_ended_once_its_credentials_are_saved(self):
        exe = self.d / "gemini"
        exe.write_text(f"""#!{sys.executable}
import os, sys, time
print("Please visit the following URL to authorize the application:\\n\\nhttps://accounts.example/auth?x=1\\n")
sys.stdout.write("Enter the authorization code: "); sys.stdout.flush()
sys.stdin.readline()
open(os.path.join(os.environ["HOME"], ".gemini", "oauth_creds.json"), "w").write("{{}}")
time.sleep(60)   # its chat screen would stay open
""")
        exe.chmod(0o755)
        self.s.ai.find = staticmethod(lambda name: str(exe))
        os.environ["HOME_SAVED"] = os.environ.get("HOME", "")
        os.environ["HOME"] = str(self.d)
        try:
            self.s.start("gemini")
            self.wait(lambda: self.s.status()["waiting_for_code"], "asks for the code")
            self.assertEqual(self.s.status()["links"], ["https://accounts.example/auth?x=1"])
            self.s.send("4/abc")
            self.wait(lambda: self.s.state != "running", "ended after signing in")
            self.assertEqual(self.s.state, "done")
        finally:
            os.environ["HOME"] = os.environ.pop("HOME_SAVED")

    def test_chatgpt_browser_address_delivered_to_the_pi(self):
        exe = self.d / "codex"
        exe.write_text(f"""#!{sys.executable}
import http.server, os, sys
if sys.argv[1:3] == ["login", "status"]:
    ok = os.path.exists(os.environ["FAKE_MARK"]); print("Logged in using ChatGPT" if ok else "Not logged in"); sys.exit(0 if ok else 1)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        good = self.path.startswith("/auth/callback?code=good")
        self.send_response(200 if good else 400); self.end_headers(); self.wfile.write(b"ok")
        if good:
            open(os.environ["FAKE_MARK"], "w").write("x"); print("Successfully logged in"); sys.stdout.flush(); os._exit(0)
    def log_message(self, *a): pass
srv = http.server.HTTPServer(("127.0.0.1", 1455), H)
print("Starting local login server on http://localhost:1455.")
print("If your browser did not open, navigate to this URL to authenticate:\\n\\nhttps://auth.example/oauth/authorize?x=1\\n")
sys.stdout.flush()
srv.serve_forever()
""")
        exe.chmod(0o755)
        self.s.ai.find = staticmethod(lambda name: str(exe))
        self.s.start("chatgpt")
        self.wait(lambda: self.s.status()["waiting_for_code"], "waits for the browser address")
        st = self.s.status()
        self.assertEqual((st["paste"], st["links"]), ("address", ["https://auth.example/oauth/authorize?x=1"]))
        for bad in ("http://evil.example:1455/auth/callback?code=good", "http://127.0.0.1:22/auth/callback?code=good",
                    "http://127.0.0.1:1455/other?code=good", "good-code"):
            with self.assertRaisesRegex(DeviceError, "whole address"):
                self.s.send(bad)
        time.sleep(0.3)  # the stand-in's server is listening by now
        self.s.send("http://127.0.0.1:1455/auth/callback?code=good123&scope=openid&state=s")
        self.wait(lambda: self.s.state != "running", "finished")
        self.assertEqual(self.s.state, "done", self.s.status())

    def test_gemini_google_signin_chosen_and_settings_kept(self):
        f = self.d / ".gemini" / "settings.json"
        f.parent.mkdir()
        f.write_text('{"ui": {"theme": "dark"}}')
        self.s._gemini_google_signin()
        self.assertEqual(f.read_text().count("oauth-personal"), 1)
        self.assertIn('"theme": "dark"', f.read_text())


if __name__ == "__main__":
    unittest.main()
