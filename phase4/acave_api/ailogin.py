"""Signing the AI command-line tools into the user's accounts from the web page.

Each tool's own sign-in normally runs in a terminal. AstroCave runs it on the Pi (as the service user, so the
credentials land where the guide advisor's calls look for them) in a pseudo-terminal, shows its output on
the page with the links made clickable, and passes back what the user types (a pasted code):

* Claude Code: ``claude auth login --claudeai`` prints a link; the sign-in page then shows a code to paste
  back ("Paste code here if prompted").
* OpenAI Codex CLI: ``codex login`` prints a link and waits on the Pi's own port 1455 for the browser to come
  back. After signing in, the user's browser is sent to ``http://127.0.0.1:1455/auth/callback?...`` and shows
  "can't connect" (that address is the Pi, not their computer); they paste that address here and AstroCave
  delivers it to the tool on the Pi. ``codex login --device-auth`` (a one-time code) is the alternative,
  but ChatGPT only accepts it when device code sign-in is switched on in the account's security settings.
* Google Gemini CLI: has no separate login command (and refuses manual sign-in in its one-shot ``-p``
  mode). With Google sign-in chosen in its settings and ``NO_BROWSER=true``, its interactive start prints a
  Google link and asks for the authorization code; once its credentials file appears AstroCave ends it.

Only one sign-in runs at a time; it is stopped after 15 minutes. The output is kept in memory for the page
only (never logged): it holds one-time sign-in codes. Whether a tool is signed in is checked with its own
status command (Claude, Codex) or its saved credentials file (Gemini).
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import select
import signal
import struct
import subprocess
import tempfile
import termios
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from acave_devices.errors import DeviceError

from .guidetune import PROVIDERS, AiAdvisor, _account_env

log = logging.getLogger(__name__)
TIMEOUT_S = 900.0
TERM_CODES = re.compile(r"\x1b\[[0-9;?<>=]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[=>()][0-9A-Za-z]?|\r")
URL = re.compile(r"https://[^\s\"'<>]+")

SIGNIN = {
    "claude": ["auth", "login", "--claudeai"],
    "chatgpt": ["login"],
    "chatgpt-device": ["login", "--device-auth"],
    "gemini": [],  # its interactive start signs in first; AstroCave ends it once the credentials are saved
}


def clean(raw: str) -> str:
    t = TERM_CODES.sub("", raw)
    return "".join(ch for ch in t if ch in "\n\t" or ch >= " ")


class AiSignIn:
    def __init__(self, advisor: AiAdvisor, home: Path | None = None) -> None:
        self.ai = advisor
        self.home = home or Path.home()
        self.proc: subprocess.Popen | None = None
        self.fd: int | None = None
        self.provider = ""
        self.mode = ""
        self.state = "idle"  # idle | running | done | failed | cancelled
        self.out = ""
        self.started = 0.0
        self.error = ""
        self._lock = threading.Lock()
        self._signed: dict[str, tuple[float, bool]] = {}

    # ------------------------------------------------------------- sign in
    def start(self, provider: str, mode: str = "") -> dict:
        if provider not in PROVIDERS:
            raise DeviceError(f"provider must be one of {', '.join(PROVIDERS)}")
        how = f"{provider}-{mode}" if mode else provider
        if how not in SIGNIN:
            raise DeviceError(f"unknown sign-in mode {mode!r}")
        exe = self.ai.find(provider)
        if not exe:
            raise DeviceError(f"{PROVIDERS[provider]['label']} is not installed on the Pi (phase4/install-ai.sh)")
        self.cancel()
        env = {**_account_env(), "TERM": "xterm-256color", "BROWSER": "/bin/false", "NO_BROWSER": "true",
               "PATH": os.pathsep.join([str(Path(exe).parent), os.environ.get("PATH", "/usr/bin:/bin")])}
        if provider == "gemini":
            self._gemini_google_signin()
        master, slave = os.openpty()
        # wide, so long sign-in links are not wrapped across lines
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 400, 0, 0))
        cwd = tempfile.mkdtemp(prefix="acave-signin-")
        try:
            self.proc = subprocess.Popen([exe, *SIGNIN[how]], stdin=slave, stdout=slave, stderr=slave, cwd=cwd,
                                         env=env, start_new_session=True, close_fds=True)
        finally:
            os.close(slave)
        self.fd, self.provider, self.state, self.out, self.error = master, provider, "running", "", ""
        self.mode = mode
        self.started = time.time()
        self._signed.pop(provider, None)
        threading.Thread(target=self._read, args=(self.proc, master, provider), name="ai-signin", daemon=True).start()
        log.info("AI sign-in started: %s", provider)
        return self.status()

    def _gemini_google_signin(self) -> None:
        """Gemini CLI: choose "Login with Google" in its settings (kept: other settings stay)."""
        f = self.home / ".gemini" / "settings.json"
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError):
            data = {}
        data.setdefault("security", {}).setdefault("auth", {})["selectedType"] = "oauth-personal"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data, indent=2) + "\n")

    def _read(self, proc: subprocess.Popen, fd: int, provider: str) -> None:
        raw = ""
        while True:
            if self.proc is proc and time.time() - self.started > TIMEOUT_S and proc.poll() is None:
                self._kill(proc)
                self.error = "no sign-in within 15 minutes"
            try:
                r, _, _ = select.select([fd], [], [], 0.5)
                if r:
                    data = os.read(fd, 65536)
                    if not data:
                        break
                    raw = (raw + data.decode("utf-8", "replace"))[-60000:]
                    if self.proc is proc:  # a cancelled sign-in must not write over the next one
                        self.out = clean(raw)[-8000:]
                elif proc.poll() is not None:
                    break
                if provider == "gemini" and self.proc is proc and proc.poll() is None and self._gemini_saved():
                    self._kill(proc)  # signed in: its chat screen is not needed
            except OSError:  # the tool closed its terminal
                break
        rc = proc.wait()
        with self._lock:
            if self.proc is proc:
                try:
                    os.close(fd)
                except OSError:
                    pass
                self.fd = None
                if self.state == "running":
                    ok = self.signed_in(provider, fresh=True)
                    self.state = "done" if ok else "failed"
                    if not ok and not self.error:
                        self.error = f"the sign-in ended (exit {rc}) but {PROVIDERS[provider]['label']} is not signed in"
                log.info("AI sign-in %s: %s", provider, self.state)

    def _gemini_saved(self) -> bool:
        f = self.home / ".gemini" / "oauth_creds.json"
        return f.exists() and f.stat().st_mtime >= self.started - 1

    def send(self, text: str) -> dict:
        """Type a line into the sign-in (a pasted code)."""
        if self.state != "running" or self.fd is None:
            raise DeviceError("no sign-in is waiting for input")
        text = text.strip()
        if not text or len(text) > 4000 or any(ord(c) < 32 for c in text):
            raise DeviceError("paste the code as one line")
        if self.provider == "chatgpt" and not self.mode:
            self._deliver_callback(text)
        else:
            os.write(self.fd, text.encode() + b"\r")
        return self.status()

    def _deliver_callback(self, text: str) -> None:
        """ChatGPT: hand the browser's 127.0.0.1:1455 address (pasted) to the sign-in waiting on the Pi."""
        u = urllib.parse.urlsplit(text)
        if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost") or u.port != 1455 \
                or not u.path.startswith("/auth/callback") or "code=" not in u.query:
            raise DeviceError("paste the whole address your browser shows after signing in "
                              "(it starts with http://127.0.0.1:1455/auth/callback?code=...)")
        try:
            direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local: never through a proxy
            with direct.open(f"http://127.0.0.1:1455{u.path}?{u.query}", timeout=60) as r:
                r.read()
        except urllib.error.HTTPError as exc:  # the tool answered: its own message shows in the output
            log.info("ChatGPT sign-in callback: HTTP %s", exc.code)
        except OSError as exc:
            raise DeviceError(f"the sign-in on the Pi is no longer waiting ({exc}): start it again") from exc

    def cancel(self) -> None:
        with self._lock:
            if self.proc and self.proc.poll() is None:
                self._kill(self.proc)
                if self.state == "running":
                    self.state = "cancelled"

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

    def status(self) -> dict:
        urls = list(dict.fromkeys(URL.findall(self.out)))
        urls = [u for u in urls if "127.0.0.1:1455" not in u and "localhost:1455" not in u]
        codes = re.findall(r"\b[A-Z0-9]{4}-[A-Z0-9]{4,5}\b", self.out) if self.mode == "device" else []
        browser_back = self.provider == "chatgpt" and not self.mode and "1455" in self.out
        return {"provider": self.provider, "mode": self.mode, "state": self.state, "output": self.out[-4000:],
                "links": urls[-3:], "code": codes[-1] if codes else "", "error": self.error,
                "paste": "address" if browser_back else "code" if self.provider != "chatgpt" else "",
                "waiting_for_code": self.state == "running" and (browser_back or bool(
                    re.search(r"(paste|enter)[^\n]{0,40}code[^\n]*$", self.out.strip(), re.I | re.S)))}

    # ---------------------------------------------------- signed in or not
    def signed_in(self, provider: str, fresh: bool = False) -> bool | None:
        """True / False, or None when the tool is not installed (cached for a minute)."""
        cached = self._signed.get(provider)
        if cached and not fresh and time.time() - cached[0] < 60:
            return cached[1]
        exe = self.ai.find(provider)
        if not exe:
            return None
        ok = False
        try:
            if provider == "gemini":
                ok = (self.home / ".gemini" / "oauth_creds.json").exists()
            else:
                args = [exe, "auth", "status", "--json"] if provider == "claude" else [exe, "login", "status"]
                r = subprocess.run(args, capture_output=True, text=True, timeout=30, env=_account_env(),
                                   stdin=subprocess.DEVNULL, cwd=tempfile.gettempdir())
                if provider == "claude":
                    try:
                        ok = bool(json.loads(r.stdout).get("loggedIn"))
                    except ValueError:
                        ok = False
                else:
                    ok = r.returncode == 0 and "logged in" in (r.stdout + r.stderr).lower() \
                        and "not logged in" not in (r.stdout + r.stderr).lower()
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        self._signed[provider] = (time.time(), ok)
        return ok

    def sign_out(self, provider: str) -> None:
        exe = self.ai.find(provider)
        if not exe:
            raise DeviceError(f"{provider} is not installed")
        if provider == "gemini":
            (self.home / ".gemini" / "oauth_creds.json").unlink(missing_ok=True)
        else:
            args = [exe, "auth", "logout"] if provider == "claude" else [exe, "logout"]
            subprocess.run(args, capture_output=True, timeout=30, env=_account_env(), stdin=subprocess.DEVNULL,
                           cwd=tempfile.gettempdir())
        self._signed.pop(provider, None)
