"""The assistant's unattended jobs: diagnose problems, watch the sign-in, morning summary.

Each job only hands the rig's assistant a message: it reads the rig with its read tools and answers in its chat. Its
rules still apply (an action would wait for the user's click on its card), and these messages tell it not to ask for
any. Nothing here moves anything, and nothing here depends on the AI: when the rig has no brain, or the assistant is
busy with the user, the job is skipped and the routine and the alarms go on as before.

* **Diagnose**: a problem the run watcher (or the health checks) raises at level "bad" is handed to the assistant for
  a short diagnosis and suggested fix; the phone alert for that problem says the chat has it. Once per problem text
  per DIAGNOSE_REPEAT_S, at most DIAGNOSE_DAY a day (each message uses the user's plan).
* **Sign-in watch**: once a day the Claude sign-in is checked (``claude auth status``, local and free); when it was
  working and has lapsed, the phone is told, so the reviews and diagnoses never stop silently.
* **Night summary**: when the night's report is written, the assistant writes a plain summary: what went well, what
  to change tomorrow.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

log = logging.getLogger(__name__)

DIAGNOSE_REPEAT_S = 1800.0
DIAGNOSE_DAY = 6
SIGNIN_EVERY_S = 86400.0


class AiJobs:
    def __init__(self, brain: Callable[[], bool], busy: Callable[[], bool], send: Callable[[str], None],
                 notify: Callable[[str, str, str], None], signed_in: Callable[[], bool | None] | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.brain, self.busy, self.send, self.notify = brain, busy, send, notify
        self.signed_in, self.clock = signed_in, clock
        self._lock = threading.Lock()
        self._diag: dict[str, float] = {}
        self._day: tuple[str, int] = ("", 0)
        self._signin_checked = 0.0
        self._signin_was: bool | None = None
        self.last: dict = {}

    def _can(self) -> str:
        """"" when a job may go to the assistant now, else why not."""
        try:
            if not self.brain():
                return "no AI sign-in on this rig"
            if self.busy():
                return "the assistant is busy with you"
        except Exception as exc:  # noqa: BLE001
            return f"the assistant did not answer ({exc})"
        return ""

    def _hand(self, kind: str, text: str) -> bool:
        why = self._can()
        if why:
            log.info("ai job %s skipped: %s", kind, why)
            self.last = {"kind": kind, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock())),
                         "done": False, "why": why}
            return False
        try:   # marked: in the chat these read as the user's messages otherwise
            self.send("(Automatic, from AstroCave: not typed by you) " + text)
        except Exception as exc:  # noqa: BLE001 - the job is extra
            log.info("ai job %s not sent: %s", kind, exc)
            self.last = {"kind": kind, "done": False, "why": str(exc)[:200]}
            return False
        self.last = {"kind": kind, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock())), "done": True}
        return True

    # ------------------------------------------------------------------ the jobs
    def diagnose(self, problem: str) -> bool:
        """A problem raised at level "bad": True when the assistant has been asked to look into it."""
        now = self.clock()
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        with self._lock:
            if now - self._diag.get(problem, -1e18) < DIAGNOSE_REPEAT_S:
                return False
            n = self._day[1] if self._day[0] == day else 0
            if n >= DIAGNOSE_DAY:
                return False
        ok = self._hand("diagnose", (
            f"AstroCave raised a problem on this rig just now: \"{problem}\". Read the rig's state and recent logs "
            "(/api/status, /api/sequence, /api/nightwatch, /api/journal, and anything else relevant) and write a "
            "short diagnosis: what most likely happened, and what the user should do. Do not ask for any action: "
            "the user is probably away; they will read this later."))
        if ok:
            with self._lock:
                self._diag[problem] = now
                self._day = (day, n + 1)
        return ok

    def night_summary(self, report_summary: str) -> bool:
        return self._hand("summary", (
            f"The night's plan has ended. Its report says: \"{report_summary}\". Read the report (/api/nightwatch, "
            "Science reports) and the journal, then write a plain summary in at most six short lines: what went "
            "well, what did not, and what to change for tomorrow night. Do not ask for any action."))

    def check_signin(self) -> bool | None:
        """Once a day: the Claude sign-in still works? The phone is told when it was working and has lapsed."""
        if self.signed_in is None:
            return None
        now = self.clock()
        if now - self._signin_checked < SIGNIN_EVERY_S:
            return self._signin_was
        self._signin_checked = now
        try:
            ok = self.signed_in()
        except Exception:  # noqa: BLE001
            ok = None
        if ok is False and self._signin_was is not False:   # lapsed (or found lapsed at the first check): once
            self.notify("AI sign-in", "The assistant's AI sign-in on this rig has lapsed: the plan reviews, "
                                      "diagnoses and summaries have stopped. Sign in again in Settings > AI.", "warn")
        if ok is not None:
            self._signin_was = ok
        return ok

    def status(self) -> dict:
        return {"last": dict(self.last), "signed_in": self._signin_was,
                "diagnoses_today": self._day[1] if self._day[0] == time.strftime("%Y-%m-%d", time.gmtime(self.clock())) else 0}
