"""AstroCave watches its own long jobs: anything the app starts it should see through, and a hung job must not go
unseen for hours.

Every few minutes each running job of the queues it is given (transient searches and follow-ups, processing) is
fingerprinted by what it reports (state, step, progress, log length). A job whose fingerprint has not changed for
STALL_MIN minutes while it says it is running gets one alert ("stalled at <step> for N min"), and one more when it
moves again. The queues' own rule (a job with no word for hours goes back in the queue) stays as it is; this only
tells the user sooner. No host imports.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

STALL_MIN = 45.0
LOOK_S = 300.0
RUNNING = ("claimed", "running")


class JobWatch:
    def __init__(self, queues: dict[str, Callable[[], list[dict]]], alarm: Callable[[str], None],
                 clock: Callable[[], float] = time.time, stall_min: float = STALL_MIN):
        self.queues, self.alarm, self.clock, self.stall_s = queues, alarm, clock, stall_min * 60.0
        self.seen: dict[str, dict] = {}     # job key -> {"fp", "since", "told"}
        self._stop = threading.Event()

    @staticmethod
    def _fp(j: dict) -> tuple:
        return (j.get("state"), j.get("step"), round(float(j.get("progress") or 0.0), 3), len(j.get("log") or []))

    def look(self) -> list[str]:
        """One pass; returns the alerts sent."""
        now = self.clock()
        sent, live = [], set()
        for qname, jobs in self.queues.items():
            try:
                rows = jobs() or []
            except Exception:  # noqa: BLE001 - one queue away: the others still count
                continue
            for j in rows:
                if j.get("state") not in RUNNING:
                    continue
                key = f"{qname}:{j.get('id')}"
                live.add(key)
                fp = self._fp(j)
                s = self.seen.get(key)
                if s is None or s["fp"] != fp:
                    if s and s.get("told"):
                        msg = f"{qname} job {self._name(j)} is moving again ({j.get('step') or j.get('state')})"
                        self.alarm(msg)
                        sent.append(msg)
                    self.seen[key] = {"fp": fp, "since": now, "told": False}
                    continue
                if not s["told"] and now - s["since"] >= self.stall_s:
                    s["told"] = True
                    msg = (f"{qname} job {self._name(j)} has not moved for {round((now - s['since']) / 60)} min "
                           f"(at \"{j.get('step') or j.get('state')}\", {float(j.get('progress') or 0):.0%}): "
                           "stalled? It goes back in the queue by itself after hours of silence")
                    self.alarm(msg)
                    sent.append(msg)
        for k in [k for k in self.seen if k not in live]:
            del self.seen[k]
        return sent

    @staticmethod
    def _name(j: dict) -> str:
        return str(j.get("object") or j.get("target") or j.get("frames_target") or j.get("id") or "?")[:60]

    def start(self) -> JobWatch:
        def loop() -> None:
            while not self._stop.wait(LOOK_S):
                try:
                    self.look()
                except Exception:  # noqa: BLE001
                    pass
        threading.Thread(target=loop, name="jobwatch", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()
