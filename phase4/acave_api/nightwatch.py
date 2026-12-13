"""The run watcher: watch the night while nobody is looking, send what needs the user to the phone, and a report
when the night is over.

It only watches and tells: it moves nothing and changes no setting (the plan's own recovery, 0.13.293, and the
health service's driver restarts do the fixing). Every minute while a plan is waiting or running:

* the plan failed: an alarm at once (the error);
* the plan stalled: no frame taken and no new step for ``stall_s`` (at least 20 min, or three of the longest
  exposure left plus 10 min);
* the cooler: off during the plan, or more than ``COOLER_OFF_C`` above its set point for ``COOLER_GRACE_S``;
* guiding: the plan guides, is taking frames, and PHD2 has not been guiding for ``GUIDE_GRACE_S``;
* the data disk: under ``DISK_MIN_GB`` free;
* the end: a plan that ends by parking and is not parked ``PARK_GRACE_S`` after it finished.

Each problem is raised once (and "fine again" once it clears). When a plan ends (done, stopped or failed) the
night's report is written (nightreport.py) and its summary goes to the phone.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

TICK_S = 60.0
STALL_MIN_S = 1200.0
COOLER_OFF_C = 3.0
COOLER_GRACE_S = 600.0
GUIDE_GRACE_S = 600.0
DISK_MIN_GB = 5.0
PARK_GRACE_S = 900.0
ACTIVE = ("waiting", "running")
ENDED = ("done", "stopped", "failed")


class NightWatch:
    def __init__(self, plan: Callable[[], dict], camera: Callable[[], dict], guide: Callable[[], dict],
                 parked: Callable[[], bool | None], disk_free_gb: Callable[[], float | None],
                 alarm: Callable[[str, str], None], ended: Callable[[dict], None],
                 clock: Callable[[], float] = time.time,
                 cooler_on: Callable[[], None] | None = None) -> None:
        self.plan, self.camera, self.guide, self.parked, self.disk_free_gb = plan, camera, guide, parked, disk_free_gb
        # a cooler found off at a plan's start is turned back on, not only warned about
        self.cooler_on = cooler_on
        self.alarm, self.ended, self.clock = alarm, ended, clock
        self._prev_state = ""
        self._sig: tuple | None = None
        self._sig_since = 0.0
        self._raised: set[str] = set()
        self._since: dict[str, float] = {}
        self._finished_at: float | None = None
        self._finished_park = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.last_check = ""

    # ------------------------------------------------------------------ one look
    def _raise(self, key: str, text: str, level: str = "bad") -> None:
        if key not in self._raised:
            self._raised.add(key)
            self.alarm(text, level)

    def _clear(self, key: str, text: str) -> None:
        if key in self._raised:
            self._raised.discard(key)
            self.alarm(text, "ok")

    def _held(self, key: str, bad: bool, now: float, grace: float) -> bool:
        """True when ``bad`` has held for ``grace`` seconds."""
        if not bad:
            self._since.pop(key, None)
            return False
        self._since.setdefault(key, now)
        return now - self._since[key] >= grace

    @staticmethod
    def stall_s(p: dict) -> float:
        longest = 0.0
        for t in (p.get("plan") or {}).get("targets") or []:
            for r in t.get("rows") or []:
                if r.get("enabled", True) and r.get("count", 0) > r.get("done", 0):
                    longest = max(longest, float(r.get("exposure_s") or 0))
        return max(STALL_MIN_S, 3 * longest + 600)

    def check(self) -> None:
        now = self.clock()
        p = self.plan()
        state = p.get("state", "")
        prev, self._prev_state = self._prev_state, state

        if state in ENDED and prev in ACTIVE:   # the plan has just ended
            for k in [k for k in self._raised if k != "disk"]:
                self._raised.discard(k)
            self._since.clear()
            if state == "failed":
                self.alarm(f"The plan failed: {p.get('error') or p.get('step') or 'see the log'}", "bad")
            opts = (p.get("plan") or {}).get("options") or {}
            self._finished_at, self._finished_park = now, state == "done" and opts.get("end_action") == "park"
            if not (prev == "waiting" and state == "stopped"):   # stopped before it began: nothing to report
                try:
                    self.ended(p)
                except Exception as exc:  # noqa: BLE001 - the report is extra; the watch goes on
                    log.warning("night watch: the report: %s", exc)
        if state in ACTIVE:
            self._finished_at = None
        elif self._finished_at is not None and self._finished_park:
            if now - self._finished_at >= PARK_GRACE_S:
                if self.parked() is False:
                    self.alarm("The plan finished but the mount is not parked: check it (roof!)", "bad")
                self._finished_at = None
        if state not in ACTIVE:
            self._sig = None
            return

        # stalled: no frame and no new step
        sig = (p.get("frames_left"), p.get("step"), tuple(p.get("current") or ()))
        if sig != self._sig:
            self._sig, self._sig_since = sig, now
            self._clear("stall", "The plan is moving again")
        elif state == "running" and now - self._sig_since >= self.stall_s(p):
            mins = (now - self._sig_since) / 60
            self._raise("stall", f"The plan has not moved for {mins:.0f} min (step: {p.get('step') or '?'})")

        # the cooler
        try:
            c = self.camera() or {}
        except Exception:  # noqa: BLE001 - no camera status: the plan itself reports camera failures
            c = {}
        if c.get("cooler_on") is False:
            if self._held("cooler_off", True, now, 120) and "cooler_off" not in self._raised:
                done = ""
                if self.cooler_on is not None:
                    try:
                        self.cooler_on()
                        done = ": turned it back on"
                    except Exception as exc:  # noqa: BLE001 - the warning still goes out
                        done = f": could not turn it on ({exc})"
                self._raise("cooler_off", f"The camera cooler is off during the plan{done}", "warn")
        else:
            self._held("cooler_off", False, now, 0)
            self._clear("cooler_off", "The camera cooler is on again")
        t, target = c.get("temperature_c"), c.get("cooler_target_c")
        warm = c.get("cooler_on") and isinstance(t, (int, float)) and isinstance(target, (int, float)) \
            and t > target + COOLER_OFF_C
        if self._held("cooler_warm", bool(warm), now, COOLER_GRACE_S):
            self._raise("cooler_warm", f"The camera is {t * 9 / 5 + 32:.0f} °F, above its set point "
                                       f"{target * 9 / 5 + 32:.0f} °F for over {COOLER_GRACE_S / 60:.0f} min", "warn")
        elif not warm:
            self._clear("cooler_warm", "The camera is back at its set point")

        # guiding, while frames are being taken by a guiding plan
        opts = (p.get("plan") or {}).get("options") or {}
        taking = state == "running" and bool(re.search(r": light [\d.]+ s", str(p.get("step") or "")))
        try:
            g = self.guide() if opts.get("guide") and taking else {}
        except Exception:  # noqa: BLE001
            g = {}
        lost = bool(g) and g.get("state") != "Guiding"
        if self._held("guide", lost, now, GUIDE_GRACE_S):
            self._raise("guide", f"Guiding has not been running for {GUIDE_GRACE_S / 60:.0f} min while frames are "
                                 f"taken (PHD2: {g.get('state') or '?'})", "warn")
        elif not lost:
            self._clear("guide", "Guiding is running again")

        # the data disk
        free = self.disk_free_gb()
        if free is not None and free < DISK_MIN_GB:
            self._raise("disk", f"The data disk has only {free:.1f} GB free", "warn")
        elif free is not None and free > DISK_MIN_GB * 2:
            self._raised.discard("disk")

    # ------------------------------------------------------------------ the thread
    def start(self) -> NightWatch:
        def loop() -> None:
            while not self._stop.wait(TICK_S):
                try:
                    self.check()
                    self.last_check = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))
                except Exception as exc:  # noqa: BLE001 - the watcher never stops for one bad look
                    log.warning("night watch: %s", exc)
        self._thread = threading.Thread(target=loop, name="night-watch", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        return {"watching": self._prev_state in ACTIVE, "plan_state": self._prev_state, "raised": sorted(self._raised),
                "last_check_utc": self.last_check}
