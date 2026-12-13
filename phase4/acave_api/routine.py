"""The daily routine: the harness plans each night without being asked.

Plain code on each rig, no AI needed (code first, AI optional). Each day, on the rig's own clock:

* **Afternoon** (``propose_h`` before dark): the night is worked out. The weather (night planner), tonight's plan
  (nightbuild: the transient survey placed by the forecast, the mosaics around it), the calibration the recent lights
  are missing. The proposal goes to the page (a banner: Load the plan / Not tonight) and to the phone. On a night the
  forecast rules out, it says so, and offers the missing darks instead (they need no sky).
* **You say yes on the rig's page**: the plan is loaded. Nothing starts: the plan waits for the
  roof, and starting it needs your words.
* **Before dark** (``prep_min`` before the plan starts, only for an approved night): the cooler goes on at the set
  point the recent lights were taken at, the pre-flight check runs, and the phone gets "ready: open the roof, then
  Start" with anything the pre-flight found.
* **Morning**: a night with an approved plan that never ran gets a line saying so (the night's report itself comes
  from the run watcher when a plan ends).

When the rig's assistant has a Claude sign-in (or a key), the proposal is also handed to it for a short written review
in its chat (``ai_review``); the routine never waits for it and never depends on it.

Nothing here moves the mount or the roof. The cooler is the only thing it switches, and only on: on a night the user
approved, before dark.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from acave_devices.errors import ConfigError

from .files import write_atomic

log = logging.getLogger(__name__)
TICK_S = 60.0


@dataclass
class RoutineSettings:
    enabled: bool = True
    propose_h: float = 3.0        # the night's proposal this long before dark
    prep_min: float = 45.0        # cooler on and pre-flight this long before the plan starts
    cooler_c: float | None = None # the set point; None: what the recent lights were taken at (else -20 C)
    ai_review: bool = True        # hand the proposal to the assistant for a short review, if it has a brain

    def check(self) -> None:
        if not 0.5 <= self.propose_h <= 12 or not 10 <= self.prep_min <= 180:
            raise ConfigError("propose 0.5-12 h before dark; prepare 10-180 min before the start")
        if self.cooler_c is not None and not -40 <= self.cooler_c <= 10:
            raise ConfigError("cooler set point -40 to 10 C")


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _t(s: str) -> datetime | None:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None
    except ValueError:
        return None


class Routine:
    def __init__(self, state_dir: Path, *, dark_window: Callable[[datetime], tuple[datetime, datetime]],
                 night: Callable[[], dict], build: Callable[[], dict], calib: Callable[[], dict],
                 plan_state: Callable[[], dict], load: Callable[[dict], dict], cooler_on: Callable[[float], None],
                 preflight: Callable[[], dict], notify: Callable[[str, str, str], None],
                 ai: Callable[[str], None] | None = None, local_hm: Callable[[datetime], str] = lambda t: t.strftime("%H:%M"),
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.path = state_dir / "routine.json"
        self.dark_window, self.night, self.build, self.calib = dark_window, night, build, calib
        self.plan_state, self.load, self.cooler_on, self.preflight = plan_state, load, cooler_on, preflight
        self.notify, self.ai, self.hm, self.clock = notify, ai, local_hm, clock
        self.settings = RoutineSettings()
        self.proposal: dict = {}
        self.done: dict[str, list[str]] = {}   # night (dark start, UTC date-hour) -> steps done
        try:
            d = json.loads(self.path.read_text())
            known = {f.name for f in fields(RoutineSettings)}
            self.settings = RoutineSettings(**{k: v for k, v in (d.get("settings") or {}).items() if k in known})
            self.settings.check()
            self.proposal = d.get("proposal") or {}
            self.done = {k: list(v) for k, v in (d.get("done") or {}).items()}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, ConfigError) as exc:
            log.warning("routine: ignoring unreadable %s: %s", self.path.name, exc)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _save(self) -> None:
        keep = dict(sorted(self.done.items())[-14:])
        write_atomic(self.path, json.dumps({"settings": asdict(self.settings), "proposal": self.proposal,
                                            "done": keep}, indent=1, default=str))

    def update_settings(self, changes: dict) -> dict:
        known = {f.name for f in fields(RoutineSettings)}
        bad = sorted(set(changes) - known)
        if bad:
            raise ConfigError(f"unknown setting(s): {', '.join(bad)}")
        new = RoutineSettings(**{**asdict(self.settings), **changes})
        new.enabled, new.ai_review = bool(new.enabled), bool(new.ai_review)
        new.propose_h, new.prep_min = float(new.propose_h), float(new.prep_min)
        new.cooler_c = None if new.cooler_c in (None, "") else float(new.cooler_c)
        new.check()
        self.settings = new
        self._save()
        return self.status()

    def status(self) -> dict:
        return {"settings": asdict(self.settings), "proposal": dict(self.proposal)}

    # ------------------------------------------------------------------ one look
    def tick(self) -> None:
        if not self.settings.enabled:
            return
        now = self.clock()
        start, end = self.dark_window(now)
        key = start.strftime("%Y-%m-%dT%H")
        steps = self.done.setdefault(key, [])
        if "propose" not in steps and start - timedelta(hours=self.settings.propose_h) <= now < end:
            steps.append("propose")
            self._save()
            self.propose(start, end, key)
        p = self.proposal
        if p.get("night") == key and p.get("approved") is True and not p.get("ran"):
            try:
                if self.plan_state().get("state") == "running":
                    p["ran"] = True
                    self._save()
            except Exception:  # noqa: BLE001
                pass
        if p.get("night") == key and p.get("approved") is True and "prep" not in steps:
            begin = _t(p.get("plan_starts_utc", "")) or start
            if begin - timedelta(minutes=self.settings.prep_min) <= now < end:
                steps.append("prep")
                self._save()
                self.prepare(begin)
        # the morning after: an approved night whose plan never started
        for k, s in list(self.done.items()):
            if k == key or "morning" in s:
                continue
            if self.proposal.get("night") == k and self.proposal.get("approved") is True \
                    and not self.proposal.get("ran"):
                s.append("morning")
                self._save()
                self.notify("Last night", "The approved plan did not start (the roof stayed shut, or Start was not "
                                          "pressed). It is still loaded.", "warn")

    # ------------------------------------------------------------------ the steps
    def propose(self, start: datetime, end: datetime, key: str) -> dict:
        try:
            wx = self.night()
        except Exception as exc:  # noqa: BLE001 - the plan does not need the planner's words
            wx = {"verdict": "maybe", "text": f"the night planner did not answer ({exc})"}
        verdict = wx.get("verdict") or "maybe"
        try:
            need = self.calib()
        except Exception:  # noqa: BLE001
            need = {"missing": []}
        darks = [m for m in need.get("missing") or [] if m.get("kind") in ("dark", "bias") and (m.get("on_disk") or 0) < 5]
        out = {"night": key, "made_utc": _iso(self.clock()), "dark_utc": _iso(start), "dawn_utc": _iso(end),
               "verdict": verdict, "weather": wx.get("text") or "", "approved": None, "ran": False,
               "darks_missing": len(darks)}
        if verdict in ("no-go", "no-dark"):
            out.update(kind="no-go", summary=f"Not tonight: {wx.get('text') or 'the forecast rules it out'}."
                       + (f" {len(darks)} dark/bias master{'s are' if len(darks) != 1 else ' is'} missing: the "
                          f"calibration plan can take them with the roof shut, {need.get('dark_way') or 'with the cap on'}."
                          if darks else ""))
        else:
            try:
                b = self.build()
            except Exception as exc:  # noqa: BLE001
                b = {"plan": {"targets": []}, "note": f"tonight's plan could not be worked out ({exc})"}
            targets = (b.get("plan") or {}).get("targets") or []
            tr = b.get("transients") or {}
            if not targets:
                out.update(kind="nothing", summary=b.get("note") or "Nothing to image tonight.")
            else:
                w = b.get("window") or {}
                first = _t(w.get("plan_starts_utc", "")) or start
                out.update(kind="night", plan=b["plan"], plan_starts_utc=_iso(first),
                           blocks=(b.get("blocks") or [])[:40], transients=tr,
                           summary=(f"Tonight {self.hm(first)}-{self.hm(_t(w.get('end_utc', '')) or end)}: "
                                    f"{len(targets)} target{'s' if len(targets) != 1 else ''}"
                                    + (f", transients {tr.get('placement')}" if tr.get("placement") not in (None, "none") else "")
                                    + f". {wx.get('text') or ''}".rstrip()))
        with self._lock:
            self.proposal = out
            self._save()
        self.notify("Tonight", out["summary"] + (" Open AstroCave to load the plan or skip the night."
                                                 if out.get("kind") == "night" else ""), "report")
        if self.ai is not None and self.settings.ai_review and out.get("kind") == "night":
            try:
                self.ai("The daily routine has worked out tonight's plan (read /api/routine and /api/plan/tonight). "
                        "In at most four short lines: is it sensible for the weather, the Moon and the targets' "
                        "altitudes, and is anything worth changing? Do not load or start anything.")
            except Exception as exc:  # noqa: BLE001 - the review is extra
                log.info("routine: no AI review (%s)", exc)
        return out

    def answer(self, yes: bool, calibration: bool = False) -> dict:
        """The user's answer on the page: load tonight's plan (or the calibration plan on a no-go night), or skip."""
        with self._lock:
            p = self.proposal
            if not p:
                raise ConfigError("there is no proposal for tonight")
            if not yes:
                p["approved"] = False
                self._save()
                return self.status()
            if self.plan_state().get("state") in ("running", "starting", "waiting"):
                raise ConfigError("a plan is running: it is not replaced")
            if calibration:
                p["loaded"] = self.load({"calibration": True})
                p["approved"] = True
                p["calibration"] = True   # what was loaded: the get-ready message must not say "open the roof"
            elif p.get("kind") == "night":
                p["loaded"] = self.load(p["plan"])
                p["approved"] = True
                p["calibration"] = False
            else:
                raise ConfigError("there is no plan to load tonight")
            p["approved_utc"] = _iso(self.clock())
            self._save()
        return self.status()

    def prepare(self, begin: datetime) -> None:
        sp = self.settings.cooler_c
        if sp is None:
            try:
                temps = [s.get("temp_c") for s in self.calib().get("setups") or [] if s.get("temp_c") is not None]
                sp = sorted(temps)[len(temps) // 2] if temps else -20.0
            except Exception:  # noqa: BLE001
                sp = -20.0
        notes, trouble = [], False
        try:
            self.cooler_on(float(sp))
            notes.append(f"cooler on to {float(sp) * 9 / 5 + 32:.0f} °F")
        except Exception as exc:  # noqa: BLE001 - said, not hidden
            notes.append(f"the cooler did not go on ({exc})")
            trouble = True
        try:
            pf = self.preflight()
            bad = [f"{i.get('title')}: {i.get('detail')}" for i in pf.get("items") or [] if i.get("state") == "fail"]
            warn = [i.get("title") for i in pf.get("items") or [] if i.get("state") == "warn"]
            notes.append("pre-flight: " + ("; ".join(bad) if bad else "nothing failing")
                         + (f" (to look at: {', '.join(warn)})" if warn else ""))
            trouble = trouble or bool(bad)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"the pre-flight check did not run ({exc})")
            trouble = True
        self.proposal["prepared_utc"] = _iso(self.clock())
        self._save()
        if self.proposal.get("calibration"):
            # darks and bias: never say "open the roof and take the cap off"
            self.notify("Get ready", "The darks and bias are loaded and wait for Start in Autorun: the mount stays parked "
                                     "and the roof stays shut (they go through the wheel's Dark slot, or with the cap on "
                                     "if it has none). " + "; ".join(notes) + ".", "warn" if trouble else "report")
            return
        self.notify("Get ready", f"The plan starts at {self.hm(begin)}: open the roof and take the cap off, then press "
                                 f"Start in Autorun. " + "; ".join(notes) + ".", "warn" if trouble else "report")

    def after_run(self, p: dict) -> dict | None:
        """A plan has ended: when the lights it was taking have darks or bias missing, offer them now, with the roof shut and the cooler
        still on. Not after a calibration plan, and not after a plan stopped before it took anything."""
        name = str((p.get("plan") or {}).get("name") or "")
        if name.lower().startswith("calibration") or p.get("state") not in ("done", "stopped", "failed"):
            return None
        try:
            need = self.calib()
        except Exception:  # noqa: BLE001
            return None
        darks = [m for m in need.get("missing") or [] if m.get("kind") in ("dark", "bias") and (m.get("on_disk") or 0) < 5]
        if not darks:
            return None
        out = {"kind": "after-run", "made_utc": _iso(self.clock()), "approved": None, "darks_missing": len(darks),
               "summary": (f"The plan has ended. {len(darks)} dark/bias master{'s are' if len(darks) != 1 else ' is'} "
                           f"missing for its frames: take them now, with the roof shut and the cooler still on, "
                           f"{need.get('dark_way') or 'with the cap on'}.")}
        with self._lock:
            self.proposal = out
            self._save()
        self.notify("Darks", out["summary"] + " Open AstroCave to load them.", "report")
        return out

    def plan_started(self) -> None:
        """The plan ran tonight (no morning note)."""
        if self.proposal:
            self.proposal["ran"] = True
            self._save()

    # ------------------------------------------------------------------ the thread
    def start(self) -> Routine:
        def loop() -> None:
            while not self._stop.wait(TICK_S):
                try:
                    self.tick()
                except Exception as exc:  # noqa: BLE001 - the routine never stops for one bad look
                    log.warning("routine: %s", exc)
        self._thread = threading.Thread(target=loop, name="routine", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
