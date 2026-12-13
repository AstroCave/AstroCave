"""Parked for the night: what else should stop once the mount has been parked a while.

When the mount is parked, PHD2 stops and the guide recorder pauses at once (guide.py, guidevideo.py). A camera's
cooler is different: a short park between targets should not warm the sensor up, so the cooler goes off only
after the mount has stayed parked, and the camera idle, for ``after_min`` minutes. Darks and bias are taken
parked (under the roof, by day): the cooler stays on through them and the gaps between their batches. A cooler
that was off during the park and then turned on (a person pressed Cool to target, e.g. for darks) is a choice:
it is left alone until the next park (otherwise a "Cool to target" while parked would be switched off minutes later).
With the cooler off, the camera's own window heater follows it off (dew.CameraHeaters). Without park care a cooler
can run at 42 % for hours, parked under the closed roof.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings

log = logging.getLogger(__name__)

STOPPED_HOLD_H = 12.0  # a stopped plan with no end time holds the cooler this long after it stopped


def _when(text: str) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


NIGHT_SUN_DEG = -6.0     # "at night" for a loaded plan = the Sun below civil twilight
SOON_MIN = 60.0          # a loaded plan that starts within this long holds the cooler (a midday session too)
CAL_KINDS = ("dark", "bias", "darkflat", "flat")   # flats are calibration too (the Flats job: app.py)


def plan_holds_cooler(st: dict, now: datetime | None = None, sun_alt_deg: float | None = None) -> bool:
    """True while a plan keeps the camera cold: running/waiting, or stopped (or failed) mid-night with frames left.

    A plan stopped for cloud parks the mount; if park care then switched the cooler off, the restarted plan would find
    a warm camera. The rule: the cooler stays on while
    a plan is loaded or stopped mid-night, parked included. A stopped plan holds until its end time; with none,
    STOPPED_HOLD_H after it stopped. A finished plan ("done") lets go; its own cooler_off_at_end decides.

    At night with sessions planned, a park keeps the cooler on; otherwise it goes off unless darks or a midday
    session are planned. So a plan that is
    loaded and not yet started (state idle, frames left) also holds the cooler when: it is darks/bias only, or it
    starts within SOON_MIN, or it is night (Sun below NIGHT_SUN_DEG). With nothing planned the cooler goes off.
    """
    state = st.get("state") or ""
    if state in ("running", "starting", "waiting"):
        return True
    if not st.get("frames_left"):
        return False
    now = now or datetime.now(timezone.utc)
    plan = st.get("plan") or {}
    if state == "idle":
        rows = [r for t in plan.get("targets") or [] if t.get("enabled", True)
                for r in t.get("rows") or [] if r.get("enabled", True)]
        if not rows:
            return False
        if all(str(r.get("kind") or "") in CAL_KINDS for r in rows):
            return True                                    # planned darks / bias
        start = _when(((plan.get("options") or {}).get("start_utc")) or "")
        if start is not None and (start - now).total_seconds() < SOON_MIN * 60:
            end = _when(((plan.get("options") or {}).get("end_utc")) or "")
            if end is None or now < end:
                return True                                # a session about to start (a midday one too)
        return sun_alt_deg is not None and sun_alt_deg < NIGHT_SUN_DEG   # a planned session tonight
    if state not in ("stopped", "failed"):
        return False

    end = _when(((st.get("plan") or {}).get("options") or {}).get("end_utc") or "")
    if end is not None:
        return now < end
    stopped = _when(st.get("finished_utc") or "")
    return stopped is not None and (now - stopped).total_seconds() < STOPPED_HOLD_H * 3600


@dataclass
class ParkCareSettings:
    cooler_off_when_parked: bool = True
    after_min: float = 10.0

    def check(self) -> None:
        if not 0 <= float(self.after_min) <= 240:
            raise ConfigError("minutes parked before the cooler goes off must be 0-240")


class ParkCare:
    def __init__(self, state_dir: Path, parked: Callable[[], bool], cameras: list,
                 clock: Callable[[], float] = time.monotonic, period_s: float = 30.0,
                 plan_running: Callable[[], bool] = lambda: False) -> None:
        # the cooler must not turn off in park while taking darks and bias: a plan
        # that is running (darks, bias, flats; also while it waits between batches) keeps the cooler on
        self.plan_running = plan_running
        self.file = Path(state_dir) / "parkcare.json"
        self.parked, self.cameras, self.clock, self.period_s = parked, cameras, clock, period_s
        self.settings = ParkCareSettings()
        try:
            d = json.loads(self.file.read_text())
            self.settings = ParkCareSettings(**{k: v for k, v in d.items() if k in {f.name for f in fields(ParkCareSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        self.parked_since: float | None = None
        self.busy_until = 0.0  # the camera was last seen taking frames at this time
        self._seen_off: set[str] = set()  # cameras whose cooler was off at some point during this park
        # coolers a person turned on while parked: left alone until the mount is next unparked. Kept on disk: an
        # update can restart AstroCave minutes after a person cooled while parked, and park care must not forget
        # that choice and switch the cooler off
        self.kept_file = Path(state_dir) / "parkcare-kept.json"
        self.kept: list[str] = []
        try:
            self.kept = [str(n) for n in json.loads(self.kept_file.read_text()).get("kept", [])]
        except (OSError, ValueError, AttributeError):
            pass
        self.done: list[str] = []  # what was switched off during this park
        # a cooler turned on for a session must stay on until a person turns it off (e.g. cooled for flats, parked by
        # hand, with the last plan done and the next not loaded yet). So any deliberate cooler-on (the page, the API, the
        # assistant, flats, start checks, the routine) HOLDS the cooler: park care and a plan's end never switch a
        # held cooler off; only a person (or the assistant on their word) turning it off releases it. On disk: it
        # survives park/unpark and restarts.
        self.held_file = Path(state_dir) / "cooler-hold.json"
        self.held: dict = {}
        try:
            d = json.loads(self.held_file.read_text())
            self.held = d if isinstance(d, dict) and d.get("since_utc") else {}
        except (OSError, ValueError):
            pass
        self._stop = threading.Event()

    def hold(self, by: str) -> None:
        """A deliberate cooler-on: kept on until someone turns it off."""
        if self.held:
            return
        self.held = {"since_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "by": str(by)}
        try:
            write_atomic(self.held_file, json.dumps(self.held) + "\n")
        except OSError as exc:
            log.warning("cooler hold: could not keep it on disk: %s", exc)
        log.info("cooler held on (%s): only a person turns it off", by)

    def release(self, by: str) -> None:
        """The cooler turned off on purpose: the hold ends."""
        if self.held:
            log.info("cooler hold released (%s)", by)
        self.held = {}
        try:
            self.held_file.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("cooler hold: %s", exc)

    def start(self) -> ParkCare:
        threading.Thread(target=self._loop, name="parkcare", daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()

    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(ParkCareSettings)}
        if unknown:
            raise ConfigError(f"unknown setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(ParkCareSettings, self.settings, changes)
        new.check()
        self.settings = new
        write_atomic(self.file, json.dumps(asdict(new), indent=1) + "\n")
        return self.status()

    def step(self) -> None:
        try:
            parked = bool(self.parked())
        except Exception:  # noqa: BLE001 - not knowing is not parked
            parked = False
        now = self.clock()
        if not parked:
            self.parked_since, self.done, self._seen_off = None, [], set()
            if self.kept:
                self._keep([])
            return
        if self.parked_since is None:
            self.parked_since = now
        s = self.settings
        sts = []
        for cam in self.cameras:
            try:
                st = cam.status()
            except Exception:  # noqa: BLE001 - a missing camera is not ours to switch
                continue
            cap = st.get("capture") or {}
            if cap.get("id") and cap.get("state") not in ("idle", "done", "failed", "aborted"):
                self.busy_until = now
            name = str(st.get("device") or "camera")
            if not st.get("cooler_on"):
                self._seen_off.add(name)
            elif name in self._seen_off and name not in self.kept:
                self._keep(self.kept + [name])   # off during the park, now on: someone turned it on
                log.info("parked: %s cooler turned on while parked: left on", name)
            sts.append((cam, st))
        try:
            if self.plan_running():
                self.busy_until = now
        except Exception:  # noqa: BLE001 - not knowing: the camera's own state decides
            pass
        quiet_since = max(self.parked_since, self.busy_until)
        if self.held:
            return   # held on by a person or a session: never switched off here
        if not s.cooler_off_when_parked or now - quiet_since < s.after_min * 60:
            return
        for cam, st in sts:
            if not st.get("cooler_on") or str(st.get("device") or "camera") in self.kept:
                continue
            try:
                cam.set_cooler(False)
                self._seen_off.add(str(st.get("device") or "camera"))  # on again after this: a person did it
                what = f"{st.get('device') or 'camera'} cooler"
                self.done.append(what)
                log.info("parked %.0f min: %s off", (now - self.parked_since) / 60, what)
            except DeviceError as exc:
                log.warning("parked: could not switch the cooler off: %s", exc)

    def _keep(self, names: list[str]) -> None:
        self.kept = names
        try:
            if names:
                write_atomic(self.kept_file, json.dumps({"kept": names}) + "\n")
            else:
                self.kept_file.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("park care: could not keep %s: %s", names, exc)

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                self.step()
            except Exception:  # noqa: BLE001 - keep watching
                log.exception("park care")

    def status(self) -> dict:
        since = round((self.clock() - self.parked_since) / 60, 1) if self.parked_since is not None else None
        idle = round((self.clock() - self.busy_until) / 60, 1) if self.busy_until else None
        return {"settings": asdict(self.settings), "parked_min": since, "camera_idle_min": idle,
                "done": list(self.done), "kept": list(self.kept), "held": dict(self.held)}
