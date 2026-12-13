"""Satellite intercept tracking: follow a pass (ISS, Hubble, ...) safely, by leapfrogging.

A low satellite crosses the sky in minutes, faster than a mount tracks the stars. AstroCave does not drive
the motors at custom rates (ZWO mounts do not offer that through INDI, and runaway motion is the main
risk). Instead it *intercepts*: it predicts where the satellite will be ``lead_s`` seconds from now,
slews there with an ordinary Go To (the mount then tracks the stars), waits while the satellite crosses
the field (that is when to record video or frames), then jumps ahead to the next point of the pass.

Every jump is a normal, checked Go To, so the same limits hold as everywhere else:
* the mount's Go To altitude limit and **the local horizon of this site** (Skyline Scan), no override;
* Sun avoidance (satellites are often near the twilight Sun);
* the mount must be unparked; STOP mount (or Stop here) ends it at once.
Before starting, the pass must have a stretch inside the safe sky; it ends when the rest of the pass
leaves it. Satellites barely moving on the sky (geostationary, distant ones) are simply re-pointed
every ``slow_repoint_s``.

With ``capture`` on, the main camera takes a burst of short frames from ``pre_s`` before until ``post_s``
after each crossing (saved under Preview/SAT_<name>/), so a pass gives a set of frames with the
satellite in them, ready to sort and stack.

Upcoming visible passes (sunlit satellite, dark sky at the site, high enough) are listed for the next
hours; with ``alert_min`` set, a pass of a bright satellite (space stations, the "visual" list) raises a
"get ready" alert that many minutes ahead (once per pass).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
from acave_devices.errors import ConfigError, DeviceError

from . import astro
from .files import merged_settings
from .mount import MountService
from .traffic import TrafficService

log = logging.getLogger(__name__)
PASSES_MAX = 600  # satellites a pass search may cover on the Pi (the bright list and the stations are ~150)


def radec_from_altaz(t: datetime, lat: float, lon: float, alt: float, az: float) -> tuple[float, float]:
    """JNow (RA hours, Dec deg) of a direction (alt, az deg) at time t."""
    a, z, p = math.radians(alt), math.radians(az), math.radians(lat)
    dec = math.asin(max(-1.0, min(1.0, math.sin(a) * math.sin(p) + math.cos(a) * math.cos(p) * math.cos(z))))
    ha = math.atan2(-math.sin(z) * math.cos(a), math.sin(a) * math.cos(p) - math.cos(a) * math.sin(p) * math.cos(z))
    return (astro.lst_hours(t, lon) - math.degrees(ha) / 15.0) % 24.0, math.degrees(dec)


@dataclass
class TrackSettings:
    lead_s: float = 30.0  # aim this far ahead of the satellite (time to slew and settle)
    after_s: float = 3.0  # after it has crossed, wait this long before the next jump
    window_min: float = 15.0  # how far ahead a pass is looked at
    slow_deg_s: float = 0.01  # slower than this on the sky: re-point instead of leapfrogging
    slow_repoint_s: float = 60.0
    capture: bool = False  # burst of frames around each crossing
    capture_exposure_s: float = 0.05
    pre_s: float = 3.0
    post_s: float = 3.0
    alert_min: float = 10.0  # alert this long before a bright visible pass (0 = off)
    alert_min_alt: float = 30.0  # ... that climbs at least this high

    def check(self) -> None:
        if not 10 <= self.lead_s <= 300 or not 0 <= self.after_s <= 60:
            raise ConfigError("lead 10-300 s, after 0-60 s")
        if not 0.0001 <= self.capture_exposure_s <= 5 or not 0 <= self.pre_s <= 30 or not 0 <= self.post_s <= 30:
            raise ConfigError("capture exposure 0.0001-5 s, before/after 0-30 s")
        if not 0 <= self.alert_min <= 120 or not 0 <= self.alert_min_alt <= 90:
            raise ConfigError("alert 0-120 min ahead, minimum altitude 0-90 deg")


@dataclass
class TrackRun:
    state: str = "idle"  # idle | running | done | failed | cancelled
    name: str = ""
    step: str = ""
    error: str = ""
    jumps: int = 0
    frames: int = 0
    next_utc: str = ""  # when the satellite crosses the current aim point
    started_utc: str = ""
    finished_utc: str = ""
    log: list[str] = field(default_factory=list)


def _pa(ra1: float, de1: float, ra2: float, de2: float) -> float:
    """Direction on the sky from point 1 to 2 (degrees east of north)."""
    a1, d1, a2, d2 = map(math.radians, (ra1, de1, ra2, de2))
    y = math.sin(a2 - a1) * math.cos(d2)
    x = math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(a2 - a1)
    return math.degrees(math.atan2(y, x)) % 360.0


def _utc(t: datetime | None = None) -> str:
    return (t or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


class SatTracker:
    def __init__(self, mount: MountService, traffic: TrafficService, clock=astro.now, sleep=time.sleep,
                 camera=None) -> None:
        self.mount, self.traffic, self.clock, self.sleep, self.camera = mount, traffic, clock, sleep, camera
        self.alert: dict | None = None
        self._alerted: set[str] = set()
        self.settings = TrackSettings()
        self.run = TrackRun()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        # told of each catch: (name, unix time it crosses the aim, speed deg/s, direction deg): the crossings list
        self.on_catch = None

    # ------------------------------------------------------------- the pass
    def safe(self, alt: float, az: float, t: datetime) -> str:
        """Why the mount must not point there at time t ("" = fine): the normal Go To checks."""
        lat, lon = self.mount._site(self.mount.device())  # noqa: SLF001
        ra, dec = radec_from_altaz(t, lat, lon, alt, az)
        return self.mount.describe_target(ra, dec, check_horizon=True)["problem"]

    def pass_info(self, name: str) -> dict:
        """The satellite now and its pass over the next minutes: when it is inside the safe sky."""
        s = self.settings
        now = self.clock()
        times = [now + timedelta(seconds=k * 5) for k in range(int(s.window_min * 60 / 5) + 1)]
        alt, az, lit = self.traffic.sat_path(name, times)
        speed = self._speed(alt[0], az[0], alt[1], az[1], 5.0)
        ok = []
        for k, t in enumerate(times):
            ok.append(alt[k] > 0 and not self._quick_problem(alt[k], az[k], t))
        first = next((k for k, v in enumerate(ok) if v), None)
        last = None
        if first is not None:
            last = first
            while last + 1 < len(ok) and ok[last + 1]:
                last += 1
        label = self.traffic.sat_label(name) if hasattr(self.traffic, "sat_label") else name
        out = {"name": name, "label": label, "alt": round(float(alt[0]), 1), "az": round(float(az[0]), 1), "sunlit": bool(lit[0]),
               "speed_deg_s": round(speed, 3), "slow": speed < s.slow_deg_s,
               "max_alt": round(float(alt.max()), 1)}
        if first is None:
            why = ("it does not rise in the next %d min" % s.window_min if alt.max() <= 0 else
                   "the pass stays below your horizon or the Go To limit, or too near the Sun")
            out.update(trackable=False, why=why)
        else:
            out.update(trackable=True, safe_from_utc=_utc(times[first]), safe_to_utc=_utc(times[last]),
                       safe_minutes=round((last - first) * 5 / 60, 1),
                       sunlit_in_window=bool(lit[first:last + 1].any()))
        return out

    def _quick_problem(self, alt: float, az: float, t: datetime) -> str:
        try:
            return self.safe(float(alt), float(az), t)
        except DeviceError as exc:
            return str(exc)

    @staticmethod
    def _speed(a1: float, z1: float, a2: float, z2: float, dt: float) -> float:
        p1, p2 = math.radians(a1), math.radians(a2)
        c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(math.radians(z2 - z1))
        return math.degrees(math.acos(max(-1.0, min(1.0, c)))) / dt

    # ---------------------------------------------------------- tracking
    def start(self, name: str, confirm: bool = False) -> TrackRun:
        if not confirm:
            raise DeviceError("tracking a satellite moves the mount many times: it needs confirming")
        if self.run.state == "running":
            raise DeviceError(f"already tracking {self.run.name}")
        info = self.pass_info(name)
        if not info.get("trackable"):
            raise DeviceError(f"cannot track {name}: {info.get('why')}")
        self._cancel.clear()
        self.run = TrackRun("running", name, "starting", started_utc=_utc())
        log.info("satellite tracking %s: safe %s-%s", name, info["safe_from_utc"], info["safe_to_utc"])
        self._thread = threading.Thread(target=self._loop, args=(name, info["slow"]), name="sattrack", daemon=True)
        self._thread.start()
        return self.run

    def stop(self) -> None:
        if self.run.state == "running":
            self._cancel.set()
            try:
                self.mount.stop()
            except DeviceError:
                pass

    def _note(self, text: str) -> None:
        self.run.step = text
        self.run.log = (self.run.log + [f"{_utc()[11:19]} {text}"])[-30:]

    def _wait_until(self, t: datetime) -> None:
        while not self._cancel.is_set():
            left = (t - self.clock()).total_seconds()
            if left <= 0:
                return
            self.sleep(min(0.5, left))

    def _loop(self, name: str, slow: bool) -> None:
        s, run = self.settings, self.run
        try:
            while not self._cancel.is_set():
                now = self.clock()
                lead = 2.0 if slow else s.lead_s
                aim, point = None, None
                for k in range(0, int(s.window_min * 60), 2):  # the first safe point at least `lead` ahead
                    t = now + timedelta(seconds=lead + k)
                    alt, az, _ = self.traffic.sat_path(name, [t])
                    if alt[0] > 0 and not self._quick_problem(float(alt[0]), float(az[0]), t):
                        aim, point = t, (float(alt[0]), float(az[0]))
                        break
                    if k > 120 and run.jumps:   # nothing safe within 2 min after a jump: the pass is over
                        break
                if aim is None:
                    run.state = "done"
                    self._note(f"{name} has left the safe sky: tracking finished")
                    return
                lat, lon = self.mount._site(self.mount.device())  # noqa: SLF001
                ra, dec = radec_from_altaz(aim, lat, lon, point[0], point[1])
                self._note(f"jump {run.jumps + 1}: slewing ahead to alt {point[0]:.0f}, az {point[1]:.0f}")
                op = self.mount.goto(ra, dec, confirm=True, label=f"{name} intercept", wait=True, check_horizon=True)
                if self._cancel.is_set() or op.state == "cancelled":
                    raise _Stopped
                if op.state != "done":
                    raise DeviceError(f"the Go To {op.state}: {op.error or op.step}")
                run.jumps += 1
                run.next_utc = _utc(aim)
                if slow:
                    self._note(f"pointing at {name}; re-pointing in {s.slow_repoint_s:.0f} s")
                    self._wait_until(self.clock() + timedelta(seconds=s.slow_repoint_s))
                    continue
                left = (aim - self.clock()).total_seconds()
                if left < 0:
                    self._note("the slew took longer than the lead: aiming further ahead")
                    s.lead_s = min(300.0, s.lead_s + 15.0)
                    continue
                self._note(f"in position: {name} crosses the field in {left:.0f} s")
                if s.capture and self.camera is not None:
                    self._burst(name, aim)
                self._catch(name, aim)
                self._wait_until(aim + timedelta(seconds=s.after_s))
        except _Stopped:
            run.state, run.error = "cancelled", "stopped"
            self._note("stopped")
        except Exception as exc:  # noqa: BLE001 - reported
            run.state, run.error = "failed", str(exc)
            log.error("satellite tracking failed: %s", exc)
        finally:
            if self._cancel.is_set() and run.state == "running":
                run.state = "cancelled"
            run.finished_utc = _utc()

    def _burst(self, name: str, aim: datetime) -> None:
        """Frames from pre_s before to post_s after the crossing; stopped at the end of that window."""
        s = self.settings
        self._wait_until(aim - timedelta(seconds=s.pre_s))
        if self._cancel.is_set():
            return
        n = max(1, min(500, int((s.pre_s + s.post_s) / max(0.05, s.capture_exposure_s + 0.3)) + 1))
        label = self.traffic.sat_label(name) if hasattr(self.traffic, "sat_label") else name
        try:
            cap = self.camera.expose(s.capture_exposure_s, save="preview", target=f"SAT {label}", count=n)
        except Exception as exc:  # noqa: BLE001 - tracking goes on without frames
            self._note(f"no frames this time: {exc}")
            return
        self._note(f"capturing {name}: up to {n} frames")
        self._wait_until(aim + timedelta(seconds=s.post_s))
        if cap.state in ("exposing", "saving"):
            self.camera.abort()
        end = time.monotonic() + 15
        while cap.state in ("exposing", "saving") and time.monotonic() < end:
            self.sleep(0.2)
        self.run.frames += cap.saved

    def _catch(self, name: str, aim: datetime) -> None:
        """Tell the guide recorder (``on_catch``) the satellite crossed here: it goes in the crossings list with its
        name, speed and direction (otherwise a caught satellite, even the ISS, could be missing from the list)."""
        if self.on_catch is None:
            return
        try:
            speed, pa = self.catch_info(name, aim)
            self.on_catch(name, aim.timestamp(), speed, pa)
        except Exception as exc:  # noqa: BLE001 - tracking goes on
            log.info("satellite catch not listed: %s", exc)

    def catch_info(self, name: str, t: datetime) -> tuple[float, float]:
        """The satellite's speed (deg/s) and direction on the sky (deg east of north) at ``t``, from its orbit."""
        t2 = t + timedelta(seconds=1)
        alt, az, _ = self.traffic.sat_path(name, [t, t2])
        lat, lon = self.mount._site(self.mount.device())  # noqa: SLF001
        r1, d1 = radec_from_altaz(t, lat, lon, float(alt[0]), float(az[0]))
        r2, d2 = radec_from_altaz(t2, lat, lon, float(alt[1]), float(az[1]))
        return self._speed(float(alt[0]), float(az[0]), float(alt[1]), float(az[1]), 1.0), _pa(r1 * 15, d1, r2 * 15, d2)

    # ------------------------------------------------------------ passes
    def passes(self, hours: float = 12.0, min_alt: float = 10.0, groups: tuple = ("stations", "visual")) -> list[dict]:
        """Visible passes coming up: the satellite above ``min_alt``, sunlit, while the site is dark.

        Only the given groups (the bright ones by default: thousands of Starlinks over 12 h would be too
        much work for a Pi, and are not worth a special look)."""
        tr = self.traffic
        tr.load_tles()
        sel = [i for i, g in enumerate(tr._sat_groups) if not groups or g in groups]  # noqa: SLF001
        if not sel or getattr(tr, "_array", None) is None:
            return []
        if len(sel) > PASSES_MAX:   # ~14 700 satellites every minute can freeze AstroCave for 30 minutes
            if not getattr(self, "_too_many_said", False):
                log.warning("satellite passes: %d satellites in %s is too many to work out on the Pi (most %d): "
                            "skipped", len(sel), ", ".join(groups), PASSES_MAX)
                self._too_many_said = True
            return []
        lat, lon = self.mount._site(self.mount.device())  # noqa: SLF001
        now = self.clock()
        step = 30
        times = [now + timedelta(seconds=k * step) for k in range(int(hours * 3600 / step) + 1)]
        alt, az, lit = tr.sat_altaz(times, index=sel)   # in the worker process: AstroCave keeps answering
        dark = []
        for t in times:
            sra, sdec = astro.sun_radec(t)
            dark.append(astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)[0] < -6.0)
        dark_a = np.array(dark)[None, :]
        vis = (alt > min_alt) & lit & dark_a
        out = []
        names, grp, ids = tr._sat_names, tr._sat_groups, getattr(tr, "_sat_ids", [])  # noqa: SLF001
        for r in np.nonzero(vis.any(axis=1))[0]:
            i = sel[r]
            row = vis[r]
            k = 0
            while k < len(row):
                if not row[k]:
                    k += 1
                    continue
                j = k
                while j + 1 < len(row) and row[j + 1]:
                    j += 1
                seg = alt[r, k:j + 1]
                m = k + int(np.argmax(seg))
                hz = self.mount.horizon_alt(float(az[r, m])) if self.mount.horizon_alt else 0.0
                out.append({"id": ids[i] if i < len(ids) else names[i], "name": names[i], "group": grp[i],
                            "start_utc": _utc(times[k]), "max_utc": _utc(times[m]), "end_utc": _utc(times[j]),
                            "max_alt": round(float(alt[r, m]), 1), "max_az": round(float(az[r, m]), 1),
                            "start_az": round(float(az[r, k]), 0), "end_az": round(float(az[r, j]), 0),
                            "minutes": round((j - k) * step / 60, 1),
                            "above_horizon": bool(alt[r, m] > max(hz, self.mount.mcfg.min_goto_alt_deg))})
                k = j + 1
        out.sort(key=lambda p: p["start_utc"])
        return out

    def check_alerts(self) -> None:
        """A "get ready" alert before a bright visible pass (space stations and the bright list)."""
        s = self.settings
        if not s.alert_min:
            return
        try:
            ps = self.passes(hours=max(0.5, s.alert_min / 60 + 0.25), min_alt=10.0, groups=("stations", "visual"))
        except Exception:  # noqa: BLE001 - no mount or satellites: nothing to alert
            return
        now = self.clock()
        for p in ps:
            if p["max_alt"] < s.alert_min_alt or not p["above_horizon"]:
                continue
            key = f"{p['id']}@{p['start_utc'][:16]}"
            start = datetime.strptime(p["start_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if key in self._alerted or (start - now).total_seconds() > s.alert_min * 60:
                continue
            self._alerted.add(key)
            self.alert = {"key": key, "utc": _utc(), "id": p["id"],
                          "text": f"{p['name']} pass: up {p['start_utc'][11:16]} UTC, highest {p['max_alt']} deg "
                                  f"at az {p['max_az']:.0f}, {p['minutes']} min"}
            log.info("satellite pass alert: %s", self.alert["text"])

    def start_alerts(self) -> SatTracker:
        def loop() -> None:
            while True:
                time.sleep(60)
                try:
                    self.check_alerts()
                except Exception:  # noqa: BLE001 - keep checking
                    log.exception("satellite pass alerts failed")
        threading.Thread(target=loop, name="sat-alerts", daemon=True).start()
        return self

    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - set(asdict(self.settings))
        if unknown:
            raise ConfigError(f"unknown satellite tracking setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(TrackSettings, self.settings, changes)
        new.check()
        self.settings = new
        return asdict(new)

    def status(self) -> dict:
        return {"settings": asdict(self.settings), "run": asdict(self.run), "alert": self.alert}


class _Stopped(Exception):
    pass
