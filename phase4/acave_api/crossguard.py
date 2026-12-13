"""Crossing guard: something seen crossing the guide camera's view during an Autorun light frame ends that frame,
and it is taken again once the object has left the main camera's field.

The image should pause only while something transits and then resume, and the guide scope can see it happen.
A camera cannot pause an exposure; ending it and taking it again once the sky is clear is the same
for the stack. The guide camera (guidevideo.py) takes a frame every couple of seconds and finds streaks: a satellite
crossing, a meteor, an aircraft. Its field lies inside the main camera's (here 1.4 x 1.0 deg inside 3.9 x 2.6 deg),
so what crosses it is in the main frame too.

* **Which streaks**: anything moving (satellite, meteor, aircraft, unknown); not a "static" one (a hot pixel, a
  star flickering, which do not move).
* **The wait**: until the object has left the main field: the field's radius over its measured speed (a satellite at
  0.04 deg/s: a minute), a few seconds for a meteor, ``unknown_wait_s`` when no speed is known; plus ``margin_s``.
* **Retakes**: at most ``max_retakes`` of one frame; after that the frame is kept as it is (in a field full of
  satellites the stack's kappa-sigma rejection takes the trails out instead), so a busy sky never stops the night.
* **Keep** mode: frames are never ended; the trail is left for the stack (and noted in the frame's header).
"""

from __future__ import annotations

import calendar
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from acave_devices.errors import ConfigError

from .files import write_atomic, merged_settings

log = logging.getLogger(__name__)

MOVING = ("satellite", "meteor", "aircraft", "unknown", "uap")


@dataclass
class CrossSettings:
    mode: str = "retake"  # retake: end the frame, wait, take it again | keep: leave the trail for the stack
    max_retakes: int = 2  # per frame; then it is kept
    keep_after: float = 0.6  # a frame this far through (share of its exposure) is kept, not ended (0: always end)
    margin_s: float = 10.0  # after the object should have left the field
    unknown_wait_s: float = 60.0  # no speed known
    meteor_wait_s: float = 5.0
    max_wait_s: float = 240.0

    def check(self) -> None:
        if self.mode not in ("retake", "keep"):
            raise ConfigError("mode must be retake or keep")
        if not 0 <= self.max_retakes <= 5 or not 0 <= self.margin_s <= 120 or not 0 < self.max_wait_s <= 900:
            raise ConfigError("retakes 0-5, margin 0-120 s, longest wait up to 900 s")


class CrossingGuard:
    def __init__(self, state_dir: Path, field_radius: Callable[[], float], aborted: Callable[[], bool] = lambda: False,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> None:
        self.file = Path(state_dir) / "crossguard.json"
        self.field_radius, self.aborted, self.clock, self.sleep = field_radius, aborted, clock, sleep
        self.settings = CrossSettings()
        try:
            d = json.loads(self.file.read_text())
            self.settings = CrossSettings(**{k: v for k, v in d.items() if k in {f.name for f in fields(CrossSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        self._lock = threading.Lock()
        self._hit: dict | None = None  # the newest crossing not yet acted on: {t, label, wait_s}
        self.clear_at = 0.0  # unix time: frames start no earlier (the object has left the field)
        self._frame_start: dict[str, float] = {}  # capture id -> when its current frame began
        self._retakes: dict[tuple[str, int], int] = {}
        self.log: list[dict] = []  # what the guard did, newest last (for the page)

    # ------------------------------------------------------------ settings
    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(CrossSettings)}
        if unknown:
            raise ConfigError(f"unknown setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(CrossSettings, self.settings, changes)
        new.check()
        self.settings = new
        write_atomic(self.file, json.dumps(asdict(new), indent=1) + "\n")
        return self.status()

    def status(self) -> dict:
        now = self.clock()
        return {"settings": asdict(self.settings), "log": self.log[-20:],
                "waiting_s": round(max(0.0, self.clear_at - now), 1)}

    # ------------------------------------------------------------ the guide camera
    def wait_for(self, e: dict) -> float:
        """Seconds until a crossing object should have left the main field."""
        s = self.settings
        kind = str(e.get("kind") or "unknown")
        if kind == "meteor":
            return s.meteor_wait_s + s.margin_s
        speed = e.get("speed_deg_s") or e.get("speed_min_deg_s")
        if isinstance(speed, (int, float)) and speed > 0:
            try:
                r = float(self.field_radius())
            except Exception:  # noqa: BLE001 - a sensible field
                r = 2.0
            return min(s.max_wait_s, 2 * r / float(speed)) + s.margin_s   # worst case: right across the field
        return min(s.max_wait_s, s.unknown_wait_s) + s.margin_s

    def event(self, e: dict, t: float | None = None) -> None:
        """A streak from the guide camera (guidevideo.GuideRecorder.on_event)."""
        if str(e.get("kind") or "unknown") not in MOVING:
            return
        t = self.clock() if t is None else t
        wait = self.wait_for(e)
        with self._lock:
            self._hit = {"t": t, "label": str(e.get("label") or e.get("kind") or "something"), "wait_s": round(wait)}
            self.clear_at = max(self.clear_at, t + wait)

    # ------------------------------------------------------------ the main camera's hooks
    def before_attempt(self, dev: str, cap) -> bool:
        """camera.last_check: before each attempt at a frame (a retake too): wait while a crossing object is still
        in the field, then note when this frame began. Never changes the camera's settings (returns False)."""
        if self.settings.mode == "retake" and self.clock() < self.clear_at:
            was = cap.state
            while self.clock() < self.clear_at and not self.aborted():
                cap.state = "waiting"   # shown on the page: a crossing object is still in the field
                self.sleep(min(2.0, max(0.1, self.clear_at - self.clock())))
            cap.state = was
        with self._lock:
            self._frame_start[cap.id] = self.clock()
        return False

    def guard(self, dev: str, cap) -> str:
        """camera.exposure_guard (with the meridian flip's): why to end the frame now, or ""."""
        if self.settings.mode != "retake":
            return ""
        with self._lock:
            hit, started = self._hit, self._frame_start.get(cap.id)
            if hit is None or started is None or hit["t"] < started:
                return ""
            self._hit = None   # acted on (once)
            seconds = float(getattr(cap, "seconds", 0) or 0)
            done = (hit["t"] - started) / seconds if seconds > 0 else 0.0
            if self.settings.keep_after and done >= self.settings.keep_after:
                keep = True
            else:
                keep = False
            key = (cap.id, int(getattr(cap, "index", 0) or 0))
            n = self._retakes.get(key, 0)
            if keep:
                self._note(cap, hit, f"kept: {done:.0%} through (the stack takes the trail out)")
                return ""
            if n >= self.settings.max_retakes:
                self._note(cap, hit, "kept (retakes used up: the stack takes the trail out)")
                return ""
            self._retakes[key] = n + 1
        self._note(cap, hit, f"frame ended; taken again in about {hit['wait_s']} s")
        return f"{hit['label']} crossed the guide camera's view: the frame is taken again once it has passed"

    def _note(self, cap, hit: dict, what: str) -> None:
        entry = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(hit["t"])), "what": hit["label"],
                 "frame": int(getattr(cap, "index", 0) or 0), "target": getattr(cap, "target", ""), "done": what}
        self.log = (self.log + [entry])[-100:]
        log.info("crossing guard: %s during %s frame %s: %s", hit["label"], entry["target"], entry["frame"], what)
        if getattr(self, "on_note", None) is not None:   # the plan's log says it too
            try:
                self.on_note(f"{entry['target'] + ' ' if entry['target'] else ''}frame {entry['frame']}: "
                             f"{hit['label']} crossed the guide camera: {what}")
            except Exception as exc:  # noqa: BLE001
                log.info("crossing note: %s", exc)


def combine(*guards: Callable[[str, object], str] | None) -> Callable[[str, object], str]:
    """One exposure guard from several: the first reason given wins."""
    def guard(dev: str, cap) -> str:
        for g in guards:
            if g is None:
                continue
            why = g(dev, cap)
            if why:
                return why
        return ""
    return guard


def field_radius_from(traffic) -> Callable[[], float]:
    def radius() -> float:
        try:
            return float(traffic.field_radius())
        except Exception:  # noqa: BLE001
            return 2.0
    return radius



DIRS16 = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")


def compass(pa_deg: float | None) -> str:
    """A position angle on the sky (0 north, 90 east) as a compass point."""
    return "" if pa_deg is None else DIRS16[round(float(pa_deg) / 22.5) % 16]


def certainty(e: dict) -> str:
    """How sure the label is (for sure, or a guess):
    identified (matched a catalogued orbit or a live ADS-B flight), probable (fits by speed, direction, radiant or
    straight steady motion), guess (one look only: shape alone), unexplained (a UAP: motion no known craft makes)."""
    kind, label = str(e.get("kind") or "unknown"), str(e.get("label") or "")
    if kind == "uap":
        return "unexplained"
    if (e.get("satellite") or {}).get("name") or (e.get("aircraft") or {}).get("callsign") or \
            (e.get("aircraft") or {}).get("id"):
        return "identified"
    if kind == "unknown" or "?" in kind or "one frame only" in label:
        return "guess"
    if kind == "aircraft" and e.get("speed_deg_s") is None:
        return "guess"          # a dashed streak seen once: lights blinking, or a tumbling satellite
    if kind == "meteor" and (e.get("speed_min_deg_s") or 0) < 0.1 and e.get("speed_deg_s") is None:
        return "guess"          # too slow a streak for a meteor's usual speed: may be a satellite's glint
    return "probable"


def crossing_rows(events: list[dict], log: list[dict], since: float = 0.0) -> list[dict]:
    """The page's list of objects that crossed the image plane (name, direction, speed if possible, and time):
    newest first, moving things only, one row per object (a later
    sighting of the same object, which ``continues`` an earlier one, adds to that row), with what the guard did, its
    picture, its own short video and where it is in the night's guide video."""
    acted: dict[str, list[str]] = {}
    for g in log:
        acted.setdefault(str(g.get("utc")), []).append(str(g.get("done") or ""))
    rows: dict[str, dict] = {}
    for e in sorted(events, key=lambda e: str(e.get("utc") or "")):
        kind = str(e.get("kind") or "unknown")
        if kind == "static":
            continue
        utc = str(e.get("utc") or "")
        try:
            t = float(calendar.timegm(time.strptime(utc, "%Y-%m-%dT%H:%M:%SZ")))
        except ValueError:
            continue
        first = rows.get(str(e.get("continues") or ""))
        if first is not None:   # the same object again: one row, its latest speed and direction, every guard action
            first["guard"] = "; ".join(x for x in [first["guard"], *acted.get(utc, [])] if x)
            first["sightings"] += 1
            if e.get("speed_deg_s") is not None:
                first["speed_deg_s"], first["speed_at_least"] = e["speed_deg_s"], False
            if e.get("direction_known") and e.get("pa_deg") is not None:
                first["direction"], first["pa_deg"] = compass(e["pa_deg"]), e["pa_deg"]
            if str(e.get("kind")) != first["kind"] and e.get("kind") not in ("static", None):
                # a later sighting tells more: a UAP stays a UAP; a guess becomes what the motion showed
                if first["kind"] != "uap":
                    first["kind"], first["label"] = str(e["kind"]), str(e.get("label") or e["kind"])
                    first["name"] = first["label"] if first["name"] in ("", first.get("label_first")) else first["name"]
            if first["kind"] == "uap":
                first["certainty"] = "unexplained"
            elif certainty(e) == "identified" or (first["certainty"] == "guess" and certainty(e) != "guess"):
                first["certainty"] = certainty(e)
            rows[str(e.get("id"))] = first
            continue
        if t < since:
            continue
        sh, sat, air = e.get("shower") or {}, e.get("satellite") or {}, e.get("aircraft") or {}
        name = (sat.get("name") or air.get("callsign") or (f"{sh['name']} meteor" if sh.get("name") else "")
                or str(e.get("label") or kind))
        speed = e.get("speed_deg_s")
        rows[str(e.get("id") or utc)] = {
            "utc": utc, "t": t, "kind": kind, "name": name, "label": e.get("label") or kind,
            "norad": sat.get("norad"), "constellation": e.get("constellation") or "",
            "direction": compass(e.get("pa_deg")) if e.get("direction_known") else "",
            "pa_deg": e.get("pa_deg") if e.get("direction_known") else None,
            "heading": DIRS16[round(e["entry"]["heading_az"] / 22.5) % 16] if (e.get("entry") or {}).get(
                "heading_az") is not None else "",
            "speed_deg_s": speed if speed is not None else e.get("speed_min_deg_s"),
            "speed_at_least": speed is None and e.get("speed_min_deg_s") is not None,
            "picture": e.get("file") or "", "clip": e.get("clip") or "",
            "video": e.get("video") or "", "video_s": e.get("video_s"),
            "guard": "; ".join(acted.get(utc, [])), "sightings": 1, "certainty": certainty(e),
            "label_first": str(e.get("label") or kind), "uap": e.get("uap")}
    out = list({id(r): r for r in rows.values()}.values())
    out.sort(key=lambda r: r["t"], reverse=True)
    return out
