"""Calibration -> Flats: flat frames per filter, their dark flats and masters.

A proven hand-run procedure (a flat panel, an ASI2600MC, a UV/IR cut, a light-pollution and a tri-band filter) is
the spec, step for step; this module runs it in the app with the hardware behind a small adapter (``Rig``), so it never
needs the app itself and its tests run on fakes.

The procedure, step for step:
 1. Cooler on to the lights' set point; wait until it is no warmer than the set point + 1 C.
 2. Focuser to the last STAR autofocus position (never the Sun's or the Moon's focus: dust shadows change with focus).
 3. Per filter (default: every wheel filter but Dark and Raw):
    * finding the exposure: panel 30 %, 1 s, the lights' gain, offset and binning; test frames are not saved. The
      median is aimed at 30000 ADU (16-bit, about 46 %), 24000-36000 accepted; the next exposure is
      exposure x 30000 / (median - pedestal 500). If that is over 3 s the panel's brightness doubles (100 % at
      most); under 0.3 s it is divided by 3. For example: UV/IR cut 30 % 0.623 s, light-pollution 30 % 1.706 s, tri-band
      30 -> 60 -> 100 % 6.559 s. What worked is kept per filter, so next time it is one check shot.
    * N flats (25), saved like Autorun's.
    * panel off, wheel to its Dark slot, N dark flats at the same exposure (ticked by default).
 4. "The panel can come off now" as soon as the last frame that needs it is in (before the masters).
 5. Dark-flat masters, then flat masters (calib.py takes each flat's flat-dark of the same exposure off).

Safety: the panel just sits on the scope, so the mount must not go Home or Park while it does; the person does that by
hand. This module has no mount at all: it never moves it, Homes it or Parks it, and while it runs
``mount_block()`` gives the reason every mount motion is refused (the app adds it to the mount's motion locks, and
refuses guiding and plan starts with it). The cooler is never turned off here; while a job runs it counts as
calibration for park care (the cooler stays on parked).

Frames that cannot make good flats are refused: a saturated one, or one under 5 % of full (the panel off, the cap
on). The frame size must be the lights' (after a driver restart, darks can come out 6248 wide while the lights are
6240): a different size is set back to the lights' once, else the job stops.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic

log = logging.getLogger(__name__)

FULL = 65535
TARGET_ADU = 30000          # 16-bit median aimed at (about 46 % of full)
BAND = 0.2                  # accepted: target +- 20 % (24000-36000)
PEDESTAL = 500              # the camera's offset level, taken off the median before scaling the exposure
START_LEVEL, START_S = 30, 1.0
LONG_S, SHORT_S = 3.0, 0.3  # past these the panel's brightness changes instead of the exposure
MIN_S, MAX_S = 0.001, 60.0
MAX_TESTS = 12
SATURATED_PCT = 1.0         # a saved flat with more of its pixels at full than this is refused
DIM_PCT = 5.0               # a saved flat whose median is below this % of full is refused
NO_LIGHT_ADU = 200          # a test frame this close to the pedestal has no light at all
COOL_MARGIN_C = 1.0
COOL_WAIT_S = 45 * 60
ANGLE_WARN_DEG = 2.0
SKIP_FILTERS = re.compile(r"^\s*(raw|none|empty|open)\s*$", re.I)
SOURCES = ("panel", "sky", "manual")
LOG_KEEP = 200


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Stopped(Exception):
    pass


class Panel(Protocol):
    def on(self, level: float) -> None: ...
    def off(self) -> None: ...
    def close(self) -> None: ...


class Rig(Protocol):
    """The hardware, as the flats job needs it (app.py's FlatsRig; fakes in the tests). No mount on purpose."""

    def camera(self) -> dict: ...                       # temperature_c, cooler_on, cooler_target_c, gain, offset, binning
    def set_cooler(self, target_c: float) -> None: ...  # on, to target_c
    def lights(self) -> dict | None: ...                # the recent lights: width, height, gain, offset, binning, temp_c
    def star_focus(self) -> int | None: ...             # last star autofocus position
    def focus_to(self, position: int) -> None: ...      # waits until there
    def wheel(self) -> dict | None: ...                 # {"names": [...], "slot": n} or None (no wheel)
    def set_filter(self, slot: int) -> None: ...        # waits until there
    def dark_slot(self) -> int | None: ...
    def expose(self, seconds: float, kind: str, count: int, save: bool, settings: dict,
               progress: Callable[[int], None]) -> dict: ...  # waits; {"stats": {...}, "path": "..."}
    def abort(self) -> None: ...
    def set_frame(self, width: int, height: int) -> None: ...   # CCD_FRAME to the full lights' size
    def build_master(self, kind: str, path: str) -> dict: ...   # waits; the calib job ({"state", "master", ...})
    def discard(self, path: str) -> None: ...
    def angle(self) -> float | None: ...                # the camera's angle on the sky (rotator / last solve)
    def panel(self) -> Panel: ...                       # the light panel, found and connected


@dataclass
class FlatsOptions:
    source: str = "panel"          # panel | sky (twilight) | manual (the user's own screen or panel, set by hand)
    filters: list = field(default_factory=list)   # filter names; empty: every wheel filter but Dark and Raw
    count: int = 25
    target_adu: int = TARGET_ADU
    dark_flats: bool = True
    masters: bool = True
    cooler_c: float | None = None  # None: the lights' set point
    gain: int | None = None        # None: the lights'
    offset: int | None = None
    binning: int | None = None
    pedestal: int = PEDESTAL

    def check(self) -> None:
        if self.source not in SOURCES:
            raise ConfigError(f"light source must be one of {', '.join(SOURCES)}")
        if not 3 <= int(self.count) <= 200:
            raise ConfigError("flats per filter: 3-200")
        if not 5000 <= int(self.target_adu) <= 50000:
            raise ConfigError("target level: 5000-50000 ADU (8-76 % of full)")
        if self.cooler_c is not None and not -40 <= float(self.cooler_c) <= 30:
            raise ConfigError("cooler set point: -40..30 C")
        if not 0 <= int(self.pedestal) <= 5000:
            raise ConfigError("pedestal: 0-5000 ADU")


@dataclass
class FlatsRun:
    state: str = "idle"        # idle | running | done | failed | stopped
    phase: str = ""            # cooling | focusing | exposure | flats | darkflats | masters | done
    step: str = ""
    filter: str = ""
    index: int = 0
    total: int = 0
    test: int = 0
    level: float | None = None
    seconds: float | None = None
    temperature_c: float | None = None
    target_c: float | None = None
    panel_can_come_off: bool = False
    error: str = ""
    started_utc: str = ""
    finished_utc: str = ""
    options: dict = field(default_factory=dict)
    results: list = field(default_factory=list)    # per filter: filter, level, seconds, median, flats, dark_flats
    masters: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    log: list = field(default_factory=list)


class FlatsJob:
    def __init__(self, state_dir: Path, rig: Rig, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.file = Path(state_dir) / "flats.json"
        self.rig, self.sleep, self.clock = rig, sleep, clock
        self.run = FlatsRun()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._panel: Panel | None = None
        self._size: tuple | None = None
        self.memory: dict = {}
        try:
            self.memory = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self.memory = {}

    # ------------------------------------------------------------ state
    def running(self) -> bool:
        return self.run.state == "running"

    def mount_block(self) -> str:
        """Why the mount must not move now ("" = it may). The app adds this to the mount's motion locks."""
        if self.running():
            return ("flats are being taken (a panel may be resting on the scope): the mount does not move until they "
                    "are done or stopped. Home and Park it by hand afterwards")
        return ""

    def holds_cooler(self) -> bool:
        return self.running()

    def _save(self) -> None:
        try:
            write_atomic(self.file, json.dumps(self.memory, indent=1) + "\n")
        except OSError as exc:
            log.warning("flats: could not keep %s: %s", self.file, exc)

    def remembered(self, source: str, filt: str) -> dict | None:
        mem = (self.memory.get("remember") or {}).get(source) or {}
        if filt in mem:
            return mem[filt]
        # a renamed filter ("UV/IR" -> "UV-IR") keeps its panel level and exposure
        from .calib import filter_id  # noqa: PLC0415
        hits = [v for k, v in mem.items() if isinstance(v, dict) and filter_id(k) == filter_id(filt)]
        return max(hits, key=lambda v: str(v.get("utc") or ""), default=None)

    def flat_position(self) -> dict | None:
        return self.memory.get("flat_position")

    def set_flat_position(self, pos: dict) -> dict:
        """The mount's position now as this rig's flat position (HA, Dec, pier side; alt/az for the page)."""
        keep = {k: pos.get(k) for k in ("ha_hours", "dec_deg", "pier_side", "alt_deg", "az_deg")}
        if not isinstance(keep["ha_hours"], (int, float)) or not isinstance(keep["dec_deg"], (int, float)):
            raise DeviceError("the mount has not reported its position")
        keep["utc"] = _utc()
        self.memory["flat_position"] = keep
        self._save()
        return keep

    def status(self) -> dict:
        return {"run": asdict(self.run), "remember": self.memory.get("remember") or {},
                "last": self.memory.get("last"), "flat_position": self.flat_position(),
                "mount_locked": self.mount_block()}

    def _say(self, step: str, **kw) -> None:
        self.run.step = step
        for k, v in kw.items():
            setattr(self.run, k, v)
        self.run.log.append({"utc": _utc(), "text": step})
        del self.run.log[:-LOG_KEEP]
        log.info("flats: %s", step)

    def _warn(self, text: str) -> None:
        self.run.warnings.append(text)
        self._say("warning: " + text)

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise Stopped

    # ------------------------------------------------------------ start / stop
    def start(self, body: dict | None = None, wait: bool = False) -> dict:
        body = dict(body or {})
        known = {f for f in FlatsOptions.__dataclass_fields__}
        unknown = set(body) - known
        if unknown:
            raise ConfigError(f"unknown flats option(s): {', '.join(sorted(unknown))}")
        opts = FlatsOptions(**body)
        opts.filters = [str(f) for f in opts.filters or []]
        opts.check()
        with self._lock:
            if self.running():
                raise DeviceError("flats are already being taken")
            self._stop.clear()
            self.run = FlatsRun(state="running", started_utc=_utc(), options=asdict(opts))
            self._say(f"flats started: {opts.source}")
            self._thread = threading.Thread(target=self._go, args=(opts,), name="flats", daemon=True)
            self._thread.start()
        if wait:
            self._thread.join()
        return self.status()

    def stop(self) -> None:
        if not self.running():
            return
        self._stop.set()
        try:
            self.rig.abort()
        except Exception as exc:  # noqa: BLE001 - the job stops at its next step anyway
            log.info("flats: abort: %s", exc)

    # ------------------------------------------------------------ the job
    def _go(self, o: FlatsOptions) -> None:
        r = self.run
        try:
            self._run(o)
            r.state, r.phase = "done", "done"
            self._say("done: " + "; ".join(f"{x['filter']} {x['flats']} flats at {x['seconds']:g} s"
                                           + (f" (panel {x['level']:g} %)" if x.get("level") is not None else "")
                                           for x in r.results))
        except Stopped:
            r.state = "stopped"
            self._say("stopped by request (the mount was not moved)")
        except Exception as exc:  # noqa: BLE001 - reported on the page
            r.state, r.error = "failed", str(exc)
            self._say(f"failed: {exc} (the mount was not moved)")
            log.error("flats failed: %s", exc)
        finally:
            self._panel_done("finished" if r.state == "done" else r.state)
            r.finished_utc = _utc()

    def _panel_done(self, why: str) -> None:
        """Light off and the panel's driver unloaded: the panel can come off."""
        p, self._panel = self._panel, None
        if p is not None:
            try:
                p.off()
            except Exception as exc:  # noqa: BLE001
                log.warning("flats: panel off: %s", exc)
            try:
                p.close()
            except Exception as exc:  # noqa: BLE001
                log.warning("flats: panel close: %s", exc)

    def _run(self, o: FlatsOptions) -> None:
        rig, r = self.rig, self.run
        lights = rig.lights() or {}
        cam = rig.camera() or {}
        settings = {"gain": o.gain if o.gain is not None else lights.get("gain", cam.get("gain")),
                    "offset": o.offset if o.offset is not None else lights.get("offset", cam.get("offset")),
                    "binning": o.binning if o.binning is not None else lights.get("binning", cam.get("binning") or 1)}
        size = (lights.get("width"), lights.get("height")) if lights.get("width") else None
        self._size = size   # None: the first frame's size, and every later frame must match it
        r.options["settings"] = settings
        r.options["frame_size"] = list(size) if size else None

        # which filters
        wheel = rig.wheel()
        names = (wheel or {}).get("names") or []
        dark = rig.dark_slot() if wheel else None
        if o.filters:
            want = []
            for f in o.filters:
                if wheel and f not in names:
                    raise ConfigError(f"the wheel has no filter named {f} (it has {', '.join(names)})")
                want.append(f)
        elif wheel:
            want = [n for i, n in enumerate(names, 1) if i != dark and not SKIP_FILTERS.match(n)
                    and not re.search(r"\b(dark|blank|cap|opaque|shutter)\b", n, re.I)]
        else:
            want = [""]   # no wheel: one set, no filter
        if not want:
            raise ConfigError("no filter to take flats with")
        dark_flats = o.dark_flats and o.source != "sky"
        if o.dark_flats and o.source == "sky":
            self._warn("twilight flats change exposure every frame: no dark flats (a bias master is used instead)")
        if dark_flats and dark is None and o.source != "panel":
            dark_flats = False
            self._warn("the wheel has no Dark slot: no dark flats (cover the scope and take them as darks if needed)")

        # 1. cooler
        self._cool(o, cam, lights)
        # 2. focus
        self._check_stop()
        pos = rig.star_focus()
        if pos is None:
            self._warn("no star autofocus yet: the focuser stays where it is")
        else:
            self._say(f"focusing: focuser to the last star autofocus position {pos}", phase="focusing")
            rig.focus_to(int(pos))
        # the camera angle against the last flats
        ang = rig.angle()
        last = self.memory.get("last") or {}
        if isinstance(ang, (int, float)) and isinstance(last.get("angle"), (int, float)):
            d = abs((ang - last["angle"] + 180) % 360 - 180)
            if d > ANGLE_WARN_DEG:
                self._warn(f"the camera angle is {ang:.1f} deg, {d:.1f} deg from the last flats' {last['angle']:.1f}: "
                           "lights from before the turn need the old flats")

        if o.source == "panel":
            self._say("light panel: finding and connecting it")
            self._panel = rig.panel()

        # 3. per filter
        for k, filt in enumerate(want):
            self._check_stop()
            if filt:
                slot = names.index(filt) + 1
                self._say(f"{filt}: filter wheel to slot {slot}", filter=filt, phase="exposure")
                rig.set_filter(slot)
            else:
                r.filter = ""
            rest_needs_panel = k < len(want) - 1 or (dark_flats and dark is None)
            if o.source == "sky":
                res = self._sky_filter(o, filt, settings, size)
            else:
                res = self._filter(o, filt, settings, size, dark, dark_flats, rest_needs_panel)
            r.results.append(res)
        if not r.panel_can_come_off:
            self._release_panel(o)

        self.memory["last"] = {"utc": _utc(), "angle": ang, "source": o.source, "focus": pos,
                               "filters": [x["filter"] for x in r.results]}
        self._save()

        # 5. masters
        if o.masters:
            self._masters(r.results)

    # ------------------------------------------------------------ steps
    def _cool(self, o: FlatsOptions, cam: dict, lights: dict) -> None:
        rig, r = self.rig, self.run
        if cam.get("cooler_on") is None:
            self._warn("the camera has no cooler: flats at the sensor's own temperature")
            return
        target = o.cooler_c
        if target is None:
            target = cam.get("cooler_target_c")
        if target is None and isinstance(lights.get("temp_c"), (int, float)):
            target = round(float(lights["temp_c"]))
        if target is None:
            self._warn("no cooler set point known (none set, no recent lights): the cooler is left as it is")
            return
        target = float(target)
        r.target_c = target
        if not cam.get("cooler_on") or cam.get("cooler_target_c") != target:
            rig.set_cooler(target)
        end = self.clock() + COOL_WAIT_S
        while True:
            self._check_stop()
            t = (rig.camera() or {}).get("temperature_c")
            r.temperature_c = t
            if isinstance(t, (int, float)) and t <= target + COOL_MARGIN_C:
                self._say(f"cooling: {t:.1f} °C, at the set point {target:g} °C", phase="cooling")
                return
            if self.clock() > end:
                raise DeviceError(f"the camera did not cool to {target:g} °C in {COOL_WAIT_S / 60:.0f} min "
                                  f"(it is at {t} °C)")
            self._say(f"cooling: {t if t is None else round(t, 1)} °C → {target:g} °C", phase="cooling")
            self.sleep(15.0)

    def _shot(self, seconds: float, settings: dict, size, kind: str = "flat", count: int = 1, save: bool = False,
              progress: Callable[[int], None] = lambda i: None) -> dict:
        res = self.rig.expose(seconds, kind, count, save, settings, progress)
        st = res.get("stats") or {}
        size = size or self._size
        if size is None and st.get("width"):
            self._size = (st.get("width"), st.get("height"))
        elif size and (st.get("width"), st.get("height")) != tuple(size) and not _fits(st, size):
            raise _SizeMismatch(st.get("width"), st.get("height"), res.get("path") or "")
        return res

    def _checked_shot(self, seconds: float, settings: dict, size, **kw) -> dict:
        """A shot whose frame must be the lights' size: set back to it once, else refused."""
        try:
            return self._shot(seconds, settings, size, **kw)
        except _SizeMismatch as exc:
            size = size or self._size
            if exc.path:
                self.rig.discard(exc.path)
            self._warn(f"the frame came out {exc.width}x{exc.height}, the lights are {size[0]}x{size[1]}: "
                       "setting the camera's frame back to the lights' size")
            self.rig.set_frame(int(size[0]), int(size[1]))
            try:
                return self._shot(seconds, settings, size, **kw)
            except _SizeMismatch as again:
                if again.path:
                    self.rig.discard(again.path)
                raise DeviceError(f"the frames are {again.width}x{again.height} but the lights are {size[0]}x"
                                  f"{size[1]}: flats of another size cannot calibrate them. Stopped") from None

    def _refuse(self, st: dict, what: str) -> None:
        med, sat = float(st.get("median") or 0), float(st.get("saturated_pct") or 0)
        if sat > SATURATED_PCT:
            raise DeviceError(f"{what}: {sat:.1f} % of the pixels are saturated: refused (too much light)")
        if med < DIM_PCT / 100 * FULL:
            raise DeviceError(f"{what}: median {med:.0f} is under {DIM_PCT:g} % of full: refused (panel off or "
                              "cap on?)")

    def _find_exposure(self, o: FlatsOptions, filt: str, settings: dict, size, panel: Panel | None) -> tuple:
        """(panel level or None, seconds, median) for the target level."""
        r, tgt = self.run, o.target_adu
        lo, hi = tgt * (1 - BAND), tgt * (1 + BAND)
        mem = self.remembered(o.source, filt)
        level = float(mem["level"]) if mem and mem.get("level") is not None and panel else (START_LEVEL if panel else None)
        sec = float(mem["seconds"]) if mem and mem.get("seconds") else START_S
        for n in range(1, MAX_TESTS + 1):
            self._check_stop()
            if panel is not None:
                panel.on(level)
            r.test, r.level, r.seconds = n, level, sec
            st = self._checked_shot(sec, settings, size)["stats"]
            med = float(st.get("median") or 0)
            self._say(f"{filt or 'flats'}: finding exposure (test {n}: {100 * med / FULL:.0f} % of full"
                      + (f", panel {level:g} %" if level is not None else "") + f", {sec:g} s)", phase="exposure")
            if lo <= med <= hi and float(st.get("saturated_pct") or 0) <= SATURATED_PCT:
                return level, sec, med
            signal = med - o.pedestal
            if signal < NO_LIGHT_ADU:
                raise DeviceError(f"{filt or 'flats'}: no light reaches the camera (median {med:.0f}): panel off, cap "
                                  "on, or the Dark filter in?")
            if med >= 0.95 * FULL:
                want = sec / 4.0   # saturated: the median says nothing about how much too bright
            else:
                want = sec * tgt / max(signal, 50.0)
            if panel is not None and want > LONG_S and level < 100:
                level = min(100.0, level * 2)
                continue
            if panel is not None and want < SHORT_S and level > 1:
                level = max(1.0, float(int(level) // 3 or 1))
                continue
            new = round(min(max(want, MIN_S), MAX_S), 3)
            if new == sec:
                break
            sec = new
        raise DeviceError(f"{filt or 'flats'}: could not reach a median of {tgt} in {MAX_TESTS} tests"
                          + (" (the panel is too dim at 100 %)" if level == 100 else ""))

    def _filter(self, o: FlatsOptions, filt: str, settings: dict, size, dark: int | None, dark_flats: bool,
                rest_needs_panel: bool) -> dict:
        rig, r = self.rig, self.run
        panel = self._panel
        if o.source == "manual" and not self.remembered(o.source, filt):
            self._say(f"{filt or 'flats'}: set your light to a steady, even brightness; the exposure is found for it")
        level, sec, med = self._find_exposure(o, filt, settings, size, panel)
        self._remember(o.source, filt, level, sec, med)
        name = filt or "flats"

        def prog(kind: str, label: str):
            def p(i: int) -> None:
                r.index = i
                r.step = f"{name}: {label} {i}/{o.count}"
            return p
        self._say(f"{name}: flats 0/{o.count} at {sec:g} s" + (f", panel {level:g} %" if level is not None else ""),
                  phase="flats", index=0, total=o.count, seconds=sec, level=level)
        res = self._checked_shot(sec, settings, size, kind="flat", count=o.count, save=True,
                                 progress=prog("flat", "flats"))
        self._refuse(res.get("stats") or {}, f"{name} flats")
        out = {"filter": filt, "level": level, "seconds": sec, "median": med, "flats": o.count,
               "flat_path": res.get("path") or "", "dark_flats": 0, "dark_path": ""}
        self._say(f"{name}: flats {o.count}/{o.count} done")
        if panel is not None:
            panel.off()
        if not rest_needs_panel and o.source == "panel":
            self._release_panel(o)
        if dark_flats:
            self._check_stop()
            if dark is not None:
                self._say(f"{name}: filter wheel to the Dark slot {dark} for dark flats")
                rig.set_filter(dark)
            self._say(f"{name}: dark flats 0/{o.count} at {sec:g} s", phase="darkflats", index=0, total=o.count)
            dres = self._checked_shot(sec, settings, size, kind="dark", count=o.count, save=True,
                                      progress=prog("dark", "dark flats"))
            out.update(dark_flats=o.count, dark_path=dres.get("path") or "")
            self._say(f"{name}: dark flats {o.count}/{o.count} done")
        return out

    def _sky_filter(self, o: FlatsOptions, filt: str, settings: dict, size) -> dict:
        """Twilight flats: the exposure is solved again after every frame as the sky dims (or brightens)."""
        r = self.run
        level, sec, med = self._find_exposure(o, filt, settings, size, None)
        tgt, name = o.target_adu, filt or "flats"
        lo, hi = tgt * (1 - BAND), tgt * (1 + BAND)
        taken, tries, path, exps = 0, 0, "", []
        self._say(f"{name}: flats 0/{o.count} (twilight)", phase="flats", index=0, total=o.count)
        while taken < o.count:
            self._check_stop()
            tries += 1
            if tries > 3 * o.count:
                break
            res = self._checked_shot(sec, settings, size, kind="flat", count=1, save=True)
            st = res.get("stats") or {}
            m = float(st.get("median") or 0)
            if lo <= m <= hi and float(st.get("saturated_pct") or 0) <= SATURATED_PCT:
                taken += 1
                path = res.get("path") or path
                exps.append(sec)
                r.index = taken
                self._say(f"{name}: flats {taken}/{o.count} ({sec:g} s, {100 * m / FULL:.0f} % of full)")
            elif res.get("path"):
                self.rig.discard(res["path"])
            want = sec * tgt / max(m - o.pedestal, 50.0) if m < 0.95 * FULL else sec / 4
            if want > MAX_S:
                self._warn(f"{name}: the sky got too dark for flats after {taken}")
                break
            sec = round(min(max(want, MIN_S), MAX_S), 3)
        if taken < 3:
            raise DeviceError(f"{name}: only {taken} twilight flats were usable: too few for a master")
        return {"filter": filt, "level": None, "seconds": exps[-1], "median": med, "flats": taken,
                "flat_path": path, "dark_flats": 0, "dark_path": ""}

    def _release_panel(self, o: FlatsOptions) -> None:
        r = self.run
        if r.panel_can_come_off:
            return
        if o.source == "panel":
            self._panel_done("frames in")
            r.panel_can_come_off = True
            self._say("PANEL CAN COME OFF NOW: every frame that needs it is in (the mount still does not move)")
        elif o.source == "manual":
            r.panel_can_come_off = True
            self._say("all frames are in: your light can be switched off now")

    def _remember(self, source: str, filt: str, level, sec: float, med: float) -> None:
        if source == "sky":
            return
        self.memory.setdefault("remember", {}).setdefault(source, {})[filt] = {
            "level": level, "seconds": sec, "median": round(med), "utc": _utc()}
        self._save()

    def _masters(self, results: list) -> None:
        r = self.run
        r.phase = "masters"
        for kind, key in (("dark", "dark_path"), ("flat", "flat_path")):
            for x in results:
                self._check_stop()
                if not x.get(key):
                    continue
                what = f"{x['filter'] or 'flats'} {'dark-flat' if kind == 'dark' else 'flat'} master"
                self._say(f"building masters: {what}")
                job = self.rig.build_master(kind, x[key])
                if job.get("state") != "done":
                    self._warn(f"{what} failed: {job.get('error') or job.get('state')}")
                    continue
                r.masters.append({"kind": kind, "filter": x["filter"], "master": job.get("master", "")})


class _SizeMismatch(Exception):
    def __init__(self, width, height, path: str) -> None:
        super().__init__(f"{width}x{height}")
        self.width, self.height, self.path = width, height, path


def _fits(st: dict, size) -> bool:
    """Every still starts from the whole sensor (camera.full_frame), 6248 wide on the ASI2600MC while
    older lights are 6240: a flat up to calib.EDGE_TRIM_PX larger still calibrates them (its top-left part)."""
    from .calib import EDGE_TRIM_PX  # noqa: PLC0415
    try:
        return all(0 <= int(a) - int(b) <= EDGE_TRIM_PX for a, b in zip((st.get("width"), st.get("height")), size))
    except (TypeError, ValueError):
        return False
