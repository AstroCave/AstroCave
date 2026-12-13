"""The Moon button: one press takes a Moon picture by a fixed, tested method:

1. **Go To the Moon** with Moon tracking (only when the press asked for it and the scope is not on the Moon yet;
   the mount's own checks apply: the horizon line, the roof), then **centre it** on the circle of its limb (a
   partly lit Moon is centred on the whole Moon, not its bright part); a failed centring is a warning;
2. **the filter** the press chose (the wheel's focus offsets follow, as for any filter change);
3. **the exposure**: full-frame test frames from the last good exposure (4 ms at gain 100 to start), adjusted until
   the lit Moon sits near 55 % of full (never clipped);
4. **a focus sweep on the Moon**: 7 positions a few steps apart (0.3 of the autofocus step, e.g. 60 for 200) round the
   last Moon focus for that filter (whatever the temperature) or round the focuser's position now,
   always approached from below; 3 frames each, graded on fine detail; widened (up to 20 more) while the best is at
   an end, and a best still at an end is not remembered as the Moon focus;
5. **the burst**: 30 full-frame 16-bit FITS, kept in Moon/<date>/ like any Moon picture;
6. **focus and filter put back** as they were (a Moon focus through one filter is no star focus: a Moon
   focus left in place can cost a night plan its plate solves);
7. **the stack** (moonstack.py): local alignment, the best 70 %, Richardson-Lucy, neutral colour; a 16-bit TIF and
   a PNG next to the frames. Nothing is drawn on them.

Refused while a plan runs or waits, a Sun watch runs, solar mode is on (the Sun's filter is for the Sun: the Moon
button is for night use), or the camera or focuser is busy. Stop ends it at the next step and still puts focus and
filter back.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from . import fits as fitsio, moonstack
from .calib import filter_id
from .files import write_atomic

log = logging.getLogger(__name__)

FRAMES = 30
FRAMES_BRIGHT = 60                 # a crescent low in a bright sky needs more (about 41 of 58 kept)
BRIGHT_SKY = 0.02                  # the sky's median, a share of full at the Moon's exposure: twilight above this
EARTHSHINE_SUN_DEG = -10.0         # earthshine wants a dark sky: the Sun this far down or more
GAIN = 100
EXPOSURE_MS = 4.0                  # the tested start
EXPOSURE_MS_RANGE = (0.05, 200.0)
LEVEL_AIM = 0.55                   # the lit Moon's bright end, a share of full
LEVEL_OK = (0.35, 0.80)
EXPOSURE_TRIES = 6
SWEEP_POINTS = 7
SWEEP_SHOTS = 3
SWEEP_STEP_SHARE = 0.3             # of the autofocus step (200 -> 60)
SWEEP_WIDEN = 20                   # more positions at most, when the best is at an end (3 is too few)
BACKLASH_STEPS = 2.5               # approach from below by this many sweep steps (150 for a 60 step)
SAME_TEMP_C = 3.0                  # the last Moon focus for the filter is the centre when this close in temperature
STALE_STEPS = 300                  # a remembered Moon focus this far from a NEWER star focus (same filter) is stale



def remembered_focus(memory: dict, name: str) -> dict | None:
    """The last Moon focus through this filter. A renamed filter ("UV/IR" to "UV-IR") must still be found, or the
    sweep starts ~800 steps off; names match as the
    calibration does (case and punctuation do not count), the newest entry winning."""
    if name in memory:
        return memory[name]
    hits = [v for k, v in memory.items() if isinstance(v, dict) and filter_id(k) == filter_id(name)]
    return max(hits, key=lambda v: str(v.get("utc") or ""), default=None)

class MoonRig(Protocol):
    """What the Moon picture needs from the rig (app.py; a fake in the tests)."""
    def busy(self) -> str: ...                                     # "" when free, else what holds the rig
    def on_moon(self) -> bool: ...
    def goto_moon(self) -> None: ...                               # waits; raises with why
    def centre(self, exposure_s: float, gain: int) -> tuple[bool, str]: ...   # centres on the limb; waits
    def shot(self, exposure_s: float, gain: int) -> tuple[dict, np.ndarray]: ...   # one unsaved full frame
    def burst(self, n: int, exposure_s: float, gain: int, stop: threading.Event,
              note: Callable[[int], None]) -> list[Path]: ...      # saved frames (absolute paths)
    def focuser(self) -> dict: ...                                 # {"position", "temperature_c", "step", "backlash"}
    def focus_to(self, position: int) -> None: ...                 # waits
    def wheel(self) -> dict: ...                                   # {"slot", "names"} ({} without a wheel)
    def set_filter(self, slot: int) -> None: ...                   # waits
    def abort(self) -> None: ...                                   # stops a camera exposure and a focuser move


@dataclass
class MoonJob:
    id: str = ""
    state: str = "idle"            # idle | running | done | failed | stopped
    step: str = ""
    error: str = ""
    warnings: list = field(default_factory=list)
    started: float = 0.0
    finished: float = 0.0
    goto: bool = False
    centred: str = ""              # the centring's outcome ("" when not asked)
    filter: str = ""
    exposure_ms: float | None = None
    gain: int = GAIN
    level: float | None = None     # the lit Moon's bright end at that exposure, share of full
    focus: dict = field(default_factory=dict)   # {"start", "best", "curve": [[pos, grade], ...], "skipped"}
    frames: int = 0
    taken: int = 0
    used: int = 0
    folder: str = ""
    files: list = field(default_factory=list)
    where: str = ""        # this rig, or the processing computer that stacked it
    sky_level: float | None = None   # the sky's median at the Moon's exposure, a share of full
    bright_sky: bool = False         # twilight (or a bright sky): more frames, a neutral detail version
    crossings: list = field(default_factory=list)   # frames with something crossing (birds), kept apart


class MoonPicture:
    def __init__(self, rig: MoonRig, data_dir: Path, state_dir: Path,
                 on_done: Callable[[dict], None] | None = None) -> None:
        self.rig, self.data_dir = rig, Path(data_dir)
        self.file = Path(state_dir) / "moon_picture.json"
        self.router = None   # wherestack.Router (set by the app)
        self.on_done = on_done
        self.job = MoonJob()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.memory = self._load()

    # ----------------------------------------------------------- remembered
    def _load(self) -> dict:
        try:
            d = json.loads(self.file.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        try:
            write_atomic(self.file, json.dumps(self.memory, indent=1) + "\n")
        except OSError as exc:
            log.info("moon picture: not saved: %s", exc)

    # --------------------------------------------------------------- public
    def status(self) -> dict:
        out = asdict(self.job)
        out["last_focus"] = self.memory.get("focus", {})
        out["last_exposure_ms"] = self.memory.get("exposure_ms")
        return out

    def start(self, goto: bool = False, frames: int = FRAMES, gain: int | None = None, filter_slot: int | None = None,
              focus: bool = True, restore: bool = True, centre: bool | None = None) -> dict:
        frames = int(frames)
        if not 5 <= frames <= 200:
            raise ValueError("frames: 5 to 200")
        g = GAIN if gain is None else int(gain)
        if not 0 <= g <= 1000:
            raise ValueError("gain: 0 to 1000")
        with self._lock:
            if self.job.state == "running":
                raise ValueError("a Moon picture is being taken: wait for it, or Stop it")
            why = self.rig.busy()
            if why:
                raise ValueError(f"not now: {why}")
            if not goto and not self.rig.on_moon():
                raise ValueError("the scope is not on the Moon: press with Go To (it slews there and tracks the Moon)")
            self._stop.clear()
            self.job = MoonJob(id=time.strftime("%H%M%S"), state="running", step="starting", started=time.time(),
                               goto=bool(goto), gain=g, frames=frames)
            ctr = bool(goto) if centre is None else bool(centre)   # by default after a Go To (it can land off)
            self._thread = threading.Thread(target=self._run, args=(goto, frames, g, filter_slot, focus, restore, ctr),
                                            name="moon-picture", daemon=True)
            self._thread.start()
        return self.status()

    def stop(self) -> dict:
        if self.job.state == "running":
            self._stop.set()
            self.job.step = "stopping…"
            try:
                self.rig.abort()
            except Exception as exc:  # noqa: BLE001 - stopping anyway
                log.info("moon picture: abort: %s", exc)
        return self.status()

    # ------------------------------------------------------------------ run
    def _check(self) -> None:
        if self._stop.is_set():
            raise _Stopped

    def _run(self, goto: bool, frames: int, gain: int, filter_slot: int | None, focus: bool, restore: bool,
             centre: bool = False) -> None:
        j = self.job
        start_pos: int | None = None
        start_slot: int | None = None
        try:
            if goto and not self.rig.on_moon():
                j.step = "Go To the Moon"
                self.rig.goto_moon()
            self._check()
            w = self.rig.wheel() or {}
            names = list(w.get("names") or [])
            start_slot = w.get("slot")
            if filter_slot is not None and names:
                if not 1 <= int(filter_slot) <= len(names):
                    raise ValueError(f"filter slot must be 1-{len(names)}")
                if "dark" in names[int(filter_slot) - 1].lower():
                    raise ValueError("that slot is the dark (blank) filter")
                if int(filter_slot) != start_slot:
                    j.step = f"filter {names[int(filter_slot) - 1]}"
                    self.rig.set_filter(int(filter_slot))
            if filter_slot is None and names and start_slot and 0 < start_slot <= len(names) \
                    and any(w in names[start_slot - 1].lower() for w in ("dark", "blank", "cap", "shut", "closed")):
                # "as now" with the wheel on Dark (left from the darks): a plain filter instead
                low = [n.strip().lower() for n in names]
                pick = next((low.index(w) + 1 for w in ("uv/ir", "l", "lum", "luminance", "clear", "raw") if w in low), None)
                if pick is None:
                    raise ValueError(f"the filter wheel is on {names[start_slot - 1]}: choose a filter for the Moon")
                j.warnings.append(f"the wheel was on {names[start_slot - 1]}: {names[pick - 1]} used")
                self.rig.set_filter(pick)
                filter_slot = pick
            slot = int(filter_slot) if filter_slot is not None else start_slot
            j.filter = names[slot - 1] if names and slot and 0 < slot <= len(names) else ""
            self._check()
            if centre:
                j.step = "centring the Moon (on its limb)"
                ms = float(self.memory.get("exposure_ms") or EXPOSURE_MS)
                inside = self._moon_in_frame(ms / 1000.0, gain)
                if inside:
                    # a thin crescent at dawn: after a perfect Go To (0.0') the limb centring can take
                    # the twilight sky's slope for the Moon's glow and walk the mount 1.6 deg away. The Moon whole
                    # in the frame needs no centring (the stack crops round it wherever it is): stay put
                    j.centred = inside
                    centre = False
            if centre:
                try:
                    ok, why = self.rig.centre(ms / 1000.0 / 4.0, gain)   # its frames are binned 2x2: 4x the light
                except Exception as exc:  # noqa: BLE001 - the picture goes on
                    ok, why = False, str(exc)[:200]
                self._check()
                j.centred = why
                if not ok:
                    j.warnings.append(f"not centred ({why}): the picture goes on where the Go To left it")
            self._check()
            f = self.rig.focuser() or {}
            start_pos = int(f["position"]) if f.get("position") is not None else None
            exposure_s = self._exposure(gain)
            self._check()
            if focus and start_pos is not None:
                self._sweep(f, exposure_s, gain)
            else:
                j.focus = {"skipped": "no focuser" if start_pos is None else "focus not asked for"}
            self._check()
            if j.bright_sky and frames == FRAMES:
                # a dawn crescent: the twilight sky and a low Moon's seeing cost frames
                frames = j.frames = FRAMES_BRIGHT
                j.warnings.append(f"a bright sky ({j.sky_level:.0%} of full): {FRAMES_BRIGHT} frames instead of "
                                  f"{FRAMES}; earthshine needs a dark sky (Sun {EARTHSHINE_SUN_DEG:.0f} deg or lower)")
            j.step = f"taking {frames} frames at {exposure_s * 1000:.2f} ms"
            paths = self.rig.burst(frames, exposure_s, gain, self._stop,
                                   lambda n: setattr(j, "taken", n))
            j.taken = len(paths)
            self._check()
            if paths:
                j.folder = str(paths[0].parent.relative_to(self.data_dir)) if str(paths[0]).startswith(
                    str(self.data_dir)) else str(paths[0].parent)
            # focus and filter back before the stack (minutes on a small computer): the scope is free sooner
            try:
                self._put_back(restore, start_slot, start_pos)
            except Exception as exc:  # noqa: BLE001
                # a focuser error ("Failed to set position. Error: 5") putting focus back must not fail the whole job
                # and leave the saved frames unstacked. Once more, then a warning: the frames are stacked anyway
                time.sleep(2.0)
                try:
                    self._put_back(restore, start_slot, start_pos)
                except Exception as exc2:  # noqa: BLE001
                    j.warnings.append(f"focus/filter not put back ({exc2 or exc}): put it back by hand; "
                                      "the frames are stacked anyway")
            start_pos = start_slot = None
            paths = self._set_crossings_apart(paths)
            self._stack(paths)
            j.state = "done"
            j.step = (f"{j.used} of {j.taken} frames stacked and sharpened"
                      + (f", {j.filter}" if j.filter else "") + f", {j.exposure_ms:.2f} ms gain {gain}"
                      + (f", focus {j.focus['best']}" if j.focus.get("best") is not None else ""))
        except _Stopped:
            j.state, j.step = "stopped", "stopped"
        except Exception as exc:  # noqa: BLE001 - shown on the page
            if self._stop.is_set():   # Stop aborted a frame or a move under way: that is a stop, not a failure
                j.state, j.step = "stopped", "stopped"
                return
            log.warning("moon picture failed: %s", exc)
            j.state, j.error = "failed", str(exc)[:300]
        finally:
            if start_pos is not None or start_slot is not None:
                try:
                    self._stop.clear()   # the way back must not be stopped too
                    self._put_back(restore, start_slot, start_pos)
                except Exception as exc:  # noqa: BLE001
                    j.warnings.append(f"focus/filter not put back: {exc}")
            j.finished = time.time()
            if self.on_done:
                try:
                    self.on_done(self.status())
                except Exception:  # noqa: BLE001 - the journal is extra
                    log.exception("moon picture: on_done")

    def _set_crossings_apart(self, paths: list[Path]) -> list[Path]:
        """Frames with something crossing the sky (birds, a plane) copied to a "crossings" folder beside the frames
        (FITS as taken + 16-bit TIF + PNG) and left out of the stack; nothing is deleted. Never fails the picture."""
        j = self.job
        if len(paths) < 3:
            return paths
        try:
            j.step = "looking for anything crossing the sky (birds, planes)"
            _h, raw0 = fitsio.read_image(paths[0])
            idx = moonstack.crossings(paths, moonstack.find_moon(raw0))
            del raw0
        except Exception as exc:  # noqa: BLE001 - the picture goes on with every frame
            log.warning("moon picture: crossings: %s", exc)
            return paths
        if not idx:
            return paths
        where = paths[0].parent / "crossings"
        for i in idx:
            try:
                moonstack.write_crossing(paths[i], where)
            except Exception as exc:  # noqa: BLE001
                log.warning("moon picture: crossing %s: %s", paths[i].name, exc)
        j.crossings = [paths[i].name for i in idx]
        j.warnings.append(f"{len(idx)} frame(s) with something crossing the sky kept apart in "
                          f"{where.name}/ (not stacked, not deleted): frame " + ", ".join(str(i + 1) for i in idx))
        keep = [p for k, p in enumerate(paths) if k not in set(idx)]
        return keep if len(keep) >= 3 else paths

    def _put_back(self, restore: bool, slot: int | None, pos: int | None) -> None:
        if not restore:
            return
        w = self.rig.wheel() or {}
        if slot is not None and w.get("slot") is not None and w.get("slot") != slot:
            self.job.step = "filter back"
            self.rig.set_filter(int(slot))
        f = self.rig.focuser() or {}
        if pos is not None and f.get("position") is not None and abs(int(f["position"]) - pos) > 1:
            self.job.step = f"focus back to {pos}"
            self._focus_to(pos, f)

    def _focus_to(self, pos: int, f: dict | None = None) -> None:
        """Always arrive from below (the same side as the sweep): backlash taken up first."""
        f = f or self.rig.focuser() or {}
        cur = f.get("position")
        back = int(self._step(f) * BACKLASH_STEPS)
        if cur is not None and pos <= int(cur) and back > 0:
            self.rig.focus_to(max(0, pos - back))
        self.rig.focus_to(pos)

    @staticmethod
    def _step(f: dict) -> int:
        return max(5, int(round(float(f.get("step") or 100) * SWEEP_STEP_SHARE)))

    def _moon_in_frame(self, exposure_s: float, gain: int) -> str:
        """Why no centring is needed ("" when it is): the lit Moon is whole in one frame. Never fails the job."""
        try:
            lum, _full = self._frame(exposure_s, gain)
        except Exception:  # noqa: BLE001 - the centring decides then
            return ""
        c = moonstack.moon_centre(lum)
        if c is None or moonstack.touches_edge(lum):
            return ""
        h, w = lum.shape
        return (f"not moved: the Go To has the whole Moon in the frame ({100 * (c[0] / w - 0.5):+.0f}% across, "
                f"{100 * (c[1] / h - 0.5):+.0f}% down from the middle)")

    # ------------------------------------------------------------- exposure
    def _frame(self, exposure_s: float, gain: int) -> tuple[np.ndarray, float]:
        """One frame as luminance (one pixel per colour cell) and its full-scale value."""
        from .preview import BAYER, debayer  # noqa: PLC0415
        h, img = self.rig.shot(exposure_s, gain)
        full = 255.0 if img.dtype == np.uint8 else 65535.0
        pattern = h.get("BAYERPAT") if isinstance(h.get("BAYERPAT"), str) else None
        if pattern and pattern.upper() in BAYER:
            return debayer(img, pattern).mean(axis=-1), full
        return np.asarray(img, np.float32), full

    def _exposure(self, gain: int) -> float:
        j = self.job
        ms = float(self.memory.get("exposure_ms") or EXPOSURE_MS)
        if self.memory.get("gain") not in (None, gain):
            ms *= 10 ** ((float(self.memory["gain"]) - gain) / 200.0)   # ZWO gain: 0.1 dB a unit
        ms = min(max(ms, EXPOSURE_MS_RANGE[0]), EXPOSURE_MS_RANGE[1])
        for _ in range(EXPOSURE_TRIES):
            self._check()
            j.step = f"exposure: trying {ms:.2f} ms"
            lum, full = self._frame(ms / 1000.0, gain)
            lit = moonstack.lit_mask(lum)
            if lit is None:
                level = float(np.percentile(lum, 99.95)) / full
                if level < 0.02 and ms < EXPOSURE_MS_RANGE[1]:
                    ms = min(ms * 6.0, EXPOSURE_MS_RANGE[1])
                    continue
                if level > 0.5 and ms > EXPOSURE_MS_RANGE[0]:
                    # a bright frame with no Moon in it: the sky (dawn, dusk) swamped it; much shorter
                    ms = max(ms * 0.2, EXPOSURE_MS_RANGE[0])
                    continue
                raise RuntimeError("no Moon in the frame (cloud, or the Go To left it out of the field)")
            # a dawn crescent: the level of the box (crescent + bright sky) chose 131 ms and 20k of the
            # crescent's pixels clipped; 20 ms was right. The lit Moon's own pixels (sky taken away to find them), and
            # any of them clipped counts as clipped
            moon = lum[lit]
            level = float(np.percentile(moon, 99.9)) / full
            if float(np.mean(moon >= 0.98 * full)) > 0.001:
                level = 1.0
            j.level, j.exposure_ms = round(level, 3), round(ms, 3)
            if LEVEL_OK[0] <= level <= LEVEL_OK[1]:
                break
            new = ms * LEVEL_AIM / max(level, 1e-3) if level < 0.98 else ms * 0.4   # clipped: well down
            new = min(max(new, EXPOSURE_MS_RANGE[0]), EXPOSURE_MS_RANGE[1])
            if abs(new - ms) / ms < 0.03:
                break   # at a limit: use what there is
            ms = new
        else:
            j.warnings.append(f"exposure not settled: {ms:.2f} ms leaves the Moon at {j.level:.0%} of full")
        j.sky_level = round(float(np.median(lum)) / full, 4)
        j.bright_sky = j.sky_level >= BRIGHT_SKY
        # judged on the last frame tried (an over-exposed first try at dawn can make the sky "the Moon")
        if moonstack.touches_edge(lum):
            j.warnings.append("the Moon runs off the edge of the frame: part of it is not in the picture")
        self.memory.update(exposure_ms=round(ms, 3), gain=gain)
        self._save()
        return ms / 1000.0

    # ---------------------------------------------------------------- focus
    def _grade(self, exposure_s: float, gain: int) -> float:
        lum, _full = self._frame(exposure_s, gain)
        box = moonstack.find_moon(lum)
        # the sky taken away first (at dawn the sky in the box can be was 30 % of the crescent's peak, over the
        # 15 % "lit" mark, so the score was partly sky)
        return moonstack.focus_grade(np.clip(moonstack.sky_removed(lum, None, box), 0, None) if box else lum)

    def _sweep(self, f: dict, exposure_s: float, gain: int) -> None:
        j = self.job
        step = self._step(f)
        start = int(f["position"])
        temp = f.get("temperature_c")
        centre, why = start, "the focuser's position"
        last = remembered_focus(self.memory.get("focus") or {}, j.filter or "-")
        if last and last.get("position") is not None and not last.get("at_end"):
            # started from the star focus the sweep may never reach the Moon's (
            # a Raw-slot Moon focus is some 800 steps from a filtered star focus). The last Moon focus through this
            # filter is a far better start even at another temperature (the sweep covers a few degrees' drift).
            centre = int(last["position"])
            close = temp is None or last.get("temperature_c") is None \
                or abs(float(temp) - float(last["temperature_c"])) <= SAME_TEMP_C
            why = "the last Moon focus for this filter" + ("" if close else " (at another temperature)")
        star = f.get("star_focus") or {}
        same = star.get("position") is not None and filter_id(str(star.get("filter") or "")) == filter_id(j.filter or "-")
        if same and (last is None or last.get("position") is None or last.get("at_end")
                     or str(star.get("utc") or "") > str(last.get("utc") or "")
                     and abs(int(last["position"]) - int(star["position"])) > STALE_STEPS):
            # a remembered Moon focus can predate a focuser slip or reset (3600 steps off, while the star focus
            # and the Moon's were 40 apart that night). A star focus through the
            # same filter, newer than the Moon focus and far from it, is the better start: Moon and stars focus
            # within a sweep of each other through one filter (the ~800 steps above are Raw against a filter)
            centre, why = int(star["position"]), "the newest star focus for this filter" + (
                f" (the Moon focus {last['position']} is older and {abs(int(last['position']) - int(star['position']))}"
                " steps away)" if last and last.get("position") is not None and not last.get("at_end") else "")
        half = SWEEP_POINTS // 2
        positions = [max(0, centre + step * k) for k in range(-half, half + 1)]
        j.focus = {"start": start, "centre": centre, "from": why, "step": step, "curve": []}
        curve: dict[int, float] = {}

        def measure(ps: list[int]) -> None:
            for n, p in enumerate(ps):
                self._check()
                j.step = f"focus: {p} ({len(curve) + 1} of {len(curve) + len(ps) - n})"
                if n == 0:
                    self._focus_to(p)
                else:
                    self.rig.focus_to(p)   # going up: already from below
                g = [self._grade(exposure_s, gain) for _ in range(SWEEP_SHOTS)]
                curve[p] = float(np.mean(g))
                j.focus["curve"] = [[q, round(curve[q], 3)] for q in sorted(curve)]

        measure(positions)
        for _ in range(SWEEP_WIDEN):
            ps = sorted(curve)
            best = max(ps, key=lambda q: curve[q])
            if best == ps[-1]:
                measure([best + step])
            elif best == ps[0] and best - step >= 0:
                measure([best - step])
            else:
                break
        ps = sorted(curve)
        best = max(ps, key=lambda q: curve[q])
        at_end = best in (ps[0], ps[-1])
        if at_end:
            j.warnings.append("the focus sweep's best is at its end: focus may be off (seeing, or far from focus)")
        j.step = f"focus: best {best}"
        self._focus_to(best)
        j.focus["best"] = best
        fs = self.memory.setdefault("focus", {})
        # a best at the sweep's end is not a focus: kept, but marked, so the next sweep does not start from it
        # (otherwise a sweep's end could be remembered as the Moon focus)
        fs[j.filter or "-"] = {"position": best, "temperature_c": temp, "at_end": at_end,
                               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self._save()

    # ---------------------------------------------------------------- stack
    def _stack(self, paths: list[Path]) -> None:
        j = self.job
        if len(paths) < 3:
            raise RuntimeError(f"only {len(paths)} frames were taken: too few to stack")
        router = getattr(self, "router", None)
        inside = all(str(p).startswith(str(self.data_dir)) for p in paths)
        if router is None or not inside:
            return self._stack_here(paths)
        # (wherestack.py): here, or on a processing computer with OpenCV when that gives better detail
        stem = datetime.now().strftime("Moon_%Y-%m-%d_%H%M%S")
        rels = [str(p.relative_to(self.data_dir)) for p in paths]
        folder = paths[0].parent.relative_to(self.data_dir)

        def here() -> list:
            self._stack_here(paths, stem)
            return [Path(f).name for f in j.files]
        r = router.run("moon", rels, sum(p.stat().st_size for p in paths) / 1e6, here,
                       {"stem": stem, "exposure_ms": j.exposure_ms, "gain": j.gain, "filter": j.filter},
                       step=lambda s: setattr(j, "step", s[:200]))
        j.files = [str(folder / Path(n).name) for n in r["files"]]
        j.where = r["where"]

    def _stack_here(self, paths: list[Path], stem_name: str = "") -> None:
        j = self.job
        r = moonstack.stack(paths, step=lambda s: setattr(j, "step", s))
        j.used = int(r["used"])
        stem = paths[0].parent / (stem_name or datetime.now().strftime("Moon_%Y-%m-%d_%H%M%S"))
        how = (f"{r['used']} of {r['frames']} frames, {j.exposure_ms} ms gain {j.gain}"
               + (f", {j.filter}" if j.filter else ""))
        j.step = "writing the pictures"
        names = moonstack.write(stem, r["stack"], r["sharp"], how)
        if j.bright_sky:
            # the colour stack is blue from the twilight sky; the neutral detail version as well
            j.step = "writing the neutral detail version"
            names += moonstack.write_detail(stem, r["sharp"], how)
        j.files = [str((paths[0].parent / n).relative_to(self.data_dir)) if str(paths[0]).startswith(
            str(self.data_dir)) else n for n in names]
        from .preview import release_memory  # noqa: PLC0415
        del r
        release_memory()

    def picture(self) -> Path:
        """The last picture's quick look (PNG)."""
        for rel in self.job.files:
            if rel.endswith("_sharp.png"):
                p = (self.data_dir / rel).resolve()
                if str(p).startswith(str(self.data_dir.resolve())) and p.is_file():
                    return p
        raise ValueError("no Moon picture yet")


class _Stopped(Exception):
    pass
