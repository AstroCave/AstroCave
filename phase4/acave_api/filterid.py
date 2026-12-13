"""What is in each filter slot? Measured, so nobody has to go and look.

With the scope on a star field (tracking), one short frame is taken through each slot, the reference slot
(Raw, L, Clear: the most light) first. The same stars are measured in every frame (aperture photometry per
colour channel, the background around each star taken off), so the result does not depend on moonlight,
the camera's offset or the sky. A filter shows as how much light it lets through, and in which colours:

    clear / empty        ~ all of it, in every colour
    broadband (UV/IR, light pollution)   most of it, tinted
    H-alpha / SII        a few per cent, red only        (on a colour camera; a mono camera tells only
    OIII                 a few per cent, green and blue   "narrowband")
    dual / tri-band      a few per cent, red and green/blue
    dark                 nothing: a cap, a blank, or the slot is blocked

Only the filter wheel and the camera move. The filter that was in goes back at the end. The result is a
suggestion shown to the user; names change only when the user renames the slots.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError, DeviceError

from . import fits
from .camera import Capture
from .center import solve_slot
from .livestack import find_stars
from .preview import BAYER, debayer, release_memory

log = logging.getLogger(__name__)

CHANNELS = ("red", "green", "blue")


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def photometry(img: np.ndarray, xy: np.ndarray, r_ap: float = 3.0, r_in: float = 6.0, r_out: float = 9.0
               ) -> np.ndarray:
    """(stars, channels) flux in a circle of ``r_ap`` px around each position, less the median of the ring
    ``r_in``..``r_out`` around it (the sky, moonlight and the camera's offset all go with it)."""
    h, w = img.shape[:2]
    n = int(np.ceil(r_out))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    out = np.full((len(xy), img.shape[2]), np.nan)
    for k, (x, y) in enumerate(xy):
        cx, cy = int(round(x)), int(round(y))
        if not (n <= cx < w - n and n <= cy < h - n):
            continue
        cut = img[cy - n:cy + n + 1, cx - n:cx + n + 1].astype(np.float64)
        d = np.hypot(xx - (x - cx), yy - (y - cy))
        ap, ring = d <= r_ap, (d >= r_in) & (d <= r_out)
        bg = np.median(cut[ring], axis=0)
        out[k] = (cut[ap] - bg).sum(axis=0)
    return out


def classify(throughput: float, colour: list[float] | None) -> tuple[str, str]:
    """(kind, what it probably is) from the light let through (all colours, 1 = like the reference) and, on a
    colour camera, per colour (red, green, blue)."""
    if throughput < 0.005:   # a real tri-band passes ~2 % of broadband starlight (one measured 1.8 %)
        return "dark", "nothing gets through: a cap, a blank or an opaque filter, or the slot is blocked"
    if colour is None:   # mono camera: brightness only
        if throughput >= 0.85:
            return "clear", "clear or empty (as much light as the reference)"
        if throughput >= 0.3:
            return "broadband", "a broadband filter (L, UV/IR cut, light pollution, or a colour filter)"
        return "narrowband", "a narrowband filter (H-alpha, OIII, SII...)"
    r, g, b = colour
    spread = max(colour) / max(min(colour), 1e-3)
    if throughput >= 0.85 and spread < 1.3:
        return "clear", "clear or empty (like the reference in every colour)"
    if throughput >= 0.3:
        tint = "" if spread < 1.3 else f", tinted ({CHANNELS[int(np.argmax(colour))]} passes most)"
        return "broadband", f"a broadband filter (UV/IR cut or light pollution){tint}"
    gb = max(g, b)
    if r > 3 * gb:
        return "ha", "H-alpha or SII (narrowband, red only)"
    if gb > 3 * r:
        return "oiii", "OIII (narrowband, green and blue only)"
    return "multiband", "dual- or tri-band (H-alpha + OIII)"


DARK_NAME = re.compile(r"\b(dark|blank|cap|opaque|shutter)\b", re.I)


def dark_slot_of(names: list[str], found: list[dict] | None = None) -> int | None:
    """The wheel slot (1-based) that blocks all light: one named Dark / Blank / Cap / Opaque / Shutter, else one
    Filter ID found dark. None when the wheel has none."""
    for i, n in enumerate(names, 1):
        if DARK_NAME.search(str(n)):
            return i
    for r in found or []:
        if r.get("kind") == "dark" and isinstance(r.get("slot"), int):
            return int(r["slot"])
    return None


def dark_slot_hook(wheel, found: Callable[[], list[dict]] = list) -> Callable:
    """Camera ``before_dark`` hook: darks and bias go through the wheel's dark slot when it has one, and the
    filter goes back afterwards (the returned undo). Without one, or without a wheel, nothing moves (a cap on the
    scope does the job)."""
    def hook(dev: str, cap) -> Callable[[], None] | None:
        try:
            w = wheel.status()
        except DeviceError:
            return None
        if not w.get("device") or not w.get("connected"):
            return None
        slot = dark_slot_of(w.get("names") or [], found())
        old = w.get("slot")
        if slot is None or slot == old:
            return None
        cap.note = f"wheel to its dark slot {slot}"
        wheel.set_slot(slot)
        wheel.wait_for(slot)
        cap.note = ""
        log.info("%s frames: wheel to the dark slot %d (was %s)", cap.kind, slot, old)
        if old is None:
            return None

        def back() -> None:
            wheel.set_slot(int(old))
            wheel.wait_for(int(old))
            log.info("wheel back to slot %d after the %s frames", old, cap.kind)
        return back
    return hook


@dataclass
class IdRun:
    state: str = "idle"  # idle | running | done | failed | cancelled
    step: str = ""
    error: str = ""
    reference: int | None = None
    slots: list[dict] = field(default_factory=list)
    started_utc: str = ""
    finished_utc: str = ""


class FilterIdentify:
    def __init__(self, camera, wheel, exposure_s: float = 10.0, binning: int = 2, min_stars: int = 8) -> None:
        self.camera, self.wheel = camera, wheel
        self.exposure_s, self.binning, self.min_stars = exposure_s, binning, min_stars
        self.run = IdRun()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, exposure_s: float | None = None) -> IdRun:
        if self._thread and self._thread.is_alive():
            raise DeviceError("already identifying the filters")
        st = self.wheel.status()
        if not st.get("device") or not st.get("connected"):
            raise DeviceError("no filter wheel connected")
        if exposure_s is not None:
            if not 0.5 <= exposure_s <= 120:
                raise ConfigError("exposure must be 0.5-120 s")
            self.exposure_s = exposure_s
        self._stop.clear()
        self.run = IdRun("running", "starting", started_utc=_utc())
        self._thread = threading.Thread(target=self._work, args=(self.run, st), name="filter-id", daemon=True)
        self._thread.start()
        return self.run

    def stop(self) -> IdRun:
        self._stop.set()
        return self.run

    def status(self) -> dict:
        return asdict(self.run)

    # ------------------------------------------------------------------ work
    def _frame(self, run: IdRun, slot: int, name: str) -> tuple[np.ndarray, bool]:
        """One frame through ``slot``: (image (H, W, channels), colour camera)."""
        run.step = f"slot {slot} ({name}): moving the wheel"
        self.wheel.set_slot(slot)
        self.wheel.wait_for(slot)
        time.sleep(1.0)   # a focus offset may follow the filter change
        run.step = f"slot {slot} ({name}): {self.exposure_s:g} s frame"
        with self.camera.exclusive(timeout=10.0) as dev:
            self.camera.configure(dev, "light", None, None, self.binning)
            cap = Capture(f"filterid{slot}", "exposing", "light", self.exposure_s, "none", "", _utc())
            self.camera.capture = cap
            self.camera.frame(dev, cap, slot, keep=True)
            cap.state, cap.finished_utc = "done", _utc()
        path = Path(cap.path)
        try:
            hdr, raw = fits.read_image(path)
        finally:
            path.unlink(missing_ok=True)
        pattern = hdr.get("BAYERPAT") if isinstance(hdr.get("BAYERPAT"), str) else None
        if pattern and pattern.upper() in BAYER:
            return debayer(raw, pattern), True
        return raw.astype(np.float32)[..., None], False

    def _work(self, run: IdRun, st: dict) -> None:
        names = list(st.get("names") or [])
        original = st.get("slot")
        ref = solve_slot(names, "auto") or original or 1
        order = [ref] + [i for i in range(1, len(names) + 1) if i != ref]
        run.reference = ref
        try:
            xy = ref_flux = None
            colour_cam = False
            for slot in order:
                if self._stop.is_set():
                    run.state, run.step = "cancelled", "stopped"
                    return
                name = names[slot - 1] if slot <= len(names) else f"Slot {slot}"
                img, colour_cam = self._frame(run, slot, name)
                lum = img.sum(axis=-1)
                if xy is None:
                    stars = find_stars(lum, 40)
                    top = float(np.percentile(lum, 99.999))
                    # leave out stars near saturation: their measured flux is too low in the bright slots
                    good = [s for s in stars if lum[int(round(s[1])), int(round(s[0]))] < 0.8 * max(top, 1.0)]
                    if len(good) < self.min_stars:
                        raise DeviceError(f"only {len(good)} usable stars through {name}: point the scope at a "
                                          "star field (tracking on, away from the Moon) and try again")
                    xy = np.array(good)[:, :2]
                    ref_flux = photometry(img, xy)
                flux = photometry(img, xy)
                del img, lum
                release_memory()
                ok = np.isfinite(ref_flux).all(axis=1) & (ref_flux.sum(axis=1) > 0)
                total = float(np.median(flux[ok].sum(axis=1) / ref_flux[ok].sum(axis=1))) if ok.any() else 0.0
                colour = None
                if colour_cam:
                    colour = [float(np.median(flux[ok, c] / np.maximum(ref_flux[ok, c], 1e-9))) for c in range(3)]
                kind, what = classify(max(0.0, total), colour)
                run.slots.append({"slot": slot, "name": name, "reference": slot == ref,
                                  "throughput_pct": round(100 * total, 1),
                                  "colour_pct": [round(100 * c, 1) for c in colour] if colour else None,
                                  "kind": "reference" if slot == ref else kind,
                                  "guess": "the reference (the most light)" if slot == ref else what,
                                  "stars": int(ok.sum())})
                log.info("filter slot %d (%s): %.1f %% of the light%s: %s", slot, name, 100 * total,
                         f" (R/G/B {', '.join(f'{100 * c:.0f}' for c in colour)} %)" if colour else "", kind)
            run.slots.sort(key=lambda r: r["slot"])
            run.state, run.step = "done", f"measured {len(run.slots)} slots against slot {ref}"
        except Exception as exc:  # noqa: BLE001 - reported through the run
            run.state, run.error = "failed", str(exc)
            log.error("identifying the filters failed: %s", exc)
        finally:
            if original:
                try:
                    self.wheel.set_slot(int(original))
                except Exception:  # noqa: BLE001 - reported in the log
                    log.exception("putting the filter back")
            run.finished_utc = _utc()
