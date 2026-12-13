"""Sky brightness (SQM) measured with the main camera: AstroCave as the acave_sqm host.

One frame where the telescope already points (near the zenith: nothing here moves the mount), the camera's own
signal taken off (a dark or bias master, else a cap-on frame of the same settings taken first: the "baseline"),
plate solved, then acave_sqm's photometry: catalogue stars give the zero point, the sky between them the SQM.
The result is offered; the site's SQM / Bortle setting changes only when the user says "use this".
"""
from __future__ import annotations

import calendar
import json
import logging
import math
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from acave_devices.errors import ConfigError, DeviceError

from . import astro, fits, stars
from .camera import Capture, _Aborted, _utc
from .files import merged_settings, write_atomic

log = logging.getLogger(__name__)

try:   # the star database ASTAP solves with (phase 3); acave_sqm reads its magnitudes
    from acave_guide import config as guide_config
except ImportError:   # pragma: no cover - phase 3 not installed
    guide_config = None

SUN_MAX_DEG = -18.0   # astronomical darkness
DARK_SLOT = re.compile(r"^(dark|black|blank|cap|opaque|shutter|closed?)$", re.I)   # a filter-wheel slot with no glass
CLOUD_DROP_MAG = 0.3  # starlight this much below the camera's clear-sky level: cloud, haze or dew
ZP_HISTORY = 30


def transparency(zp: float, history: list[float]) -> dict:
    """How much starlight got through, against this camera's clear nights (the zero point carries the sky's
    transparency: a passing cloud can drop it from 19.9 to 17.3 and make the sky read 18.3)."""
    if len(history) < 3:
        return {"state": "unknown", "drop_mag": None,
                "note": "no clear-sky reference for this camera and filter yet: it builds up with each measurement"}
    ref = float(np.percentile(history, 75))
    drop = ref - zp
    if drop > CLOUD_DROP_MAG:
        return {"state": "low", "drop_mag": round(drop, 2),
                "note": f"starlight {drop:.1f} mag below this camera's clear-sky level: cloud, haze or dew. "
                        "This sky reading is not trustworthy; measure again when it clears"}
    return {"state": "clear", "drop_mag": round(drop, 2), "note": ""}


@dataclass
class SqmSettings:
    exposure_s: float = 30.0
    binning: int = 1
    gain: int | None = None      # None: the camera's current gain
    offset: int | None = None
    min_alt_deg: float = 60.0    # the scope must point this high (the zenith reading is the standard)

    def check(self) -> None:
        if not 1 <= self.exposure_s <= 300 or self.binning not in (1, 2, 3, 4):
            raise ConfigError("exposure must be 1-300 s and binning 1-4")
        if not 30 <= self.min_alt_deg <= 90:
            raise ConfigError("the lowest altitude must be 30-90 deg")


@dataclass
class SqmRun:
    id: str = ""
    kind: str = ""   # measure | baseline
    state: str = "idle"   # idle | running | done | failed
    step: str = ""
    error: str = ""
    result: dict = field(default_factory=dict)
    started_utc: str = ""
    finished_utc: str = ""


def conditions(lat: float, lon: float, t, scope_alt: float | None) -> dict:
    """Sun and Moon altitude now, and what stands in the way of a true reading."""
    sra, sdec = astro.sun_radec(t)
    sun_alt = astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)[0]
    mo = astro.moon(t)
    moon_alt = astro.altaz(astro.hour_angle(t, lon, mo["ra"]), mo["dec"], lat)[0]
    moon_alt -= 0.95 * math.cos(math.radians(moon_alt))
    problems, warnings = [], []
    if sun_alt > SUN_MAX_DEG:
        problems.append(f"the Sun is {sun_alt:.1f} deg (needs {SUN_MAX_DEG:g} or lower: astronomical darkness)")
    if moon_alt > 0:
        warnings.append(f"the Moon is up ({moon_alt:.0f} deg, {mo['illumination'] * 100:.0f}% lit): "
                        "the sky reads brighter than on a moonless night")
    return {"sun_alt_deg": round(sun_alt, 1), "moon_alt_deg": round(moon_alt, 1),
            "moon_illumination": round(mo["illumination"], 2), "scope_alt_deg": None if scope_alt is None else round(scope_alt, 1),
            "problems": problems, "warnings": warnings}


class SqmService:
    def __init__(self, cfg, mount, camera, center, calib, quality, site, catalog_dir: str | None = None) -> None:
        self.cfg, self.mount, self.camera, self.center, self.calib, self.quality = cfg, mount, camera, center, calib, quality
        self.site = site   # () -> (lat, lon)
        self.file = cfg.state_dir / "sqm.json"
        self.settings = SqmSettings()
        self.baselines: dict[str, dict] = {}   # settings key -> {"level", "utc", "temp_c"}
        self.zps: dict[str, list[float]] = {}   # camera/filter/gain/binning -> zero points of clear readings
        self.last: dict = {}
        try:
            d = json.loads(self.file.read_text())
            s = d.get("settings") or {}
            self.settings = SqmSettings(**{k: v for k, v in s.items() if k in {f.name for f in fields(SqmSettings)}})
            self.baselines = dict(d.get("baselines") or {})
            self.last = dict(d.get("last") or {})
            self.zps = {k: [float(x) for x in v] for k, v in (d.get("zero_points") or {}).items()}
        except (OSError, ValueError, TypeError):
            pass
        self._catalog_dir = catalog_dir
        self.run = SqmRun()
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- state
    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps({"settings": asdict(self.settings), "baselines": self.baselines,
                                            "zero_points": self.zps, "last": self.last}, indent=2) + "\n")

    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(SqmSettings)}
        if unknown:
            raise ConfigError(f"unknown SQM setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(SqmSettings, self.settings, changes)
        new.check()
        self.settings = new
        self._save()
        return asdict(new)

    def _scope_alt(self) -> float | None:
        try:
            return (self.mount.status().get("position") or {}).get("alt_deg")
        except DeviceError:
            return None

    def status(self) -> dict:
        out = {"settings": asdict(self.settings), "run": asdict(self.run), "last": self.last,
               "baselines": len(self.baselines), "dark_slot": self.dark_slot()}
        try:
            lat, lon = self.site()
            out["conditions"] = conditions(lat, lon, astro.now(), self._scope_alt())
        except DeviceError as exc:
            out["conditions"] = {"problems": [str(exc)], "warnings": []}
        return out

    # ----------------------------------------------------------------- runs
    def _start(self, kind: str, fn) -> dict:
        with self._lock:
            if self.run.state == "running":
                raise DeviceError("a sky brightness measurement is already running")
            self.run = SqmRun(id=uuid.uuid4().hex[:8], kind=kind, state="running", started_utc=_utc())
            run = self.run
        threading.Thread(target=self._wrap, args=(run, fn), daemon=True, name=f"sqm-{kind}").start()
        return asdict(run)

    def _wrap(self, run: SqmRun, fn) -> None:
        try:
            fn(run)
            run.state = "done"
        except (DeviceError, ConfigError, ValueError, OSError) as exc:
            run.state, run.error = "failed", str(exc)
            log.warning("SQM %s failed: %s", run.kind, exc)
        except _Aborted:
            run.state, run.error = "failed", "stopped"
        except Exception as exc:  # noqa: BLE001 - reported on the page
            run.state, run.error = "failed", f"{type(exc).__name__}: {exc}"
            log.exception("SQM %s", run.kind)
        finally:
            run.finished_utc = _utc()

    def _wheel(self):
        w = getattr(self.center, "wheel", None) if self.center is not None else None
        try:
            st = w.status() if w is not None else {}
        except (DeviceError, ConfigError):
            return None, {}
        return (w, st) if st.get("device") and st.get("connected") else (None, {})

    def dark_slot(self) -> int | None:
        """The filter wheel's dark slot (named Dark, Black, Blank, Cap ...): a baseline without the cap."""
        _, st = self._wheel()
        return next((i + 1 for i, n in enumerate(st.get("names") or []) if DARK_SLOT.match(str(n).strip())), None)

    def _to_slot(self, slot: int | None) -> None:
        w, st = self._wheel()
        if w is None or slot is None or st.get("slot") == slot:
            return
        w.set_slot(slot)
        w.wait_for(slot)

    def _sky_filter(self) -> str:
        """A broadband filter for the sky frame (the same choice as solve frames: UV/IR, L, Clear, Raw ...)."""
        from .center import solve_slot
        w, st = self._wheel()
        if w is None:
            return ""
        slot = solve_slot(st.get("names") or [], "auto", st.get("slot"))
        if slot is None:
            raise ConfigError("no broadband filter (L, Clear, UV/IR, Raw ...) in the wheel for the sky frame")
        self._to_slot(slot)
        return st["names"][slot - 1]

    def _shoot(self, run: SqmRun, kind: str) -> tuple[Path, dict, np.ndarray]:
        s = self.settings
        self.camera.stop_live(wait=True)
        with self.camera.exclusive(timeout=10.0) as dev:
            self.camera.configure(dev, "light", s.gain, s.offset, s.binning)
            cap = Capture(f"sqm{run.id}", "exposing", "light", s.exposure_s, "none", "", _utc())
            self.camera.capture = cap
            run.step = f"taking a {s.exposure_s:g} s {'cap-on ' if kind == 'baseline' else ''}frame"
            self.camera.frame(dev, cap, 1, keep=True)
            cap.state, cap.finished_utc = "done", _utc()
        path = Path(cap.path)
        header, img = fits.read_image(path)
        return path, header, img

    @staticmethod
    def _hv(header: dict, key: str):
        v = header.get(key)
        return v[0] if isinstance(v, tuple) else v

    def _key(self, header: dict) -> str:
        h = lambda k: self._hv(header, k)   # noqa: E731
        return f"g{h('GAIN')}-o{h('OFFSET')}-b{h('XBINNING') or 1}-t{float(h('EXPTIME') or 0):g}"

    def baseline(self, confirm_cap: bool = False) -> dict:
        """A dark frame with the measurement's settings: the camera's own level (bias + dark current). Through
        the wheel's dark slot when it has one, else with the cap on (the user confirms)."""
        slot = self.dark_slot()
        if slot is None and not confirm_cap:
            raise ConfigError("put the cap on the telescope (or close the camera) and confirm")

        def go(run: SqmRun) -> None:
            _, st = self._wheel()
            back = st.get("slot")
            try:
                if slot is not None:
                    run.step = "turning the filter wheel to its dark slot"
                    self._to_slot(slot)
                self._take_baseline(run)
            finally:
                if slot is not None:
                    self._to_slot(back)
        return self._start("baseline", go)

    BASELINE_MAX_AGE_S = 12 * 3600
    BASELINE_MAX_DT_C = 3.0

    def _baseline_fresh(self, b: dict, header: dict) -> bool:
        """A kept baseline still describes the camera: taken in the last 12 h, within 3 C of this frame."""
        try:
            age = time.time() - calendar.timegm(time.strptime(str(b.get("utc") or ""), "%Y-%m-%dT%H:%M:%SZ"))
        except ValueError:
            return False
        t0, t1 = b.get("temp_c"), self._hv(header, "CCD-TEMP")
        warm = isinstance(t0, (int, float)) and isinstance(t1, (int, float)) and abs(float(t0) - float(t1)) > self.BASELINE_MAX_DT_C
        return age <= self.BASELINE_MAX_AGE_S and not warm

    def _take_baseline(self, run: SqmRun) -> dict:
            path, header, img = self._shoot(run, "baseline")
            try:
                a = img.astype(np.float32)
                level = float(np.median(a))
                bright = float(np.percentile(a, 99.9))
                if bright - level > 0.25 * max(level, 1.0) and float(np.median(a[: a.shape[0] // 2])) > level * 1.5:
                    raise ValueError("this frame has light in it: is the cap on?")
                key = self._key(header)
                self.baselines[key] = {"level": round(level, 3), "utc": _utc(),
                                       "temp_c": self._hv(header, "CCD-TEMP"), "bayer": self._hv(header, "BAYERPAT") or ""}
                self._save()
                run.result = {"key": key, "level": round(level, 2)}
                run.step = f"camera baseline {level:.1f} ADU kept ({key})" + (
                    "" if self.dark_slot() is not None else "; take the cap off to measure")
                return self.baselines[key]
            finally:
                path.unlink(missing_ok=True)

    def catalog(self):
        from acave_sqm import AstapCatalog
        d = self._catalog_dir
        if d is None and guide_config is not None:
            d = str(guide_config.load().solver.database_dir)
        if not d:
            raise ConfigError("no ASTAP star database configured (phase 3)")
        return AstapCatalog(d)

    def measure(self, force: bool = False) -> dict:
        """One frame where the telescope points; nothing moves."""
        lat, lon = self.site()
        cond = conditions(lat, lon, astro.now(), self._scope_alt())
        if cond["problems"] and not force:
            raise ConfigError("; ".join(cond["problems"]))
        alt = cond["scope_alt_deg"]
        if alt is not None and alt < self.settings.min_alt_deg:
            raise ConfigError(f"the telescope points {alt:.0f} deg up: point it within "
                              f"{90 - self.settings.min_alt_deg:g} deg of the zenith first (the standard reading)")

        def go(run: SqmRun) -> None:
            _, st = self._wheel()
            back = st.get("slot")
            try:
                self._measure(run, cond)
            finally:
                self._to_slot(back)   # the filter that was in before
        return self._start("measure", go)

    def measure_now(self, timeout_s: float = 900.0, poll_s: float = 1.0) -> dict:
        """For the plan runner, between targets: one reading where the telescope points, waited for. The
        reading's result, or raises with why it was not taken."""
        rid = self.measure()["id"]
        t0 = time.monotonic()
        while self.run.id == rid and self.run.state == "running":
            if time.monotonic() - t0 > timeout_s:
                raise DeviceError(f"the sky reading did not finish within {timeout_s / 60:.0f} min")
            time.sleep(poll_s)
        if self.run.id != rid or self.run.state != "done":
            raise DeviceError(self.run.error or "the sky reading did not finish")
        return dict(self.run.result)

    def _solve(self, run: SqmRun, path: Path, header: dict, img: np.ndarray, hint: tuple) -> dict:
        """Plate solve the reading's frame; one retry on a 2x2-binned copy (a 180 s
        frame near the zenith can leave ASTAP unfinished within 120 s, and the reading fails). The binned copy has a quarter
        of the pixels and solves faster; its solution is turned back to the full frame's scale."""
        radius = 10.0 if hint[0] is not None else 180.0
        try:
            return self.center.solver(path, hint[0], hint[1], radius)
        except DeviceError as first:
            if getattr(img, "ndim", 0) != 2:
                raise
            log.info("SQM solve failed (%s): retrying on a 2x2-binned copy", first)
            run.step = "plate solving again (binned 2x2)"
            h, w = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
            small = img[:h, :w].astype(np.float64).reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
            tmp = path.with_name(path.stem + "-bin2.fits")
            # the field size ASTAP reads from the header: the pixels twice the size, the focal length the same
            extra: dict[str, tuple[object, str]] = {}
            for k, f in (("XPIXSZ", 2.0), ("YPIXSZ", 2.0), ("CDELT1", 2.0), ("CDELT2", 2.0), ("PIXSCALE", 2.0),
                         ("FOCALLEN", 1.0)):
                v = self._hv(header, k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    extra[k] = (float(v) * f, "")
            try:
                fits.write_image(tmp, np.clip(small, 0, 65535).astype(np.uint16), extra)
                try:
                    sol = dict(self.center.solver(tmp, hint[0], hint[1], radius))
                except DeviceError as second:
                    raise DeviceError(f"{first}; binned 2x2 also: {second}") from second
            finally:
                tmp.unlink(missing_ok=True)
            # the same field: the centre and the angle hold, each pixel is twice the size in the binned copy
            sol["scale_arcsec_px"] = float(sol["scale_arcsec_px"]) / 2.0
            if sol.get("cd"):
                sol["cd"] = [float(v) / 2.0 for v in sol["cd"]]
            sol["solved_binned"] = 2
            return sol

    def _measure(self, run: SqmRun, cond: dict) -> None:
            from acave_sqm import measure_frame
            filt = self._sky_filter()
            path, header, img = self._shoot(run, "measure")
            try:
                run.step = "plate solving"
                pos = {}
                try:
                    pos = self.mount.status().get("position") or {}
                except DeviceError:
                    pass
                hint = (pos["ra_hours"] * 15.0, pos["dec_deg"]) if "ra_hours" in pos else (None, None)
                sol = self._solve(run, path, header, img, hint)
                run.step = "taking off the camera's own signal"
                cimg, info = self.calib.apply(img, header)
                # a dark of another length (the sky can then read at or below zero), scaled with a
                # bias, misjudged the camera's own signal. The sky reading takes off only an exact-length dark; else a
                # fresh baseline of the same settings through the dark slot.
                if any("dark scaled" in n for n in info.get("notes") or []):
                    cimg = img
                    info = {"used": [], "notes": [f"no dark master of {float(self._hv(header, 'EXPTIME') or 0):g} s: "
                                                  "a baseline of the same settings is used instead of a scaled dark"]}
                pedestal, source = 0.0, ", ".join(info.get("used") or [])
                if not info.get("used") or not any(k in source.lower() for k in ("dark", "bias")):
                    b = self.baselines.get(self._key(header))
                    slot = self.dark_slot()
                    if b and slot is not None and not self._baseline_fresh(b, header):
                        b = None   # an old or warmer baseline: a new one now, the camera's level drifts
                    if not b and slot is not None:   # take one now through the wheel's dark slot
                        run.step = "turning the filter wheel to its dark slot for the camera baseline"
                        self._to_slot(slot)
                        b = self._take_baseline(run)
                        run.step = "measuring"
                    if not b:
                        raise ConfigError("no dark or bias master and no cap-on baseline for these settings "
                                          f"({self._key(header)}): put the cap on and take the baseline first")
                    pedestal, source = float(b["level"]), f"camera baseline of {b['utc']}"
                run.step = "measuring the stars and the sky"
                res = measure_frame(cimg, float(self._hv(header, "EXPTIME") or self.settings.exposure_s), sol,
                                    self.catalog(), bayer=self._hv(header, "BAYERPAT"), pedestal=pedestal,
                                    detect=lambda a, full: stars.detect(a, full, max_stars=400, min_snr=10))
                zkey = "|".join(str(self._hv(header, k) or "") for k in ("INSTRUME", "FILTER", "GAIN", "XBINNING"))
                tr = transparency(res["zp"], self.zps.get(zkey, []))
                if tr["state"] != "low":
                    self.zps[zkey] = (self.zps.get(zkey, []) + [res["zp"]])[-ZP_HISTORY:]
                res.update({"filter": filt or self._hv(header, "FILTER") or "", "transparency": tr, "utc": _utc(), "camera_signal": source, "solve": {k: sol.get(k) for k in ("ra_deg", "dec_deg", "scale_arcsec_px")},
                            "conditions": cond, "exposure_s": float(self._hv(header, "EXPTIME") or 0),
                            "notes": res["notes"] + info.get("notes", []) + cond["warnings"]
                            + ([tr["note"]] if tr["note"] else [])})
                self.last = res
                self._save()
                run.result = res
                run.step = f"SQM {res['sqm']:.2f} ± {res['error']:.2f} (Bortle {res['bortle']}), {res['stars']} stars"
            finally:
                path.unlink(missing_ok=True)

    def use_last(self) -> dict:
        if not self.last.get("sqm"):
            raise ConfigError("no measurement yet")
        r = self.last
        if (r.get("transparency") or {}).get("state") == "low":
            raise ConfigError("that reading was taken through cloud or haze (the stars were dimmed): measure again")
        note = (f"measured {r['utc'][:16].replace('T', ' ')} UTC: {r['sqm']:.2f} ± {r['error']:.2f}, "
                f"{r['stars']} stars, scope at {r['conditions'].get('scope_alt_deg')} deg")
        return self.quality.set(float(r["sqm"]), None, note, source="measured")
