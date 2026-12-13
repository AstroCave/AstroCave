"""Calibration masters (bias, dark, flat) and applying them to frames before live stacking.

AstroCave's own design from standard practice. All arithmetic is 32-bit float, so nothing clips or wraps:

* **Masters** are built from Autorun frames already on disk (Autorun/Dark, /Flat, /Bias), grouped by
  what must match (camera, size, binning, gain, offset, Bayer pattern; exposure for darks; filter for
  flats). Two passes over the files, streamed so a 20-frame master needs ~4 frames of memory on the Pi:
  pass 1 gives each pixel's mean and spread, pass 2 averages again leaving out values more than 3 sigma
  from that pixel's mean (a cosmic ray, a passing car's lights). Saved as 32-bit float FITS under
  Masters/ with a JSON description next to it; written to a temporary file, then renamed.
* **Flats**: each flat has the bias (or a matching flat-dark) taken off, is scaled to its own median
  (sky flats change brightness while you take them), then combined and normalised to median 1. Pixels
  below 0.2 (a dust shadow that dark is beyond repair, or a dead corner) are marked bad, never divided by.
* **Hot pixels** come from the master dark: far above its median (robust spread).
* **Applying** (``Calibration.apply``): every master is checked against the frame first; an incompatible
  one is skipped with a note, never half-applied. Then light - dark (or light - bias - dark current scaled
  by exposure, when a bias exists and the dark's exposure differs), divided by the flat, and bad pixels
  replaced by the median of their same-colour neighbours (taken from an untouched copy, edges included,
  so neighbouring bad pixels never feed each other).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError

from . import fits, squeeze

log = logging.getLogger(__name__)

KINDS = ("bias", "dark", "flat")
MAX_FILES = 200
FLAT_MIN = 0.2  # flat pixels below this (after normalising) are bad
HOT_SIGMA = 8.0
CLIP_SIGMA = 3.0


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(v: object) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def describe(h: dict) -> dict:
    """The parts of a FITS header that decide whether frames can be calibrated together."""
    bayer = h.get("BAYERPAT")
    return {"camera": str(h.get("INSTRUME") or ""), "width": int(h.get("NAXIS1") or 0),
            "height": int(h.get("NAXIS2") or 0), "binning": int(h.get("XBINNING") or 1),
            "gain": _num(h.get("GAIN")), "offset": _num(h.get("OFFSET")),
            "bayer": str(bayer).upper() if isinstance(bayer, str) and bayer.strip() else "",
            "exposure_s": _num(h.get("EXPTIME")) or 0.0, "temp_c": _num(h.get("CCD-TEMP")),
            "filter": str(h.get("FILTER") or "").strip()}


SENSOR_KEYS = ("camera", "width", "height", "binning", "gain", "offset", "bayer")
# A master this many pixels wider or taller than the frame still fits: its top-left part is used. The ASI2600MC's
# lights are 6240 wide and its darks and bias 6248 (the lights' hot pixels match the darks' first 6240 columns
# exactly: the camera drops the last 8 on the right).
EDGE_TRIM_PX = 16


def mismatch(master: dict, frame: dict, kind: str) -> str:
    """Why ``master`` cannot calibrate ``frame`` ('' = it can)."""
    for k in SENSOR_KEYS:
        if k in ("gain", "offset") and kind == "flat":
            continue  # a flat is normalised: gain and offset do not matter once the bias is off
        if k in ("width", "height") and isinstance(master.get(k), int) and isinstance(frame.get(k), int) \
                and 0 <= master[k] - frame[k] <= EDGE_TRIM_PX:
            continue  # a slightly larger master: its top-left part is used
        if master.get(k) != frame.get(k):
            return f"{k} {master.get(k)} vs {frame.get(k)}"
    if kind == "flat" and filter_id(master.get("filter", "")) != filter_id(frame.get("filter", "")):
        return f"filter {master.get('filter') or 'none'} vs {frame.get('filter') or 'none'}"
    return ""


def filter_id(name: str) -> str:
    """A filter's name for matching: case and punctuation do not count. A slot renamed "UV/IR" ->
    "UV-IR" (the "/" breaks the master's file name) leaves older lights saying "UV/IR", and they must get the new
    master flat. UV/IR, UV-IR, UVIR and uv ir are one filter."""
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def group_key(d: dict, kind: str) -> str:
    parts = [d.get(k) for k in SENSOR_KEYS]
    if kind == "dark":
        parts.append(round(float(d.get("exposure_s") or 0), 3))
    if kind == "flat":
        parts.append(filter_id(d.get("filter", "")))
    return json.dumps(parts)


def group_label(d: dict, kind: str) -> str:
    bits = [f"{d['width']}x{d['height']}", f"bin{d['binning']}"]
    if d.get("gain") is not None:
        bits.append(f"gain {d['gain']:g}")
    if d.get("offset") is not None:
        bits.append(f"offset {d['offset']:g}")
    if kind == "dark":
        bits.insert(0, f"{d['exposure_s']:g} s")
    if kind == "flat":
        bits.insert(0, d.get("filter") or "no filter")
    return ", ".join(bits)


STRIP_BYTES = 48 * 1024 * 1024  # memory for one strip of rows from all frames


def open_image(path: Path) -> np.ndarray:
    """The image of a FITS file as a read-only memory map (rows read only when used), BZERO applied."""
    cards, hlen = fits.read_header(path)
    h = {c[:8].strip(): fits.parse_value(c) for c in cards if c[8:10] == "= "}
    if h.get("NAXIS") != 2:
        raise ConfigError(f"{path.name}: not a 2-D image")
    dtype = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4"}.get(h.get("BITPIX"))  # type: ignore[arg-type]
    if dtype is None:
        raise ConfigError(f"{path.name}: unsupported BITPIX {h.get('BITPIX')}")
    shape = (int(h["NAXIS2"]), int(h["NAXIS1"]))  # type: ignore[arg-type]
    need = hlen + shape[0] * shape[1] * np.dtype(dtype).itemsize
    if path.stat().st_size < need:
        raise ConfigError(f"{path.name} is cut short")
    m = np.memmap(path, dtype=dtype, mode="r", offset=hlen, shape=shape)
    bzero = float(h.get("BZERO", 0) or 0)  # type: ignore[arg-type]
    bscale = float(h.get("BSCALE", 1) or 1)  # type: ignore[arg-type]
    return _Scaled(m, bscale, bzero) if (bzero, bscale) != (0.0, 1.0) else m


class _Scaled:
    """Applies BSCALE/BZERO to whatever rows are sliced out of a memory map."""

    def __init__(self, m: np.ndarray, scale: float, zero: float) -> None:
        self.m, self.scale, self.zero, self.shape = m, scale, zero, m.shape

    def __getitem__(self, idx: object) -> np.ndarray:
        return np.asarray(self.m[idx], np.float32) * self.scale + self.zero


def clipped_mean(stack: np.ndarray) -> np.ndarray:
    """Per-pixel mean of (N, ...) values leaving out those more than CLIP_SIGMA robust sigmas from the median.

    Centre and spread come from the median and MAD, not the mean and standard deviation: one outlier
    in a small set inflates the standard deviation so much that it can never stand 3 sigma out."""
    if len(stack) < 3:
        return stack.mean(axis=0)
    med = np.median(stack, axis=0)
    mad = np.median(np.abs(stack - med), axis=0) * 1.4826
    sig = np.maximum(mad, 0.5 + 1e-4 * np.abs(med))  # never clip on quantisation steps
    keep = np.abs(stack - med) <= CLIP_SIGMA * sig
    n = keep.sum(axis=0)
    return np.where(n > 0, (stack * keep).sum(axis=0) / np.maximum(n, 1), med).astype(np.float32)


def same_colour_offsets(bayer: str) -> int:
    """Distance to the nearest pixel of the same colour: 2 on a colour sensor, 1 on a mono one."""
    return 2 if bayer else 1


def repair(img: np.ndarray, bad: np.ndarray, step: int) -> np.ndarray:
    """Replace ``bad`` pixels by the median of the 4 same-colour neighbours (from an untouched copy)."""
    ys, xs = np.nonzero(bad)
    if not len(ys):
        return img
    h, w = img.shape
    src = img.copy()
    nb = []
    for dy, dx in ((-step, 0), (step, 0), (0, -step), (0, step)):
        y, x = ys + dy, xs + dx
        y = np.where(y < 0, ys + step, np.where(y >= h, ys - step, y))  # mirror at the edges
        x = np.where(x < 0, xs + step, np.where(x >= w, xs - step, x))
        v = src[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)].astype(np.float32)
        v[bad[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]] = np.nan  # a bad neighbour does not vote
        nb.append(v)
    med = np.nanmedian(np.stack(nb), axis=0)
    fallback = np.median(src[~bad]) if (~bad).any() else 0.0
    img[ys, xs] = np.where(np.isfinite(med), med, fallback)
    return img


@dataclass
class Job:
    state: str = "idle"  # idle | running | done | failed
    kind: str = ""
    step: str = ""
    error: str = ""
    master: str = ""


@dataclass
class Master:
    name: str
    kind: str
    frames: int
    info: dict
    created_utc: str = ""
    source: str = ""
    bad_pixels: int = 0
    notes: list = field(default_factory=list)


class Calibration:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.dir = self.data_dir / "Masters"
        self.job = Job()
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, np.ndarray]] = {}  # name -> (mtime, image)

    # ------------------------------------------------------------ catalogue
    def masters(self) -> list[Master]:
        out = []
        for meta in sorted(self.dir.glob("*.json")) if self.dir.exists() else []:
            try:
                d = json.loads(meta.read_text())
                if (self.dir / d["name"]).exists():
                    out.append(Master(**d))
            except (OSError, ValueError, TypeError, KeyError):
                log.warning("unreadable master description %s", meta)
        return out

    def sources(self) -> list[dict]:
        """Autorun bias/dark/flat frames on disk, grouped into sets that can make one master."""
        groups: dict[tuple, dict] = {}
        for kind in KINDS:
            folder = self.data_dir / "Autorun" / kind.capitalize()
            files = squeeze.originals(folder, "*.fit")   # frames kept compressed count too
            for p in files[-2000:]:
                try:
                    d = describe(fits.header(p))
                except (OSError, ValueError):
                    continue
                key = (kind, group_key(d, kind))
                g = groups.setdefault(key, {"kind": kind, "key": key[1], "label": group_label(d, kind),
                                            "frames": 0, "temp_c": [], "newest": ""})
                g["frames"] += 1
                if d["temp_c"] is not None:
                    g["temp_c"].append(d["temp_c"])
                g["newest"] = max(g["newest"], datetime.fromtimestamp(squeeze.stat(p).st_mtime, timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"))
        out = []
        for g in groups.values():
            t = g.pop("temp_c")
            g["temp_c"] = round(float(np.median(t)), 1) if t else None
            out.append(g)
        return sorted(out, key=lambda g: (KINDS.index(g["kind"]), g["label"]))

    def _files(self, kind: str, key: str) -> list[Path]:
        folder = self.data_dir / "Autorun" / kind.capitalize()
        out = []
        for p in squeeze.originals(folder, "*.fit"):
            try:
                if group_key(describe(fits.header(p)), kind) == key:
                    out.append(p)
            except (OSError, ValueError):
                continue
        return out[-MAX_FILES:]

    def delete(self, name: str) -> None:
        if "/" in name or "\\" in name or not name.endswith(".fit"):
            raise ConfigError("not a master file name")
        for p in (self.dir / name, (self.dir / name).with_suffix(".json")):
            p.unlink(missing_ok=True)
        self._cache.pop(name, None)

    # ---------------------------------------------------------------- build
    def build(self, kind: str, key: str, wait: bool = False) -> dict:
        if kind not in KINDS:
            raise ConfigError(f"kind must be one of {', '.join(KINDS)}")
        with self._lock:
            if self.job.state == "running":
                raise ConfigError("a master is already being built")
            files = self._files(kind, key)
            if len(files) < 3:
                raise ConfigError(f"need at least 3 {kind} frames of one kind (found {len(files)})")
            self.job = Job(state="running", kind=kind, step=f"reading {len(files)} frames")
        t = threading.Thread(target=self._build, args=(kind, files), name="calib-build", daemon=True)
        t.start()
        if wait:
            t.join()
        return asdict(self.job)

    def _read(self, p: Path) -> np.ndarray:
        return fits.read_image(p)[1].astype(np.float32)

    def _build(self, kind: str, files: list[Path]) -> None:
        try:
            first = describe(fits.header(files[0]))
            notes: list[str] = []
            sub = None
            if kind == "flat":  # take the bias (or a flat-dark of the flats' exposure) off each flat
                sub, why = self._pedestal_for(first)
                notes.append(why)
            maps = [open_image(p) for p in files]
            for p, m in zip(files, maps):
                if m.shape != maps[0].shape:
                    raise ConfigError(f"{p.name} has a different size")
            h, w = maps[0].shape
            scale = np.ones(len(files), np.float32)
            if kind == "flat":  # each flat to median 1 (sky flats change brightness while you take them)
                for i, m in enumerate(maps):
                    self.job.step = f"measuring flat {i + 1}/{len(files)}"
                    a = np.asarray(m[::4, ::4], np.float32) - (sub[::4, ::4] if sub is not None else 0)
                    scale[i] = 1.0 / max(float(np.median(a)), 1e-6)
            out = np.empty((h, w), np.float32)
            rows = max(8, int(STRIP_BYTES / (4 * w * len(files))))
            for y0 in range(0, h, rows):
                self.job.step = f"combining rows {y0}-{min(h, y0 + rows)} of {h}"
                strip = np.stack([np.asarray(m[y0:y0 + rows], np.float32) for m in maps])
                if sub is not None:
                    strip -= sub[y0:y0 + rows]
                strip *= scale[:, None, None]
                out[y0:y0 + rows] = clipped_mean(strip)
            del maps
            bad = 0
            if kind == "flat":
                out /= max(float(np.median(out[::2, ::2])), 1e-6)
                bad = int((~np.isfinite(out) | (out < FLAT_MIN)).sum())
                if bad:
                    notes.append(f"{bad} flat pixels below {FLAT_MIN} are treated as bad")
            if kind == "dark":
                bad = int(self.hot_pixels(out).sum())
                notes.append(f"{bad} hot pixels")
                if bad > 0.01 * out.size:
                    notes.append(f"⚠ {100 * bad / out.size:.1f}% of pixels are bright: was the scope covered? "
                                 "(light in a dark shows up as stars or a glow)")
            self._save(kind, out, first, files, bad, [n for n in notes if n])
        except Exception as exc:  # noqa: BLE001 - reported on the page; the old masters stay
            log.exception("building a %s master failed", kind)
            self.job.state, self.job.error = "failed", str(exc)

    def _pedestal_for(self, flat: dict) -> tuple[np.ndarray | None, str]:
        """A bias master, else a dark master with the flats' exposure, to take off the flats."""
        cands = [m for m in self.masters() if m.kind in ("bias", "dark") and not mismatch(m.info, flat, m.kind)]
        bias = [m for m in cands if m.kind == "bias"]
        fdark = [m for m in cands if m.kind == "dark"
                 and abs(m.info["exposure_s"] - flat["exposure_s"]) <= 0.02 * max(flat["exposure_s"], 0.01)]
        for m, label in ((bias[-1:], "bias"), (fdark[-1:], "flat-dark")):
            if m:
                return self._image(m[0].name), f"{label} {m[0].name} taken off each flat"
        return None, "no bias or flat-dark master: flats used as they are (vignetting slightly under-corrected)"

    @staticmethod
    def hot_pixels(dark: np.ndarray) -> np.ndarray:
        """Pixels far above the dark's level, judged per Bayer position (each of the 2x2 cell's four places). The
        ASI2600MC's darks read ~192 at the blue place and ~102 at the others; one level for all marked the whole blue
        channel hot (6.5 million "bad" pixels, repaired away, and a frame that no longer aligned)."""
        out = np.zeros(dark.shape, bool)
        for y in (0, 1):
            for x in (0, 1):
                plane = dark[y::2, x::2]
                s = plane.ravel()[::97]   # a prime stride: a regular pattern (a star field, rows) cannot alias it
                med = float(np.median(s))
                sig = float(np.median(np.abs(s - med))) * 1.4826 or 1.0
                out[y::2, x::2] = plane > med + max(HOT_SIGMA * sig, 50.0)
        return out

    def _save(self, kind: str, img: np.ndarray, info: dict, files: list[Path], bad: int, notes: list) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        when = datetime.now()
        # a filter named "UV/IR" would put a "/" in the file name, so the master would be written into a folder
        # that does not exist and the build would fail. Keep only safe characters (as camera.safe_name).
        label = re.sub(r"[^A-Za-z0-9_\-+.()]", "", group_label(info, kind).replace(", ", "_").replace(" ", ""))
        name = f"Master{kind.capitalize()}_{label}_{len(files)}x_{when.strftime('%Y%m%d-%H%M%S')}.fit"
        dst = self.dir / name
        tmp = dst.with_suffix(".tmp")
        fits.write_float(tmp, img, {"IMAGETYP": (f"Master {kind.capitalize()}", ""), "NCOMBINE": (len(files), ""),
                                    "EXPTIME": (float(info["exposure_s"]), ""), "XBINNING": (info["binning"], ""),
                                    "CREATOR": ("AstroCave", "")})
        os.replace(tmp, dst)
        m = Master(name=name, kind=kind, frames=len(files), info=info, created_utc=_utc(),
                   source=str(files[0].parent.relative_to(self.data_dir)), bad_pixels=bad, notes=notes)
        meta = dst.with_suffix(".json")
        tmpj = meta.with_suffix(".tmpj")
        tmpj.write_text(json.dumps(asdict(m), indent=2) + "\n")
        os.replace(tmpj, meta)
        self.job.state, self.job.step, self.job.master = "done", f"saved {name}", name
        log.info("calibration master saved: %s (%d frames)", name, len(files))

    # ---------------------------------------------------------------- apply
    def _image(self, name: str) -> np.ndarray:
        p = self.dir / name
        mt = p.stat().st_mtime
        hit = self._cache.get(name)
        if hit and hit[0] == mt:
            return hit[1]
        img = fits.read_image(p)[1].astype(np.float32)
        if len(self._cache) >= 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[name] = (mt, img)
        return img

    def choose(self, frame: dict, use: dict | None = None) -> tuple[dict[str, Master], list[str]]:
        """The newest compatible master of each kind for this frame, and notes on what was not used."""
        use = use or {}
        chosen: dict[str, Master] = {}
        notes: list[str] = []
        ms = self.masters()
        for kind in KINDS:
            if use.get(kind) is False:
                continue
            of_kind = [m for m in ms if m.kind == kind]
            ok = [m for m in of_kind if not mismatch(m.info, frame, kind)]
            if kind == "dark":
                exact = [m for m in ok if abs(m.info["exposure_s"] - frame["exposure_s"])
                         <= 0.02 * max(frame["exposure_s"], 0.01)]
                ok = exact or ok  # another exposure only works scaled, with a bias
            if ok:
                chosen[kind] = sorted(ok, key=lambda m: m.created_utc)[-1]
            elif of_kind:
                notes.append(f"no {kind} master fits ({mismatch(of_kind[-1].info, frame, kind)})")
        d = chosen.get("dark")
        if d and abs(d.info["exposure_s"] - frame["exposure_s"]) > 0.02 * max(frame["exposure_s"], 0.01):
            if "bias" not in chosen or d.info["exposure_s"] <= 0:
                notes.append(f"dark is {d.info['exposure_s']:g} s, frame {frame['exposure_s']:g} s, no bias to "
                             "scale it: dark not used")
                del chosen["dark"]
        if d and "dark" in chosen and d.info.get("temp_c") is not None and frame.get("temp_c") is not None \
                and abs(d.info["temp_c"] - frame["temp_c"]) > 3:
            notes.append(f"dark taken at {d.info['temp_c']:g} C, frame at {frame['temp_c']:g} C")
        return chosen, notes

    def apply(self, raw: np.ndarray, header: dict, use: dict | None = None) -> tuple[np.ndarray, dict]:
        """Calibrated float32 frame (the input itself when nothing applies) and what was done; the input array is
        not changed."""
        frame = describe(header)
        chosen, notes = self.choose(frame, use)
        if not chosen:   # nothing to do: the frame as it is (no full-size float copy)
            return raw, {"used": [], "notes": notes, "id": ""}
        img = raw.astype(np.float32)
        bias = self._image(chosen["bias"].name) if "bias" in chosen else None
        dark = self._image(chosen["dark"].name) if "dark" in chosen else None
        flat = self._image(chosen["flat"].name) if "flat" in chosen else None
        def fit(m, a):
            if a is None or a.shape == img.shape:
                return a
            dh, dw = a.shape[0] - img.shape[0], a.shape[1] - img.shape[1]
            if 0 <= dh <= EDGE_TRIM_PX and 0 <= dw <= EDGE_TRIM_PX:
                notes.append(f"{m.name} is {a.shape[1]}x{a.shape[0]}: its top-left {img.shape[1]}x{img.shape[0]} used")
                return a[:img.shape[0], :img.shape[1]]
            raise ConfigError(f"{m.name} is {a.shape[1]}x{a.shape[0]}, the frame {img.shape[1]}x{img.shape[0]}")
        # checked (and trimmed) before anything is changed
        bias, dark, flat = fit(chosen.get("bias"), bias), fit(chosen.get("dark"), dark), fit(chosen.get("flat"), flat)
        bad = np.zeros(img.shape, bool)
        if dark is not None:
            dm = chosen["dark"]
            if abs(dm.info["exposure_s"] - frame["exposure_s"]) <= 0.02 * max(frame["exposure_s"], 0.01):
                img -= dark
            else:  # scale the dark current (dark - bias) to this exposure
                img -= bias + (dark - bias) * (frame["exposure_s"] / dm.info["exposure_s"])
                notes.append(f"dark scaled {dm.info['exposure_s']:g} s -> {frame['exposure_s']:g} s")
            bad |= self.hot_pixels(dark)
        elif bias is not None:
            img -= bias
        if flat is not None:
            fbad = ~np.isfinite(flat) | (flat < FLAT_MIN)
            img /= np.where(fbad, 1.0, flat)
            bad |= fbad
        if bad.any():
            img = repair(img, bad, same_colour_offsets(frame["bayer"]))
        used = [chosen[k].name for k in KINDS if k in chosen]
        return img, {"used": used, "notes": notes, "bad_pixels": int(bad.sum()), "id": "|".join(used)}

    def status(self) -> dict:
        return {"masters": [asdict(m) for m in self.masters()], "job": asdict(self.job)}

    # ------------------------------------------------------------ what is missing ------------
    def lights_setups(self, days: float = 30.0, per_folder: int = 4, now: float | None = None) -> list[dict]:
        """The setups of the lights taken in the last ``days`` (each Autorun/Light folder's newest few frames)."""
        import time as _t   # noqa: PLC0415
        cut = (now if now is not None else _t.time()) - days * 86400
        root = self.data_dir / "Autorun" / "Light"
        seen: dict[str, dict] = {}
        folders = [d for d in root.rglob("*") if d.is_dir()] + [root] if root.exists() else []
        for d in folders:
            files = [p for p in d.glob("*.fit*") if p.is_file()]
            files = sorted((p for p in files if p.stat().st_mtime >= cut), key=lambda p: p.stat().st_mtime)[-per_folder:]
            for p in files:
                try:
                    desc = describe(fits.header(p))
                except (OSError, ValueError):
                    continue
                k = json.dumps([desc.get(x) for x in SENSOR_KEYS] + [round(float(desc["exposure_s"] or 0), 3),
                                desc.get("filter", "")])
                e = seen.setdefault(k, {**desc, "folders": set(), "temps": []})
                e["folders"].add(d.name)
                if desc.get("temp_c") is not None:
                    e["temps"].append(desc["temp_c"])
        out = []
        for e in seen.values():
            t = e.pop("temps")
            e["temp_c"] = round(float(np.median(t)), 1) if t else None
            e["folders"] = sorted(e["folders"])[:6]
            out.append(e)
        return out

    def needs(self, days: float = 30.0, temp_tol_c: float = 3.0) -> dict:
        """For the lights of the last ``days``: which bias, dark and flat masters they have, and which are missing
        (and whether frames on disk could already make them). Darks match the exposure and the temperature (within
        ``temp_tol_c``), or another exposure with a bias (dark current scaled)."""
        masters = self.masters()
        raw = {(g["kind"], g["key"]): g for g in self.sources()}
        rows, missing = [], []
        for d in self.lights_setups(days):
            def found(kind: str) -> Master | None:
                return next((m for m in masters if m.kind == kind and not mismatch(m.info, d, kind)), None)
            bias = found("bias")

            def temp_ok(m: Master) -> bool:
                mt, ft = m.info.get("temp_c"), d.get("temp_c")
                return mt is None or ft is None or abs(mt - ft) <= temp_tol_c
            darks = [m for m in masters if m.kind == "dark" and not mismatch(m.info, d, "dark") and temp_ok(m)]
            same_exp = [m for m in darks if abs(float(m.info.get("exposure_s") or 0) - float(d["exposure_s"] or 0)) < 0.01]
            if same_exp:
                dark_how = same_exp[-1].name
            elif darks and bias:
                dark_how = f"scaled from {darks[-1].name} with the bias"
            else:
                dark_how = ""
            flat = found("flat")
            label = (f"{d['camera']} {d['exposure_s']:g} s, gain {d['gain']}, offset {d['offset']}, bin{d['binning']}, "
                     f"{d.get('filter') or 'no filter'}" + (f", {d['temp_c']:g} °C" if d.get("temp_c") is not None else ""))
            row = {"setup": label, "folders": d["folders"], "temp_c": d.get("temp_c"), "exposure_s": d["exposure_s"],
                   "gain": d["gain"], "offset": d["offset"], "binning": d["binning"], "filter": d.get("filter", ""),
                   "bias": bias.name if bias else "", "dark": dark_how, "flat": flat.name if flat else "",
                   "flat_made": flat.created_utc if flat else ""}
            for kind, have in (("bias", row["bias"]), ("dark", row["dark"]), ("flat", row["flat"])):
                if have:
                    continue
                on_disk = raw.get((kind, group_key(d, kind)))
                missing.append({"kind": kind, "for": label, "exposure_s": d["exposure_s"], "gain": d["gain"],
                                "offset": d["offset"], "binning": d["binning"], "filter": d.get("filter", ""),
                                "temp_c": d.get("temp_c"),
                                "on_disk": on_disk["frames"] if on_disk else 0, "key": group_key(d, kind)})
            rows.append(row)
        uniq, seen_k = [], set()
        for m in missing:   # one line per master to make (several setups can share a bias or a flat)
            k = (m["kind"], m["key"])
            if k not in seen_k:
                seen_k.add(k)
                uniq.append(m)
        return {"days": days, "setups": rows, "missing": uniq}
