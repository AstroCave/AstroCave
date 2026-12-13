"""Master darks for the search: built once from the Autorun darks, cached, subtracted from every light.

Why: to take out the noise without losing a faint object. Random noise cannot be taken away,
only averaged down; what repeats can: a dark holds the bias, the dark current, the warm pixels and the amp glow, the
same in every frame of that exposure, gain, offset and temperature. With raw lights (only
lone hot pixels patched) a warm pixel that flickers can add up in a stack (M 106 F4 and F6:
nothing in any single frame).

A master is the median of up to MAX_FRAMES darks of one set: same camera, exposure, gain, offset, binning, and
temperature within TEMP_TOL. For a light, the set nearest in date (taken before the light when there is one) is
used. Masters are cached under CACHE keyed by the set (its newest file's name too), never built twice; the raw
darks are only read, never moved or deleted. No matching set: the light is used raw, and the search says so.

There are no flats in Autorun yet: vignetting and dust are handled by the search's smooth brightness map.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from .packed import fits  # frames kept compressed (.fz/.zst) read too

CACHE = Path.home() / "ACave-dev" / "transients" / "masters"
MAX_FRAMES = 25
TEMP_TOL = 2.5          # deg C
# M 31 and M 33 nights "used raw": the ASI2600MC gives 6240-wide lights but often
# 6248-wide darks (the driver's full frame after a restart). The rig's own calibration uses a slightly larger
# dark's top-left part (acave_api/calib.py EDGE_TRIM_PX: the lights' hot pixels match the darks' first
# 6240 columns exactly); the search now does the same. A dark of the exact size is still preferred.
EDGE_TRIM_PX = 16
_DATE = re.compile(r"_(20\d{6})-\d{6}_")
_lock = threading.Lock()
_mem: dict[str, np.ndarray] = {}


@dataclass(frozen=True)
class Setup:
    camera: str
    exptime: float
    gain: float
    offset: float
    binning: int
    shape: tuple

    @staticmethod
    def of(h) -> "Setup":
        return Setup(str(h.get("INSTRUME") or ""), round(float(h.get("EXPTIME") or 0), 3), float(h.get("GAIN") or -1),
                     float(h.get("OFFSET") or -1), int(h.get("XBINNING") or 1),
                     (int(h.get("NAXIS2") or 0), int(h.get("NAXIS1") or 0)))


def autorun_root(light: Path) -> Path | None:
    """The Autorun folder a light sits under (…/Autorun/Light/…), or None."""
    for p in Path(light).parents:
        if p.name == "Light" and p.parent.name.lower() == "autorun":
            return p.parent
    return None


def _index(dark_dir: Path) -> list[dict]:
    """Every dark's setup, temperature and date; cached beside the masters, refreshed for new files only."""
    CACHE.mkdir(parents=True, exist_ok=True)
    idx_path = CACHE / ("index_" + re.sub(r"\W+", "_", str(dark_dir)) + ".json")
    try:
        known = {d["file"]: d for d in json.loads(idx_path.read_text())}
    except (OSError, ValueError, KeyError, TypeError):
        known = {}
    out, changed = [], False
    for f in sorted(dark_dir.glob("*.fit*")):
        d = known.get(f.name)
        if d is None:
            try:
                h = fits.getheader(f)
            except Exception:  # noqa: BLE001 - a broken file is left out
                continue
            s = Setup.of(h)
            m = _DATE.search(f.name)
            d = {"file": f.name, "setup": [s.camera, s.exptime, s.gain, s.offset, s.binning, list(s.shape)],
                 "temp": float(h.get("CCD-TEMP") if h.get("CCD-TEMP") is not None else 99), "date": m.group(1) if m else ""}
            changed = True
        out.append(d)
    if changed or len(out) != len(known):
        try:
            idx_path.write_text(json.dumps(out))
        except OSError:
            pass
    return out


def _setup_key(s: Setup) -> list:
    return [s.camera, s.exptime, s.gain, s.offset, s.binning, list(s.shape)]


def pick_set(light: Path) -> tuple[str, list[Path]] | None:
    """(the set's name, its dark files) for a light, or None when no dark matches it."""
    root = autorun_root(light)
    if root is None or not (root / "Dark").is_dir():
        return None
    h = fits.getheader(light)
    s, temp = Setup.of(h), float(h.get("CCD-TEMP") if h.get("CCD-TEMP") is not None else 99)
    m = _DATE.search(Path(light).name)
    ldate = m.group(1) if m else "99999999"
    want = _setup_key(s)
    near = [d for d in _index(root / "Dark") if d["setup"][:5] == want[:5] and _fits(d["setup"][5], want[5])
            and abs(d["temp"] - temp) <= TEMP_TOL]
    exact = [d for d in near if list(d["setup"][5]) == list(want[5])]
    match = exact or near
    if not match:
        return None
    by_date: dict[str, list] = {}
    for d in match:
        by_date.setdefault(d["date"], []).append(d)
    dates = sorted(by_date)
    before = [x for x in dates if x <= ldate]
    day = before[-1] if before else dates[0]
    files = sorted(by_date[day], key=lambda d: d["file"])[-MAX_FRAMES:]
    name = f"dark_{s.exptime:g}s_g{s.gain:g}_o{s.offset:g}_b{s.binning}_{round(temp):d}C_{day}_{len(files)}"
    dshape = list(by_date[day][0]["setup"][5])
    if dshape != list(want[5]):
        name += f"_cut{want[5][1]}x{want[5][0]}"   # a larger dark's top-left part (EDGE_TRIM_PX)
    return name, [root / "Dark" / d["file"] for d in files]


def _fits(dark_shape, light_shape) -> bool:
    """A dark of this (rows, cols) can calibrate a light of that one: the same, or up to EDGE_TRIM_PX larger."""
    try:
        return all(0 <= int(a) - int(b) <= EDGE_TRIM_PX for a, b in zip(dark_shape, light_shape)) and len(dark_shape) == 2
    except (TypeError, ValueError):
        return False


def why_no_dark(light: Path) -> str:
    """M 33 / M 31 nights with "no matching darks": what is missing, in words, for a light no dark matches:
    the nearest darks there are and how they differ (the image size, the offset, the temperature ...), so the
    darks to take are plain. "" when it cannot tell."""
    try:
        root = autorun_root(light)
        if root is None or not (root / "Dark").is_dir():
            return "no Dark folder beside the lights"
        h = fits.getheader(light)
        s, temp = Setup.of(h), float(h.get("CCD-TEMP") if h.get("CCD-TEMP") is not None else 99)
        want = _setup_key(s)
        names = ("camera", "exposure", "gain", "offset", "binning", "image size")
        best, diff = None, None
        for d in _index(root / "Dark"):
            dif = [names[i] for i in range(6) if d["setup"][i] != want[i]] + \
                  (["temperature"] if abs(d["temp"] - temp) > TEMP_TOL else [])
            if diff is None or len(dif) < len(diff):
                best, diff = d, dif
        if best is None:
            return "no darks at all"
        if diff == ["image size"]:
            ws, wd = want[5], best["setup"][5]
            return (f"darks of this exposure, gain and offset are {wd[1]}x{wd[0]}, these lights {ws[1]}x{ws[0]}: "
                    f"take new {s.exptime:g} s darks at the size the camera gives now")
        return f"nearest darks ({best['date']}) differ in {', '.join(diff)}: take {s.exptime:g} s gain {s.gain:g} offset {s.offset:g} darks"
    except Exception:  # noqa: BLE001 - words only
        return ""


def master_for(light: Path) -> tuple[str, np.ndarray] | None:
    """(name, master dark as float32) for a light, built once and cached; None when no dark matches."""
    got = pick_set(light)
    if got is None:
        return None
    name, files = got
    with _lock:
        if name in _mem:
            return name, _mem[name]
        f = CACHE / f"{name}.npy"
        if f.exists():
            a = np.load(f)
        else:
            a = np.median(np.stack([fits.getdata(p).astype(np.float32) for p in files]), axis=0).astype(np.float32)
            cut = re.search(r"_cut(\d+)x(\d+)$", name)
            if cut:   # a 6248-wide dark for 6240-wide lights: its top-left part
                a = np.ascontiguousarray(a[:int(cut.group(2)), :int(cut.group(1))])
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp.npy")
            np.save(tmp, a)
            tmp.replace(f)
        if len(_mem) > 2:
            _mem.clear()
        _mem[name] = a
        return name, a


def tag(paths: list) -> str:
    """The masters a night's lights use (part of a stack's cache key): 'dark_60s_..' or 'raw'."""
    names = set()
    for p in paths:
        try:
            got = pick_set(Path(p))
        except Exception:  # noqa: BLE001
            got = None
        names.add(got[0] if got else "raw")
    return "+".join(sorted(names))


# M 106 S1: a warm pixel is the camera's for months, whatever the night;
# lights with no matching dark, and raw pixel (4339, 1888) (2400 counts a minute above its neighbours in
# every master) went into the search as a "mover". Every master dark marks its warm pixels; their union is patched in
# every light, dark or no dark.
WARM_RATE = 0.5         # counts a second above the pixel's own colour's local level (30 in a 60 s frame) is warm
_EXP = re.compile(r"^dark_([0-9.]+)s_")
_warm: dict[tuple, np.ndarray] = {}


def warm_map(shape: tuple[int, int]) -> np.ndarray | None:
    """Boolean map (``shape``) of the camera's warm pixels from every cached master dark of the same height (the
    overlapping columns), or None when there is none. Cached on disk by the masters it came from."""
    import cv2  # noqa: PLC0415
    import hashlib  # noqa: PLC0415
    masters = sorted(p for p in CACHE.glob("dark_*.npy") if not p.name.endswith(".tmp.npy"))
    use = []
    for p in masters:
        m = _EXP.match(p.name)
        if not m:
            continue
        try:
            a = np.load(p, mmap_mode="r")
        except (OSError, ValueError):
            continue
        if a.ndim == 2 and a.shape[0] == shape[0]:
            use.append((p, float(m.group(1))))
    if not use:
        return None
    key = (shape, tuple(p.name for p, _ in use))
    with _lock:
        if key in _warm:
            return _warm[key]
        tag_ = hashlib.sha1("|".join(p.name for p, _ in use).encode()).hexdigest()[:10]
        f = CACHE / f"warm_{shape[0]}x{shape[1]}_{tag_}.npy"
        if f.exists():
            out = np.load(f)
        else:
            out = np.zeros(shape, bool)
            for p, exp in use:
                a = np.load(p).astype(np.float32)
                h, w = a.shape[0] // 2 * 2, min(a.shape[1], shape[1]) // 2 * 2
                for dy in (0, 1):
                    for dx in (0, 1):
                        pl = np.ascontiguousarray(a[dy:h:2, dx:w:2])
                        ex = pl - cv2.medianBlur(pl, 5)
                        out[dy:h:2, dx:w:2] |= ex > WARM_RATE * max(exp, 1.0)
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp.npy")
            np.save(tmp, out)
            tmp.replace(f)
        if len(_warm) > 2:
            _warm.clear()
        _warm[key] = out
        return out
