"""AAVSO solar report drafts, for AAVSO's Solar Data submission.

From a Sun recording (``Sun/<date>/*.ser`` with its ``.orientation.json``: solar north in the picture, from a plate
solve and the P angle) AstroCave makes a *draft*: the sharpest frames stacked, the disk found and flattened (limb
darkening), every dark core counted as a spot (also several umbrae in one penumbra), spots grouped on the sphere
(single linkage within GROUP_DEG heliographic degrees), each group given a *suggested* zone.

Nothing here decides for the observer: the page shows the clean picture with the draft as an overlay (never burned
in); the observer checks every group (its spot count and zone), adds or removes, sets the seeing, and confirms. Only
confirmed drafts go into the CSV, in AAVSO's SFF format (docs.aavso.org/file-formats/solar-sff), which the observer
uploads by hand at apps.aavso.org/v2/data/submit/solar/. AstroCave never submits.

AAVSO's sunspot number is counted by eye at the eyepiece (their staff: counts from images hurt the
index's long-term use). So the picture is only a guide: each group's spot count starts empty and is what the observer
counted at the eyepiece, a draft is confirmed only with "counted at the eyepiece" ticked, and an eyepiece count can be
started with no recording at all. The picture is the plain stack, never the sharpened one (solarsharp.py).

Zones: AAVSO's file needs groups = ng + cg + sg (each group in one zone) but does not define the zones on that page;
the SIDC rule quoted on AAVSO's forum makes the central zone the circle of half the disk radius around the centre.
The suggestion: C when the group's centre lies within half the radius, else N or S by its solar latitude.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import struct
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import astro

GROUP_DEG = 6.0      # spots closer than this (heliographic) are one group
FEAT_SIG = 5.0       # a dark feature: this many noise below the quiet Sun
CORE_SIG = 7.0       # a spot: a local minimum this many noise below the quiet Sun
SEP_PX = 3           # two cores closer than this are one spot
MIN_FEAT_PX = 3
NOISE_FLOOR = 0.003  # relative: the smallest noise the thresholds assume
KEEP = 0.1           # the sharpest tenth of the frames
MAX_FRAMES_READ = 1500
SEEING = ("E", "G", "F", "P")
CSV_HEADER = ["time_utc", "groups", "sunspots", "ng", "ns", "cg", "cs", "sg", "ss", "seeing"]


# ------------------------------------------------------------------------------------------------ SER and stacking
def read_ser(p: Path) -> tuple[np.ndarray, int, int, datetime | None]:
    """frames (memory-mapped), colour id (0 mono, 8.. Bayer), bit depth, start time (UTC) if the header has it.
    A recording kept compressed (squeeze.py) is read from its checked unpacked copy."""
    from . import squeeze  # noqa: PLC0415
    p = squeeze.plain_path(p)
    with open(p, "rb") as f:
        h = f.read(178)
    _lu, color, _le, w, hgt, depth, n = struct.unpack("<7i", h[14:42])
    ticks = struct.unpack("<q", h[170:178])[0]
    t0 = None
    if ticks > 0:
        try:
            t0 = datetime(1, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=ticks / 10)
        except OverflowError:
            t0 = None
    dt = np.uint16 if depth > 8 else np.uint8
    data = np.memmap(p, dtype=dt, mode="r", offset=178, shape=(n, hgt, w))
    return data, color, depth, t0


def luminance(fr: np.ndarray, color: int) -> np.ndarray:
    """Full-resolution brightness: on a colour (Bayer) sensor each of the four colour sites is scaled to the same
    disk level (through the solar filter blue is far dimmer); mono as it is. Summing 2x2 cells instead
    can lose a small group and spots of a big one."""
    a = np.asarray(fr, dtype=np.float32)
    if color >= 8:
        a = a.copy()
        for dy in (0, 1):
            for dx in (0, 1):
                c = a[dy::2, dx::2]
                bright = c[c > 0.4 * np.percentile(c, 99.5)]
                if bright.size:
                    a[dy::2, dx::2] = c / max(float(np.median(bright)), 1e-6)
    return a


def sharpness(g: np.ndarray) -> float:
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float((lap * lap).mean())


def shift_of(ref: np.ndarray, img: np.ndarray) -> tuple[int, int, float]:
    """Integer (dy, dx) that moves ``img`` onto ``ref`` (phase correlation), and the match strength."""
    win = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
    F1, F2 = np.fft.fft2(ref * win), np.fft.fft2(img * win)
    r = F1 * np.conj(F2)
    r /= np.maximum(np.abs(r), 1e-12)
    c = np.abs(np.fft.ifft2(r))
    dy, dx = np.unravel_index(int(np.argmax(c)), c.shape)
    if dy > ref.shape[0] // 2:
        dy -= ref.shape[0]
    if dx > ref.shape[1] // 2:
        dx -= ref.shape[1]
    return int(dy), int(dx), float(c.max())


CLEAR_SHARE = 0.85   # a frame is clear when its disk is at least this bright against the brightest frame's


def level(fr: np.ndarray) -> float:
    """How bright a raw frame's disk is (every 4th pixel, its 99th percentile)."""
    return float(np.percentile(np.asarray(fr[::4, ::4]), 99))


def clear_frames(data: np.ndarray, idx) -> list[int]:
    """The frames not dimmed by cloud. Through thin cloud the sharpest-looking frame can be nearly black
    (the colour balance blows its noise up), and the spot finder would take the sky beside the limb for a spot."""
    idx = list(idx)
    lv = {i: level(data[i]) for i in idx}
    top = max(lv.values()) if lv else 0.0
    if top <= 0:
        raise ValueError("every frame is dark (clouds, or the Sun out of the field?)")
    return [i for i in idx if lv[i] >= CLEAR_SHARE * top]


def stack(p: Path, keep: float = KEEP, with_noise: bool = False):
    """The sharpest frames of a Sun SER, aligned (on the disk centre region) and averaged: (stack, start, used, frames).
    With ``with_noise`` a fifth: the stack's noise image (even minus odd frames, scaled to
    the stack's own spread; see mpstack._half_diff), from which the sharpening sets its strength."""
    data, color, _depth, t0 = read_ser(p)
    n = data.shape[0]
    idx = clear_frames(data, range(0, n, max(1, n // MAX_FRAMES_READ)))
    first = luminance(data[idx[0]], color)
    h, w = first.shape
    box = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
    scores = [(sharpness(luminance(data[i], color)[box]), i) for i in idx]
    scores.sort(reverse=True)
    best = [i for _s, i in scores[:max(5, int(len(scores) * keep))]]
    ref = luminance(data[best[0]], color)[box]
    acc, used = np.zeros_like(first, dtype=np.float64), 0
    halves, counts = [np.zeros_like(acc), np.zeros_like(acc)], [0, 0]
    for i in best:
        img = luminance(data[i], color)
        dy, dx, strength = shift_of(ref, img[box])
        if abs(dy) > 15 or abs(dx) > 15 or strength < 0.05:
            continue
        moved = np.roll(img, (dy, dx), axis=(0, 1))
        acc += moved
        if with_noise:
            halves[used % 2] += moved
            counts[used % 2] += 1
        used += 1
    if not used:
        raise ValueError("no frames could be aligned (clouds or the Sun out of the field?)")
    if with_noise:
        na, nb = counts
        noise = ((halves[0] / max(na, 1) - halves[1] / max(nb, 1)) * (np.sqrt(na * nb) / used) if na and nb
                 else np.zeros_like(acc))
        return (acc / used).astype(np.float32), t0, used, n, noise.astype(np.float32)
    return (acc / used).astype(np.float32), t0, used, n


# ------------------------------------------------------------------------------------------------ counting
def disk_fit(img: np.ndarray):
    from scipy import ndimage as nd  # noqa: PLC0415
    m = nd.binary_fill_holes(img > 0.5 * np.median(img[img > 0.5 * img.max()]))
    lab, k = nd.label(m)
    if not k:
        raise ValueError("no Sun found in the picture")
    m = lab == (int(np.argmax(nd.sum(m, lab, range(1, k + 1)))) + 1)
    edge = m & ~nd.binary_erosion(m)
    ys, xs = np.nonzero(edge)
    H, W = img.shape
    ok = (xs > 2) & (xs < W - 3) & (ys > 2) & (ys < H - 3)          # frame borders are not the limb
    xs, ys = xs[ok].astype(float), ys[ok].astype(float)
    if len(xs) < 50:
        raise ValueError("too little of the Sun's edge in the picture")
    A = np.column_stack([xs, ys, np.ones_like(xs)])
    cx2, cy2, c = np.linalg.lstsq(A, xs ** 2 + ys ** 2, rcond=None)[0]
    cx, cy = cx2 / 2, cy2 / 2
    return cx, cy, math.sqrt(c + cx * cx + cy * cy), m


def flatten(img, cx, cy, r, m):
    """The disk divided by its limb darkening: the median brightness of each thin ring (spots are too few to move
    a ring's median). A polynomial fitted to the bright middle only, then extrapolated to the limb,
    leaves a dark ring that counted as 219 spots on a test Sun."""
    yy, xx = np.indices(img.shape)
    rho = np.hypot(xx - cx, yy - cy) / r
    inner = m & (rho < 0.97)
    nb = int(max(20, min(400, r / 1.5)))     # rings ~1.5 px wide: the limb falls off steeply
    edges = np.linspace(0.0, 0.97, nb + 1)
    which = np.clip(np.digitize(rho[inner], edges) - 1, 0, nb - 1)
    vals = img[inner]
    centres, prof = [], []
    for b in range(nb):
        v = vals[which == b]
        if v.size >= 20:
            centres.append(0.5 * (edges[b] + edges[b + 1]))
            prof.append(float(np.median(v)))
    if len(prof) < 5:
        raise ValueError("the Sun's disk is too small in the picture")
    model = np.interp(rho, centres, prof)
    return np.where(inner, img / np.maximum(model, 1e-6), 1.0), inner


def helio(x, y, cx, cy, r, north_deg, b0):
    """(latitude, central-meridian distance) in degrees, + = north / west; ``north_deg``: solar north in the picture,
    clockwise from up (x right, y down), not mirrored."""
    dx, dy = (x - cx) / r, (y - cy) / r
    n = (math.sin(math.radians(north_deg)), -math.cos(math.radians(north_deg)))
    w = (math.sin(math.radians(north_deg + 90)), -math.cos(math.radians(north_deg + 90)))
    yn, xw = dx * n[0] + dy * n[1], dx * w[0] + dy * w[1]
    z = math.sqrt(max(0.0, 1 - xw * xw - yn * yn))
    b = math.radians(b0)
    lat = math.asin(max(-1.0, min(1.0, yn * math.cos(b) + z * math.sin(b))))
    lon = math.atan2(xw, z * math.cos(b) - yn * math.sin(b))
    return math.degrees(lat), math.degrees(lon)


def _gc(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    v = math.sin(la1) * math.sin(la2) + math.cos(la1) * math.cos(la2) * math.cos(lo1 - lo2)
    return math.degrees(math.acos(max(-1.0, min(1.0, v))))


def zone_of(x: float, y: float, lat: float, cx: float, cy: float, r: float) -> str:
    """The suggested zone: C within half the disk radius of the centre (SIDC), else N or S by solar latitude."""
    if math.hypot(x - cx, y - cy) <= 0.5 * r:
        return "C"
    return "N" if lat >= 0 else "S"


def count(img: np.ndarray, north_deg: float, b0: float) -> dict:
    from scipy import ndimage as nd  # noqa: PLC0415
    img = nd.median_filter(img, 3)            # the Bayer pattern's leftover and single hot pixels
    cx, cy, r, m = disk_fit(img)
    flat, inner = flatten(img, cx, cy, r, m)
    sm = nd.gaussian_filter(flat, 1.0)
    q = sm[inner]
    med = float(np.median(q))
    # a floor of 0.3 %: on a very clean picture the leftover of the limb model would otherwise count as spots
    # (real stacks have ~0.6 %)
    noise = max(1.4826 * float(np.median(np.abs(q - med))), NOISE_FLOOR)
    feats, nf = nd.label(inner & (sm < med - FEAT_SIG * noise))
    sizes = nd.sum(np.ones_like(sm), feats, range(nf + 1))
    cores = (sm == nd.minimum_filter(sm, size=2 * SEP_PX + 1)) & (sm < med - CORE_SIG * noise) & inner
    spots = []
    for yy, xx in zip(*np.nonzero(cores)):
        i = int(feats[yy, xx])
        if i == 0 or sizes[i] < MIN_FEAT_PX:
            continue
        lat, cmd = helio(float(xx), float(yy), cx, cy, r, north_deg, b0)
        spots.append({"x": int(xx), "y": int(yy), "lat": round(lat, 1), "cmd": round(cmd, 1), "feature": i,
                      "darkest": round(float(sm[yy, xx]), 3)})
    parent = list(range(len(spots)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(spots)):
        for j in range(i + 1, len(spots)):
            if spots[i]["feature"] == spots[j]["feature"] or \
                    _gc((spots[i]["lat"], spots[i]["cmd"]), (spots[j]["lat"], spots[j]["cmd"])) < GROUP_DEG:
                parent[root(i)] = root(j)
    by: dict[int, list] = {}
    for i, s in enumerate(spots):
        by.setdefault(root(i), []).append(s)
    groups = []
    for members in sorted(by.values(), key=lambda ms: -float(np.mean([s["cmd"] for s in ms]))):  # east to west
        lat = float(np.mean([s["lat"] for s in members]))
        cmd = float(np.mean([s["cmd"] for s in members]))
        gx = float(np.mean([s["x"] for s in members]))
        gy = float(np.mean([s["y"] for s in members]))
        groups.append({"n": len(groups) + 1,
                       "position": f"{'N' if lat >= 0 else 'S'}{abs(lat):02.0f}{'W' if cmd >= 0 else 'E'}{abs(cmd):02.0f}",
                       "x": round(gx, 1), "y": round(gy, 1), "spots": None, "detected_spots": len(members),
                       "zone": zone_of(gx, gy, lat, cx, cy, r), "zone_suggested": zone_of(gx, gy, lat, cx, cy, r),
                       "members": [{k: s[k] for k in ("x", "y", "lat", "cmd")} for s in members], "kept": True})
    return {"disk": {"cx": round(cx, 1), "cy": round(cy, 1), "r": round(r, 1)}, "noise": round(noise, 4),
            "groups": groups}


# ------------------------------------------------------------------------------------------------ the CSV
def totals(draft: dict) -> dict:
    t = {k: 0 for k in ("ng", "ns", "cg", "cs", "sg", "ss")}
    for g in draft.get("groups", []):
        if not g.get("kept", True):
            continue
        if g.get("spots") is None:
            raise ValueError(f"group {g.get('n')}: type the spots you counted at the eyepiece (or untick the group)")
        if int(g["spots"]) <= 0:
            continue
        z = str(g.get("zone", "")).lower()
        if z not in ("n", "c", "s"):
            raise ValueError(f"group {g.get('n')}: choose its zone (N, C or S)")
        t[z + "g"] += 1
        t[z + "s"] += int(g["spots"])
    t["groups"] = t["ng"] + t["cg"] + t["sg"]
    t["sunspots"] = t["ns"] + t["cs"] + t["ss"]
    return t


def csv_row(draft: dict, now: datetime | None = None) -> list:
    """One SFF row, checked by AAVSO's rules (time format, not in the future, counts, sums, seeing)."""
    if not draft.get("visual"):
        raise ValueError("AAVSO takes counts made by eye at the eyepiece: tick \"counted at the eyepiece\" once "
                         "these are your own counts")
    seeing = str(draft.get("seeing", "")).upper()
    if seeing not in SEEING:
        raise ValueError("choose the seeing (E, G, F or P)")
    t = datetime.strptime(draft["time_utc"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    if t > (now or datetime.now(timezone.utc)):
        raise ValueError("the observation time is in the future")
    s = totals(draft)
    row = [draft["time_utc"], s["groups"], s["sunspots"], s["ng"], s["ns"], s["cg"], s["cs"], s["sg"], s["ss"], seeing]
    assert row[1] == row[3] + row[5] + row[7] and row[2] == row[4] + row[6] + row[8]
    return row


def to_csv(drafts: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_HEADER)
    for d in sorted(drafts, key=lambda d: d["time_utc"], reverse=True):
        w.writerow(csv_row(d))
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ the service
@dataclass
class Job:
    state: str = "idle"   # idle | working | done | failed
    ser: str = ""
    step: str = ""
    error: str = ""


class SunReports:
    def __init__(self, data_dir: Path, state_dir: Path) -> None:
        self.data_dir, self.dir = Path(data_dir), Path(state_dir) / "sunreports"
        self.job = Job()
        self._lock = threading.Lock()

    def recordings(self) -> list[dict]:
        out = []
        from . import squeeze  # noqa: PLC0415
        for ser in sorted(squeeze.originals(self.data_dir / "Sun", "*/sun_*.ser"), reverse=True):
            rel = str(ser.relative_to(self.data_dir))
            d = self._load(ser.stem)
            out.append({"ser": rel, "date": ser.parent.name, "mb": round(squeeze.original_size(ser) / 1e6),
                        "oriented": ser.with_name(ser.name + ".orientation.json").is_file(),
                        "draft": bool(d), "confirmed": bool(d and d.get("confirmed")),
                        "time_utc": d.get("time_utc") if d else ""})
        return out

    def eyepiece(self) -> list[dict]:
        """Eyepiece counts started without a recording, newest first."""
        out = []
        for f in sorted(self.dir.glob("eyepiece_*.json"), reverse=True) if self.dir.exists() else []:
            d = self._load(f.stem)
            if d:
                out.append({"stem": f.stem, "time_utc": d.get("time_utc", ""), "confirmed": bool(d.get("confirmed"))})
        return out

    def start_eyepiece(self, time_utc: str = "") -> dict:
        """A count made at the eyepiece, with no recording (the AAVSO way): the observer types the groups."""
        t = datetime.strptime(time_utc, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) if time_utc \
            else datetime.now(timezone.utc).replace(microsecond=0)
        if t > datetime.now(timezone.utc) + timedelta(minutes=1):
            raise ValueError("the observation time is in the future")
        stem = "eyepiece_" + t.strftime("%Y-%m-%d@%H-%M-%S")
        if self._load(stem):
            return self.draft(stem)
        self.dir.mkdir(parents=True, exist_ok=True)
        d = {"ser": "", "stem": stem, "time_utc": t.strftime("%Y-%m-%d %H:%M:%S"), "groups": [], "seeing": "",
             "visual": True, "confirmed": False, "eyepiece": True,
             "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self._write(stem, d)
        return d

    def status(self) -> dict:
        return {"job": self.job.__dict__, "recordings": self.recordings(), "eyepiece": self.eyepiece()}

    def _file(self, stem: str) -> Path:
        if "/" in stem or stem.startswith("."):
            raise ValueError("bad draft name")
        return self.dir / f"{stem}.json"

    def _load(self, stem: str) -> dict | None:
        try:
            return json.loads(self._file(stem).read_text())
        except (OSError, ValueError):
            return None

    def draft(self, stem: str) -> dict:
        d = self._load(stem)
        if d is None:
            raise ValueError("no draft for that recording yet")
        return d

    def image(self, stem: str) -> Path:
        p = self.dir / f"{stem}.png"
        if "/" in stem or not p.is_file():
            raise ValueError("no picture for that draft")
        return p

    def start(self, ser_rel: str) -> dict:
        ser = (self.data_dir / ser_rel).resolve()
        from . import squeeze  # noqa: PLC0415
        if not str(ser).startswith(str((self.data_dir / "Sun").resolve()) + os.sep) or ser.suffix != ".ser" \
                or not squeeze.exists(ser):
            raise ValueError("not a Sun recording")
        with self._lock:
            if self.job.state == "working":
                raise ValueError("a draft is being made: wait for it")
            self.job = Job("working", ser_rel, "stacking the sharpest frames")
        threading.Thread(target=self._make, args=(ser, ser_rel), name="sunreport", daemon=True).start()
        return self.job.__dict__

    def _make(self, ser: Path, rel: str) -> None:
        """``rel``: the recording as the page names it (Sun/<date>/x.ser); ``ser`` the resolved file (on a rig the Sun
        folder is a link to the data drive, so it is not under the data folder)."""
        try:
            orient = json.loads(ser.with_name(ser.name + ".orientation.json").read_text())
            if orient.get("mirrored"):
                raise ValueError("a mirrored picture: not supported yet")
            img, t0, used, n = stack(ser)
            t = t0 or datetime.fromisoformat(orient["utc"].replace("Z", "+00:00"))
            self.job.step = "finding the spots"
            _p, b0 = astro.sun_orientation(t)
            res = count(img, float(orient["solar_north_deg"]), b0)
            self.dir.mkdir(parents=True, exist_ok=True)
            self._save_png(img, self.dir / f"{ser.stem}.png")
            draft = {"ser": rel, "stem": ser.stem,
                     "time_utc": t.strftime("%Y-%m-%d %H:%M:%S"), "b0_deg": round(b0, 2),
                     "solar_north_deg": orient["solar_north_deg"], "rotate_deg": orient.get("rotate_deg"),
                     "frames": {"stacked": used, "of": n}, "image": {"w": int(img.shape[1]), "h": int(img.shape[0])},
                     "seeing": "", "confirmed": False,
                     "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **res}
            self._write(ser.stem, draft)
            self.job.state, self.job.step = "done", f"{len(res['groups'])} groups found: check each one"
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.job.state, self.job.error = "failed", str(exc)

    @staticmethod
    def _save_png(img: np.ndarray, out: Path) -> None:
        from PIL import Image  # noqa: PLC0415
        v = img / max(float(np.percentile(img, 99.8)), 1e-6)
        Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).save(out)

    def _write(self, stem: str, d: dict) -> None:
        f = self._file(stem)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1) + "\n")
        os.replace(tmp, f)

    def save(self, stem: str, body: dict) -> dict:
        """The observer's checked draft: each group's spot count, zone and whether it is kept; the seeing; confirmed."""
        d = self.draft(stem)
        by = {g["n"]: g for g in d["groups"]}
        new = []
        for g in body.get("groups", []):
            n = int(g.get("n", 0))
            base = by.get(n, {"n": n, "added": True, "members": [], "position": g.get("position", "added by hand")})
            raw = g.get("spots", base.get("spots"))
            spots = None if raw in (None, "") else int(raw)
            if spots is not None and not 0 <= spots <= 500:
                raise ValueError(f"group {n}: spot count {spots}?")
            zone = str(g.get("zone", base.get("zone", ""))).upper()
            if zone not in ("N", "C", "S"):
                raise ValueError(f"group {n}: zone must be N, C or S")
            new.append({**base, "spots": spots, "zone": zone, "kept": bool(g.get("kept", True))})
        if body.get("groups") is not None:
            d["groups"] = new
        if "seeing" in body:
            s = str(body["seeing"]).upper()
            if s and s not in SEEING:
                raise ValueError("seeing is E, G, F or P")
            d["seeing"] = s
        if "time_utc" in body:
            datetime.strptime(str(body["time_utc"]), "%Y-%m-%d %H:%M:%S")
            d["time_utc"] = str(body["time_utc"])
        if "visual" in body:
            d["visual"] = bool(body["visual"])
        if body.get("confirmed"):
            csv_row(d)                           # refused here when it would not pass AAVSO's checks
            d["confirmed"], d["confirmed_utc"] = True, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        elif "confirmed" in body:
            d["confirmed"] = False
        try:
            d["totals"] = totals(d)
        except ValueError:
            d["totals"] = None
        self._write(stem, d)
        return d

    def csv(self, stems: list[str] | None = None) -> str:
        ds = [d for d in (self._load(p.stem) for p in sorted(self.dir.glob("*.json"))) if d and d.get("confirmed")]
        if stems:
            ds = [d for d in ds if d["stem"] in stems]
        if not ds:
            raise ValueError("no confirmed drafts: check and confirm a draft first")
        return to_csv(ds)
