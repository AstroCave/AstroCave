"""The Sun log, built on the rig: a detailed record of a day's Sun session, filed by the rig itself.

The rig builds it itself, so a rig on its own (no other computer awake, no internet) still gets its log: after the
day's Sun watch ends, and on demand. The SDO download is an option, since the internet is not always there.

The log goes to ``<data>/Sun/SunLogs/SunLog-<date>.html`` (📰 Reports lists it). A log written by hand (without
this module's mark) is never overwritten: the automatic one goes beside it as ``SunLog-<date>-auto.html``. Rebuild
after an eyepiece count is entered and the log carries it.

What it holds: the session's equipment and settings, the timeline (the Sun watch's notes and focus log, what the app
feeds as the day's events, and the recordings' own times), one row per recording (clear frames, spot depth, sky,
orientation and where it came from), the best recording turned solar north up, SDO's picture beside it with an
orientation check (optional, on by default; it times out quickly and the log says so when SDO cannot be reached), the
groups the software sees (a guide only), and the AAVSO state (only an eyepiece count can be submitted). Nothing is
submitted. No marks are drawn on any picture, and the page carries no site position, address or host name.

The best recording is picked among the clear recordings made after the day's last successful focus; with none, among
all clear recordings; the log says which.

Left out from the earlier desktop tool: the lucky stack (sun_lucky_stack.py: too heavy for a 2 GB Pi; the plain stack is shown, and
the recording's sharpened TIFs from Sharpen are linked when they exist), and everything about copying to and from the
rig (ssh, scp, the desktop's own logs and folders).
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
import json
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import solar, solarsharp, sunreport

MARK = '<meta name="acave-sunlog" content="generated">'
SDO_BROWSE = "https://sdo.gsfc.nasa.gov/assets/img/browse/{y}/{m}/{d}/"
SDO_TIMEOUT_S = 20.0           # the whole SDO fetch (the listing and the picture) gives up after about this long
# days before this carry orientation files written before the 0.13.327 picture-mirror fix
# (some wrongly said "mirrored"): an automatic log would turn their picture the wrong way. They are built by hand.
CATCHUP_FROM = "2026-11-24"
REC_FOLDERS = ("Sun", "solar-card")   # where a day's Sun recordings are (solar-card: the card, when the drive is gone)
CLEAR_READ_MAX = 1500          # more frames than this: the clear share is read on every n-th frame
FOCUS_DONE = re.compile(r"^(focus: done|refocused\b|focus the sun: done)", re.I)

Fetch = Callable[[str, float], bytes]


def _fetch(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "AstroCave"})
    with urllib.request.urlopen(req, timeout=timeout) as r:   # noqa: S310 - a fixed https address
        return r.read()


# ------------------------------------------------------------------ small helpers
def e(s) -> str:
    return html.escape(str(s if s is not None else ""))


_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_HOST = re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.(?:local|lan|arpa|ts\.net|home|internal)\b", re.I)
_POS = re.compile(r"\b(lat(?:itude)?|lon(?:gitude)?|long)\b\s*[:=]?\s*[-+]?\d+(?:\.\d+)?\s*°?", re.I)


def scrub(text) -> str:
    """No site position, addresses or host names on the page (a journal entry or an error could carry them)."""
    t = str(text if text is not None else "")
    t = _IP.sub("[address]", t)
    t = _HOST.sub("[host]", t)
    return _POS.sub(lambda m: f"{m[1]} [hidden]", t)


def fmt_day(day: str) -> str:
    d = dt.date.fromisoformat(day)
    return f"{d.day} {d.strftime('%b %Y')}"


def ut_of(name: str) -> str:
    m = re.search(r"@(\d\d)-(\d\d)-(\d\d)", name)
    return f"{m[1]}:{m[2]}:{m[3]}" if m else ""


def sky_of(row: dict) -> str:
    if not row.get("frames") or row.get("clear") is None:
        return "?"
    share = row["clear"] / row["frames"]
    return "clear" if share >= 0.95 else "thin cloud" if share >= 0.4 else "cloud"


def _when(stamp: str, day: str) -> tuple[str, str, str] | None:
    """(sort key, UT "HH:MM:SS", local "HH:MM") of an event's time: "HH:MM:SS" (UT, on ``day``) or ISO (UTC)."""
    s = str(stamp or "").strip()
    try:
        if re.fullmatch(r"\d\d:\d\d(:\d\d)?", s):
            t = dt.datetime.fromisoformat(f"{day}T{s if len(s) == 8 else s + ':00'}+00:00")
        else:
            t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None
    t = t.astimezone(dt.timezone.utc)
    return t.isoformat(), t.strftime("%H:%M:%S"), t.astimezone().strftime("%H:%M")


def _local_day(stamp: str) -> str:
    try:
        t = dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return ""
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return t.astimezone().date().isoformat()


# ------------------------------------------------------------------ pictures (never marked)
def degrid(a):
    """The colour sensor's 2-pixel pattern taken out ([1/4, 1/2, 1/4] both ways), as solarsharp.no_grid does."""
    from scipy import ndimage as nd  # noqa: PLC0415
    k = [0.25, 0.5, 0.25]
    return nd.convolve1d(nd.convolve1d(np.asarray(a, float), k, axis=0, mode="nearest"), k, axis=1, mode="nearest")


def blobs(img, cut: float, inner: float, grow: int = 6):
    """Dark groups on a disk: (x, y) in disk radii from the centre (y down), size, darkness; and the disk (cx, cy, r)."""
    from scipy import ndimage as nd  # noqa: PLC0415
    x = degrid(np.asarray(img, float))
    yy, xx = np.indices(x.shape)
    disk = x > 0.5 * np.percentile(x, 99.5)
    if disk.sum() < 1000:
        return [], None
    cy, cx = yy[disk].mean(), xx[disk].mean()
    r = float(np.sqrt(disk.sum() / np.pi))
    rel = x / np.maximum(nd.gaussian_filter(x, max(3, r / 28)), 1)
    m = (rel < cut) & ((yy - cy) ** 2 + (xx - cx) ** 2 < (inner * r) ** 2)
    # spots closer than about a twentieth of the radius count as one group (at a fixed reach a main group's leader and
    # followers come apart)
    lab, n = nd.label(nd.binary_dilation(m, iterations=max(grow, int(r / 22))))
    out = []
    for i in range(1, n + 1):
        w = (lab == i) & m
        if w.sum() >= 3:
            wt = (1 - rel) * w
            out.append(((float((xx * wt).sum() / wt.sum()) - cx) / r, (float((yy * wt).sum() / wt.sum()) - cy) / r,
                        int(w.sum()), float(1 - rel[w].min())))
    return out, (cx, cy, r)


def turn_matrix(deg: float):
    t = np.radians(deg)
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def check_against_sdo(ours, theirs):
    """The turn (degrees, clockwise) that best lays our groups on SDO's, and the scatter (disk radii). Our picture is
    already meant to be solar north up, so a good one needs about 0 degrees."""
    a = np.array([(x, y) for x, y, *_ in ours])
    b = np.array([(x, y) for x, y, *_ in theirs])
    if len(a) < 2 or len(b) < 2:
        return None
    best = None
    for mirror in (False, True):
        q = a * [-1, 1] if mirror else a
        for deg in np.arange(0, 360, 0.25):
            p = q @ turn_matrix(deg)
            dist = np.sqrt(((p[:, None, :] - b[None, :, :]) ** 2).sum(2)).min(1)
            score = float(np.sqrt((dist ** 2).mean()))
            if best is None or score < best[0]:
                best = (score, float((deg + 180) % 360 - 180), mirror)
    return {"rms": round(best[0], 3), "turn_deg": round(best[1], 2), "mirrored": best[2]}


def texture_check(ours, sdo_path, n: int = 192, step_deg: float = 2.0) -> dict | None:
    """Our north-up picture's whole-disk texture (plage, filaments, network, spots) laid on SDO's at every
    turn, mirrored and not (scipy; the rigs have no OpenCV). Our picture is meant to be solar north up, so a good one
    is best at about 0 degrees, not mirrored. ``as_is_below``: how far the picture as it is falls below the best
    placement, and ``margin``: how far the best stands above the best of the other mirroring, both in the spread of
    all tries (over ~3: clear). None when either picture has too little disk to compare."""
    from PIL import Image  # noqa: PLC0415
    from scipy import ndimage as nd  # noqa: PLC0415

    def prep(g):
        g = np.asarray(g, dtype=np.float32)
        g = g.mean(2) if g.ndim == 3 else g
        # the whole disk, its dim side too (an H-alpha scope's uneven field; AIA 304's darker centre): a low cut, holes
        # filled, the biggest piece; centre and radius from it (a 0.3 cut put a disk 28 px off
        # centre and 15 % small, and nothing matched)
        m = nd.binary_fill_holes(g > 0.08 * np.percentile(g, 99.5))
        lab, k = nd.label(m)
        if k == 0:
            return None
        m = lab == (np.argmax(nd.sum(m, lab, range(1, k + 1))) + 1)
        yy, xx = np.nonzero(m)
        if len(xx) < 1000:
            return None
        cx, cy, r = xx.mean(), yy.mean(), np.sqrt(m.sum() / np.pi)
        y0, x0 = int(round(cy - r)), int(round(cx - r))
        c = np.zeros((int(2 * r), int(2 * r)), np.float32)
        ys, xs = max(0, y0), max(0, x0)
        part = g[ys:int(cy + r), xs:int(cx + r)]
        c[ys - y0:ys - y0 + part.shape[0], xs - x0:xs - x0 + part.shape[1]] = part[:c.shape[0] - (ys - y0), :c.shape[1] - (xs - x0)]
        if min(c.shape) < 32:
            return None
        c = nd.zoom(c, (n / c.shape[0], n / c.shape[1]), order=1)[:n, :n]
        if c.shape != (n, n):
            c = np.pad(c, ((0, n - c.shape[0]), (0, n - c.shape[1])))
        c = c - nd.gaussian_filter(c, n / 25)
        c = nd.gaussian_filter(c, 1.5)
        return c

    try:
        with Image.open(sdo_path) as im:
            S = prep(im.convert("L"))
        O = prep(ours.convert("L") if hasattr(ours, "convert") else ours)
    except Exception:  # noqa: BLE001
        return None
    if S is None or O is None:
        return None
    yy, xx = np.indices((n, n))
    rad = np.hypot(xx - n / 2, yy - n / 2)
    inner = rad < 0.85 * n / 2
    ring = np.minimum(rad.astype(int), n // 2)

    def flat(c):
        """Anything the same all round the disk (limb darkening, the filter's edge, the blur's ring at the limb) taken
        out: it scores alike at every turn and drowns the texture (margins of only 0.6-0.8)."""
        prof = np.bincount(ring.ravel(), c.ravel()) / np.maximum(np.bincount(ring.ravel()), 1)
        return c - prof[ring]
    S, O = flat(S), flat(O)

    def norm(c):
        c = np.where(inner, c, 0.0)
        c[inner] -= c[inner].mean()
        c[inner] /= max(float(c[inner].std()), 1e-6)
        return c
    S = norm(S)
    res = []
    for mir in (False, True):
        a = O[:, ::-1] if mir else O
        for deg in np.arange(0, 360, step_deg):
            b = norm(flat(nd.rotate(a, -deg, reshape=False, order=1)))
            res.append((float((b * S)[inner].mean()), mir, float(deg)))
    scores = [r[0] for r in res]
    spread = float(np.std(scores)) or 1e-6
    best = max(res)
    other = max(r for r in res if r[1] != best[1])
    as_is = res[0][0]   # not mirrored, 0 degrees
    return {"turn_deg": round((best[2] + 180) % 360 - 180, 1), "mirrored": best[1],
            "as_is_below": round((best[0] - as_is) / spread, 2), "margin": round((best[0] - other[0]) / spread, 2)}


def texture_verdict(tex: dict | None) -> str:
    """"agrees", "wrong" or "unclear". Margins of 0.6-0.8 gave verdicts that
    contradicted each other, so "wrong" needs both the picture well below the best (3) and a clear mirror margin (2)."""
    if not tex:
        return "unclear"
    if (abs(tex["turn_deg"]) <= 10 and not tex["mirrored"]) or tex["as_is_below"] < 1.5:
        return "agrees"
    if tex["as_is_below"] >= 3 and tex["margin"] >= 2:
        return "wrong"
    return "unclear"


def agrees(check: dict | None) -> bool:
    return bool(check and abs(check["turn_deg"]) <= 3 and not check["mirrored"] and check["rms"] <= 0.06)


def page_picture(img: np.ndarray):
    """Our stack for the page: the 2-pixel pattern taken out and the disk brought to full brightness (the recording
    and its files are not changed). A PIL picture, 8 bit."""
    from PIL import Image  # noqa: PLC0415
    a = degrid(img)
    a = np.clip(a / max(float(np.percentile(a, 99.7)), 1e-6) * 250, 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def prom_picture(img: np.ndarray):
    """A prominence stack for the page: brightness set by what lies OFF the disk (the limb and beyond), so the
    prominences show and the overexposed disk stays white. A PIL picture, 8 bit; the recording is not changed."""
    from PIL import Image  # noqa: PLC0415
    a = degrid(img).astype(np.float32)
    a = a - float(np.percentile(a, 5))
    hi = float(np.percentile(a, 99.5))
    off = a[a < 0.5 * hi]
    s = float(np.percentile(off, 99.7)) if off.size else hi
    a = np.clip(a / max(s, 1e-6) * 250, 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def data_uri(im, size: int = 900) -> str:
    """A PIL picture (or a picture file) as a JPEG data URI for the page."""
    from PIL import Image  # noqa: PLC0415
    if not hasattr(im, "convert"):
        im = Image.open(io.BytesIO(im) if isinstance(im, (bytes, bytearray)) else im)
    im = im.convert("RGB")
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ the recordings, measured here
# what explains a stretch of the watch with no recording; failures first, then the weather
_GAP_FAIL = re.compile(r"fail|off the sun|not found|refused|stopped tracking|would not track|no new frame|stall|"
                       r"error|missed|lost", re.I)
_GAP_SKY = re.compile(r"clear spell ended|no whole disk|cloud|waits for the sun|camera is busy", re.I)


def find_gaps(day: str, rows, rec_uts, every_min: float) -> list[str]:
    """Stretches of a Sun watch with no recording for more than twice ``every_min`` (so a missed stretch,
    such as a meridian flip miss, is never hidden behind "Gaps and warnings: None"). ``rows``: the
    timeline's (sort key, UT, local, text); the watch runs from its first "Sun watch:" note to its last.
    ``rec_uts``: the recordings' UT times. Each gap names its cause when the timeline has one in that stretch."""
    watch = [r for r in rows if r[3].startswith("Sun watch:")]
    if not watch or every_min <= 0:
        return []
    start, end = watch[0][0], watch[-1][0]
    recs = sorted(w[0] for w in (_when(u, day) for u in rec_uts if u) if w and start <= w[0] <= end)
    marks = [start] + recs + [end]
    limit = 2 * every_min * 60
    out = []
    for a, b in zip(marks, marks[1:]):
        ta, tb = dt.datetime.fromisoformat(a), dt.datetime.fromisoformat(b)
        if (tb - ta).total_seconds() <= limit:
            continue
        inside = [r for r in rows if a <= r[0] <= b]
        why = [r for r in inside if _GAP_FAIL.search(r[3])] or [r for r in inside if _GAP_SKY.search(r[3])]
        cause = "; ".join(f"{r[2]} {r[3]}" for r in why[:3]) if why else "no note in that time (cause unknown)"
        la, lb = ta.astimezone().strftime("%H:%M"), tb.astimezone().strftime("%H:%M")
        out.append(f"No recording {la}–{lb} local ({(tb - ta).total_seconds() / 60:.0f} min) while the Sun watch "
                   f"ran (the limit is {limit / 60:.0f} min): {cause}.")
    return out


def measure(ser: Path) -> dict:
    """One recording: size, frames, clear frames, spot depth (whole disk only), orientation. Frames are read one at a
    time from the memory-mapped file (the Pis have 2 GB)."""
    name = ser.name
    try:
        orient = json.loads(ser.with_name(name + ".orientation.json").read_text())
    except (OSError, ValueError):
        orient = {}
    row = {"name": name, "path": ser, "box": name.startswith("spot_"), "prom": name.startswith("prom_"), "orient": orient if isinstance(orient, dict) else {},
           "mb": round(ser.stat().st_size / 1e6), "frames": 0, "w": 0, "h": 0,
           "sharpened": ser.with_name(ser.stem + "_sharp.png").is_file(), "ut": ut_of(name)}
    try:
        data, col, _depth, t0 = sunreport.read_ser(ser)
        n, row["h"], row["w"] = (int(v) for v in data.shape)
        row["frames"] = n
        if not row["ut"] and t0:
            row["ut"] = t0.strftime("%H:%M:%S")
        step = max(1, -(-n // CLEAR_READ_MAX))
        idx = list(range(0, n, step))
        clear = sunreport.clear_frames(data, idx)
        row["clear"] = len(clear) if step == 1 else min(n, round(len(clear) / len(idx) * n))
        if clear and not row["box"] and not row["prom"]:   # a prominence recording's disk is overexposed
            best = max((sunreport.luminance(data[i], col) for i in clear[::max(1, 10 // step)]),
                       key=sunreport.sharpness)
            sp = solar.darkest_spot(best)
            row["depth"] = round(sp[2], 3) if sp else None
        del data
    except Exception as exc:  # noqa: BLE001 - the log says so
        row["error"] = str(exc)[:200]
    return row


def aavso_state(reports, day: str) -> dict:
    """The day's AAVSO state from the AAVSO helper (sunreport.SunReports), as ``SunLog(aavso=...)`` wants it:
    {"eyepiece": [the day's eyepiece drafts], "csv": [the day's confirmed CSV rows], "error": ""}."""
    out = {"eyepiece": [], "csv": [], "error": ""}
    try:
        for d in reports.eyepiece():
            if str(d.get("time_utc", "")).startswith(day):
                out["eyepiece"].append(reports.draft(d["stem"]))
        try:
            text = reports.csv()
        except ValueError:   # nothing confirmed yet: an empty list, not a fault
            text = ""
        out["csv"] = [ln for ln in text.splitlines() if ln.startswith(day)]
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
    return out


# ------------------------------------------------------------------ the page's look
CSS = """
:root { --bg:#f6f7f8; --surface:#fff; --fg:#1d2228; --muted:#5b6570; --rule:#d9dde2; --accent:#9a6a00;
  --accent-bg:#fbf3df; --ok:#2f7a4a; --warn:#a15c00; --bad:#a3322b;
  --display:"IBM Plex Sans Condensed","Arial Narrow",Arial,sans-serif; --body:"IBM Plex Sans",-apple-system,"Segoe UI",Arial,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#14181c; --surface:#1b2026; --fg:#e4e7ea;
  --muted:#9aa4ae; --rule:#2d343c; --accent:#e0a83a; --accent-bg:#2a2414; --ok:#6cc08b; --warn:#e3a14a; --bad:#e2766d; color-scheme:dark; } }
:root[data-theme="dark"] { --bg:#14181c; --surface:#1b2026; --fg:#e4e7ea; --muted:#9aa4ae; --rule:#2d343c; --accent:#e0a83a;
  --accent-bg:#2a2414; --ok:#6cc08b; --warn:#e3a14a; --bad:#e2766d; color-scheme:dark; }
body { background:var(--bg); color:var(--fg); font:15px/1.6 var(--body); margin:0; }
main { max-width:960px; margin:0 auto; padding-block:28px 64px; padding-left:max(16px, env(safe-area-inset-left, 0px));
  padding-right:max(16px, env(safe-area-inset-right, 0px)); display:grid; gap:34px; }
header { display:grid; gap:6px; border-bottom:2px solid var(--fg); padding-bottom:16px; }
.eyebrow { font:500 12px/1 var(--mono); letter-spacing:.08em; text-transform:uppercase; color:var(--accent); }
h1 { font:600 34px/1.15 var(--display); margin:0; text-wrap:balance; }
h2 { font:600 21px/1.2 var(--display); margin:0 0 10px; }
p, li { max-width:70ch; } p { margin:0 0 10px; } ul { margin:0 0 10px; padding-left:20px; }
.sub { color:var(--muted); } section { min-width:0; }
dl { display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:10px 24px; margin:0; }
dl div { border-top:1px solid var(--rule); padding-top:6px; min-width:0; }
dt { font:500 11px/1.3 var(--mono); letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }
dd { margin:2px 0 0; font-variant-numeric:tabular-nums; }
.scroll { overflow-x:auto; border:1px solid var(--rule); background:var(--surface); }
table { border-collapse:collapse; width:100%; font:13px/1.45 var(--mono); font-variant-numeric:tabular-nums; }
th, td { text-align:left; padding:6px 10px; border-bottom:1px solid var(--rule); vertical-align:top; white-space:nowrap; }
td.wrap { white-space:normal; min-width:200px; font-family:var(--body); }
th { font-weight:500; font-size:11px; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); background:var(--bg); }
.tag { font-size:11px; padding:1px 7px; border-radius:9px; border:1px solid currentColor; }
.ok { color:var(--ok); } .warn { color:var(--warn); } .bad { color:var(--bad); }
.pair { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:16px; }
figure { margin:0; min-width:0; } figure img { width:100%; display:block; background:#000; }
figcaption { font-size:13px; color:var(--muted); margin-top:6px; }
.note { background:var(--accent-bg); border-left:3px solid var(--accent); padding:10px 14px; }
.note p:last-child { margin:0; }
pre { font:13px/1.5 var(--mono); background:var(--surface); border:1px solid var(--rule); padding:10px 12px; overflow-x:auto; }
code { font:13px var(--mono); }
"""


@dataclass
class Job:
    state: str = "idle"   # idle | working | done | failed
    day: str = ""
    step: str = ""
    error: str = ""
    file: str = ""
    started: float = 0.0
    finished: float = 0.0


class SunLog:
    """Builds the day's Sun log on the rig.

    ``info()``: what the app knows now, any key may be missing: {"version", "solar": solar status, "rotator_angle",
    "focuser": {"position", "temperature_c"}, "sunwatch": Sun watch status, "rig": the rig's name}.
    ``events(day)``: the day's timeline as (UTC "HH:MM:SS" or ISO, text) pairs. ``aavso(day)``: the day's AAVSO
    state (see ``aavso_state``). ``fetch(url, timeout) -> bytes``: the web (SDO), injectable for tests.
    """

    def __init__(self, data_dir: Path, info: Callable[[], dict],
                 events: Callable[[str], list[tuple[str, str]]] | None = None,
                 aavso: Callable[[str], dict] | None = None, fetch: Fetch = _fetch,
                 clock: Callable[[], float] = time.time) -> None:
        self.data_dir = Path(data_dir)
        self.info, self.events, self.aavso, self.fetch, self.clock = info, events, aavso, fetch, clock
        self.log_dir = self.data_dir / "Sun" / "SunLogs"
        self.sdo_dir = self.log_dir / ".sdo"     # SDO's pictures kept for a rebuild offline (hidden from the gallery)
        self.job = Job()
        self._lock = threading.Lock()
        # told of each finished or failed log (the phone alert with a link):
        # on_report(day, path or None, summary, updated, error)
        self.on_report: Callable[..., None] | None = None
        self.last_summary = ""

    # ------------------------------------------------------------------ the job
    def status(self) -> dict:
        return dict(self.job.__dict__)

    def start(self, day: str, sdo: bool = True) -> dict:
        dt.date.fromisoformat(day)   # ValueError: not a day
        with self._lock:
            if self.job.state == "working":
                raise ValueError("a Sun log is being built: wait for it")
            self.job = Job("working", day, "reading the recordings", started=self.clock())
        threading.Thread(target=self._run, args=(day, sdo), name="sunlog", daemon=True).start()
        return self.status()

    def _run(self, day: str, sdo: bool) -> None:
        p, err, updated = None, "", False
        try:
            updated = self.path_for(day).is_file()
            p = self.build(day, sdo)
            self.job.file = str(p.relative_to(self.data_dir)) if p.is_relative_to(self.data_dir) else p.name
            self.job.state, self.job.step = "done", f"saved {p.name}"
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.job.state, self.job.error = "failed", str(exc)
            err = str(exc)
        finally:
            self.job.finished = self.clock()
        if self.on_report is not None:
            try:
                self.on_report(day, p, self.last_summary if p else "", updated, err)
            except Exception:  # noqa: BLE001 - an alert never fails the log
                pass

    def _step(self, text: str) -> None:
        if self.job.state == "working":
            self.job.step = text

    # ------------------------------------------------------------------ where things are
    def path_for(self, day: str) -> Path:
        """Where the day's log goes: SunLog-<day>.html, or beside a hand-written one as SunLog-<day>-auto.html."""
        out = self.log_dir / f"SunLog-{day}.html"
        try:
            if out.is_file() and MARK not in out.read_text(errors="replace"):
                return self.log_dir / f"SunLog-{day}-auto.html"   # never over a log written by hand
        except OSError:
            return self.log_dir / f"SunLog-{day}-auto.html"
        return out

    def recording_files(self, day: str) -> list[Path]:
        found = []
        for root in REC_FOLDERS:
            d = self.data_dir / root / day
            if d.is_dir():
                from . import squeeze  # noqa: PLC0415 - recordings kept compressed too, by their own names
                found += [p for p in squeeze.originals(d, "*.ser") if p.name.startswith(("sun_", "spot_", "prom_"))]
        return sorted(found, key=lambda p: (ut_of(p.name) or "99", p.name))

    def has_log(self, day: str) -> bool:
        return any((self.log_dir / f"SunLog-{day}{x}.html").is_file() for x in ("", "-auto"))

    def missing(self, today: str, days_back: int = 7, since: str = CATCHUP_FROM) -> list[str]:
        """A report after every completed session: the days of the last
        ``days_back`` (today included) with Sun recordings and no log, oldest first. A day run by hand (recordings
        from /api/solar/record, a Sun window that ended on an error) is caught here."""
        t = dt.date.fromisoformat(today)
        out = []
        for k in range(days_back, -1, -1):
            day = (t - dt.timedelta(days=k)).isoformat()
            if day >= since and not self.has_log(day) and self.recording_files(day):
                out.append(day)
        return out

    def _rel(self, p: Path) -> str:
        """A file's link from Sun/SunLogs/ (the page's own folder)."""
        try:
            return "../../" + p.relative_to(self.data_dir).as_posix()
        except ValueError:
            return p.name

    # ------------------------------------------------------------------ SDO
    def sdo(self, day: str, ut: str, product: str = "HMIIC") -> tuple[Path | None, str]:
        """SDO's picture nearest ``ut`` that day (kept in Sun/SunLogs/.sdo/<day>, reused offline). ``product``:
        "HMIIC" HMI continuum (white light), "0304" AIA 304 (the chromosphere: the closest to H-alpha)."""
        folder = self.sdo_dir / day
        y, m, d = day.split("-")
        want = int((ut.replace(":", "") or "0")[:4])
        have = sorted(folder.glob(f"{y}{m}{d}_*_1024_{product}.jpg")) if folder.is_dir() else []
        deadline = time.monotonic() + SDO_TIMEOUT_S
        try:
            page = self.fetch(SDO_BROWSE.format(y=y, m=m, d=d), SDO_TIMEOUT_S).decode("utf-8", "replace")
            names = sorted(set(re.findall(rf"{y}{m}{d}_\d{{6}}_1024_{product}\.jpg", page)))
            if not names:
                raise OSError(f"no SDO {product} pictures listed for that day yet")
            best = min(names, key=lambda n: abs(int(n[9:13]) - want))
            target = folder / best
            if not target.is_file():
                left = deadline - time.monotonic()
                if left <= 1:
                    raise TimeoutError("SDO was too slow")
                data = self.fetch(SDO_BROWSE.format(y=y, m=m, d=d) + best, left)
                if data[:3] != b"\xff\xd8\xff":
                    raise OSError("SDO sent something that is not a JPEG")
                folder.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".part")
                tmp.write_bytes(data)
                os.replace(tmp, target)
            return target, ""
        except Exception as exc:  # noqa: BLE001 - offline is normal at the observatory
            why = scrub(str(exc) or type(exc).__name__)[:160]
            if have:
                best = min(have, key=lambda p: abs(int(p.name[9:13]) - want))
                return best, f"SDO could not be reached ({why}); the picture fetched earlier is used"
            return None, f"SDO could not be reached ({why}): no comparison this time"

    # ------------------------------------------------------------------ the page
    def build(self, day: str, sdo: bool = True) -> Path:
        """Build the day's log and write it (atomically); its path."""
        dt.date.fromisoformat(day)
        page = self.render(day, sdo)
        out = self.path_for(day)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        tmp.write_text(page, encoding="utf-8")
        os.chmod(tmp, 0o644)
        os.replace(tmp, out)
        return out

    def _info(self) -> dict:
        try:
            return dict(self.info() or {})
        except Exception:  # noqa: BLE001 - the page copes with nothing
            return {}

    def timeline(self, day: str, sw: dict, recs: list[dict]) -> list[tuple[str, str, str, str]]:
        """(sort key, UT, local, text) for the day: the app's events, the Sun watch's notes and focus log, and each
        recording's own time when no event names it."""
        raw: list[tuple[str, str]] = []
        if self.events:
            try:
                raw += [(str(a), str(b)) for a, b, *_ in (self.events(day) or [])]
            except Exception as exc:  # noqa: BLE001
                raw.append((f"{day}T00:00:00Z", f"(the day's events could not be read: {exc})"))
        for x in sw.get("log") or []:
            if _local_day(x.get("utc", "")) == day:
                raw.append((x["utc"], f"Sun watch: {x.get('text', '')}"))
        names = {"start": "watch start (focus as set)", "refocus": "refocused", "failed": "refocus failed"}
        for f in sw.get("focus_log") or []:
            if _local_day(f.get("utc", "")) == day:
                raw.append((f["utc"], f"focus: {names.get(f.get('kind'), f.get('kind'))}, position {f.get('position')}"))
        rows = set()
        for stamp, text in raw:
            w = _when(stamp, day)
            if w:
                rows.add((*w, scrub(text)))
        said = " ".join(t for *_x, t in rows)
        for r in recs:
            if r["ut"] and r["name"] not in said and Path(r["name"]).stem not in said:
                w = _when(r["ut"], day)
                if w:
                    rows.add((*w, f"recorded {r['name']} ({r['frames']} frames)"))
        return sorted(rows)

    def last_focus(self, day: str, sw: dict, timeline) -> str | None:
        """UT ("HH:MM:SS") of the day's last successful focus: a refocus in the Sun watch's focus log, or an event that
        says so ("focus: done ...", "refocused ..."). None when there was none."""
        done = []
        for f in sw.get("focus_log") or []:
            if f.get("kind") == "refocus" and _local_day(f.get("utc", "")) == day:
                w = _when(f["utc"], day)
                if w:
                    done.append(w[1])
        done += [ut for _k, ut, _l, text in timeline if FOCUS_DONE.match(text)]
        return max(done) if done else None

    def render(self, day: str, use_sdo: bool = True) -> str:
        info = self._info()
        sol = info.get("solar") or {}
        sw = info.get("sunwatch") or {}
        foc = info.get("focuser") or {}
        rot = info.get("rotator_angle")
        ver = info.get("version")
        rig = info.get("rig") or ""

        recs = []
        files = self.recording_files(day)
        for i, p in enumerate(files, 1):
            self._step(f"measuring recording {i} of {len(files)}")
            recs.append(measure(p))
        disks = [r for r in recs if not r["box"] and not r.get("prom")]
        boxes = [r for r in recs if r["box"]]
        self._step("the timeline")
        tl_rows = self.timeline(day, sw, recs)
        focus_ut = self.last_focus(day, sw, tl_rows)
        focus_log = [f for f in (sw.get("focus_log") or []) if _local_day(f.get("utc", "")) == day]

        good = [r for r in disks if r.get("clear") and r["clear"] >= 0.3 * r["frames"] and r.get("depth")]
        # the refocused recordings come first: the best is picked among those made after the day's last good focus
        refocused = [r for r in good if focus_ut and r["ut"] > focus_ut]
        pool = refocused or good
        best = max(pool, key=lambda r: r["depth"] * (r["clear"] / r["frames"]) ** 0.5) if pool else \
            (disks[0] if disks else None)   # sharp spots and a clear sky both count
        best_why = (f"picked among the {len(refocused)} clear recordings made after the focus at {focus_ut} UT"
                    if refocused else "no clear recording after a good focus; picked among all clear recordings"
                    if focus_ut and good else "no good focus recorded today; picked among all clear recordings"
                    if good else "no clear recording with a spot; the first whole-disk recording is shown")

        pic, pic_note, best_orient = None, "", None
        if best:
            self._step("stacking the best recording")
            try:
                img, _t0, used, _n = sunreport.stack(best["path"])
                best_orient = solarsharp.orientation_of(best["path"])
                img = solarsharp.north_up(img, best_orient)
                pic = page_picture(img)
                del img
            except Exception as exc:  # noqa: BLE001 - the log says so
                pic_note = f"The best recording could not be stacked: {exc}"

        sdo_pic, sdo_note, check, groups, sdo_only = None, "", None, [], []
        if pic is not None:
            ours, _ = blobs(pic.convert("L"), 0.9, 0.95)
            groups = ours
            if not use_sdo:
                sdo_note = "SDO comparison turned off for this log"
            else:
                self._step("SDO's picture")
                sdo_pic, sdo_note = self.sdo(day, best["ut"])
                if sdo_pic:
                    from PIL import Image  # noqa: PLC0415
                    try:
                        with Image.open(sdo_pic) as im:
                            theirs, _ = blobs(im.convert("L"), 0.8, 0.99)
                    except Exception as exc:  # noqa: BLE001
                        theirs, sdo_pic, sdo_note = [], None, f"SDO's picture could not be read ({exc})"
                    check = check_against_sdo(ours, theirs)
                    if check:
                        a = np.array([(x, y) for x, y, *_ in ours])
                        if check["mirrored"]:
                            a = a * [-1, 1]
                        p = a @ turn_matrix(check["turn_deg"])
                        for x, y, *_ in theirs:
                            if np.sqrt(((p - [x, y]) ** 2).sum(1)).min() > 0.08:
                                sdo_only.append((x, y))

        # spot groups alone cannot settle an H-alpha picture with one
        # or two groups. The whole disk's texture is laid on SDO's AIA 304 (chromosphere, like
        # H-alpha) and on HMI's continuum, at every turn, mirrored and not; the clearer of the two is reported
        tex, tex_product = None, ""
        if pic is not None and use_sdo:
            for prod, label in (("0304", "AIA 304"), ("HMIIC", "HMI continuum")):
                self._step(f"SDO's {label} picture")
                sp = sdo_pic if prod == "HMIIC" and sdo_pic else self.sdo(day, best["ut"], prod)[0]
                t = texture_check(pic, sp) if sp else None
                if t and (tex is None or t["as_is_below"] + t["margin"] > tex["as_is_below"] + tex["margin"]):
                    tex, tex_product = t, label

        self._step("the AAVSO state")
        av = {"eyepiece": [], "csv": [], "error": ""}
        if self.aavso:
            try:
                av.update(self.aavso(day) or {})
            except Exception as exc:  # noqa: BLE001
                av["error"] = str(exc)
        self._step("writing the page")
        return self._page(day, info=dict(sol=sol, sw=sw, foc=foc, rot=rot, ver=ver, rig=rig), recs=recs, disks=disks,
                          boxes=boxes, tl_rows=tl_rows, focus_log=focus_log, best=best, best_why=best_why, pic=pic,
                          pic_note=pic_note, best_orient=best_orient, sdo_pic=sdo_pic, sdo_note=sdo_note, check=check,
                          groups=groups, sdo_only=sdo_only, av=av, tex=tex, tex_product=tex_product)

    def _page(self, day, info, recs, disks, boxes, tl_rows, focus_log, best, best_why, pic, pic_note, best_orient,
              sdo_pic, sdo_note, check, groups, sdo_only, av, tex=None, tex_product="") -> str:
        sol, sw, foc, rot, ver, rig = (info[k] for k in ("sol", "sw", "foc", "rot", "ver", "rig"))
        first = min((r["ut"] for r in recs if r["ut"]), default="")
        last = max((r["ut"] for r in recs if r["ut"]), default="")
        total_mb = sum(r.get("mb", 0) for r in recs)
        clear_rows = [r for r in disks if sky_of(r) == "clear"]
        temp = foc.get("temperature_c")
        temp_txt = f"{temp * 9 / 5 + 32:.0f} °F at the focuser when this log was made" if temp is not None else "not read"
        orient_src = sorted({str(r["orient"].get("source") or "none") for r in disks})
        unchecked = [r for r in disks if r["orient"] and r["orient"].get("checked") is not True]
        no_orient = [r for r in disks if not r["orient"]]
        tel = str(sol.get("telescope") or "")
        halpha = any(w in tel.lower() for w in ("lunt", "h-alpha", "halpha", "h alpha", "coronado", "daystar"))
        exp_ms = (sw.get("settings") or {}).get("video_exposure_ms") or (sol.get("defaults") or {}).get("exposure_ms")
        gain = (sol.get("defaults") or {}).get("gain")
        stack_tifs = [p for p in ([best["path"].with_name(best["path"].stem + x) for x in ("_stack.tif", "_sharp.tif")]
                                  if best else []) if p.is_file()]

        # rather than repeat the full SDO source string per row: the day's usual
        # source is said once in the summary; a row names its source only when it differs
        srcs = [str(r["orient"].get("source") or "") for r in recs if r.get("orient")]
        usual_src = max(set(srcs), key=srcs.count) if srcs else ""

        def orient_cell(r):
            o = r["orient"]
            if not o:
                return '<span class="bad">none</span>'
            src = str(o.get("source") or "")
            txt = (f"{e(o.get('rotate_deg'))}°{' mirrored' if o.get('mirrored') else ''}"
                   + (f" · {e(scrub(src))}" if src and src != usual_src else ""))
            if o.get("checked") is True:
                return f'<span class="ok">{txt} ✓</span>'
            if o.get("checked") is False:
                return f'<span class="warn">{txt} (not checked on the Sun)</span>'
            return txt

        # prominence recordings (prom_<time>.ser, the limb overexposed after a
        # disk recording) listed and paired with the disk recording just before each
        proms = [r for r in recs if r.get("prom")]
        pair_of: dict[str, str] = {}
        for pr in proms:
            before = [d for d in disks if d["ut"] and pr["ut"] and d["ut"] <= pr["ut"]]
            if before:
                d = max(before, key=lambda x: x["ut"])
                pair_of[pr["name"]], pair_of[d["name"]] = d["ut"], pr["ut"]

        def prom_note(r):
            other = pair_of.get(r["name"])
            if r.get("prom"):
                return "prominences (limb overexposed)" + (f", with the disk at {e(other)} UT" if other else "") + "; "
            return f"prominences at {e(other)} UT; " if other else ""

        def sky_tag(r):
            s = sky_of(r)
            return f"<span class='tag {'ok' if s == 'clear' else 'warn' if s == 'thin cloud' else 'bad'}'>{s}</span>"

        rows = "\n".join(
            f"<tr><td>{e(r['ut'])}</td><td>{r['frames']} · {r['w']}×{r['h']}</td>"
            f"<td>{e(r.get('clear', '?'))} / {r['frames']}</td><td>{r.get('depth') if r.get('depth') is not None else '–'}</td>"
            f"<td>{sky_tag(r)}</td><td>{orient_cell(r)}</td><td class='wrap'>{'<b>best</b>; ' if r is best else ''}"
            f"{'spot box; ' if r['box'] else ''}"
            f"{prom_note(r)}"
            f"{'sharpened' if r['sharpened'] else ''}{e(scrub(r.get('error', '')))}</td></tr>"
            for r in recs)
        tl = "\n".join(f"<tr><td>{ut}</td><td>{loc}</td><td class='wrap'>{e(text)}</td></tr>"
                       for _k, ut, loc, text in tl_rows) \
            or "<tr><td colspan='3' class='wrap'>No events recorded for this day.</td></tr>"

        def zone(x, y):
            return "C" if (x * x + y * y) ** 0.5 < 0.5 else ("N" if y < 0 else "S")
        grows = "\n".join(
            f"<tr><td>{i}</td><td>{(x * x + y * y) ** 0.5:.2f} R</td><td>{'east' if x < 0 else 'west'}, "
            f"{'north' if y < 0 else 'south'} of centre</td><td>{px}</td><td>{zone(x, y)} (approx.)</td></tr>"
            for i, (x, y, px, _d) in enumerate(sorted(groups, key=lambda g: -g[2]), 1))
        grows += "".join(f"<tr><td>SDO</td><td>{(x * x + y * y) ** 0.5:.2f} R</td><td>{'east' if x < 0 else 'west'}, "
                         f"{'north' if y < 0 else 'south'} of centre</td><td>not seen by us</td><td>{zone(x, y)} (approx.)</td></tr>"
                         for x, y in sdo_only)

        if check:
            ok = agrees(check)
            check_html = (f'<p class="{"ok" if ok else "bad"}"><b>{"Orientation agrees with SDO" if ok else "Orientation does NOT agree with SDO"}</b>: '
                          f'laying our groups on SDO\'s needs a turn of {check["turn_deg"]:+.1f}°'
                          f'{", mirrored" if check["mirrored"] else ""}, scatter {check["rms"]:.3f} disk radii'
                          f'{"" if ok else ". Check the rotator and the orientation source before trusting zones"}.</p>')
        elif sdo_pic:
            check_html = '<p class="warn">Too few groups to check the orientation against SDO (needs two or more on both).</p>'
        else:
            check_html = ""
        if tex:
            v = texture_verdict(tex)
            check_html += (f'<p class="{ {"agrees": "ok", "wrong": "bad"}.get(v, "warn") }"><b>Whole-disk texture against '
                           f'SDO {e(tex_product)}</b>: best with a turn of {tex["turn_deg"]:+.0f}°'
                           f'{", mirrored" if tex["mirrored"] else ", not mirrored"} (as it is: {tex["as_is_below"]:.1f} '
                           f'below the best; mirror margin {tex["margin"]:.1f}). '
                           + {"agrees": "The orientation agrees.",
                              "wrong": "The orientation looks WRONG: the pictures and zones of this log may be turned "
                                       "or mirrored."}.get(v, "Not clear enough to judge (too little texture or too "
                                                              "close a call): check by eye against SDO.") + '</p>')

        if av.get("eyepiece"):
            ep = []
            for d in av["eyepiece"]:
                g = [x for x in d.get("groups", []) if x.get("kept", True)]
                ep.append(f"<li>{e(d.get('time_utc'))} UT: {len(g)} groups typed, seeing {e(d.get('seeing') or '?')}, "
                          f"{'<span class=ok>confirmed</span>' if d.get('confirmed') else '<span class=warn>not confirmed yet</span>'}</li>")
            av_html = "<ul>" + "".join(ep) + "</ul>"
            if av.get("csv"):
                av_html += ("<p>Ready for you to upload at AAVSO (AstroCave never submits):</p><pre>"
                            "time_utc,groups,sunspots,ng,ns,cg,cs,sg,ss,seeing\n" + e("\n".join(av["csv"])) + "</pre>")
            verdict = '<span class="ok"><b>Eyepiece count recorded.</b></span>'
        else:
            av_html = ("<p>No eyepiece count was entered for this day. AAVSO's sunspot number takes counts made by eye at "
                       "the eyepiece only, so these recordings cannot be submitted. To submit next time: count at the eyepiece "
                       "with the white-light filter, then \"＋ New eyepiece count (now)\" in the AAVSO section, confirm, and "
                       "rebuild this log.</p>")
            verdict = '<span class="bad"><b>Not submittable</b></span>'
        if av.get("error"):
            av_html += f'<p class="warn">The AAVSO helper could not be read: {e(scrub(av["error"]))}</p>'

        # the _prom.png pictures in the log: the prominences recorded with
        # the best disk (else the first clear prominence set), stacked, the limb brought up (the disk left white), turned
        # north up like the disk; nothing drawn on it
        prom_pic, prom_rec = None, None
        if proms:
            want = pair_of.get(best["name"]) if best else None
            prom_rec = next((r for r in proms if want and r["ut"] == want), None) or \
                next((r for r in proms if r.get("clear")), proms[0])
            self._step("stacking the prominences")
            try:
                img, _t0, _used, _n = sunreport.stack(prom_rec["path"])
                img = solarsharp.north_up(img, solarsharp.orientation_of(prom_rec["path"]))
                prom_pic = prom_picture(img)
                del img
            except Exception as exc:  # noqa: BLE001 - the log says so
                pic_note = (pic_note + " " if pic_note else "") + f"The prominence recording could not be stacked: {exc}"

        figs = ""
        if pic is not None:
            turned = ("turned solar north up, east left, from the recording's own orientation" if best_orient
                      else "not turned (the recording has no orientation): as the camera saw it")
            tifs = (" 16-bit TIFs from Sharpen: " + ", ".join(f'<a href="{e(self._rel(t))}">{e(t.name)}</a>' for t in stack_tifs)
                    + ".") if stack_tifs else ""
            figs += (f'<figure><img src="{data_uri(pic)}" alt="Our best whole-disk stack"><figcaption>'
                     f'AstroCave, {e(best["ut"])} UT: plain stack of the sharpest clear frames, {turned}. Not sharpened, '
                     f'no marks; the sensor\'s colour pattern smoothed and the brightness set for this page.{tifs}'
                     f'</figcaption></figure>')
        if prom_pic is not None:
            figs += (f'<figure><img src="{data_uri(prom_pic)}" alt="Prominences at the limb"><figcaption>'
                     f'AstroCave, {e(prom_rec["ut"])} UT: prominences, a plain stack of the sharpest frames with the limb '
                     f'brought up (the disk left white), turned solar north up like the disk. No marks.</figcaption></figure>')
        if sdo_pic:
            figs += (f'<figure><img src="{data_uri(sdo_pic)}" alt="SDO HMI continuum"><figcaption>SDO/HMI continuum, '
                     f'{sdo_pic.name[9:11]}:{sdo_pic.name[11:13]} UT (NASA/SDO and the HMI science team). Solar north up, '
                     f'east left.</figcaption></figure>')

        gaps = []
        if not recs:
            gaps.append("No recordings were found on the rig for this day.")
        try:
            gaps += find_gaps(day, tl_rows, [r["ut"] for r in recs if not r["box"]],
                              float((sw.get("settings") or {}).get("every_min") or 10.0))
        except Exception as exc:  # noqa: BLE001 - the log says so
            gaps.append(f"The watch's gaps could not be worked out: {exc}")
        gaps += [f"{r['name']}: {scrub(r['error'])}" for r in recs if r.get("error")]
        if no_orient:
            gaps.append(f"{len(no_orient)} recording(s) have no orientation: their pictures stay as the camera saw them.")
        if unchecked:
            gaps.append(f"{len(unchecked)} recording(s) were oriented without a check on the Sun that session "
                        f"({', '.join(sorted({scrub(r['orient'].get('source')) for r in unchecked}))})"
                        + ("; the SDO comparison confirms the orientation." if agrees(check) else
                           ": treat their zones with care until the orientation is confirmed."))
        if sdo_note:
            gaps.append(sdo_note)
        if pic_note:
            gaps.append(scrub(pic_note))
        elif pic is None and best:
            gaps.append("The best recording's north-up picture could not be made.")
        gaps_html = "".join(f"<li>{e(g)}</li>" for g in gaps) or "<li>None.</li>"
        n_gap = sum(1 for g in gaps if g.startswith("No recording "))
        self.last_summary = (f"{len(disks)} whole-disk recording(s), {len(clear_rows)} clear"
                             + (f", {len(boxes)} spot box" if boxes else "")
                             + (f"; {n_gap} gap(s) while watching" if n_gap else "; no gaps while watching"))

        if focus_log:
            names = {"start": "watch start (focus as set)", "refocus": "refocused", "failed": "refocus failed"}
            frows = "".join(
                f"<tr><td>{e(str(f.get('utc', ''))[11:19])}</td><td>{e(names.get(f.get('kind'), f.get('kind')))}</td>"
                f"<td>{e(f.get('position'))}</td><td>{'' if f.get('temperature_f') is None else e(f['temperature_f']) + ' °F'}</td>"
                f"<td class='wrap'>{e(scrub(f.get('why', '')))}</td></tr>" for f in focus_log)
            focus_html = ("<section><h2>Focus during the Sun watch</h2><div class=\"scroll\"><table><tr><th>UT</th><th>What</th>"
                          f"<th>Position</th><th>Focuser</th><th>Why</th></tr>{frows}</table></div><p class=\"sub\">The watch "
                          "refocuses between sessions (never during a recording) when the focuser's temperature has moved "
                          "the set amount since the last focus.</p></section>")
        else:
            focus_html = ""

        built = dt.datetime.fromtimestamp(self.clock()).strftime("%d %b %Y %H:%M")
        rig_txt = f" · {e(scrub(rig))}" if rig else ""
        light = "solar H-alpha" if halpha else "solar white light"
        exp_txt = f"{exp_ms} ms" if exp_ms is not None else "–"
        gain_txt = f", gain {gain}" if gain is not None else ""
        rot_txt = f"{float(rot):.2f}°" if isinstance(rot, (int, float)) else "–"
        best_txt = (f"{e(best['ut'])} UT" + (f", spot depth {best.get('depth')}" if best.get("depth") else "")
                    + f" ({e(best_why)})") if best else "–"
        tif_li = ("<li>16-bit TIFs of the best recording (Gallery › Sun): " + ", ".join(f"<code>{e(t.name)}</code>" for t in stack_tifs)
                  + ".</li>") if stack_tifs else ""
        sdo_li = f"<li>SDO picture: kept on the rig for a rebuild offline (<code>Sun/SunLogs/.sdo/{day}/{e(sdo_pic.name)}</code>).</li>" \
            if sdo_pic else ""
        scale = sol.get("pixel_scale")

        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sun Log {fmt_day(day)}</title>
{MARK}
<!-- no web fonts (no outside sites): IBM Plex when installed, else the system's -->
<style>{CSS}</style></head>
<body><main>
<header>
  <span class="eyebrow">AstroCave{rig_txt} · {light}</span>
  <h1>Sun Log {fmt_day(day)}</h1>
  <span class="sub">{dt.date.fromisoformat(day).strftime('%A')} {fmt_day(day)}, recordings {first or '–'}–{last or '–'} UT.
  Built on the rig by AstroCave on {built} (local time). Rebuild it after an eyepiece count is entered and the log
  carries it.</span>
</header>

<section><h2>Summary</h2><dl>
  <div><dt>Recordings</dt><dd>{len(disks)} whole-disk, {len(boxes)} spot box, {len(proms)} prominence; {sum(r['frames'] for r in recs)} frames, about {total_mb / 1000:.1f} GB</dd></div>
  <div><dt>Sky</dt><dd>{len(clear_rows)} of {len(disks)} whole-disk recordings fully clear</dd></div>
  <div><dt>Best recording</dt><dd>{best_txt}</dd></div>
  <div><dt>Groups seen</dt><dd>{len(groups)} in our picture (a guide){f"; SDO shows {len(sdo_only)} more" if sdo_only else ''}</dd></div>
  <div><dt>Orientation</dt><dd>{e(', '.join(scrub(s) for s in orient_src))}{'; checked against SDO' if check else ''}</dd></div>
  <div><dt>AAVSO</dt><dd>{verdict}</dd></div>
</dl></section>

<section><h2>Equipment and settings</h2><dl>
  <div><dt>Telescope</dt><dd>{e(tel or '–')}, {e(sol.get('focal_mm') or '–')} mm</dd></div>
  <div><dt>Camera</dt><dd>{e(sol.get('camera') or '–')}{f", {e(scale)}″ per pixel" if scale else ''}</dd></div>
  <div><dt>Exposure</dt><dd>{exp_txt}{gain_txt} (the Sun watch's setting)</dd></div>
  <div><dt>Mount</dt><dd>{e(sol.get('mount_model') or '–')}, solar tracking</dd></div>
  <div><dt>Rotator</dt><dd>{rot_txt} (when this log was made)</dd></div>
  <div><dt>Focuser</dt><dd>{e(foc.get('position') if foc.get('position') is not None else '–')} (when this log was made)</dd></div>
  <div><dt>Temperature</dt><dd>{temp_txt}</dd></div>
  <div><dt>Software</dt><dd>AstroCave {e(ver or '–')}</dd></div>
</dl></section>

<section><h2>Timeline</h2><div class="scroll"><table><tr><th>UT</th><th>Local</th><th>Event</th></tr>
{tl}</table></div></section>

<section><h2>Recordings</h2>
<p class="sub">Clear frames: frames whose disk is at least 85 % as bright as the brightest frame's. Spot depth: how much
darker the biggest spot's core is than the Sun round it, on the sharpest clear frame (rises with focus and steady air).</p>
<div class="scroll"><table><tr><th>UT</th><th>Frames</th><th>Clear</th><th>Spot depth</th><th>Sky</th><th>Orientation</th><th>Notes</th></tr>
{rows or "<tr><td colspan='7' class='wrap'>None.</td></tr>"}</table></div></section>

<section><h2>The Sun{f" at {e(best['ut'])} UT" if best else ''}{', beside SDO' if sdo_pic else ''}</h2>
<div class="pair">{figs or '<p class="sub">No picture.</p>'}</div>
{check_html}</section>

{focus_html}
<section><h2>Sunspot groups (a guide)</h2>
<div class="scroll"><table><tr><th>Group</th><th>From centre</th><th>Where</th><th>Size (px)</th><th>Zone</th></tr>
{grows or "<tr><td colspan='5' class='wrap'>None found.</td></tr>"}</table></div>
<p class="sub">Found by software on the north-up picture: a guide for the eyepiece, never a count for AAVSO. Zones: C
within half the radius of the centre, else N or S by position (approximate: the Sun's tilt is not allowed for).</p></section>

<section><h2>AAVSO</h2><div class="note">{av_html}</div></section>

<section><h2>Gaps and warnings</h2><ul>{gaps_html}</ul></section>

<section><h2>Where the files are</h2><ul>
<li>Recordings: <code>Sun/{day}/</code> on the rig's data drive (Gallery › Sun), each with its <code>.orientation.json</code>; sharpened and stacked pictures beside them.</li>
{tif_li}
{sdo_li}
<li>This log: <code>Sun/SunLogs/</code> on the rig (📰 Reports).</li>
</ul></section>
</main></body></html>
"""
