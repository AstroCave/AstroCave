"""Usable hours per object, what is stacked already, and what a deeper multi-session picture would add.

Lessons built in:
  - an ASIAIR-format folder can hold many exposures twice (Live/ and Autorun/, same time stamp): M 31 had 403 of 806 as copies; one
    copy per object and time stamp is counted, or a stack fakes depth;
  - one object can sit under several folder names ("Markarians Chain" and "Markarian's Chain"): names are matched
    without case, spaces or punctuation, plus the aliases given;
  - frames at another gain (50, -25) do not match the calibration library: only the gains asked for count;
  - dual-band and broadband filters are never mixed in one picture (a design rule): broadband and dual-band are
    separate families, each its own proposal;
  - a group too small to help (under min_frames) is left out and named, never silently dropped.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

DUALBAND = {"antt", "lenhance", "lextreme", "lultimate", "alpt", "duo", "nbz", "dualband"}
STAMP = re.compile(r"(20\d{6}-\d{6})")
# comets and interstellar objects move against the stars: a star-aligned stack smears them (3I/ATLAS on the card)
MOVING = re.compile(r"^\s*(\d+\s*I\b|[CPI]/|\d+P\b)|comet", re.I)
# ASIAIR / AstroCave names: Light_<obj>_<exp>s_Bin1_<filter?>_<camera?>_gain<g>_<stamp>...  (both orders seen)
NAME_EXP = re.compile(r"_(\d+(?:\.\d+)?)s_", re.I)
NAME_GAIN = re.compile(r"_gain(-?\d+)", re.I)
NAME_FILTER = re.compile(r"_(?:2600MC_|Bin\d_)([A-Za-z][A-Za-z/]*?)_(?:2600MC_)?gain", re.I)
NAME_TEMP = re.compile(r"_(-?\d+(?:\.\d+)?)C(?:_|\.)", re.I)


def fnorm(v) -> str:
    """'UV/IR' = 'UVIR', 'L-Pro' = 'lpro'; nothing = 'none'."""
    return "".join(ch for ch in str(v or "").lower() if ch.isalnum()) or "none"


def onorm(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def family(filt: str) -> str:
    return "dualband" if fnorm(filt) in DUALBAND else "broadband"


@dataclass
class Frame:
    path: str
    obj: str
    filter: str
    exposure_s: float
    gain: int
    offset: int
    width: int
    stamp: str
    ra_deg: float | None = None
    dec_deg: float | None = None


def _header(p: Path) -> dict:
    try:
        from astropy.io import fits  # noqa: PLC0415
        h = fits.getheader(p)
        d = {k: h.get(k) for k in ("EXPTIME", "GAIN", "OFFSET", "FILTER", "NAXIS1", "DATE-OBS")}
        d["RA_DEG"], d["DEC_DEG"] = _radec(h)
        return d
    except Exception:  # noqa: BLE001 - an unreadable file is simply not counted
        return {}


def _radec(h) -> tuple:
    """The frame's sky position in degrees (RA/DEC in degrees, or OBJCTRA/OBJCTDEC sexagesimal), or (None, None)."""
    for kr, kd in (("RA", "DEC"), ("OBJCTRA", "OBJCTDEC")):
        if kr in h and kd in h:
            try:
                return float(h[kr]), float(h[kd])
            except (TypeError, ValueError):
                try:
                    r = [float(x) for x in str(h[kr]).replace(":", " ").split()]
                    d = [float(x) for x in str(h[kd]).replace(":", " ").split()]
                    sign = -1 if str(h[kd]).strip().startswith("-") else 1
                    return 15 * (r[0] + r[1] / 60 + r[2] / 3600), sign * (abs(d[0]) + d[1] / 60 + d[2] / 3600)
                except (ValueError, IndexError):
                    pass
    return None, None


def near(a, b, max_deg: float = 0.5) -> bool:
    """Two sky positions within max_deg (small-angle, RA scaled by cos Dec)."""
    import math  # noqa: PLC0415
    if None in (a[0], a[1], b[0], b[1]):
        return False
    dra = (a[0] - b[0] + 180) % 360 - 180
    return math.hypot(dra * math.cos(math.radians((a[1] + b[1]) / 2)), a[1] - b[1]) <= max_deg


def scan(roots: list, aliases: dict | None = None, header=_header) -> list[Frame]:
    """Every light under <root>/**/Light/<object>/ (ASIAIR Autorun/Plan/Live and AstroCave's Autorun), one per
    object and time stamp. Names give exposure, gain, filter and time; one header per folder gives offset and width
    (the same camera writes the same for a folder); a name that says too little is read from its own header."""
    aliases = {onorm(k): v for k, v in (aliases or {}).items()}
    seen: set = set()
    out: list[Frame] = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for light in sorted(root.rglob("Light")):
            if not light.is_dir():
                continue
            for d in sorted(x for x in light.iterdir() if x.is_dir()):
                files = sorted(f for f in d.iterdir() if f.suffix.lower() in (".fit", ".fits")
                               and not f.name.startswith(("Stacked", "._")))
                if not files:
                    continue
                obj = aliases.get(onorm(d.name), d.name)
                first = header(files[0])
                for f in files:
                    m_e, m_g, m_s = NAME_EXP.search(f.name), NAME_GAIN.search(f.name), STAMP.search(f.name)
                    h = first if (m_e and m_g and m_s) else header(f)
                    exp = float(m_e.group(1)) if m_e else float(h.get("EXPTIME") or 0)
                    gain = int(m_g.group(1)) if m_g else int(h.get("GAIN") or -1)
                    stamp = m_s.group(1) if m_s else str(h.get("DATE-OBS") or f.name)
                    m_f = NAME_FILTER.search(f.name)
                    # a complete name without a filter word = no filter (the ASIAIR writes none then)
                    filt = fnorm(m_f.group(1)) if m_f else ("none" if h is first else fnorm(h.get("FILTER")))
                    if filt in ("bin1", "2600mc"):
                        filt = "none"
                    key = (onorm(obj), stamp)
                    if exp <= 0 or key in seen:
                        continue
                    seen.add(key)
                    out.append(Frame(str(f), obj, filt, exp, gain, int(first.get("OFFSET") or -1),
                                     int(first.get("NAXIS1") or 0), stamp, first.get("RA_DEG"), first.get("DEC_DEG")))
    return out


def stacked(nas_work: Path | str | None) -> dict:
    """What is stacked already: per object (normalised) and family, the deepest picture's hours and its file. Read
    from the provenance beside each finished picture (<NAS>/AstroFits/AstroCave/<target>-<date>/.../*.provenance.json)."""
    best: dict = {}
    if not nas_work or not Path(nas_work).is_dir():
        return best
    for p in Path(nas_work).glob("*/pixinsight/process/*.provenance.json"):
        if p.name.startswith("._"):
            continue
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        h = float(d.get("integration_s") or 0) / 3600
        fam = family(d.get("filter") or "")
        for name in {d.get("target") or "", p.parents[2].name.rsplit("-", 1)[0].replace("_", " ")}:
            k = (onorm(name), fam)
            if name and h > best.get(k, {}).get("hours", 0):
                best[k] = {"hours": round(h, 2), "picture": str(p.with_name(str(d.get("final_tif") or ""))),
                           "nas_folder": str(p.parents[2]), "frames": d.get("frames_used"), "target": d.get("target"),
                           "ra_deg": d.get("ra_deg"), "dec_deg": d.get("dec_deg"), "family": fam}
    return best


def propose(frames: list[Frame], done: dict, gains=(100,), min_frames: int = 8, min_add_h: float = 1.0,
            min_add_frac: float = 0.2) -> list[dict]:
    """One proposal per object and family where a multi-session stack adds at least min_add_h hours and
    min_add_frac of what the deepest picture has. Each says its groups, what is left out and why."""
    by: dict = defaultdict(list)
    for f in frames:
        by[(f.obj, family(f.filter))].append(f)
    out = []
    for (obj, fam), fs in sorted(by.items()):
        if MOVING.search(obj):
            continue   # needs a comet-aligned stack, not this one
        groups: dict = defaultdict(list)
        other_gain = 0
        for f in fs:
            if f.gain not in gains:
                other_gain += 1
                continue
            groups[(f.filter, f.exposure_s, f.gain, f.offset, f.width)].append(f)
        use = {k: v for k, v in groups.items() if len(v) >= min_frames}
        small = {k: v for k, v in groups.items() if len(v) < min_frames}
        hours = sum(k[1] * len(v) for k, v in use.items()) / 3600
        have = done.get((onorm(obj), fam), {})
        if not have:   # e.g. "NGC 7510-M52" on the card is "NGC 7510 and M 52" in the Gallery: same sky
            pos = next(((f.ra_deg, f.dec_deg) for f in fs if f.ra_deg is not None), (None, None))
            hits = [v for v in done.values() if v.get("family") == fam and near(pos, (v.get("ra_deg"), v.get("dec_deg")))]
            have = max(hits, key=lambda v: v["hours"]) if hits else {}
        add = hours - have.get("hours", 0)
        if not use or add < min_add_h or add < min_add_frac * have.get("hours", 0):
            continue
        g = [{"filter": k[0], "exposure_s": k[1], "gain": k[2], "offset": k[3], "width": k[4], "frames": len(v),
              "hours": round(k[1] * len(v) / 3600, 2)} for k, v in sorted(use.items(), key=lambda kv: -kv[0][1] * len(kv[1]))]
        left = [f"{len(v)} x {k[1]:g} s {k[0]} (offset {k[3]}): too few to help" for k, v in small.items()]
        if other_gain:
            left.append(f"{other_gain} frames at another gain than {', '.join(map(str, gains))}: no matching calibration")
        pid = hashlib.sha1(f"{onorm(obj)}|{fam}|{sorted((x['filter'], x['exposure_s'], x['frames']) for x in g)}"
                           .encode()).hexdigest()[:10]
        out.append({"id": pid, "object": obj, "family": fam, "filters": sorted({x["filter"] for x in g}),
                    "hours_total": round(hours, 1), "hours_now": have.get("hours", 0), "hours_add": round(add, 1),
                    "now_picture": have.get("picture", ""), "groups": g, "left_out": left,
                    "lights": sorted(f.path for k in use for f in use[k]),
                    "why": (f"{obj}: {hours:.1f} h of {fam} light across {len(g)} groups; the deepest picture has "
                            f"{have.get('hours', 0):.1f} h" + (" (none yet)" if not have else "")
                            + f": a multi-session stack adds {add:.1f} h")})
    return sorted(out, key=lambda p: -p["hours_add"])


def to_dicts(frames: list[Frame]) -> list[dict]:
    return [asdict(f) for f in frames]
