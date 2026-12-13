"""Frames: which ones belong to a target, which night, what filter the header claims, and when they were taken.

Times come from each raw frame's own header (DATE-OBS = shutter open, UTC; EXPTIME): the observation time of a
stack is the exposure-weighted mean of the frames' mid-exposure times. Times taken from a night summary instead of the frames
can be 2.3 h early.

Repeats: some capture programs save one exposure twice under two file names (6 pairs in the
2025 M 31 nights, same DATE-OBS to the microsecond, pixels equal but for a few hot pixels). A repeat would
count the same light twice, so a stack would claim more frames than it has and a limit would read too deep.
Each exposure is used once: the first file of a repeat is kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from .packed import fits, original_name  # frames kept compressed (.fz/.zst) read too
from astropy.time import Time

NAME_TIME = re.compile(r"_(20\d{6}-\d{6})_")
NAME_FILTER = re.compile(r"_2600MC_([A-Za-z][A-Za-z0-9-]*)_gain", re.I)
# filters that leave a colour camera's light a standard CV band (unfiltered, or a UV/IR cut)
CV_FILTERS = {"", "none", "-", "raw", "clear", "l", "lum", "luminance", "uvir", "uv/ir", "uv-ir", "uvircut", "uv-ir-cut"}


@dataclass
class Frame:
    path: Path
    start_jd: float
    exptime_s: float
    filter_header: str
    kind: str                 # "Light" or "Preview"

    @property
    def mid_jd(self) -> float:
        return self.start_jd + self.exptime_s / 172800.0


@dataclass
class Night:
    name: str                 # the local evening date the night began (YYYY-MM-DD)
    frames: list[Frame] = field(default_factory=list)

    @property
    def mid_jd(self) -> float:
        """Exposure-weighted mean of the frames' mid-exposure times (JD, UTC)."""
        w = np.array([f.exptime_s for f in self.frames], float)
        return float(np.average([f.mid_jd for f in self.frames], weights=w))

    @property
    def mid_utc(self) -> str:
        return Time(self.mid_jd, format="jd", scale="utc").iso[:16]

    @property
    def frames_text(self) -> str:
        """'35x300s + 1x180s'"""
        count: dict[float, int] = {}
        for f in self.frames:
            count[f.exptime_s] = count.get(f.exptime_s, 0) + 1
        return " + ".join(f"{n}x{int(e)}s" for e, n in sorted(count.items(), key=lambda kv: -kv[0]))

    @property
    def filters(self) -> set[str]:
        return {f.filter_header for f in self.frames}


def read_frame(p: Path) -> Frame:
    h = fits.getheader(p)
    if "DATE-OBS" not in h or "EXPTIME" not in h:
        raise ValueError(f"{p.name}: no DATE-OBS/EXPTIME in the header")
    filt = str(h.get("FILTER", "") or "").strip()
    if not filt:
        m = NAME_FILTER.search(p.name)
        filt = m.group(1) if m else ""
    return Frame(p, float(Time(h["DATE-OBS"], scale="utc").jd), float(h["EXPTIME"]), filt, p.name.split("_")[0])


def drop_repeats(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """(kept, repeats): files whose header names the same exposure (DATE-OBS and EXPTIME) as an earlier file are
    repeats. Files without those keywords are kept here; read_frame refuses them later."""
    seen: set[tuple[str, float]] = set()
    kept, repeats = [], []
    for p in sorted(paths, key=lambda q: q.name):
        try:
            h = fits.getheader(p)
            key = (str(h["DATE-OBS"]).strip(), float(h["EXPTIME"]))
        except (KeyError, OSError, ValueError):
            kept.append(p)
            continue
        if key in seen:
            repeats.append(p)
        else:
            seen.add(key)
            kept.append(p)
    return kept, repeats


def night_of(name: str) -> str | None:
    """The evening date a frame belongs to, from the local time in its name (noon to noon)."""
    m = NAME_TIME.search(name)
    if not m:
        return None
    t = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
    return str((t - timedelta(hours=12)).date())


def name_variants(target: str) -> set[str]:
    """The ways one catalogue object's name is written in file names: "M 106" and "M106" (one night's
    frames saved as Light_M106_..., the next as "M 106", must not look like one night)."""
    t = target.strip()
    out = {t}
    m = re.match(r"^(M|NGC|IC|Sh2-|SH2-|C|B|Abell|LDN|LBN|vdB|UGC|PGC)\s*(\d.*)$", t, re.I)
    if m:
        out |= {f"{m.group(1)}{m.group(2)}", f"{m.group(1)} {m.group(2)}"}
    return out


def target_frames(target: str, folders: list[Path], previews: bool = True) -> list[Path]:
    kinds = ("Light", "Preview") if previews else ("Light",)
    names = name_variants(target)
    out = []
    for d in folders:
        for p in sorted(Path(d).glob("*.fit*")):   # kept compressed too (x.fit.fz, x.fit.zst)
            if original_name(p.name).endswith(".fit") and any(p.name.startswith(f"{k}_{n}_") for k in kinds
                                                               for n in names):
                out.append(p)
    return out


def same_filter(a: str, b: str) -> bool:
    return a.strip().lower().replace(" ", "") == b.strip().lower().replace(" ", "")


def group_nights(paths: list[Path]) -> dict[str, list[Path]]:
    nights: dict[str, list[Path]] = {}
    for p in paths:
        n = night_of(p.name)
        if n:
            nights.setdefault(n, []).append(p)
    return dict(sorted(nights.items()))


def night_from(name: str, used: list[Path]) -> Night:
    """A night from the frames actually used in its stack (headers read here, not trusted from elsewhere)."""
    return Night(name, [read_frame(p) for p in used])


def filter_is_cv(name: str) -> bool:
    return name.strip().lower().replace(" ", "") in CV_FILTERS
