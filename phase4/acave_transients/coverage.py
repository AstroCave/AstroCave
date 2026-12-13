"""Which of the observer's own pictures cover a spot on the sky (the TESS follow-up, step 1).

A TESS candidate (or any position) is first looked for in the frames already taken, before a night is spent on it:
pictures from before the event show what was there (a star, a galaxy) or set a limit; pictures from during it can
catch it early. The frame archive is found by target name only (service.folders_for); this indexes it by position:

  index       one entry per folder holding Light_<target>_* or Preview_<target>_* frames: where its first and last
              frame point (a plate solution if the header has one, else RA/DEC or OBJCTRA/OBJCTDEC), the field's
              size (FOCALLEN, XPIXSZ x XBINNING, NAXIS1/2), the target's name, the nights and the frame count.
              Kept in a JSON cache and read again only for folders that changed.
  covering    the folders whose field holds the position: "inside" when it is within the circle inscribed in the
              field (true whatever the camera's rotation), "edge" when it is only inside the field's corners'
              circle (it may or may not be on the picture: the rotation decides).
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .packed import fits, is_frame_name  # frames kept compressed (.fz/.zst) read too

LIGHT = re.compile(r"^(?:Light|Preview)_(.+?)_\d")   # Light_M 31_300.0s_Bin1_..., Preview_M 31_...
INSIDE = 0.95   # of the inscribed circle's radius: a margin for the stars round the edge (and pointing error)


@dataclass
class Folder:
    path: str
    target: str
    ra: float                  # degrees, the field's middle
    dec: float
    width_deg: float
    height_deg: float
    frames: int
    nights: list[str] = field(default_factory=list)
    solved: bool = False       # the position came from a plate solution (else the mount's pointing)
    mtime: float = 0.0

    @property
    def inscribed_deg(self) -> float:
        return min(self.width_deg, self.height_deg) / 2

    @property
    def corner_deg(self) -> float:
        return math.hypot(self.width_deg, self.height_deg) / 2


def separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _sexagesimal(text: str, hours: bool) -> float | None:
    parts = re.split(r"[\s:hmsd°'\"]+", str(text).strip())
    try:
        nums = [float(p) for p in parts if p not in ("", "+", "-")]
    except ValueError:
        return None
    if not nums:
        return None
    sign = -1.0 if str(text).strip().startswith("-") else 1.0
    v = abs(nums[0]) + (nums[1] if len(nums) > 1 else 0) / 60 + (nums[2] if len(nums) > 2 else 0) / 3600
    return sign * v * (15.0 if hours else 1.0)


def pointing(h: fits.Header) -> tuple[float, float, bool] | None:
    """(ra, dec, solved) of the frame's middle, degrees."""
    if h.get("CTYPE1", "").startswith("RA") and h.get("CRVAL1") is not None:
        try:
            from astropy.wcs import WCS   # noqa: PLC0415
            w = WCS(h, naxis=2)
            nx, ny = int(h.get("NAXIS1") or 0), int(h.get("NAXIS2") or 0)
            ra, dec = w.wcs_pix2world([[nx / 2, ny / 2]], 0)[0]
            return float(ra) % 360.0, float(dec), True
        except Exception:  # noqa: BLE001 - a broken solution: the pointing below
            pass
    for kra, kdec, sexa in (("RA", "DEC", False), ("OBJCTRA", "OBJCTDEC", True)):
        if h.get(kra) is None or h.get(kdec) is None:
            continue
        if sexa or isinstance(h[kra], str):
            ra, dec = _sexagesimal(h[kra], hours=True), _sexagesimal(h[kdec], hours=False)
        else:
            ra, dec = float(h[kra]), float(h[kdec])
        if ra is not None and dec is not None and -90 <= dec <= 90:
            return ra % 360.0, dec, False
    return None


def field_size(h: fits.Header) -> tuple[float, float] | None:
    """(width, height) in degrees, from the optics and the sensor (or a plate solution's scale)."""
    nx, ny = int(h.get("NAXIS1") or 0), int(h.get("NAXIS2") or 0)
    if not nx or not ny:
        return None
    scale = None   # arcsec per pixel
    if h.get("CD1_1") is not None:
        scale = math.hypot(float(h["CD1_1"]), float(h.get("CD2_1") or 0)) * 3600
    elif h.get("CDELT1") is not None:
        scale = abs(float(h["CDELT1"])) * 3600
    elif h.get("FOCALLEN") and h.get("XPIXSZ"):
        pix_um = float(h["XPIXSZ"])
        # XPIXSZ is the binned pixel in most writers (INDI and other capture programs); a bare sensor pixel (under 5 um) with
        # XBINNING > 1 is the other kind
        if h.get("XBINNING") and float(h["XBINNING"]) > 1 and pix_um < 5:
            pix_um *= float(h["XBINNING"])
        scale = 206.265 * pix_um / float(h["FOCALLEN"])
    if not scale:
        return None
    return nx * scale / 3600, ny * scale / 3600


def _night(name: str, h: fits.Header) -> str:
    d = str(h.get("DATE-OBS") or "")[:10]
    return d or (re.search(r"(\d{4})(\d{2})(\d{2})", name).group(0) if re.search(r"\d{8}", name) else "")


def read_folder(path: Path, names: list[str]) -> Folder | None:
    lights = sorted(n for n in names if is_frame_name(n) and LIGHT.match(n))   # plain or kept compressed
    if not lights:
        return None
    heads = []
    for n in (lights[0], lights[-1]):
        try:
            heads.append(fits.getheader(path / n))
        except Exception:  # noqa: BLE001 - one unreadable file
            continue
    pts = [p for p in (pointing(h) for h in heads) if p]
    sizes = [s for s in (field_size(h) for h in heads) if s]
    if not pts or not sizes:
        return None
    ra, dec, solved = pts[0]
    if len(pts) > 1 and separation_deg(ra, dec, pts[1][0], pts[1][1]) > 0.1 * min(sizes[0]):
        # pointed somewhere else by the end (a meridian flip re-centres; a different target is another folder)
        ra, dec, solved = pts[0]
    nights = sorted({_night(n, h) for n, h in zip((lights[0], lights[-1]), heads)} - {""})
    return Folder(str(path), LIGHT.match(lights[0]).group(1), round(ra, 5), round(dec, 5), round(sizes[0][0], 4),
                  round(sizes[0][1], 4), len(lights), nights, solved, path.stat().st_mtime)


def index(roots: list[Path], cache: Path | None = None) -> list[Folder]:
    """Every frame folder under ``roots``; folders unchanged since the cache was written are not read again."""
    old: dict[str, dict] = {}
    if cache and cache.exists():
        try:
            old = {f["path"]: f for f in json.loads(cache.read_text()).get("folders", [])}
        except (OSError, ValueError):
            old = {}
    out: list[Folder] = []
    for root in roots:
        if not root.exists():
            continue
        for dp, _, fn in os.walk(root):
            if not any(LIGHT.match(n) for n in fn):
                continue
            p = Path(dp)
            o = old.get(dp)
            if o and abs(o.get("mtime", 0) - p.stat().st_mtime) < 1e-3:
                out.append(Folder(**o))
                continue
            f = read_folder(p, fn)
            if f:
                out.append(f)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"folders": [asdict(f) for f in out]}, indent=1))
    return out


def covering(ra: float, dec: float, folders: list[Folder]) -> list[dict]:
    """Folders whose field holds (ra, dec): nearest first, each with "where" ("inside" or "edge") and the distance
    from the field's middle in degrees."""
    hits = []
    for f in folders:
        d = separation_deg(ra, dec, f.ra, f.dec)
        where = "inside" if d <= INSIDE * f.inscribed_deg else "edge" if d <= f.corner_deg else ""
        if where:
            hits.append({**asdict(f), "where": where, "from_middle_deg": round(d, 4)})
    return sorted(hits, key=lambda h: (h["where"] != "inside", h["from_middle_deg"]))


def by_target(hits: list[dict]) -> list[dict]:
    """The hits gathered per target name (the follow pipeline takes a target's frames from every folder)."""
    out: dict[str, dict] = {}
    for h in hits:
        t = out.setdefault(h["target"], {"target": h["target"], "where": h["where"], "folders": [], "frames": 0,
                                         "nights": set(), "from_middle_deg": h["from_middle_deg"]})
        t["folders"].append(h["path"])
        t["frames"] += h["frames"]
        t["nights"] |= set(h["nights"])
        if h["where"] == "inside":
            t["where"] = "inside"
        t["from_middle_deg"] = min(t["from_middle_deg"], h["from_middle_deg"])
    for t in out.values():
        t["nights"] = sorted(t["nights"])
    return sorted(out.values(), key=lambda t: (t["where"] != "inside", t["from_middle_deg"]))
