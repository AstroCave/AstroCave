"""The local horizon: trees, buildings and the observatory walls, as altitude by azimuth (Skyline Scan measures it).

The profile is a list of [azimuth, altitude] points (degrees, azimuth from north through east),
linear between points and wrapping around north; one per site (see Horizon). It can be
* drawn on the sky map (clicking points), or typed in;
* imported from a horizon file: one "azimuth altitude" pair per line, as common planetarium and imaging
  programs write them (.hrz and similar) (# comments allowed);
* measured automatically (HorizonScan): at each azimuth step the mount points low and climbs in
  altitude steps, taking a short frame each time. Each frame is judged by *where* its stars are, not how
  many (skyedge.py): haze thins the stars evenly, a tree leaves an empty region with an edge, and that edge
  is placed in altitude within the frame. An edge between two steps is pinned down with a few more frames
  in the gap (halving it each time). The
  guide camera is used when there is one: its wide field shows many more stars in a short frame
  (PHD2 must not be guiding; its looping is stopped). Run it on a clear, dark night. It moves the
  mount on its own, so it must be started and watched by the user. Progress is saved after every
  azimuth (<state_dir>/horizon-scan.json), so a scan cut short (e.g. by a power cut) can resume.

**By day** (``daytime``) the scan judges frames by the silhouette alone (skyedge.judge_day): bright sky,
dark trees. The exposure is metered on open sky away from the Sun and follows the sky as it brightens or
fades. The optics have no solar filter, so no frame is taken within ``day_sun_deg`` of the Sun (that azimuth
is skipped, marked "near the Sun", and measured by a Resume once the Sun has moved on), and the azimuths are
taken in order starting just past the Sun, so the mount never sweeps across it between them. It refuses to
start in solar mode (a solar filter darkens the sky as much as the trees).

A Go To to a target behind the profile needs an explicit override; the sequencer moves on when a target
sinks behind it.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings
from . import astro
from . import fits as fitsio
from . import stars as starfind
from .camera import CameraService, Capture, _Aborted, _utc
from .preview import BAYER, debayer, release_memory
from .skyedge import DAY_CLEAR_RATIO, DAY_CLEAR_RATIO_SUNNY, block_medians, judge, judge_day, roughness
from .config import ApiConfig
from .mount import MountService

log = logging.getLogger(__name__)

REFINE = 3  # frames at most to pin an edge down between two altitude steps
DAY_LEVEL = (0.15, 0.85)  # daylight: keep open sky between these fractions of full scale (else re-expose)
DAY_MAX_EXPOSURE = 2.0  # daylight: the longest exposure; past it the gain goes up (dusk)
DAY_GAIN_STEP = 100  # ZWO gain is in 0.1 dB: +100 = 3.16x brighter
DAY_GAIN_MAX = 400
DAY_SUNNY_ALT = 10.0  # by day: with the Sun this high, open sky low down is at least as bright as where metered
DAY_REMETER_S = 180.0  # by day: re-meter on open sky when none has been seen for this long


def gain_factor(gain: int) -> float:
    """How much brighter ``gain`` makes a frame than gain 0 (ZWO cameras: 0.1 dB per unit)."""
    return 10 ** (gain / 200.0)


class _TooDark(Exception):
    """By day: the sky has grown too dark to tell from the trees (twilight is over)."""


class _NearSun(Exception):
    """A daytime frame would look too close to the Sun."""


def clean_points(points: object) -> list[list[float]]:
    if not isinstance(points, list):
        raise ConfigError("the horizon is a list of [azimuth, altitude] points")
    out: dict[float, float] = {}
    for p in points:
        try:
            az, alt = float(p[0]) % 360.0, float(p[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ConfigError(f"bad horizon point {p!r}: use [azimuth, altitude]") from exc
        if not -10.0 <= alt <= 90.0 or math.isnan(az) or math.isnan(alt):
            raise ConfigError(f"horizon altitude {alt} must be -10..90 deg")
        out[round(az, 2)] = round(alt, 2)
    if len(out) > 720:
        raise ConfigError("at most 720 horizon points")
    return [[az, out[az]] for az in sorted(out)]


def parse_horizon_text(text: str) -> list[list[float]]:
    """'az alt' per line (spaces, tabs, commas or semicolons); # and ; comment lines are skipped."""
    pts = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        parts = line.replace(",", " ").replace(";", " ").split()
        try:
            pts.append([float(parts[0]), float(parts[1])])
        except (ValueError, IndexError):
            continue  # a header or name line
    if not pts:
        raise ConfigError("no 'azimuth altitude' lines found in that file")
    return clean_points(pts)


def altitude_at(points: list[list[float]], az: float) -> float:
    """Horizon altitude at an azimuth (0 without a profile): a smooth curve through the points.

    Monotone cubic (Fritsch-Butland tangents), wrapping around north: it passes through every point and
    never overshoots them, so a treeline looks natural instead of jagged without inventing peaks or dips.
    The sky map draws the same curve, so what is shown is what Go To and Autorun check against.
    """
    if not points:
        return 0.0
    n = len(points)
    if n == 1:
        return points[0][1]
    az %= 360.0
    i = next((k for k, p in enumerate(points) if p[0] > az), n)
    x = [points[(i - 2 + k) % n][0] for k in range(4)]  # the points around the segment, unwrapped
    y = [points[(i - 2 + k) % n][1] for k in range(4)]
    for k in range(1, 4):
        while x[k] <= x[k - 1]:
            x[k] += 360.0
    while az < x[1]:
        az += 360.0
    while az > x[2]:
        az -= 360.0
    h = [x[k + 1] - x[k] for k in range(3)]
    if h[1] <= 0:
        return y[1]
    d = [(y[k + 1] - y[k]) / h[k] if h[k] > 0 else 0.0 for k in range(3)]

    def tangent(j: int) -> float:  # at x[j] (j = 1, 2) from the slopes on either side
        d0, d1, h0, h1 = d[j - 1], d[j], h[j - 1], h[j]
        if d0 * d1 <= 0:
            return 0.0
        return 3.0 * (h0 + h1) / ((2.0 * h1 + h0) / d0 + (h1 + 2.0 * h0) / d1)

    m1, m2 = tangent(1), tangent(2)
    t = (az - x[1]) / h[1]
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y[1] + (t3 - 2 * t2 + t) * h[1] * m1
            + (-2 * t3 + 3 * t2) * y[2] + (t3 - t2) * h[1] * m2)


BUFFER_MAX_PCT = 15.0  # the user can move the horizon line down or up by this much of its height
SITE_RADIUS_KM = 1.0  # a saved site's horizon is used within this distance of where the telescope is


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def export_horizon(points: list[list[float]], fmt: str, name: str = "") -> tuple[str, str]:
    """(file text, file name) of a horizon profile: "hrz" (plain "az alt" lines),
    "stellarium" (a polygonal landscape's horizon list) or "csv"."""
    pts = clean_points(points)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (name or "horizon"))[:40] or "horizon"
    if fmt == "hrz":
        body = "\n".join(f"{az:g} {alt:g}" for az, alt in pts)
        return f"# {name or 'Local horizon'}: azimuth altitude (degrees), from AstroCave\n{body}\n", f"{safe}.hrz"
    if fmt == "stellarium":
        body = "\n".join(f"{az:g} {alt:g}" for az, alt in pts)
        return f"# Stellarium polygonal landscape horizon list: {name}\n{body}\n", f"{safe}_horizon.txt"
    if fmt == "csv":
        return "azimuth_deg,altitude_deg\n" + "\n".join(f"{az:g},{alt:g}" for az, alt in pts) + "\n", f"{safe}.csv"
    raise ConfigError('export format must be "hrz", "stellarium" or "csv"')


class Horizon:
    """Local horizons, one per site (trees and buildings differ at every place you set up).

    Each site is <state_dir>/horizons/<id>.json: {id, name, lat, lon, points, source, saved_utc}. The
    horizon in use is the one of the saved site within SITE_RADIUS_KM of where the telescope is
    (``site()``: the mount's site, else the GPS); somewhere new starts flat until it is scanned, drawn or
    imported. A single older horizon.json becomes the first site, placed where the telescope is the
    first time a location is known.
    """

    def __init__(self, cfg: ApiConfig, site=None) -> None:
        self.dir = cfg.state_dir / "horizons"
        self.site = site  # () -> (lat, lon east-positive); may raise when no location is known
        self.sites: dict[str, dict] = {}
        self._cache: tuple[float, str | None] = (0.0, None)
        self._lock = threading.Lock()
        try:
            for f in sorted(self.dir.glob("*.json")):
                try:
                    d = json.loads(f.read_text())
                    d["points"] = clean_points(d.get("points", []))
                    self.sites[str(d["id"])] = d
                except (OSError, ValueError, KeyError, ConfigError) as exc:
                    log.error("ignoring unreadable %s: %s", f, exc)
        except OSError:
            pass
        legacy = cfg.state_dir / "horizon.json"
        if not self.sites and legacy.exists():
            try:
                data = json.loads(legacy.read_text())
                pts = clean_points(data.get("points", []))
                if pts:
                    self._save({"id": "home", "name": "My observatory", "lat": None, "lon": None, "points": pts,
                                "source": str(data.get("source", "")), "saved_utc": str(data.get("saved_utc", _utc()))})
            except (OSError, ValueError, ConfigError) as exc:
                log.error("ignoring unreadable %s: %s", legacy, exc)

    # ------------------------------------------------------------- sites
    def _save(self, d: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        f = self.dir / f"{d['id']}.json"
        write_atomic(f, json.dumps(d, indent=1) + "\n")
        self.sites[d["id"]] = d
        self._cache = (0.0, None)

    def here(self) -> tuple[float, float] | None:
        try:
            lat, lon = self.site() if self.site else (None, None)
        except Exception:  # noqa: BLE001 - no mount and no GPS: no location
            return None
        if lat is None or lon is None:
            return None
        return float(lat), (float(lon) + 180.0) % 360.0 - 180.0

    def active_id(self) -> str | None:
        """The site whose horizon is in use (cached for 10 s: the horizon is looked up very often)."""
        now = time.monotonic()
        if now - self._cache[0] < 10:
            return self._cache[1]
        with self._lock:
            here, found = self.here(), None
            if here:
                near = [(distance_km(here[0], here[1], d["lat"], d["lon"]), i) for i, d in self.sites.items()
                        if d.get("lat") is not None]
                near = [n for n in near if n[0] <= SITE_RADIUS_KM]
                if near:
                    found = min(near)[1]
                else:  # the older single horizon belongs to the first place we learn about
                    orphan = next((i for i, d in self.sites.items() if d.get("lat") is None), None)
                    if orphan:
                        d = self.sites[orphan]
                        d["lat"], d["lon"] = round(here[0], 5), round(here[1], 5)
                        self._save(d)
                        found = orphan
            elif len(self.sites) == 1:
                found = next(iter(self.sites))
            self._cache = (now, found)
            return found

    def active(self) -> dict | None:
        i = self.active_id()
        return self.sites.get(i) if i else None

    @property
    def points(self) -> list[list[float]]:
        a = self.active()
        return a["points"] if a else []

    @property
    def source(self) -> str:
        a = self.active()
        return a.get("source", "") if a else ""

    # A line borrowed from another rig can sit 2-3 deg off, so a clear Sun reads as "behind the trees" and a Sun
    # Go To is refused where the Sun is in full view. Is this line measured for THIS rig? A Skyline Scan or the rig's own imaging is; drawn, typed, imported or
    # copied is not, unless the user says so ("measured_here" on the site). Only a measured line may call a dim Sun
    # "trees" or refuse a Sun Go To
    MEASURED_SOURCES = ("measured", "learned from imaging")

    def measured_here(self) -> bool:
        a = self.active()
        if not a or not a.get("points"):
            return False
        flag = a.get("measured_here")
        if isinstance(flag, bool):
            return flag
        return str(a.get("source", "")).startswith(self.MEASURED_SOURCES)

    def set_measured_here(self, measured: bool) -> dict:
        """The user's word on whether the active line was measured for this rig (True/False; None: from its source)."""
        a = self.active()
        if a is None:
            raise ConfigError("no horizon line for this site yet")
        a = {**a, "measured_here": None if measured is None else bool(measured)}
        self._save(a)
        log.info("local horizon for %s: measured for this rig: %s", a["name"], a["measured_here"])
        return self.status()

    def set(self, points: object, source: str = "edited") -> dict:
        """Save the horizon for where the telescope is now (a new site if none is near)."""
        pts = clean_points(points)
        a = self.active()
        if a is None:
            here = self.here()
            a = {"id": uuid.uuid4().hex[:8], "lat": round(here[0], 5) if here else None,
                 "lon": round(here[1], 5) if here else None,
                 "name": f"Site {here[0]:.3f}, {here[1]:.3f}" if here else "My site"}
        a = {**a, "points": pts, "source": source[:80], "saved_utc": _utc()}
        if str(source).startswith(self.MEASURED_SOURCES):
            a["measured_here"] = True
        elif a.get("measured_here") is not None and source not in ("edited",):
            a["measured_here"] = None   # a new line from elsewhere: judged by its source again
        self._save(a)
        log.info("local horizon for %s: %d points (%s)", a["name"], len(pts), a["source"])
        return self.status()

    def rename(self, site_id: str, name: str) -> dict:
        d = self._get(site_id)
        name = name.strip()[:60]
        if not name:
            raise ConfigError("a site needs a name")
        self._save({**d, "name": name})
        return self.status()

    def reset(self, site_id: str) -> dict:
        """Clear a site's horizon (flat until measured again); the site itself is kept."""
        d = self._get(site_id)
        self._save({**d, "points": [], "source": "reset", "saved_utc": _utc()})
        log.info("local horizon for %s reset", d["name"])
        return self.status()

    def delete(self, site_id: str) -> dict:
        d = self._get(site_id)
        (self.dir / f"{site_id}.json").unlink(missing_ok=True)
        self.sites.pop(site_id, None)
        self._cache = (0.0, None)
        log.info("site %s deleted", d["name"])
        return self.status()

    def export(self, site_id: str | None, fmt: str) -> tuple[str, str]:
        d = self._get(site_id) if site_id else self.active()
        if not d or not d["points"]:
            raise ConfigError("no horizon to export at this site")
        return export_horizon(d["points"], fmt, d.get("name", ""))

    def _get(self, site_id: str) -> dict:
        d = self.sites.get(site_id)
        if d is None:
            raise ConfigError(f"no site {site_id!r}")
        return d

    @property
    def buffer_pct(self) -> float:
        a = self.active()
        return float(a.get("buffer_pct", 0.0)) if a else 0.0

    def set_buffer(self, pct: float) -> dict:
        """Move this site's horizon line down (negative, up to -15 %) or up (positive, up to +15 %) of its height:
        a measured line that is a little too high (hazy-night scan) or one wanted with a safety margin."""
        pct = float(pct)
        if not -BUFFER_MAX_PCT <= pct <= BUFFER_MAX_PCT:
            raise ConfigError(f"the horizon buffer is -{BUFFER_MAX_PCT:g} to +{BUFFER_MAX_PCT:g} %")
        a = self.active()
        if a is None:
            raise ConfigError("no horizon here yet: scan, draw or import one first")
        self._save({**a, "buffer_pct": round(pct, 1)})
        log.info("local horizon for %s: buffer %+.1f %%", a["name"], pct)
        return self.status()

    def measured_alt(self, az: float) -> float:
        """The saved line, without the buffer."""
        return altitude_at(self.points, az)

    def alt(self, az: float) -> float:
        """The horizon in use: the saved line moved by the buffer (only where something is above 0 deg)."""
        h = altitude_at(self.points, az)
        return h * (1.0 + self.buffer_pct / 100.0) if h > 0 else h

    def to_measured(self, alt: float) -> float:
        """The saved-line altitude that, with the buffer, is ``alt`` (for suggestions learned from imaging)."""
        return alt / (1.0 + self.buffer_pct / 100.0) if alt > 0 else alt

    def status(self) -> dict:
        a, here = self.active(), self.here()
        def brief(d: dict) -> dict:
            out = {k: d.get(k) for k in ("id", "name", "lat", "lon", "source", "saved_utc")}
            out["points"] = len(d.get("points", []))
            if here and d.get("lat") is not None:
                out["distance_km"] = round(distance_km(here[0], here[1], d["lat"], d["lon"]), 2)
            return out
        return {"points": a["points"] if a else [], "source": a.get("source", "") if a else "",
                "buffer_pct": float(a.get("buffer_pct", 0.0)) if a else 0.0, "buffer_max_pct": BUFFER_MAX_PCT,
                "site": brief(a) if a else None, "here": list(here) if here else None,
                "measured_here": self.measured_here(),
                "sites": sorted((brief(d) for d in self.sites.values()), key=lambda d: d["name"].lower()),
                "radius_km": SITE_RADIUS_KM}


# a scan star's light within 2 px must reach this many times the sky noise (stars.detect): the guide camera's coarse,
# dark gain-0 frames made noise clumps pass as stars (421 "stars" behind solid trees, 1015 for ~100-150;
# at 15 every frame behind the day skyline reads dark, open sky keeps 106-125)
SCAN_CORE_SNR = 15.0
# Low, hazy open sky can show too few stars and was called blocked (az 165, 180,
# 240 read 25-28 deg where the trees are ~12-15), while frames full of trees were far darker. At night the sky's
# glow tells them apart: a frame's background per second, against the pedestal (learned from a short and a long
# look at one place) and against open sky's (learned from starry frames this scan).
GLOW_SKY = (0.75, 1.5)  # a starless frame this bright vs. open sky, and smooth, is hazy open sky (brighter still:
                        # lit by something, 2-3x near the ground: not judged by its glow)
GLOW_BLOCKED = 0.4  # this dark vs. open sky, with hardly a star: blocked for sure (no second, longer look)
GLOW_BLOCKED_STARS = 2
GLOW_MIN_STARS = 3  # hazy sky shows a few stars: a starless frame as bright as the sky can be glow under the canopy
MERIDIAN_HA_H = 0.1  # a direction this close to the meridian (hour angle, h) ...
MERIDIAN_SHIFT_DEG = 1.5  # ... is looked at this far east of it: at az 180 every altitude sits on the meridian and
                          # each Go To could pick either pier side (flips between frames at az 180)
GLOW_SMOOTH = 0.02  # open sky's roughness (measured 0.007-0.012; through branches 0.05 and more)

def level_columns(img: np.ndarray) -> np.ndarray:
    """The frame with each column's own level taken out (its median, back to the frame's): the guide camera's
    bright columns and column banding read as rows of "stars" (az 240 alt 10: 35, none real).
    For finding stars only; the silhouette is judged on the frame as it is."""
    a = img.astype(np.float32)
    col = np.median(a, axis=0)
    return a - (col - float(np.median(col)))[None, :]


# what a resumed scan may change: how it sees (daylight or stars, exposure), never where it measures
RESUME_MAY_CHANGE = {"daytime", "day_sun_deg", "exposure_s", "gain", "binning", "guide_binning", "min_stars",
                     "from_saved_line"}


@dataclass
class ScanSettings:
    az_step_deg: float = 15.0
    alt_from_deg: float | None = None  # None: the mount's Go To altitude limit
    alt_to_deg: float = 60.0
    alt_step_deg: float = 5.0
    exposure_s: float = 2.0
    binning: int = 2
    gain: int | None = None
    min_stars: int = 12  # a frame with at least this many stars is open sky
    camera: str = "guide"  # guide (wide field, preferred) | main
    max_ha_hours: float = 8.0  # skip directions further from the meridian than this (under the pole: awkward poses)
    guide_binning: int = 1
    keep_frames: bool = True  # keep every frame (SkylineScan/<site>/<date time>/) with what it showed in its header
    # raise the measured horizon by this much when applied, so the whole imaging frame clears the treeline
    # (the scan finds where the scan camera's centre sees stars). None: half the main camera's field height.
    margin_deg: float | None = None
    daytime: bool = False  # by day: the silhouette alone, metered exposures, the Sun kept out of the field
    day_sun_deg: float = 30.0  # by day: no frame closer than this to the Sun (the optics have no solar filter)
    # start each azimuth one step below the saved horizon (not at the bottom), stepping down when
    # that is already open sky: a scan from the bottom took 43 min, most of it climbing through trees
    from_saved_line: bool = True

    def check(self) -> None:
        if not 5 <= self.az_step_deg <= 90 or not 1 <= self.alt_step_deg <= 20:
            raise ConfigError("azimuth step 5-90 deg, altitude step 1-20 deg")
        if not 10 <= self.alt_to_deg <= 85 or not 0 < self.exposure_s <= 30 or self.binning not in (1, 2, 3, 4):
            raise ConfigError("top altitude 10-85 deg, exposure 0-30 s, binning 1-4")
        if not 1 <= self.min_stars <= 500:
            raise ConfigError("star threshold must be 1-500")
        if self.margin_deg is not None and not 0 <= self.margin_deg <= 10:
            raise ConfigError("the margin above the treeline must be 0-10 deg")
        if self.camera not in ("guide", "main") or self.guide_binning not in (1, 2, 3, 4):
            raise ConfigError("camera must be guide or main; guide binning 1-4")
        if not 4 <= self.max_ha_hours <= 12:
            raise ConfigError("hour angle limit must be 4-12 h")
        if not 20 <= self.day_sun_deg <= 90:
            raise ConfigError("by day, keep 20-90 deg from the Sun")


@dataclass
class ScanRun:
    id: str = ""
    state: str = "idle"  # idle | running | done | failed | cancelled
    step: str = ""
    error: str = ""
    found: list[list[float]] = field(default_factory=list)  # [az, horizon alt] measured so far
    samples: list[list] = field(default_factory=list)  # [az, alt, stars, clear|edge|dark, edge alt, stars|silhouette|both]
    skipped: list[float] = field(default_factory=list)  # azimuths under the pole, not measured
    sun_skipped: list[float] = field(default_factory=list)  # by day: azimuths too near the Sun (a Resume retries)
    camera: str = ""
    started_utc: str = ""
    finished_utc: str = ""


# when a Skyline Scan works: by day only with the Sun low (DAY_SUNNY_ALT) down to the end of usable twilight (a
# dusk scan stops "too dark" with the Sun about 8 deg down); at night once the sky is dark
DAY_DARK_ALT = -8.0
NIGHT_SUN_ALT = -12.0
SCAN_MIN_PER_AZ = 1.3  # measured: 24 azimuths in 27 min (night), 21 in 22 min (dusk)
SCAN_SETUP_MIN = 3.0  # unpark, first slew, metering
READY_MIN = 10.0  # before a window opens: roof open, cap off, unparked
END_SPARE_MIN = 10.0  # finish this long before a window closes


def scan_windows(lat: float, lon: float, t0: datetime, az_step_deg: float = 15.0, hours: float = 24.0) -> list[dict]:
    """The coming (or current) windows for a Skyline Scan from ``t0`` (UTC): dusk and dawn for a daytime scan, night for
    the star scan. Each: start, end, ready_by, latest_start (so the scan, ``est_min`` long, ends ``END_SPARE_MIN``
    early) and, at dusk, sunset (the azimuths skipped near the Sun are measured by a Resume after it)."""
    est = SCAN_SETUP_MIN + SCAN_MIN_PER_AZ * round(360.0 / az_step_deg)
    step = timedelta(minutes=2)

    def sun_alt(t: datetime) -> float:
        ra, dec = astro.sun_radec(t)
        return astro.altaz(astro.hour_angle(t, lon, ra), dec, lat)[0]
    ts = [t0 - timedelta(hours=15) + i * step for i in range(int((hours + 18) * 30))]   # a window under way: whole
    alts = [sun_alt(t) for t in ts]
    kinds = (("dusk", lambda a: DAY_DARK_ALT <= a < DAY_SUNNY_ALT, -1), ("dawn", lambda a: DAY_DARK_ALT <= a < DAY_SUNNY_ALT, 1),
             ("night", lambda a: a < NIGHT_SUN_ALT, 0))
    out: list[dict] = []
    for kind, inside, trend in kinds:
        i = 0
        while i < len(ts):
            rising = i + 1 < len(ts) and alts[i + 1] > alts[i]
            if inside(alts[i]) and (trend == 0 or (trend > 0) == rising):
                j = i
                while j + 1 < len(ts) and inside(alts[j + 1]) and (trend == 0 or (trend > 0) == (alts[j + 1] > alts[j])):
                    j += 1
                start, end = ts[i], ts[j] + step
                if end > t0 and start < t0 + timedelta(hours=hours) and 0 < i and j < len(ts) - 1:
                    w = {"kind": kind, "start": start, "end": end, "est_min": round(est),
                         "ready_by": start - timedelta(minutes=READY_MIN),
                         "latest_start": end - timedelta(minutes=est + END_SPARE_MIN)}
                    if kind == "dusk":
                        w["sunset"] = next((ts[k] for k in range(i, j + 1) if alts[k] >= 0 > alts[min(k + 1, j)]), None)
                    out.append(w)
                i = j + 1
            else:
                i += 1
    for w in out:
        w["now"] = w["start"] <= t0 < w["end"]
        w["too_late"] = t0 > w["latest_start"]
        for k in ("start", "end", "ready_by", "latest_start", "sunset"):
            if w.get(k) is not None:
                w[k] = w[k].strftime("%Y-%m-%dT%H:%M:%SZ")
    return sorted(out, key=lambda w: w["start"])


class HorizonScan:
    def __init__(self, cfg: ApiConfig, mount: MountService, camera: CameraService, horizon: Horizon,
                 guide_camera: CameraService | None = None, guide=None) -> None:
        self.cfg, self.mount, self.camera, self.horizon = cfg, mount, camera, horizon
        self._windows: tuple[float, list[dict]] = (-1e9, [])
        self.guide_camera, self.guide = guide_camera, guide
        self.main_field_deg = None  # () -> the main camera's field height (deg), for the default margin
        self.focal_mm = None  # ("main" | "guide") -> focal length (mm): places an edge within a frame
        self.gps = None  # () -> the GPS status (its fix and satellites go into kept frames' headers)
        self.busy = None  # () -> why a scan must not start now: an autofocus, a plan, an exposure ("" when free)
        self.solar_active = None  # () -> solar mode is on (a solar filter is fitted): no daytime scan
        self._day_exposure, self._day_sky = 0.001, None   # by day: the metered exposure, open sky's level per second
        self._day_clear_ratio = DAY_CLEAR_RATIO   # by day: how bright, vs. metered open sky, a frame must be to be sky
        self._day_gain, self._day_gain_max = 0, DAY_GAIN_MAX   # by day: raised in steps as the sky fades
        self._day_metered = 0.0   # by day: when open sky was last measured (monotonic)
        self._peds: list[float] = []   # at night: the camera's pedestal (ADU), from short + long looks at one place
        self._sky_rates: list[float] = []   # at night: open sky's background (ADU per second above the pedestal)
        self.folder: Path | None = None  # where this scan's frames are kept
        self.file = cfg.state_dir / "horizon-scan.json"
        self.settings = ScanSettings()
        self.run = ScanRun()
        self._cam = camera
        self._cancel = threading.Event()
        self._load_last()

    def _load_last(self) -> None:
        """The last scan's results (its scan.json), so Use this horizon still works after a restart (for
        example an update that restarts AstroCave after a scan finished)."""
        try:
            files = sorted((self.cfg.data_dir / "SkylineScan").glob("*/*/scan.json"), key=lambda f: f.stat().st_mtime)
            if not files:
                return
            d = json.loads(files[-1].read_text())
            names = {f.name for f in fields(ScanRun)}
            run = ScanRun(**{k: v for k, v in (d.get("run") or {}).items() if k in names})
            if not run.found:
                return
            if run.state == "running":   # AstroCave stopped during it
                run.state, run.error = "cancelled", "interrupted (AstroCave restarted)"
            sn = {f.name for f in fields(ScanSettings)}
            self.settings = ScanSettings(**{k: v for k, v in (d.get("settings") or {}).items() if k in sn})
            self.run, self.folder = run, files[-1].parent
        except Exception as exc:  # noqa: BLE001 - a fresh start is fine
            log.warning("Skyline Scan: could not load the last scan's results: %s", exc)

    def saved(self) -> dict:
        try:
            return json.loads(self.file.read_text())
        except (OSError, ValueError):
            return {}

    def _save_progress(self, run: ScanRun) -> None:
        tmp = self.file.with_suffix(".tmp")
        with open(tmp, "w") as fh:  # flushed to the card at once: a reset must not lose the progress
            fh.write(json.dumps({"settings": asdict(self.settings), "found": run.found, "samples": run.samples,
                                 "skipped": run.skipped, "sun_skipped": run.sun_skipped,
                                 "started_utc": run.started_utc, "saved_utc": _utc(),
                                 "folder": str(self.folder) if self.folder else None}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.file)

    def _free_guide_camera(self) -> None:
        """PHD2 owns the guide camera: it may loop for its view, but must not be guiding during a scan."""
        g = self.guide
        if g is None or not g.capturing():
            return
        if g.phase() in ("guiding", "settling", "calibrating", "lost"):
            raise DeviceError("PHD2 is guiding with the guide camera: stop guiding, or scan with the main camera")
        g.loop(False)
        for _ in range(40):
            if not g.capturing():
                return
            time.sleep(0.25)
        raise DeviceError("PHD2 did not stop looping the guide camera")

    def start(self, changes: dict | None = None, confirm: bool = False, wait: bool = False,
              resume: bool = False) -> ScanRun:
        if not confirm:
            raise DeviceError("a Skyline Scan moves the mount all the way around: it needs confirming")
        if self.run.state == "running":
            raise DeviceError("the Skyline Scan is already running")
        why = self.busy() if self.busy else ""
        if why:   # a scan must not start while, say, an autofocus runs, and slew under it
            raise DeviceError(f"not now: {why}")
        names = {f for f in ScanSettings.__dataclass_fields__}
        unknown = set(changes or {}) - names
        if unknown:
            raise ConfigError(f"unknown scan setting(s): {', '.join(sorted(unknown))}")
        s = merged_settings(ScanSettings, self.settings, (changes or {}))
        s.check()
        prev = self.saved() if resume else {}
        if resume:
            if not prev.get("found"):
                raise DeviceError("there is no interrupted scan to resume")
            # the scan's own settings, but the light may have changed: a daytime scan can leave azimuths near
            # the Sun, twilight can end before they clear it, and a resume must then switch to the stars
            s = ScanSettings(**{**{k: v for k, v in prev.get("settings", {}).items() if k in names},
                                **{k: v for k, v in (changes or {}).items() if k in RESUME_MAY_CHANGE}})
            s.check()
            fixed = sorted(set(changes or {}) - RESUME_MAY_CHANGE)
            if fixed:
                raise ConfigError(f"a resumed scan keeps its {', '.join(fixed)} (start a new scan to change it)")
        if s.daytime and self.solar_active and self.solar_active():
            raise DeviceError("solar mode is on: end it and take the solar filter off first (through a solar "
                              "filter the sky is as dark as the trees)")
        sun = self._sun_altaz() if s.daytime else None
        if sun and sun[0] >= DAY_SUNNY_ALT:
            # with the Sun 20 deg up, sunlit trees out of focus look as bright and smooth as sky (every
            # azimuth on that side read 0 deg); with the Sun low they stand dark against it (good to 1 deg)
            raise DeviceError(f"the Sun is {sun[0]:.0f} deg up: by day the scan works only with the Sun low (under "
                              f"{DAY_SUNNY_ALT:.0f} deg), when the trees stand dark against the sky. Start it in the "
                              "last hour before sunset, or soon after sunrise")
        self.settings = s
        self.mount.device()
        use_guide = s.camera == "guide" and self.guide_camera is not None and self.guide_camera.find() is not None
        self._cam = self.guide_camera if use_guide else self.camera
        self._cam.device()
        if use_guide:
            self._free_guide_camera()
        self._cam.stop_live(wait=True)
        self._cancel.clear()
        self.run = run = ScanRun(uuid.uuid4().hex[:8], "running", "starting", started_utc=_utc(),
                                 camera="guide camera" if use_guide else "main camera")
        safe = lambda t: "".join(ch if ch.isalnum() or ch in " -_." else "_" for ch in t).strip()[:60] or "site"  # noqa: E731
        self.folder = (Path(prev["folder"]) if resume and prev.get("folder") else
                       self.cfg.data_dir / "SkylineScan" / safe(self._site_name()) / time.strftime("%Y-%m-%d_%H%M"))
        if resume:
            run.found, run.samples = list(prev.get("found", [])), list(prev.get("samples", []))
            run.skipped = list(prev.get("skipped", []))   # the Sun's azimuths are measured again
            run.started_utc = prev.get("started_utc", run.started_utc)
        th = threading.Thread(target=self._run, args=(run,), name="horizon-scan", daemon=True)
        th.start()
        if wait:
            th.join()
        return run

    def discard(self) -> dict:
        """Forget an interrupted scan's progress: the next scan starts from scratch (the kept frames stay)."""
        if self.run.state == "running":
            raise DeviceError("the Skyline Scan is running: stop it first")
        self.file.unlink(missing_ok=True)
        log.info("Skyline Scan: the interrupted scan's progress was discarded")
        return self.status()

    def cancel(self) -> None:
        if self.run.state == "running":
            self._cancel.set()
            try:
                self._cam.abort()
            except DeviceError:
                pass

    def _ha(self, alt: float, az: float) -> float:
        """Hour angle (h, -12..12) of a direction now: near +-12 h is under the celestial pole."""
        _, lon = self.mount._site(self.mount.device())  # noqa: SLF001
        return astro.hour_angle(self.mount.clock(), lon, self._point(alt, az)[0])

    def _point(self, alt: float, az: float) -> tuple[float, float]:
        """Equinox-of-date RA/Dec of a direction in the sky now."""
        dev = self.mount.device()
        lat, lon = self.mount._site(dev)  # noqa: SLF001
        a, z, p = math.radians(alt), math.radians(az), math.radians(lat)
        sin_dec = math.sin(a) * math.sin(p) + math.cos(a) * math.cos(p) * math.cos(z)
        dec = math.asin(max(-1.0, min(1.0, sin_dec)))
        ha = math.atan2(-math.sin(z) * math.cos(a), math.sin(a) * math.cos(p) - math.cos(a) * math.sin(p) * math.cos(z))
        return astro.ra_from_ha(self.mount.clock(), lon, math.degrees(ha) / 15.0), math.degrees(dec)

    def _look(self, run: ScanRun, exposure_s: float | None = None) -> dict:
        """One frame where the mount points: {"kind": clear | edge | dark, "stars", "deg_px"} (skyedge)."""
        s, cam = self.settings, self._cam
        guide = cam is self.guide_camera
        if guide:
            self._free_guide_camera()  # in case PHD2 started looping for someone's guide view
        binning = s.guide_binning if guide else s.binning
        gain = s.gain if s.gain is not None or not s.daytime else self._day_gain   # by day: low, raised at dusk
        with cam.exclusive(timeout=10.0) as dev:
            while True:
                try:
                    cam.configure(dev, "light", gain, None, binning)
                    break
                except DeviceError:
                    if not s.daytime or not self._day_gain:
                        raise
                    # this camera's gain stops lower: keep the highest it takes, stepping down as far as needed
                    # (the ASI120MM-S stops at 100; 300, then 200, are refused)
                    self._day_gain_max = self._day_gain = max(0, self._day_gain - DAY_GAIN_STEP)
                    gain = self._day_gain
            cap = Capture(f"hz{run.id}{len(run.samples)}", "exposing", "light", exposure_s or s.exposure_s, "none", "",
                          _utc())
            cam.capture = cap
            stats = cam.frame(dev, cap, len(run.samples) + 1, keep=True)
            cap.state, cap.finished_utc = "done", _utc()
        path = Path(cap.path) if cap.path else None
        try:
            if path is None:
                return {"kind": "dark", "stars": int(stats.get("stars") or 0), "deg_px": None, "path": None}
            h, img = fitsio.read_image(path)
            full = 255.0 if img.dtype == np.uint8 else 65535.0
            raw_median = float(np.median(img))
            pattern = h.get("BAYERPAT") if isinstance(h.get("BAYERPAT"), str) else None
            k = 1
            if pattern and pattern.upper() in BAYER:   # colour: stars on the superpixel image (half size)
                img, full, k = debayer(img, pattern).sum(axis=-1), full * 3.0, 2
            blocks = block_medians(img)
            if s.daytime:
                frac = float(np.median(blocks)) / full
                e = exposure_s or s.exposure_s
                per_s = 1.0 / (full * e * gain_factor(int(gain or 0)))   # level per second at gain 0
                r = judge_day(blocks, img.shape[1], img.shape[0], per_s, self._day_sky, fine=block_medians(img, 64),
                              clear_ratio=self._day_clear_ratio)
                r["level"] = round(frac, 3)
            else:
                found = starfind.detect(level_columns(img), full, max_stars=3000, min_core_snr=SCAN_CORE_SNR)
                r = judge([f[0] for f in found], [f[1] for f in found], img.shape[1], img.shape[0], blocks,
                          s.min_stars)
                r["median"], r["rough"] = raw_median, roughness(blocks)
            r["deg_px"] = self._deg_px(guide, binning * k)
            r["height_px"] = int(img.shape[0])
            r["path"], r["exposure_s"], r["binning"] = path, exposure_s or s.exposure_s, binning
            return r
        except Exception:
            if path is not None:
                path.unlink(missing_ok=True)
            raise
        finally:
            release_memory()

    def _keep(self, run: ScanRun, az: float, alt: float, r: dict) -> None:
        """Keep the frame with what it showed in its FITS header, or delete it."""
        path = r.pop("path", None)
        if path is None:
            return
        if not self.settings.keep_frames or self.folder is None:
            path.unlink(missing_ok=True)
            return
        try:
            cards: dict[str, tuple[object, str]] = {
                "OBJECT": (f"Skyline Scan az {az:.0f} alt {alt:.1f}", "what this frame is"),
                "SCANID": (run.id, "Skyline Scan run"), "SITENAME": (self._site_name()[:60], "site"),
                "SCAN_AZ": (round(az, 2), "pointed azimuth (deg, from north through east)"),
                "SCAN_ALT": (round(alt, 2), "pointed altitude (deg)"),
                "SKYKIND": (r["kind"], "clear | edge | dark (skyedge: where the stars are)"),
                "SKYSRC": (r.get("source", "stars"), "what showed it: stars | silhouette | both"),
                "NSTARS": (int(r.get("stars", 0)), "stars found")}
            if r.get("deg_px"):
                cards["DEGPX"] = (round(r["deg_px"], 7), "degrees per analysed pixel")
            if r["kind"] == "edge":
                cards.update({"EDGEOFF": (r["offset_px"], "edge: px from the centre towards the sky"),
                              "EDGEUP": (r["up_deg"], "image direction of the sky (deg, 0 = +x, 90 = +y)"),
                              "EDGELLR": (r.get("llr"), "evidence (log likelihood ratio; none: silhouette)"),
                              "EMPTYFR": (r["empty_frac"], "share of the frame behind the edge")})
                if r.get("edge_alt") is not None:
                    cards["EDGEALT"] = (r["edge_alt"], "altitude of the edge (deg)")
            cards.update(self._conditions())
            fitsio.set_cards(path, {k: v for k, v in cards.items() if v[0] is not None})
            n = len(run.samples) + 1
            dst = self.folder / f"{n:03d}_az{az:05.1f}_alt{alt:04.1f}_{r['kind']}.fits"
            self.folder.mkdir(parents=True, exist_ok=True)
            os.replace(path, dst)
            r["file"] = dst.name
        except Exception as exc:  # noqa: BLE001 - the scan goes on without this frame
            log.warning("Skyline Scan: could not keep a frame: %s", exc)
            path.unlink(missing_ok=True)

    def _site_name(self) -> str:
        try:
            return str((self.horizon.active() or {}).get("name") or "My site")
        except Exception:  # noqa: BLE001
            return "My site"

    def _conditions(self) -> dict[str, tuple[object, str]]:
        """Where the Sun and Moon were and what the GPS saw: conditions that explain a frame later."""
        out: dict[str, tuple[object, str]] = {}
        try:
            t = self.mount.clock()
            lat, lon = self.mount._site(self.mount.device())  # noqa: SLF001
            sra, sdec = astro.sun_radec(t)
            out["SUNALT"] = (round(astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)[0], 1), "Sun altitude (deg)")
            m = astro.moon(t)
            out["MOONALT"] = (round(astro.altaz(astro.hour_angle(t, lon, m["ra"]), m["dec"], lat)[0], 1),
                              "Moon altitude (deg)")
            out["MOONILL"] = (round(m["illumination"], 2), "Moon illuminated fraction")
            pier = (self.mount.status().get("position") or {}).get("pier_side")
            if pier:
                out["PIERSIDE"] = (str(pier).replace("PIER_", ""), "mount pier side")
        except Exception:  # noqa: BLE001 - conditions are a bonus
            pass
        try:
            g = self.gps() if self.gps else None
            if g and g.get("fix"):
                f, sats = g["fix"], g.get("satellites") or {}
                out["GPSMODE"] = (int(f.get("mode") or 0), "GPS fix (2 = 2D, 3 = 3D)")
                if sats:
                    out["GPSSATS"] = (f"{sats.get('used')}/{sats.get('seen')}", "GPS satellites used/seen")
                if f.get("eph") is not None:
                    out["GPSEPH"] = (round(float(f["eph"]), 1), "GPS horizontal error estimate (m)")
        except Exception:  # noqa: BLE001
            pass
        return out

    def _write_summary(self, run: ScanRun) -> None:
        if not self.settings.keep_frames or self.folder is None or not run.samples:
            return
        try:
            g = self.gps() if self.gps else None
            self.folder.mkdir(parents=True, exist_ok=True)
            write_atomic(self.folder / "scan.json", json.dumps({
                "site": self._site_name(), "run": asdict(run), "settings": asdict(self.settings),
                "gps": {k: (g or {}).get(k) for k in ("satellites",)} | {
                    "mode": ((g or {}).get("fix") or {}).get("mode")},
                "samples_columns": ["az", "alt", "stars", "kind", "edge_alt", "source"]}, indent=1) + "\n")
        except Exception as exc:  # noqa: BLE001
            log.warning("Skyline Scan: could not write its summary: %s", exc)

    def _deg_px(self, guide: bool, binning: int) -> float | None:
        """Degrees per pixel of the frame as analysed, from the focal length and the camera's pixel size."""
        try:
            f = self.focal_mm("guide" if guide else "main") if self.focal_mm else None
            pix = (self._cam.status().get("sensor") or {}).get("pixel_um")
        except Exception:  # noqa: BLE001 - unknown optics: frames only say clear or not
            return None
        if not f or not isinstance(pix, (int, float)) or pix <= 0:
            return None
        return 206.265 * float(pix) / float(f) / 3600.0 * binning

    def _frame_at(self, run: ScanRun, az: float, alt: float, what: str) -> dict:
        """Go to (az, alt), look (a second, 3x longer look when it seems dark), log it; the edge's altitude added."""
        s = self.settings
        run.step = f"azimuth {az:.0f} deg, altitude {alt:.1f} deg: {what}"
        look_az = az
        try:
            if abs(self._ha(max(alt, self.mount.mcfg.min_goto_alt_deg + 0.1), az)) < MERIDIAN_HA_H:
                look_az = (az - MERIDIAN_SHIFT_DEG) % 360.0   # just east of the meridian: one pier side
        except Exception:  # noqa: BLE001 - no site yet: as asked
            pass
        ra, dec = self._point(max(alt, self.mount.mcfg.min_goto_alt_deg + 0.1), look_az)  # not a hair below the limit
        # by day keep well clear of the Sun; at any time the mount refuses its own Sun limit (just
        # after sunset that refusal must not fail the whole scan): either way this azimuth is skipped, not the scan
        cone = s.day_sun_deg if s.daytime and self._sun_az() is not None else self.mount.mcfg.sun_avoid_deg
        if self._sun_sep(ra, dec) < cone:
            raise _NearSun
        op = self.mount.goto(ra, dec, confirm=True, label=f"Skyline Scan az {az:.0f} alt {alt:.0f}",
                             wait=True, check_horizon=False)
        if op.state == "cancelled" or self._cancel.is_set():
            raise _Aborted
        if op.state != "done":
            raise DeviceError(f"Go To az {az:.0f} alt {alt:.0f} failed: {op.error or op.step}")
        if s.daytime:
            run.step = f"azimuth {az:.0f} deg, altitude {alt:.1f} deg: looking for the skyline"
            r = self._look(run, self._day_exposure)
            self._day_follow(r)
            if self._day_too_dark(r):
                self._keep(run, az, alt, r)
                run.samples.append([az, round(alt, 2), 0, "too dark", None, "daylight"])
                raise _TooDark
        else:
            run.step = f"azimuth {az:.0f} deg, altitude {alt:.1f} deg: looking for stars"
            r = self._look(run)
        if not s.daytime:
            self._learn_sky(r)
        glow = self._glow(r) if r["kind"] == "dark" and not s.daytime else None
        if r["kind"] == "dark" and not s.daytime and glow is None:
            # a second look, 3x longer: under thick haze or moonlight a short frame shows too few stars to judge.
            # only when the sky's glow cannot settle it
            run.step = f"azimuth {az:.0f} deg, altitude {alt:.1f} deg: a longer look"
            r2 = self._look(run, s.exposure_s * 3)
            self._learn_pedestal(r, r2)
            self._learn_sky(r2)
            if r2["kind"] != "dark" or r2.get("stars", 0) > r.get("stars", 0):
                r, r2 = r2, r
            self._keep(run, az, alt, {**r2, "kind": "dark"})  # the other look is kept too (marked dark)
            run.samples.append([az, round(alt, 2), r2.get("stars", 0), "dark", None, r2.get("source", "stars")])
            glow = self._glow(r) if r["kind"] == "dark" else None
        if glow == "sky":
            r = {**r, "kind": "clear", "source": "glow"}
        elif r["kind"] == "clear" and not s.daytime and self._through_branches(r):
            # e.g. 12 stars, but the background as dark as the trees: stars seen through
            # gaps in the branches are not open sky
            r = {**r, "kind": "dark", "source": "branches"}
        d = r.get("deg_px")
        r["field_deg"] = d * r["height_px"] if d and r.get("height_px") else 0.0
        if r["kind"] == "edge" and d:
            half = r["field_deg"] / 2
            r["edge_alt"] = round(alt + max(-half, min(half, r["offset_px"] * d)), 2)
        self._keep(run, az, alt, r)
        run.samples.append([az, round(alt, 2), r.get("stars", 0), r["kind"], r.get("edge_alt"), r.get("source", "stars")])
        return r

    def _rate(self, r: dict) -> float | None:
        """A night frame's background in ADU per second above the pedestal (None: not known yet)."""
        if not self._peds or r.get("median") is None or not r.get("exposure_s"):
            return None
        return (r["median"] - float(np.median(self._peds[-5:]))) / float(r["exposure_s"])

    def _learn_pedestal(self, short: dict, long: dict) -> None:
        """Two looks at one place, ``long`` 3x the exposure: the pedestal is where their backgrounds extrapolate
        to at zero exposure."""
        try:
            m1, m2, e1, e2 = short["median"], long["median"], float(short["exposure_s"]), float(long["exposure_s"])
        except (KeyError, TypeError):
            return
        if m1 is None or m2 is None or e2 <= e1 or m2 < m1:
            return
        self._peds.append(m1 - (m2 - m1) / (e2 - e1) * e1)

    def _learn_sky(self, r: dict) -> None:
        """Open sky's background, from a starry frame (stars across it: not haze, not branches)."""
        rate = self._rate(r)
        if r["kind"] == "clear" and r.get("source", "stars") == "stars" and rate and rate > 0 \
                and (r.get("rough") or 0) <= GLOW_SMOOTH:
            self._sky_rates.append(rate)
            del self._sky_rates[:-7]

    def _through_branches(self, r: dict) -> bool:
        rate = self._rate(r)
        if rate is None or len(self._sky_rates) < 2:
            return False
        return rate <= GLOW_BLOCKED * float(np.median(self._sky_rates))

    def _glow(self, r: dict) -> str | None:
        """A frame with too few stars, judged by its background: "sky" (as bright as open sky and smooth: haze),
        "blocked" (far darker: trees), or None (not known yet, or in between: look again, longer)."""
        rate = self._rate(r)
        if rate is None or len(self._sky_rates) < 2:
            return None
        sky = float(np.median(self._sky_rates))
        if sky <= 0:
            return None
        if rate <= GLOW_BLOCKED * sky and r.get("stars", 0) <= GLOW_BLOCKED_STARS:
            return "blocked"
        if GLOW_SKY[0] * sky <= rate <= GLOW_SKY[1] * sky and r.get("rough") is not None \
                and r["rough"] <= GLOW_SMOOTH and r.get("stars", 0) >= GLOW_MIN_STARS:
            return "sky"
        return None

    def _sun_sep(self, ra: float, dec: float) -> float:
        sra, sdec = astro.sun_radec(self.mount.clock())
        return astro.separation_deg(ra, dec, sra, sdec)

    def _sun_altaz(self) -> tuple[float, float] | None:
        try:
            t = self.mount.clock()
            lat, lon = self.mount._site(self.mount.device())  # noqa: SLF001
            sra, sdec = astro.sun_radec(t)
            return astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)
        except Exception:  # noqa: BLE001 - no site yet
            return None

    def _sun_az(self) -> float | None:
        sun = self._sun_altaz()
        return sun[1] if sun and sun[0] > -1 else None   # set: it can no longer shine into the optics; no site: any order

    def _day_follow(self, r: dict) -> None:
        """By day: open sky sets the reference level, and the exposure follows the sky's brightness."""
        lvl = r.get("level")
        if r["kind"] != "clear" or not lvl:
            return
        self._day_sky = lvl / (self._day_exposure * gain_factor(self._day_gain))
        sun = self._sun_altaz()
        self._day_clear_ratio = DAY_CLEAR_RATIO_SUNNY if sun and sun[0] >= DAY_SUNNY_ALT else DAY_CLEAR_RATIO
        self._day_metered = time.monotonic()
        if not DAY_LEVEL[0] <= lvl <= DAY_LEVEL[1]:
            self._day_expose_for(self._day_exposure * gain_factor(self._day_gain) * 0.4 / max(lvl, 0.005))

    def _day_expose_for(self, want: float) -> None:
        """Set exposure and gain for ``want`` seconds-at-gain-0: the exposure first, then the gain (dusk)."""
        gain = 0
        while want / gain_factor(gain) > DAY_MAX_EXPOSURE and gain + DAY_GAIN_STEP <= self._day_gain_max:
            gain += DAY_GAIN_STEP
        self._day_gain = gain
        self._day_exposure = min(DAY_MAX_EXPOSURE, max(0.00005, want / gain_factor(gain)))

    def _day_too_dark(self, r: dict) -> bool:
        """A smooth, featureless frame too dim to judge even at the longest exposure and highest gain."""
        at_limit = self._day_exposure >= DAY_MAX_EXPOSURE * 0.99 and self._day_gain + DAY_GAIN_STEP > self._day_gain_max
        rough = r.get("roughness")
        return at_limit and r["kind"] == "dark" and rough is not None and rough <= 0.05 and (r.get("level") or 0) < 0.15

    def _meter_point(self) -> tuple[float, float, float, float]:
        """Open sky to meter on: opposite the Sun, 45 deg up or well above the saved horizon there; else the
        nearest azimuth round from there that is clear of the trees and the Sun. Metering on trees (horizon 61, looked
        at 45) puts open sky at 85 % and thin branches vanish."""
        sun_az = self._sun_az()
        anti = ((sun_az if sun_az is not None else 0.0) + 180.0) % 360.0
        for off in (0, 30, -30, 60, -60, 90, -90, 120, -120):
            az = (anti + off) % 360.0
            alt = max(45.0, altitude_at(self.horizon.points, az) + 15.0)
            if alt > 80.0:
                continue   # trees too tall here: the frame would be near the zenith, where the sky is darker
            ra, dec = self._point(alt, az)
            if self._sun_sep(ra, dec) >= self.settings.day_sun_deg + 10.0:
                return az, alt, ra, dec
        raise DeviceError("no open sky far enough from the Sun and above the trees to meter on")

    def _meter(self, run: ScanRun, again: bool = False) -> None:
        """By day: set exposure and gain so open sky (opposite the Sun, half way up) is about 40 % of full; again
        whenever open sky has not been seen for ``DAY_REMETER_S`` (dusk fades it while the scan is in the trees)."""
        az, alt, ra, dec = self._meter_point()
        run.step = f"{'re-' if again else ''}metering the daylight at azimuth {az:.0f} deg, altitude {alt:.0f} deg"
        op = self.mount.goto(ra, dec, confirm=True, label="Skyline Scan: metering", wait=True, check_horizon=False)
        if op.state == "cancelled" or self._cancel.is_set():
            raise _Aborted
        if op.state != "done":
            raise DeviceError(f"Go To for metering failed: {op.error or op.step}")
        if not again:
            self._day_gain_max = DAY_GAIN_MAX
            self._day_expose_for(0.001)
        lvl = 0.0
        for _ in range(10):
            r = self._look(run, self._day_exposure)
            if r.get("path") is not None:
                r["path"].unlink(missing_ok=True)
            lvl = float(r.get("level") or 0.0)
            if 0.3 <= lvl <= 0.55:
                break
            have = self._day_exposure * gain_factor(self._day_gain)
            want = have / 8 if lvl > 0.95 else have * 8 if lvl < 0.02 else have * 0.4 / lvl
            at_limit = self._day_exposure >= DAY_MAX_EXPOSURE * 0.99 and self._day_gain + DAY_GAIN_STEP > self._day_gain_max
            if want > have and at_limit:
                break   # as bright as it gets: judged below
            self._day_expose_for(want)
        if lvl < 0.05:
            raise _TooDark
        if not 0.05 <= lvl <= 0.95:
            raise DeviceError(f"could not meter the daylight (sky at {lvl:.0%} of full)")
        self._day_sky = lvl / (self._day_exposure * gain_factor(self._day_gain))
        sun = self._sun_altaz()
        self._day_clear_ratio = DAY_CLEAR_RATIO_SUNNY if sun and sun[0] >= DAY_SUNNY_ALT else DAY_CLEAR_RATIO
        self._day_metered = time.monotonic()
        log.info("Skyline Scan by day: %.2f ms at gain %d puts open sky at %.0f %% of full",
                 self._day_exposure * 1000, self._day_gain, lvl * 100)

    def _pin(self, run: ScanRun, az: float, lo: float, hi: float, field: float) -> float:
        """The edge lies between a frame with no sky (centred at ``lo``) and a clear one (at ``hi``): look in the
        gap, halving it, until a frame shows the edge or the gap is small. Returns the edge's altitude."""
        lo_b, hi_b = lo + field / 2, hi - field / 2  # the blocked frame's top, the clear frame's bottom
        if lo_b > hi_b:  # the frames overlap: the edge is in the overlap
            lo_b, hi_b = hi_b, lo_b
        for _ in range(REFINE):
            if hi_b - lo_b <= max(0.25, field / 2):
                break
            mid = (lo_b + hi_b) / 2
            r = self._frame_at(run, az, mid, "pinning the edge")
            if r.get("edge_alt") is not None:
                return r["edge_alt"]
            if r["kind"] == "dark":
                lo_b = max(lo_b, mid + field / 2)
            else:
                hi_b = min(hi_b, mid - field / 2)
            if lo_b > hi_b:
                lo_b = hi_b = (lo_b + hi_b) / 2
        return round((lo_b + hi_b) / 2, 2)

    def _night_reference(self, run: ScanRun, azs: list[float], start_alt: float) -> None:
        """At night, before the first azimuth: a short and a long look at open sky high up (the top of the scan,
        above the saved line), so starless frames can be judged by their glow from the start. Nothing is
        measured here; if this sky is not clear, the glow is learned along the way instead."""
        s = self.settings
        for az in azs:
            alt = max(s.alt_to_deg, start_alt)
            if self.horizon.measured_alt(az) >= alt - 5 or not self._ha_ok(alt, az):
                continue
            ra, dec = self._point(alt, az)
            if self._sun_sep(ra, dec) < self.mount.mcfg.sun_avoid_deg:
                continue
            run.step = f"azimuth {az:.0f} deg, altitude {alt:.0f} deg: measuring open sky's glow"
            op = self.mount.goto(ra, dec, confirm=True, label="Skyline Scan: open sky", wait=True, check_horizon=False)
            if op.state == "cancelled" or self._cancel.is_set():
                raise _Aborted
            if op.state != "done":
                return
            r1 = self._look(run)
            r2 = self._look(run, s.exposure_s * 3)
            for r in (r1, r2):
                if r.get("path") is not None:
                    r["path"].unlink(missing_ok=True)
            self._learn_pedestal(r1, r2)
            self._learn_sky(r1)
            self._learn_sky(r2)
            log.info("Skyline Scan: open sky %s ADU/s above a pedestal of %s",
                     [round(x) for x in self._sky_rates], [round(x) for x in self._peds])
            return

    def _first_alt(self, az: float, start_alt: float) -> float:
        """Where an azimuth's climb starts: one step below the saved horizon there, on the scan's altitude grid,
        or at the bottom (no saved line, or the setting off)."""
        s = self.settings
        if not s.from_saved_line:
            return start_alt
        try:
            saved = self.horizon.measured_alt(az)
        except Exception:  # noqa: BLE001 - no saved line: from the bottom
            return start_alt
        if not saved or saved <= start_alt + s.alt_step_deg:
            return start_alt
        k = math.floor((saved - s.alt_step_deg - start_alt) / s.alt_step_deg)
        return min(start_alt + max(0, k) * s.alt_step_deg, s.alt_to_deg)

    def _ha_ok(self, alt: float, az: float) -> bool:
        return abs(self._ha(max(alt, self.mount.mcfg.min_goto_alt_deg + 0.1), az)) <= self.settings.max_ha_hours

    def _measure_az(self, run: ScanRun, az: float, start_alt: float, first: float) -> tuple[float | None, bool]:
        """One azimuth: (the horizon's altitude, None for no sky up to the top; measured or not). Climbs from
        ``first`` until a frame shows sky; when ``first`` is above the bottom and already shows sky, steps down
        instead until a frame is blocked. The edge is then pinned between the two."""
        s = self.settings
        measured = False
        gap = False  # lower altitudes skipped (under the pole): below the first frame is unknown
        prev: float | None = None  # the last altitude that showed no sky
        alt = first
        while alt <= s.alt_to_deg + 1e-6:
            if self._cancel.is_set():
                raise _Aborted
            if not self._ha_ok(alt, az):
                # under the celestial pole the mount needs an awkward pose (counterweight up, cables stretched):
                # not measured; the horizon there is interpolated from its neighbours
                gap = gap or not measured
                alt += s.alt_step_deg
                continue
            measured = True
            r = self._frame_at(run, az, alt, "Go To")
            if r.get("edge_alt") is not None:   # the edge is in this frame
                return r["edge_alt"], True
            if r["kind"] != "dark" and r.get("source") == "glow":
                # sky known only by its glow: confirmed by the frame one step up (glow under the canopy)
                up = alt + s.alt_step_deg
                if up <= s.alt_to_deg + 1e-6 and self._ha_ok(up, az):
                    r2 = self._frame_at(run, az, up, "checking the sky above")
                    if r2.get("edge_alt") is not None:
                        return r2["edge_alt"], True
                    if r2["kind"] == "dark":
                        prev, alt = up, up + s.alt_step_deg
                        continue
            if r["kind"] != "dark":   # sky here (haze or not): the edge is below this frame
                if prev is not None:
                    return self._pin(run, az, prev, alt, r["field_deg"]), True
                if alt > start_alt + 1e-6 and not gap:
                    return self._descend(run, az, start_alt, alt, r["field_deg"])
                if gap:
                    # first measured open well above the bottom with nothing below looked at: this azimuth is
                    # not measured (otherwise it would be called open down to 0)
                    return None, False
                return 0.0, True
            prev = alt
            alt += s.alt_step_deg
        return (None, measured)

    def _descend(self, run: ScanRun, az: float, start_alt: float, clear_alt: float, field: float) -> tuple[float | None, bool]:
        """The saved line was too high here: step down from ``clear_alt`` (sky) to the first blocked frame."""
        s = self.settings
        alt = clear_alt - s.alt_step_deg
        while alt >= start_alt - 1e-6:
            if self._cancel.is_set():
                raise _Aborted
            if not self._ha_ok(alt, az):
                return None, False   # below here cannot be looked at: not measured
            r = self._frame_at(run, az, alt, "stepping down")
            if r.get("edge_alt") is not None:
                return r["edge_alt"], True
            if r["kind"] == "dark" or r.get("source") == "glow":   # stepping down, glow alone does not count
                return self._pin(run, az, alt, clear_alt, field), True
            clear_alt, field = alt, r["field_deg"]
            alt -= s.alt_step_deg
        return 0.0, True   # sky down to the bottom of the scan

    def _run(self, run: ScanRun) -> None:
        s = self.settings
        start_alt = max(s.alt_from_deg if s.alt_from_deg is not None else self.mount.mcfg.min_goto_alt_deg,
                        self.mount.mcfg.min_goto_alt_deg)
        azs = [round(i * s.az_step_deg, 2) for i in range(int(round(360.0 / s.az_step_deg)))]
        done = {round(a, 2) for a, _ in run.found} | {round(a, 2) for a in run.skipped}
        run.sun_skipped = []
        self._peds, self._sky_rates = [], []
        try:
            if s.daytime:
                sun_az = self._sun_az()
                if sun_az is not None:   # start just past the Sun and go round to it: never sweep across it
                    k = next((i for i, a in enumerate(azs) if a > sun_az), 0)
                    azs = azs[k:] + azs[:k]
                self._meter(run)
            else:
                self._night_reference(run, azs, start_alt)
            for az in azs:
                if az in done:
                    continue  # measured before the scan was interrupted
                if s.daytime and time.monotonic() - self._day_metered > DAY_REMETER_S:
                    self._meter(run, again=True)   # dusk: the sky may have faded since open sky was last seen
                try:   # by day, a frame near the Sun ends this azimuth (a Resume measures it later)
                    h, measured = self._measure_az(run, az, start_alt, self._first_alt(az, start_alt))
                    near_sun = False
                except _NearSun:
                    h, measured, near_sun = None, True, True
                if near_sun:
                    run.sun_skipped.append(az)
                    self._save_progress(run)
                    log.info("Skyline Scan: az %.0f skipped (near the Sun)", az)
                    continue
                if not measured:
                    run.skipped.append(az)
                    self._save_progress(run)
                    log.info("Skyline Scan: az %.0f skipped (under the pole)", az)
                    continue
                if h is None:  # no sky up to the top of the scan
                    h = s.alt_to_deg
                run.found.append([az, round(h, 1)])
                run.found.sort()
                self._save_progress(run)
                log.info("Skyline Scan: az %.0f -> %.1f deg", az, h)
            skip = f" ({len(run.skipped)} under the pole skipped)" if run.skipped else ""
            if run.sun_skipped:
                skip += (f" ({len(run.sun_skipped)} near the Sun skipped: "
                         f"{', '.join(f'{a:.0f}' for a in run.sun_skipped)} deg; Resume later to measure them)")
            run.state, run.step = "done", f"measured {len(run.found)} azimuths{skip}: press Use this horizon to keep it"
        except _TooDark:
            run.state = "done"
            run.step = (f"measured {len(run.found)} azimuths, then stopped: the sky is too dark to tell from the trees "
                        "(twilight is over). Use this horizon keeps your line where nothing was measured; run a "
                        "night scan or a daytime Resume for the rest")
            log.info("Skyline Scan by day: stopped, too dark")
        except _Aborted:
            run.state, run.error = "cancelled", "stopped by request"
        except Exception as exc:  # noqa: BLE001 - reported through the run
            run.state, run.error = "failed", str(exc)
            log.error("Skyline Scan failed: %s", exc)
        finally:
            run.finished_utc = _utc()
            self._write_summary(run)
            try:  # the scan leaves the mount pointing low: stop tracking there
                self.mount.set_tracking(False)
            except Exception:  # noqa: BLE001 - e.g. the mount's driver gone: the run says why
                pass

    def margin(self) -> float:
        m = self.settings.margin_deg
        if m is None:
            try:
                f = self.main_field_deg() if self.main_field_deg else None
            except Exception:  # noqa: BLE001 - optics unknown: no margin
                f = None
            m = round(f / 2, 2) if f else 0.0
        return float(m)

    def apply(self) -> dict:
        if not self.run.found:
            raise DeviceError("no horizon has been measured yet")
        if self.run.state == "running":
            raise DeviceError("the Skyline Scan is still running")
        m = self.margin()
        pts = [[az, min(90.0, round(h + m, 2)) if h > 0 else h] for az, h in self.run.found]
        half = self.settings.az_step_deg / 2
        measured = [az for az, _ in self.run.found]
        # where nothing was measured (near the Sun, under the pole, a scan stopped early) the line stays as it was
        pts += [list(p) for p in self.horizon.points
                if all(abs((p[0] - az + 180) % 360 - 180) >= half for az in measured)]
        pts.sort()
        return self.horizon.set(pts, f"measured {self.run.finished_utc or _utc()}" + (f", +{m:g} deg margin" if m else ""))

    def status(self) -> dict:
        prev = self.saved() if self.run.state != "running" else {}
        partial = len(prev.get("found", [])) + len(prev.get("skipped", []))
        total = int(round(360.0 / float(prev.get("settings", {}).get("az_step_deg", 15.0)))) if partial else 0
        return {"settings": asdict(self.settings), "run": asdict(self.run),
                "resumable": {"done": partial, "total": total} if 0 < partial < total else None,
                "guide_camera": bool(self.guide_camera is not None and self.guide_camera.find()),
                "windows": self.windows()}

    def windows(self) -> list[dict]:
        """The best times for a scan (cached: the Sun moves slowly)."""
        now = time.monotonic()
        if now - self._windows[0] < 300:
            return self._windows[1]
        try:
            lat, lon = self.mount._site(self.mount.device())  # noqa: SLF001
            w = scan_windows(lat, lon, self.mount.clock(), self.settings.az_step_deg)
        except Exception:  # noqa: BLE001 - no site yet: no advice
            w = []
        self._windows = (now, w)
        return w


@dataclass
class LearnSettings:
    enabled: bool = True
    drop_ratio: float = 0.3  # a frame with fewer stars than this x the target's usual count looks blocked
    frames: int = 3  # this many such frames in a row (cloud gaps come and go; trees stay)
    max_alt_deg: float = 50.0  # only low targets: high up, a drop is almost always cloud
    margin_deg: float = 1.0  # the suggestion sits this far above where the drop began
    # the other way: good frames below the horizon mean it is set too high there (a scan on a hazy night)
    clear_ratio: float = 0.7  # a frame with at least this x the target's usual count is clear sky
    clear_min_stars: int = 30  # ... and at least this many stars
    below_deg: float = 1.0  # counted only this far or more below the horizon
    bin_deg: float = 5.0  # good frames within this much azimuth count together
    guide_min_stars: int = 12  # guide frames (short, small field): this many stars is clear sky ...
    guide_frames: int = 10  # ... and this many of them in one direction (they come every few seconds)


class HorizonLearner:
    """Learn the local horizon from Autorun frames, by suggestion only.

    Every Autorun light frame's star count is compared with that target's usual count. When the count
    drops far (``drop_ratio``) for ``frames`` frames in a row while the target is low (below
    ``max_alt_deg``) and sinking, something solid is probably in the way: a tree that grew, a new
    building, a roof edge. AstroCave then suggests raising this site's horizon to where the drop began (plus
    ``margin_deg``), if that is above the horizon there now.

    The other way round: when ``frames`` good frames (the target's usual star count, or plenty of stars) come
    in from below the horizon in one direction, the sky there is clear and the horizon too high (a Skyline Scan
    on a hazy night, a tree since cut). AstroCave then suggests lowering it there to the lowest good frame; more
    good frames lower still bring an open suggestion down with them.

    Nothing changes until the user applies a suggestion; dismissed ones do not come back. Suggestions live in
    <state_dir>/horizon-suggestions.json.
    """

    def __init__(self, cfg: ApiConfig, mount: MountService, camera: CameraService, horizon: Horizon) -> None:
        self.mount, self.horizon = mount, horizon
        self.file = cfg.state_dir / "horizon-suggestions.json"
        # each suggestion keeps the picture it rests on, so it can be checked by eye before it is applied
        self.pictures = cfg.state_dir / "horizon-pictures"
        self._camera = camera
        self.settings = LearnSettings()
        self.suggestions: list[dict] = []
        try:
            self.suggestions = list(json.loads(self.file.read_text()).get("suggestions", []))
        except (OSError, ValueError, AttributeError):
            pass
        self._usual: dict[str, list[int]] = {}
        self._notes: dict[str, str] = {}   # a kept picture -> what it shows
        self._streak: dict[str, list[tuple[float, float, int]]] = {}
        self._clear: dict[int, list[tuple[float, float, int]]] = {}   # azimuth bin -> good frames below the horizon
        self._gclear: dict[int, list[tuple[float, float, int]]] = {}  # the same from the guide camera
        camera.after_frame.append(self.after_frame)

    def _write(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps({"suggestions": self.suggestions[-100:]}, indent=1) + "\n")

    def after_frame(self, dev: str, cap: Capture) -> None:
        s = self.settings
        stars = (cap.stats or {}).get("stars")
        if not s.enabled or not isinstance(stars, int):
            return
        try:
            pos = self.mount.status().get("position") or {}
        except DeviceError:
            return
        if "alt_deg" not in pos:
            return
        key = cap.target or "-"
        usual, streak = self._usual.setdefault(key, []), self._streak.setdefault(key, [])
        pic = getattr(self._camera, "preview_file", None)
        self._clear_below(pos, stars, usual, picture=pic, what="an Autorun frame")
        if len(usual) < 5:  # learn what this target normally shows first
            usual.append(stars)
            return
        med = sorted(usual)[len(usual) // 2]
        if stars >= s.drop_ratio * med:
            usual.append(stars)
            del usual[:-30]
            streak.clear()
            return
        if pos["alt_deg"] > s.max_alt_deg:
            streak.clear()
            return
        streak.append((pos["az_deg"], pos["alt_deg"], stars))
        if len(streak) < s.frames:
            return
        sinking = streak[-1][1] < streak[0][1]
        az, alt = streak[0][0], streak[0][1]
        streak.clear()
        if not sinking:
            return  # not setting behind something: more likely cloud
        self.suggest(az, alt + s.margin_deg, cap.target, stars, med, picture=pic,
                     picture_note=f"the last of {s.frames} Autorun frames of {cap.target or 'the target'} with "
                                  f"{stars} stars (usually {med}), alt {pos['alt_deg']:.1f}, az {pos['az_deg']:.0f}")

    def guide_frame(self, _path: object, info: dict) -> None:
        """A guide camera frame (PHD2 looping or guiding): good ones below the horizon count as clear sky."""
        s, stars = self.settings, info.get("stars")
        if not s.enabled or not isinstance(stars, int) or info.get("settling") \
                or info.get("state") not in ("Guiding", "Looping"):
            return
        try:
            m = self.mount.status()
        except DeviceError:
            return
        pos = m.get("position") or {}
        if "alt_deg" not in pos or m.get("slewing"):
            return
        usual = self._usual.setdefault("guide camera", [])
        self._clear_below(pos, stars, usual, s.guide_min_stars, s.guide_frames, self._gclear,
                          picture=_path if isinstance(_path, Path) else None, what="a guide camera frame")
        if len(usual) < 5 or stars >= s.drop_ratio * sorted(usual)[len(usual) // 2]:
            usual.append(stars)
            del usual[:-60]

    def _clear_below(self, pos: dict, stars: int, usual: list[int], min_stars: int | None = None,
                     frames: int | None = None, store: dict | None = None, picture: Path | None = None,
                     what: str = "a frame") -> None:
        """Count a good frame taken below the horizon; enough in one direction suggest lowering it there."""
        s = self.settings
        az, alt = float(pos["az_deg"]) % 360, float(pos["alt_deg"])
        if alt < 0 or alt > self.horizon.alt(az) - s.below_deg:
            return
        med = sorted(usual)[len(usual) // 2] if len(usual) >= 5 else 0
        if stars < max(s.clear_min_stars if min_stars is None else min_stars, s.clear_ratio * med):
            return
        b = int(az // s.bin_deg)
        seen = (self._clear if store is None else store).setdefault(b, [])
        lowest = not seen or alt < min(e[1] for e in seen)
        seen.append((az, alt, stars))
        del seen[:-200]
        kept = self.pictures / f"pending-{'guide' if store is self._gclear and store is not None else 'main'}-{b}.jpg"
        if lowest and picture is not None:   # the lowest good frame here: the one a suggestion would rest on
            self._keep_picture(picture, kept, f"{what} with {stars} stars at alt {alt:.1f}, az {az:.0f}, "
                                               f"below the horizon there", "pending")
        if len(seen) < (s.frames if frames is None else frames):
            return
        low = min(seen, key=lambda e: e[1])
        typical = sorted(e[2] for e in seen)[len(seen) // 2]
        self.suggest(low[0], low[1], "", typical, None, lower=True, frames=len(seen),
                     picture=kept if kept.is_file() else None, picture_note=self._notes.get(str(kept), ""))

    def _keep_picture(self, src: Path | bytes, dst: Path, note: str, _gid: str) -> bool:
        """A copy of the picture a suggestion rests on (JPEG), so the user can see it before applying."""
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(src, (bytes, bytearray)):
                if not src:
                    return False
                dst.write_bytes(bytes(src))
            else:
                if not Path(src).is_file():
                    return False
                shutil.copyfile(src, dst)
            self._notes[str(dst)] = note
            return True
        except OSError as exc:
            log.info("horizon suggestion picture not kept: %s", exc)
            return False

    def picture_file(self, gid: str) -> Path | None:
        f = self.pictures / f"{gid}.jpg"
        return f if f.is_file() else None

    def suggest(self, az: float, alt: float, target: str = "", stars: int | None = None,
                usual: int | None = None, lower: bool = False, frames: int | None = None,
                picture: Path | bytes | None = None, picture_note: str = "") -> dict | None:
        site = self.horizon.active()
        now_alt = self.horizon.alt(az)
        way = "lower" if lower else "raise"
        if (alt >= now_alt - 0.5) if lower else (alt <= now_alt + 0.5):
            return None  # the horizon there already allows / covers it
        for g in self.suggestions:  # one open suggestion per direction
            if g.get("site") == (site or {}).get("id") and g["state"] in ("open", "dismissed") \
                    and g.get("way", "raise") == way and abs((g["az"] - az + 180) % 360 - 180) < 5:
                if lower and g["state"] == "open" and alt < g["alt"] - 0.05:   # clear lower still: follow it down
                    g.update(az=round(az % 360, 1), alt=round(alt, 1), stars=stars, frames=frames, utc=_utc())
                    if picture is not None and self._keep_picture(picture, self.pictures / f"{g['id']}.jpg",
                                                                  picture_note, g["id"]):
                        g["picture"], g["picture_note"] = True, picture_note
                    self._write()
                    return g
                return None
        g = {"id": uuid.uuid4().hex[:8], "site": (site or {}).get("id"), "way": way, "az": round(az % 360, 1),
             "alt": round(max(0.0, min(alt, 90.0)), 1), "current": round(now_alt, 1), "target": target or "",
             "stars": stars, "usual": usual, "frames": frames, "utc": _utc(), "state": "open"}
        g["picture"] = picture is not None and self._keep_picture(picture, self.pictures / f"{g['id']}.jpg",
                                                                  picture_note, g["id"])
        g["picture_note"] = picture_note if g["picture"] else ""
        self.suggestions.append(g)
        self._write()
        if lower:
            log.info("horizon suggestion: lower az %.0f from %.1f to %.1f deg (%s good frames, ~%s stars, below "
                     "the horizon there)", az, now_alt, alt, frames, stars)
        else:
            log.info("horizon suggestion: raise az %.0f to %.1f deg (stars %s, usually %s on %s)", az, alt, stars,
                     usual, target)
        return g

    def open(self) -> list[dict]:
        """The open suggestions for this site, each checked against the line as it is now. Suggestions
        made while a line was changed for a while can outlive the change; a "raise" could then lower the line. One the line has since made moot is set aside as outdated."""
        sid = (self.horizon.active() or {}).get("id")
        out, changed = [], False
        for g in self.suggestions:
            if g["state"] != "open" or g.get("site") != sid:
                continue
            now_alt = self.horizon.alt(g["az"])
            moot = (g["alt"] >= now_alt - 0.5) if g.get("way") == "lower" else (g["alt"] <= now_alt + 0.5)
            if moot:
                g["state"], g["outdated_utc"] = "outdated", _utc()
                changed = True
                continue
            if g.get("current") != round(now_alt, 1):
                g["current"], changed = round(now_alt, 1), True
            out.append(g)
        if changed:
            self._write()
        return out

    def _find(self, gid: str) -> dict:
        g = next((g for g in self.suggestions if g["id"] == gid), None)
        if g is None:
            raise ConfigError(f"no suggestion {gid!r}")
        return g

    def apply(self, gid: str) -> dict:
        g = self._find(gid)
        if g["state"] != "open":
            raise ConfigError("that suggestion is not open")
        alt = round(self.horizon.to_measured(g["alt"]), 2)   # the saved line; the buffer then puts it at g["alt"]
        pts = [p for p in self.horizon.points if abs((p[0] - g["az"] + 180) % 360 - 180) >= 3] + [[g["az"], alt]]
        out = self.horizon.set(sorted(pts), f"learned from imaging ({g['target'] or 'Autorun'})")
        g["state"] = "applied"
        self._write()
        return out

    def dismiss(self, gid: str) -> dict:
        g = self._find(gid)
        g["state"] = "dismissed"
        self._write()
        return {"ok": True}
