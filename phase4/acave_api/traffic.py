"""Satellites and aircraft: where they are in the local sky, and whether one will cross the camera's field.

* Satellites: two-line elements from CelesTrak (groups such as "visual", "stations", "starlink"),
  downloaded at most every 12 hours into <state_dir>/tle/, propagated with SGP4 (python3-sgp4).
  TEME -> Earth-fixed by Greenwich sidereal time (polar motion and the equation of the equinoxes,
  well under 0.01 deg, are left out), then to azimuth/altitude at the site. A satellite is "sunlit"
  outside Earth's cylindrical shadow.
* Aircraft: ADS-B positions from
  - adsb.lol (community feeders, free, no key yet; data ODbL): /v2/point/<lat>/<lon>/<radius nm>
    with the site rounded to half a degree;
  - the OpenSky Network (anonymous: about 400 requests a day, so AstroCave polls slowly and keeps a
    daily budget); it gets only a box rounded to half a degree around the site;
  - or a local receiver (readsb/dump1090 aircraft.json URL: no limits, nothing leaves the site).
  Positions are extrapolated along track and speed.
* Conflict check: the field centre follows the mount (RA/Dec, so it moves with tracking) for the
  coming exposure; each object's path is sampled and its closest approach to the centre is
  compared with the field radius plus a margin.

Autorun hook (``avoid``): before each light frame, if something will cross during the frame,
the frame waits until it has passed (at most ``max_wait_s``), then starts.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings
from . import astro
from .camera import CameraService, Capture, _Aborted, _utc
from .config import ApiConfig
from .mount import MountService
from .preview import release_memory
from .satworker import EARTH_A, EARTH_F, EARTH_R, SAT_BLOCK, WORKER, altaz_block, enu_altaz, observer_ecef  # noqa: F401

log = logging.getLogger(__name__)

try:  # Debian: python3-sgp4
    from sgp4.api import Satrec, SatrecArray
except ImportError:  # pragma: no cover
    Satrec = SatrecArray = None  # type: ignore[assignment,misc]

PREFETCH_GAP_S = 5.0         # the next frame starts about this long after this one ends (download, dither)
PREFETCH_MAX_AGE_S = 1800.0  # a check worked out ahead is not used after this long
PREFETCH_SAME_DEG = 0.05     # ... nor after the mount has moved (a dither is far smaller; a new target is not)
PREFETCH_EARLY_S = 30.0      # ... nor when the frame comes this much earlier than it was worked out for
CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=tle"
# CelesTrak can stop answering a network (not even ping) while everything else does. Fallbacks, in
# order: Space-Track (the US catalogue CelesTrak is built from; a free account, kept on the Pi only), then SatNOGS
# (no account; ~1 700 satellites: the stations and bright ones, few Starlinks).
SPACETRACK = "https://www.space-track.org"
SATNOGS = "https://db.satnogs.org/api/tle/?format=json"
_LIVE = "decay_date/null-val/epoch/%3Enow-10/"   # still in orbit, elements less than 10 days old
# each group as a Space-Track GP query (CelesTrak's groups are its own lists: these are close to them). Not "visual":
# CelesTrak's pick of the ~150 brightest has no catalogue field to rebuild it from (a "large radar size"
# query gives ~19 000 objects and a crossing check takes minutes); it falls to SatNOGS.
ST_QUERY = {
    "active": _LIVE + "OBJECT_TYPE/PAYLOAD",
    "stations": "NORAD_CAT_ID/25544,48274,53239,54216",
    "starlink": _LIVE + "OBJECT_NAME/STARLINK~~",
    "oneweb": _LIVE + "OBJECT_NAME/ONEWEB~~",
    "geo": "decay_date/null-val/epoch/%3Enow-30/MEAN_MOTION/0.99--1.01/ECCENTRICITY/%3C0.01",
    "gps-ops": _LIVE + "OBJECT_NAME/NAVSTAR~~",
    # spent upper stages, low orbits only (period under ~128 min: the big bright ones that
    # leave trails; GTO and GEO stages are faint). Only Space-Track has the object type: no CelesTrak group for it
    "rocket-bodies": _LIVE + "OBJECT_TYPE/ROCKET%20BODY/MEAN_MOTION/%3E11.25",
}
ST_ONLY = ("rocket-bodies",)   # groups only Space-Track has (they need its login)
VISUAL_MAX = 400   # CelesTrak's bright list is ~150: more than this is not it
GROUPS = ("visual", "stations", "starlink", "active", "geo", "oneweb", "gps-ops", "weather", "science", "rocket-bodies")
OPENSKY = "https://opensky-network.org/api/states/all?lamin={lamin}&lomin={lomin}&lamax={lamax}&lomax={lomax}"
ADSBLOL = "https://api.adsb.lol/v2/point/{lat}/{lon}/{nm}"
USER_AGENT = "ACave/1 (open astro controller)"
_GEN = itertools.count(1)   # each loaded satellite list gets its own number (the worker keeps it)
TLE_RETRY_S = 2 * 3600  # after a failed download, wait this long before asking CelesTrak again




@dataclass
class TrafficSettings:
    satellites: bool = True
    groups: list[str] = field(default_factory=lambda: ["visual", "stations", "starlink"])
    aircraft: str = "off"  # off | adsblol | opensky | url
    aircraft_url: str = ""  # local receiver, e.g. http://adsb.local/tar1090/data/aircraft.json
    opensky_daily_budget: int = 380
    avoid: bool = False  # Autorun: wait for crossings to pass before starting a frame
    max_wait_s: float = 300.0
    margin_deg: float = 0.3
    fov_radius_deg: float | None = None  # None: from the last plate solve and the sensor size, else 1 deg

    def check(self) -> None:
        bad = [g for g in self.groups if g not in GROUPS]
        if bad:
            raise ConfigError(f"unknown satellite group(s) {', '.join(bad)}; known: {', '.join(GROUPS)}")
        if self.aircraft not in ("off", "adsblol", "opensky", "url"):
            raise ConfigError("aircraft source must be off, adsblol, opensky or url")
        if self.aircraft == "url" and not self.aircraft_url.startswith(("http://", "https://")):
            raise ConfigError("give the receiver's aircraft.json URL (http://...)")
        if not 0 <= self.max_wait_s <= 1800 or not 0 <= self.margin_deg <= 5:
            raise ConfigError("max wait 0-1800 s, margin 0-5 deg")
        if self.fov_radius_deg is not None and not 0.05 <= self.fov_radius_deg <= 30:
            raise ConfigError("field radius must be 0.05-30 deg")
        if not 0 <= self.opensky_daily_budget <= 4000:
            raise ConfigError("OpenSky budget 0-4000 requests a day")


def unit(alt: np.ndarray, az: np.ndarray) -> np.ndarray:
    a, z = np.radians(alt), np.radians(az)
    return np.stack([np.cos(a) * np.sin(z), np.cos(a) * np.cos(z), np.sin(a)], axis=-1)


def closest_approach(path: np.ndarray, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per object: smallest angle (deg) between the sampled path (N, T, 3) and the centre (T, 3), and
    the step at which it happens. Segments between samples count (fast satellites)."""
    p0, p1 = path[:, :-1], path[:, 1:]
    c = centre[None, :-1]
    d = p1 - p0
    dd = np.maximum((d * d).sum(-1), 1e-12)
    t = np.clip(((c - p0) * d).sum(-1) / dd, 0.0, 1.0)
    q = p0 + t[..., None] * d
    cosang = (q * c).sum(-1) / np.maximum(np.linalg.norm(q, axis=-1), 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    k = ang.argmin(axis=1)
    return ang[np.arange(len(ang)), k], k + t[np.arange(len(ang)), k]


class TrafficService:
    def __init__(self, cfg: ApiConfig, mount: MountService, camera: CameraService | None = None,
                 fetch=None, clock=astro.now, sleep=time.sleep) -> None:
        self.cfg, self.mount, self.camera = cfg, mount, camera
        self.fetch = fetch or self._fetch
        self.clock, self.sleep = clock, sleep
        self.dir = cfg.state_dir / "tle"
        self.file = cfg.state_dir / "traffic.json"
        self.settings = TrafficSettings()
        try:
            data = json.loads(self.file.read_text())
            self.settings = TrafficSettings(**{k: v for k, v in data.items() if k in {f.name for f in fields(TrafficSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        self.sats: list[tuple[str, str, str]] = []  # (name, line1, line2)
        self._array = None
        self._sat_names: list[str] = []
        self._sats: list = []
        self._tle_pairs: list[tuple[str, str]] = []   # the element sets, for the worker process
        self._tle_gen = 0
        self._pre: dict | None = None   # the satellites' check for the next frame, worked out ahead
        self._pre_lock, self._pre_busy, self.ahead_used = threading.Lock(), False, False
        self.worker = WORKER   # None: work out positions in this process (blocks it: ~30 s for 1 200 satellites)
        self._sat_ids: list[str] = []  # NORAD catalogue numbers: unique (names are not: "SL-3 R/B" ...)
        self._sat_groups: list[str] = []
        self.tle_error = ""
        self.tle_loaded_utc = ""
        self._tle_failed: dict[str, float] = {}  # group -> time of the last failed download
        self.src_file = self.dir / "sources.json"   # group -> where its list last came from (kept over restarts)
        try:
            self.tle_sources: dict[str, str] = {str(k): str(v) for k, v in json.loads(self.src_file.read_text()).items()}
        except (OSError, ValueError, AttributeError):
            self.tle_sources = {}
        self.st_file = Path(cfg.state_dir) / "spacetrack.json"   # the Space-Track login: on the Pi only, never returned
        self.spacetrack_fetch = self._spacetrack_fetch
        self.spacetrack_check = self._spacetrack_check   # () -> "" when the saved login works, else why not
        self.aircraft: list[dict] = []  # {id, callsign, lat, lon, alt_m, speed_ms, track_deg, vrate_ms, t}
        self.aircraft_error = ""
        self.aircraft_utc = 0.0
        # aircraft around another place the sky map is showing (not used for the camera's field)
        self._away = {"key": None, "aircraft": [], "utc": 0.0, "error": ""}
        self._budget = {"day": "", "used": 0}
        self.last_check: dict = {}
        # what each frame was held for (the page, the plan's log and the journal say it)
        self.dodges: list[dict] = []
        self.on_dodge = None   # set by the app: on_dodge(text) when a frame was held, or could not be kept clear
        self.waiting = ""
        self.scale_source = None  # () -> arcsec per unbinned pixel from plate solving, or None
        # () -> the observatory's height above the WGS84 ellipsoid in metres (GPS, else the mount's site), or None.
        # It matters for aircraft: 150 m off moves a plane 10 km away by almost 1 degree.
        self.height_source = None
        self._lock = threading.Lock()
        if camera is not None:
            camera.before_frame.append(self._before_frame)

    # ------------------------------------------------------------- settings
    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(TrafficSettings)}
        if unknown:
            raise ConfigError(f"unknown traffic setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(TrafficSettings, self.settings, changes)
        new.check()
        groups_changed = new.groups != self.settings.groups
        self.settings = new
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        if groups_changed:
            self._array = None
        return asdict(new)

    # ----------------------------------------------------------------- data
    @staticmethod
    def _fetch(url: str, timeout: float = 20.0) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https/http URLs
            return r.read()

    # ------------------------------------------------------- satellite lists
    def set_spacetrack(self, identity: str, password: str) -> dict:
        """The Space-Track login (empty: forget it). Kept readable by AstroCave only; never sent back."""
        identity, password = (identity or "").strip(), password or ""
        if not identity and not password:
            self.st_file.unlink(missing_ok=True)
        else:
            if not identity or not password or len(identity) > 200 or len(password) > 200:
                raise ConfigError("Space-Track needs the account's user name (e-mail) and password")
            self.st_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.st_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump({"identity": identity, "password": password}, f)
        self._tle_failed.clear()   # a new way in: try again now
        self._array = None
        if not self.st_file.exists():
            return {"spacetrack_set": False}
        # a login Space-Track refuses must not be saved without a word (the small fallback list would stay).
        try:
            err = self.spacetrack_check()
        except Exception as exc:  # noqa: BLE001 - not answering is not a wrong password
            err = f"Space-Track did not answer ({exc}): the login is saved and tried again with the next lists"
        if not err:
            for g, src in self.tle_sources.items():   # stand-in lists: fetch them again with the login now
                if src.startswith("SatNOGS"):
                    try:
                        os.utime(self.dir / f"{g}.txt", (0, 0))
                    except OSError:
                        pass
        return {"spacetrack_set": True, "login_ok": not err, "login_error": err}

    def _spacetrack_login(self):
        """An opener logged in to Space-Track with the saved login (raises ValueError when it is refused)."""
        import http.cookiejar
        import urllib.parse
        login = json.loads(self.st_file.read_text())
        from .netguard import opener as gated  # noqa: PLC0415 - its own opener, still behind the allowed sites
        opener = gated(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        opener.addheaders = [("User-Agent", USER_AGENT)]
        body = urllib.parse.urlencode({"identity": login["identity"], "password": login["password"]}).encode()
        with opener.open(f"{SPACETRACK}/ajaxauth/login", data=body, timeout=30) as r:   # noqa: S310
            if b"Failed" in r.read(200):
                raise ValueError("Space-Track refused the login: check the user name (e-mail) and password")
        return opener

    def _spacetrack_check(self) -> str:
        try:
            self._spacetrack_login()
        except ValueError as exc:
            return str(exc)
        return ""

    def _spacetrack_fetch(self, query: str, timeout: float = 90.0) -> bytes:
        """Log in to Space-Track (a cookie for this one request) and run one GP query; 3LE text back."""
        opener = self._spacetrack_login()
        url = f"{SPACETRACK}/basicspacedata/query/class/gp/{query}/orderby/NORAD_CAT_ID/format/3le"
        with opener.open(url, timeout=timeout) as r:   # noqa: S310 - fixed https URL
            return r.read()

    @staticmethod
    def _satnogs_pick(group: str, rows: list[dict], known: set[str] | None = None) -> bytes:
        """SatNOGS's whole list cut down to a group (as near as names and orbits allow), as 3-line TLE text.
        ``known``: for "visual", the catalogue numbers of the last real bright list (CelesTrak's pick of ~150):
        only those are refreshed. Without this, "visual" would take SatNOGS's whole list (thousands), the pass
        alerts would work out 12 h of passes for all of them every minute, and AstroCave would stop answering."""
        def keep(r: dict) -> bool:
            name = str(r.get("tle0", "")).upper()
            if group == "visual":
                return str(r.get("tle1", ""))[2:7].strip() in (known or set())
            if group == "active":
                return True
            if group == "stations":
                return any(k in name for k in ("ISS", "CSS", "TIANHE", "WENTIAN", "MENGTIAN"))
            if group == "geo":
                try:
                    return 0.99 <= float(str(r.get("tle2", ""))[52:63]) <= 1.01
                except ValueError:
                    return False
            return {"starlink": "STARLINK", "oneweb": "ONEWEB", "gps-ops": "NAVSTAR"}.get(group, "\0") in name
        out = [f"{r['tle0']}\n{r['tle1']}\n{r['tle2']}" for r in rows if r.get("tle1") and r.get("tle2") and keep(r)]
        return ("\n".join(out) + "\n").encode()

    def _bright_ids(self) -> set[str]:
        """The catalogue numbers on the last real bright list ("visual", up to VISUAL_MAX: a longer one is a
        fallback's whole catalogue, not the bright pick), else none."""
        f = self.dir / "visual.txt"
        try:
            ids = {ln[2:7].strip() for ln in f.read_text(errors="replace").splitlines() if ln.startswith("1 ")}
        except OSError:
            return set()
        return ids if len(ids) <= VISUAL_MAX else set()

    def _download(self, group: str) -> tuple[bytes, str, str]:
        """One group's list: CelesTrak, else Space-Track (with a login), else SatNOGS. (text, source, why Space-Track
        was not used when it should have been); raises the first source's error when none works."""
        tried: list[str] = []
        if group in ST_ONLY:
            if not self.st_file.exists():
                raise ValueError(f"{group} come from Space-Track only: add the Space-Track login (a free account) "
                                 "in the satellite settings")
            data = self.spacetrack_fetch(ST_QUERY[group])
            if b"\n1 " in data or data.startswith(b"1 ") or b"0 " in data[:3]:
                return data, "Space-Track", ""
            raise ValueError("Space-Track: " + data[:80].decode(errors="replace"))
        try:
            return self.fetch(CELESTRAK.format(group=group)), "CelesTrak", ""
        except urllib.error.HTTPError as exc:
            if exc.code == 403:
                raise   # CelesTrak answered "has not updated" (or refused): the caller decides
            tried.append(f"CelesTrak: {exc}")
        except Exception as exc:  # noqa: BLE001 - not answering: try the others
            tried.append(f"CelesTrak: {exc}")
        if group in ST_QUERY and self.st_file.exists():
            try:
                data = self.spacetrack_fetch(ST_QUERY[group])
                if b"\n1 " in data or data.startswith(b"1 ") or b"0 " in data[:3]:
                    return data, "Space-Track", ""
                raise ValueError(data[:80].decode(errors="replace"))
            except Exception as exc:  # noqa: BLE001
                tried.append(f"Space-Track: {exc}")
        try:
            rows = json.loads(self.fetch(SATNOGS))
            data = self._satnogs_pick(group, rows, self._bright_ids() if group == "visual" else None)
            if data.strip():
                st = next((t for t in tried if t.startswith("Space-Track")), "")
                return data, "SatNOGS (partial)", st
            tried.append("SatNOGS: none in this group")
        except Exception as exc:  # noqa: BLE001
            tried.append(f"SatNOGS: {exc}")
        raise ValueError("; ".join(tried))

    def load_tles(self, force: bool = False) -> None:
        """Download each group at most every 12 h (CelesTrak asks for no more than every 2 h)."""
        if Satrec is None:
            self.tle_error = "satellites need python3-sgp4 (sudo apt install python3-sgp4)"
            return
        if self._array is not None and not force:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        sats, names, groups, ids, errors, pairs = [], [], [], [], [], []
        seen = set()
        for g in self.settings.groups:
            f = self.dir / f"{g}.txt"
            # a stand-in list (SatNOGS) is tried again as often as a failure: the real one may answer by then
            max_age = TLE_RETRY_S if self.tle_sources.get(g, "").startswith("SatNOGS") else 12 * 3600
            stale = not f.exists() or time.time() - f.stat().st_mtime > max_age
            if stale and time.time() - self._tle_failed.get(g, 0.0) > TLE_RETRY_S:
                try:
                    data, source, why = self._download(g)
                    if b"1 " not in data:
                        raise ValueError(data[:80].decode(errors="replace"))
                    f.write_bytes(data)
                    self.tle_sources[g] = source
                    self._save_sources()
                    if why:
                        errors.append(f"{g}: {why} (SatNOGS's few used instead)")
                except urllib.error.HTTPError as exc:
                    body = exc.read()[:300].decode(errors="replace") if exc.fp else ""
                    exc.close()
                    if exc.code == 403 and "has not updated" in body and f.exists():
                        os.utime(f)  # CelesTrak: nothing newer than what we already have
                    else:
                        self._tle_failed[g] = time.time()
                        errors.append(f"{g}: {exc}")
                except Exception as exc:  # noqa: BLE001 - keep the old file if there is one
                    self._tle_failed[g] = time.time()
                    errors.append(f"{g}: {exc}")
            if not f.exists():
                continue
            lines = [ln.rstrip() for ln in f.read_text(errors="replace").splitlines() if ln.strip()]
            if g == "visual" and sum(1 for ln in lines if ln.startswith("1 ")) > VISUAL_MAX:
                errors.append(f"visual: {f.name} holds a whole catalogue, not the bright list: left out until "
                              "CelesTrak answers")   # a fallback's ~14 000 satellites are not "bright"
                continue
            for i in range(len(lines) - 2):
                if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 ") and not lines[i].startswith(("1 ", "2 ")):
                    num = lines[i + 1][2:7]
                    if num in seen:
                        continue
                    seen.add(num)
                    try:
                        sats.append(Satrec.twoline2rv(lines[i + 1], lines[i + 2]))
                        pairs.append((lines[i + 1], lines[i + 2]))
                    except Exception:  # noqa: BLE001 - one bad element set
                        continue
                    names.append(lines[i][2:].strip() if lines[i].startswith("0 ") else lines[i].strip())
                    groups.append(g)
                    ids.append(num.strip())
        self._use(pairs, names, groups, ids, sats)
        self.tle_error = "; ".join(errors)
        self.tle_loaded_utc = _utc()
        log.info("satellites: %d loaded (%s)%s", len(names), ", ".join(self.settings.groups),
                 f"; problems: {self.tle_error}" if errors else "")

    def _save_sources(self) -> None:
        try:
            write_atomic(self.src_file, json.dumps(self.tle_sources, indent=1) + "\n")
        except OSError:
            pass

    def _use(self, pairs: list[tuple[str, str]], names: list[str], groups: list[str], ids: list[str],
             sats: list | None = None) -> None:
        """Make this the loaded satellite list (each gets a new number: the worker process keeps it by that)."""
        sats = sats if sats is not None else [Satrec.twoline2rv(a, b) for a, b in pairs]
        with self._lock:
            # in blocks: propagating all ~16 000 at once over a frame's ~90 time steps took >1 GB on a 2 GB Pi;
            # a block's temporaries are a few MB
            self._arrays = [SatrecArray(sats[i:i + SAT_BLOCK]) for i in range(0, len(sats), SAT_BLOCK)]
            self._array = self._arrays or None   # loaded (the blocks), or None
            self._sats, self._sat_names, self._sat_groups, self._sat_ids = sats, names, groups, ids
            self._tle_pairs, self._tle_gen = list(pairs), next(_GEN)

    def _height_km(self) -> float:
        try:
            h = self.height_source() if self.height_source else None
        except Exception:  # noqa: BLE001 - no height: sea level
            h = None
        return float(h) / 1000.0 if isinstance(h, (int, float)) else 0.0

    def _site(self) -> tuple[float, float]:
        return self.mount._site(self.mount.device())  # noqa: SLF001

    def sat_index(self, key: str) -> int:
        """A loaded satellite by NORAD number (unique), or by name when that is unique."""
        self.load_tles()
        if key in self._sat_ids:
            return self._sat_ids.index(key)
        hits = [i for i, n in enumerate(self._sat_names) if n == key]
        if len(hits) == 1:
            return hits[0]
        raise ConfigError(f"no satellite {key!r} loaded" if not hits else
                          f"{len(hits)} satellites are called {key!r}: use its catalogue number")

    def sat_label(self, key: str) -> str:
        i = self.sat_index(key)
        return f"{self._sat_names[i]} ({self._sat_ids[i]})" if i < len(self._sat_ids) else self._sat_names[i]

    def sat_path(self, key: str, times: list[datetime]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(alt, az, sunlit) of one satellite (NORAD number, or a unique name) at ``times``."""
        i = self.sat_index(key)
        alt, az, lit = self.sat_altaz(times, SatrecArray([self._sats[i]]))
        return alt[0], az[0], lit[0]

    def sat_altaz(self, times: list[datetime], arr=None, site: tuple[float, float, float] | None = None,
                  index: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(alt, az, sunlit) arrays shaped (satellites, times), seen from the telescope or ``site``
        (lat, lon, height km): of every loaded satellite, of those at ``index``, or of the SatrecArray ``arr``.
        The loaded list is worked out in the worker process (satworker.py) so AstroCave keeps answering."""
        lat, lon, h_km = site or (*self._site(), self._height_km())
        jd = np.array([astro.julian_date(t) for t in times])
        g = np.radians(np.array([astro.gmst_hours(t) * 15.0 for t in times]))
        sun = []
        for t in times:  # Sun direction in the same (equator of date) frame
            sra, sdec = astro.sun_radec(t)
            a, d = math.radians(sra * 15), math.radians(sdec)
            sun.append([math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)])
        sun_a = np.array(sun)
        if arr is not None:
            return altaz_block(arr, jd, g, sun_a, lat, lon, h_km)
        self.load_tles()
        with self._lock:
            sats, pairs, gen = self._sats, self._tle_pairs, self._tle_gen
        if not sats:
            return None
        if self.worker is not None and len(pairs) == len(sats):
            return self.worker.altaz(gen, pairs, None if index is None else list(index), jd, g, sun_a,
                                     (lat, lon, h_km))
        pick = sats if index is None else [sats[i] for i in index]
        parts = [altaz_block(SatrecArray(pick[i:i + SAT_BLOCK]), jd, g, sun_a, lat, lon, h_km)
                 for i in range(0, len(pick), SAT_BLOCK)]
        release_memory()
        return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))  # type: ignore[return-value]

    # ------------------------------------------------------------ aircraft
    def refresh_aircraft(self, min_age_s: float) -> None:
        """Aircraft around the telescope (for the sky map and the camera's field)."""
        if self.settings.aircraft == "off" or time.time() - self.aircraft_utc < min_age_s:
            return
        try:
            self.aircraft, self.aircraft_error = self._get_aircraft(*self._site()), ""
        except Exception as exc:  # noqa: BLE001 - reported in the status
            self.aircraft_error = f"aircraft: {exc}"
        self.aircraft_utc = time.time()

    def away_aircraft(self, lat: float, lon: float, min_age_s: float) -> tuple[list[dict], str]:
        """Aircraft around another place shown on the sky map (a city, GPS or coordinates)."""
        s, w = self.settings, self._away
        if s.aircraft == "url":   # a local receiver hears only the aircraft near it
            return [], "aircraft: the local ADS-B receiver only sees aircraft near the telescope"
        key = (round(lat * 2) / 2, round(((lon + 180) % 360 - 180) * 2) / 2)
        if key != w["key"] or time.time() - w["utc"] >= min_age_s:
            try:
                w["aircraft"], w["error"] = self._get_aircraft(lat, lon), ""
            except Exception as exc:  # noqa: BLE001 - reported with the map
                w["aircraft"], w["error"] = [], f"aircraft: {exc}"
            w["key"], w["utc"] = key, time.time()
        return w["aircraft"], w["error"]

    def _get_aircraft(self, lat: float, lon: float) -> list[dict]:
        s = self.settings
        if s.aircraft in ("url", "adsblol"):
            if s.aircraft == "adsblol":  # only the site rounded to half a degree leaves the Pi
                la, lo = round(lat * 2) / 2, round(((lon + 180) % 360 - 180) * 2) / 2
                data = json.loads(self.fetch(ADSBLOL.format(lat=la, lon=lo, nm=120), 10.0))
            else:
                data = json.loads(self.fetch(s.aircraft_url, 5.0))
            now = float(data.get("now") or time.time())
            if now > 1e11:  # adsb.lol gives milliseconds, readsb seconds
                now /= 1000.0
            out = []
            for a in data.get("aircraft", data.get("ac")) or []:
                alt_ft = a.get("alt_geom", a.get("alt_baro"))
                if a.get("lat") is None or not isinstance(alt_ft, (int, float)):
                    continue
                out.append({"id": a.get("hex", ""), "callsign": str(a.get("flight", "")).strip(),
                            "lat": a["lat"], "lon": a["lon"], "alt_m": alt_ft * 0.3048,
                            "speed_ms": (a.get("gs") or 0) * 0.514444, "track_deg": a.get("track") or 0.0,
                            "vrate_ms": (a.get("geom_rate", a.get("baro_rate")) or 0) * 0.00508,
                            "t": now - float(a.get("seen_pos", 0))})
        else:
            day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if self._budget["day"] != day:
                self._budget = {"day": day, "used": 0}
            if self._budget["used"] >= s.opensky_daily_budget:
                raise DeviceError("OpenSky daily request budget used up (a local ADS-B receiver has no limit)")
            # only a box rounded to half a degree around the site leaves the Pi
            la, lo = round(lat * 2) / 2, round(((lon + 180) % 360 - 180) * 2) / 2
            url = OPENSKY.format(lamin=la - 1.5, lamax=la + 1.5, lomin=lo - 2.0, lomax=lo + 2.0)
            self._budget["used"] += 1
            data = json.loads(self.fetch(url, 10.0))
            out = []
            for st in data.get("states") or []:
                if st[6] is None or st[8]:
                    continue
                alt_m = st[13] if st[13] is not None else st[7]
                if alt_m is None:
                    continue
                out.append({"id": st[0], "callsign": (st[1] or "").strip(), "lat": st[6], "lon": st[5],
                            "alt_m": alt_m, "speed_ms": st[9] or 0.0, "track_deg": st[10] or 0.0,
                            "vrate_ms": st[11] or 0.0, "t": float(st[3] or data.get("time") or time.time())})
        return out

    def plane_altaz(self, times: list[datetime], aircraft: list[dict] | None = None,
                    site: tuple[float, float, float] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(alt, az, distance km) shaped (aircraft, times), extrapolated along track, seen from the
        telescope or ``site`` (lat, lon, height km)."""
        aircraft = self.aircraft if aircraft is None else aircraft
        if not aircraft:
            return None
        lat, lon, h_km = site or (*self._site(), self._height_km())
        obs = observer_ecef(lat, lon, h_km)
        ts = np.array([t.timestamp() for t in times])
        rows = []
        for a in aircraft:
            dt = ts - a["t"]
            dist = a["speed_ms"] * dt / 1000.0
            tr = math.radians(a["track_deg"])
            la = a["lat"] + np.degrees(dist * math.cos(tr) / EARTH_R)
            lo = a["lon"] + np.degrees(dist * math.sin(tr) / (EARTH_R * max(0.05, math.cos(math.radians(a["lat"])))))
            h = (a["alt_m"] + a["vrate_ms"] * dt) / 1000.0
            rows.append(np.stack([observer_ecef_vec(la, lo, h)], axis=0)[0])
        pos = np.array(rows)  # (N, T, 3)
        alt, az = enu_altaz(pos - obs, lat, lon)
        return alt, az, np.linalg.norm(pos - obs, axis=-1)

    # ------------------------------------------------------------- the map
    def sky(self, lat: float | None = None, lon: float | None = None) -> dict:
        """Objects above the horizon now, with a short path ahead, for the sky map: seen from the
        telescope, or from (lat, lon) when the map shows another place."""
        s = self.settings
        site = None
        if lat is not None and lon is not None:
            try:
                tlat, tlon = self._site()
            except DeviceError:
                tlat = tlon = None
            if tlat is None or abs(lat - tlat) > 0.01 or abs((lon - tlon + 180) % 360 - 180) > 0.01:
                site = (lat, lon, 0.0)
        out: dict = {"satellites": [], "aircraft": [], "errors": [e for e in (self.tle_error,) if e],
                     "site": None if site is None else {"lat": lat, "lon": lon}}
        now = self.clock()
        times = [now + timedelta(seconds=k * 10) for k in range(7)]  # now and the next minute
        if s.satellites:
            try:
                res = self.sat_altaz(times, site=site)
            except DeviceError as exc:
                out["errors"].append(str(exc))
                res = None
            if res is not None:
                alt, az, lit = res
                for i in np.nonzero(alt[:, 0] > 0)[0]:
                    out["satellites"].append({"name": self._sat_names[i], "group": self._sat_groups[i],
                                              "id": self._sat_ids[i] if i < len(self._sat_ids) else "",
                                              "alt": round(float(alt[i, 0]), 2), "az": round(float(az[i, 0]), 2),
                                              "sunlit": bool(lit[i, 0]),
                                              "path": [[round(float(alt[i, k]), 2), round(float(az[i, k]), 2)]
                                                       for k in range(1, len(times))]})
        if s.aircraft != "off":
            age = {"url": 5.0, "adsblol": 15.0}.get(s.aircraft, 120.0)
            if site is None:
                self.refresh_aircraft(age)
                planes, err = self.aircraft, self.aircraft_error
            else:
                planes, err = self.away_aircraft(lat, lon, age)
            if err:
                out["errors"].append(err)
            try:
                res = self.plane_altaz(times, planes, site)
            except DeviceError:
                res = None
            if res is not None:
                alt, az, dist = res
                for i, a in enumerate(planes):
                    if alt[i, 0] > -1:
                        out["aircraft"].append({"id": a["id"], "callsign": a["callsign"] or a["id"],
                                                "alt": round(float(alt[i, 0]), 2), "az": round(float(az[i, 0]), 2),
                                                "height_m": round(a["alt_m"]), "dist_km": round(float(dist[i, 0]), 1),
                                                "path": [[round(float(alt[i, k]), 2), round(float(az[i, k]), 2)]
                                                         for k in range(1, len(times))]})
        out["sgp4"] = Satrec is not None
        return out

    # ------------------------------------------------------- the camera field
    def field_radius(self) -> float:
        s = self.settings
        if s.fov_radius_deg:
            return s.fov_radius_deg
        scale = self.scale_source() if self.scale_source else None
        if self.camera is not None and scale:
            try:
                sensor = self.camera.status().get("sensor") or {}
            except DeviceError:
                sensor = {}
            w, h = sensor.get("width"), sensor.get("height")
            if w and h:
                return math.hypot(w, h) / 2 * scale / 3600.0
        return 1.0

    def _near_field(self, times: list[datetime], centre: np.ndarray, limit: float, count: int) -> list[int]:
        """The satellites that come anywhere near the field: every one at COARSE_S steps, kept when it is within the
        field's reach plus what the fastest satellite crosses in half a step (the fine pass then works on these few
        instead of every satellite at every 2 s step)."""
        if not count:
            return []
        stride = max(1, int(round(COARSE_S / max(1e-6, (times[1] - times[0]).total_seconds())))) if len(times) > 1 else 1
        pick = list(range(0, len(times), stride))
        if pick[-1] != len(times) - 1:
            pick.append(len(times) - 1)
        res = self.sat_altaz([times[i] for i in pick])
        if res is None or res[0].shape[0] != count:
            return list(range(count))   # cannot screen: every satellite (as before)
        alt, az, lit = res
        cosang = np.einsum("stk,tk->st", unit(alt, az), centre[pick])
        nearest = np.degrees(np.arccos(np.clip(cosang.max(axis=1), -1.0, 1.0)))
        reach = limit + MAX_SAT_RATE_DEG_S * COARSE_S / 2 + 1.0
        keep = (nearest <= reach) & (alt.max(axis=1) > -10.0) & lit.any(axis=1)
        return [int(i) for i in np.nonzero(keep)[0]]

    def _field(self, seconds: float, start: datetime | None = None):
        """The field's path over the next ``seconds`` from ``start``: (times, centre unit vectors, reach, step, the
        mount's RA/Dec), or None without a mount position."""
        m = self.mount.status()
        pos = m.get("position")
        if not m.get("connected") or not pos:
            return None
        lat, lon = self._site()
        start = start or self.clock()
        step = 2.0 if seconds <= 600 else 5.0
        n = int(math.ceil(seconds / step)) + 1
        times = [start + timedelta(seconds=k * step) for k in range(n)]
        ra, dec = pos["ra_hours"], pos["dec_deg"]
        tracking = bool(m.get("tracking"))
        calt, caz = [], []
        for t in times:  # the field moves with tracking; without tracking it stays fixed in alt/az
            if tracking:
                a, z = astro.altaz(astro.hour_angle(t, lon, ra), dec, lat)
            else:
                a, z = pos["alt_deg"], pos["az_deg"]
            calt.append(a)
            caz.append(z)
        return times, unit(np.array(calt), np.array(caz)), self.field_radius() + self.settings.margin_deg, step, \
            (ra, dec, tracking)

    def _sat_hits(self, times, centre, limit: float, step: float) -> list[dict]:
        names = list(self._sat_names)
        near = self._near_field(times, centre, limit, len(names))   # coarse screen
        res = self.sat_altaz(times, index=near) if near else None
        found = []
        # the list can reload (groups changed) between the positions and the names: IndexError
        if res is not None and res[0].shape[0] == len(near) and len(self._sat_names) == len(names):
            alt, az, lit = res
            ang, k = closest_approach(unit(alt, az), centre)
            # a satellite in Earth's shadow is dark: it leaves no trail, so only sunlit ones count
            for j in np.nonzero((ang <= limit) & (alt.max(axis=1) > 0) & lit.any(axis=1))[0]:
                found.append({"kind": "satellite", "name": names[near[j]], "sunlit": True,
                              "in_s": round(float(k[j]) * step, 1), "miss_deg": round(float(ang[j]), 2)})
        return found

    def crossings(self, seconds: float, start: datetime | None = None, satellites: bool | None = None) -> list[dict]:
        """Objects that will pass through the field (centred where the mount points) in the next ``seconds``
        (``satellites`` False: aircraft only, whatever the settings say)."""
        t0 = time.monotonic()
        f = self._field(seconds, start)
        if f is None:
            return []
        times, centre, limit, step, _where = f
        found = []
        if self.settings.satellites and satellites is not False:
            found += self._sat_hits(times, centre, limit, step)
        if self.settings.aircraft != "off":
            self.refresh_aircraft({"url": 5.0, "adsblol": 10.0}.get(self.settings.aircraft, 60.0))
            res = self.plane_altaz(times)
            if res is not None:
                alt, az, _ = res
                ang, k = closest_approach(unit(alt, az), centre)
                for i in np.nonzero((ang <= limit) & (alt.max(axis=1) > 0))[0]:
                    a = self.aircraft[i]
                    found.append({"kind": "aircraft", "name": a["callsign"] or a["id"], "in_s": round(float(k[i]) * step, 1),
                                  "miss_deg": round(float(ang[i]), 2)})
        found.sort(key=lambda f: f["in_s"])
        self.last_check = {"utc": _utc(), "seconds": seconds, "radius_deg": round(limit, 2), "found": found[:20],
                           "took_s": round(time.monotonic() - t0, 2)}
        return found

    # ----------------------------------------------- worked out ahead
    # A crossing check over a 300 s frame and its wait takes tens of seconds on a Pi (about 7 s for 60 s of sky),
    # and every Autorun light frame would start that much late. The satellites' part for the NEXT frame is now worked out
    # while this frame exposes (same target, same exposure), and is ready when the frame ends. Aircraft turn and are
    # cheap: they are still checked at the moment. A cache that does not cover the time asked, is old, or was made
    # for another place in the sky is never used.
    def _prefetch(self, start: datetime, seconds: float) -> None:
        if not self.settings.satellites:
            return
        with self._pre_lock:
            if self._pre_busy:
                return
            self._pre_busy = True

        def work() -> None:
            try:
                t0 = time.monotonic()
                f = self._field(seconds, start)
                if f is None:
                    return
                times, centre, limit, step, where = f
                hits = self._sat_hits(times, centre, limit, step)
                self._pre = {"start": start, "seconds": seconds, "where": where, "limit": limit, "hits": hits,
                             "made": time.monotonic(), "took_s": round(time.monotonic() - t0, 2),
                             "gen": self._tle_gen}
                log.debug("satellite check for the next frame worked out ahead in %.1f s", time.monotonic() - t0)
            except Exception as exc:  # noqa: BLE001 - the frame then checks at its start, as before
                log.info("satellite check ahead failed: %s", exc)
            finally:
                self._pre_busy = False
        threading.Thread(target=work, name="sat-ahead", daemon=True).start()

    def _sat_ahead(self, seconds: float) -> list[dict] | None:
        """The satellites crossing in the next ``seconds``, from the check worked out ahead; None when it does not
        apply (not made, old, another field, another list, or not covering the time)."""
        p = self._pre
        if not p or p.get("gen") != self._tle_gen or time.monotonic() - p["made"] > PREFETCH_MAX_AGE_S:
            return None
        m = self.mount.status()
        pos = m.get("position")
        if not m.get("connected") or not pos:
            return None
        ra, dec, tracking = p["where"]
        if not tracking or not m.get("tracking"):
            return None
        off_deg = math.hypot((pos["ra_hours"] - ra) * 15.0 * math.cos(math.radians(dec)), pos["dec_deg"] - dec)
        if off_deg > PREFETCH_SAME_DEG or abs(p["limit"] - (self.field_radius() + self.settings.margin_deg)) > 1e-6:
            return None
        now = self.clock()
        off = (now - p["start"]).total_seconds()
        if off < -PREFETCH_EARLY_S or off + seconds > p["seconds"]:
            return None
        off = max(off, 0.0)
        out = []
        for h in p["hits"]:
            t = h["in_s"] - off
            if t >= -CROSS_PAD_S:
                out.append({**h, "in_s": round(max(t, 0.0), 1)})
        return out

    def _frame_hits(self, seconds: float) -> list[dict]:
        """The crossings a frame must know about: satellites from the check worked out ahead when it applies,
        aircraft now; otherwise one check now (as before)."""
        sats = self._sat_ahead(seconds) if self.settings.satellites else None
        if sats is None:
            self.ahead_used = False
            return self.crossings(seconds)
        t0 = time.monotonic()
        air = self.crossings(seconds, satellites=False) if self.settings.aircraft != "off" else []
        found = sorted(sats + [h for h in air if h["kind"] == "aircraft"], key=lambda f: f["in_s"])
        self.ahead_used = True
        self.last_check = {"utc": _utc(), "seconds": seconds, "radius_deg": round(self._pre["limit"], 2),
                           "found": found[:20], "took_s": round(time.monotonic() - t0, 2), "ahead": True,
                           "ahead_took_s": self._pre.get("took_s")}
        return found

    def _before_frame(self, dev: str, cap: Capture) -> bool:
        """Autorun hook: hold the frame only as long as it takes for the field to be clear for the whole frame.

        Waiting in steps while anything crosses within the frame, up to ``max_wait_s``, and then taking the
        frame anyway wastes the whole wait when a crossing cannot be dodged. So it looks ``max_wait_s`` further ahead, finds the first start that leaves the frame
        clear, and waits for exactly that; when there is none within ``max_wait_s`` it starts at once (the
        crossing guard ends and retakes a frame when the guide camera sees the crossing early in it; a later
        trail is flagged for the stack)."""
        s = self.settings
        if not s.avoid:
            return False
        if cap.seconds < DODGE_MIN_S:
            # very short frames (Moon frames of a few ms) would wait minutes for a clear field: with ~20,000 satellites something always crosses a wide field soon, and in a few ms a
            # satellite moves a fraction of a pixel. Short frames are not worth dodging for
            return False
        waited = 0.0
        length = cap.seconds + 5.0
        # a 300 s frame among Starlink trains rarely finds a clear 305 s within 60 s; a long frame may
        # wait up to half its length (at most 5 min) for one
        limit = max(s.max_wait_s, min(cap.seconds * LONG_FRAME_WAIT_SHARE, LONG_FRAME_WAIT_MAX_S))
        dodged: list[dict] = []
        result = "clear"
        while True:
            budget = max(0.0, limit - waited)
            try:
                hits = self._frame_hits(length + budget)
            except Exception as exc:  # noqa: BLE001 - a prediction problem must not stop imaging
                log.warning("crossing check failed (%s); taking the frame", exc)
                break
            start = clear_start(hits, length, budget)
            if start is None:
                # no clear window: the least busy start in the budget, if it has fewer crossings than now
                best, n_best, n_now = least_busy_start(hits, length, budget)
                if best > 0 and n_best <= n_now // 2 and n_now - n_best >= 2:   # a real gain: half, and 2+ fewer
                    start, result = best, f"fewest crossings ({n_best} instead of {n_now})"
                else:
                    log.warning("frame %d: crossings cannot be avoided within %.0f s more; taking it now",
                                cap.index, budget)
                    result = "could not be avoided"
                    dodged = dodged or hits[:3]
                    break
            if start <= 0:
                break
            for h in hits:
                if h["in_s"] < start + CROSS_PAD_S and not any(d["name"] == h["name"] for d in dodged):
                    dodged.append(h)
            first = hits[0]
            self.waiting = f"waiting {start:.0f} s: {first['kind']} {first['name']} crosses the field"
            cap.state = "waiting"
            cap.note = (f"{first['kind']} {first['name']} crosses the field in {first['in_s']:.0f} s"
                        + (f" (+{len(hits) - 1} more)" if len(hits) > 1 else "") + f": starting in {start:.0f} s")
            pause = min(10.0, start)   # at most 10 s before looking again: predictions change (aircraft turn)
            for _ in range(max(1, int(round(pause / 0.5)))):
                if self.camera is not None and self.camera._abort.is_set():  # noqa: SLF001 - the Autorun's Stop
                    self.waiting = ""
                    raise _Aborted
                self.sleep(0.5)
            waited += pause
        count, index = getattr(cap, "count", 1), getattr(cap, "index", 0)
        if isinstance(count, int) and isinstance(index, int) and count > index:
            # the next frame of this run: its satellites worked out while this one exposes (it then starts on time)
            self._prefetch(self.clock() + timedelta(seconds=cap.seconds + PREFETCH_GAP_S), length + limit + PREFETCH_GAP_S)
        if waited:
            log.info("frame %d waited %.0f s for satellites/aircraft to pass", cap.index, waited)
            cap.state, cap.note = "exposing", ""
        self.waiting = ""
        if waited or result != "clear":
            self._dodged(cap, waited, dodged, result)
        return False

    def _dodged(self, cap, waited: float, objs: list[dict], result: str) -> None:
        what = ", ".join(f"{o['kind']} {o['name']} ({o.get('miss_deg', 0):.1f}° away)" for o in objs[:3]) \
            + (f" and {len(objs) - 3} more" if len(objs) > 3 else "")
        target = getattr(cap, "target", "") or ""
        text = (f"{target + ' ' if target else ''}frame {cap.index}: "
                + (f"waited {waited:.0f} s for {what or 'a crossing'} to pass" if waited and result == "clear" else
                   f"waited {waited:.0f} s, {result}: {what}" if waited else
                   f"{result} ({what}): taken now; if the guide camera sees it cross early in the frame, the frame is taken again, otherwise the trail is flagged for the stack to take out"))
        entry = {"utc": _utc(), "target": target, "frame": cap.index, "waited_s": round(waited, 1), "result": result,
                 "objects": [{k: o.get(k) for k in ("kind", "name", "miss_deg", "in_s")} for o in objs[:5]],
                 "text": text}
        self.dodges = (self.dodges + [entry])[-50:]
        if self.on_dodge is not None:
            try:
                self.on_dodge(text)
            except Exception as exc:  # noqa: BLE001
                log.info("dodge note: %s", exc)

    def status(self) -> dict:
        return {"settings": asdict(self.settings), "sgp4": Satrec is not None, "satellites_loaded": len(self._sat_names),
                "tle_loaded_utc": self.tle_loaded_utc, "tle_error": self.tle_error, "tle_sources": dict(self.tle_sources),
                "spacetrack_set": self.st_file.exists(), "aircraft": len(self.aircraft),
                "aircraft_error": self.aircraft_error, "opensky_used_today": self._budget["used"],
                "field_radius_deg": round(self.field_radius(), 2), "waiting": self.waiting, "last_check": self.last_check,
                "dodges": self.dodges[-10:]}


CROSS_PAD_S = 4.0   # a predicted crossing keeps the field busy this long either side of its closest approach
DODGE_MIN_S = 2.0   # frames shorter than this are never held for a crossing (a satellite barely moves)
COARSE_S = 20.0             # the coarse screen's step (s)
MAX_SAT_RATE_DEG_S = 1.6    # the fastest a satellite crosses the sky (a very low one overhead): what half a step can hide
LONG_FRAME_WAIT_SHARE = 0.5   # a long frame may wait up to this share of its length for a clear window ...
LONG_FRAME_WAIT_MAX_S = 300.0  # ... but never longer than this


def least_busy_start(hits: list[dict], length: float, budget: float, pad: float = CROSS_PAD_S) -> tuple[float, int, int]:
    """(start, crossings then, crossings now): the start within the budget that leaves the fewest crossings in the
    frame (the earliest of equals). For a frame no start keeps clear (the caller waits only when it at least halves the crossings)."""
    busy = [(h["in_s"] - pad, h["in_s"] + pad) for h in hits]
    def n(t: float) -> int:
        return sum(1 for a, b in busy if a < t + length and b > t)
    cands = sorted({0.0} | {round(b, 1) for _a, b in busy if 0 < b <= budget})
    now = n(0.0)
    best = min(cands, key=lambda t: (n(t), t))
    return best, n(best), now


def clear_start(hits: list[dict], length: float, budget: float, pad: float = CROSS_PAD_S) -> float | None:
    """The first delay (0..budget s) after which a frame of ``length`` s meets no crossing, or None."""
    busy = sorted((h["in_s"] - pad, h["in_s"] + pad) for h in hits)
    t = 0.0
    for a, b in busy:
        if b <= t:
            continue
        if a >= t + length:
            break
        t = b   # this crossing overlaps the frame: start after it
        if t > budget:
            return None
    return t if t <= budget else None


def observer_ecef_vec(lat: np.ndarray, lon: np.ndarray, h_km: np.ndarray) -> np.ndarray:
    """Vectorised geodetic -> Earth-fixed (km), shape (T, 3)."""
    p, lo = np.radians(lat), np.radians(lon)
    e2 = EARTH_F * (2 - EARTH_F)
    n = EARTH_A / np.sqrt(1 - e2 * np.sin(p) ** 2)
    return np.stack([(n + h_km) * np.cos(p) * np.cos(lo), (n + h_km) * np.cos(p) * np.sin(lo),
                     (n * (1 - e2) + h_km) * np.sin(p)], axis=-1)
