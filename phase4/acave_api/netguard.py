"""Allowed internet sites, in one place, so what goes out to the internet is known and limited.

Every request the app makes through urllib goes through one gate, installed once per process:
  - the local network (private and VPN addresses, .local, .lan, .arpa, .ts.net) always passes;
  - an internet site passes only when it is on SITES for this computer's role ("rig" or "mac");
  - anything else is refused (URLError "not on the allowed sites") and the refusal is recorded at once.
Use is counted per site and written to the audit record (the day record on a rig, a day file on the processing computer) at most
once every FLUSH_S per site: the site, its purpose and the count; never a path or a query (a bot token or an alert
topic sits in the path), never what was sent.

What may go out at all: sky coordinates and times for look-ups, the station's weather questions, the alert texts.
Never the site's latitude and longitude to science services, never frames, keys or archives (the AAVSO upload is
the user's, by hand).

ACAVE_NETGUARD=enforce (default) | watch (record, refuse nothing) | off. A site a user adds in their own settings
(their ntfy server, an AI service) is added with ``allow(host, purpose)``. No host imports.
"""

from __future__ import annotations

import ipaddress
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# host -> (purpose, roles). A leading "." means that domain and every name under it.
SITES: dict[str, tuple[str, tuple[str, ...]]] = {
    # alerts (rig)
    "ntfy.sh": ("phone alerts", ("rig", "mac")),
    "api.telegram.org": ("Telegram alerts and replies", ("rig",)),
    # weather (rig; the planner on the processing computer reads the rig)
    "api.weather.com": ("Weather Underground station + forecast", ("rig",)),
    "api.open-meteo.com": ("forecast models", ("rig", "mac")),
    "air-quality-api.open-meteo.com": ("haze and smoke forecast (aerosol optical depth)", ("rig", "mac")),
    "www.7timer.info": ("astronomy forecast", ("rig",)),
    "services.swpc.noaa.gov": ("space weather (aurora, solar)", ("rig",)),
    "api.ecowitt.net": ("Ecowitt cloud (only when the station is not on the local network)", ("rig",)),
    "dd.weather.gc.ca": ("Environment Canada model data (cloud, seeing, transparency)", ("rig", "mac")),
    "geo.weather.gc.ca": ("Environment Canada model maps", ("rig", "mac")),
    # the forecast map's Street and Topo bases, fetched only when that base is
    # shown, one tile at a time, cached a week
    "tile.openstreetmap.org": ("forecast map street base (OpenStreetMap tiles)", ("rig", "mac")),
    "tile.opentopomap.org": ("forecast map topo base (OpenTopoMap tiles)", ("rig", "mac")),
    "nomads.ncep.noaa.gov": ("NOAA forecast models", ("rig", "mac")),
    # sky pictures for framing (rig)
    "alasky.cds.unistra.fr": ("sky survey pictures (DSS, Pan-STARRS)", ("rig", "mac")),
    "alaskybis.cds.unistra.fr": ("sky survey pictures (mirror)", ("rig", "mac")),
    "skies.esac.esa.int": ("sky survey pictures (ESA mirror)", ("rig", "mac")),
    # the Sun (rig)
    "sdo.gsfc.nasa.gov": ("SDO pictures of the Sun for the Sun log", ("rig", "mac")),
    # sky news and objects (rig)
    "www.minorplanetcenter.net": ("comet and asteroid orbits", ("rig", "mac")),
    "ll.thespacedevs.com": ("launch schedule", ("rig",)),
    "science.nasa.gov": ("sky news", ("rig",)),
    "www.nasa.gov": ("sky news", ("rig",)),
    "www.esa.int": ("sky news", ("rig",)),
    "celestrak.org": ("satellite orbits", ("rig", "mac")),
    "www.space-track.org": ("satellite orbits", ("rig", "mac")),
    "db.satnogs.org": ("satellite names", ("rig", "mac")),
    "opensky-network.org": ("aircraft (trail naming)", ("rig", "mac")),
    "api.adsb.lol": ("aircraft (trail naming)", ("rig", "mac")),
    # pointing check (rig) and the science look-ups (processing computer, role "mac")
    "ssp.imcce.fr": ("known asteroids at a time and place in the sky (SkyBoT)", ("rig", "mac")),
    # path checks use JPL's positions (the MPCORB two-body path was 19" off
    # for 3392 Setouchi); geocentric, so only an object's name and times are sent, never the site
    "ssd.jpl.nasa.gov": ("JPL Horizons asteroid and comet positions (object and times only; never the site)", ("mac",)),
    "vizier.cfa.harvard.edu": ("star and variable catalogues (VizieR)", ("rig", "mac")),
    # Gaia DR4 for the point check (VizieR has no DR4 yet)
    "gea.esac.esa.int": ("Gaia DR4 star catalogue (ESA Gaia archive)", ("rig", "mac")),
    "vizier.cds.unistra.fr": ("star and variable catalogues (VizieR)", ("rig", "mac")),
    "apps.aavso.org": ("AAVSO comparison-star charts", ("mac",)),
    "www.mpe.mpg.de": ("historic M 31 novae", ("mac",)),
    "catalogs.mast.stsci.edu": ("Pan-STARRS catalogue", ("mac",)),
    "ps1images.stsci.edu": ("Pan-STARRS pictures", ("mac",)),
    "mast.stsci.edu": ("TESS and archive data", ("mac",)),
    "irsa.ipac.caltech.edu": ("ZTF light curves", ("mac",)),
    "www.legacysurvey.org": ("Legacy Survey pictures", ("mac",)),
    "simbad.harvard.edu": ("SIMBAD", ("mac",)),
    "www.wis-tns.org": ("Transient Name Server (read only)", ("mac",)),
    # local copies are refreshed from these (processing computer)
    "minorplanetcenter.net": ("MPCORB asteroid orbits (local copy)", ("mac",)),
    "cdsarc.cds.unistra.fr": ("catalogue files (local copies)", ("mac",)),
    "cdsarc.u-strasbg.fr": ("catalogue files (local copies)", ("mac",)),
}
LOCAL_SUFFIXES = (".local", ".lan", ".arpa", ".ts.net", ".internal")   # any .arpa name: home.arpa or a site's own
FLUSH_S = 600.0
MODES = ("enforce", "watch", "off")

_extra: dict[str, str] = {}
_counts: dict[str, int] = {}
_last: dict[str, float] = {}
_lock = threading.Lock()
_state = {"role": "rig", "record": None, "mode": "enforce", "installed": False}


def mode() -> str:
    m = os.environ.get("ACAVE_NETGUARD", _state["mode"]).strip().lower()
    return m if m in MODES else "enforce"


def allow(host: str, purpose: str) -> None:
    """A site from the user's own settings (their ntfy server, a chosen AI service)."""
    h = (host or "").strip().lower().rstrip(".")
    if h:
        _extra[h] = purpose[:80]


def is_local(host: str) -> bool:
    h = (host or "").strip().lower().rstrip(".").strip("[]")
    if not h or h == "localhost" or h.endswith(LOCAL_SUFFIXES) or "." not in h and ":" not in h:
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip in ipaddress.ip_network("100.64.0.0/10")


def purpose_of(host: str, role: str | None = None) -> str | None:
    """Why this computer may reach ``host``, or None when it may not."""
    h = (host or "").strip().lower().rstrip(".")
    role = role or _state["role"]
    if h in _extra:
        return _extra[h]
    for name, (why, roles) in SITES.items():
        if role in roles and (h == name or (name.startswith(".") and h.endswith(name))):
            return why
    return None


def check(url: str) -> str | None:
    """None when ``url`` may be opened; otherwise why not. Counts the use."""
    host = urllib.parse.urlsplit(url).hostname or ""
    if is_local(host):
        return None
    why = purpose_of(host)
    if why is not None:
        _count(host, why)
        return None
    _note(f"refused: {host} is not on the allowed sites", host=host, refused=True)
    return None if mode() == "watch" else f"{host} is not on the allowed sites (netguard)"


def _count(host: str, why: str) -> None:
    now = time.time()
    with _lock:
        _counts[host] = _counts.get(host, 0) + 1
        if now - _last.get(host, 0.0) < FLUSH_S:
            return
        n, _counts[host], _last[host] = _counts[host], 0, now
    _note(f"internet: {host} ({why}), {n} request(s) since the last note", host=host, count=n)


def _note(text: str, **details) -> None:
    rec = _state["record"]
    try:
        if rec is not None:
            rec(text, details)
    except Exception:  # noqa: BLE001 - the audit note never stops the request it notes
        pass


class Gate(urllib.request.BaseHandler):
    handler_order = 100   # before every other handler, and again on each redirect

    def _gate(self, req):
        if mode() != "off":
            why = check(req.full_url)
            if why:
                raise urllib.error.URLError(why)
        return req

    http_request = _gate
    https_request = _gate


def opener(*handlers) -> urllib.request.OpenerDirector:
    """An opener with the gate in front (for code that builds its own: cookies, no proxy)."""
    return urllib.request.build_opener(Gate(), *handlers)


def install(role: str, record=None) -> None:
    """Once per process, before any request. ``record(text, details)`` writes the audit note."""
    _state.update(role=role, record=record, installed=True)
    urllib.request.install_opener(opener())


def day_file_recorder(folder: Path):
    """For the processing computer (no rig day record): one JSON line per note in folder/YYYY-MM-DD.jsonl."""
    folder = Path(folder).expanduser()

    def rec(text: str, details: dict) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "text": text, **details})
        with open(folder / f"{time.strftime('%Y-%m-%d')}.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return rec
