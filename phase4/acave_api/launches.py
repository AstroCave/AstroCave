"""Upcoming rocket launches (Launch Library 2, The Space Devs; free, about 15 requests an hour).

Nothing about the site is sent: the upcoming list is global, and AstroCave works out each pad's distance
and direction itself. Refreshed every 6 hours. Notes per launch:
* "twilight plume": within ~1,500 km while the Sun is 4-18 deg below the horizon at the site, the
  exhaust high up is still sunlit against a dark sky (the "jellyfish"): a big, bright cloud;
* "visible": within ~1,000 km after dark: the rocket can climb above the local horizon.
"""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.request
from datetime import datetime, timezone

from . import astro

log = logging.getLogger(__name__)
LL2 = "https://ll.thespacedevs.com/2.3.0/launches/upcoming/?limit=40&mode=normal"
USER_AGENT = "ACave/1 (open astro controller)"


def distance_azimuth(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """Great-circle distance (km) and initial bearing (deg) from 1 to 2."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    d = 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))
    az = math.degrees(math.atan2(math.sin(dl) * math.cos(p2),
                                 math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))) % 360
    return d, az


class LaunchService:
    def __init__(self, site, fetch=None) -> None:
        self.site = site
        self.fetch = fetch or self._fetch
        self.raw: list[dict] = []
        self.at = 0.0
        self.error = ""

    @staticmethod
    def _fetch(url: str, timeout: float = 20.0) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URL
            return r.read()

    def refresh(self, force: bool = False) -> None:
        if not force and time.time() - self.at < 6 * 3600:
            return
        try:
            self.raw = json.loads(self.fetch(LL2)).get("results", [])
            self.at, self.error = time.time(), ""
        except Exception as exc:  # noqa: BLE001 - keep the last list
            self.error = f"launches: {exc}"
            self.at = time.time() - 6 * 3600 + 1800  # retry in 30 minutes

    def upcoming(self, days: float = 30.0) -> list[dict]:
        self.refresh()
        try:
            lat, lon = self.site()
        except Exception:  # noqa: BLE001 - no mount: no distances
            lat = lon = None
        now = datetime.now(timezone.utc)
        out = []
        for r in self.raw:
            try:
                net = datetime.fromisoformat(r["net"].replace("Z", "+00:00"))
            except (KeyError, ValueError):
                continue
            hours = (net - now).total_seconds() / 3600
            if hours < -2 or hours > days * 24:
                continue
            pad = r.get("pad") or {}
            item = {"name": r.get("name", ""), "net_utc": net.strftime("%Y-%m-%dT%H:%MZ"),
                    "status": (r.get("status") or {}).get("abbrev", ""), "pad": pad.get("name", ""),
                    "location": (pad.get("location") or {}).get("name", ""),
                    "orbit": ((r.get("mission") or {}).get("orbit") or {}).get("abbrev", ""), "in_hours": round(hours, 1)}
            try:
                plat, plon = float(pad["latitude"]), float(pad["longitude"])
            except (KeyError, TypeError, ValueError):
                plat = plon = None
            if lat is not None and plat is not None:
                d, az = distance_azimuth(lat, lon, plat, plon)
                sra, sdec = astro.sun_radec(net)
                sun = astro.altaz(astro.hour_angle(net, lon, sra), sdec, lat)[0]
                item.update({"distance_km": round(d), "azimuth_deg": round(az), "sun_alt_at_site": round(sun, 1)})
                notes = []
                if d <= 1500 and -18 <= sun <= -4:
                    notes.append("twilight plume likely: a big bright exhaust cloud, low in the sky")
                elif d <= 1000 and sun < -18:
                    notes.append("may be visible climbing low in the sky")
                if notes:
                    item["note"] = "; ".join(notes)
            out.append(item)
        out.sort(key=lambda i: i["net_utc"])
        return out

    def status(self) -> dict:
        return {"error": self.error, "count": len(self.raw)}
