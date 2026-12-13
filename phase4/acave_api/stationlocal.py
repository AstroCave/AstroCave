"""Your own weather station, read on the local network: locally sourced data, with the larger
forecasting models for what comes next.

Three ways in, none through the internet:
  - "ecowitt": the rig asks an Ecowitt gateway or console (GW1000/1100/1200/2000, HP2550/2560, WS3900 ...) for its
    live data, ``http://<gateway>/get_livedata_info``, every minute;
  - "push": the station sends to the rig itself. In the station's "Customized" / "Custom server" upload: server
    = the rig's address, port 8080, protocol Ecowitt (path /data/report/) or Wunderground (path
    /weatherstation/updateweatherstation.php). That covers Ecowitt and compatible stations,
    and anything WeeWX forwards;
  - consoles with no local upload of their own: a small computer running WeeWX reads the station (USB console,
    or its sensors' radio through an SDR stick and rtl_433) and pushes here in the Wunderground protocol.
Readings are only accepted from the local network; the station's own pass key or password in a push is dropped,
never kept. The live readings sit beside the forecast models (Open-Meteo's GFS/ECMWF/GEM/ICON, 7Timer, Wunderground):
the station is what is happening here, the models what is coming.

Units: everything is turned into °C, km/h, hPa, mm (the page shows °F and mph as the user prefers).
No host imports.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request

KINDS = ("", "ecowitt", "push")
STALE_S = 15 * 60      # a reading older than this is not "now"


def f_to_c(f) -> float | None:
    return None if f is None else round((float(f) - 32) * 5 / 9, 2)


def mph_to_kmh(v) -> float | None:
    return None if v is None else round(float(v) * 1.609344, 2)


def inhg_to_hpa(v) -> float | None:
    return None if v is None else round(float(v) * 33.8639, 1)


def in_to_mm(v) -> float | None:
    return None if v is None else round(float(v) * 25.4, 2)


def dew_point(t_c: float | None, rh: float | None) -> float | None:
    """Magnus formula (good to about 0.4 °C between -40 and +50 °C)."""
    if t_c is None or rh is None or rh <= 0:
        return None
    a, b = 17.62, 243.12
    g = math.log(rh / 100) + a * t_c / (b + t_c)
    return round(b * g / (a - g), 2)


def _num(v) -> float | None:
    if v is None:
        return None
    m = re.search(r"-?\d+(\.\d+)?", str(v))
    return float(m.group()) if m else None


def _fields(q: dict) -> dict:
    return {str(k).lower(): (v[0] if isinstance(v, list) else v) for k, v in q.items()}


def from_push(q: dict) -> dict:
    """A push in the Ecowitt or the Wunderground protocol (both send imperial units) -> a reading."""
    f = _fields(q)
    g = lambda *ks: next((_num(f[k]) for k in ks if k in f and str(f[k]).strip() not in ("", "-9999")), None)  # noqa: E731
    t = f_to_c(g("tempf"))
    rh = g("humidity")
    dew = f_to_c(g("dewptf")) if g("dewptf") is not None else dew_point(t, rh)
    r = {"temp_c": t, "humidity": rh, "dew_c": dew, "wind_kmh": mph_to_kmh(g("windspeedmph")),
         "gust_kmh": mph_to_kmh(g("windgustmph")), "wind_dir": g("winddir"),
         "pressure_hpa": inhg_to_hpa(g("baromrelin", "baromin", "baromabsin")),
         "rain_rate_mm": in_to_mm(g("rainratein", "rainin")), "rain_today_mm": in_to_mm(g("dailyrainin")),
         "solar_wm2": g("solarradiation"), "uv": g("uv"),
         "model": str(f.get("model") or f.get("stationtype") or f.get("softwaretype") or "")[:60]}
    return {k: v for k, v in r.items() if v not in (None, "")}


def _ecowitt_value(item: dict) -> tuple[float | None, str]:
    v = str(item.get("val", ""))
    unit = str(item.get("unit") or "")
    m = re.match(r"\s*(-?\d+(\.\d+)?)\s*(.*)", v)
    if not m:
        return None, unit
    return float(m.group(1)), (unit or m.group(3)).strip()


def _to_c(v, unit):
    return None if v is None else (f_to_c(v) if "F" in unit.upper() else v)


def _to_kmh(v, unit):
    if v is None:
        return None
    u = unit.lower()
    return round(v * 1.609344, 2) if "mph" in u else round(v * 3.6, 2) if "m/s" in u else \
        round(v * 1.852, 2) if "knot" in u else v


def _to_hpa(v, unit):
    if v is None:
        return None
    u = unit.lower()
    return round(v * 33.8639, 1) if "inhg" in u else round(v * 1.33322, 1) if "mmhg" in u else v


def _to_mm(v, unit):
    if v is None:
        return None
    return round(v * 25.4, 2) if "in" in unit.lower() else v


def from_ecowitt_live(d: dict) -> dict:
    """An Ecowitt gateway's /get_livedata_info answer -> a reading. Item codes (Ecowitt's local API): 0x02 outdoor
    temperature, 0x07 humidity, 0x03 dew point, 0x0A wind direction, 0x0B wind, 0x0C gust, 0x15 solar, 0x17 UV;
    rain 0x0E rate, 0x10 today; wh25 holds the pressures."""
    r: dict = {}
    for it in d.get("common_list") or []:
        v, u = _ecowitt_value(it)
        code = str(it.get("id", "")).lower()
        if code == "0x02":
            r["temp_c"] = _to_c(v, u)
        elif code == "0x07":
            r["humidity"] = v
        elif code == "0x03":
            r["dew_c"] = _to_c(v, u)
        elif code == "0x0a":
            r["wind_dir"] = v
        elif code == "0x0b":
            r["wind_kmh"] = _to_kmh(v, u)
        elif code == "0x0c":
            r["gust_kmh"] = _to_kmh(v, u)
        elif code == "0x15":
            r["solar_wm2"] = v
        elif code == "0x17":
            r["uv"] = v
    for it in (d.get("rain") or []) + (d.get("piezoRain") or []):
        v, u = _ecowitt_value(it)
        code = str(it.get("id", "")).lower()
        if code == "0x0e" and "rain_rate_mm" not in r:
            r["rain_rate_mm"] = _to_mm(v, u)
        elif code == "0x10" and "rain_today_mm" not in r:
            r["rain_today_mm"] = _to_mm(v, u)
    for w in d.get("wh25") or []:
        rel = w.get("rel") or w.get("abs")
        v = _num(rel)
        if v is not None:
            r["pressure_hpa"] = _to_hpa(v, str(rel))   # the unit is in the value ("1012.3 hPa", "29.89 inHg")
    if r.get("dew_c") is None:
        r["dew_c"] = dew_point(r.get("temp_c"), r.get("humidity"))
    r["model"] = "Ecowitt gateway"
    return {k: v for k, v in r.items() if v is not None}


def pull(kind: str, host: str, fetch=None, timeout: float = 8.0) -> dict:
    """Ask an Ecowitt gateway on the local network now."""
    from .netguard import is_local
    h = host.split(":")[0].strip("[]")
    if not is_local(h):
        raise ValueError("the station must be on the local network (an address like 192.168.x.x or name.local)")

    def get(url):
        if fetch is not None:
            return fetch(url)
        with urllib.request.urlopen(url, timeout=timeout) as r:   # noqa: S310 - local network only (checked)
            return r.read()
    if kind == "ecowitt":
        return from_ecowitt_live(json.loads(get(f"http://{host}/get_livedata_info")))
    raise ValueError(f"station kind {kind!r} is not asked; it pushes")


def stamp(reading: dict, source: str, clock=time.time) -> dict:
    return {**reading, "source": source, "t": clock(),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clock()))}


def fresh(reading: dict | None, clock=time.time) -> bool:
    return bool(reading) and clock() - float(reading.get("t") or 0) <= STALE_S
