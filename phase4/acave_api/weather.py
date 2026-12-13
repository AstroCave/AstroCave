"""Weather for the observatory: forecasts, and holding Autorun frames under cloud.

Sources (free, no key; only the site rounded to a quarter degree leaves the Pi):
* Open-Meteo, four models in one request (GFS, ECMWF, GEM, ICON): each hour's cloud is their middle value (with
  the spread), rain the highest chance any gives; low/mid/high cloud, wind, humidity, dew point and temperature from
  NOAA GFS. Refreshed hourly. Data CC BY 4.0 (Open-Meteo).
* 7Timer! ASTRO: astronomical seeing and transparency (and its own cloud estimate), 3-hourly.
  Refreshed every 3 hours.

Autorun sky checks (both off by default), looked at before each light frame:
* ``hold_cloud_pct``: warn while the forecast total cloud cover for now is above this;
* ``hold_star_drop``: warn when the last frame shows far fewer stars than the target's usual frames
  (clouds or fog arriving that the forecast missed).
Cloud checks are warnings, not a halt: these never hold,
stop or park a plan. A warning goes to the page and the phone (with Stop plan / Park buttons for the user) with the
frame's numbers (stars, HFR, sky level), once per target and reason every WARN_EVERY_S; the frames go on. The
setting names are kept so existing rigs' settings load; ``max_hold_min`` is no longer used. Rain and the roof
interlock are safety, handled elsewhere, and still act.

Users can choose Open-Meteo or another weather source: the
forecast source is a setting. ``wunderground`` adds, beside Open-Meteo's hourly timeline (still used for the clear
hours and the cloud hold: a personal-weather-station key has no hourly forecast), Wunderground's own tonight (cloud,
chance of rain, its words) and the user's station's live readings. The key comes free with a station that uploads
to Wunderground; it is typed into the page, kept in its own file (0600) and never sent back or logged.
"""

from __future__ import annotations

import json
import logging
import os
import re
import statistics
import time
import urllib.request
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta, timezone

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings
from . import astro
from .camera import CameraService, Capture
from .config import ApiConfig

log = logging.getLogger(__name__)
OPEN_METEO = ("https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=cloud_cover,"
              "cloud_cover_low,cloud_cover_mid,cloud_cover_high,wind_speed_10m,wind_gusts_10m,relative_humidity_2m,"
              "dew_point_2m,temperature_2m,precipitation_probability&models=gfs_seamless,ecmwf_ifs025,gem_seamless,icon_seamless"
              "&timezone=UTC"
              "&forecast_days=7&wind_speed_unit=kmh")
# a local station, followed up with larger forecasting models: haze and smoke, the aerosol
# optical depth (CAMS, through Open-Meteo, free), what sets the sky's transparency beside cloud and water vapour
AIR_QUALITY = ("https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}"
               "&hourly=aerosol_optical_depth,dust&forecast_days=3")
HAZE = ((0.1, "clean"), (0.2, "light haze"), (0.4, "hazy"), (99.0, "smoke or heavy haze"))   # by AOD at 550 nm


def haze_word(aod: float | None) -> str | None:
    return None if aod is None else next(w for lim, w in HAZE if aod < lim)


SEVENTIMER = "https://www.7timer.info/bin/astro.php?lon={lon}&lat={lat}&ac=0&unit=metric&output=json&tzshift=0"
# 7Timer scales -> human values
SEVEN_CLOUD = {1: 3, 2: 12, 3: 25, 4: 37, 5: 50, 6: 62, 7: 75, 8: 87, 9: 97}  # % (middle of each band)
SEVEN_SEEING = {1: "<0.5\"", 2: "0.5-0.75\"", 3: "0.75-1\"", 4: "1-1.25\"", 5: "1.25-1.5\"", 6: "1.5-2\"", 7: "2-2.5\"",
                8: ">2.5\""}
SEVEN_TRANSP = {1: "<0.3", 2: "0.3-0.4", 3: "0.4-0.5", 4: "0.5-0.6", 5: "0.6-0.7", 6: "0.7-0.85", 7: "0.85-1", 8: ">1"}
USER_AGENT = "ACave/1 (open astro controller)"
SOURCES = ("open-meteo", "wunderground")
# The general picture is not enough; be smart about the hourly. Models disagree: one night GFS alone put a cloud band
# at 10-11 pm and cleared after, while ECMWF had it clear until about 2 am, then 50-70 %. Four models in the one free request: each hour's cloud is their middle
# value, with the spread; rain is the highest chance any of them gives.
MODELS = (("gfs_seamless", "GFS"), ("ecmwf_ifs025", "ECMWF"), ("gem_seamless", "GEM"), ("icon_seamless", "ICON"))
CLEAR_PCT = 30      # an hour is clear when the models' middle value is under this
AGREE_PCT = 50      # ... and the models agree on it unless two or more of them are over this (one outlier of four
                    # is not a disagreement: ICON alone once called a whole clear night cloudy)
WU_NOW = ("https://api.weather.com/v2/pws/observations/current?stationId={station}&format=json&units=m"
          "&numericPrecision=decimal&apiKey={key}")
WU_DAILY = ("https://api.weather.com/v3/wx/forecast/daily/5day?geocode={lat:.2f},{lon:.2f}&format=json&units={units}"
            "&language=en-US&apiKey={key}")
WU_NOW_S, WU_DAILY_S = 600, 1800   # station every 10 min, forecast every 30 min (a station key allows 1500 calls a day)
WARN_EVERY_S = 1800   # a sky warning for one target and reason at most this often


@dataclass
class WeatherSettings:
    enabled: bool = True
    hold_cloud_pct: int = 0  # 0 = off
    hold_star_drop: bool = False
    star_drop_ratio: float = 0.3  # "far fewer": below this fraction of the target's usual star count
    max_hold_min: float = 60.0
    source: str = "open-meteo"   # or "wunderground" (needs the station ID and its key)
    wu_station: str = ""         # the user's own Wunderground station ID, e.g. KABCDEF12
    # a weather station on the local network, read here (stationlocal.py):
    # "" none, "ecowitt" (the rig asks the gateway), "push" (the station sends to the rig)
    station_kind: str = ""
    station_host: str = ""       # the gateway's local address (ecowitt); for push: only this address is accepted

    def check(self) -> None:
        if self.source not in SOURCES:
            raise ConfigError(f"forecast source: {' or '.join(SOURCES)}")
        from .stationlocal import KINDS as ST_KINDS  # noqa: PLC0415
        if self.station_kind not in ST_KINDS:
            raise ConfigError("local station: none, ecowitt or push")
        if self.station_host:
            from .netguard import is_local  # noqa: PLC0415
            if not re.fullmatch(r"[A-Za-z0-9.\-:\[\]]{1,80}", self.station_host) or \
                    not is_local(self.station_host.split(":")[0].strip("[]")):
                raise ConfigError("the station's address must be on the local network (e.g. 192.168.1.50 or gw2000.local)")
        if self.station_kind == "ecowitt" and not self.station_host:
            raise ConfigError("give the Ecowitt gateway's local address")
        if self.wu_station and not re.fullmatch(r"[A-Za-z0-9]{3,24}", self.wu_station):
            raise ConfigError("the Wunderground station ID is letters and digits only (e.g. KABCDEF12)")
        if not 0 <= self.hold_cloud_pct <= 100 or not 0.05 <= self.star_drop_ratio <= 0.9:
            raise ConfigError("cloud limit 0-100 %, star drop ratio 0.05-0.9")
        if not 1 <= self.max_hold_min <= 600:
            raise ConfigError("hold at most 1-600 minutes")


def _round(v: float, step: float = 0.25) -> float:
    return round(v / step) * step


class WeatherService:
    def __init__(self, cfg: ApiConfig, site, camera: CameraService | None = None, fetch=None,
                 sleep=time.sleep, clock=astro.now) -> None:
        self.cfg, self.site, self.camera = cfg, site, camera
        self.fetch = fetch or self._fetch
        self.sleep, self.clock = sleep, clock
        self.file = cfg.state_dir / "weather.json"
        self.wu_key_file = cfg.state_dir / "weather-wu.key"   # 0600, never sent back
        self.wu: dict = {}
        self.wu_now_at = self.wu_daily_at = 0.0
        self.wu_error = ""
        self.local: dict = {}        # the local station's last reading (stationlocal.stamp)
        self.local_at = 0.0
        self.local_error = ""
        self.settings = WeatherSettings()
        try:
            data = json.loads(self.file.read_text())
            self.settings = WeatherSettings(**{k: v for k, v in data.items() if k in {f.name for f in fields(WeatherSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        self.gfs: dict = {}
        self.seven: list[dict] = []
        self.gfs_at = self.seven_at = 0.0
        self.air: dict = {}
        self.air_at = 0.0
        # Environment Canada's seeing and transparency for this site, read on the processing computer
        # from the RDPS GRIB2 grids and posted here (the Pi has no GRIB reader): {"source", "run", "hours": [...]}
        self.astro: dict = {}
        self.astro_file = cfg.state_dir / "weather-astro.json"
        try:
            self.astro = json.loads(self.astro_file.read_text())
        except (OSError, ValueError):
            self.astro = {}
        self.error = ""
        self.holding = ""   # always "" now (nothing holds); kept for the API's shape
        self.warning: dict = {}   # the last sky warning: {"utc", "target", "why", "text", "stars", "hfr", "sky"}
        self.on_warn = None   # set by the app: fn(text, info) -> the phone (Stop plan / Park buttons) + the audit record
        self._warned: dict[tuple, float] = {}   # (target, kind) -> when last warned
        self._stars: dict[str, list[int]] = {}  # target -> star counts of its frames
        if camera is not None:
            camera.before_frame.append(self._before_frame)

    def update_settings(self, changes: dict) -> dict:
        changes = dict(changes)
        key = str(changes.pop("wu_key", "") or "").strip()
        if changes.pop("wu_key_clear", False):
            self.wu_key_file.unlink(missing_ok=True)
            self.wu = {}
        if key:
            if not re.fullmatch(r"[A-Za-z0-9]{16,64}", key):
                raise ConfigError("that does not look like a Wunderground API key (letters and digits, 32 long)")
            self.wu_key_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.wu_key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(key)
            os.chmod(self.wu_key_file, 0o600)
            self.wu_now_at = self.wu_daily_at = 0.0   # fetch with it at once
        if "wu_station" in changes:
            changes["wu_station"] = str(changes["wu_station"] or "").strip().upper()
        unknown = set(changes) - {f.name for f in fields(WeatherSettings)}
        if unknown:
            raise ConfigError(f"unknown weather setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(WeatherSettings, self.settings, changes)
        new.check()
        self.settings = new
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        return asdict(new)

    @staticmethod
    def _fetch(url: str, timeout: float = 15.0) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URLs
            return r.read()

    def refresh(self, force: bool = False) -> None:
        if not self.settings.enabled:
            return
        lat, lon = self.site()
        la, lo = _round(lat), _round((lon + 180) % 360 - 180)
        errors = []
        if force or time.time() - self.gfs_at > 3600:
            try:
                self.gfs = json.loads(self.fetch(OPEN_METEO.format(lat=la, lon=lo)))["hourly"]
                self.gfs_at = time.time()
            except Exception as exc:  # noqa: BLE001 - keep the last forecast
                errors.append(f"GFS forecast: {exc}")
                self.gfs_at = time.time() - 3000  # retry in 10 minutes
        if force or time.time() - self.seven_at > 3 * 3600:
            try:
                d = json.loads(self.fetch(SEVENTIMER.format(lat=la, lon=lo)))
                init = datetime.strptime(d["init"], "%Y%m%d%H").replace(tzinfo=timezone.utc)
                self.seven = [{"utc": init + timedelta(hours=p["timepoint"]), "seeing": p.get("seeing"),
                               "transparency": p.get("transparency"), "cloud": p.get("cloudcover")}
                              for p in d.get("dataseries", [])]
                self.seven_at = time.time()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"7Timer: {exc}")
                self.seven_at = time.time() - 3 * 3600 + 600
        if force or time.time() - self.air_at > 3 * 3600:
            try:
                self.air = json.loads(self.fetch(AIR_QUALITY.format(lat=la, lon=lo)))["hourly"]
                self.air_at = time.time()
            except Exception as exc:  # noqa: BLE001 - haze is an addition: keep the last one
                errors.append(f"haze (aerosol) forecast: {exc}")
                self.air_at = time.time() - 3 * 3600 + 900
        self.error = "; ".join(errors)
        if self.settings.source == "wunderground":
            self._wunderground(force)
        if self.settings.station_kind == "ecowitt" and (force or time.time() - self.local_at > 60):
            self._pull_station()

    def _pull_station(self) -> None:
        from . import stationlocal  # noqa: PLC0415
        self.local_at = time.time()
        try:
            r = stationlocal.pull("ecowitt", self.settings.station_host, fetch=lambda u: self.fetch(u, 8.0))
            if r:
                self.local, self.local_error = stationlocal.stamp(r, "Ecowitt gateway (local)"), ""
        except Exception as exc:  # noqa: BLE001 - keep the last reading
            self.local_error = f"station {self.settings.station_host}: {str(exc)[:160]}"

    def receive(self, fields: dict, sender: str, protocol: str) -> dict:
        """A push from the station (Ecowitt or Wunderground protocol). Only from the local network, and only from
        the set address when one is set; its pass key or password is never kept."""
        from . import stationlocal  # noqa: PLC0415
        from .netguard import is_local  # noqa: PLC0415
        if self.settings.station_kind != "push":
            raise ConfigError("the local station is not set to push (Settings: Sky > Weather)")
        if not is_local(sender):
            raise ConfigError("a station push is taken from the local network only")
        want = self.settings.station_host.split(":")[0].strip("[]")
        if want and want != sender and not want.endswith(".local"):
            raise ConfigError("not the station's address")
        r = stationlocal.from_push(fields)
        if not r:
            raise ConfigError("no readings in that upload")
        self.local = stationlocal.stamp(r, f"{r.get('model') or 'station'} ({protocol} push, local)")
        self.local_at, self.local_error = time.time(), ""
        return self.local

    ASTRO_WORDS = {0: "cloud", 1: "very bad", 2: "poor", 3: "average", 4: "good", 5: "excellent"}

    def set_astro(self, d: dict) -> dict:
        """The astronomy forecast for this site from the processing computer (seeing and transparency, 0-5)."""
        rows = []
        for r in (d.get("hours") or [])[:200]:
            utc = str(r.get("utc") or "")
            if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\dZ", utc):
                continue
            row = {"utc": utc}
            for k in ("seeing", "transparency"):
                v = r.get(k)
                if isinstance(v, (int, float)) and 0 <= v <= 5:
                    row[k] = int(v)
            rows.append(row)
        if not rows:
            raise ConfigError("no forecast hours")
        self.astro = {"source": str(d.get("source") or "")[:60], "run": str(d.get("run") or "")[:20],
                      "received_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "hours": rows}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.astro_file, json.dumps(self.astro) + "\n")
        return {"run": self.astro["run"], "hours": len(rows)}

    def grid_site(self) -> dict:
        """This rig's position rounded to the forecast grid (0.05 deg, about 5 km), for the processing computer on
        the local network, so it can read this site's values from the grids it downloads."""
        lat, lon = self.site()
        return {"lat": round(lat * 20) / 20, "lon": round(((lon + 180) % 360 - 180) * 20) / 20}

    def station(self) -> dict | None:
        """The station reading for "now": the local station when fresh, else the Wunderground station."""
        from . import stationlocal  # noqa: PLC0415
        if stationlocal.fresh(self.local):
            return self.local
        st = (self.wunderground() or {}).get("station")
        return st or None

    def _wu_key(self) -> str:
        try:
            return self.wu_key_file.read_text().strip()
        except OSError:
            return ""

    def _wunderground(self, force: bool = False) -> None:
        """The user's station now and Wunderground's tonight. Errors never carry the key."""
        key, st = self._wu_key(), self.settings.wu_station
        if not key or not st:
            self.wu_error = "Wunderground: give your station ID and its API key"
            return
        errs = []

        def clean(exc: Exception) -> str:
            return str(exc).replace(key, "…")[:160]
        if force or time.time() - self.wu_now_at > WU_NOW_S:
            try:
                o = (json.loads(self.fetch(WU_NOW.format(station=st, key=key))).get("observations") or [{}])[0]
                m = o.get("metric") or {}
                self.wu["station"] = {"id": o.get("stationID") or st, "utc": o.get("obsTimeUtc"),
                                      "lat": o.get("lat"), "lon": o.get("lon"), "temp_c": m.get("temp"),
                                      "dew_c": m.get("dewpt"), "humidity": o.get("humidity"),
                                      "wind_kmh": m.get("windSpeed"), "gust_kmh": m.get("windGust"),
                                      "wind_dir": o.get("winddir"), "pressure_hpa": m.get("pressure"),
                                      "rain_rate_mm": m.get("precipRate"), "rain_today_mm": m.get("precipTotal")}
                self.wu_now_at = time.time()
            except Exception as exc:  # noqa: BLE001 - keep the last reading
                errs.append(f"station {st}: {clean(exc)}")
                self.wu_now_at = time.time() - WU_NOW_S + 120
        if force or time.time() - self.wu_daily_at > WU_DAILY_S:
            try:
                s_ = self.wu.get("station") or {}
                if s_.get("lat") is not None:   # the station's own place (already public on Wunderground)
                    lat, lon = float(s_["lat"]), float(s_["lon"])
                else:
                    lat, lon = self.site()
                    lat, lon = _round(lat), _round((lon + 180) % 360 - 180)
                lon = (lon + 180) % 360 - 180
                d = json.loads(self.fetch(WU_DAILY.format(lat=lat, lon=lon, key=key, units="m")))
                parts = wu_parts(d)
                try:   # the forecast words in US units (F) as well as metric
                    us = wu_parts(json.loads(self.fetch(WU_DAILY.format(lat=lat, lon=lon, key=key, units="e"))))
                    for a, b in zip(parts, us):
                        if a["name"] == b["name"]:
                            a["words_us"] = b["words"]
                except Exception as exc:  # noqa: BLE001 - the metric words still show
                    log.info("Wunderground US-unit words: %s", clean(exc))
                self.wu["parts"] = parts
                self.wu["daily_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
                self.wu_daily_at = time.time()
            except Exception as exc:  # noqa: BLE001
                errs.append(f"forecast: {clean(exc)}")
                self.wu_daily_at = time.time() - WU_DAILY_S + 300
        self.wu_error = ("Wunderground " + "; ".join(errs)) if errs else ""

    def wunderground(self) -> dict | None:
        """What the page shows from Wunderground: tonight, the next parts, the station; None when not chosen."""
        if self.settings.source != "wunderground":
            return None
        parts = self.wu.get("parts") or []
        tonight = next((p for p in parts if p.get("night")), None)
        return {"station": self.wu.get("station"), "tonight": tonight, "parts": parts[:6],
                "updated_utc": self.wu.get("daily_utc", ""), "error": self.wu_error}

    def hours(self, count: int = 48, since: datetime | None = None) -> list[dict]:
        """``count`` hours from now (or from ``since``): GFS values, 7Timer seeing/transparency, dark or not."""
        g = self.gfs or {}
        times = g.get("time") or []
        now = (since or self.clock()).replace(minute=0, second=0, microsecond=0)
        try:
            lat, lon = self.site()
        except DeviceError:
            lat = lon = None
        out = []
        for i, ts in enumerate(times):
            t = datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)
            if t < now or len(out) >= count:
                continue
            row = {"utc": t.strftime("%Y-%m-%dT%H:%MZ")}

            def val(k, m=None):
                col = g.get(f"{k}_{m}") if m else None
                if col is None:
                    col = g.get(k) if m in (None, "gfs_seamless") else None
                return col[i] if col is not None and i < len(col) else None
            for k in ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m",
                      "wind_gusts_10m", "relative_humidity_2m", "dew_point_2m", "temperature_2m"):
                row[k] = val(k, "gfs_seamless")
            models = {name: val("cloud_cover", m) for m, name in MODELS}
            models = {k: v for k, v in models.items() if v is not None}
            if models:
                vals = sorted(models.values())
                row["cloud_cover"] = round(statistics.median(vals))
                row["cloud_min"], row["cloud_max"] = vals[0], vals[-1]
                row["cloud_models"] = models
                row["cloud_split"] = sum(v >= AGREE_PCT for v in vals)   # models saying half cloud or more
            else:
                row["cloud_cover"] = None
            rain = [v for v in (val("precipitation_probability", m) for m, _ in MODELS) if v is not None]
            row["precipitation_probability"] = max(rain) if rain else None
            ai = (self.air.get("time") or []).index(ts) if ts in (self.air.get("time") or []) else None
            if ai is not None:
                aod = (self.air.get("aerosol_optical_depth") or [None] * (ai + 1))[ai]
                row["aod"] = aod
                row["haze"] = haze_word(aod)
            a = next((h for h in (self.astro.get("hours") or []) if h["utc"] == row["utc"]), None)
            if a:
                if "seeing" in a:
                    row["cmc_seeing"] = a["seeing"]
                    row["cmc_seeing_word"] = self.ASTRO_WORDS.get(a["seeing"])
                if "transparency" in a:
                    row["cmc_transparency"] = a["transparency"]
                    row["cmc_transparency_word"] = self.ASTRO_WORDS.get(a["transparency"])
            near = min(self.seven, key=lambda p: abs((p["utc"] - t).total_seconds()), default=None)
            if near and abs((near["utc"] - t).total_seconds()) <= 2 * 3600:
                row["seeing"] = SEVEN_SEEING.get(near["seeing"])
                row["seeing_1to8"] = near["seeing"]
                row["transparency"] = SEVEN_TRANSP.get(near["transparency"])
                row["transparency_1to8"] = near["transparency"]
            if lat is not None:
                sra, sdec = astro.sun_radec(t)
                row["sun_alt"] = round(astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)[0], 1)
                row["dark"] = row["sun_alt"] < -12
            out.append(row)
        return out

    def cloud_now(self) -> float | None:
        rows = self.hours(2)
        if not rows or rows[0].get("cloud_cover") is None:
            return None
        return float(rows[0]["cloud_cover"])

    def summary(self) -> dict:
        """Tonight (the next dark stretch): clear hours, best seeing, wind."""
        rows = self.hours(36)
        dark, started = [], False
        for r in rows:
            if r.get("dark"):
                dark.append(r)
                started = True
            elif started:
                break
        if not dark:
            return {}
        clear = [r for r in dark if (r.get("cloud_cover") or 0) < CLEAR_PCT]
        seeing = [r["seeing_1to8"] for r in dark if r.get("seeing_1to8")]
        # the clear stretches, hour by hour (not one number for the night)
        windows, cur = [], None
        for r in dark:
            if (r.get("cloud_cover") if r.get("cloud_cover") is not None else 100) < CLEAR_PCT:
                if cur is None:
                    cur = {"from": r["utc"], "hours": 0, "agree": True}
                cur["hours"] += 1
                cur["to"] = (datetime.fromisoformat(r["utc"].replace("Z", "+00:00")) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%MZ")
                cur["agree"] = cur["agree"] and (r.get("cloud_split") or 0) <= 1
            elif cur is not None:
                windows.append(cur); cur = None
        if cur is not None:
            windows.append(cur)
        rain_from = next((r["utc"] for r in dark if (r.get("precipitation_probability") or 0) >= 30), None)
        return {"dark_from": dark[0]["utc"], "dark_to": dark[-1]["utc"], "dark_hours": len(dark),
                "windows": windows, "rain_from": rain_from,
                "models": [n for m, n in MODELS if any((r.get("cloud_models") or {}).get(n) is not None for r in dark)],
                "clear_hours": len(clear), "mean_cloud": round(statistics.fmean([r.get("cloud_cover") or 0 for r in dark])),
                "best_seeing": SEVEN_SEEING.get(min(seeing)) if seeing else None,
                "haze": haze_word(max((r["aod"] for r in dark if r.get("aod") is not None), default=None)),
                "cmc_best_seeing": self.ASTRO_WORDS.get(max((r["cmc_seeing"] for r in dark if r.get("cmc_seeing")), default=None)),
                "cmc_best_transparency": self.ASTRO_WORDS.get(max((r["cmc_transparency"] for r in dark
                                                                  if r.get("cmc_transparency")), default=None)),
                "max_gust_kmh": max((r.get("wind_gusts_10m") or 0) for r in dark)}

    # ------------------------------------------------------------ autorun sky check (warn only)
    def _why_hold(self, cap: Capture) -> str:
        """Why the sky looks poor for this frame, or "" (a reason to warn: never to hold or stop)."""
        s = self.settings
        if s.hold_cloud_pct:
            try:
                self.refresh()
            except DeviceError:
                pass
            c = self.cloud_now()
            if c is not None and c > s.hold_cloud_pct:
                return f"forecast cloud cover {c:.0f}% (limit {s.hold_cloud_pct}%)"
        if s.hold_star_drop and cap.index > 1:
            hist = self._stars.setdefault(cap.target or "-", [])
            last = (cap.stats or {}).get("stars")
            if isinstance(last, int):
                if len(hist) >= 3 and last < s.star_drop_ratio * statistics.median(hist):
                    return f"the last frame showed {last} stars, usually about {statistics.median(hist):.0f}: clouds?"
                hist.append(last)
                del hist[:-30]
        return ""

    @staticmethod
    def frame_numbers(stats: dict | None) -> dict:
        """The last frame's stars, HFR (px) and sky level (median ADU), for a warning."""
        st = stats or {}
        return {"stars": st.get("stars"), "hfr": st.get("hfr"), "sky": st.get("median")}

    def _before_frame(self, dev: str, cap: Capture) -> bool:
        """A poor sky is told (page + phone), never waited out: the frame is always taken."""
        s = self.settings
        if not s.enabled or not (s.hold_cloud_pct or s.hold_star_drop):
            return False
        why = self._why_hold(cap)
        if not why:
            return False
        kind = "stars" if "stars" in why else "cloud"
        key, now = (cap.target or "-", kind), time.time()
        if now - self._warned.get(key, 0.0) < WARN_EVERY_S:
            return False
        self._warned[key] = now
        nums = self.frame_numbers(cap.stats)
        bits = [f"{nums['stars']} stars" if nums["stars"] is not None else "",
                f"HFR {nums['hfr']:.2f} px" if isinstance(nums["hfr"], (int, float)) else "",
                f"sky {nums['sky']:.0f} ADU" if isinstance(nums["sky"], (int, float)) else ""]
        numbers = ", ".join(b for b in bits if b)
        end = lambda t: t + ("" if t.endswith(("?", ".")) else ".")   # noqa: E731
        text = (end(f"Sky check ({cap.target or 'the plan'}): {why}") + (f" Last frame: {end(numbers)}" if numbers else "")
                + " The plan goes on; stop or park only if you want to (HFR alone can be trailing, not cloud).")
        self.warning = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "target": cap.target or "",
                        "why": why, "text": text, **nums}
        log.warning("%s", text)
        if self.on_warn is not None:
            try:
                self.on_warn(text, dict(self.warning))
            except Exception as exc:  # noqa: BLE001 - a warning that cannot be sent never stops a frame
                log.info("sky warning not sent: %s", exc)
        return False

    def status(self) -> dict:
        from . import stationlocal  # noqa: PLC0415
        return {"settings": asdict(self.settings), "error": self.error, "holding": self.holding,
                "sky_warning": self.warning,
                "local_station": ({**self.local, "fresh": stationlocal.fresh(self.local)} if self.local else None),
                "local_station_error": self.local_error, "station": self.station(),
                "astro": {k: v for k, v in self.astro.items() if k != "hours"} if self.astro else None,
                "wu_key_set": self.wu_key_file.exists(), "wunderground": self.wunderground(),
                "updated_utc": datetime.fromtimestamp(self.gfs_at, timezone.utc).strftime("%Y-%m-%dT%H:%MZ") if self.gfs_at else ""}


def wu_parts(d: dict) -> list[dict]:
    """Wunderground's day/night forecast parts (the first may be gone: the day already past), in order."""
    dp = (d.get("daypart") or [{}])[0]
    names = dp.get("daypartName") or []
    out = []
    for i, name in enumerate(names):
        if name is None:
            continue
        g = lambda k: (dp.get(k) or [None] * len(names))[i]   # noqa: E731
        out.append({"name": name, "night": g("dayOrNight") == "N", "cloud_pct": g("cloudCover"),
                    "rain_pct": g("precipChance"), "words": g("narrative") or g("wxPhraseLong") or "",
                    "temp_c": g("temperature"), "wind_kmh": g("windSpeed")})
    return out
