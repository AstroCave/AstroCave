"""Night Planner: when to start imaging on a chosen night, and a "get ready" alert.

For a local date (the Pi's time zone) it works out, from the site:
* twilight: sunset, nautical dark (Sun 12 deg down: bright stars, focusing, Go To tests) and
  astronomical dark (18 deg: imaging), then the same in the morning;
* the Moon: rise/set during the night and how lit it is (a bright Moon washes out nebulae and galaxies);
* the forecast (GFS through Open-Meteo, up to 7 days ahead): cloud for each hour of the night.

From those it picks the best stretch to image: dark, the Moon down or faint (if ``avoid_moon``),
and the forecast cloud below ``cloud_limit_pct`` (when the forecast reaches that night). The
"get ready" time is ``prepare_min`` before that stretch starts (cool the camera, open the roof,
focus). With ``alerts`` on, AstroCave raises that alert once per night when the time comes and the
night looks usable.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings
from . import astro
from .config import ApiConfig

log = logging.getLogger(__name__)
STEP_MIN = 5


@dataclass
class PlannerSettings:
    alerts: bool = True
    prepare_min: int = 60  # the "get ready" alert comes this long before the best stretch starts
    cloud_limit_pct: int = 40  # forecast cloud above this does not count as usable
    avoid_moon: bool = True  # a Moon above the horizon and more than moon_lit_limit lit does not count
    moon_lit_limit: float = 0.25
    start_at: str = "astronomical"  # astronomical (Sun 18 deg down) | nautical (12 deg: bright targets, narrowband)
    min_hours: float = 1.0  # shorter usable stretches are not worth an alert

    def check(self) -> None:
        if not 0 <= self.prepare_min <= 600 or not 0 <= self.cloud_limit_pct <= 100:
            raise ConfigError("get ready 0-600 minutes ahead; cloud limit 0-100 %")
        if not 0 <= self.moon_lit_limit <= 1 or self.start_at not in ("astronomical", "nautical"):
            raise ConfigError('moon limit 0-1; start at "astronomical" or "nautical"')
        if not 0 <= self.min_hours <= 12:
            raise ConfigError("minimum stretch 0-12 hours")


def _utc(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sample_night(lat: float, lon: float, day: date, tz: ZoneInfo) -> list[dict]:
    """Sun and Moon every STEP_MIN minutes from local noon on ``day`` to noon the next day."""
    t0 = datetime(day.year, day.month, day.day, 12, tzinfo=tz).astimezone(timezone.utc)
    rows = []
    for k in range(0, 24 * 60 + 1, STEP_MIN):
        t = t0 + timedelta(minutes=k)
        sra, sdec = astro.sun_radec(t)
        sun = astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)[0]
        mo = astro.moon(t)
        malt = astro.altaz(astro.hour_angle(t, lon, mo["ra"]), mo["dec"], lat)[0]
        rows.append({"t": t, "sun": sun, "moon": malt, "lit": mo["illumination"]})
    return rows


def _crossings(rows: list[dict], key: str, level: float) -> tuple[list[datetime], list[datetime]]:
    """(times it goes below ``level``, times it comes back above), interpolated between samples."""
    down, up = [], []
    for a, b in zip(rows, rows[1:]):
        va, vb = a[key], b[key]
        if (va > level) != (vb > level):
            f = (va - level) / (va - vb)
            t = a["t"] + (b["t"] - a["t"]) * f
            (down if va > level else up).append(t)
    return down, up


def plan_night(lat: float, lon: float, day: date, tz: ZoneInfo, settings: PlannerSettings,
               cloud_at=None, now: datetime | None = None) -> dict:
    """The plan for the night that starts on local date ``day``. ``cloud_at(t)`` -> forecast % or None."""
    s = settings
    rows = sample_night(lat, lon, day, tz)
    ev: list[dict] = []
    for level, down_name, up_name in ((-0.833, "sunset", "sunrise"), (-12.0, "nautical dark starts", "nautical dark ends"),
                                      (-18.0, "astronomical dark starts", "astronomical dark ends")):
        d, u = _crossings(rows, "sun", level)
        ev += [{"utc": _utc(t), "what": down_name} for t in d] + [{"utc": _utc(t), "what": up_name} for t in u]
    md, mu = _crossings(rows, "moon", 0.0)
    for t in md:
        ev.append({"utc": _utc(t), "what": f"moonset ({astro.moon(t)['illumination'] * 100:.0f}% lit)"})
    for t in mu:
        ev.append({"utc": _utc(t), "what": f"moonrise ({astro.moon(t)['illumination'] * 100:.0f}% lit)"})
    ev.sort(key=lambda e: e["utc"])

    sun_limit = -18.0 if s.start_at == "astronomical" else -12.0
    dark = [r for r in rows if r["sun"] <= sun_limit]
    lit = max((r["lit"] for r in dark), default=0.0)
    forecast_covers = False
    for r in rows:
        r["cloud"] = cloud_at(r["t"]) if cloud_at else None
        forecast_covers |= r["cloud"] is not None
        moon_ok = not s.avoid_moon or r["moon"] <= 0 or r["lit"] <= s.moon_lit_limit
        cloud_ok = r["cloud"] is None or r["cloud"] <= s.cloud_limit_pct
        r["good"] = r["sun"] <= sun_limit and moon_ok and cloud_ok
        r["dark_no_moon"] = r["sun"] <= sun_limit and moon_ok

    def stretches(key: str) -> list[tuple[datetime, datetime]]:
        out, start = [], None
        for r in rows:
            if r[key] and start is None:
                start = r["t"]
            elif not r[key] and start is not None:
                out.append((start, r["t"]))
                start = None
        if start is not None:
            out.append((start, rows[-1]["t"]))
        return out

    good = stretches("good")
    dark_spans = stretches("dark_no_moon")
    best = max(good, key=lambda g: g[1] - g[0], default=None)
    hours = lambda span: round((span[1] - span[0]).total_seconds() / 3600, 1)  # noqa: E731
    out: dict = {"date": day.isoformat(), "timezone": str(tz), "events": ev, "moon_max_lit": round(lit, 2),
                 "forecast": "yes" if forecast_covers and all(r["cloud"] is not None for r in dark) else
                 "partial" if forecast_covers else "none",
                 "dark_hours": round(len(dark) * STEP_MIN / 60, 1),
                 "dark_moonless": [{"from_utc": _utc(a), "to_utc": _utc(b), "hours": hours((a, b))} for a, b in dark_spans],
                 "usable": [{"from_utc": _utc(a), "to_utc": _utc(b), "hours": hours((a, b))} for a, b in good],
                 "settings": asdict(s)}
    clouds = [r["cloud"] for r in dark if r["cloud"] is not None]
    if clouds:
        out["mean_cloud_pct"] = round(sum(clouds) / len(clouds))
    if not dark:
        out.update(verdict="no-dark", text="It does not get dark enough that night (Sun never 18 deg down).")
        return out
    if best is None or hours(best) < s.min_hours:
        why = []
        if s.avoid_moon and lit > s.moon_lit_limit and not dark_spans:
            why.append(f"the Moon ({lit * 100:.0f}% lit) is up all night")
        dm = [r["cloud"] for r in rows if r["dark_no_moon"] and r["cloud"] is not None]
        if clouds and min(clouds) > s.cloud_limit_pct:
            why.append(f"the forecast is cloudy (at least {min(clouds):.0f}%)")
        elif dm and min(dm) > s.cloud_limit_pct:
            why.append(f"the forecast is cloudy while it is dark and moonless (at least {min(dm):.0f}%)")
        elif best is not None:
            why.append(f"the longest clear, dark stretch is only {hours(best)} h")
        out.update(verdict="no-go", text="No good stretch that night" + (": " + " and ".join(why) if why else "") + ".")
        return out
    a, b = best
    prep = a - timedelta(minutes=s.prepare_min)
    out.update(best={"from_utc": _utc(a), "to_utc": _utc(b), "hours": hours(best)}, prepare_utc=_utc(prep),
               verdict="go" if out["forecast"] == "yes" else "maybe",
               text=(f"Best: {a.astimezone(tz):%H:%M}-{b.astimezone(tz):%H:%M} ({hours(best)} h)"
                     + ("" if out["forecast"] == "yes" else ", forecast not available yet: check the weather nearer the night")
                     + f". Get ready by {prep.astimezone(tz):%H:%M}."))
    if now is not None:
        out["prepare_in_min"] = round((prep - now).total_seconds() / 60)
    return out


class NightPlanner:
    def __init__(self, cfg: ApiConfig, site, weather=None, tz_name=lambda: "UTC", clock=astro.now) -> None:
        self.cfg, self.site, self.weather, self.tz_name, self.clock = cfg, site, weather, tz_name, clock
        self.file = cfg.state_dir / "nightplan.json"
        self.settings = PlannerSettings()
        try:
            data = json.loads(self.file.read_text())
            self.settings = PlannerSettings(**{k: v for k, v in data.items() if k in {f.name for f in fields(PlannerSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        self.alert: dict | None = None  # the latest "get ready" alert, for the page
        self._alerted: set[str] = set()
        self._cache: tuple[float, str, dict] | None = None
        self._stop = threading.Event()

    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(PlannerSettings)}
        if unknown:
            raise ConfigError(f"unknown night planner setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(PlannerSettings, self.settings, changes)
        new.check()
        self.settings, self._cache = new, None
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        return asdict(new)

    def _tz(self) -> ZoneInfo:
        try:
            return ZoneInfo(self.tz_name())
        except Exception:  # noqa: BLE001 - unknown zone name
            return ZoneInfo("UTC")

    def _cloud_at(self):
        if self.weather is None:
            return None
        try:
            self.weather.refresh()
        except DeviceError:
            pass
        rows = {r["utc"][:13]: r.get("cloud_cover") for r in self.weather.hours(24 * 8, since=self.clock() - timedelta(days=1))}
        return lambda t: rows.get(t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H"))

    def tonight_date(self) -> date:
        """The night in progress or ahead: before local noon it is still last night."""
        local = self.clock().astimezone(self._tz())
        return (local - timedelta(hours=12)).date()

    def plan(self, day: date | None = None) -> dict:
        day = day or self.tonight_date()
        key = day.isoformat()
        if self._cache and self._cache[1] == key and time.monotonic() - self._cache[0] < 600:
            return self._cache[2]
        lat, lon = self.site()
        p = plan_night(lat, lon, day, self._tz(), self.settings, self._cloud_at(), now=self.clock())
        self._cache = (time.monotonic(), key, p)
        return p

    def check(self) -> None:
        """Raise tonight's "get ready" alert once, when its time comes and the night looks usable."""
        if not self.settings.alerts:
            return
        try:
            p = self.plan()
        except DeviceError:
            return
        if p.get("verdict") not in ("go", "maybe") or p["date"] in self._alerted:
            return
        prep = datetime.strptime(p["prepare_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        end = datetime.strptime(p["best"]["to_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        now = self.clock()
        if prep <= now < end:
            self._alerted.add(p["date"])
            self.alert = {"utc": _utc(now), "date": p["date"], "text": "Get ready to image: " + p["text"]}
            log.info("night planner: %s", self.alert["text"])

    def start(self) -> NightPlanner:
        def loop() -> None:
            while not self._stop.wait(60):
                try:
                    self.check()
                except Exception:  # noqa: BLE001 - keep checking
                    log.exception("night planner check failed")
        threading.Thread(target=loop, name="nightplan", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        return {"settings": asdict(self.settings), "alert": self.alert}
