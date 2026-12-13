"""Environment Canada's astronomy forecast for each rig: seeing and sky transparency (a follow-up to the local
weather station from a larger forecasting model: Environment Canada's RDPS, free and public on the MSC Datamart).

The MSC Datamart publishes, for every RDPS run (00, 06, 12, 18 UTC), hourly GRIB2 grids (10 km, rotated lat-lon,
North America) of the SeeingIndex and the SkyTransparencyIndex. Both use Environment Canada's own scale
(canada.ca "Seeing forecast", "Sky transparency forecast"): 0 = cloud forecast (no seeing / no transparency),
1 very bad, 2 poor, 3 average (medium), 4 good, 5 excellent.

This runs on the processing computer (the rigs have no GRIB reader): whole files are downloaded, so nothing about the
sites is sent anywhere; the value at each rig's own position (asked from the rig on the local network, rounded to the
grid) is read here and posted back to that rig (POST /api/weather/astro). The 00 and 12 UTC runs, hours 1-36:
tonight and tomorrow night, about 70 MB a run. Only the allowed sites are asked (acave_api.netguard).

    python -m acave_transients.cmcastro            fetch the newest run now and send it to every rig
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = "https://dd.weather.gc.ca/today/model_rdps/10km/{run:02d}/{h:03d}/"
FILE = "{date}T{run:02d}Z_MSC_RDPS_{var}_EAtm_RLatLon0.09_PT{h:03d}H.grib2"
VARS = {"seeing": "SeeingIndex", "transparency": "SkyTransparencyIndex"}
RUNS = (0, 12)
HOURS = range(1, 37)
WORDS = {0: "cloud", 1: "very bad", 2: "poor", 3: "average", 4: "good", 5: "excellent"}
CACHE = Path.home() / "ACave-dev" / "transients" / "cmcastro"
STATE = CACHE / "last_run.json"
READY_AFTER_H = 4.5     # a run's files are complete on the Datamart about this long after its hour


def newest_run(now: datetime | None = None) -> tuple[str, int]:
    """(YYYYMMDD, run hour) of the newest 00/12 UTC run that should be complete by now."""
    now = now or datetime.now(timezone.utc)
    t = now - timedelta(hours=READY_AFTER_H)
    run = max(r for r in RUNS if r <= t.hour) if t.hour >= RUNS[0] else RUNS[-1]
    return t.strftime("%Y%m%d"), run


def _get(url: str, dest: Path, timeout: int = 120) -> Path:
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AstroCave (astronomy forecast)"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:  # noqa: S310 - allowed sites only
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    tmp.replace(dest)
    return dest


def values_at(path: Path, sites: dict[str, tuple[float, float]]) -> dict[str, float | None]:
    """The grid's value nearest each site (eccodes reads the rotated grid itself)."""
    import eccodes
    out: dict[str, float | None] = {}
    with open(path, "rb") as fh:
        g = eccodes.codes_grib_new_from_file(fh)
        try:
            for name, (lat, lon) in sites.items():
                try:
                    n = eccodes.codes_grib_find_nearest(g, float(lat), float(lon))[0]
                    out[name] = None if n.distance > 20 else float(n.value)   # off the grid (km): no value
                except Exception:  # noqa: BLE001
                    out[name] = None
        finally:
            eccodes.codes_release(g)
    return out


def fetch(date: str, run: int, sites: dict[str, tuple[float, float]], get=_get, say=print) -> dict[str, list[dict]]:
    """{rig: [{"utc", "seeing", "transparency"}, ...]} for hours 1-36 of the run. A missing hour is left out."""
    CACHE.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, dict]] = {s: {} for s in sites}
    t0 = datetime.strptime(f"{date}{run:02d}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
    for h in HOURS:
        utc = (t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%MZ")
        for key, var in VARS.items():
            name = FILE.format(date=date, run=run, var=var, h=h)
            dest = CACHE / name
            try:
                if not dest.exists():
                    get(BASE.format(run=run, h=h) + name, dest)
                vals = values_at(dest, sites)
            except Exception as e:  # noqa: BLE001 - that hour is left out, the rest still count
                say(f"cmc astro {run:02d}Z +{h} {key}: {str(e)[:120]}")
                continue
            finally:
                dest.unlink(missing_ok=True)   # a few MB each: nothing is kept but the values
            for s, v in vals.items():
                if v is not None:
                    rows[s].setdefault(utc, {"utc": utc})[key] = int(round(v))
    return {s: [r[u] for u in sorted(r)] for s, r in rows.items()}


def rig_sites(api_get) -> dict[str, tuple[float, float]]:
    """Each rig's position from the rig itself on the local network (GET /api/weather/site, rounded to the grid)."""
    out = {}
    for name, url in rigs().items():
        try:
            d = api_get(url + "/api/weather/site")
            out[name] = (float(d["lat"]), float(d["lon"]))
        except Exception:  # noqa: BLE001 - a rig away: the others still get theirs
            continue
    return out


def rigs() -> dict[str, str]:
    conf = json.loads((Path.home() / "ACave-dev" / "rig.json").read_text())
    return {k: v["url"] for k, v in (conf.get("rigs") or {}).items() if v.get("url")}


def _json(url: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the rigs on the local network
        return json.loads(r.read() or b"{}")


def run_once(force: bool = False, say=print) -> str:
    """Fetch the newest run if it is not done yet and post it to every rig. Returns what happened, in a line."""
    date, run = newest_run()
    tag = f"{date}T{run:02d}Z"
    try:
        done = json.loads(STATE.read_text()).get("rigs") or {}
    except (OSError, ValueError):
        done = {}
    # per rig (a rig still on an older release when another got a run would otherwise be skipped)
    sites = {k: v for k, v in rig_sites(_json).items() if force or done.get(k) != tag}
    if not sites:
        return ""
    t = time.time()
    series = fetch(date, run, sites, say=say)
    sent = []
    for name, rows in series.items():
        if not rows:
            continue
        try:
            _json(rigs()[name] + "/api/weather/astro", {"source": "Environment Canada RDPS", "run": tag, "hours": rows})
            sent.append(f"{name} {len(rows)} h")
        except Exception as e:  # noqa: BLE001
            say(f"cmc astro: {name} did not take it ({str(e)[:100]})")
    if sent:
        CACHE.mkdir(parents=True, exist_ok=True)
        for item in sent:
            done[item.split(" ")[0]] = tag
        STATE.write_text(json.dumps({"rigs": done, "utc": datetime.now(timezone.utc).isoformat()}))
    return f"cmc astro {tag}: " + (", ".join(sent) or "nothing sent") + f" ({time.time() - t:.0f} s)"


def main(argv=None) -> int:
    from acave_api import netguard
    netguard.install("mac", netguard.day_file_recorder(Path.home() / "ACave-dev" / "transients" / "netlog"))
    print(run_once(force=True) or "up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
