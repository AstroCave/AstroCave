"""Is a candidate worth a night? (The TESS follow-up, step 2.)

Before a night goes to a candidate, four questions, each answered from numbers (none guessed silently: an estimate
says it is one):

  how bright now   from TESS's peak (its brightness in TESS's band, roughly a red magnitude) and how many days ago,
                   faded at a typical rate for what it probably is: a supernova about 0.03 mag a day for the first
                   month and 0.015 after, a nova about 0.08, a flare or dwarf-nova outburst about 0.5 (gone in days),
                   anything else as a supernova. Unfiltered (CV) and TESS magnitudes differ by a few tenths: a
                   margin is kept for that.
  how faint the rig reaches
                   from this rig's own measurements: the "fainter than" limits and detections of its follow and
                   archive jobs (the deepest typical night, not the best ever); without any, an estimate (17.5)
                   that says so.
  is it up tonight the dark window (Sun below -12 deg), the target above the survey's lowest altitude and the local
                   horizon: hours up and the highest it gets.
  the Moon         its brightness and distance from the target: a bright Moon near the target costs depth.

The verdict: observe (with a suggested number of 60 s frames), too faint now, not up tonight, or long gone.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from . import astro

DEFAULT_LIMIT = 17.5      # an unmeasured rig: a small fast refractor, an hour of 60 s frames, unfiltered
CV_MARGIN = 0.3           # TESS band vs unfiltered CMOS: a few tenths either way
FADE = {"supernova": (0.03, 0.015), "nova": (0.08, 0.04), "flare": (0.5, 0.5), "outburst": (0.5, 0.5)}
GONE_DAYS = {"flare": 5, "outburst": 20}


def kind_of(text: str) -> str:
    t = (text or "").lower()
    for k in ("flare", "outburst", "nova", "supernova"):
        if k in t and not (k == "nova" and "supernova" in t):
            return k
    if "sn" in t.split() or "supernova" in t:
        return "supernova"
    return "supernova"   # TESS's brightenings near galaxies: treated as a supernova unless it says otherwise


def faded(kind: str, days: float) -> float:
    early, late = FADE.get(kind, FADE["supernova"])
    return early * min(days, 30.0) + late * max(0.0, days - 30.0)


def rig_limit(reports: Path, jobs: list[dict]) -> dict:
    """How faint this rig reaches on a typical night, from its own follow and archive results."""
    lims = []
    for j in jobs:
        if j.get("state") != "done" or j.get("kind") not in ("follow", "archive"):
            continue
        try:
            res = json.loads((reports / j["id"] / "result.json").read_text())
        except (OSError, ValueError, KeyError):
            continue
        rows = res.get("rows") or [r for t in res.get("targets") or [] for r in t.get("rows") or []]
        for r in rows:
            if any(str(f).startswith("filter:") for f in r.get("flags") or []):
                continue
            if r.get("limit") is not None:
                lims.append(float(r["limit"]))
    if len(lims) < 3:
        return {"mag": DEFAULT_LIMIT, "measured": False, "nights": len(lims),
                "why": "an estimate (fewer than 3 measured nights on this rig)"}
    lims.sort()
    typical = lims[len(lims) // 2]   # the median night, not the best
    return {"mag": round(typical, 1), "measured": True, "nights": len(lims),
            "why": f"the median 'fainter than' limit of {len(lims)} measured nights on this rig"}


def assess(cand: dict, now: datetime, window: tuple[datetime, datetime], site: tuple[float, float] | None,
           floor: Callable[[float], float], limit: dict) -> dict:
    """``floor(az)``: the lowest usable altitude there (the survey's minimum and the local horizon)."""
    out: dict = {"candidate": cand.get("id"), "ra": cand.get("ra"), "dec": cand.get("dec"), "limit": limit,
                 "reasons": []}
    why = out["reasons"]
    peak_mag = next((float(f.split("T")[-1]) for f in cand.get("flags") or [] if str(f).startswith("peak ≈ T")), None)
    kind = kind_of(" ".join(cand.get("kinds") or []))
    out["kind"] = kind
    days = None
    if cand.get("night"):
        try:
            peak = datetime.strptime(cand["night"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
            days = max(0.0, (now - peak).total_seconds() / 86400)
        except ValueError:
            days = None
    out["days_since_peak"] = None if days is None else round(days, 1)
    if peak_mag is not None and days is not None:
        expect = peak_mag + faded(kind, days)
        out["expected_mag"] = round(expect, 1)
        why.append(f"TESS saw it peak at T {peak_mag:.1f} {days:.0f} days ago; as a {kind} it would have faded "
                   f"{faded(kind, days):.1f} mag: about {expect:.1f} now (±{CV_MARGIN + 0.1 * days ** 0.5:.1f})")
    else:
        expect = None
        out["expected_mag"] = None
        why.append("no TESS peak brightness or date: how bright it is now is unknown")
    if days is not None and kind in GONE_DAYS and days > GONE_DAYS[kind]:
        out.update(verdict="gone", text=f"a {kind} {days:.0f} days ago: over long since; your pictures from then "
                   "(My pictures) are the only way to see it")
        return out
    # tonight
    if site is None:
        out.update(verdict="unknown", text="the site is not set: cannot say when it is up")
        return out
    lat, lon = site
    start, end = window
    up, best = 0, -90.0
    t, step = start, timedelta(minutes=10)
    best_t = None
    while t < end:
        alt, az = astro.altaz_j2000(float(cand["ra"]) / 15.0, float(cand["dec"]), t, lat, lon)
        if alt >= floor(az):
            up += 1
            if alt > best:
                best, best_t = alt, t
        t += step
    hours = up * step.total_seconds() / 3600
    out["hours_up"], out["max_alt"] = round(hours, 1), (round(best, 0) if best_t else None)
    out["best_utc"] = best_t.strftime("%H:%M") if best_t else None
    moon = astro.moon(best_t or start)
    sep = astro.separation_deg(float(cand["ra"]) / 15.0, float(cand["dec"]), moon["ra"], moon["dec"])
    out["moon"] = {"illumination": round(moon["illumination"], 2), "separation_deg": round(sep)}
    moon_cost = 0.0
    if moon["illumination"] > 0.3 and sep < 60:
        moon_cost = round(1.0 * moon["illumination"] * (60 - sep) / 60, 1)
    out["moon"]["cost_mag"] = moon_cost
    reach = limit["mag"] - moon_cost
    out["reach_mag"] = round(reach, 1)
    why.append(f"this rig reaches about {limit['mag']:.1f} ({limit['why']})"
               + (f"; the Moon ({moon['illumination']:.0%} lit, {sep:.0f}° away) costs about {moon_cost:.1f}"
                  if moon_cost else f"; the Moon ({moon['illumination']:.0%} lit, {sep:.0f}° away) costs little"))
    if hours < 0.5:
        out.update(verdict="not up", text="not above your horizon in tonight's dark hours")
        why.append(f"dark from {start:%H:%M} to {end:%H:%M} UTC; up for {hours:.1f} h")
        return out
    why.append(f"up {hours:.1f} h tonight, highest {best:.0f}° at {best_t:%H:%M} UTC")
    if expect is not None and expect > reach + CV_MARGIN:
        out.update(verdict="too faint", text=f"about {expect:.1f} now, beyond this rig's ~{reach:.1f}: a night would "
                   "most likely show nothing (My pictures from nearer its peak may)")
        return out
    margin = None if expect is None else reach - expect
    frames = 20 if margin is not None and margin > 1.5 else 40 if margin is not None and margin > 0.8 else 80
    frames = min(frames, int(hours * 50))   # what fits in the hours up (60 s frames, with overheads)
    out["frames"] = frames
    out.update(verdict="observe", text=(f"worth a look: about {expect:.1f}, this rig ~{reach:.1f}" if expect is not None
                                        else "worth a look (its brightness now is unknown)")
               + f"; {frames} × 60 s around {best_t:%H:%M} UTC")
    return out
