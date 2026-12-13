"""Plan tonight: one plan for the night from the weather, the transient survey and the mosaics.

Each night, if possible, includes transients: first, in the middle or last, depending on the weather, which is checked
daily. The harness plans, runs and maintains the night.

The survey's due targets go in as one block. Where it goes (the start, the middle or the end of the night) follows the
forecast: a block in forecast cloud is avoided first, then the place that fits the most due targets wins, then the
clearer one, then the middle (galaxies highest), then the start, then the end. The mosaics fill the rest of the
night before and after it (each by its own planner, priority order). The plan waits for the dark, stops at the end
of the window and parks.

Nothing here loads or starts anything: the caller loads the plan only when asked, and the plan starts only with the
user's words (the roof).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable

from acave_devices.errors import ConfigError

MIN_SEGMENT = timedelta(minutes=20)   # a stretch shorter than this before or after the survey is left to it
CLOUD_STEP = timedelta(minutes=15)
CLOSE_PCT = 10.0                      # cloud within this of the clearest place counts as just as clear
PREFER = {"middle": 0, "first": 1, "last": 2}
PREP = timedelta(minutes=5)   # always start 5 minutes early for prep and any issues


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _t(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def mean_cloud(cloud_at: Callable[[datetime], float | None] | None, a: datetime, b: datetime) -> float | None:
    """The forecast's mean cloud (%) from ``a`` to ``b``; None when the forecast does not reach it."""
    if cloud_at is None:
        return None
    vals, t = [], a
    while t <= b:
        try:
            v = cloud_at(t)
        except Exception:  # noqa: BLE001 - no forecast: unknown
            v = None
        if v is not None:
            vals.append(float(v))
        t += CLOUD_STEP
    return sum(vals) / len(vals) if vals else None


def _segment(mosaics: Callable[[datetime, datetime], dict], a: datetime, b: datetime, notes: list[str]) -> list[dict]:
    if b - a < MIN_SEGMENT:
        return []
    try:
        out = mosaics(a, b)
    except ConfigError as exc:
        notes.append(f"mosaics {a.strftime('%H:%M')}-{b.strftime('%H:%M')} UTC: {exc}")
        return []
    if out.get("note"):
        notes.append(f"mosaics {a.strftime('%H:%M')}-{b.strftime('%H:%M')} UTC: {out['note']}")
    return list(out["plan"]["targets"])


def build(start: datetime, end: datetime, survey: Callable[[datetime, datetime], dict],
          mosaics: Callable[[datetime, datetime], dict],
          cloud_at: Callable[[datetime], float | None] | None = None, cloud_limit_pct: float = 40.0,
          survey_filter: int | None = None) -> dict:
    """Tonight's plan from ``start`` to ``end`` (UTC). ``survey``/``mosaics``: their planners' ``tonight(a, b)``.
    ``survey_filter``: the wheel slot for transient frames whose survey has none set (transient rows with no filter
    would shoot through whatever slot was left in, e.g. the Sun day's Raw slot; the rule is UV-IR, as the
    survey's baselines)."""
    if end - start < MIN_SEGMENT:
        raise ConfigError("the night has no time left")
    notes: list[str] = []
    hours, t = [], start.replace(minute=0, second=0, microsecond=0)
    while t < end:
        c = mean_cloud(cloud_at, max(t, start), min(t + timedelta(minutes=59), end))
        hours.append({"utc": _iso(t), "cloud_pct": None if c is None else round(c)})
        t += timedelta(hours=1)
    whole = mean_cloud(cloud_at, start, end)

    # the survey's block: how long it needs on the whole night, then each place it could go
    full = survey(start, end)
    need = sum((_t(s["end_utc"]) - _t(s["start_utc"]) for s in full.get("schedule") or []), timedelta())
    trans = {"placement": "none", "why": full.get("note") or "", "skipped": full.get("skipped") or []}
    survey_targets: list[dict] = []
    bs = be = None
    if need > timedelta(0):
        need = min(need, end - start)
        places = {"first": start, "middle": start + (end - start - need) / 2, "last": end - need}
        tried = []
        for name, a in places.items():
            got = survey(a, a + need)
            sched = got.get("schedule") or []
            tried.append({"name": name, "start": a, "got": got, "n": len(sched),
                          "cloud": mean_cloud(cloud_at, a, a + need)})
        clouds = [p["cloud"] for p in tried if p["cloud"] is not None]
        best_cloud = min(clouds) if clouds else None

        def key(p: dict) -> tuple:
            c = p["cloud"]
            cloudy = c is not None and c > cloud_limit_pct
            clear_as_best = c is None or best_cloud is None or c - best_cloud <= CLOSE_PCT
            return (p["n"] == 0, cloudy, -p["n"], not clear_as_best, PREFER[p["name"]])
        pick = min(tried, key=key)
        if pick["n"]:
            sched = pick["got"]["schedule"]
            bs, be = _t(sched[0]["start_utc"]), _t(sched[-1]["end_utc"])
            survey_targets = list(pick["got"]["plan"]["targets"])
            others = ", ".join(p["name"] + " " + ("?" if p["cloud"] is None else "%.0f %%" % p["cloud"])
                               for p in tried if p is not pick)
            if pick["cloud"] is None:
                why = "no forecast for those hours: the middle of the night, when the galaxies are highest"
            elif pick["cloud"] > cloud_limit_pct:
                why = f"cloudy all night by the forecast; the least cloudy place ({pick['cloud']:.0f} %)"
            else:
                why = f"forecast cloud {pick['cloud']:.0f} % then (against {others})"
            if pick["n"] < len(full.get("schedule") or []):
                why += f"; {pick['n']} of the {len(full['schedule'])} due targets fit there"
            trans = {"placement": pick["name"], "why": why, "start_utc": _iso(bs), "end_utc": _iso(be),
                     "cloud_pct": None if pick["cloud"] is None else round(pick["cloud"]),
                     "targets": [s["name"] for s in sched], "skipped": pick["got"].get("skipped") or []}
        else:
            trans["why"] = "no due survey target is up long enough in any part of the night"

    if bs is None:
        before, after = _segment(mosaics, start, end, notes), []
    else:
        before, after = _segment(mosaics, start, bs, notes), _segment(mosaics, be, end, notes)
    # every plan row says what it is for: Image, Transient, Calibration, Check, Other
    for tg in before + after:
        tg["purpose"] = tg.get("purpose") or "Image"
    unfiltered = 0
    for tg in survey_targets:
        tg["purpose"] = "Transient"
        for r in tg.get("rows") or []:
            if r.get("kind", "light") == "light" and r.get("filter") is None:
                if survey_filter is not None:
                    r["filter"] = survey_filter
                else:
                    unfiltered += 1
    if unfiltered:
        notes.append(f"{unfiltered} transient rows have no filter and the wheel has no UV-IR slot: they would shoot "
                     "through whatever filter is in the wheel. Set the survey's filter before loading.")
    targets = before + survey_targets + after

    blocks, t = [], start
    for kind, group in (("mosaic", before), ("transients", survey_targets), ("mosaic", after)):
        for tg in group:
            e = _t(tg["end_utc"]) if tg.get("end_utc") else end
            blocks.append({"kind": kind, "name": tg["name"], "start_utc": _iso(max(t, start)), "end_utc": _iso(e),
                           "frames": sum(r.get("count", 0) for r in tg.get("rows") or []),
                           "exposure_s": (tg.get("rows") or [{}])[0].get("exposure_s")})
            t = e
    # the survey's dithering (more often, further: hot pixels must land on other sky) for the whole night
    # when it has a transient block; mosaics stack better dithered as well
    so = ((full or {}).get("plan") or {}).get("options") or {}
    dith = {k: so[k] for k in ("dither_every", "dither_px") if k in so} if survey_targets else {}
    note = "" if targets else "nothing to image tonight: no survey target is due and up, and no mosaic panel is up"
    return {"plan": {"name": f"Tonight {start.strftime('%Y-%m-%d')}", "targets": targets,
                     "options": {"guide": True, "dither_every": dith.get("dither_every", 3), "dither_px": dith.get("dither_px", 5.0),
                                 "start_utc": _iso(start - PREP), "end_utc": _iso(end),
                                 "end_action": "park"}},
            "window": {"start_utc": _iso(start), "end_utc": _iso(end), "plan_starts_utc": _iso(start - PREP),
                       "hours": round((end - start).total_seconds() / 3600, 2)},
            "weather": {"mean_cloud_pct": None if whole is None else round(whole), "cloud_limit_pct": cloud_limit_pct,
                        "by_hour": hours,
                        "forecast": "none" if whole is None else
                        "yes" if all(h["cloud_pct"] is not None for h in hours) else "partial"},
            "transients": trans, "blocks": blocks, "notes": notes, "note": note}
