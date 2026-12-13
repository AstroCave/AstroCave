"""The scripts' API, version 1: stable, typed reads for end users' scripts and stats.

End users run scripts and read stats against the rig. The rest of /api/ is the page's own and
changes with it; /api/v1/ keeps its shape (fields are only ever added), and every answer has a model below, so
/api/docs shows each field. Nothing here moves anything or asks a device for more than the page's own reads do: each
answer is built from the same services the page reads (mount, camera, plan, roof, weather, transients).
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Callable

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

TAG = "v1"
TAG_DOC = {"name": TAG, "description": "Stable reads for scripts and stats (fields are only added, never renamed). "
                                       "Send `Authorization: Bearer acv_...` (a personal API token, Settings → "
                                       "Accounts) once accounts are on. See docs/API.md."}


def _f(c: Any) -> float | None:
    return None if c is None else round(float(c) * 9 / 5 + 32, 1)


def _utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t else ""


# ------------------------------------------------------------------------------------------------- models
class MountV1(BaseModel):
    connected: bool = Field(description="The mount's driver is connected")
    parked: bool = Field(description="At its park position (AstroCave's own, or the mount's)")
    tracking: bool
    slewing: bool
    operation: str = Field("", description="A running move (goto, home, park ...), '' when still", examples=["park"])
    alt_deg: float | None = None
    az_deg: float | None = None
    pier_side: str = Field("", examples=["PIER_EAST"])


class RoofV1(BaseModel):
    enabled: bool = Field(description="A roof controller is set up for this rig")
    state: str = Field("", description="open | closed | opening | closing | moving | unknown | off", examples=["closed"])
    error: str = ""


class CameraV1(BaseModel):
    connected: bool
    temperature_c: float | None = Field(None, examples=[-20.0])
    temperature_f: float | None = Field(None, examples=[-4.0])
    cooler_on: bool = False
    cooler_power_pct: float | None = None
    cooler_target_c: float | None = None
    capture_state: str = Field("", description="idle | exposing | saving ...", examples=["exposing"])


class PlanBriefV1(BaseModel):
    state: str = Field(description="idle | waiting | running | paused | done | stopped | failed", examples=["running"])
    step: str = Field("", examples=["exposing 12/30"])
    name: str = Field("", examples=["pier1 8 Dec"])
    current_target: str = Field("", examples=["M 31"])
    frames_total: int = 0
    frames_left: int = 0
    seconds_left: int = 0
    started_utc: str = ""
    end_utc: str = Field("", description="When the plan is projected to end")
    error: str = ""


class StatusV1(BaseModel):
    """One look at the rig: what it is doing and whether it can be disturbed."""
    version: str = Field(examples=["0.13.440"])
    utc: str
    busy: bool = Field(description="Something holds the camera (a plan, a recording, focusing, centring ...)")
    busy_why: str = Field("", examples=["the plan is running"])
    mount: MountV1
    roof: RoofV1
    camera: CameraV1
    plan: PlanBriefV1
    update_available: bool = False


class PlanRowV1(BaseModel):
    kind: str = "light"
    filter: int | None = Field(None, description="Wheel slot (1-based); null = wheel left alone")
    exposure_s: float
    count: int
    done: int
    enabled: bool = True


class PlanTargetV1(BaseModel):
    name: str
    ra_hours: float | None = None
    dec_deg: float | None = None
    enabled: bool = True
    purpose: str = Field("", examples=["Image"])
    frames_done: int
    frames_total: int
    current: bool = Field(False, description="The target the plan is on now")
    rows: list[PlanRowV1]


class PlanV1(BaseModel):
    name: str
    state: str
    step: str = ""
    error: str = ""
    started_utc: str = ""
    finished_utc: str = ""
    start_utc: str = Field("", description="The plan waits until then")
    end_utc: str = Field("", description="Projected end")
    frames_total: int
    frames_done: int
    frames_left: int
    seconds_left: int
    rows_done: int = Field(description="Rows with every frame taken")
    rows_total: int
    targets: list[PlanTargetV1]


class NightTargetV1(BaseModel):
    name: str
    taken: int
    planned: int


class NightV1(BaseModel):
    date: str = Field(examples=["2026-12-07"])
    plan: str
    state: str = Field(description="How the run ended", examples=["done"])
    started_utc: str = ""
    finished_utc: str = ""
    frames_taken: int
    frames_planned: int
    hours: float
    summary: str = ""
    targets: list[NightTargetV1]
    page: str = Field(description="The night's report page, under the data drive")


class NightsV1(BaseModel):
    nights: list[NightV1]


class FrameCountV1(BaseModel):
    target: str
    nights: int = Field(description="Nights it was shot")
    frames_taken: int
    frames_planned: int
    first: str = Field("", description="First night (date)")
    last: str = Field("", description="Latest night (date)")


class FramesV1(BaseModel):
    """Light frames per target, from the night reports (plan runs only; hand-taken frames are not counted)."""
    nights_read: int
    targets: list[FrameCountV1]


class WeatherNowV1(BaseModel):
    utc: str = ""
    cloud_pct: float | None = None
    temperature_c: float | None = None
    temperature_f: float | None = None
    dew_point_c: float | None = None
    dew_point_f: float | None = None
    humidity_pct: float | None = None
    wind_kmh: float | None = None
    gust_kmh: float | None = None
    seeing: str | None = None
    transparency: str | None = None


class WeatherTonightV1(BaseModel):
    dark_from: str = ""
    dark_to: str = ""
    dark_hours: int = 0
    clear_hours: int = 0
    mean_cloud_pct: float | None = None
    best_seeing: str | None = None
    haze: str | None = None
    rain_from: str | None = None
    max_gust_kmh: float | None = None
    windows: list[dict] = Field(default_factory=list, description="Clear stretches: {from, to, hours, agree}")


class WeatherV1(BaseModel):
    enabled: bool
    source: str = Field("", examples=["wunderground"])
    updated_utc: str = ""
    holding: str = Field("", description="Always '' since 0.13.442: sky checks warn and never hold a plan")
    error: str = ""
    now: WeatherNowV1 | None = None
    tonight: WeatherTonightV1 | None = None


class TransientJobV1(BaseModel):
    id: str
    kind: str = Field(examples=["search"])
    object: str
    frames_target: str
    state: str = Field(examples=["done"])
    progress: float = 0.0
    step: str = ""
    worker: str = ""
    created_utc: str = ""
    finished_utc: str = ""
    error: str = ""
    has_report: bool = False
    summary: dict = Field(default_factory=dict, description="From the result: nights, reportable, detections, warnings")


class DiscoveryV1(BaseModel):
    id: str
    name: str
    target: str = ""
    status: str = Field(examples=["new candidate"])
    position: str = ""
    made: str = ""


class SurveyTargetV1(BaseModel):
    name: str
    enabled: bool
    every_days: float
    frames: int
    exposure_s: float
    looks: int = 0
    last_look_utc: str = ""
    due_in_days: float = Field(description="0 or less: due now")
    queued_for: str = ""


class TransientsV1(BaseModel):
    jobs: list[TransientJobV1]
    discoveries: list[DiscoveryV1]
    survey: list[SurveyTargetV1]


# ------------------------------------------------------------------------------------------------- building
def status(src: SimpleNamespace) -> dict:
    m = src.mount() or {}
    pos = m.get("position") or {}
    op = m.get("operation") or {}
    c = src.camera() or {}
    s = src.sequence() or {}
    r = src.roof()
    why = src.camera_user() or ""
    if not why and op.get("state") == "running":
        why = f"the mount: {op.get('name') or 'moving'}"
    return {"version": src.version, "utc": _utc(time.time()), "busy": bool(why), "busy_why": why,
            "mount": {"connected": bool(m.get("connected")), "parked": bool((m.get("park") or {}).get("parked")),
                      "tracking": bool(m.get("tracking")), "slewing": bool(m.get("slewing")),
                      "operation": op.get("name", "") if op.get("state") == "running" else "",
                      "alt_deg": pos.get("alt_deg"), "az_deg": pos.get("az_deg"), "pier_side": pos.get("pier_side") or ""},
            "roof": {"enabled": r is not None, "state": (r or {}).get("state", "off") or "", "error": (r or {}).get("error", "") or ""},
            "camera": {"connected": bool(c.get("connected")), "temperature_c": c.get("temperature_c"),
                       "temperature_f": _f(c.get("temperature_c")), "cooler_on": bool(c.get("cooler_on")),
                       "cooler_power_pct": c.get("cooler_power_pct"), "cooler_target_c": c.get("cooler_target_c"),
                       "capture_state": (c.get("capture") or {}).get("state", "")},
            "plan": plan_brief(s),
            "update_available": bool((src.update() or {}).get("available"))}


def _current_name(s: dict) -> str:
    cur = s.get("current")
    targets = (s.get("plan") or {}).get("targets") or []
    if cur and 0 <= cur[0] < len(targets):
        return targets[cur[0]].get("name", "")
    return ""


def plan_brief(s: dict) -> dict:
    return {"state": s.get("state", ""), "step": s.get("step", ""), "name": (s.get("plan") or {}).get("name", ""),
            "current_target": _current_name(s), "frames_total": s.get("frames_total", 0),
            "frames_left": s.get("frames_left", 0), "seconds_left": s.get("seconds_left", 0),
            "started_utc": s.get("started_utc", ""), "end_utc": (s.get("projection") or {}).get("end_utc", ""),
            "error": s.get("error", "")}


def plan(s: dict) -> dict:
    p = s.get("plan") or {}
    cur = s.get("current")
    targets, rows_done, rows_total, done = [], 0, 0, 0
    for i, t in enumerate(p.get("targets") or []):
        rows = [r for r in t.get("rows") or []]
        t_done = sum(min(r.get("done", 0), r.get("count", 0)) for r in rows if r.get("enabled", True))
        t_total = sum(r.get("count", 0) for r in rows if r.get("enabled", True))
        if t.get("enabled", True):
            done += t_done
            rows_total += sum(1 for r in rows if r.get("enabled", True))
            rows_done += sum(1 for r in rows if r.get("enabled", True) and r.get("done", 0) >= r.get("count", 0))
        targets.append({"name": t.get("name", ""), "ra_hours": t.get("ra_hours"), "dec_deg": t.get("dec_deg"),
                        "enabled": t.get("enabled", True), "purpose": t.get("purpose") or "",
                        "frames_done": t_done, "frames_total": t_total, "current": bool(cur) and cur[0] == i,
                        "rows": [{"kind": r.get("kind", "light"), "filter": r.get("filter"),
                                  "exposure_s": r.get("exposure_s", 0), "count": r.get("count", 0),
                                  "done": r.get("done", 0), "enabled": r.get("enabled", True)} for r in rows]})
    return {"name": p.get("name", ""), "state": s.get("state", ""), "step": s.get("step", ""), "error": s.get("error", ""),
            "started_utc": s.get("started_utc", ""), "finished_utc": s.get("finished_utc", ""),
            "start_utc": (p.get("options") or {}).get("start_utc", ""),
            "end_utc": (s.get("projection") or {}).get("end_utc", ""),
            "frames_total": s.get("frames_total", 0), "frames_done": done, "frames_left": s.get("frames_left", 0),
            "seconds_left": s.get("seconds_left", 0), "rows_done": rows_done, "rows_total": rows_total,
            "targets": targets}


def frames(nights: list[dict]) -> dict:
    per: dict[str, dict] = {}
    for n in nights:
        for t in n.get("targets") or []:
            name = t.get("name") or "?"
            d = per.setdefault(name, {"target": name, "nights": 0, "frames_taken": 0, "frames_planned": 0,
                                      "first": n.get("date", ""), "last": n.get("date", "")})
            d["frames_taken"] += int(t.get("taken") or 0)
            d["frames_planned"] += int(t.get("planned") or 0)
            if t.get("taken"):
                d["nights"] += 1
            date = n.get("date", "")
            if date:
                d["first"] = min(d["first"] or date, date)
                d["last"] = max(d["last"], date)
    return {"nights_read": len(nights),
            "targets": sorted(per.values(), key=lambda d: (-d["frames_taken"], d["target"]))}


def weather(st: dict, hours: list[dict], tonight: dict | None) -> dict:
    h = hours[0] if hours else None
    now = None if h is None else {
        "utc": h.get("utc", ""), "cloud_pct": h.get("cloud_cover"), "temperature_c": h.get("temperature_2m"),
        "temperature_f": _f(h.get("temperature_2m")), "dew_point_c": h.get("dew_point_2m"),
        "dew_point_f": _f(h.get("dew_point_2m")), "humidity_pct": h.get("relative_humidity_2m"),
        "wind_kmh": h.get("wind_speed_10m"), "gust_kmh": h.get("wind_gusts_10m"), "seeing": h.get("seeing"),
        "transparency": h.get("transparency")}
    tn = None if not tonight else {
        "dark_from": tonight.get("dark_from") or "", "dark_to": tonight.get("dark_to") or "",
        "dark_hours": tonight.get("dark_hours") or 0, "clear_hours": tonight.get("clear_hours") or 0,
        "mean_cloud_pct": tonight.get("mean_cloud"), "best_seeing": tonight.get("best_seeing"),
        "haze": tonight.get("haze"), "rain_from": tonight.get("rain_from"),
        "max_gust_kmh": tonight.get("max_gust_kmh"), "windows": tonight.get("windows") or []}
    settings = st.get("settings") or {}
    return {"enabled": bool(settings.get("enabled")), "source": settings.get("source", ""),
            "updated_utc": st.get("updated_utc", ""), "holding": st.get("holding", "") or "",
            "error": st.get("error", "") or "", "now": now, "tonight": tn}


def transients(jobs: dict, discoveries: list[dict], survey: dict) -> dict:
    return {
        "jobs": [{"id": j.get("id", ""), "kind": j.get("kind", ""), "object": j.get("object", ""),
                  "frames_target": j.get("frames_target", ""), "state": j.get("state", ""),
                  "progress": j.get("progress", 0.0), "step": j.get("step", ""), "worker": j.get("worker", ""),
                  "created_utc": _utc(j.get("created") or 0), "finished_utc": _utc(j.get("finished") or 0),
                  "error": j.get("error", ""), "has_report": bool(j.get("has_report")),
                  "summary": j.get("summary") or {}} for j in jobs.get("jobs") or []],
        "discoveries": [{"id": e.get("id", ""), "name": e.get("name", ""), "target": e.get("target", ""),
                         "status": e.get("status", ""), "position": e.get("position", ""), "made": e.get("made", "")}
                        for e in discoveries],
        "survey": [{"name": t.get("name", ""), "enabled": bool(t.get("enabled")), "every_days": t.get("every_days", 0),
                    "frames": t.get("frames", 0), "exposure_s": t.get("exposure_s", 0), "looks": t.get("looks", 0),
                    "last_look_utc": _utc(t.get("last_look") or 0), "due_in_days": t.get("due_in_days", 0.0),
                    "queued_for": t.get("queued_for", "")} for t in survey.get("targets") or []]}


# ------------------------------------------------------------------------------------------------- routes
def router(src: SimpleNamespace, run: Callable) -> APIRouter:
    """``src``: the services' read callables (mount, camera, sequence, roof, camera_user, update, weather,
    nights(limit), jobs, discoveries, survey); ``run``: app.py's _run (a worker thread, errors as HTTP answers)."""
    r = APIRouter(prefix="/api/v1", tags=[TAG])

    @r.get("/status", response_model=StatusV1, summary="The rig now: busy or not, mount, roof, camera, plan")
    async def v1_status() -> dict:
        return await run(lambda: status(src))

    @r.get("/plan", response_model=PlanV1, summary="The loaded plan: targets, rows, frames done of total")
    async def v1_plan() -> dict:
        return await run(lambda: plan(src.sequence()))

    @r.get("/nights", response_model=NightsV1, summary="Past plan runs, newest first (the night reports)")
    async def v1_nights(limit: int = Query(30, ge=1, le=200, description="How many nights")) -> dict:
        return await run(lambda: {"nights": src.nights(limit)})

    @r.get("/frames", response_model=FramesV1, summary="Light frames per target over the last nights")
    async def v1_frames(limit: int = Query(200, ge=1, le=200, description="How many nights to count")) -> dict:
        return await run(lambda: frames(src.nights(limit)))

    @r.get("/weather", response_model=WeatherV1, summary="Weather now and tonight (the rig's own forecast)")
    async def v1_weather() -> dict:
        return await run(src.weather)

    @r.get("/transients", response_model=TransientsV1,
           summary="Transient jobs, discoveries, and the survey targets with when each is due")
    async def v1_transients() -> dict:
        return await run(lambda: transients(src.jobs(), src.discoveries(), src.survey()))

    return r
