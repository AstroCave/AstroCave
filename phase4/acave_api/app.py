"""HTTP + WebSocket API (FastAPI) and the web UI.

    GET  /api/status                      devices, power box, mount
    POST /api/power/{dc|usb|dew|volts}/{n}   {"value": "on" | "off" | "cycle" | number}
    GET  /api/mount
    POST /api/mount/stop                  stop all motion now (also cancels a park)
    POST /api/mount/nudge                 {"direction": "north|south|east|west", "seconds": 1, "rate": "20x"}
    POST /api/mount/tracking              {"on": true}
    POST /api/mount/park                  slew to the saved park position and verify (background)
    POST /api/mount/unpark                release the park (no motion)
    POST /api/mount/park-position         save where the mount is now as the park position
    POST /api/mount/park-here             Go To an alt/az picked on the sky map, then save it as the park position
    WS   /api/events                      status pushed about once a second
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import tempfile
import json
import socket
import subprocess
import logging
import math
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from acave_devices.cli import apply_power
from acave_devices.errors import (
    AcaveError,
    ConfigError,
    DeviceError,
    DeviceTimeout,
    IndiConnectionError,
)
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from . import astro, preflight
from .accessories import FocuserService, WheelService
from .autofocus import AutofocusService
from .calib import Calibration
from .files import write_atomic
from .processing import ProcessingQueue
from . import processing as processing_mod
from . import touchup
from .transientjobs import TransientJobs
from .trsurvey import Survey as TransientSurvey
from .mosaicplan import Mosaics
from .camera import CameraService
from .filterid import FilterIdentify, dark_slot_hook
from .preview import hist_file, make_preview, release_memory
from .remote import RemoteStorage
from .camadvice import CameraAdvisor, CameraSettings
from .parkcare import ParkCare, plan_holds_cooler
from .phd2gear import Phd2Gear
from .updates import UpdateService
from .roof import RoofService
from .center import CenterService, astap_solver, guide_picture_solver
from .config import ApiConfig
from .dew import DewService, probes
from .auth import Auth
from .firstrun import SetupService
from .features import KEYS as FEATURE_KEYS, FeatureService
from .solar import SolarService
from .solarfocus import SolarFocus
from .suncentre import SunCentre
from .flip import FlipService
from .comets import Comets
from .framing import FramingImages
from .guidecal import GuideCalibration
from .ailogin import AiSignIn
from .guidelog import SIDEREAL_ARCSEC_S, GuideLogs, calibration_check
from .guidetune import AiAdvisor, AutoTuner, against_live, analyse, explain_prompt
from .guidevideo import GuideRecorder
from .gps import GpsService
from .guide import AcaveGuideError, GuideService
from .health import HealthService
from .horizon import Horizon, HorizonLearner, HorizonScan, parse_horizon_text
from .hub import DeviceHub
from .klu import KeepLookingUp, Narrator, spoken
from .launches import LaunchService
from .livestack import LiveStack
from .hips import SurveyEngine
from .pano import Panorama
from .livevideo import LiveVideo
from .mount import MountService, Operation
from .nightplan import NightPlanner
from .mounttrack import MountTrack
from .subquality import SubQuality
from .maintrail import MainTrails
from .optics import Optics, OpticsService
from .polar import PolarFromGuiding
from .polaralign import PolarAlign
from .profiles import RigProfiles
from .roles import CameraRoles
from .picturenorth import PictureNorth, VerifiedNorth, recordings_north, solar_up
from .crossguard import CrossingGuard, combine, crossing_rows, field_radius_from
from .rotator import RotatorService
from .sattrack import SatTracker
from .sequence import SequenceService
from .sky import MyTargets, SiteQuality, SkyCatalog, brief, constellation, dark_mask, galactic, where
from . import sky as sky_mod
from .deepstars import DeepStars
from .sqm_host import SqmService
from .transients import TransientClassifier
from . import gallery
from .ticker import Ticker
from .traffic import TrafficService
from .weather import WeatherService

log = logging.getLogger(__name__)
SUN_RADIUS_DEG = 0.27  # the Sun's disk: behind trees, they reach above it; in view, they are below it
STATIC = Path(__file__).parent / "static"
SUN_RUN_GAP_S = 20 * 60   # the idle guard: a Sun recording this recent, solar mode on = a Sun run in progress
VERSION = "0.13.452"  # shown on the page: bump when the page or API changes
POWERBOX_PROPS = ("CONNECTION", "POWER_CHANNELS", "USB_PORTS", "DEW_CHANNELS", "DEW_DUTY_CYCLES",
                  "VARIABLE_CHANNELS", "VARIABLE_VOLTAGES", "POWER_SENSORS", "WEATHER_SV_SENSORS")


class PowerBody(BaseModel):
    value: str | float


class PolarAlignBody(BaseModel):
    confirm: bool = False
    step_deg: float = 25.0
    start: str = "auto"  # auto: slew to a good spot near the meridian first | here: start where it points


class NudgeBody(BaseModel):
    direction: str
    seconds: float = 1.0
    rate: str | None = None


class SetupGearBody(BaseModel):
    roles: dict = {}
    powerbox: bool | None = None


class SetupSiteBody(BaseModel):
    lat: float | None = None
    lon: float | None = None
    elev_m: float = 0.0
    from_gps: bool = False


class PasswordBody(BaseModel):
    password: str = ""


class SolarConfirmBody(BaseModel):
    confirm: bool = False  # the user ticked: every telescope on the mount is solar-filtered or capped


class SolarGotoBody(BaseModel):
    body: str  # sun | moon
    confirm: bool = False
    ignore_horizon: bool = False  # the user sees it clear of the local horizon line (asked again on the page)


class SolarTrackBody(BaseModel):
    mode: str  # sidereal | solar | lunar


class SolarRecordBody(BaseModel):
    target: str = "sun"
    frames: int | None = None
    exposure_ms: float | None = None
    gain: int | None = None
    box: dict | None = None   # a spot box: {x, y, size} in sensor pixels
    bits: int | None = None   # 8 or 16; none: the Moon 16, the rest 8
    kind: str | None = None   # "prom": the Sun's limb for prominences, prom_<time>.ser


class DewBody(BaseModel):
    mode: str
    percent: float | None = None
    heater: str | None = None  # "pwm:1" or its name; none = every heater


class ExposeBody(BaseModel):
    guide: bool = False  # Autorun of lights: start guiding and let it settle before the first frame
    calibrate: bool = False  # ... and if PHD2 needs calibrating near the pole: slew to Dec 0, calibrate, come back
    seconds: float
    kind: str = "light"
    gain: int | None = None
    offset: int | None = None
    binning: int | None = None
    save: str = "none"
    target: str = ""
    count: int = 1


class CoolerBody(BaseModel):
    on: bool
    target_c: float | None = None


class FocusBody(BaseModel):
    position: int | None = None
    steps: int | None = None


class SlotBody(BaseModel):
    slot: int


class NamesBody(BaseModel):
    names: list[str]


class OnBody(BaseModel):
    on: bool


class GuideExposureBody(BaseModel):
    ms: int


class GuideParamBody(BaseModel):
    axis: str
    name: str
    value: float


class DecModeBody(BaseModel):
    mode: str


class TuneBody(BaseModel):
    confirm: bool = False
    use_ai: bool = True
    keep: bool = False  # keep checking all night and tune again when the guiding worsens


class SignInBody(BaseModel):
    provider: str
    mode: str = ""  # chatgpt: "device" for the one-time code instead of the browser address


class SignInInput(BaseModel):
    text: str


class AiBody(BaseModel):
    provider: str | None = None
    fallback: bool | None = None


class VideoBody(BaseModel):
    on: bool
    exposure_ms: float = 2.0
    gain: int | None = None
    field: str = "centre"
    fps: int = 10
    auto: bool = False  # the exposure follows the picture (livevideo.AUTO_TARGET)
    at_x: float | None = None  # the zoom field's middle: fractions across and down the centre field
    at_y: float | None = None
    display: str = ""  # "prom": prominences: the watch's exposure x its prominence factor, limb lifted


class LiveBody(BaseModel):
    on: bool
    seconds: float = 1.0
    gain: int | None = None
    binning: int | None = None


class SqmMeasureBody(BaseModel):
    force: bool = False


class SqmBaselineBody(BaseModel):
    confirm_cap: bool = False


class QualityBody(BaseModel):
    sqm: float | None = None
    bortle: int | None = None
    note: str = ""


class RolesBody(BaseModel):
    main: str = ""
    guide: str = ""


class HomeBody(BaseModel):
    confirm: bool = False


class GotoBody(BaseModel):
    ra: str | float  # hours: 5.588, "5 35 17", "5:35:17"
    dec: str | float  # degrees: -5.39, "-5 23 28"
    epoch: str = "J2000"  # J2000 (catalogues) or JNow
    label: str = ""
    confirm: bool = False
    center: bool = False  # plate solve and centre after the slew (J2000 targets)
    ignore_horizon: bool = False  # the user overrides the local horizon (trees, buildings) for this Go To
    resume_guiding: bool = True  # PHD2 was guiding: stop it for the slew, guide again on the new target after
    during_plan: bool = False  # the user confirmed a Go To while a plan is running (its frames go off target)


class TrackBody(BaseModel):
    on: bool


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (ConfigError, ValueError)):   # ValueError: a request the checks refused (sunreport, disks)
        return HTTPException(400, str(exc))
    if isinstance(exc, IndiConnectionError):
        return HTTPException(503, str(exc))
    if isinstance(exc, DeviceTimeout):
        return HTTPException(504, str(exc))
    if isinstance(exc, (DeviceError, AcaveError)):
        log.warning("refused: %s", exc)  # the page shows it briefly; keep it for later
        return HTTPException(409, str(exc))
    return HTTPException(500, f"{type(exc).__name__}: {exc}")


async def _run(fn: Callable[[], Any]) -> Any:
    try:
        return await asyncio.to_thread(fn)
    except HTTPException:
        raise   # already an answer (without this, a 404 raised inside would turn into a 500)
    except Exception as exc:  # noqa: BLE001 - mapped to an HTTP status
        if not isinstance(exc, AcaveError):
            log.exception("request failed")
        raise _http_error(exc) from exc


def pi_timezone() -> str:
    """The Pi's time zone name (e.g. America/New_York): the page shows times in it, not the viewer's."""
    if os.environ.get("TZ", "").strip(":"):
        return os.environ["TZ"].strip(":")
    try:
        link = os.path.realpath("/etc/localtime")
        if "zoneinfo/" in link:
            return link.split("zoneinfo/", 1)[1]
    except OSError:
        pass
    try:
        with open("/etc/timezone") as fh:
            return fh.read().strip() or "UTC"
    except OSError:
        return "UTC"


def device_status(hub: DeviceHub, cfg: ApiConfig) -> dict:
    devs = sorted(hub.devices())
    report: dict = {"indi": {"connected": hub.connected, "error": hub.last_error}, "devices": {}, "powerbox": None}
    for d in cfg.devices.devices:
        name = next((n for n in devs if n.startswith(tuple(d.prefixes))), None)
        report["devices"][d.role] = {"device": name, "connected": bool(name and hub.values(name, "CONNECTION")
                                                                       .get("CONNECT")),
                                     "usb_group": d.usb_group, "dc": d.dc}
    pb = cfg.devices.powerbox
    if pb.enabled and pb.device in devs:
        box = {k: hub.values(pb.device, k) for k in POWERBOX_PROPS}
        box["probes"] = probes(box.get("WEATHER_SV_SENSORS") or {})
        report["powerbox"] = box
    elif pb.enabled:
        report["powerbox_problem"] = f"no INDI device named {pb.device!r}"
    return report


_ABSOLUTE = re.compile(r"^(?:https?|wss?)://[^/]*")


class AbsoluteFormPath:
    """Accept requests whose target is a full URL ("GET ws://host:8080/api/events").

    Browsers behind a proxy (or some proxy/security software on the client) send the request
    target in absolute form; uvicorn passes it through as the path, so no route matched and
    WebSocket upgrades were refused with 403. Strip the scheme and host.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") in ("http", "websocket"):
            m = _ABSOLUTE.match(scope.get("path", ""))
            if m:
                path = scope["path"][m.end():] or "/"
                scope = dict(scope, path=path, raw_path=path.encode())
        await self.app(scope, receive, send)


def companion_dir() -> Path | None:
    """The processing companion shipped with this release: /opt/acave/src/astrocave-VERSION/processing on a rig,
    the checkout's processing/ when run from the source tree."""
    for d in (Path("/opt/acave/src") / f"astrocave-{VERSION}" / "processing",
              Path(__file__).resolve().parents[2] / "processing"):
        if (d / "acave_processing" / "__main__.py").exists():
            return d
    return None


def pack_companion(src: Path, version: str) -> bytes:
    """The companion as astrocave-processing-VERSION/ in a .tar.gz (no caches)."""
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in sorted(src.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                tar.add(f, arcname=f"astrocave-processing-{version}/{f.relative_to(src)}", recursive=False)
        # the rig's own Sun / H-alpha / Moon stacks travel with it (rigstack.py runs them unchanged)
        here = Path(__file__).resolve().parent
        tar.add(here / "__init__.py", arcname=f"astrocave-processing-{version}/acave_api/__init__.py", recursive=False)
        for name in STACK_MODULES:
            tar.add(here / name, arcname=f"astrocave-processing-{version}/acave_api/{name}", recursive=False)
    return buf.getvalue()


# the rig's stacking code a processing computer needs (no other part of the app: they import nothing else)
STACK_MODULES = ("astro.py", "fits.py", "stars.py", "preview.py", "sunreport.py", "mpstack.py", "solarsharp.py",
                 "moonstack.py", "gallery.py", "touchup.py",   # touch-ups
                 "squeeze.py", "files.py")   # fits.py reads packed frames through squeeze


def create_app(cfg: ApiConfig, hub: DeviceHub, mount: MountService, dew: DewService | None = None,
               health: HealthService | None = None, camera: CameraService | None = None,
               guide: GuideService | None = None, gps: GpsService | None = None) -> FastAPI:
    from . import accounts_api, apiv1  # noqa: PLC0415
    app = FastAPI(title="AstroCave", version=VERSION, docs_url="/api/docs", openapi_url="/api/openapi.json",
                  description="AstroCave's API. Scripts: use the stable /api/v1/ reads with a personal API token "
                              "(`Authorization: Bearer acv_...`, made in Settings → Accounts); see docs/API.md. "
                              "Moving the mount or the roof still needs what the page needs (the user's own words, "
                              "the roof checks).",
                  openapi_tags=[apiv1.TAG_DOC, accounts_api.TAG_DOC])
    auth = Auth(cfg.state_dir, cfg.server.token)  # optional: the firewall already limits access to the LAN
    # AstroCave's own accounts (a username and password of the app, not a system account). Off until the first
    # admin is made; the shared password above keeps working as an admin.
    from .accounts import COOKIE as SESSION_COOKIE, TOKEN_PREFIX, Accounts  # noqa: PLC0415
    from .accounts import allowed as role_allows  # noqa: PLC0415
    accounts = Accounts(cfg.state_dir)
    app.state.accounts = accounts
    # processing computers: paired from the page; each one's key opens only what processing needs
    from .workers import Computers  # noqa: PLC0415
    computers = Computers(cfg.state_dir)
    # the permanent day record: look at, ask about and replay any day, months later
    from .activity import ActivityLog  # noqa: PLC0415
    activity = ActivityLog(cfg.data_dir)
    app.state.activity = activity
    # local versus remote: every internet request goes through one list of allowed sites
    from . import netguard  # noqa: PLC0415
    netguard.install("rig", record=lambda text, d: activity.record("network", text, "AstroCave", **d))
    # open without a credential even when one is needed: the API's own description, pairing a processing computer
    # (its code is the credential), and signing in / asking who you are
    OPEN_PATHS = ("/api/docs", "/api/docs/oauth2-redirect", "/api/openapi.json", "/api/processing/pair", "/api/publish/pair",
                  "/api/auth/login", "/api/auth/logout", "/api/auth/me")
    QUIET_POSTS = ("/api/processing/heartbeat", "/api/processing/claim", "/api/sign/claim", "/api/publish/claim",
                   "/api/publish/heartbeat", "/api/assistant/tool", "/api/prefs")

    def caller(request: Request, kind: str = "") -> str:
        if kind:
            return kind
        ua = request.headers.get("user-agent", "")
        host = request.client.host if request.client else "?"
        if "Mozilla" in ua:
            return f"you (page, {host})"
        return f"tool ({host})"

    def identify(headers: Any, query: Any, cookies: Any) -> dict | None:
        """Who a request is: {"kind": open | legacy | session | token, "user", "role", "token"}; None = no credential
        that opens anything. With no accounts and no shared password everyone is "open"."""
        given = query.get("token") or ""
        bearer = headers.get("authorization") or ""
        if bearer.lower().startswith("bearer "):
            given = bearer[7:].strip()
        if accounts.enabled:
            if bearer and given.startswith(TOKEN_PREFIX):   # personal API tokens: in the header only, never the URL
                hit = accounts.by_token(given)
                if hit:
                    return {"kind": "token", "user": hit[0], "role": hit[1], "token": hit[2]}
            sid = cookies.get(SESSION_COOKIE) if cookies else None
            if sid:
                hit = accounts.by_session(sid)
                if hit:
                    return {"kind": "session", "user": hit[0], "role": hit[1]}
            if auth.required and given and auth.check(given):
                return {"kind": "legacy", "user": "", "role": "admin"}
            return None
        if not auth.required:
            return {"kind": "open", "user": "", "role": "admin"}
        return {"kind": "legacy", "user": "", "role": "admin"} if auth.check(given) else None

    def authorized(headers: Any, query: Any, cookies: Any = None) -> bool:
        return identify(headers, query, cookies) is not None

    def computer_key(headers: Any, query: Any) -> str:
        bearer = headers.get("authorization") or ""
        return bearer[7:] if bearer.lower().startswith("bearer ") else (query.get("token") or "")

    # the assistant's own key: made fresh at each start, held in memory only, and good only for what
    # the assistant may read and its listed actions (assistant/actions.py), whatever asks
    assistant_key = secrets.token_urlsafe(32)
    app.state.assistant_key = assistant_key   # in memory only (the tests check the middleware with it)
    # the tool server Claude Code runs (assistant/mcp_server.py): its own in-memory token, good for one path only
    assistant_tool_token = secrets.token_urlsafe(32)
    app.state.assistant_tool_token = assistant_tool_token

    @app.middleware("http")
    async def check_token(request: Request, call_next: Callable[[Request], Awaitable[Any]]) -> Any:
        path = request.url.path
        if path.startswith("/api/") and computer_key(request.headers, request.query_params) == assistant_tool_token:
            if not (request.method == "POST" and path == "/api/assistant/tool"):
                log.warning("assistant tool server: refused %s %s", request.method, path)
                return JSONResponse({"detail": "not open to the assistant's tools"}, status_code=403)
            request.state.computer = None
            return await call_next(request)
        if path.startswith("/api/") and computer_key(request.headers, request.query_params) == assistant_key:
            from .assistant import actions as assistant_actions  # noqa: PLC0415
            if not assistant_actions.allowed(request.method, path):
                log.warning("assistant: refused %s %s", request.method, path)
                activity.record("assistant", f"refused: {request.method} {path}", "advisor")
                return JSONResponse({"detail": "not open to the assistant"}, status_code=403)
            request.state.computer = None
            response = await call_next(request)
            if request.method != "GET":
                activity.record("action", f"{request.method} {path} -> {response.status_code}", "advisor",
                                query=dict(request.query_params))
            return response
        # a processing computer's key: only its scope (it is checked first, so it never passes as the rig's own)
        comp = computers.who(computer_key(request.headers, request.query_params)) if path.startswith("/api/") else None
        request.state.computer = comp
        # a publishing computer's key: only the publish queue (publish.SCOPE), never the rest of the rig
        pubc = publishing.who(computer_key(request.headers, request.query_params)) \
            if path.startswith("/api/") and comp is None else None
        request.state.publisher = pubc
        if pubc is not None:
            if not publish_mod.allowed(request.method, path):
                activity.record("action", f"refused (publishing computer): {request.method} {path}", pubc["name"])
                return JSONResponse({"detail": "a publishing computer's key does not open this"}, status_code=403)
        elif comp is not None:
            if not computers.allowed(request.method, path):
                return JSONResponse({"detail": "a processing computer's key does not open this"}, status_code=403)
        elif path.startswith("/api/"):
            who_is = identify(request.headers, request.query_params, request.cookies)
            request.state.identity = who_is
            if who_is is None:
                if path not in OPEN_PATHS:
                    return JSONResponse({"detail": "sign in or send an API token" if accounts.enabled else "token required"},
                                        status_code=401, headers={"WWW-Authenticate": "Bearer"})
            elif who_is["kind"] in ("session", "token") and not role_allows(who_is["role"], request.method, path):
                activity.record("action", f"refused ({who_is['role']}): {request.method} {path}", who_is["user"])
                return JSONResponse({"detail": f"a {who_is['role']} account cannot do this"}, status_code=403)
        response = await call_next(request)
        if request.method != "GET":  # commands only: polling would flood the journal
            log.info("%s %s -> %s (from %s)", request.method, request.url.path, response.status_code,
                     request.client.host if request.client else "?")
            if path.startswith("/api/") and path not in QUIET_POSTS and not path.endswith("/progress") \
                    and not path.startswith(("/api/auth/", "/api/accounts")):   # those write their own lines
                user = (getattr(request.state, "identity", None) or {}).get("user")
                who = f"processing computer ({getattr(comp, 'name', '?')})" if comp is not None else (user or caller(request))
                activity.record("action", f"{request.method} {path} -> {response.status_code}", who,
                                query=dict(request.query_params))
        return response

    app.add_middleware(AbsoluteFormPath)  # added last = runs first

    roles = camera.roles if camera else CameraRoles(hub, cfg)
    cam = camera or CameraService(hub, cfg, roles=roles)
    guide_cam = CameraService(hub, cfg, role="guide_camera", roles=roles)  # direct live view without PHD2
    video = LiveVideo(hub, cfg, cam)   # the main camera's video stream, shown live and never saved
    focuser, wheel = FocuserService(hub, cfg), WheelService(hub, cfg)
    af = AutofocusService(cfg, cam, focuser, wheel)
    centerer = CenterService(cfg, mount, cam, wheel=wheel)
    fid = FilterIdentify(cam, wheel)
    solar = SolarService(hub, cfg, mount,
                         camera_busy=lambda dev: cam._busy.locked() and cam.find() == dev,  # noqa: SLF001
                         guide_device=guide_cam.find)
    mount.sun_ok = solar.active
    suncentre = SunCentre(cam, mount, lambda: (solar.status().get("pixel_scale") if solar.scfg.focal_mm else None),
                          active=solar.active)
    # Sun master: the master can change between rigs. This rig is the Sun master while it is synced on the
    # centred Sun; the peers are asked when lost
    from .sunmaster import SunMaster  # noqa: PLC0415
    import socket as _socket  # noqa: PLC0415

    def _rig_label() -> str:
        try:   # the rig's own name (rigname, made further down; called only while serving)
            return (rigname.get() or {}).get("alias") or _socket.gethostname()
        except Exception:  # noqa: BLE001
            return _socket.gethostname()
    sunmaster = SunMaster(cfg.state_dir, _rig_label, mount.status)
    suncentre.on_synced = lambda before, how: (sunmaster.record_sync(before, how),
                                               activity.record("mount", f"synced on the Sun ({how}): this rig is the "
                                                               "Sun master", "AstroCave"))
    suncentre.lost_advice = sunmaster.advice
    def on_moon() -> bool:
        """The scope is on the Moon: Moon (lunar) tracking set, solar mode off, AND tracking on, not parked, and
        pointing within 3 deg of the Moon. (After Home the lunar rate can still be set; without the pointing check
        the Moon picture would skip its Go To and try to centre an empty sky.)"""
        try:
            if solar.active() or solar.track_mode() != "lunar":
                return False
            st = mount.status()
            pos = st.get("position") or {}
            if not st.get("tracking") or (st.get("park") or {}).get("parked") or pos.get("ra_hours") is None:
                return False
            m = solar.bodies()["moon"]
            return astro.separation_deg(pos["ra_hours"], pos["dec_deg"], m["ra_hours"], m["dec_deg"]) <= 3.0
        except Exception:  # noqa: BLE001 - no mount: not on the Moon
            return False
    solarfocus = SolarFocus(video, af, suncentre, solar.active, moon=on_moon,
                            settings_path=cfg.state_dir / "solarfocus.json")

    def on_video_frame(*frame) -> None:   # keeps the Sun centred; scores sharpness while focusing on it
        suncentre.video_frame(*frame)
        solarfocus.video_frame(*frame)
    video.on_frame = on_video_frame
    video.cap_auto = solar.active   # the Sun under cloud: do not climb into seconds
    cam.release_for_shot = lambda: video.stop(wait=True) if video.state["on"] else None

    def solar_also(dev: str, cap: Capture) -> str:
        """A Preview or Autorun still of the Sun (solar mode, the solar camera) or of the Moon is also the
        Sun / Moon view's last frame (camera.py keeps a small copy apart; Preview keeps its own)."""
        if not re.fullmatch(r"[0-9a-f]{8}", cap.id or ""):
            return ""   # the user's own exposures only (a plate solve's, autofocus's or Skyline Scan's are not)
        what = "Autorun frame" if cap.save == "autorun" else "Preview"
        if solar.active() and dev == solar.camera():
            return f"{what} (solar mode)"
        return f"{what} on the Moon" if on_moon() else ""
    cam.solar_also = solar_also
    suncentre.free_camera = lambda: video.stop(wait=True) if video.state["on"] else None

    # the Sun watch: wait on the Sun for a clear spell and take it (sunwatch.py)
    class SunWatchRig:
        WAIT_S = 2.0

        def confirm_solar(self) -> None:
            solar.confirm(True)

        def solar_active(self) -> bool:
            return solar.active()

        def sun_alt(self) -> float:
            # bodies() has no alt_deg until the mount reports its site; without this check that was a
            # bare KeyError 'alt_deg' on "go"
            b = solar.bodies()["sun"]
            if "alt_deg" not in b:
                raise DeviceError("the mount has not reported its site yet (it may be reconnecting): try again in a minute")
            return float(b["alt_deg"])

        def sun_alt_at(self, t: float) -> float | None:   # for a watch started a few minutes early
            p = solar.sun_altaz_at(datetime.fromtimestamp(t, timezone.utc))
            return None if p is None else float(p[0])

        def sun_and_line(self, times: list[float]) -> list[tuple[float, float, float]] | None:
            # the watch ends when the Sun is behind the horizon line for the rest of the day
            if not mount.horizon_alt:
                return None
            out = []
            for at in times:
                p = solar.sun_altaz_at(datetime.fromtimestamp(at, timezone.utc))
                if p is None:
                    return None
                out.append((p[0], p[1], float(mount.horizon_alt(p[1]))))
            return out

        def _wait_mount(self, what: str, limit: float = 420.0) -> None:
            end = time.monotonic() + limit
            while mount.op.state == "running" and time.monotonic() < end:
                time.sleep(self.WAIT_S)
            if mount.op.state != "done":
                raise DeviceError(f"{what}: {mount.op.state} {mount.op.error or mount.op.step}".strip())

        def goto_sun(self, ignore_horizon: bool = False) -> None:
            moved = wheel.off_dark("the Sun watch")   # started on Dark, it would never see the Sun
            if moved:
                sunwatch._note(moved)   # noqa: SLF001
            if mount.status()["park"].get("parked"):
                mount.unpark()   # no motion; the roof is open (the user's words)
            solar.goto("sun", True, ignore_horizon)
            self._wait_mount("Go To the Sun")

        # the watching video at the recordings' exposure (1.6 ms) is the whole field
        # binned 2x2, which adds four pixels: 96 % of the disk clipped white. Washed out on the page, and a clipped
        # disk hides thin cloud from the sky watch. A quarter of the recordings' exposure brings it back in range
        # (the full-resolution recordings sat at 132 of 255 at 1.6 ms)
        WATCH_VIDEO_SHARE = 0.25

        def watch_video(self, exposure_ms: float, fps: int) -> None:
            if not video.state["on"]:
                video.start(exposure_ms * self.WATCH_VIDEO_SHARE, gain=0, field="whole", fps=fps)

        def video_frames(self) -> int | None:
            return int(video.state.get("frames") or 0) if video.state["on"] else None

        def restart_video(self, exposure_ms: float, fps: int) -> None:
            video.stop(wait=True)
            video.start(exposure_ms * self.WATCH_VIDEO_SHARE, gain=0, field="whole", fps=fps)

        def reading(self) -> dict:
            return suncentre.reading()

        def centre(self) -> tuple[bool, str]:
            if suncentre.run.state != "running":
                suncentre.start(True, exposure_s=0.004, gain=0, started_by="watch")
            end = time.monotonic() + 1800   # a search may raster out to 8 deg
            while suncentre.run.state == "running" and time.monotonic() < end:
                time.sleep(self.WAIT_S)
            r = suncentre.run
            return r.state == "done", f"{r.state}: {r.error or r.step}"

        def record(self, frames: int, box: dict | None = None, factor: float = 1.0, kind: str | None = None) -> dict:
            if video.state["on"]:
                video.stop(wait=True)
            # the watch's own exposure (one H-alpha scope needs ~1.6 ms, a small refractor 4.37), not a fixed one;
            # times ``factor`` for a prominence recording
            solar.record("sun", frames, sunwatch.settings.video_exposure_ms * factor, 0, box=box, kind=kind)
            end = time.monotonic() + frames / 5.0 + 120
            while solar.rec.state == "recording" and time.monotonic() < end:
                time.sleep(self.WAIT_S)
            return asdict(solar.rec)

        def spot_box(self) -> dict:
            return solar.spot_box(384)

        def centred_recently(self) -> bool:   # a Centre just centred the Sun: adopt it
            r = suncentre.run
            if r.state != "done" or not r.finished_utc:
                return False
            try:
                t = datetime.strptime(r.finished_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            except ValueError:
                return False
            return (datetime.now(timezone.utc) - t).total_seconds() < 300

        def tracking(self) -> bool | None:
            """Is the mount tracking? None while that says nothing (parked, moving, a Home/Park
            or a meridian flip under way, not connected)."""
            try:
                if mount.op.state == "running" or flip.run.state in ("waiting", "flipping"):
                    return None
                dev = mount.device()
                if mount.hub.values(dev, "TELESCOPE_PARK").get("PARK"):
                    return None
                eod = mount.hub.prop(dev, "EQUATORIAL_EOD_COORD")
                if eod is not None and eod.state == "Busy":
                    return None
                return bool(mount.hub.values(dev, "TELESCOPE_TRACK_STATE").get("TRACK_ON"))
            except Exception:  # noqa: BLE001
                return None

        def track_on(self) -> None:   # tracking back on at the Sun's rate (raises if the mount refuses)
            mount.set_tracking(True)
            try:
                solar.track("solar")
            except (ConfigError, DeviceError) as exc:
                log.info("sun watch: solar rate not set: %s", exc)

        def sun_ha(self) -> float | None:
            try:
                b = solar.bodies()["sun"]
                _lat, lon = mount._site(mount.device())   # noqa: SLF001
                return float(astro.hour_angle(astro.now(), lon, float(b["ra_hours"])))
            except Exception:  # noqa: BLE001
                return None

        def busy(self) -> str:   # a centring or focus started by hand holds the camera: the watch waits
            if suncentre.run.state == "running":
                return "Centre"
            if solarfocus.run.state == "running":
                return "Focus the Sun"
            return ""

        def focuser(self) -> dict:   # refocus when the focuser's temperature has moved
            f = focuser.status()
            return {"position": f.get("position"), "temperature_c": f.get("temperature_c")}

        def focus(self, near: bool = False) -> tuple[bool, str]:   # Focus the Sun: the limb, then the spot; waits
            run = solarfocus.start(True, near=near)
            end = time.monotonic() + 900
            while run.state == "running" and time.monotonic() < end:
                time.sleep(self.WAIT_S)
            if run.state == "running":
                solarfocus.stop()
                return False, "focusing took over 15 min: stopped"
            return run.state == "done", f"{run.state}: {run.error or run.step}"

        def focus_back(self, position: int) -> None:   # after a failed refocus, in steps (autofocus)
            c = getattr(af, "_cancel", None)
            if c is not None:
                c.clear()
            af._move_to(int(position))   # noqa: SLF001

        def meridian_flip(self) -> tuple[bool, str]:
            """The meridian flip now, as the page's Flip now (the watch's centring was stopped at the
            meridian limit); waits for it. Refused (DeviceError) while the Sun is not far enough past the meridian."""
            r = flip.run
            if r.state == "done" and r.finished_utc:   # the automatic flip got there first: already on the far side
                try:
                    age = time.time() - datetime.strptime(r.finished_utc, "%Y-%m-%dT%H:%M:%SZ").replace(
                        tzinfo=timezone.utc).timestamp()
                except ValueError:
                    age = 1e9
                if age < 600:
                    return True, f"done: {r.step or 'flipped'} (the automatic flip)"
            if flip.run.state not in ("waiting", "flipping"):
                flip.flip_now(confirm=True)
            end = time.monotonic() + 600
            while flip.run.state in ("waiting", "flipping") and time.monotonic() < end:
                time.sleep(self.WAIT_S)
            r = flip.run
            return r.state == "done", f"{r.state}: {r.error or r.step}"

        def park(self) -> tuple[bool, str]:
            if video.state["on"]:
                video.stop(wait=True)
            op = mount.park(wait=True, roof_open=True)   # from the Sun: Home first, then the park position
            return op.state == "done", f"{op.state} {op.error or op.step}".strip()

    from .sunwatch import SunWatch  # noqa: PLC0415
    sunwatch = SunWatch(cfg.state_dir, SunWatchRig())
    solarfocus.on_done = lambda r: sunwatch.remember_focus(r.get("position"))   # Focus the Sun by hand counts too
    def sun_for_sync() -> tuple[float, float]:
        # the Moon too. Its centre is the circle fitted to its limb, not the bright part's middle
        # (a half Moon's was 0.4 radii off), and its place is topocentric (as seen from here)
        if solar.active():
            b = solar.bodies()["sun"]
        elif on_moon():
            b = solar.bodies()["moon"]
        else:
            raise DeviceError("not syncing: not on the Sun or the Moon")
        return b["ra_hours"], b["dec_deg"]
    suncentre.sun_radec = sun_for_sync
    flip_sun_radec = lambda: (solar.bodies()["sun"]["ra_hours"], solar.bodies()["sun"]["dec_deg"])  # noqa: E731

    def sun_where() -> tuple[float, float, float]:   # the Sun's (or the Moon's) alt, az, the horizon line there
        b = solar.bodies()["moon" if on_moon() else "sun"]
        if "alt_deg" not in b:
            raise DeviceError("the mount has not reported its site yet (it may be reconnecting): try again in a minute")
        return b["alt_deg"], b["az_deg"], (mount.horizon_alt(b["az_deg"]) if mount.horizon_alt else 0.0)
    suncentre.where = sun_where
    suncentre.lit = lambda: solar.bodies()["moon"]["illumination"] if on_moon() else 1.0

    def optics_defaults() -> Optics:
        """First-time values: phase 3's configuration (the main scope's from ASIAIR-format solve logs)."""
        try:
            from acave_guide import config as gcfg  # noqa: PLC0415
            g = gcfg.load()
            return Optics(main_focal_mm=float(g.solver.optics().focal_length_mm or 0),
                          guide_focal_mm=float(g.guide.focal_length_mm or 0))
        except Exception:  # noqa: BLE001 - no phase 3: nothing known
            return Optics(main_focal_mm=cfg.camera.focal_length_mm, main_aperture_mm=cfg.camera.aperture_mm)

    def apply_optics(o: Optics) -> None:
        cfg.camera.focal_length_mm, cfg.camera.aperture_mm = o.main_focal_mm, o.main_aperture_mm
        cam._configured_for = cam._scope_for = ""  # noqa: SLF001 - send SCOPE_INFO to the camera again
        guide_cam._scope_for = ""  # noqa: SLF001
        if centerer.solver is astap_solver or getattr(centerer.solver, "acave_astap", False):
            def solver(p, ra, dec, r, f=o.main_focal_mm):
                return astap_solver(p, ra, dec, r, focal_length_mm=f or None)
            solver.acave_astap = True  # type: ignore[attr-defined]
            centerer.solver = solver
    optics = OpticsService(cfg, optics_defaults(), apply_optics)
    guide_cam.scope_info = lambda: (optics.optics.guide_focal_mm, optics.optics.guide_aperture_mm)

    def main_field_deg() -> float | None:
        """The main camera's field height from its sensor and the main focal length."""
        sen = (cam.status().get("sensor") or {}) if cam.find() else {}
        h_px, pix, f = sen.get("height"), sen.get("pixel_um"), optics.optics.main_focal_mm
        if not (isinstance(h_px, (int, float)) and isinstance(pix, (int, float)) and f):
            return None
        return math.degrees(2 * math.atan(h_px * pix / 1000.0 / (2 * f)))

    # the sky map lost the camera outline whenever the camera was not connected or no angle was known
    # (no rotator reading, no plate solve since a restart); the last good field is kept and used meanwhile
    field_file = Path(cfg.state_dir) / "camera_field.json"
    field_last: dict = {}
    try:
        field_last.update(json.loads(field_file.read_text()))
    except (OSError, ValueError):
        pass

    def camera_field(rot: dict) -> dict | None:
        """The main camera's field on the sky (deg) and its angle (rotator, else the last plate solve, else the last
        known), the size from the camera, else the last known."""
        out = _camera_field_now(rot)
        if out and out.get("angle_deg") is None and field_last.get("angle_deg") is not None:
            out.update(angle_deg=field_last["angle_deg"], angle_source="last known")
        if out is None and field_last.get("width_deg"):
            out = {**field_last, "angle_source": "last known" if field_last.get("angle_deg") is not None else None,
                   "size_source": "last known (camera not connected)"}
        if out and out.get("angle_source") in ("rotator", "plate solve") and (
                out.get("width_deg"), out.get("height_deg"), out.get("angle_deg")) != (
                field_last.get("width_deg"), field_last.get("height_deg"), field_last.get("angle_deg")):
            field_last.clear()
            field_last.update({k: out[k] for k in ("width_deg", "height_deg", "angle_deg")})
            try:
                field_file.write_text(json.dumps(field_last))
            except OSError:
                pass
        return out

    def _camera_field_now(rot: dict) -> dict | None:
        sen = (cam.status().get("sensor") or {}) if cam.find() else {}
        w_px, h_px, pix, f = sen.get("width"), sen.get("height"), sen.get("pixel_um"), optics.optics.main_focal_mm
        if not all(isinstance(v, (int, float)) and v for v in (w_px, h_px, pix)) or not f:
            return None
        size = [math.degrees(2 * math.atan(n * pix / 1000.0 / (2 * f))) for n in (w_px, h_px)]
        angle, source = rot.get("sky_deg"), "rotator"
        if angle is None:
            r = centerer.run
            got = (r.result or {}).get("rotation_deg") if r.state == "done" else None
            if got is None and r.tries:
                got = r.tries[-1].get("rotation_deg")
            angle, source = got, "plate solve"
        return {"width_deg": round(size[0], 4), "height_deg": round(size[1], 4),
                "angle_deg": angle, "angle_source": source if angle is not None else None}

    def cam_pixel_um() -> float | None:
        p = ((cam.status().get("sensor") or {}).get("pixel_um")) if cam.find() else None
        return float(p) if isinstance(p, (int, float)) and p > 0 else None
    profiles = RigProfiles(cfg, cam, wheel, af, optics).start()  # filter names, focus offsets, focal length per rig

    def on_scale(scale: float) -> None:
        if optics.measured(scale, cam_pixel_um(), centerer.last_scale_utc):
            profiles.remember()
    centerer.on_scale = on_scale
    framing = FramingImages(cfg.state_dir)
    survey = SurveyEngine(cfg.data_dir / "SkySurvey")   # the sky map's real-sky layer and the Framing pictures
    pano = Panorama(cfg.data_dir / "Panorama", lambda: horizon.points)   # the site's daytime panorama on the map
    framing.engine = survey

    def keep_solved(sol: dict) -> None:
        cf = camera_field({}) or {}
        radius = min(cf.get("width_deg") or 1.0, cf.get("height_deg") or 1.0) / 2
        near = catalog.nearest(sol["ra_deg"] / 15.0, sol["dec_deg"], radius) if sol.get("ra_deg") is not None else None
        framing.keep_solved(cam.preview_file, {**sol, "object": near["name"] if near else None},
                            cf.get("width_deg"), cf.get("height_deg"))
    centerer.on_solved = keep_solved
    def solve_for_rotator() -> dict:
        run = centerer.solve_here(wait=True)
        if run.state != "done":
            raise DeviceError(f"plate solve {run.state}: {run.error}")
        return run.result

    rotator = RotatorService(hub, cfg, cam, mount, solve_for_rotator)
    if health:
        rotator.link_frozen = health.link_frozen

    def pier_now() -> str:
        try:
            return str((mount.status().get("position") or {}).get("pier_side") or "")
        except DeviceError:
            return ""
    # which way north lies in the picture, from any plate solve: Sun pictures turned solar north up without the Sun
    north = PictureNorth(cfg.state_dir, lambda: rotator.status().get("angle"), pier_now)
    # the recordings' orientation as an SDO fit verified it, per pier side (wins for recordings)
    verified_north = VerifiedNorth(cfg.state_dir, lambda: rotator.status().get("angle"))
    suncentre.rotator_angle = lambda: rotator.status().get("angle")   # a turn means measure again
    suncentre.session_start = lambda: solar.confirmed_at
    suncentre.mirror_file = cfg.state_dir / "sun-picture-mirror.json"   # the rig's mirroring, kept
    # the pointing offset kept per rig, applied to the first Sun Go To after a Home;
    # Auto-centre's setting kept across restarts
    suncentre.offset_file = cfg.state_dir / "sun-pointing-offset.json"
    suncentre.home_utc = lambda: mount.home_utc
    suncentre.sync_lost = lambda: mount.sync_lost_utc   # any Home or Park, kept on disk
    suncentre.search_dir = cfg.state_dir / "centre-searches"   # failed searches' frames, for replay
    suncentre.on_offset = lambda text: mount._alarm(text)   # noqa: SLF001
    suncentre.on_drift = lambda text: mount._alarm(text)   # noqa: SLF001  (keep-centred pushing one way)
    suncentre.on_record = lambda rec: activity.record(
        "sun", f"pointing offset at the Sun sync: {rec['deg']} deg ({rec['words']})", "AstroCave",
        **{k: v for k, v in rec.items() if k != "words"})
    suncentre.settings_file = cfg.state_dir / "suncentre-settings.json"
    suncentre.load_settings()
    solar.sun_correction = suncentre.goto_correction

    def keep_solved_and_north(sol: dict) -> None:
        north.solved(sol)
        keep_solved(sol)
    centerer.on_solved = keep_solved_and_north
    def guide_start(dev: str, cap) -> None:
        """Autorun with "Guide": guiding must be running and settled before the first light frame."""
        ph = guide.phase() if guide else "off"
        if ph in ("guiding", "settling"):
            return
        if not guide or ph == "off":
            raise DeviceError("Guide is ticked but PHD2 is not reachable: start it (Guide tab), or untick Guide "
                              "to image unguided")
        if guidecal.needed():  # PHD2 forgot its calibration (e.g. it restarted) and the scope is near the pole
            if not cap.calibrate:
                raise DeviceError("PHD2 needs calibrating first, and the scope is too near the pole for that: press "
                                  "Shoot again and agree to the calibration trip (Dec 0 and back), or Calibrate guiding "
                                  "on the Guide tab, or untick Guide")
            cap.state = "calibrating guiding"
            guidecal.run_here(resume_guiding=True, cancelled=cam._abort.is_set)  # noqa: SLF001
            cap.state = "exposing"
            return
        cap.state = "guiding"
        guide.guide(True)
        why = guide.wait_settled(360.0, cam._abort.is_set)  # noqa: SLF001 - the Autorun's Stop
        if cam._abort.is_set():  # noqa: SLF001
            raise DeviceError("stopped while guiding started")
        cap.state = "exposing"
        if why:
            raise DeviceError(f"guiding did not start ({why}): the Autorun stopped. Untick Guide to image unguided")
    cam.guide_start = guide_start
    guidecal = GuideCalibration(mount, guide, centerer)
    flip = FlipService(cfg, mount, cam, centerer, guide).start_watch()  # also flips a watched target, if switched on
    flip.sun_radec = flip_sun_radec   # following the Sun in solar mode, a solar flip (see flip.py)

    def flip_sun_after() -> None:
        solar.track("solar")
        suncentre.start(True, None, None)
    flip.sun_after = flip_sun_after

    def flip_moon_radec() -> tuple[float, float]:
        m = solar.bodies()["moon"]
        return m["ra_hours"], m["dec_deg"]
    flip.moon_radec = flip_moon_radec   # a flip following the Moon keeps lunar tracking
    flip.moon_after = lambda: solar.track("lunar")
    flip.sun_aim = solar.sun_aim   # the flip's Sun Go To aimed for the new pier side too
    flip.rotator = rotator
    seq = SequenceService(cfg, mount, cam, wheel, centerer, guide, focuser)

    def plan_running() -> str:
        """The running plan's name (and what it is doing), or "" when none runs."""
        try:
            st = seq.status()
        except Exception:  # noqa: BLE001
            return ""
        if st.get("state") not in ("running", "starting", "waiting"):
            return ""
        return f"{(st.get('plan') or {}).get('name') or 'a plan'} ({st.get('step') or st.get('state')})"
    af.plan_started = lambda: seq.started_utc if seq.state == "running" else ""

    def plan_focus_first(target: str) -> str:   # a plan focuses on its stars before it plate solves
        try:
            run = af.start(wait=True)
        except DeviceError as exc:
            return str(exc)
        return "" if run.state == "done" else f"{run.state}: {run.error or run.step}"
    seq.focus_first = plan_focus_first
    af.f_ratio = lambda: (cfg.camera.focal_length_mm / cfg.camera.aperture_mm) if cfg.camera.aperture_mm else 0.0
    seq.refocus_due = lambda: af._filter_moved() or af._temp_moved()   # noqa: SLF001
    seq.focus_holds = lambda: af._recent_focus()   # noqa: SLF001
    seq.rotator = rotator
    seq.guide_cal = guidecal

    # guide tuning: analysis, AI advice and live auto-tune, remembered per rig (the main camera's train)
    def mount_name() -> str:
        try:
            return mount.device()
        except DeviceError:
            return ""

    def rig_id() -> dict:
        """The rig guiding is tuned for: the mount (its gears and periodic error) with the main camera's train."""
        camname = profiles.current or (cam.find() or "rig")
        f, mname = optics.optics.main_focal_mm, mount_name()
        label = camname + (f" @ {f:g} mm" if f else "")
        return {"key": f"{mname or 'mount'} | {camname}", "legacy": camname, "mount": mname,
                "label": (f"{mname} · " if mname else "") + label}

    def main_scale() -> float | None:
        pix, f = cam_pixel_um(), optics.optics.main_focal_mm
        return 206.265 * pix / f if pix and f else None

    ai = AiAdvisor(cfg.state_dir)
    signin = AiSignIn(ai)
    tuner = AutoTuner(guide, ai, cfg.state_dir, rig_id, main_scale)
    explain: dict = {"state": "idle"}

    def rig_changed(camname: str) -> None:
        def go() -> None:
            try:
                tuner.apply_saved(f"rig {camname} connected")
            except Exception as exc:  # noqa: BLE001 - PHD2 may not be up yet; the user can apply by hand
                log.warning("could not apply %s's tuned guide settings: %s", camname, exc)
        threading.Thread(target=go, name="tuned-settings", daemon=True).start()
    profiles.on_change = rig_changed
    glogs = guide.logs if guide is not None and guide.logs is not None else GuideLogs(Path.home() / "PHD2", cfg.state_dir)
    glogs.true_focal = lambda: optics.optics.guide_focal_mm or None  # PHD2's profile may have had another
    track = MountTrack(cfg.state_dir, mount.telemetry)
    if guide is not None:
        track.on_mark = guide.marks.append  # slews, meridian flips, tracking on/off on the live graph
    track.start()

    def mount_marks(name: str, t0: float, t1: float) -> dict:
        try:
            return track.summary(name, t0, t1)
        except Exception as exc:  # noqa: BLE001 - the analysis works without the mount's record
            log.warning("mount track: %s", exc)
            return {"tags": {}, "marks": [], "untracked": [], "recorded": False}

    def guide_dec_rate() -> float | None:
        """Arcsec per second of Dec guide pulse: the mount's guide rate (x sidereal)."""
        try:
            r = (mount.telemetry() or {}).get("guide_rate")
        except DeviceError:
            r = None
        return r * SIDEREAL_ARCSEC_S if isinstance(r, (int, float)) and 0.05 <= r <= 2 else None

    aligner = PolarAlign(mount, centerer, lambda: site_for(None, None)[:2])
    polar = PolarFromGuiding(glogs, cfg.state_dir, mount_name, lambda: site_for(None, None)[:2], guide_dec_rate,
                             tracked=lambda name, steps: tracked_only(name, steps)[0])

    def quality_extra() -> dict:
        out: dict = {}
        gdev = guide_cam.find()
        if gdev:
            out["GUIDECAM"] = (gdev.replace("ZWO CCD ", ""), "guide camera")
        if cam.cooler_target is not None:
            out["SET-TEMP"] = (float(cam.cooler_target), "cooler target (C)")
        return out
    cam.quality = SubQuality(cfg.state_dir, lambda: guide.history_since(0.0) if guide is not None else {},
                             lambda t0, t1: mount_marks(mount_name(), t0, t1), main_scale, quality_extra)

    def after_start() -> None:
        """Once the mount is known: refill the guide graph from its PHD2 logs, and carry on keep-tuning."""
        for _ in range(60):
            if mount_name():
                break
            time.sleep(2.0)
        name = mount_name()
        if guide is not None and name:
            guide.backfill(name)
            if guide.history:
                extra = mount_marks(name, guide.history[0][0], time.time())["marks"]
                merged = sorted([*guide.marks, *extra], key=lambda m: m[0])
                guide.marks.clear()
                guide.marks.extend(merged)
        try:
            tuner.resume()
        except DeviceError as exc:
            log.warning("auto-tune: could not carry on: %s", exc)
    if guide is not None:
        threading.Thread(target=after_start, name="guide-after-start", daemon=True).start()
    horizon = Horizon(cfg, site=lambda: site_for(None, None)[:2])  # one horizon per site
    suncentre.line_measured = horizon.measured_here   # trees only on a measured line
    solar.line_measured = horizon.measured_here
    mount.horizon_alt = horizon.alt
    hscan = HorizonScan(cfg, mount, cam, horizon, guide_cam, guide)
    hscan.main_field_deg = main_field_deg
    hscan.gps = lambda: gps.status()
    hscan.solar_active = solar.active   # a solar filter on: no daytime scan

    def scan_busy() -> str:
        if af.run_state.state == "running":
            return "an autofocus is running"
        if seq.state in ("running", "waiting"):
            return "a plan is running"
        c = cam.capture
        if c.id and c.state not in ("idle", "done", "failed", "aborted"):
            return "the main camera is taking frames"
        return ""
    hscan.busy = scan_busy

    def af_blocked() -> str:
        if hscan.run.state == "running":
            return "a Skyline Scan is moving the mount"
        if mount.status().get("slewing"):
            return "the mount is slewing"
        return ""
    af.blocked = af_blocked
    af.restore_interrupted()

    def default_filter_at_start() -> None:   # the first filter: once the wheel answers after AstroCave starts
        for _ in range(120):
            st = wheel.status()
            if st.get("connected") and st.get("slot") is not None:
                if not cam._busy.locked():   # noqa: SLF001
                    try:
                        wheel.go_default("start-up")
                    except Exception as exc:  # noqa: BLE001
                        log.warning("default filter at start-up: %s", exc)
                return
            time.sleep(2.0)
    threading.Thread(target=default_filter_at_start, name="default-filter", daemon=True).start()
    hscan.focal_mm = lambda kind: optics.optics.main_focal_mm if kind == "main" else optics.optics.guide_focal_mm
    hlearn = HorizonLearner(cfg, mount, cam, horizon)

    def sun_saw(state: str, alt: float, az: float, line: float) -> None:
        """The Sun measures the trees (it can go behind them well above what the line says):
        behind them, the trees reach above its disk; clearly in view, they are below it. Suggestions only."""
        # each suggestion with the picture it rests on (the live video's frame now)
        pic = video.jpeg or None
        when = f"alt {alt:.1f}, az {az:.0f} (the line there: {line:.1f})"
        if state == "trees":
            hlearn.suggest(az, alt + SUN_RADIUS_DEG, "the Sun went behind trees here", picture=pic,
                           picture_note=f"the Sun's live video as it went behind trees, {when}")
        elif state == "clear" and alt < line:
            hlearn.suggest(az, max(0.0, alt - SUN_RADIUS_DEG), "the Sun was in view here", lower=True, frames=1,
                           picture=pic, picture_note=f"the Sun's live video, whole and bright, {when}")
    suncentre.on_sky = sun_saw
    if guide is not None:  # guide frames, every few seconds, show where the sky is clear too
        guide.after_frame.append(hlearn.guide_frame)
    traffic = TrafficService(cfg, mount, cam)
    traffic.scale_source = lambda: centerer.last_scale
    sattrack = SatTracker(mount, traffic, camera=cam).start_alerts()
    # what is coming, for the page: crossings, the flip, the sequence, moon and twilight, and (Keep Looking Up, set up
    # further on) tonight's sky events, alerts, news and the update's highlights
    ticker = Ticker(traffic, traffic._site, seq.status, flip.status,  # noqa: SLF001
                    klu=lambda: klu.status(), highlights=lambda: klu.highlights()).start()
    calib = Calibration(cam.data_dir)
    live = LiveStack(cfg, cam, calib)
    roof = RoofService(cfg.state_dir, lambda: mount.parked).start()  # roll-off roof via its own controller
    def _sun_alt_or_none() -> float | None:   # a loaded plan holds the cooler at night
        try:
            return float(solar.bodies()["sun"]["alt_deg"])
        except Exception:  # noqa: BLE001
            return None

    parkcare = ParkCare(cfg.state_dir, lambda: mount.parked, [cam],   # parked a while: the cooler off
                        plan_running=lambda: plan_holds_cooler(seq.status(), sun_alt_deg=_sun_alt_or_none())
                        or flats.holds_cooler()).start()   # ... never while a plan
    # runs, or is stopped mid-night with frames left
    seq.cooler_held = lambda: bool(parkcare.held)
    cam.parked = guide_cam.parked = lambda: mount.parked   # parked: light frames wait (darks, bias, flats go on)

    def watch_park() -> None:
        """At the moment the mount parks, light frames stop; the override ends when it unparks."""
        was = None
        while True:
            time.sleep(2.0)
            try:
                now = bool(mount.parked)
                if now and was is False:
                    for c in (cam, guide_cam):
                        c.on_parked()
                    if not cam.lights_when_parked and video.state["on"]:
                        log.info("the mount parked: live video off")
                        video.stop()
                if not now and was:
                    cam.lights_when_parked = guide_cam.lights_when_parked = False
                was = now
            except Exception:  # noqa: BLE001 - keep watching
                log.exception("park watch")
    threading.Thread(target=watch_park, name="park-lights", daemon=True).start()
    mount.roof_block = roof.goto_block
    mount.motion_block = roof.motion_block
    # the mount's own network link (mountlink.py): read-only watch + the mount maker's app's Unpark
    from .mountlink import LinkService  # noqa: PLC0415

    def _rig_pos() -> dict | None:
        try:
            return mount.status().get("position")
        except Exception:  # noqa: BLE001
            return None
    mountlink = LinkService(cfg.state_dir, _rig_pos,
                            record=lambda kind, text, who, **d: activity.record(kind, text, who, **d))
    mount.link_parked, mount.link_release = mountlink.parked, mountlink.release
    if not os.environ.get("ACAVE_NO_MOUNTLINK"):
        mountlink.start()
    app.state.mountlink = mountlink

    # Calibration -> Flats: a flat-panel procedure in flats.py, programmed into the application so any user can
    # run it; the hardware through FlatsRig below.
    # The panel's driver goes into this indiserver through its control FIFO (lightpanel.py); no mount anywhere in it.
    from .flats import FlatsJob  # noqa: PLC0415
    from .lightpanel import LightPanel  # noqa: PLC0415
    lightpanel = LightPanel(hub, cfg, cfg.state_dir)

    class FlatsRig:
        WAIT_S = 1.0

        def camera(self) -> dict:
            return cam.status()

        def set_cooler(self, target_c: float) -> None:
            cam.set_cooler(True, target_c)
            parkcare.hold("flats")

        def lights(self) -> dict | None:
            """The lights' setup: the most used size, gain, offset and binning of the last 30 days' lights."""
            try:
                setups = calib.lights_setups(30.0)
            except Exception as exc:  # noqa: BLE001 - no lights known: the camera's settings
                log.info("flats: lights: %s", exc)
                return None
            if not setups:
                return None
            weight: dict[tuple, int] = {}
            temps: dict[tuple, list] = {}
            for st in setups:
                k = (st.get("width"), st.get("height"), st.get("gain"), st.get("offset"), st.get("binning"))
                weight[k] = weight.get(k, 0) + max(1, len(st.get("folders") or []))
                if isinstance(st.get("temp_c"), (int, float)):
                    temps.setdefault(k, []).append(st["temp_c"])
            k = max(weight, key=lambda x: weight[x])
            t = sorted(temps.get(k) or [])
            return {"width": k[0], "height": k[1], "gain": k[2], "offset": k[3], "binning": k[4],
                    "temp_c": t[len(t) // 2] if t else None}

        def star_focus(self) -> int | None:
            if focuser.find() is None:
                return None
            for h in reversed(af.history):   # star autofocus only: the Sun's and Moon's focus are kept elsewhere
                if isinstance(h.get("position"), (int, float)):
                    return int(h["position"])
            return None

        def focus_to(self, position: int) -> None:
            # in steps of 1000 or less (some focusers fail longer moves, see autofocus.MAX_MOVE_STEPS)
            from .autofocus import MAX_MOVE_STEPS  # noqa: PLC0415
            cur = focuser.status().get("position")
            while isinstance(cur, (int, float)) and abs(position - cur) > MAX_MOVE_STEPS:
                self.focus_to(int(cur) + (MAX_MOVE_STEPS if position > cur else -MAX_MOVE_STEPS))
                cur = focuser.status().get("position")
            focuser.move_to(position)
            end = time.monotonic() + 300
            time.sleep(self.WAIT_S)
            while time.monotonic() < end:
                st = focuser.status()
                if not st.get("moving") and isinstance(st.get("position"), (int, float)) \
                        and abs(st["position"] - position) <= 2:
                    return
                time.sleep(self.WAIT_S)
            raise DeviceError(f"the focuser did not reach {position}")

        def wheel(self) -> dict | None:
            if wheel.find() is None:
                return None
            w = wheel.status()
            return w if w.get("connected") else None

        def set_filter(self, slot: int) -> None:
            wheel.set_slot(int(slot))
            wheel.wait_for(int(slot), 90.0)

        def dark_slot(self) -> int | None:
            from .filterid import dark_slot_of  # noqa: PLC0415
            return dark_slot_of(wheel.status().get("names") or [], fid.run.slots)

        def expose(self, seconds, kind, count, save, settings, progress) -> dict:
            c = cam.expose(float(seconds), kind, settings.get("gain"), settings.get("offset"), settings.get("binning"),
                           save="autorun" if save else "none", target="Flats" if kind == "flat" else "FlatDark",
                           count=int(count), run_before=False)
            end = time.monotonic() + 600 + int(count) * (float(seconds) + 30)
            seen = -1
            while c.state not in ("done", "failed", "aborted"):
                if c.saved != seen:
                    seen = c.saved
                    progress(seen)
                if time.monotonic() > end:
                    cam.abort()
                    raise DeviceError("the camera stopped answering (no frame in time)")
                time.sleep(0.5)
            progress(c.saved)
            if c.state != "done":
                raise DeviceError(f"the camera: {c.error or c.state}")
            return {"stats": dict(c.stats), "path": c.path}

        def abort(self) -> None:
            cam.abort()

        def set_frame(self, width: int, height: int) -> None:
            # after a driver restart CCD_FRAME can be the sensor's full width (6248), not 6240
            dev, to = cam.device(), cfg.devices.indi.timeout
            hub.call(lambda c: c.set(dev, "CCD_FRAME", {"X": 0, "Y": 0, "WIDTH": int(width), "HEIGHT": int(height)},
                                     timeout=to), timeout=to + 5)

        def build_master(self, kind: str, path: str) -> dict:
            from . import fits as _fits  # noqa: PLC0415
            from .calib import describe, group_key  # noqa: PLC0415
            key = group_key(describe(_fits.header(cam.data_dir / path)), kind)
            end = time.monotonic() + 1800
            while calib.job.state == "running" and time.monotonic() < end:   # one built at a time
                time.sleep(2.0)
            calib.build(kind, key, wait=True)
            return asdict(calib.job)

        def discard(self, path: str) -> None:
            if path and ".." not in path:
                (cam.data_dir / path).unlink(missing_ok=True)

        def angle(self) -> float | None:
            try:
                a = rotator.status().get("angle") if rotator.find() else None
            except Exception:  # noqa: BLE001
                a = None
            if isinstance(a, (int, float)):
                return float(a)
            la = cam.last_angle or {}
            return float(la["rotation_deg"]) if isinstance(la.get("rotation_deg"), (int, float)) else None

        def panel(self):
            lightpanel.open()
            return lightpanel

    flats = FlatsJob(cfg.state_dir, FlatsRig())
    mount.motion_locks.append(flats.mount_block)   # nothing moves the mount while flats run
    remote = RemoteStorage(cfg.data_dir, cfg.state_dir).start()  # frames also to a NAS/computer/drive, checked
    cam.after_frame.append(remote.after_frame)
    advisor = CameraAdvisor(cam, cfg.state_dir)  # gain / offset / exposure from the camera's own noise
    cam.after_frame.append(advisor.after_frame)
    cam.before_dark = dark_slot_hook(wheel, lambda: fid.run.slots)  # darks/bias through the dark slot
    camsettings = CameraSettings({"main_camera": cam, "guide_camera": guide_cam}, advisor, cfg.state_dir,
                                 lambda: [{"kind": m.kind, **m.info} for m in calib.masters()]).start()
    recorder = GuideRecorder(cfg.data_dir, cfg.state_dir).start()  # guide camera time-lapse + what flew through

    # the data folders on the USB stick, the card as the safety net: a look every 5 s; folders move
    # onto the stick only when nothing is being written (a plan, an exposure, a solar or guide-camera recording)
    from .storage import DataDrive  # noqa: PLC0415

    def data_busy() -> bool:
        return (seq.state in ("running", "starting", "waiting") or cam.capture.state == "exposing"
                or solar.rec.state == "recording" or getattr(recorder, "_cur", None) is not None)
    data_drive = DataDrive(cfg.data_dir, cfg.data_drive, data_busy)

    def data_drive_watch() -> None:
        last = None
        while True:
            try:
                st = data_drive.check()
                if st["state"] != last:
                    log.info("data drive: %s %s", st["state"], st["note"])
                    last = st["state"]
            except Exception as exc:  # noqa: BLE001 - the watch never stops
                log.warning("data drive check: %s", exc)
            time.sleep(5)
    threading.Thread(target=data_drive_watch, name="data-drive", daemon=True).start()
    if hasattr(health, "checks"):   # a stuck move is an alarm on the page, with its fix
        health.checks.append(("data_drive", lambda: data_drive.note if data_drive.state == "stuck" else ""))

    def norad_of(name: str) -> str:
        m = re.search(r"\((\d+)\)\s*$", traffic.sat_label(name) if hasattr(traffic, "sat_label") else "")
        return m.group(1) if m else ""
    def on_catch(name: str, t: float, sp, pa) -> None:
        """A tracker catch: into the crossings list, and its pictures and frames into the gallery's Events (so the
        night's special events show in the gallery)."""
        e = recorder.add_catch(name, t, norad_of(name), sp, pa)
        event = time.strftime("%Y-%m-%d ", time.localtime(t)) + re.sub(r"\s*\(\d+\)\s*$", "", name) + " pass"
        files = [f"GuideVideo/{e[k]}" for k in ("file",) if e.get(k)]
        label = traffic.sat_label(name) if hasattr(traffic, "sat_label") else name
        frames = cfg.data_dir / "Preview" / f"SAT {label}"
        if frames.is_dir():   # the burst's frames round this crossing
            files += [f"Preview/SAT {label}/{p.name}" for p in frames.iterdir() if p.is_file() and abs(p.stat().st_mtime - t) < 90]
        for rel in files:
            try:
                gallery.copy_into_event(cfg.data_dir, event, rel)
            except (ValueError, OSError) as exc:
                log.info("event %s: %s not copied: %s", event, rel, exc)
        if e.get("id"):   # its clip is made a little later from the frames after: copied once it is there
            def clip_later() -> None:
                for _ in range(60):
                    time.sleep(5)
                    ev = next((x for x in recorder.index["events"] if x.get("id") == e["id"]), {})
                    if ev.get("clip"):
                        try:
                            gallery.copy_into_event(cfg.data_dir, event, f"GuideVideo/{ev['clip']}")
                        except (ValueError, OSError) as exc:
                            log.info("event %s: clip not copied: %s", event, exc)
                        return
            threading.Thread(target=clip_later, name="event-clip", daemon=True).start()
    sattrack.on_catch = on_catch
    recorder.busy = lambda: bool(mount.status().get("slewing"))
    recorder.pointing = lambda: mount.status().get("position") or {}
    recorder.parked = lambda: mount.parked
    cam.sky_events = recorder.events_between   # the main camera's lights note what the guide camera saw
    cam.trails = MainTrails()   # ... and whether its streak is in the frame too

    def audit_known() -> dict:
        """File audit: what AstroCave knows for a frame's standard fields, and why it cannot know others."""
        out: dict = {"SWCREATE": f"AstroCave {VERSION}", "_why": {}}
        try:
            fs = focuser.status() if focuser is not None else {"device": None}
        except Exception as exc:  # noqa: BLE001
            fs = {"device": "?", "error": str(exc)}
        if not fs.get("device"):
            out["_why"]["FOCPOS"] = out["_why"]["FOCTEMP"] = "no focuser on this rig"
        else:
            if fs.get("position") is not None:
                out["FOCPOS"] = int(fs["position"])
            else:
                out["_why"]["FOCPOS"] = "the focuser did not answer"
            if fs.get("temperature_c") is not None:
                out["FOCTEMP"] = round(float(fs["temperature_c"]), 2)
            else:
                out["_why"]["FOCTEMP"] = "no temperature sensor on this focuser"
        try:
            alias = (rigname.get() or {}).get("alias") or ""
        except Exception:  # noqa: BLE001
            alias = ""
        owner = str(getattr(cfg, "observer", "") or "").strip()
        if owner:
            out["OBSERVER"] = owner
        else:
            out["_why"]["OBSERVER"] = ("no observer name set (rig " + alias + ")") if alias else "no observer name set"
        return out
    cam.audit_known = audit_known

    def audit_known_video(cam_dev: str, rec) -> dict:
        """The same for a Sun/Moon recording (SER): the camera's own numbers at the end of the recording."""
        out = audit_known()
        why = out["_why"]
        sc = solar.scfg
        vals = hub.values
        out["OBJECT"] = {"sun": "Sun", "moon": "Moon"}.get(str(rec.target).lower(), str(rec.target or "")) + \
            (" (prominences)" if rec.kind == "prom" else "")
        out["EXPTIME"] = round(rec.exposure_ms / 1000.0, 6) if rec.exposure_ms else None
        if not out["EXPTIME"]:
            why["EXPTIME"] = "the recording's exposure was not known"
        out["DATE-OBS"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(rec.started)) if rec.started else None
        out["INSTRUME"] = cam_dev or None
        out["TELESCOP"] = sc.telescope or None
        if not sc.telescope:
            why["TELESCOP"] = "no telescope name set in the Sun settings"
        out["FOCALLEN"] = sc.focal_mm or None
        if not sc.focal_mm:
            why["FOCALLEN"] = "no focal length set in the Sun settings"
        try:
            g = vals(cam_dev, "CCD_CONTROLS")
            out["GAIN"], out["OFFSET"] = g.get("Gain"), g.get("Offset")
            out["CCD-TEMP"] = vals(cam_dev, "CCD_TEMPERATURE").get("CCD_TEMPERATURE_VALUE")
            px = vals(cam_dev, "CCD_INFO").get("CCD_PIXEL_SIZE")
            out["XPIXSZ"] = px
        except Exception as exc:  # noqa: BLE001
            why.setdefault("GAIN", f"the camera did not answer ({exc})")
        try:
            slot_name = wheel.status().get("filter") if wheel is not None else None
        except Exception:  # noqa: BLE001
            slot_name = None
        if slot_name:
            out["FILTER"] = slot_name
        else:
            why["FILTER"] = ("none on this rig: the solar filter / etalon is fixed on the scope"
                             if wheel is None or not (wheel.status() or {}).get("device") else "the wheel did not answer")
        try:
            lat, lon = mount._site(mount.device())   # noqa: SLF001 - kept in the rig's own sidecar, hidden in exports
            out["SITELAT"], out["SITELONG"] = round(lat, 4), round(lon, 4)
        except Exception as exc:  # noqa: BLE001
            why["SITELAT"] = why["SITELONG"] = f"the mount's site was not readable ({exc})"
        return out
    solar.audit_known = audit_known_video
    recorder.on_sky = lambda: (lambda m: bool(m.get("tracking")) and not m.get("park", {}).get("parked"))(mount.status())
    recorder.classifier = TransientClassifier(traffic, lambda: mount._site(mount.device()))  # noqa: SLF001
    recorder.solver = guide_picture_solver   # each streak's picture plate solved (its own sky map)
    # something crossing the guide camera's view during a plan's light frame ends that frame, which is
    # taken again once the object has left the main field (crossguard.py)
    crossing = CrossingGuard(cfg.state_dir, field_radius_from(traffic), aborted=lambda: cam._abort.is_set())  # noqa: SLF001
    recorder.on_event = crossing.event
    cam.last_check.append(crossing.before_attempt)
    cam.exposure_guard = combine(flip.exposure_guard, crossing.guard)

    def dodge_note(text: str) -> None:   # what a frame was held for, or retaken for, in the plan's log
        if seq.state == "running":
            seq._note(text)   # noqa: SLF001
    traffic.on_dodge = dodge_note
    crossing.on_note = dodge_note
    cam.on_trail = lambda target, n, trail, seen: dodge_note(
        f"{target + ' ' if target else ''}frame {n}: a {'faint ' if trail.get('faint') else ''}trail "
        f"({trail['length']:.0f} px){'' if seen else ', too faint for the guide camera'}: kept for the stack to "
        "take out (header MNTRAIL)")
    if guide is not None:
        guide.after_frame.append(recorder.add_frame)
        guide.record_wanted = recorder.wants_frames
        guide.parked = lambda: mount.parked
        mount.before_slew.append(guide.stop_for_slew)
    mount_site = lambda: mount._site(mount.device())  # noqa: E731, SLF001 - the mount knows the site
    weather = WeatherService(cfg, mount_site, cam)
    app.state.weather = weather   # the tests reach the sky check through it
    launches = LaunchService(mount_site)
    gps = gps or GpsService()  # not started here: __main__ starts the gpsd reader
    setup = SetupService(hub, cfg, mount, gps)
    # which feature groups this rig uses; the gear proposes them in the first setup
    features = FeatureService(cfg.state_dir, setup.needed,
                              lambda: {"solar": bool(cfg.solar.enabled), "roof": bool(roof.settings.enabled)})

    def site_height_m() -> float | None:
        """Observatory height for satellite/aircraft geometry: the GPS, else the mount's site elevation."""
        h = gps.height_m()
        if h is not None:
            return h
        elev = hub.values(mount.device(), "GEOGRAPHIC_COORD").get("ELEV")
        return float(elev) if isinstance(elev, (int, float)) and elev else None
    traffic.height_source = site_height_m
    nightplan = NightPlanner(cfg, lambda: site_for(None, None)[:2], weather, pi_timezone).start()
    if guide is not None:  # PHD2 and AstroCave must never expose the guide camera at the same time
        guide.before_capture = lambda: guide_cam.stop_live(wait=True)
        guide.direct_live = lambda: bool(guide_cam.live["on"])
        # while PHD2 is connected it owns the guide camera (it can start looping any moment: an
        # AstroCave live frame during PHD2's start gave "exposure error" and PHD2 fell back to streaming)
        guide_cam.blocked_by = lambda: ("PHD2 is running: the guide view comes from PHD2" if guide.connected else "")

        def can_guide() -> str:
            why = mount.locked_by()   # flats (a panel on the scope): guiding moves the mount
            if why:
                return why
            m = mount.status()
            if not m.get("connected"):
                return "the mount is not connected"
            if m.get("park", {}).get("parked"):
                return "the mount is parked: unpark it and turn tracking on first"
            if not m.get("tracking"):
                return "the mount is not tracking: turn tracking on first (guiding corrects tracking, it cannot replace it)"
            dec = (m.get("position") or {}).get("dec_deg")
            if not guide.calibrated and isinstance(dec, (int, float)) and abs(dec) > 60:
                return (f"the scope points at Dec {dec:.0f}: PHD2 must calibrate first, and near the pole RA "
                        "corrections barely move the star, so the calibration comes out wrong. Point near Dec 0 "
                        "(within about 1 h of the meridian), calibrate there, then guide anywhere")
            return ""

        guide.can_guide = can_guide

    def phd2_wanted() -> dict:
        """The guide gear AstroCave sees: what PHD2's profile should name."""
        out: dict = {}
        gdev = guide_cam.find()
        if gdev and hub.values(gdev, "CONNECTION").get("CONNECT"):
            out["camera"] = gdev
            px = hub.values(gdev, "CCD_INFO").get("CCD_PIXEL_SIZE")
            if isinstance(px, (int, float)) and 1 <= px <= 30:
                out["pixel_size_um"] = round(float(px), 2)
        try:
            out["mount"] = mount.device()
        except DeviceError:
            pass
        if optics.optics.guide_focal_mm:
            out["focal_length_mm"] = optics.optics.guide_focal_mm
        return out

    phd2gear = Phd2Gear(cfg.state_dir, phd2_wanted, lambda: guide.app_state if guide is not None else None)
    if guide is not None:
        phd2gear.start()  # PHD2 follows the rig's guide camera, mount and guide scope (never mid-guide)
    catalog = SkyCatalog()

    # the processing hand-off: the rig queues finished sessions; the processing computer's service claims and finishes
    # them in PixInsight and puts the 16-bit TIF in the Gallery
    processing = ProcessingQueue(cfg.state_dir)
    from .procadvisor import ProcessingAdvisor  # noqa: PLC0415
    procadv = ProcessingAdvisor(cfg.state_dir)
    # Sign for release from the Gallery: the rig keeps the requests; the processing computer's companion signs
    from .signreq import SignRequests  # noqa: PLC0415
    signreqs = SignRequests(cfg.state_dir, cfg.data_dir)
    # Publishing: once an image is signed, it is published. A small queue; the publishing companion (on the
    # user's computer) does the rest
    from . import publish as publish_mod  # noqa: PLC0415

    def publish_busy() -> str:
        p = plan_running()
        if p:
            return f"the plan {p} is running"
        return "the Sun watch is running" if sunwatch.running() else ""
    publishing = publish_mod.Publishing(cfg.state_dir, busy=publish_busy,
                                        record=lambda text: activity.record("publish", text, "AstroCave"))
    # Transients: follow a known object through the archive; the processing computer measures
    transientjobs = TransientJobs(cfg.state_dir)

    def site_or_none():
        try:
            return site()
        except Exception:  # noqa: BLE001 - no mount: no site
            return None

    # mosaics: campaigns of many hours, a plan each night; frames counted as plans finish, and a
    # finished campaign goes to the processing computer as one mosaic job
    mosaics = Mosaics(cfg.state_dir, site_or_none, horizon.alt)
    trsurvey = TransientSurvey(cfg.state_dir, site_or_none, horizon.alt, transientjobs)   # science nights: search jobs after each look

    def survey_night_filter() -> int | None:
        """The wheel's broadband night filter: UV-IR / UVIR / L / Lum, first found; None: no wheel."""
        from .trsurvey import broadband_slot   # noqa: PLC0415
        try:
            return broadband_slot(wheel.status().get("names") or [])
        except Exception:  # noqa: BLE001
            return None
    trsurvey.night_filter = survey_night_filter
    # each object is Image, Transient or Both; first start: survey targets Transient, M 31 Both
    from .objectflags import ObjectFlags, pictured, searched  # noqa: PLC0415
    objflags = ObjectFlags(cfg.state_dir, lambda: [t.name for t in trsurvey.targets])

    def gaia_ahead() -> None:
        """Saves time on point checks: keep Gaia DR4 for the square degrees
        around the enabled survey targets ahead of time, so point checks there answer at once from DR4. Only while no
        plan is on (it stops between square degrees when one starts); first 10 min after start, then every 6 h."""
        from . import pointcheck   # noqa: PLC0415
        busy = lambda: seq.state in ("running", "starting", "waiting")   # noqa: E731
        time.sleep(600)
        while True:
            try:
                if not busy():
                    pointcheck.CACHE_DIR = cfg.state_dir / "catalogues"
                    fields = [(t.ra_hours * 15.0, t.dec_deg) for t in list(trsurvey.targets) if t.enabled]
                    r = pointcheck.prefetch(fields, stop=busy)
                    log.info("Gaia DR4 kept ahead around %d survey targets: %s", len(fields), r)
            except Exception:  # noqa: BLE001 - tried again next time
                log.exception("Gaia DR4 ahead of time")
            time.sleep(6 * 3600)
    threading.Thread(target=gaia_ahead, name="gaia-dr4-ahead", daemon=True).start()
    seq.object_purpose = objflags.get

    def route_flags(imaged: dict) -> dict:
        """Each imaged target's flag (its row's Image/Transient/Both, else the object's); Transient/Both join the
        survey list so the search follows them. Returns {name: flag}."""
        out = {}
        for name, info in imaged.items():
            f = objflags.flag_for(name, str(info.get("purpose") or ""))
            out[name] = f
            if searched(f):
                try:
                    trsurvey.ensure(name, info.get("ra_hours"), info.get("dec_deg"))
                except Exception as exc:  # noqa: BLE001 - the hand-off goes on
                    log.warning("survey: could not add %s: %s", name, exc)
        return out
    mosaics.on_complete = lambda c: processing.create(c["name"], preset="mosaic", panels=c["panel_names"],
                                                      panel_dirs=c["panel_dirs"], ra_hours=c["ra_hours"],
                                                      dec_deg=c["dec_deg"], reason="mosaic finished")

    def plan_imaged(imaged: dict) -> None:
        mosaics.record(imaged)
        panel_names = {n for c in mosaics.status()["campaigns"] for n in c["panel_names"]}
        imaged = {k: v for k, v in imaged.items() if k not in panel_names}   # panels: one job for the whole mosaic
        for info in imaged.values():
            if info.get("ra_hours") is not None:
                o = catalog.nearest(info["ra_hours"], info["dec_deg"], 0.5)
                info["type"] = (o or {}).get("type")
        flags = route_flags(imaged)
        for j in trsurvey.record(imaged):   # before the processing hand-off: survey targets keep their full names
            log.info("survey: search queued for %s", j["frames_target"])
        # an object flagged only Transient is searched, not stacked as a picture (Both: both)
        made = processing.plan_finished({k: v for k, v in imaged.items() if pictured(flags.get(k, ""))})
        for j in made:
            log.info("processing: queued %s (%s preset)", j["target"], j["preset"])
    seq.on_finished = plan_imaged
    # live science nights: each survey target's search as soon as its block is done; a search that
    # comes back with an unidentified change on its newest night is a candidate (an alarm and a line in Science)
    def target_done(imaged: dict) -> None:
        route_flags(imaged)
        trsurvey.record(imaged, live=True)
        trsurvey.reshot(imaged)   # a re-shot candidate's Verify (the TESS follow-up, step 3)
        paths.on_target_done(imaged)   # a path follow-up's frames: checked along its path
    seq.on_target_done = target_done
    # discoveries in their own folder, done fully, not partially: repeated finds filed under Reports/Discoveries,
    # each with a Follow queued by itself (discoveries.py)
    from .discoveries import STATUSES as DISC_STATUSES, Discoveries  # noqa: PLC0415

    def disc_alarm(text: str) -> None:
        if health is not None:
            health._alarm(text, "warn")  # noqa: SLF001
    discoveries = Discoveries(cfg.data_dir, transientjobs.reports,
                              queue=lambda kind, ft, obj, ra, dec, mag: transientjobs.create(kind, ft, obj, ra, dec, mag),
                              alarm=disc_alarm)
    app.state.discoveries = discoveries

    # the rig watches its own long jobs; a running job that has not moved for 45 min is told
    from .jobwatch import JobWatch  # noqa: PLC0415
    jobwatch = JobWatch({"Transient": lambda: transientjobs.status()["jobs"],
                         "Processing": lambda: processing.status()["jobs"]}, alarm=disc_alarm)
    if not os.environ.get("ACAVE_NO_NIGHTWATCH"):
        jobwatch.start()
    app.state.jobwatch = jobwatch

    # predictive path capture, to check an orbit on other nights: a moving
    # object's path from the processing computer, its best slot added to the end of the plan, its frames checked
    from .pathfollow import PathFollow  # noqa: PLC0415

    def _path_alt(ra_h: float, dec: float, when: datetime):
        st = site_or_none()
        return None if not st else astro.altaz_j2000(ra_h, dec, when, st[0], st[1])[0]

    def _path_floor(ra_h: float, dec: float, when: datetime) -> float:
        from . import trsurvey as _trs   # noqa: PLC0415
        st = site_or_none()
        low = trsurvey.settings.min_alt_deg
        if not st or not horizon.alt:
            return low
        az = astro.altaz_j2000(ra_h, dec, when, st[0], st[1])[1]
        hz = horizon.alt(az)
        return low if hz is None else max(low, hz + _trs.HORIZON_MARGIN_DEG)

    def _path_moon(ra_h: float, dec: float, when: datetime):
        m = astro.moon(when)
        return None if m["illumination"] < 0.3 else astro.separation_deg(ra_h, dec, m["ra"], m["dec"])
    paths = PathFollow(cfg.state_dir, transientjobs.create, seq.append_target, _path_alt,
                       lambda t: dark_window(t), _path_floor, _path_moon, alarm=disc_alarm,
                       night_plan=lambda: not seq.plan.targets or any(r.kind == "light" for t in seq.plan.targets
                                                                      for r in t.rows))
    app.state.paths = paths

    def night_tools(job: dict, result: dict) -> None:
        """After a search, each of its nights with LONG_NIGHT_S of frames or more gets its track stacks
        of the known asteroids and the blind search for movers (a 10 x 60 s survey look is too short to see motion)."""
        if job.get("kind") != "search" or job.get("state") != "done":
            return
        for night, info in ((result or {}).get("nights") or {}).items():
            m = re.match(r"(\d+)x(\d+(?:\.\d+)?)s", str((info or {}).get("frames") or ""))
            if m and int(m.group(1)) * float(m.group(2)) >= 2700:   # 45 min or more of frames
                for kind in ("trackstack", "blindmove"):
                    if not any(j.kind == kind and j.frames_target == job["frames_target"] and j.since == night
                               for j in transientjobs.jobs):
                        transientjobs.create(kind, job["frames_target"], job["frames_target"], since=night)

    def job_done(job: dict, result: dict) -> None:
        paths.on_job(job, result)
        night_tools(job, result)
        trsurvey.review(job, result)
        discoveries.on_job(job, result)
        retry_lost_source(job, result)

    def retry_lost_source(job: dict, result: dict) -> None:
        """A frame source can be lost mid-copy (a file moved while it was read): a search that
        could not reach one of its frame sources is queued once more by itself, and the user is told."""
        lost = ((result or {}).get("frame_sources") or {}).get("unreachable") or []
        if job.get("kind") != "search" or not lost:
            return
        names = ", ".join(u.get("name", "?") for u in lost)
        since = time.time() - 6 * 3600
        tries = sum(1 for j in transientjobs.jobs if j.kind == "search" and j.frames_target == job.get("frames_target")
                    and j.created >= since)
        if tries <= 1:
            transientjobs.create("search", job["frames_target"], job.get("object") or job["frames_target"])
            disc_alarm(f"Search of {job['frames_target']} could not reach {names}: searched again by itself")
        else:
            disc_alarm(f"Search of {job['frames_target']} still could not reach {names} after a second try: "
                       "its older nights are missing from the result (see the report's sources)")
    transientjobs.on_done = job_done

    @app.get("/api/transients/paths")
    async def paths_list(show: str = "all") -> dict:
        """Every path follow-up, newest first. ``show``: all (default; the processing computer reads every one's
        frame names), open, or closed."""
        if show not in ("all", "open", "closed"):
            raise HTTPException(400, "show: all, open or closed")
        return {"entries": await _run(lambda: paths.list(show))}

    @app.post("/api/transients/paths/close")
    async def paths_close(body: dict, request: Request) -> dict:
        """{"target", "reason", "who"?}: the follow-up is closed with
        the reason, kept (never deleted) and shown apart from the open ones. The plan is not touched."""
        who = str(body.get("who") or "").strip()[:60] or caller(request)
        target = str(body.get("target") or "")
        e = await checked(lambda: paths.close(target, str(body.get("reason") or ""), who), "no open follow-up by that name")
        activity.record("action", f"Path follow-up {e['target']} closed: {e['closed']['reason']}", who,
                        target=e["target"], state_before=e["closed"].get("state_before"))
        in_plan = any(t.name == e["target"] and t.left for t in seq.plan.targets)
        return {**e, "note": f"{e['target']} is still in the plan: skip or delete it there if it should not be taken"
                if in_plan else ""}

    @app.post("/api/transients/paths/reopen")
    async def paths_reopen(body: dict, request: Request) -> dict:  # {"target", "who"?}: a closed follow-up open again
        who = str(body.get("who") or "").strip()[:60] or caller(request)
        e = await checked(lambda: paths.reopen(str(body.get("target") or ""), who), "no closed follow-up by that name")
        activity.record("action", f"Path follow-up {e['target']} reopened", who, target=e["target"])
        return e

    @app.post("/api/transients/paths")
    async def paths_request(body: dict) -> dict:  # {"object", "field"?, "ra_deg"?, "dec_deg"?, "night"?, "motion"?, "why"?}
        """Follow a moving object along its predicted path: the path from the processing computer, then its best slot
        tonight added to the end of the plan (nothing starts), then its frames checked along the path."""
        return await checked(lambda: paths.request(str(body.get("object") or ""), str(body.get("field") or ""),
                                                   body.get("ra_deg"), body.get("dec_deg"), str(body.get("night") or ""),
                                                   body.get("motion") or None, str(body.get("why") or ""),
                                                   str(body.get("after_utc") or "")))

    @app.post("/api/transients/paths/recheck")
    async def paths_recheck(body: dict) -> dict:  # {"target"}: its last night looked at again
        return await checked(lambda: paths.recheck(str(body.get("target") or "")), "no checked follow-up by that name")

    @app.post("/api/transients/paths/add")
    async def paths_add(body: dict) -> dict:  # {"target"}: a follow-up that waited for a night plan
        return await checked(lambda: paths.add_pending(str(body.get("target") or "")), "no follow-up waiting by that name")

    @app.get("/api/discoveries")
    async def discoveries_list() -> dict:
        return {"entries": discoveries.list(), "statuses": list(DISC_STATUSES)}

    @app.get("/api/discoveries/{eid}")
    async def discoveries_get(eid: str) -> dict:
        try:
            d, e = discoveries.get(eid)
        except KeyError:
            raise HTTPException(404, "no such entry") from None
        return {**e, "folder": d.name, "files": sorted(p.name for p in d.iterdir() if p.name != "entry.json")}

    @app.get("/api/discoveries/{eid}/file/{name}")
    async def discoveries_file(eid: str, name: str):
        try:
            d, _ = discoveries.get(eid)
        except KeyError:
            raise HTTPException(404, "no such entry") from None
        f = (d / name).resolve()
        if f.parent != d.resolve() or not f.is_file() or name == "entry.json.tmp":
            raise HTTPException(404, "no such file")
        return FileResponse(f, media_type="text/html" if f.suffix == ".html" else
                            ("application/json" if f.suffix == ".json" else "text/plain"))

    @app.post("/api/discoveries")
    async def discoveries_add(body: dict, request: Request) -> dict:
        """{name, ra, dec, target, status, why, jobs?: [job ids to file in]}: an entry by hand."""
        try:
            d, e, _ = discoveries.add(str(body.get("name") or "").strip()[:80], float(body["ra"]), float(body["dec"]),
                                      str(body.get("target") or "")[:80], str(body.get("status") or ""),
                                      str(body.get("why") or "")[:400], who=caller(request))
            for jid in body.get("jobs") or []:
                j = transientjobs.job(str(jid))
                if j:
                    e = discoveries.file_job(e["id"], j, "search" if j.get("kind") == "search" else "follow")
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from None
        activity.record("note", f"Discoveries: {e['name']} filed ({e['status']})", caller(request))
        return e

    @app.post("/api/discoveries/{eid}/status")
    async def discoveries_status(eid: str, body: dict, request: Request) -> dict:
        """{status, why}: e.g. "ruled out" (kept with its evidence) or "submitted to AAVSO" after your upload."""
        try:
            e = discoveries.set_status(eid, str(body.get("status") or ""), str(body.get("why") or ""), caller(request))
        except KeyError:
            raise HTTPException(404, "no such entry") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        activity.record("note", f"Discoveries: {e['name']} -> {e['status']}", caller(request), why=body.get("why"))
        return e

    def candidate_alarm(c: dict) -> None:
        if health is not None:
            what = ", ".join(c.get("kinds") or []) or "a change"
            health._alarm(f"Transient candidate in {c['target']}: {what} at RA {c['ra']:.5f} Dec {c['dec']:+.5f} "  # noqa: SLF001
                          f"({c.get('sigma')} sigma, {c.get('nights_seen')} night(s))"
                          + (f", and {c['also']} more in the same search" if c.get("also") else "") + ": see Science",
                          "warn")
    trsurvey.on_candidate = candidate_alarm
    from .sunreport import SunReports  # noqa: PLC0415
    sunreports = SunReports(cfg.data_dir, cfg.state_dir)   # AAVSO solar report drafts (the user confirms, never sent)
    # the Sun log on the rig: built after every Sun watch run, listed in 📰 Reports
    from . import sunlog as sunlog_mod  # noqa: PLC0415

    def sunlog_info() -> dict:
        out: dict = {"version": VERSION}
        try:
            out["rig"] = rig_label()   # defined further down in this function: there by the time a log is built
        except Exception:  # noqa: BLE001
            pass
        for k, f in (("solar", solar.status), ("sunwatch", sunwatch.status), ("focuser", focuser.status)):
            try:
                out[k] = f()
            except Exception:  # noqa: BLE001 - the page copes without it
                pass
        try:
            out["rotator_angle"] = (rotator.status() if rotator else {}).get("angle")
        except Exception:  # noqa: BLE001
            pass
        return out

    def sunlog_events(day: str) -> list[tuple[str, str]]:
        try:
            entries = journal.entries(limit=300)
        except Exception:  # noqa: BLE001
            entries = []
        out = [(e.get("utc", ""), e.get("text", "")) for e in entries
               if str(e.get("utc", "")).startswith(day) and "sun" in e.get("text", "").lower()]
        # every Go To, Park/Home and Centre run of the day, from the daily audit record (so a missed
        # meridian-flip Go To and its failed Centre show in the log)
        try:
            recs = activity.day(day, kinds=["mount", "sun"])["entries"]
        except Exception:  # noqa: BLE001
            recs = []
        for e in recs:
            text = str(e.get("text", ""))
            if e.get("kind") == "mount" and re.match(r"(goto|park|home)\b", text):
                out.append((e.get("utc", ""), f"mount: {text}"))
            elif e.get("kind") == "sun" and text.startswith("Centre "):
                out.append((e.get("utc", ""), text))
        return out
    sunlog = sunlog_mod.SunLog(cfg.data_dir, info=sunlog_info, events=sunlog_events,
                               aavso=lambda d: sunlog_mod.aavso_state(sunreports, d))

    def sunlog_report(day: str, p, summary: str, updated: bool, err: str) -> None:
        rel = str(p.relative_to(cfg.data_dir)) if p is not None and p.is_relative_to(cfg.data_dir) else None
        report_alerts.done("sun", day, rel, summary, updated, err)
    sunlog.on_report = sunlog_report

    def sunwatch_over(recordings: int) -> None:
        # every end of a Sun watch is told, with why, the recordings and whether it parked (a watch that
        # ends itself and parks must not go unnoticed)
        try:
            st = sunwatch.status()
            why = str(st.get("stopped_why") or st.get("step") or "") or "ended"
            level = "warn" if st.get("state") == "failed" or "behind the horizon" in why else "info"
            notifier.send("Sun watch over", f"{why}; {recordings} recording(s). "
                          + ("The mount was parked (Home first)." if "park:" in " ".join(
                              n.get("text", "") for n in (st.get("log") or [])[-3:]) else "The mount was left as it is."),
                          level, force=True)
        except Exception:  # noqa: BLE001 - the alert never stops the log below
            log.exception("Sun watch end alert")
        if recordings > 0:
            sunlog.start(datetime.now().strftime("%Y-%m-%d"), sdo=True)
    sunwatch.on_over = sunwatch_over

    def sunlog_catchup() -> None:
        """The session report is a default after every completed session, no
        exceptions. Every 30 min: a day with Sun recordings and no log gets one, once its session is over (an
        earlier day; or today once the Sun is down, nothing is recording and no Sun watch runs). Covers days run by
        hand and Sun windows that ended without their log."""
        while True:
            time.sleep(1800)
            try:
                if sunlog.job.state == "working" or not features.on("solar"):   # Solar off
                    continue
                today = datetime.now().strftime("%Y-%m-%d")
                days = sunlog.missing(today)
                if today in days:
                    busy = solar.status().get("recording", {}).get("state") == "recording" or \
                        sunwatch.status().get("state") in ("starting", "watching", "session")
                    try:
                        up = float(solar.bodies()["sun"]["alt_deg"]) > -2
                    except Exception:  # noqa: BLE001
                        up = True
                    if busy or up:
                        days.remove(today)
                if days:
                    log.info("Sun log catch-up: building %s (%d day(s) without a log)", days[0], len(days))
                    sunlog.start(days[0], sdo=True)
            except Exception as exc:  # noqa: BLE001
                log.warning("Sun log catch-up: %s", exc)
    threading.Thread(target=sunlog_catchup, name="sunlog-catchup", daemon=True).start()

    @app.get("/api/sunlog")
    async def sunlog_status() -> dict:
        return sunlog.status()

    @app.post("/api/sunlog")
    async def sunlog_build(body: dict) -> dict:  # {"day": "YYYY-MM-DD" (today), "sdo": true}
        def go() -> dict:
            try:
                return sunlog.start(str(body.get("day") or datetime.now().strftime("%Y-%m-%d")),
                                    bool(body.get("sdo", True)))
            except ValueError as exc:
                raise DeviceError(str(exc)) from exc
        return await _run(go)

    # the Moon log, like the Sun log
    from .moonlog import MoonLog  # noqa: PLC0415

    def moonlog_events(day: str) -> list[tuple[str, str]]:
        try:
            out = [(x.get("utc", ""), x.get("text", "")) for x in journal.entries(limit=300)
                   if str(x.get("utc", "")).startswith(day)]
        except Exception:  # noqa: BLE001
            out = []
        try:
            recs = activity.day(day, kinds=["mount", "sun", "camera", "note"])["entries"]
        except Exception:  # noqa: BLE001
            recs = []
        for x in recs:
            text = str(x.get("text", ""))
            if x.get("kind") == "mount" and re.match(r"(goto|park|home)\b", text):
                out.append((x.get("utc", ""), f"mount: {text}"))
            else:
                out.append((x.get("utc", ""), text))
        return out

    def moonlog_info() -> dict:
        out: dict = {"version": VERSION}
        try:
            out["rig"] = rig_label()
        except Exception:  # noqa: BLE001
            pass
        return out
    # the network drive's copies count too (days cleared from the stick after 14 days)
    moonlog = MoonLog(cfg.data_dir, events=moonlog_events, site=site_or_none, info=moonlog_info, nas=remote.copied)

    def moonlog_report(day: str, p, summary: str, updated: bool, err: str) -> None:   # the alert with a link
        rel = p.relative_to(cfg.data_dir).as_posix() if p is not None and p.is_relative_to(cfg.data_dir) else None
        report_alerts.done("moon", day, rel, summary, updated, err)
    moonlog.on_report = moonlog_report

    def moonlog_catchup() -> None:
        """Every 30 min (first after 3 min): each day with Moon captures and no log gets one once its session is over
        (today: nothing running and the last capture over an hour ago). Older days are filled in quietly; one alert
        names the newest."""
        time.sleep(180)
        while True:
            try:
                if features.on("lunar") and moonlog.job.state != "working":
                    today = datetime.now().strftime("%Y-%m-%d")
                    days = moonlog.missing(today)
                    if today in days:
                        try:
                            running = moonpic.job.state == "running"
                        except NameError:
                            running = True
                        last = moonlog.last_capture(today) or 0.0
                        if running or time.time() - last < 3600:
                            days.remove(today)
                    for i, day in enumerate(days):
                        had = moonlog.has_log(day)   # an out-of-date automatic log is rebuilt ("updated")
                        log.info("Moon log catch-up: %s %s", "rebuilding" if had else "building", day)
                        p = moonlog.run(day, alert=False)
                        if i == len(days) - 1 and p is not None:
                            more = f" (+{len(days) - 1} earlier day(s) filled in or brought up to date)" \
                                if len(days) > 1 else ""
                            moonlog_report(day, p, moonlog.last_summary + more, had, "")
            except Exception as exc:  # noqa: BLE001
                log.warning("Moon log catch-up: %s", exc)
            time.sleep(1800)
    threading.Thread(target=moonlog_catchup, name="moonlog-catchup", daemon=True).start()

    @app.get("/api/moonlog")
    async def moonlog_status() -> dict:
        return moonlog.status()

    @app.post("/api/moonlog")
    async def moonlog_build(body: dict) -> dict:  # {"day": "YYYY-MM-DD" (today)}
        def go() -> dict:
            try:
                return moonlog.start(str(body.get("day") or datetime.now().strftime("%Y-%m-%d")))
            except ValueError as exc:
                raise DeviceError(str(exc)) from exc
        return await _run(go)
    from .solarsharp import SolarSharpen  # noqa: PLC0415
    sharpen = SolarSharpen(cfg.data_dir, cfg.solar.telescope)   # sharpened Sun pictures, imaging only
    seq.on_centred = mosaics.centred   # a mosaic panel's overlap check from its centring solve

    TWILIGHT = {"nautical": -12.0, "astronomical": -18.0}

    def dark_window(now: datetime, twilight: str = "nautical") -> tuple[datetime, datetime]:
        """From now (or dusk, if it is still light) to dawn. nautical (default): the Sun below -12 deg (nautical dusk
        to nautical dawn: dark enough for deep-sky frames from here, and it still gives summer nights a window; -18
        often never comes). astronomical: astronomical dusk to astronomical dawn, the Sun below -18 deg."""
        if twilight not in TWILIGHT:
            raise ConfigError("twilight: nautical (Sun -12 deg) or astronomical (Sun -18 deg)")
        limit = TWILIGHT[twilight]
        lat, lon = site()
        def dark(t):
            sra, sdec = astro.sun_radec(t)
            return astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)[0] < limit
        t = now
        for _ in range(24 * 12):
            if dark(t):
                break
            t += timedelta(minutes=5)
        start = t
        while dark(t) and t - start < timedelta(hours=16):
            t += timedelta(minutes=5)
        return start, t

    seq.dawn_dusk = lambda tw="nautical": dark_window(datetime.now(timezone.utc), tw)

    @app.get("/api/mosaics")
    async def mosaics_status() -> dict:
        def go() -> dict:
            out = mosaics.status()
            out["camera"] = camera_field(rotator.status() if rotator else {})
            try:   # hours each mosaic is up tonight, to see the night before loading it
                up = mosaics.up_tonight(*dark_window(datetime.now(timezone.utc)))
            except Exception:  # noqa: BLE001 - no site yet: no hours
                up = {}
            for c in out["campaigns"]:
                c["up_tonight_h"] = up.get(c["id"])
            return out
        return await _run(go)

    def mosaic_body(body: dict) -> dict:
        d = dict(body)
        cf = camera_field(rotator.status() if rotator else {}) or {}
        d.setdefault("field_w_deg", cf.get("width_deg"))
        d.setdefault("field_h_deg", cf.get("height_deg"))
        if d.get("angle_deg") is None and cf.get("angle_deg") is not None:
            d["angle_deg"] = cf["angle_deg"]
        if d.get("field_w_deg") is None:
            raise ConfigError("the camera's field is not known yet: connect the camera and plate solve once")
        if d.get("ra_hours") is None and d.get("target"):
            hits = catalog.search(str(d["target"]), 1)
            if not hits:
                raise ConfigError(f"{d['target']}: not in the catalogue; give its position")
            o = hits[0]
            d["ra_hours"], d["dec_deg"] = o["ra"], o["dec"]
            if not d.get("rows") and o.get("size"):   # sized to the object (arcmin)
                d["size_w_deg"] = o["size"] / 60.0
                d["size_h_deg"] = (o.get("minor") or o["size"]) / 60.0
            d.setdefault("name", o["name"])
        return d

    def checked(fn, missing: str = "not found"):
        """Run ``fn`` as a request: bad input is a 400 (through _run), an unknown id a 404."""
        def go():
            try:
                return fn()
            except KeyError as exc:
                raise HTTPException(404, missing) from exc
            except (TypeError, ValueError) as exc:
                raise ConfigError(str(exc)) from exc
        return _run(go)

    @app.post("/api/mosaics/preview")
    async def mosaics_preview(body: dict) -> dict:
        return await checked(lambda: mosaics.preview(mosaic_body(body)))

    @app.post("/api/mosaics")
    async def mosaics_create(body: dict) -> dict:
        return await checked(lambda: mosaics.create(mosaic_body(body)))

    @app.post("/api/mosaics/{cid}/state")
    async def mosaics_state(cid: str, body: dict) -> dict:
        return await checked(lambda: mosaics.set_state(cid, str(body.get("state") or "")), "no such mosaic")

    @app.delete("/api/mosaics/{cid}")
    async def mosaics_delete(cid: str) -> dict:
        return await checked(lambda: (mosaics.delete(cid), {"ok": True})[1], "no such mosaic")

    @app.post("/api/mosaics/{cid}/move")
    async def mosaics_move(cid: str, body: dict) -> dict:
        """{"step": -1} up one place in the priority order, {"step": 1} down."""
        return await checked(lambda: mosaics.move(cid, int(body.get("step") or 0)), "no such mosaic")

    @app.post("/api/mosaics/tonight")
    async def mosaics_tonight_all(body: dict) -> dict:
        """Tonight's plan for every active mosaic, by priority; {"load": true} also loads it as the plan."""
        def go() -> dict:
            start, end = dark_window(datetime.now(timezone.utc))
            out = mosaics.tonight_all(start, end)
            if body.get("load") and out["plan"]["targets"]:
                if seq.state in ("running", "starting", "waiting"):
                    raise ConfigError("a plan is running: stop it before loading the mosaics'")
                out["loaded"] = seq.set_plan(out["plan"])
            return out
        return await checked(go)

    @app.post("/api/mosaics/{cid}/tonight")
    async def mosaics_tonight(cid: str, body: dict) -> dict:
        """Tonight's plan for a mosaic (now or dusk until dawn); {"load": true} also loads it as the plan."""
        def go() -> dict:
            start, end = dark_window(datetime.now(timezone.utc))
            out = mosaics.tonight(cid, start, end)
            if body.get("load") and out["plan"]["targets"]:
                if seq.state in ("running", "starting", "waiting"):
                    raise ConfigError("a plan is running: stop it before loading the mosaic's")
                out["loaded"] = seq.set_plan(out["plan"])
            return out
        return await checked(go, "no such mosaic")

    # ---------------------------------------------------------------- plan tonight
    def tonight_until(text: str, start: datetime) -> datetime | None:
        """``until``: "HH:MM" on the Pi's clock (the first such time after the night starts) or a UTC time."""
        text = (text or "").strip()
        if not text:
            return None
        m = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
        if m:
            from zoneinfo import ZoneInfo  # noqa: PLC0415
            try:
                tz = ZoneInfo(pi_timezone())
            except Exception:  # noqa: BLE001
                tz = timezone.utc
            hh, mm = int(m.group(1)), int(m.group(2))
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                raise ConfigError("until: HH:MM (24 h)")
            local = start.astimezone(tz)
            u = local.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if u <= local:
                u += timedelta(days=1)
            return u.astimezone(timezone.utc)
        try:
            u = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ConfigError("until: HH:MM (the Pi's clock) or YYYY-MM-DDTHH:MM:SSZ") from exc
        return u if u.tzinfo else u.replace(tzinfo=timezone.utc)

    def plan_tonight(until: str = "", start_at: str = "", twilight: str = "") -> dict:
        from .nightbuild import build  # noqa: PLC0415
        twilight = twilight or "nautical"   # nautical by default; astronomical only when chosen
        start, end = dark_window(datetime.now(timezone.utc), twilight)
        if end <= start:
            raise ConfigError(f"no {twilight} dark tonight: the Sun does not get "
                              f"{-TWILIGHT[twilight]:.0f} deg below the horizon (try nautical)")
        s = tonight_until(start_at, start - timedelta(hours=12))   # "from": HH:MM, the next one after midday-ish
        if s is not None:
            start = max(start, s)
        u = tonight_until(until, start)
        if u is not None:
            end = min(end, u)
        names = plan_wheel_names()
        if names:
            mosaics.backfill_filters(lambda c, p: panel_filters([c.panel_dir(p)] + [c.variant_dir(p, n) for n in names if n],
                                                                names))   # panels shot before per-filter stacks
        lat_lon = site_or_none()
        out = build(start, end, trsurvey.tonight,
                    lambda a, b: mosaics.tonight_all(a, b, moon_bright=(lambda t: moon_bright(t, lat_lon)) if lat_lon else None,
                                                     moon_slot=lambda c: moon_slot(c, names)),
                    nightplan._cloud_at(), nightplan.settings.cloud_limit_pct,  # noqa: SLF001
                    survey_filter=slot_named(names, r"uv\W*ir"))
        out["running"] = seq.state in ("running", "starting", "waiting")
        out.setdefault("window", {})["twilight"] = twilight
        out["prelims"] = night_prelims()
        for tg in (out.get("plan") or {}).get("targets") or []:   # an object flagged Both says so in the plan
            if objflags.get(tg.get("name", "")) == "Both" and tg.get("purpose") in ("", "Image", "Transient"):
                tg["purpose"] = "Both"
        return out

    # the advisor's night plan follows the same rules as a person planning by hand: the wheel's slots by
    # name, the Moon rule for mosaics, and what to do before a night plan starts
    MOON_BRIGHT_ILLUM = 0.25   # a quarter lit or more, and up: light-pollution-filter nebula panels go to the narrowband slot

    def plan_wheel_names() -> list[str]:
        try:
            st = wheel.status() or {}
        except Exception:  # noqa: BLE001
            return []
        return list(st.get("names") or []) if st.get("device") else []

    def slot_named(names: list[str], pattern: str) -> int | None:
        for i, n in enumerate(names):
            if re.search(pattern, str(n or ""), re.I):
                return i + 1
        return None

    def moon_bright(t: datetime, lat_lon: tuple[float, float]) -> bool:
        m = astro.moon(t)
        if m["illumination"] < MOON_BRIGHT_ILLUM:
            return False
        alt, _ = astro.altaz(astro.hour_angle(t, lat_lon[1], m["ra"]), m["dec"], lat_lon[0])
        return alt > 0

    def moon_slot(c: Any, names: list[str]) -> tuple[int, float, str] | None:
        """The Moon filter of a mosaic: its own (moon_filter; 0 = none), else the narrowband slot (a name starting
        "Ant") for a light-pollution-filter mosaic (a slot named like "L-Pro"): nebulae go narrowband on bright nights,
        300 s frames (the darks the rig has) unless the mosaic says otherwise.
        The label (the wheel's name for the slot) names the stack, e.g. "Orion Constellation <filter> R6C1"."""
        if c.moon_filter == 0:
            return None
        slot = int(c.moon_filter) if c.moon_filter else None
        if slot is None:
            lpro, antt = slot_named(names, r"l\W*pro"), slot_named(names, r"^ant")
            if not (lpro and antt and c.filter == lpro):
                return None
            slot = antt
        if slot == c.filter or not (1 <= slot <= len(names)) or not str(names[slot - 1] or "").strip():
            return None   # no name for the stack: never risk mixing filters in one folder
        exp = float(c.moon_exposure_s or (c.exposure_s if c.moon_filter else max(c.exposure_s, 300.0)))
        from .camera import safe_name  # noqa: PLC0415
        return slot, exp, safe_name(str(names[slot - 1]).strip())

    def panel_filters(rels: list[str], names: list[str]) -> dict:
        """{slot: seconds} from a panel's frames' own FILTER and EXPTIME, in its own stack and its other-filter
        stacks (panels shot before each filter had its own stack)."""
        out: dict[str, float] = {}
        from . import fits as _fits  # noqa: PLC0415
        low = [str(n or "").strip().lower() for n in names]
        files = [f for rel in dict.fromkeys(rels) if (cam.data_dir / rel).is_dir() for f in (cam.data_dir / rel).rglob("*.fit*")]
        for f in files:
            try:
                h = _fits.header(f)
            except Exception:  # noqa: BLE001
                continue
            name = str(h.get("FILTER") or "").strip().lower()
            if name in low:
                k = str(low.index(name) + 1)
                out[k] = out.get(k, 0.0) + float(h.get("EXPTIME") or h.get("EXPOSURE") or 0)
        return out

    def night_prelims() -> list[str]:
        """Before a night plan starts: what to check and do, in order."""
        steps = []
        try:
            recs = solar.recordings()
        except Exception:  # noqa: BLE001
            recs = []
        sun_day = bool(recs) and recs[0].get("utc", "")[:10] == datetime.now(timezone.utc).strftime("%Y-%m-%d")
        try:
            sun_day = sun_day or bool(solar.active())
        except Exception:  # noqa: BLE001
            pass
        if sun_day:
            steps.append("A Sun day today: ask the user to confirm the solar filter is OFF the scope (a blank night "
                         "frame means the filter first).")
        pos = None
        try:
            if focuser.find() is not None:
                pos = (focuser.status() or {}).get("position")
        except Exception:  # noqa: BLE001
            pos = None
        star = next((int(h["position"]) for h in reversed(af.history) if isinstance(h.get("position"), (int, float))), None)
        if isinstance(pos, (int, float)) and star is not None and abs(int(pos) - star) > 300:
            moves = -(-abs(int(pos) - star) // 1000)
            steps.append(f"Focuser at {int(pos)}, last star focus {star}: move back in steps of at most 1000 "
                         f"({moves} move{'s' if moves > 1 else ''}; longer moves fail), then a star autofocus once on stars.")
        steps.append("Run the start checks for a night (tools/start_checks.py <rig> night --fix: wheel, focus, "
                     "devices) and look at live video.")
        steps.append("Cooler on at the usual set point about 45 minutes before dark.")
        steps.append("Then unpark and start the plan, only on the user's words that the roof is open.")
        return steps

    @app.get("/api/plan/tonight")
    async def plan_tonight_get(until: str = "", start: str = "", twilight: str = "") -> dict:
        """Tonight's plan, worked out (not loaded): the weather, the transient survey's block placed first, in the
        middle or last by the forecast, the mosaics around it."""
        return await checked(lambda: plan_tonight(until, start, twilight))

    @app.post("/api/plan/tonight/load")
    async def plan_tonight_load(body: dict) -> dict:
        """Work tonight's plan out and load it as the plan. It does not start: that needs the user's words."""
        def go() -> dict:
            out = plan_tonight(str(body.get("until") or ""), str(body.get("start") or ""), str(body.get("twilight") or ""))
            if not out["plan"]["targets"]:
                raise ConfigError(out["note"] or "nothing to image tonight")
            if out["running"]:
                raise ConfigError("a plan is running: stop it before loading tonight's")
            out["loaded"] = seq.set_plan(out["plan"])
            return out
        return await checked(go)

    @app.get("/api/processing")
    async def processing_status() -> dict:
        return processing.status()

    @app.get("/api/processing/companion.tar.gz")
    async def processing_companion() -> Response:
        """AstroCave Processing for a PixInsight computer: the companion of this rig's own release, packed for
        download (so the page can say how to install it)."""
        src = companion_dir()
        if src is None:
            raise HTTPException(404, "AstroCave Processing is not on this rig (it comes with each release)")
        data = await _run(lambda: pack_companion(src, VERSION))
        return Response(data, media_type="application/gzip", headers={
            "Content-Disposition": f'attachment; filename="astrocave-processing-{VERSION}.tar.gz"'})

    @app.post("/api/processing/settings")
    async def processing_settings(body: dict) -> dict:
        return await checked(lambda: processing.update_settings(body))

    @app.post("/api/processing/jobs")
    async def processing_create(body: dict) -> dict:
        """{target, preset?, ra_hours?, dec_deg?, panels?, since_utc?, exclude?}: a job for the processing computer (by hand)."""
        def go() -> dict:
            ra, dec = body.get("ra_hours"), body.get("dec_deg")
            name = str(body.get("target") or "").strip()
            if (ra is None or dec is None) and name:
                # no guessing from a name when the files say it: the target's own lights carry
                # RA/DEC (degrees) and OBJECT in their headers. First the newest light in a folder of that name.
                from . import fits as _hdr  # noqa: PLC0415
                base = cfg.data_dir / "Autorun" / "Light"
                try:
                    dirs = [d for d in list(base.glob("*")) + list(base.glob("*/*"))
                            if d.is_dir() and d.name.strip().lower() == name.lower()]
                    lights = sorted((f for d in dirs for f in d.glob("*.fit*")), key=lambda f: f.stat().st_mtime)
                    if lights:
                        h = _hdr.header(lights[-1])
                        if isinstance(h.get("RA"), (int, float)) and isinstance(h.get("DEC"), (int, float)):
                            ra, dec = float(h["RA"]) / 15.0, float(h["DEC"])
                except OSError as exc:
                    log.info("processing: no position from the frames of %s: %s", name, exc)
            if (ra is None or dec is None) and name:
                # a name such as "NGC 281 Pacman" is not in the catalogue, so a job queued from the Gallery could
                # have no position for the plate solve. The rig knows its
                # own targets: the plan, then the mosaic campaigns, then the catalogue designation at the start
                # of the name ("NGC 281" of "NGC 281 Pacman").
                for t in (seq.status().get("plan") or {}).get("targets") or []:
                    if str(t.get("name") or "").strip().lower() == name.lower() and t.get("ra_hours") is not None:
                        ra, dec = t["ra_hours"], t["dec_deg"]
                        break
                if ra is None:
                    for c in mosaics.status()["campaigns"]:
                        if str(c.get("name") or "").strip().lower() == name.lower() and c.get("ra_hours") is not None:
                            ra, dec = c["ra_hours"], c["dec_deg"]
                            break
                if ra is None:
                    m = re.match(r"\s*((?:NGC|IC|M|Sh2-|SH2-|C|Abell|B|LBN|LDN|vdB)\s*-?\s*\d+[A-Za-z]?)\b", name, re.I)
                    hits = catalog.search(m.group(1), 1) if m else []
                    if hits:
                        ra, dec = hits[0]["ra"], hits[0]["dec"]
            obj = catalog.nearest(float(ra), float(dec), 0.5) if ra is not None and dec is not None else None
            if obj is None and body.get("target"):
                hits = catalog.search(str(body["target"]), 1)
                obj = hits[0] if hits else None
                if obj and ra is None:
                    ra, dec = obj["ra"], obj["dec"]   # the catalogue keeps RA in hours
            panels, dirs = body.get("panels") or None, body.get("panel_dirs") or None
            if panels and not dirs:
                # a mosaic queued by hand (enough hours but one panel short) would find no
                # lights: its panels' folders come from their campaign, as when a campaign finishes
                for c in mosaics.status()["campaigns"]:
                    if list(c.get("panel_names") or []) == list(panels):
                        dirs = c.get("panel_dirs")
                        if ra is None:
                            ra, dec = c.get("ra_hours"), c.get("dec_deg")
                        break
            return processing.create(str(body.get("target") or ""), preset=body.get("preset") or None, ra_hours=ra,
                                     dec_deg=dec, obj_type=(obj or {}).get("type"), panels=panels,
                                     since_utc=str(body.get("since_utc") or ""), until_utc=str(body.get("until_utc") or ""),
                                     exclude=body.get("exclude") or None, panel_dirs=dirs)
        return await checked(go)

    @app.post("/api/processing/transient_stacks")
    async def processing_transient_stacks(body: dict) -> dict:
        """{since_utc, until_utc?, label?, targets?, exposure_s?, min_frames?}: transient stacks as an AstroCave
        job: a transient-only stack for each survey target (all enabled ones unless named), each a
        "transients" job for the processing computer; the pictures go to the Gallery event "Transient stacks".
        A target with too few frames in the window fails on the computer with the count, not here."""
        def go() -> dict:
            since, until = str(body.get("since_utc") or "").strip(), str(body.get("until_utc") or "").strip()
            if not since:
                raise ConfigError("since_utc: the start of the window")
            try:
                t0 = datetime.fromisoformat(since.replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(until.replace("Z", "+00:00")) if until else None
            except ValueError as exc:
                raise ConfigError(f"since_utc / until_utc: ISO times ({exc})") from exc
            if t1 is not None and t1 <= t0:
                raise ConfigError("until_utc must be after since_utc")
            local = lambda t: t.astimezone()   # noqa: E731 - the label is the user's dates
            end = local(t1) if t1 is not None else datetime.now().astimezone()
            label = str(body.get("label") or "").strip()[:40] or (
                f"{local(t0).day}-{end.day} {end.strftime('%b')}" if local(t0).month == end.month
                else f"{local(t0).day} {local(t0).strftime('%b')}-{end.day} {end.strftime('%b')}")
            names = [str(n).strip().lower() for n in body.get("targets") or [] if str(n).strip()]
            picked = [t for t in list(trsurvey.targets)
                      if (t.name.strip().lower() in names if names else t.enabled)]
            if names and len(picked) < len(set(names)):
                known = {t.name.strip().lower() for t in trsurvey.targets}
                raise ConfigError(f"not survey targets: {', '.join(n for n in names if n not in known)}")
            if not picked:
                raise ConfigError("no survey targets to stack")
            params = {"label": label, "event": "Transient stacks",
                      "exposure_s": float(body.get("exposure_s") or 60), "min_frames": int(body.get("min_frames") or 10)}
            jobs = [processing.create(t.name, preset="transients", ra_hours=t.ra_hours, dec_deg=t.dec_deg,
                                      since_utc=since, until_utc=until, reason="transient stacks", params=params)
                    for t in picked]
            return {"label": label, "jobs": jobs}
        return await checked(go)

    @app.post("/api/processing/jobs/{jid}/cancel")
    async def processing_cancel(jid: str) -> dict:
        return await checked(lambda: processing.cancel(jid), "no such job")

    @app.post("/api/processing/claim")
    async def processing_claim(body: dict, request: Request) -> dict:
        """A processing computer: the next job it takes, or {"job": null}. (Without a computer's key: the older
        service, which takes any job.)"""
        comp = getattr(request.state, "computer", None)
        if comp is None:
            return {"job": processing.claim(str(body.get("worker") or "mac"), transients_ok=False)}
        if not comp.enabled:
            return {"job": None, "note": "this computer is switched off on the rig's page"}
        if "can" in body:
            comp.can = [k for k in (body.get("can") or []) if k in processing_mod.STACK_KINDS]
        presets = comp.presets
        if isinstance(body.get("only"), list):   # a computer without PixInsight asks for stacks only
            presets = [p for p in presets if p in body["only"]]
        # "transients" jobs only to a companion that knows them (0.1.25 on)
        try:
            new_enough = tuple(int(x) for x in str(comp.companion or "0").split(".")[:3]) >= (0, 1, 25)
        except ValueError:
            new_enough = False
        job = processing.claim(comp.name, presets, comp.can, transients_ok=new_enough)
        if job is not None:
            job["settings"] = comp.settings()
        return {"job": job}

    # processing computers: pairing, status, settings
    # the processing advisor: the processing computer's report (proposals for
    # deeper pictures, findings, the newest pictures with their paths) and the user's approvals (procadvisor.py)
    @app.get("/api/advisor")
    async def advisor_status() -> dict:
        return procadv.status()

    @app.post("/api/advisor/report")
    async def advisor_report(body: dict, request: Request) -> dict:
        comp = getattr(request.state, "computer", None)
        if comp is None:
            raise HTTPException(401, "a processing computer's key is needed")
        return await checked(lambda: procadv.receive(comp.name, body))

    @app.post("/api/advisor/approve")
    async def advisor_approve(body: dict, request: Request) -> dict:
        """{kind: run_proposal|retry_save, ref, note?}: the user's yes (the assistant's card or the page)."""
        who = "assistant card (approved by you)" if computer_key(request.headers, request.query_params) == assistant_key \
            else caller(request)
        r = await checked(lambda: procadv.approve(str(body.get("kind") or ""), str(body.get("ref") or ""), who,
                                                  str(body.get("note") or "")))
        activity.record("processing", f"approved: {r['what']}", who, request=r["id"])
        return r

    @app.post("/api/advisor/requests/{rid}/cancel")
    async def advisor_cancel(rid: str) -> dict:
        return await checked(lambda: procadv.cancel(rid), "no such request")

    @app.post("/api/advisor/requests/{rid}/take")
    async def advisor_take(rid: str, request: Request) -> dict:
        comp = getattr(request.state, "computer", None)
        if comp is None:
            raise HTTPException(401, "a processing computer's key is needed")
        return await checked(lambda: procadv.take(comp.name, rid), "no such request")

    @app.post("/api/advisor/requests/{rid}/done")
    async def advisor_done(rid: str, body: dict, request: Request) -> dict:
        comp = getattr(request.state, "computer", None)
        if comp is None:
            raise HTTPException(401, "a processing computer's key is needed")
        r = await checked(lambda: procadv.done(rid, bool(body.get("ok")), body.get("result") or {}), "no such request")
        activity.record("processing", f"{'done' if r['state'] == 'done' else 'failed'}: {r['what']}",
                        f"processing computer ({comp.name})", request=rid)
        return r

    @app.get("/api/processing/computers")
    async def computers_status() -> dict:
        return computers.status()

    @app.post("/api/processing/computers/pairing")
    async def computers_pairing(body: dict) -> dict:
        """{"stop": true} ends an open code; otherwise a new six-digit code for ten minutes."""
        if body.get("stop"):
            computers.stop_pairing()
            return computers.status()
        return computers.start_pairing()

    @app.post("/api/processing/computers/{cid}")
    async def computers_update(cid: str, body: dict) -> dict:
        return await checked(lambda: computers.update(cid, body), "no such processing computer")

    @app.delete("/api/processing/computers/{cid}")
    async def computers_remove(cid: str) -> dict:
        return await checked(lambda: (computers.remove(cid), {"ok": True})[1], "no such processing computer")

    @app.post("/api/processing/pair")
    async def computers_pair(body: dict) -> dict:
        """The companion's first call (no password: the code from the page is the proof)."""
        return await checked(lambda: computers.pair(str(body.get("code") or ""), body))

    @app.post("/api/processing/heartbeat")
    async def computers_heartbeat(body: dict, request: Request) -> dict:
        comp = getattr(request.state, "computer", None)
        if comp is None:
            raise HTTPException(401, "a processing computer's key is needed")
        return computers.heartbeat(comp, body)

    @app.post("/api/processing/jobs/{jid}/progress")
    async def processing_progress(jid: str, body: dict) -> dict:
        return await checked(lambda: processing.progress(jid, str(body.get("step") or ""), body.get("progress"),
                                                         str(body.get("line") or ""), str(body.get("token") or "")), "no such job")

    @app.post("/api/processing/jobs/{jid}/file")
    async def processing_result_file(jid: str, request: Request, name: str = "", token: str = "") -> dict:
        """A stack job's result file, written next to the recording under the name the rig itself would
        have used (only <stem>_stack.tif / _sharp.tif / _sharp.png / _halpha*.tif|png), atomically."""
        async def refuse(code: int, why: str):
            # read what is being sent before saying no, or the computer only sees "Broken pipe"
            async for _ in request.stream():
                pass
            raise HTTPException(code, why)
        try:
            dest = processing.result_path(jid, name, token, cfg.data_dir)
        except ConfigError as exc:
            await refuse(400, f"the rig refused {name}: {exc}")
        except KeyError:
            await refuse(404, "no such job")
        body = await request.body()
        if not body or len(body) > 400_000_000:
            raise HTTPException(400, "an empty or too large file")

        def write() -> int:
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(body)
            os.replace(tmp, dest)
            return len(body)
        n = await _run(write)
        activity.record("file", f"{dest.name} from the processing computer", "processing computer",
                        file=str(dest.relative_to(cfg.data_dir)), bytes=n, job=jid)
        return {"ok": True, "file": str(dest.relative_to(cfg.data_dir)), "bytes": n}

    @app.post("/api/processing/jobs/{jid}/finish")
    async def processing_finish(jid: str, body: dict) -> dict:
        return await checked(lambda: processing.finish(jid, str(body.get("result") or ""), str(body.get("error") or ""),
                                                       str(body.get("token") or "")), "no such job")
    @app.get("/api/transients")
    async def transients_status() -> dict:
        return transientjobs.status()

    # what each object is for (Image / Transient / Both); a plan row without a purpose takes it
    @app.get("/api/objects/flags")
    async def objflags_status() -> dict:
        return objflags.status()

    @app.post("/api/objects/flags")
    async def objflags_set(body: dict) -> dict:
        """{name, flag: Image|Transient|Both|""} ("" clears it)."""
        return await checked(lambda: objflags.set(str(body.get("name") or ""), str(body.get("flag") or "")))

    @app.get("/api/transients/survey")
    async def trsurvey_status() -> dict:
        return trsurvey.status()

    @app.post("/api/transients/survey/targets")
    async def trsurvey_put(body: dict) -> dict:
        """{name, ra_hours?, dec_deg?, every_days?, frames?, exposure_s?, enabled?}: a new name without a position is
        looked up in the catalogue."""
        def go() -> dict:
            d = dict(body)
            known = {x["name"] for x in trsurvey.status()["targets"]}
            if d.get("ra_hours") in (None, "") and str(d.get("name") or "").strip() not in known:
                hits = catalog.search(str(d.get("name") or ""), 1)
                if not hits:
                    raise ConfigError(f"{d.get('name')}: not in the catalogue; give its position")
                d["ra_hours"], d["dec_deg"] = hits[0]["ra"], hits[0]["dec"]
            return trsurvey.put(d)
        return await checked(go)

    @app.delete("/api/transients/survey/targets/{name}")
    async def trsurvey_remove(name: str) -> dict:
        return await checked(lambda: (trsurvey.remove(name), {"ok": True})[1], "no such survey target")

    @app.post("/api/transients/survey/settings")
    async def trsurvey_settings(body: dict) -> dict:
        return await checked(lambda: trsurvey.update_settings(body))

    def candidate_worth(cid: str) -> tuple[dict, tuple[datetime, datetime]]:
        """Is this candidate worth a night (the verdict) and tonight's dark window."""
        from dataclasses import asdict as _asdict   # noqa: PLC0415

        from . import trsurvey as _trs   # noqa: PLC0415
        from . import worth   # noqa: PLC0415
        c = next((x for x in trsurvey.candidates if x.get("id") == cid), None)
        if c is None:
            raise ConfigError("no such candidate")
        now = datetime.now(timezone.utc)
        st = site_or_none()
        win = dark_window(now) if st else (now, now)
        low = trsurvey.settings.min_alt_deg

        def floor(az: float) -> float:
            h = horizon.alt(az) if horizon.alt else None
            return low if h is None else max(low, h + _trs.HORIZON_MARGIN_DEG)
        jobs = [_asdict(j) for j in transientjobs.jobs]
        return worth.assess(c, now, win, st, floor, worth.rig_limit(transientjobs.reports, jobs)), win

    @app.get("/api/transients/survey/candidate/{cid}/worth")
    async def trsurvey_worth(cid: str) -> dict:
        """The TESS follow-up, step 2: is this candidate worth a night? How bright it is likely to be
        now, how faint this rig reaches (from its own measurements), whether it is up tonight, and the Moon."""
        return await _run(lambda: candidate_worth(cid)[0])

    @app.post("/api/transients/survey/candidate")
    async def trsurvey_candidate(body: dict) -> dict:  # {"id", "action": dismiss | keep | reshoot, "worth": bool}
        """reshoot with "worth": framed on the candidate with "Worth a night?"'s frames, worked out again here (the
        TESS follow-up, step 3). Every re-shoot arms a Verify that queues itself once the frames are in."""
        def go() -> dict:
            cid, action = str(body.get("id", "")), str(body.get("action", ""))
            w, end = None, ""
            if action == "reshoot" and body.get("worth"):
                w, win = candidate_worth(cid)
                end = win[1].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            c = trsurvey.candidate(cid, action, worth=w, end_utc=end)
            if c.get("plan_target"):
                seq.append_target(c["plan_target"])   # added to the end of the plan (running or not): nothing starts
                c["added_to_plan"] = True
            return c
        return await _run(go)

    @app.get("/api/transients/survey/night")
    async def trsurvey_night(hours: float = 18.0) -> dict:
        """The morning report: what the survey looked at in the last ``hours``, its searches, the candidates."""
        return await _run(lambda: trsurvey.night(time.time() - max(1.0, min(hours, 168.0)) * 3600,
                                                 transientjobs.status().get("jobs", [])))

    from .spectra import SpectraService  # noqa: PLC0415
    spectra = SpectraService(cfg.data_dir, cfg.state_dir)   # slit-less grating spectra
    spectra.on_report = lambda day, rel, summary, err: report_alerts.done("spectrum", day, rel, summary, False, err)
    seq.on_spectrum_done = spectra.after_target   # a plan's spectrum target stacked when it is done (spectrakit)

    @app.get("/api/spectra")
    async def spectra_status() -> dict:
        return await _run(spectra.status)

    @app.get("/api/spectra/scan")
    async def spectra_scan(all: bool = False) -> dict:  # noqa: A002 - the query's name
        """Targets with frames shot through a grating (all=1: every filter), grouped by their settings."""
        return {"targets": await _run(lambda: spectra.scan(all))}

    @app.post("/api/spectra/stack")
    async def spectra_stack(body: dict) -> dict:  # {"folder", "group", "calibration"?}
        if data_busy():
            raise HTTPException(409, "not now: a plan, an exposure or a recording is running")
        return await _run(lambda: spectra.start(str(body.get("folder", "")), str(body.get("group", "")),
                                                str(body.get("calibration") or "")))

    @app.get("/api/spectra/result/{rid}")
    async def spectra_result(rid: str) -> dict:
        return await _run(lambda: spectra.result(rid))

    @app.post("/api/spectra/calibrate")
    async def spectra_calibrate(body: dict) -> dict:  # {"result", "rows": [{name, distance, wavelength, role}], "model", "name"}
        return await _run(lambda: spectra.calibrate(str(body.get("result", "")), body.get("rows") or [],
                                                    str(body.get("model") or "origin"), str(body.get("name") or "")))

    @app.post("/api/spectra/apply")
    async def spectra_apply(body: dict) -> dict:  # {"result", "calibration"}
        return await _run(lambda: spectra.apply(str(body.get("result", "")), str(body.get("calibration", ""))))

    @app.get("/api/sunreport")
    async def sunreport_status() -> dict:
        return await _run(sunreports.status)

    @app.post("/api/sunreport/make")
    async def sunreport_make(body: dict) -> dict:  # {"ser": "Sun/2026-11-06/sun_...ser"}
        return await _run(lambda: sunreports.start(str(body.get("ser", ""))))

    @app.post("/api/sunreport/eyepiece")
    async def sunreport_eyepiece(body: dict) -> dict:  # {"time_utc": "2026-11-09 14:05:00"} (default: now)
        """A count made at the eyepiece, with no recording (AAVSO's way)."""
        return await _run(lambda: sunreports.start_eyepiece(str(body.get("time_utc") or "")))

    @app.get("/api/sunreport/draft")
    async def sunreport_draft(stem: str) -> dict:
        return await _run(lambda: sunreports.draft(stem))

    @app.get("/api/sunreport/image")
    async def sunreport_image(stem: str) -> FileResponse:
        p = await _run(lambda: sunreports.image(stem))
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/sunreport/save")
    async def sunreport_save(body: dict) -> dict:  # {"stem", "groups": [...], "seeing", "time_utc", "confirmed"}
        return await _run(lambda: sunreports.save(str(body.get("stem", "")), body))

    @app.get("/api/sunreport/csv")
    async def sunreport_csv(stems: str = "") -> Response:
        """Confirmed drafts in AAVSO's solar (SFF) CSV, to upload by hand; AstroCave never submits."""
        text = await _run(lambda: sunreports.csv([s for s in stems.split(",") if s] or None))
        return Response(text, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="aavso-solar-{time.strftime("%Y%m%d")}.csv"'})

    @app.post("/api/transients/survey/tonight")
    async def trsurvey_tonight(body: dict) -> dict:
        """Tonight's survey plan (now or dusk until dawn); {"load": true} also loads it as the plan (it does not start)."""
        def go() -> dict:
            start, end = dark_window(datetime.now(timezone.utc))
            out = trsurvey.tonight(start, end)
            if body.get("load") and out["plan"]["targets"]:
                if seq.state in ("running", "starting", "waiting"):
                    raise ConfigError("a plan is running: stop it before loading the survey's")
                out["loaded"] = seq.set_plan(out["plan"])
            return out
        return await checked(go)

    @app.get("/api/transients/jobs")   # reading the jobs (not only the POST) lives here too
    async def transients_jobs() -> dict:
        return transientjobs.status()

    @app.post("/api/transients/jobs")
    async def transients_create(body: dict) -> dict:
        """{kind: follow | search | tess | archive | verify, frames_target, object, ra_deg?, dec_deg?, expect_mag?,
        sectors? (tess), since? (verify: the event's date)}"""
        return await checked(lambda: transientjobs.create(str(body.get("kind") or "follow"), str(body.get("frames_target") or ""),
                                                          str(body.get("object") or ""), body.get("ra_deg"), body.get("dec_deg"),
                                                          body.get("expect_mag"), body.get("sectors"), body.get("since")))

    @app.post("/api/transients/jobs/{jid}/cancel")
    async def transients_cancel(jid: str) -> dict:
        return await checked(lambda: transientjobs.cancel(jid), "no such job")

    @app.get("/api/transients/jobs/{jid}/advice")
    async def transients_advice(jid: str) -> dict:
        """Can the AI harness do the same thing? A search's advisor notes and a short line per
        find (what the assistant reads to explain a search; the whole result is too long for it)."""
        p = transientjobs.report_path(jid, "result.json")
        if p is None:
            raise HTTPException(404, "no such search")
        try:
            r = json.loads(Path(p).read_text())
        except (OSError, ValueError):
            raise HTTPException(404, "no such search") from None
        finds = []
        for i, s in enumerate(r.get("sources") or []):
            if s.get("rank", 9) > 3:
                continue
            finds.append({"name": f"S{i + 1}", "nights": s.get("nights"), "rank": s.get("rank"),
                          "known": [k.get("name") for k in s.get("known") or []][:2], "moving": s.get("moving"),
                          "gaia_G": (s.get("gaia") or {}).get("G"), "flags": (s.get("flags") or [])[:3],
                          "single_frames": (s.get("frames_check") or {}).get("verdict"), "sorter": s.get("real_score"),
                          "max_sigma": s.get("max_sigma")})
        nights = {n: {k: v.get(k) for k in ("frames", "searched", "why", "poor") if v.get(k) not in (None, "")}
                  | ({"limit_G": (v.get("limit") or {}).get("limit_mag")} if (v.get("limit") or {}).get("limit_mag") else {})
                  for n, v in (r.get("nights") or {}).items()}
        return {"target": r.get("target"), "reference": r.get("reference"), "detector": r.get("detector"),
                "summary": r.get("summary"), "advisor": r.get("advisor"), "nights": nights, "finds": finds[:20]}

    @app.get("/api/transients/jobs/{jid}/{name}")
    async def transients_file(jid: str, name: str):
        p = transientjobs.report_path(jid, name)
        if p is None:
            raise HTTPException(404, "no such report")
        kind = {"report.html": "text/html", "result.json": "application/json", "aavso.txt": "text/plain",
                "blink.html": "text/html"}[name]
        return FileResponse(p, media_type=kind, headers={"Cache-Control": "no-store"})

    # a save for the finds a person marks, for future follow-up: the blink page's
    # saved points, per object (every job of that object shares them), kept on the rig
    followup_file = cfg.state_dir / "followup.json"
    followup_lock = threading.Lock()

    def _followup_all() -> dict:
        try:
            d = json.loads(followup_file.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    # nights hidden per object (thin nights: hide, don't delete), kept on the
    # rig; the job claim hands them to the processing computer, which leaves them out of the search and the blink
    hidden_file = cfg.state_dir / "hidden-nights.json"

    def _hidden_all() -> dict:
        try:
            d = json.loads(hidden_file.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    @app.get("/api/transients/check")
    async def transients_point_check(ra: float, dec: float, jd: float | None = None) -> dict:
        """What is already known at a point marked on a blink page (pointcheck.py): VSX, SkyBoT at that
        night's time, Gaia. Only the position and time leave the rig."""
        from . import pointcheck
        pointcheck.CACHE_DIR = cfg.state_dir / "catalogues"   # the rig's own copies, a square degree at a time
        if not (0 <= ra < 360 and -90 <= dec <= 90):
            raise HTTPException(400, "RA 0-360, Dec -90-90 degrees")
        return await asyncio.to_thread(pointcheck.check, ra, dec, jd)

    @app.get("/api/transients/hidden")
    async def transients_hidden(target: str = "") -> dict:
        d = _hidden_all()
        return {"target": target, "nights": sorted(d.get(target, []))} if target else {"hidden": d}

    @app.post("/api/transients/hidden")
    async def transients_hide(body: dict) -> dict:   # {"target", "night": "YYYY-MM-DD", "hidden": bool}
        target, night = str(body.get("target") or "").strip()[:80], str(body.get("night") or "").strip()
        if not target or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", night):
            raise HTTPException(422, "needs a target and a night (YYYY-MM-DD)")
        with followup_lock:
            d = _hidden_all()
            have = set(d.get(target, []))
            have.add(night) if body.get("hidden", True) else have.discard(night)
            if have:
                d[target] = sorted(have)
            else:
                d.pop(target, None)
            tmp = hidden_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1) + "\n")
            os.replace(tmp, hidden_file)
        return {"target": target, "nights": sorted(have)}

    # a reference night other than the default one: one night per object, kept on
    # the rig; the job claim hands it over and the search compares every night with it
    reference_file = cfg.state_dir / "reference-nights.json"

    def _reference_all() -> dict:
        try:
            d = json.loads(reference_file.read_text())
            return {k: v for k, v in d.items() if isinstance(v, str)} if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    @app.get("/api/transients/reference")
    async def transients_reference(target: str = "") -> dict:
        d = _reference_all()
        return {"target": target, "night": d.get(target, "")} if target else {"reference": d}

    @app.post("/api/transients/reference")
    async def transients_set_reference(body: dict) -> dict:   # {"target", "night": "YYYY-MM-DD" or "" (the search picks)}
        target, night = str(body.get("target") or "").strip()[:80], str(body.get("night") or "").strip()
        if not target or (night and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", night)):
            raise HTTPException(422, "needs a target and a night (YYYY-MM-DD), or no night for the search's own choice")
        with followup_lock:
            d = _reference_all()
            if night:
                d[target] = night
            else:
                d.pop(target, None)
            tmp = reference_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1) + "\n")
            os.replace(tmp, reference_file)
        return {"target": target, "night": night}

    # finds dismissed so they do not come up in the search again: points per object,
    # kept on the rig; the job claim hands them over and the search sets a source there aside as "dismissed"
    dismissed_file = cfg.state_dir / "dismissed-finds.json"

    def _dismissed_all() -> dict:
        try:
            d = json.loads(dismissed_file.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    @app.get("/api/transients/dismissed")
    async def transients_dismissed(target: str = "") -> dict:
        d = _dismissed_all()
        return {"target": target, "points": d.get(target, [])} if target else {"dismissed": d}

    @app.post("/api/transients/dismissed")
    async def transients_dismiss(body: dict) -> dict:   # {"target", "points": [{ra, dec, note, utc}]}: the whole list
        target, pts = str(body.get("target") or "").strip()[:80], body.get("points")
        if not target or not isinstance(pts, list) or len(pts) > 1000:
            raise HTTPException(422, "needs a target and a list of points (1000 at most)")
        keep = []
        for q in pts:
            try:
                ra, dec = float(q["ra"]), float(q["dec"])
                if 0 <= ra < 360 and -90 <= dec <= 90:
                    keep.append({"ra": ra, "dec": dec, **{k: str(q.get(k) or "")[:200] for k in ("note", "utc")}})
            except (KeyError, TypeError, ValueError):
                continue
        with followup_lock:
            d = _dismissed_all()
            if keep:
                d[target] = keep
            else:
                d.pop(target, None)
            tmp = dismissed_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1) + "\n")
            os.replace(tmp, dismissed_file)
        return {"target": target, "points": keep}

    @app.get("/api/transients/followup")
    async def transients_followup(target: str = "") -> dict:
        d = _followup_all()
        if target:
            return {"target": target, "points": d.get(target, [])}
        return {"targets": {k: len(v) for k, v in d.items()}, "points": d}

    @app.post("/api/transients/followup/measure")
    async def transients_followup_measure(body: dict) -> dict:
        """"Measure here": a saved point's light on every night of its target, as a Follow job."""
        try:
            target = str(body.get("target") or "").strip()[:80]
            ra, dec = float(body["ra"]), float(body["dec"])
            label = str(body.get("label") or "point")[:12]
        except (KeyError, TypeError, ValueError):
            raise HTTPException(422, "needs target, ra and dec") from None
        from .discoveries import hms  # noqa: PLC0415
        return await checked(lambda: transientjobs.create("follow", target, f"{target} {label} {hms(ra, dec)}"[:80],
                                                          ra, dec, 17.0))

    @app.post("/api/transients/followup")
    async def transients_followup_save(body: dict) -> dict:
        target = str(body.get("target") or "").strip()[:80]
        pts = body.get("points")
        if not target or not isinstance(pts, list) or len(pts) > 500:
            raise HTTPException(422, "needs a target and a list of points (500 at most)")
        keep = []
        for q in pts:
            if not isinstance(q, dict):
                continue
            try:
                pt = {"x": float(q["x"]), "y": float(q["y"]), "ra": float(q["ra"]), "dec": float(q["dec"]),
                      **{k: str(q.get(k) or "")[:200] for k in ("night", "note", "saved_utc", "job", "reference")}}
                ms = q.get("measure")   # the Follow job measuring the point's light on every night
                if isinstance(ms, dict) and ms.get("job"):
                    pt["measure"] = {"job": str(ms["job"])[:40], "state": str(ms.get("state") or "")[:20]}
                wn = q.get("whynot")   # the why-not-caught check of the point
                if isinstance(wn, dict) and wn.get("job"):
                    pt["whynot"] = {"job": str(wn["job"])[:40]}
                c = q.get("check")   # what the catalogues hold at the point (pointcheck.py), kept with it
                if isinstance(c, dict):
                    pt["check"] = {"verdict": str(c.get("verdict") or "")[:20], "label": str(c.get("label") or "")[:300],
                                   "checked_utc": str(c.get("checked_utc") or "")[:40]}
                keep.append(pt)
            except (KeyError, TypeError, ValueError):
                continue
        with followup_lock:
            d = _followup_all()
            if keep:
                d[target] = keep
            else:
                d.pop(target, None)
            tmp = followup_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1) + "\n")
            tmp.replace(followup_file)
        return {"target": target, "points": keep}

    @app.post("/api/transients/claim")
    async def transients_claim(body: dict) -> dict:
        return {"job": transientjobs.claim(str(body.get("worker") or "mac"), body.get("kinds"))}

    @app.post("/api/transients/jobs/{jid}/progress")
    async def transients_progress(jid: str, body: dict) -> dict:
        return await checked(lambda: transientjobs.progress(jid, str(body.get("step") or ""), body.get("progress"),
                                                            str(body.get("line") or ""), str(body.get("token") or "")), "no such job")

    @app.post("/api/transients/jobs/{jid}/finish")
    async def transients_finish(jid: str, body: dict) -> dict:
        return await checked(lambda: transientjobs.finish(jid, str(body.get("token") or ""), str(body.get("error") or ""),
                                                          str(body.get("report_html") or ""), body.get("result") or {},
                                                          str(body.get("aavso_text") or ""),
                                                          str(body.get("blink_html") or "")), "no such job")

    # a storage server can fail, so the pause lives in the app, not in hand steps: the
    # "NAS paused" switch the processing computer reads before every look for jobs (naspause.py)
    from .naspause import NasPause  # noqa: PLC0415
    naspause = NasPause(cfg.state_dir)
    app.state.naspause = naspause

    @app.get("/api/nas/pause")
    async def nas_pause_status() -> dict:
        return naspause.status()

    @app.post("/api/nas/pause")
    async def nas_pause_set(body: dict, request: Request) -> dict:
        """{paused?: bool, why: "..." (needed to turn it on or off), backups?: ["user@host:path"], rig_frames?: bool,
        keep_cache?: bool}"""
        who = str(body.get("who") or "").strip()[:60] or caller(request)
        st = await _run(lambda: naspause.set(body, who))
        if st.get("changed"):
            activity.record("action", NasPause.journal_text(st), who, setting="nas_pause", paused=st["paused"],
                            why=st["why"], changed=st["changed"], backups=st["backups"])
        return st

    # the rig's own frames for the processing computer while the NAS is paused (rigframes.py): read-only
    @app.get("/api/transients/frames")
    async def transients_frames(target: str = "") -> dict:
        from . import rigframes  # noqa: PLC0415
        try:
            return await asyncio.to_thread(rigframes.listing, cfg.data_dir, target)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/transients/frames/file")
    async def transients_frame_file(path: str = ""):
        from . import rigframes  # noqa: PLC0415
        try:
            p = await asyncio.to_thread(rigframes.resolve, cfg.data_dir, path)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except FileNotFoundError:
            raise HTTPException(404, "no such frame") from None
        if p.name == rigframes.original_name(p.name) and rigframes._squeeze() is None:
            return FileResponse(p, media_type="application/fits", headers={"Cache-Control": "no-store"})
        try:   # a compressed frame (squeeze.py): its original bytes, streamed
            f = await asyncio.to_thread(rigframes.open_original, p)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)[:200]) from None

        def chunks():
            with f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        return
                    yield b
        return StreamingResponse(chunks(), media_type="application/fits", headers={"Cache-Control": "no-store"})
    mytargets = MyTargets(cfg.data_dir / "mytargets.json")   # any point of the sky the user names
    comets = Comets(cfg.state_dir).start()
    # Keep Looking Up: tonight's sky from here, alerts, the news; an Easter egg on the sky map (in memory of the
    # Star Hustler)
    klu = KeepLookingUp(cfg.state_dir, lambda: site_for(None, None)[:2], horizon.alt, plan=lambda: nightplan.plan(),
                        comets=comets, passes=lambda: sattrack.passes(14.0, 30.0)).start()
    narrator = Narrator(cfg.state_dir)   # the egg's narration, from pieces recorded ahead (no speech service called here)
    quality = SiteQuality(cfg.state_dir)
    sqm = SqmService(cfg, mount, cam, centerer, calib, quality, lambda: site_for(None, None)[:2])
    app.state.services = {"camera": cam, "guide_camera": guide_cam, "autofocus": af, "roles": roles, "flip": flip,
                          "sequence": seq, "center": centerer, "sqm": sqm, "traffic": traffic, "horizon": horizon,
                          "weather": weather, "launches": launches, "gps": gps, "nightplan": nightplan,
                          "optics": optics, "livestack": live, "rotator": rotator, "profiles": profiles,
                          "remote": remote, "guide_video": recorder, "roof": roof, "solar": solar,
                          "suncentre": suncentre, "north": north, "trsurvey": trsurvey,
                          "sunwatch": sunwatch}

    def camera_user() -> str:
        """What is using the main camera now, in words ("" = free for live video). Live video started during a Sun
        recording would fail with a driver Alert and leave the panel empty."""
        try:
            r = solar.rec
            if r.state == "recording":
                return f"recording the {r.target} ({r.frames} frames)"
            if solarfocus.run.state == "running":
                return "focusing on the Sun"
            if suncentre.run.state == "running":
                return "centring the Sun"
            if af.run_state.state == "running":
                return "autofocus is running"
            if seq.state == "running":
                return "the plan is running"
            if centerer.run.state == "running":
                return "centring on the target (plate solve)"
            if cam.capture.state in ("exposing", "saving"):
                return "taking a picture"
        except AttributeError:
            return ""
        return ""

    def full_status() -> dict:
        st = device_status(hub, cfg)
        st["version"] = VERSION
        st["mount"] = mount.status()
        st["dew"] = dew.status() if dew else {"heater": None}
        st["health"] = health.status() if health else {"enabled": False, "problems": [], "alarms": []}
        st["camera"] = cam.status()
        st["video"] = video.status()
        st["video"]["camera_busy"] = "" if st["video"].get("on") else camera_user()
        st["focuser"] = focuser.status()
        st["wheel"] = wheel.status()
        st["guide"] = guide.status() if guide else {"enabled": False}
        if guide:
            st["guide"]["autocal"] = guidecal.status()
        st["guide_camera"] = guide_cam.status()
        st["cameras"] = roles.status()
        st["autofocus"] = af.status()
        st["center"] = centerer.status()
        st["flip"] = flip.status()
        st["sequence"] = seq.status()
        st["horizon_scan"] = hscan.status()
        sw = sunwatch.status()   # the top bar shows a running Sun watch
        st["sunwatch"] = {"state": sw["state"], "step": sw["step"], "error": sw["error"],
                          "recordings": len(sw["recordings"]), "max": sw["settings"].get("max_recordings")}
        st["traffic"] = traffic.status()
        st["weather"] = weather.status()
        st["gps"] = gps.status()
        st["tz"] = pi_timezone()
        st["sattrack"] = sattrack.status()
        st["rotator"] = rotator.status()
        try:
            st["camera_field"] = camera_field(st["rotator"])
        except Exception:  # noqa: BLE001 - the outline on the map is a nicety
            st["camera_field"] = None
        st["livestack"] = {**live.status()["state"], "enabled": live.settings.enabled}
        st["nightplan"] = nightplan.status()
        st["optics"] = optics.status(centerer.last_scale, None, centerer.last_scale_utc)
        st["data_drive"] = data_drive.status()   # where frames are saved: the stick, the card, or the card as a fallback
        st["remote"] = remote.status(brief=True)
        st["roof"] = roof.brief()
        st["parkcare"] = parkcare.status()
        # the page meters a solar Preview only when it knows solar mode is on (otherwise it would know that only
        # with the Sun & Moon panel open, and a Preview would take the panel's own exposure)
        st["solar"] = {"active": solar.active(), "moon": on_moon()}   # moon: on the Moon (its zoom)
        st["camadvice"] = advisor.status()
        st["camsettings"] = camsettings.status()
        st["clock"] = clock_status()
        st["prefs"] = prefs()
        u = updates.status()
        st["update"] = {"current": u["current"], "available": u["available"], "state": u["state"],
                        "latest": (u["latest"] or {}).get("version"), "whats_new": bool(u["whats_new"])}
        st["guide_video"] = recorder.brief()
        st["rig"] = profiles.current  # the main camera whose profile (filters, focal length) is in use
        st["solved"] = framing.solved()  # the last plate solve: where, which way, and the object nearest its centre
        return st

    @app.get("/api/status")
    async def status() -> dict:
        return await _run(full_status)

    def preflight_now(mode: str = "") -> dict:
        if guide and guide.connected:
            try:
                guide.equipment_now()   # the status keeps what PHD2 said when AstroCave connected to it
            except Exception:  # noqa: BLE001 - the check goes on with the last known state
                pass
        st = full_status()
        mdev = (st.get("mount") or {}).get("device")
        local = datetime.now().astimezone()
        try:
            free_mb = shutil.disk_usage(cfg.data_dir).free / 1e6
        except OSError:
            free_mb = None
        try:
            latest = polar.status(14).get("latest")
        except Exception:  # noqa: BLE001 - the check goes on without it
            latest = None
        out = preflight.check(st, mount_time=hub.values(mdev, "TIME_UTC") if mdev else None,
                              pi_offset_h=(local.utcoffset() or timedelta(0)).total_seconds() / 3600.0,
                              free_mb=free_mb, min_free_mb=cfg.camera.min_free_mb, polar_latest=latest,
                              solve_filter=centerer.settings.solve_filter,
                              sun_alt_deg=((st.get("mount") or {}).get("sun") or {}).get("alt_deg"),
                              mode=mode, solar=solar_for_checks() if mode == "sun" else None,
                              sunwatch=sunwatch.status() if mode else None,
                              plan=(seq.status() or {}).get("plan") if mode == "night" else None)
        out["mode"] = mode
        out["utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return out

    def solar_for_checks() -> dict:
        try:
            return {"bodies": solar.bodies(), **{k: v for k, v in solar.status().items() if k in ("problems", "telescope")}}
        except Exception:  # noqa: BLE001 - the Sun checks go on with what there is
            return {}

    @app.get("/api/preflight")
    async def preflight_check(mode: str = "") -> dict:
        """Is the rig ready? Every item ok / warn / fail with what to do (reads only). ``mode``: "sun" or "night"
        adds the start checks for that."""
        if mode not in ("", "sun", "night"):
            raise HTTPException(400, "mode: sun or night")
        return await _run(lambda: preflight_now(mode))

    @app.post("/api/preflight/fix/{action}")
    async def preflight_fix(action: str) -> dict:
        """The fixes AstroCave applies itself; none of them moves the mount."""
        def fix() -> dict:
            if action == "mount_clock":
                mount.sync_clock()
            elif action == "guide_equipment":
                if not guide:
                    raise ConfigError("guiding is not set up")
                guide.connect_equipment()
            elif action in ("wheel_sun", "wheel_night"):
                # the start checks' one fix (the filter wheel, never the mount): Raw for the Sun, the
                # wheel's own default slot for the night (never Dark)
                w = wheel.status()
                names = w.get("names") or []
                if action == "wheel_sun":
                    if "Raw" not in names:
                        raise ConfigError("no slot named Raw in the wheel")
                    wheel.set_slot(names.index("Raw") + 1)
                else:
                    want = w.get("default_slot") or next((i + 1 for i, n in enumerate(names) if n.lower() != "dark"), None)
                    if not want:
                        raise ConfigError("no slot other than Dark")
                    wheel.set_slot(int(want))
            elif action == "cooler":
                target = cam.cooler_target if cam.cooler_target is not None else -10.0   # the last target, kept
                cam.set_cooler(True, target)
                parkcare.hold("start checks")
            else:
                raise ConfigError(f"no automatic fix for {action}")
            return {"ok": True}
        return await _run(fix)

    @app.post("/api/power/{what}/{ch}")
    async def power(what: str, ch: int, body: PowerBody) -> dict:
        value = body.value if isinstance(body.value, str) else repr(float(body.value))
        if dew and dew.manages(what, ch):
            raise HTTPException(409, f"{what} {ch} is a dew heater: use the dew control (auto / fixed % / off)")
        await _run(lambda: hub.call(lambda c: apply_power(c, cfg.devices, what, ch, value)))
        return {"ok": True, "what": what, "channel": ch, "value": value}

    @app.get("/api/camera")
    async def camera_status() -> dict:
        return await _run(cam.status)

    @app.post("/api/camera/expose")
    async def camera_expose(body: ExposeBody) -> dict:
        cap = await _run(lambda: cam.expose(body.seconds, body.kind, body.gain, body.offset, body.binning,
                                            body.save, body.target, body.count, guide=body.guide,
                                            calibrate=body.calibrate))
        return {"ok": True, "capture": cap.id}

    @app.post("/api/camera/abort")
    async def camera_abort() -> dict:
        await _run(cam.abort)
        return {"ok": True}

    @app.post("/api/camera/cooler")
    async def camera_cooler(body: CoolerBody) -> dict:
        await _run(lambda: cam.set_cooler(body.on, body.target_c))
        # on = held until a person turns it off; off = the hold ends (a person's own word)
        (parkcare.hold("cooler on (page/API)") if body.on else parkcare.release("cooler off (page/API)"))
        return {"ok": True}

    @app.post("/api/camera/cooler-on")
    async def camera_cooler_on(body: dict) -> dict:
        """The cooler on at a set point in F: the assistant's only cooler action. Nothing here can turn
        it off; the set point does not change while a plan runs (darks would no longer match)."""
        try:
            f = float(body.get("target_f"))
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, "target_f: the set point in F") from exc
        if not -40 <= f <= 50:
            raise HTTPException(400, "target_f: -40 to 50 F")
        if plan_running():
            raise HTTPException(409, "a plan is running: the cooler's set point stays as it is")
        c = round((f - 32) * 5 / 9, 1)
        await _run(lambda: cam.set_cooler(True, c))
        parkcare.hold("assistant")
        return {"ok": True, "target_f": f, "target_c": c}

    @app.get("/api/camera/preview.jpg")
    async def camera_preview(lane: str = "") -> FileResponse:
        """The newest frame; ``lane`` autorun or preview: the last frame of that tab (kept apart)."""
        if lane and lane not in ("autorun", "preview", "solar"):   # solar: the Sun/Moon frames
            raise HTTPException(400, "lane: autorun, preview or solar")
        f = cam.lane_file(lane) if lane else cam.preview_file
        if not f.exists():
            raise HTTPException(404, "no preview yet")
        return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/camera/histogram")
    async def camera_histogram(source: str = "main") -> dict:
        """The raw histogram of what is on show: live video's latest frame, else the main or guide camera's last
        frame (written beside its preview)."""
        if source == "video":
            h = video.want_histogram()
            if h is None:
                raise HTTPException(404, "no video frame yet")
            return {"source": "video", **h}
        if source not in ("main", "guide"):
            raise HTTPException(400, "source: main, guide or video")
        hp = hist_file(guide_cam.preview_file if source == "guide" else cam.preview_file)
        try:
            return {"source": source, "at": hp.stat().st_mtime, **json.loads(hp.read_text())}
        except (OSError, ValueError):
            raise HTTPException(404, "no frame yet") from None

    full_lock = threading.Lock()
    full_made: dict = {}

    def full_view() -> Path:
        """The last saved frame at full colour resolution, for zooming in (the preview is 1600 px wide)."""
        rel = cam.capture.path if cam.capture else ""
        src = (cfg.data_dir / rel) if rel and not rel.startswith("/") else Path(rel) if rel else None
        if not src or not src.exists() or src.suffix.lower() not in (".fit", ".fits"):
            if not cam.preview_file.exists():
                raise HTTPException(404, "no frame yet")
            return cam.preview_file   # not kept on disk (preview only): the preview is all there is
        out = cfg.state_dir / "preview" / "full.jpg"
        key = (str(src), src.stat().st_mtime)
        with full_lock:
            if full_made.get("key") != key or not out.exists():
                make_preview(src, out, max_width=3200, measure_stars=False)
                release_memory()
                full_made["key"] = key
        return out

    @app.get("/api/camera/full.jpg")
    async def camera_full() -> FileResponse:
        """The last frame for the zoom view: full colour resolution when it was saved, else the preview."""
        path = await _run(full_view)
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/rotator")
    async def rotator_status() -> dict:
        return rotator.status()

    @app.post("/api/rotator/move")
    async def rotator_move(body: dict) -> dict:
        r = await _run(lambda: rotator.move_to(body.get("angle"), bool(body.get("confirm"))))
        return asdict(r)

    @app.post("/api/rotator/frame")
    async def rotator_frame(body: dict) -> dict:
        r = await _run(lambda: rotator.frame(body.get("sky_deg"), bool(body.get("confirm"))))
        return asdict(r)

    @app.post("/api/rotator/calibrate")
    async def rotator_calibrate(body: dict) -> dict:
        return asdict(await _run(lambda: rotator.calibrate(bool(body.get("confirm")))))

    @app.post("/api/rotator/sync")
    async def rotator_sync(body: dict) -> dict:
        return await _run(lambda: rotator.sync(body.get("angle")))

    @app.post("/api/rotator/stop")
    async def rotator_stop() -> dict:
        await _run(rotator.stop)
        return {"ok": True}

    @app.post("/api/rotator/settings")
    async def rotator_settings(body: dict) -> dict:
        return await _run(lambda: rotator.update_settings(body))

    @app.get("/api/livestack")
    async def livestack_status() -> dict:
        return live.status()

    @app.post("/api/livestack/settings")
    async def livestack_settings(body: dict) -> dict:
        return await _run(lambda: live.update_settings(body))

    @app.post("/api/livestack/reset")
    async def livestack_reset() -> dict:
        return await _run(live.reset)

    @app.post("/api/livestack/save")
    async def livestack_save() -> dict:
        return await _run(live.save)

    @app.get("/api/calibration")
    async def calibration_status() -> dict:
        """Masters, the build job, and the Autorun bias/dark/flat frames that can make new ones."""
        out = calib.status()
        out["sources"] = await _run(calib.sources)
        return out

    @app.get("/api/calibration/needs")
    async def calibration_needs(days: float = 30.0) -> dict:
        """For the lights of the last ``days``, the masters they have and the ones missing."""
        if not 1 <= days <= 365:
            raise HTTPException(400, "days: 1-365")
        return await _run(lambda: calib.needs(days))

    def dark_way() -> str:
        """How darks and bias are kept dark on this rig (no cap needed when the camera turns the wheel to its
        Dark slot by itself)."""
        try:
            from .filterid import dark_slot_of  # noqa: PLC0415
            w = wheel.status()
            slot = dark_slot_of(w.get("names") or [], fid.run.slots) if w.get("device") else None
        except Exception:  # noqa: BLE001
            slot = None
        if slot:
            names = w.get("names") or []
            return f"through the wheel's {names[slot - 1] if slot <= len(names) else 'dark'} slot ({slot}), which the camera turns to by itself: no cap needed"
        return "with the cap on the scope (this wheel has no Dark slot)"

    def calibration_plan_for(days: float, frames: int, load: bool) -> dict:
        """The plan for the missing darks and bias of the last ``days`` of lights, loaded with ``load``."""
        need = calib.needs(days)
        rows, temps, flats = [], [], []
        for m in need["missing"]:
            if m["kind"] == "flat":
                flats.append(m["for"])
                continue
            if m["on_disk"] >= 5:
                continue   # enough frames already: build the master instead (Calibration panel)
            rows.append({"kind": m["kind"], "filter": None, "exposure_s": m["exposure_s"] if m["kind"] == "dark" else 0.001,
                         "count": frames, "gain": m["gain"], "offset": m["offset"], "binning": m["binning"]})
            if m.get("temp_c") is not None:
                temps.append(m["temp_c"])
        out = {"needs": need, "flats_to_take": flats, "dark_way": dark_way(),
               "to_build": [m for m in need["missing"] if m["kind"] != "flat" and m["on_disk"] >= 5],
               "cooler_c": round(sorted(temps)[len(temps) // 2]) if temps else None,
               "plan": {"name": "Calibration (missing darks and bias)",
                        "targets": [{"name": "Calibration", "ra_hours": None, "dec_deg": None, "center": False,
                                     "rows": rows}] if rows else [],
                        "options": {"guide": False, "end_action": "none", "cooler_off_at_end": False}}}
        if load and rows:
            if seq.state in ("running", "starting", "waiting"):
                raise ConfigError("a plan is running: stop it before loading the calibration plan")
            out["loaded"] = seq.set_plan(out["plan"])
        return out

    @app.post("/api/calibration/plan")
    async def calibration_plan(body: dict) -> dict:
        """A plan for the missing darks and bias of the last ``days`` of lights ({"load": true} loads it; it does not
        start). No coordinates: the mount stays where it is (parked). Darks and bias go through the Dark slot;
        flats need light (a panel or the twilight sky) and are listed, not planned."""
        days = float(body.get("days") or 30)
        frames = int(body.get("frames") or 20)
        if not 5 <= frames <= 100 or not 1 <= days <= 365:
            raise HTTPException(400, "frames 5-100, days 1-365")
        return await checked(lambda: calibration_plan_for(days, frames, bool(body.get("load"))))

    @app.post("/api/calibration/build")
    async def calibration_build(body: dict) -> dict:
        return await _run(lambda: calib.build(str(body.get("kind", "")), str(body.get("key", ""))))

    @app.delete("/api/calibration/masters/{name}")
    async def calibration_delete(name: str) -> dict:
        await _run(lambda: calib.delete(name))
        return {"ok": True}

    # ---- Calibration -> Flats: flats.py runs the flat procedure; lightpanel.py the panel
    def flats_status() -> dict:
        out = flats.status()
        out["panel"] = lightpanel.detect()
        try:
            out["mount_position"] = mount.status().get("position")
        except Exception:  # noqa: BLE001
            out["mount_position"] = None
        return out

    @app.get("/api/flats")
    async def flats_get() -> dict:
        """The flats job (state, step, per-filter results), the panel found on USB, the stored flat position."""
        return await _run(flats_status)

    @app.post("/api/flats/start")
    async def flats_start(body: dict | None = None) -> dict:
        """{"source": "panel"|"sky"|"manual", "filters": [...], "count": 25, "target_adu": 30000, "dark_flats": true,
        "masters": true, "cooler_c": null, "gain"/"offset"/"binning": null (the lights')}. The mount is locked while
        it runs; it is never Homed or Parked by it."""
        def go() -> dict:
            if seq.running():
                raise DeviceError("a plan is running: stop it before taking flats")
            return flats.start(body or {})
        return await checked(go)

    @app.post("/api/flats/stop")
    async def flats_stop() -> dict:
        await _run(flats.stop)
        return {"ok": True}

    @app.post("/api/flats/position")
    async def flats_position_save() -> dict:
        """Where the mount points now becomes this rig's flat position (no motion)."""
        def go() -> dict:
            pos = mount.status().get("position") or {}
            return flats.set_flat_position(pos)
        return await _run(go)

    @app.post("/api/flats/position/goto")
    async def flats_position_goto(body: dict) -> dict:
        """Go To the stored flat position: only before the panel is on, never while flats run, and confirmed
        (the app never moves the mount while a panel rests on the scope)."""
        def go() -> dict:
            if not body.get("confirm"):
                raise DeviceError("going to the flat position moves the mount: it needs confirming (and no panel on "
                                  "the scope)")
            if flats.running():
                raise DeviceError(flats.mount_block())
            if lightpanel.light_on():
                raise DeviceError("the flat panel's light is on: it may be resting on the scope. Take it off and "
                                  "switch it off first")
            fp = flats.flat_position()
            if not fp:
                raise DeviceError("no flat position stored yet: point the scope by hand and press Save flat position")
            dev = mount.device()
            lat, lon = mount._site(dev)  # noqa: SLF001 - the mount knows the site
            ra = astro.ra_from_ha(astro.now(), lon, float(fp["ha_hours"]))
            op = mount.goto(ra, float(fp["dec_deg"]), confirm=True, label="flat position")
            return {"ok": True, "operation": asdict(op), "pier_side": fp.get("pier_side"),
                    "note": "the mount picks its pier side itself: check it is the stored one "
                            f"({fp.get('pier_side') or 'unknown'}) before resting the panel on the scope"}
        return await _run(go)

    @app.post("/api/flats/panel/off")
    async def flats_panel_off() -> dict:
        """Light off and the panel's driver unloaded (not while flats run: Stop them first)."""
        def go() -> dict:
            if flats.running():
                raise DeviceError("flats are being taken: press Stop first")
            lightpanel.close()
            return lightpanel.detect()
        return await _run(go)

    @app.post("/api/flats/panels")
    async def flats_panels(body: dict) -> dict:
        """This rig's own panel list (panels AstroCave does not know yet): [{"usb_ids", "model", "driver", "baud"}]."""
        return await checked(lambda: lightpanel.set_panels(list(body.get("panels") or [])))

    @app.get("/api/livestack/preview.jpg")
    async def livestack_preview() -> FileResponse:
        if not live.preview_file.exists():
            raise HTTPException(404, "nothing stacked yet")
        return FileResponse(live.preview_file, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/framing")
    async def framing_status() -> dict:
        return await _run(framing.status)

    @app.get("/api/framing/image")
    async def framing_image(ra: float, dec: float, fov: float, size: int = 1024, survey: str = "dss2",
                            refresh: int = 0) -> Response:
        """A survey picture around (RA, Dec) in degrees J2000, ``fov`` degrees square (kept on the Pi)."""
        data, info = await _run(lambda: framing.image(ra, dec, fov, size, survey, bool(refresh)))
        return Response(data, media_type="image/jpeg", headers={"X-Framing": json.dumps(info),
                                                                 "Cache-Control": "private, max-age=86400"})

    @app.get("/api/sky/survey.jpg")
    async def sky_survey(ra: float, dec: float, n: float, e: float, k: float, w: int, h: int,
                         survey_name: str = "auto") -> Response:
        """The sky map's real-sky layer: a survey picture in the map's own projection (rendered on the Pi from
        HiPS tiles it keeps; only tile numbers are ever requested from the survey servers)."""
        data, info = await _run(lambda: survey.render(ra % 360, dec, n, e, k, w, h, survey_name))
        return Response(data, media_type="image/jpeg", headers={"X-Survey": json.dumps(info),
                                                                 "Cache-Control": "private, max-age=600"})

    @app.get("/api/sky/around")
    async def sky_around(ra: float, dec: float, r: float = 1.0, n: int = 12) -> dict:
        """What is known about any point of the sky (J2000): constellation, galactic position, catalogued objects
        and the user's own targets nearby. Empty is an answer too: an uncatalogued field."""
        if not (0 <= ra < 24 and -90 <= dec <= 90 and 0 < r <= 10):
            raise ConfigError("ra 0-24 h, dec -90..90, r up to 10 deg")
        gl, gb = galactic(ra, dec)
        mine = [{**i, "sep_arcmin": round(astro.separation_deg(ra, dec, i["ra"], i["dec"]) * 60, 1)}
                for i in mytargets.items if astro.separation_deg(ra, dec, i["ra"], i["dec"]) <= r]
        return {"con": constellation(ra, dec), "gal_l": round(gl, 3), "gal_b": round(gb, 3),
                "objects": catalog.around(ra, dec, r, max(1, min(n, 400))), "mine": sorted(mine, key=lambda i: i["sep_arcmin"])}

    @app.get("/api/sky/mytargets")
    async def sky_mytargets() -> list:
        return mytargets.items

    @app.post("/api/sky/mytargets")
    async def sky_mytargets_add(body: dict) -> dict:
        try:
            if body.get("id"):
                return mytargets.update(str(body["id"]), body.get("name"), body.get("note"))
            return mytargets.add(str(body.get("name", "")), float(body["ra"]), float(body["dec"]),
                                 str(body.get("note", "")))
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"not saved: {exc}") from None

    @app.delete("/api/sky/mytargets/{tid}")
    async def sky_mytargets_delete(tid: str) -> list:
        mytargets.delete(tid)
        return mytargets.items

    @app.get("/api/sky/pano.png")
    async def sky_pano_png(alt: float, az: float, k: float, cx: float, w: int, h: int) -> Response:
        """The daytime panorama in the sky map's projection: the ground from the photo, the sky transparent."""
        data = await _run(lambda: pano.render(alt, az % 360, k, cx, w, h))
        return Response(data, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})

    @app.get("/api/sky/pano")
    async def sky_pano_status() -> dict:
        return pano.status()

    @app.post("/api/sky/pano")
    async def sky_pano_upload(request: Request) -> dict:
        data = await request.body()   # the photo itself (JPEG or PNG) as the request body
        return await _run(lambda: pano.save(data))

    @app.post("/api/sky/pano/align")
    async def sky_pano_align(body: dict) -> dict:
        if body.get("auto"):
            return await _run(pano.align)
        return await _run(lambda: pano.adjust(body.get("az0"), body.get("hfov"), body.get("v"), body.get("y0")))

    @app.delete("/api/sky/pano")
    async def sky_pano_delete() -> dict:
        return await _run(pano.delete)

    @app.get("/api/sky/survey")
    async def sky_survey_status() -> dict:
        return await _run(survey.status)

    @app.post("/api/sky/survey/download")
    async def sky_survey_download(body: dict) -> dict:
        if body.get("stop"):
            return survey.stop_download()
        return survey.download_sky(str(body.get("survey", "dss")), int(body.get("order", 4)))

    @app.get("/api/framing/solved.jpg")
    async def framing_solved() -> FileResponse:
        f = framing.dir / "solved.jpg"
        if not f.exists():
            raise HTTPException(404, "no plate-solved frame yet")
        return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/focuser")
    async def focuser_status() -> dict:
        return await _run(focuser.status)

    @app.post("/api/focuser/move")
    async def focuser_move(body: FocusBody) -> dict:
        if (body.position is None) == (body.steps is None):
            raise HTTPException(400, "give either position or steps")
        if body.position is not None:
            return await _run(lambda: focuser.move_to(body.position))
        return await _run(lambda: focuser.move_by(body.steps))

    @app.post("/api/focuser/abort")
    async def focuser_abort() -> dict:
        await _run(focuser.abort)
        return {"ok": True}

    @app.get("/api/wheel")
    async def wheel_status() -> dict:
        return await _run(wheel.status)

    @app.post("/api/wheel/slot")
    async def wheel_slot(body: SlotBody) -> dict:
        return await _run(lambda: wheel.set_slot(body.slot))

    @app.get("/api/camera/advice")
    async def camera_advice() -> dict:
        return advisor.status()

    @app.post("/api/camera/advice/measure")
    async def camera_advice_measure() -> dict:  # two shortest frames (more when the black level clips)
        return await _run(advisor.measure)

    @app.post("/api/camera/advice/check")
    async def camera_advice_check() -> dict:  # the last saved light frame against the read noise
        return await _run(advisor.check_last)

    @app.post("/api/camera/advice/apply")
    async def camera_advice_apply(body: dict) -> dict:  # {"gain": n} and/or {"offset": n}
        return await _run(lambda: advisor.apply(body.get("gain"), body.get("offset")))

    tls_dir = Path(cfg.server.tls_dir)

    @app.get("/tls/astrocave-ca.crt")
    async def tls_ca() -> FileResponse:  # outside /api: anyone on the network may fetch it (it is public)
        if not (tls_dir / "ca.crt").is_file():
            raise HTTPException(404, "no certificate yet: sudo acave-tls ensure")
        return FileResponse(tls_dir / "ca.crt", media_type="application/x-x509-ca-cert",
                            filename=f"AstroCave-{socket.gethostname()}.crt")

    from .rigname import RigName  # noqa: PLC0415
    rigname = RigName(cfg.state_dir)   # the rig's own name (e.g. pier1.home.arpa)

    @app.get("/api/rigname")
    async def rigname_get() -> dict:
        return await _run(rigname.get)

    @app.post("/api/rigname")
    async def rigname_set(body: dict) -> dict:  # {"alias": "pier1", "domain": "home.arpa"}
        """The HTTPS certificate is re-issued for the new name and the page restarts to use it: not mid-plan."""
        if data_busy():
            raise HTTPException(409, "not now: a plan, an exposure or a recording is running (the page restarts)")
        return await _run(lambda: rigname.set(str(body.get("alias") or ""), str(body.get("domain") or "")))

    @app.get("/api/tls")
    async def tls_status() -> dict:  # what the page's "Secure connection" box shows
        ca = tls_dir / "ca.crt"
        out: dict = {"https": bool(cfg.server.https_port and (tls_dir / "server.crt").is_file()),
                     "port": cfg.server.https_port, "host": socket.gethostname(), "ca": ca.is_file()}
        if ca.is_file():
            import base64  # noqa: PLC0415
            import hashlib  # noqa: PLC0415
            pem = ca.read_text()
            der = base64.b64decode("".join(ln for ln in pem.splitlines() if ln and not ln.startswith("-----")))
            fp = hashlib.sha256(der).hexdigest().upper()
            out["fingerprint"] = ":".join(fp[i:i + 2] for i in range(0, len(fp), 2))
        try:
            out["covers"] = (tls_dir / "server.names").read_text().split()
        except OSError:   # missing, or root-only from an older acave-tls
            out["covers"] = []
        return out

    def update_ready() -> str:
        """Why an update must wait ("" = it can go): it restarts the drivers."""
        cap = cam.capture
        if cap.id and cap.state not in ("idle", "done", "failed", "aborted"):
            return "the camera is taking frames"
        if seq.running():
            return "an Autorun is running"
        if flats.running():   # calibration refuses installs mid-run (a restart warms the camera)
            return "flats are being taken"
        if guide is not None and guide.app_state in ("Guiding", "Calibrating"):
            return "PHD2 is guiding"
        # a Sun watch waiting for the Sun to clear the trees keeps the mount parked, so the park test below
        # let an install (and its restart) through and the watch would have been lost. Same for a Moon picture
        if sunwatch.running():
            return "a Sun watch is on (waiting for the Sun or watching)"
        try:
            if moonpic.job.state == "running":
                return "a Moon picture is being taken"
        except NameError:   # set up further down
            pass
        try:
            m = mount.status()
        except DeviceError:
            return ""
        if m.get("slewing"):
            return "the mount is moving"
        # a mount parked by the mount maker's app is held still by its own firmware (it ignores moves): an
        # install may go ahead (otherwise the install would wait for a park the mount refuses)
        if m.get("connected") and not (m.get("park") or {}).get("parked") \
                and not (m.get("firmware_parked") and not m.get("tracking")):
            return "park the mount first"
        return ""

    updates = UpdateService(cfg.state_dir, VERSION, update_ready)

    def update_auto_ready() -> str:
        """An install by itself also waits for a Sun watch, a loaded plan about to start, and a solar
        or Moon session (the page's own Install button keeps only update_ready's rules)."""
        try:
            if sunwatch.running():
                return "a Sun watch is running"
        except Exception:  # noqa: BLE001
            pass
        try:
            st = seq.status()
            start = ((st.get("plan") or {}).get("options") or {}).get("start_utc") or ""
            if start:
                from datetime import datetime as _dt, timezone as _tz  # noqa: PLC0415
                t = _dt.fromisoformat(start.replace("Z", "+00:00"))
                if 0 <= (t - _dt.now(_tz.utc)).total_seconds() <= 2 * 3600:
                    return "a plan starts within 2 hours"
        except Exception:  # noqa: BLE001
            pass
        return ""
    updates.auto_ready = update_auto_ready
    updates.start()
    # the music pack: fetched once from beside the releases, then only what is new (musicpack.py)
    from .musicpack import MusicPack  # noqa: PLC0415
    musicpack = MusicPack(cfg.state_dir, lambda: updates.settings["url"]).start()

    clock_sync: dict = {"at": -1e9, "synced": None}

    def clock_synced() -> bool | None:
        """Does NTP or a GPS keep the Pi's time (timedatectl), checked at most every 30 s."""
        if time.monotonic() - clock_sync["at"] > 30:
            try:
                out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"], capture_output=True,
                                     text=True, timeout=5, check=False).stdout.strip()
                clock_sync["synced"] = {"yes": True, "no": False}.get(out)
            except (OSError, subprocess.SubprocessError):
                clock_sync["synced"] = None
            clock_sync["at"] = time.monotonic()
        return clock_sync["synced"]

    def clock_status() -> dict:
        try:
            last = json.loads((cfg.state_dir / "clock.json").read_text())
        except (OSError, ValueError):
            last = None
        return {"utc_ms": round(time.time() * 1000), "synced": clock_synced(), "last": last}

    prefs_file = cfg.state_dir / "ui-prefs.json"

    def prefs() -> dict:
        """Page choices kept on the AstroCave, the same for every browser and address (temperature unit)."""
        try:
            d = json.loads(prefs_file.read_text())
            return {"temp_unit": d.get("temp_unit") if d.get("temp_unit") in ("C", "F") else None}
        except (OSError, ValueError, AttributeError):
            return {"temp_unit": None}

    @app.get("/api/prefs")
    async def prefs_get() -> dict:
        return prefs()

    @app.post("/api/prefs")
    async def prefs_set(body: dict) -> dict:  # {"temp_unit": "C" | "F"}
        if body.get("temp_unit") not in ("C", "F"):
            raise HTTPException(400, "temp_unit must be C or F")
        new = {**prefs(), "temp_unit": body["temp_unit"]}
        write_atomic(prefs_file, json.dumps(new) + "\n")
        return new

    @app.get("/api/clock")
    async def clock_get() -> dict:
        return clock_status()

    @app.post("/api/clock/set")
    async def clock_set(body: dict) -> dict:  # {"device_utc_ms": Date.now()} from the page's device
        dev = body.get("device_utc_ms")
        if not isinstance(dev, (int, float)) or isinstance(dev, bool):
            raise HTTPException(400, "device_utc_ms (the device's clock, ms since 1970) is needed")
        if clock_synced():
            raise HTTPException(409, "AstroCave's clock is synchronised (internet or GPS): nothing to set")
        offset = dev / 1000.0 - time.time()
        req = cfg.state_dir / "clock.proposed"
        write_atomic(req, json.dumps({"offset_s": round(offset, 1)}) + "\n")   # acave-clock (root) applies it
        log.info("clock: asked to move AstroCave's clock by %.0f s (from the page's device)", offset)
        return {"asked": True, "offset_s": round(offset, 1)}

    @app.get("/api/update")
    async def update_status() -> dict:
        return updates.status()

    @app.post("/api/update/check")
    async def update_check() -> dict:
        return await _run(updates.check)

    @app.post("/api/update/settings")
    async def update_settings(body: dict) -> dict:  # {"url": ".../latest.json", "check_hours": 12}
        return await _run(lambda: updates.update_settings(body))

    @app.post("/api/update/install")
    async def update_install(body: dict) -> dict:  # {"version": "0.13.99"}
        return await _run(lambda: updates.install(str(body.get("version") or "")))

    @app.get("/api/guide/phd2gear")
    async def guide_phd2gear() -> dict:  # PHD2's camera/mount/scope vs the rig's, and the last update
        return phd2gear.status()

    @app.get("/api/camera/settings")
    async def camera_settings() -> dict:
        return camsettings.status()

    @app.post("/api/camera/settings")
    async def camera_settings_set(body: dict) -> dict:  # {"role", "gain", "offset", "confirm"}
        return await _run(lambda: camsettings.set(str(body.get("role") or "main_camera"), body.get("gain"),
                                                  body.get("offset"), bool(body.get("confirm"))))

    @app.get("/api/parkcare")
    async def parkcare_status() -> dict:
        return parkcare.status()

    @app.post("/api/parkcare/settings")
    async def parkcare_settings(body: dict) -> dict:  # {"cooler_off_when_parked": bool, "after_min": minutes}
        return await _run(lambda: parkcare.update_settings(body))

    # the mount's connection, network or USB, chosen here
    def _usb_port() -> str:
        try:
            return cfg.devices.device("mount").port or ""
        except Exception:  # noqa: BLE001
            return ""

    def _apply_connection(via: str, remember: bool = True, force: bool = False) -> dict:
        addr = mountlink.link.ip if (via == "network" and mountlink.link.guid) else ""
        r = mount.switch_connection(via, addr, 4030, _usb_port(), remember=remember, force=force)
        activity.record("mount", f"mount connection: {via}" + (f" ({addr})" if addr else "") + (" (reconnected)" if force else ""),
                        "AstroCave")
        return r

    @app.get("/api/mount/connection")
    async def mount_connection() -> dict:
        return {"chosen": mount.connection_pref()["via"], "now": mount.connection_now(),
                "network_address": mountlink.link.ip if mountlink.link.guid else "", "usb_port": _usb_port(),
                "stale": mount.link_stale()}

    @app.post("/api/mount/connection")
    async def mount_connection_set(body: dict) -> dict:   # {"via": "usb" | "network", "reconnect": true}
        try:
            return await _run(lambda: _apply_connection(str(body.get("via") or mount.connection_pref()["via"]),
                                                        force=bool(body.get("reconnect"))))
        except (ConfigError, DeviceError) as exc:
            raise HTTPException(409, str(exc)) from exc

    def _mount_reconnect(name: str) -> bool:
        """The health watcher's reconnect for the mount (without this it could reconnect by USB over the user's
        network choice, every few seconds): hands off during a switch; by the network when that is the choice."""
        if mount.switching or time.time() - mount.switched_at < 60:
            return True
        if mount.connection_pref()["via"] == "network" and mountlink.link.guid and mountlink.link.ip:
            mount.switch_connection("network", mountlink.link.ip, 4030, _usb_port(), remember=False)
            return True
        return False
    if health is not None:
        health.reconnect_hooks["mount"] = _mount_reconnect

    def _connection_keeper() -> None:
        """At start (the device runner connects by its settings: USB) and when the mount's address changes: the
        user's choice, once the mount is connected, idle, and its network address is known."""
        last = ""
        stale_fix = 0.0
        while True:   # every 10 s (cheap: only reads the driver's properties)
            try:
                pref = mount.connection_pref()["via"]
                now = mount.connection_now()
                # the driver's link can die behind "connected" (e.g. cables changed: "Broken
                # pipe", "Error reading RA/DEC" each minute) and stay dead: reconnect it the same way, at most every
                # 3 min. A reconnect still means Home before the mount goes anywhere.
                stale = mount.link_stale() if now.get("connected") else ""
                if stale and not mount.switching and time.time() - stale_fix > 180 and (pref == "usb" or mountlink.link.ip):
                    stale_fix = time.time()
                    log.warning("mount: the driver cannot read the mount (%s): reconnecting by %s", stale, pref)
                    activity.record("mount", f"the driver could not read the mount ({stale}): reconnecting", "AstroCave")
                    _apply_connection(pref, remember=False, force=True)
                    time.sleep(10)
                    continue
                want_addr = mountlink.link.ip if mountlink.link.guid else ""
                drift = pref == "network" and now.get("via") == "network" and want_addr and \
                    not str(now.get("address", "")).startswith(want_addr + ":")
                if mount.switching or time.time() - mount.switched_at < 120:   # the user just switched: hands off
                    time.sleep(10)
                    continue
                if now.get("connected") and (now.get("via") != pref or drift) and (pref == "usb" or want_addr):
                    key = f"{pref}:{want_addr}"
                    if key != last:
                        last = key
                        _apply_connection(pref, remember=False)
            except Exception as exc:  # noqa: BLE001 - busy, moving: try again later
                log.info("mount connection keeper: %s", exc)
            time.sleep(10)
    if not os.environ.get("ACAVE_NO_MOUNTLINK"):
        threading.Thread(target=_connection_keeper, name="mount-connection", daemon=True).start()

    @app.get("/api/mountlink")
    async def mountlink_status() -> dict:
        """The mount's network link: which mount (guid), its address, its own park state and status."""
        return mountlink.status()

    @app.post("/api/mountlink/find")
    async def mountlink_find() -> dict:   # discovery + position match (read-only queries)
        return await _run(mountlink.adopt)

    @app.post("/api/mountlink/choose")
    async def mountlink_choose(body: dict) -> dict:   # {"guid": "..."} or {"guid": ""} for none
        try:
            if not body.get("guid"):
                return await _run(mountlink.forget)
            return await _run(lambda: mountlink.choose(str(body["guid"])))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/roof")
    async def roof_status() -> dict:
        """The roll-off roof: settings (never the password), its state and the last error."""
        return roof.status()

    @app.post("/api/roof/settings")
    async def roof_settings(body: dict) -> dict:
        return await _run(lambda: roof.update_settings(body))

    @app.post("/api/roof/open")
    async def roof_open(body: dict) -> dict:
        return await _run(lambda: roof.open(bool(body.get("confirm")), body.get("checked") or None,
                                        str(body.get("password") or "") or None, str(body.get("code") or "")))

    @app.post("/api/roof/close")
    async def roof_close(body: dict) -> dict:
        return await _run(lambda: roof.close_roof(bool(body.get("confirm")), body.get("checked") or None,
                                        str(body.get("password") or "") or None, str(body.get("code") or "")))

    @app.post("/api/roof/stop")
    async def roof_stop() -> dict:
        return await _run(roof.stop)

    @app.post("/api/roof/declare")   # "I see it open / closed" (the user's word; nothing moves)
    async def roof_declare(body: dict) -> dict:
        st = str(body.get("state") or "")
        out = await _run(lambda: roof.declare(st, str(body.get("password") or "") or None))
        try:
            activity.record("roof", f"the user says the roof is {st} (page)", "user")
        except Exception as exc:  # noqa: BLE001 - the record never stops the word
            log.info("roof declare: record: %s", exc)
        return out

    # remote roof Open / Close with the user's factors (roofremote.py). Stop stays /api/roof/stop.
    from .roofremote import RemoteRoof  # noqa: PLC0415
    roofremote = RemoteRoof(cfg.state_dir, roof,
                            record=lambda kind, text, who, **d: activity.record(kind, text, who, **d),
                            alert=lambda title, text, level: notifier.send(title, text, level, force=True),
                            # rain from the rig's own station, the Sun for "is it daytime"
                            station=lambda: weather.station() or {},   # the local station first
                            sun_alt=lambda: float(solar.bodies()["sun"]["alt_deg"]))
    app.state.roofremote = roofremote
    # pictures from the observatory cameras at the start and end of every Home and park
    from .motionpics import MotionPictures  # noqa: PLC0415

    def mp_where() -> dict:
        try:
            m = mount.status()
        except Exception:  # noqa: BLE001
            return {}
        pos = m.get("position") or {}
        return {"pier_side": m.get("pier_side") or pos.get("pier_side"), "alt_deg": pos.get("alt_deg"),
                "az_deg": pos.get("az_deg")}
    motionpics = MotionPictures(cfg.data_dir, lambda: asdict(mount.op), lambda: roofremote.settings.cameras, mp_where,
                                lambda kind, text, who, **d: activity.record(kind, text, who, **d))
    if not os.environ.get("ACAVE_NO_NIGHTWATCH"):
        motionpics.start()
    app.state.motionpics = motionpics

    @app.get("/api/roof/remote")
    async def roof_remote_status() -> dict:
        return roofremote.status()

    @app.post("/api/roof/remote/settings")
    async def roof_remote_settings(body: dict) -> dict:
        try:
            return await _run(lambda: roofremote.update(body))
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/roof/remote/checks")
    async def roof_remote_checks(body: dict) -> dict:   # read-only: what would block, before any factor is typed
        action = "close" if body.get("action") == "close" else "open"
        cs = await _run(lambda: roofremote.checks(action))
        return {"action": action, "checks": cs, "blocking": roofremote.blocking(cs),
                "controller": roofremote.capabilities(roofremote.controller())}

    @app.post("/api/roof/remote/buttons")
    async def roof_remote_buttons() -> dict:   # read-only, each button's state + its one reason
        return {"buttons": await _run(roofremote.buttons), **roofremote.status()}

    @app.post("/api/roof/remote/unlock")
    async def roof_remote_unlock(body: dict) -> dict:   # the password once per 30 min (kept simple)
        try:
            return await _run(lambda: roofremote.unlock(str(body.get("password") or "")))
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc

    @app.post("/api/roof/remote/lock")
    async def roof_remote_lock() -> dict:
        roofremote.lock_now()
        return {"ok": True}

    @app.post("/api/roof/remote/move")
    async def roof_remote_move(body: dict, request: Request) -> dict:
        who = f"you (page, {request.client.host if request.client else '?'})"
        try:
            return await _run(lambda: roofremote.move(str(body.get("action") or ""), str(body.get("password") or ""),
                                                      str(body.get("code") or ""), bool(body.get("seen")),
                                                      body.get("dry_run"), who=who,
                                                      unlock=str(body.get("unlock") or "")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/roof/remote/live/{n}/{path:path}")
    async def roof_remote_live(n: int, path: str, request: Request):
        """A live link for a phone away from home: the camera's live video
        as HLS (H.264 as the camera sends it, no re-encoding; phones play it natively), from the camera bridge,
        passed through the rig so a phone over a VPN sees it. Only the stream's own files; each playlist entry
        carries the page's token on."""
        import re as _re  # noqa: PLC0415
        import urllib.parse as _up  # noqa: PLC0415
        import urllib.request as _u  # noqa: PLC0415
        cams = roofremote.settings.cameras
        if not 0 <= n < len(cams):
            raise HTTPException(404, "no such camera")
        if path not in ("stream.m3u8", "hls/playlist.m3u8", "hls/segment.ts", "hls/segment.m4s", "hls/init.mp4"):
            raise HTTPException(404, "not a stream file")
        cu = _up.urlsplit(str(cams[n]["url"]))
        q = dict(_up.parse_qsl(request.url.query))
        token = q.pop("token", "")
        if path == "stream.m3u8":
            q = {"src": dict(_up.parse_qsl(cu.query)).get("src", "")}
        base = f"{cu.scheme}://{cu.netloc}/api/"
        url = base + path + ("?" + _up.urlencode(q) if q else "")

        def get() -> tuple[bytes, str]:
            with _u.urlopen(url, timeout=20) as r:
                return r.read(20_000_000), r.headers.get("Content-Type", "application/octet-stream")
        try:
            data, ctype = await _run(get)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"camera: {exc}"[:200]) from exc
        if path.endswith(".m3u8") and token:   # the entries inside get the token too (relative URLs, same proxy)
            text = data.decode("utf-8", "replace")
            text = "\n".join(ln if (not ln or ln.startswith("#")) else
                              ln + ("&" if "?" in ln else "?") + "token=" + _up.quote(token) for ln in text.splitlines())
            text = _re.sub(r'URI="([^"]+)"', lambda m: 'URI="' + m.group(1) + ("&" if "?" in m.group(1) else "?")
                           + "token=" + _up.quote(token) + '"', text)
            data = text.encode()
        return Response(data, media_type=ctype, headers={"Cache-Control": "no-store"})

    @app.get("/api/roof/remote/picture")
    async def roof_remote_picture(n: int = 0):
        """The observatory camera pictures for the visual check, through the rig (the page may be over a VPN)."""
        cams = roofremote.settings.cameras
        if not 0 <= n < len(cams):
            raise HTTPException(404, "no such camera")
        import urllib.request as _u  # noqa: PLC0415

        def get() -> bytes:
            with _u.urlopen(cams[n]["url"], timeout=10) as r:
                return r.read(8_000_000)
        try:
            data = await _run(get)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"camera: {exc}"[:200]) from exc
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/remote")
    async def remote_status() -> dict:
        """Remote image storage: settings (never the password), what is copied and waiting, the last error."""
        return remote.status()

    @app.get("/api/guidevideo")
    async def guide_video_status() -> dict:
        """Guide camera recordings (time-lapse videos) and the things seen moving through the field."""
        return await _run(recorder.status)

    @app.post("/api/guidevideo/settings")
    async def guide_video_settings(body: dict) -> dict:
        return await _run(lambda: recorder.update_settings(body))

    @app.post("/api/guidevideo/clip")
    async def guide_video_clip(body: dict) -> dict:  # {"minutes": 3, "fps": 10}: the last minutes, as a video now
        def go() -> dict:
            try:
                minutes, fps = float(body.get("minutes", 3)), body.get("fps")
                fps = int(fps) if fps else None
            except (TypeError, ValueError) as exc:
                raise ConfigError("minutes and fps are numbers") from exc
            return recorder.clip(minutes, fps)
        return await _run(go)

    @app.post("/api/guidevideo/reclassify")
    async def guide_video_reclassify(body: dict) -> dict:
        """Work out again what each kept streak was. Older events (kept before their pointing was) use
        {"ra_hours", "dec_deg"} if given, else where the mount points now."""
        def go() -> dict:
            g = guide
            info = {"exposure_ms": g.exposure_ms, "pixel_scale": g.pixel_scale,
                    "src_width": (g.frame_stats or {}).get("width"),
                    "cal": {k: g.cal_data.get(k) for k in ("xAngle", "yAngle")} if g.cal_data else {}} if g else {}
            point = body if "ra_hours" in body and "dec_deg" in body else (mount.status().get("position") or None)
            return recorder.reclassify(info, point, bool(body.get("only_unknown")), bool(body.get("solve", True)))
        return await _run(go)

    # ---- the gallery: every picture and video, on the Pi or the network drive
    gallery_locks: dict[str, threading.Lock] = {}
    from . import squeeze  # noqa: PLC0415 - files kept losslessly compressed, read transparently

    def gallery_local(rel: str) -> Path:
        """The file itself: on the Pi, else brought back from the network drive into the gallery's cache."""
        p = gallery.local_path(cfg.data_dir, rel)
        if p.is_file():
            return p
        if squeeze.packed_of(p) is not None:   # kept compressed on the rig: its checked plain copy
            return squeeze.plain_path(p)
        packed_rel = next((gallery.clean_rel(rel) + x for x in squeeze.PACKED
                           if gallery.clean_rel(rel) + x in remote.copied()), None)
        if packed_rel and gallery.clean_rel(rel) not in remote.copied():   # only its packed copy is on the NAS
            got = gallery_local(packed_rel)
            return squeeze.plain_path(got) if squeeze.entry(got).get("pack") else got
        copy = gallery.cached(cfg.state_dir, rel, "")
        with gallery_locks.setdefault(rel, threading.Lock()):
            if not copy.is_file():
                size = int((remote.copied().get(gallery.clean_rel(rel)) or {}).get("size") or 0)
                gallery.cache_trim(cfg.state_dir, need=size)
                if gallery.free_space(cfg.state_dir) - size < gallery.KEEP_FREE:
                    raise DeviceError("not enough room on the Pi's card to bring this file back from the network "
                                      "drive: open it there")
                remote.fetch(gallery.clean_rel(rel), copy)
        return copy

    def gallery_call(fn):
        """In the worker: the answer, or why not (an HTTPException raised in there would come out as a 500)."""
        try:
            return 200, fn()
        except ValueError as exc:
            return 400, str(exc)
        except (FileNotFoundError, KeyError):
            return 404, "not found"

    async def gallery_run(fn):
        code, out = await _run(lambda: gallery_call(fn))
        if code != 200:
            raise HTTPException(code, out)
        return out

    @app.get("/api/gallery")
    async def gallery_list(folder: str = "", offset: int = 0, limit: int = 200) -> dict:
        """One folder: sub-folders and files (newest first) from the Pi and the network drive."""
        def signs() -> dict:   # each picture's newest Sign for release state, and its serial
            serials, states, urls = signreqs.signed_paths(), signreqs.state_of(), signreqs.urls_of()
            # a picture staged before the computers reported their Sign for release page (or after the
            # computer restarted, with a new page) gets the computer's current page
            if any(v == "staged" for v in states.values()):
                pages = {c.name: c.sign_url for c in computers.items if c.sign_url}
                for r in signreqs.list():
                    if r["state"] == "staged" and r.get("worker") in pages:
                        urls[r["path"]] = pages[r["worker"]]
            return {k: {"state": v, "serial": serials.get(k, ""), "url": urls.get(k, "")} for k, v in states.items()}
        return await gallery_run(lambda: gallery.listing(
            cfg.data_dir, cfg.state_dir, remote.copied(), folder, max(0, offset), max(1, min(500, limit)),
            signs() if folder.startswith("Objects/") else None))

    # Sign for release: the provenance sidecar and the Gallery's sign action. The page asks;
    # the processing computer (where the signing engine, the catalog and the key are) claims, stages the picture on its
    # own Sign for release page, and reports the serial once the user has confirmed there. Nothing on the rig signs.
    @app.get("/api/sign/requests")
    async def sign_requests() -> dict:
        return {"requests": await _run(signreqs.list)}

    @app.post("/api/sign/requests")
    async def sign_request_new(body: dict) -> dict:
        def go() -> dict:
            try:
                return signreqs.create(str(body.get("path") or ""), str(body.get("who") or "page"),
                                       tier=str(body.get("tier") or "private"))
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        return await _run(go)

    @app.post("/api/sign/requests/{rid}/cancel")
    async def sign_request_cancel(rid: str) -> dict:
        def go() -> dict:
            try:
                return signreqs.cancel(rid)
            except KeyError as exc:
                raise HTTPException(404, "no such request") from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
        return await _run(go)

    @app.post("/api/sign/claim")
    async def sign_claim(body: dict, request: Request) -> dict:
        """The processing computer: the next picture to stage on its Sign for release page, or {"request": null}."""
        comp = getattr(request.state, "computer", None)
        if comp is not None and not comp.enabled:
            return {"request": None, "note": "this computer is switched off on the rig's page"}
        name = comp.name if comp is not None else str(body.get("worker") or "mac")
        url = getattr(comp, "sign_url", "") if comp is not None else ""
        return {"request": await _run(lambda: signreqs.claim(name, url))}

    @app.post("/api/sign/requests/{rid}/file")
    async def sign_release_file(rid: str, request: Request, name: str = "") -> dict:
        """The signing computer sends the signed release copy
        (<stem>_signed.tif, with the drawn signature line and star marks) or its provenance; it is kept in
        Objects/<object>/RELEASE_ASO/ beside the picture, which is never written."""
        async def refuse(code: int, why: str):
            async for _ in request.stream():
                pass
            raise HTTPException(code, why)
        try:
            dest = signreqs.release_path(rid, name)
        except KeyError:
            await refuse(404, "no such request")
        except ValueError as exc:
            await refuse(409, str(exc))
        body = await request.body()
        if not body or len(body) > 600_000_000:
            raise HTTPException(400, "an empty or too large file")

        def write() -> int:
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(body)
            os.replace(tmp, dest)
            return len(body)
        n = await _run(write)
        rel = str(dest.relative_to(cfg.data_dir))
        activity.record("file", f"{dest.name}: signed release copy from the signing computer", "processing computer",
                        file=rel, bytes=n, request=rid)
        return {"ok": True, "file": rel, "bytes": n}

    @app.post("/api/sign/requests/{rid}/attach")
    async def sign_attach(rid: str, body: dict) -> dict:
        """{signed}: the signed copy sent with .../file is the one that goes out (the Gallery and the publish queue)."""
        def go() -> dict:
            try:
                r = signreqs.attach(rid, str(body.get("signed") or ""))
            except KeyError as exc:
                raise HTTPException(404, "no such request") from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            r["publish"] = publishing.set_signed(r["path"], r["signed"])
            log.info("sign for release: %s signed copy %s", r["path"], r["signed"])
            return r
        return await _run(go)

    @app.post("/api/sign/requests/{rid}/finish")
    async def sign_finish(rid: str, body: dict) -> dict:
        """{ok, serial, files, message}: what the user's confirm on the Sign for release page produced."""
        def go() -> dict:
            try:
                r = signreqs.finish(rid, bool(body.get("ok")), str(body.get("serial") or ""), body.get("files") or [],
                                    str(body.get("message") or ""))
            except KeyError as exc:
                raise HTTPException(404, "no such request") from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            log.info("sign for release: %s %s %s", r["path"], r["state"], r.get("serial") or "")
            if r["state"] == "signed":   # signed is the user's yes to publish, in the tier chosen
                try:
                    r["publish"] = publishing.add(r["path"], r.get("tier") or "private", r.get("serial") or "",
                                                  r.get("files") or [], r["id"], r.get("who") or "")
                except ValueError as exc:
                    r["publish_error"] = str(exc)
            return r
        return await _run(go)

    # Publishing: the page's queue, pairing a publishing computer, and that computer's few calls
    def pub_checked(fn, missing: str = "no such picture in the publish queue"):
        def go():
            try:
                return fn()
            except PermissionError as exc:
                raise HTTPException(403, str(exc)) from exc
            except KeyError as exc:
                raise HTTPException(404, missing) from exc
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        return _run(go)

    def publisher(request: Request) -> dict:
        pc = getattr(request.state, "publisher", None)
        if pc is None:
            raise HTTPException(401, "a publishing computer's key is needed")
        return pc

    @app.get("/api/publish")
    async def publish_status() -> dict:
        return publishing.status()

    @app.post("/api/publish/items/{pid}/withdraw")
    async def publish_withdraw(pid: str) -> dict:
        return await pub_checked(lambda: publishing.withdraw(pid))

    @app.post("/api/publish/pairing")
    async def publish_pairing(body: dict) -> dict:
        if body.get("stop"):
            publishing.stop_pairing()
            return publishing.status()
        return publishing.start_pairing()

    @app.delete("/api/publish/computers/{cid}")
    async def publish_remove(cid: str) -> dict:
        return await pub_checked(lambda: (publishing.remove_computer(cid), {"ok": True})[1], "no such publishing computer")

    @app.post("/api/publish/pair")
    async def publish_pair(body: dict) -> dict:
        """The publishing companion's first call (the six-digit code from the page is the proof)."""
        return await pub_checked(lambda: publishing.pair(str(body.get("code") or ""), body))

    @app.post("/api/publish/heartbeat")
    async def publish_heartbeat(body: dict, request: Request) -> dict:
        pc = publisher(request)
        return await pub_checked(lambda: publishing.heartbeat(pc, body))

    @app.post("/api/publish/claim")
    async def publish_claim(request: Request) -> dict:
        pc = publisher(request)
        return await pub_checked(lambda: publishing.claim(pc))

    @app.post("/api/publish/items/{pid}/progress")
    async def publish_progress(pid: str, body: dict, request: Request) -> dict:
        pc = publisher(request)
        return await pub_checked(lambda: publishing.progress(pc, pid, body))

    @app.get("/api/publish/items/{pid}/file")
    async def publish_file(pid: str, request: Request):
        pc = publisher(request)
        rel = await pub_checked(lambda: publishing.file_of(pc, pid))
        return await gallery_file(rel)

    @app.get("/api/publish/items/{pid}/sidecar")
    async def publish_sidecar(pid: str, request: Request):
        pc = publisher(request)
        from .signreq import sidecar_for  # noqa: PLC0415
        rel = await pub_checked(lambda: publishing.file_of(pc, pid))
        side, _ = sidecar_for(cfg.data_dir, rel)
        if not side:
            raise HTTPException(404, "no provenance for this picture")
        return await gallery_file(side)

    @app.post("/api/gallery/event")
    async def gallery_event(body: dict) -> dict:
        """Special events in the gallery (Events/<event>): {event, name, data_b64} saves a finished picture or video;
        {event, copy: [gallery paths]} copies frames and clips already on the Pi into it."""
        import base64  # noqa: PLC0415
        event = str(body.get("event") or "")
        def go() -> dict:
            done = []
            try:
                if body.get("data_b64"):
                    done.append(gallery.save_event_file(cfg.data_dir, event, str(body.get("name") or ""),
                                                        base64.b64decode(body["data_b64"])))
                for rel in body.get("copy") or []:
                    done.append(gallery.copy_into_event(cfg.data_dir, event, str(rel)))
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
            return {"saved": done, "folder": gallery.event_folder(event)}
        return await _run(go)

    event_uploads = gallery.EventUploads(cfg.data_dir)

    @app.post("/api/gallery/event/upload")
    async def gallery_event_upload_start(body: dict) -> dict:
        """A large file into an event, in pieces (16-bit TIFs can be 145 MB): {event, name, size} -> {id,
        chunk_bytes}; then POST each piece to /api/gallery/event/upload/{id}?offset=N, then .../finish."""
        return await gallery_run(lambda: event_uploads.start(str(body.get("event") or ""), str(body.get("name") or ""),
                                                             int(body.get("size") or 0)))

    @app.get("/api/gallery/event/upload/{uid}")
    async def gallery_event_upload_state(uid: str) -> dict:
        return await gallery_run(lambda: {"received": event_uploads.received(uid)})

    @app.post("/api/gallery/event/upload/{uid}")
    async def gallery_event_upload_piece(uid: str, offset: int, request: Request) -> dict:
        data = await request.body()
        return await gallery_run(lambda: event_uploads.piece(uid, offset, data))

    @app.post("/api/gallery/event/upload/{uid}/finish")
    async def gallery_event_upload_finish(uid: str) -> dict:
        saved = await gallery_run(lambda: event_uploads.finish(uid))
        return {"saved": [saved], "folder": saved.rsplit("/", 1)[0]}

    @app.delete("/api/gallery/event/upload/{uid}")
    async def gallery_event_upload_abort(uid: str) -> dict:
        await gallery_run(lambda: event_uploads.abort(uid))
        return {"ok": True}

    @app.get("/api/gallery/info")
    async def gallery_info(path: str) -> dict:
        return await gallery_run(lambda: gallery.info(cfg.data_dir, cfg.state_dir, path))

    @app.get("/api/gallery/thumb")
    async def gallery_thumb(path: str) -> FileResponse:
        def find() -> Path:
            t = gallery.thumb_path(cfg.state_dir, path)
            if t.is_file():
                return t
            p = gallery.local_path(cfg.data_dir, path)
            if gallery.is_tiff(path) and p.is_file():   # a finished TIF: a small JPEG made once and kept
                return gallery.tiff_preview(p, t, gallery.THUMB_W)
            if gallery.kind_of(path) == "image" and p.is_file():
                return p
            raise FileNotFoundError(path)
        p = await gallery_run(find)
        return FileResponse(p, media_type="image/png" if p.suffix == ".png" else "image/jpeg",
                            headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/gallery/view")
    async def gallery_view(path: str) -> FileResponse:
        """The picture at screen size: a FITS frame's preview (made once, kept), an image as it is."""
        def make() -> Path:
            kind = gallery.kind_of(path)
            if gallery.is_tiff(path):   # a 16-bit TIF shown as a screen-size JPEG, made once and kept
                out = gallery.cached(cfg.state_dir, path, ".view.jpg")
                if not out.is_file():
                    gallery.cache_trim(cfg.state_dir, need=3_000_000)
                    gallery.tiff_preview(gallery_local(path), out, 2400)
                return out
            if kind == "image":
                return gallery_local(path)
            if kind != "fits":
                raise ValueError("not a picture")
            out = gallery.cached(cfg.state_dir, path, ".view.jpg")
            if not out.is_file():
                src = gallery_local(path)
                gallery.cache_trim(cfg.state_dir, need=3_000_000)
                out.parent.mkdir(parents=True, exist_ok=True)
                make_preview(src, out, 2400, measure_stars=False)
                release_memory()
            return out
        p = await gallery_run(make)
        return FileResponse(p, media_type="image/png" if p.suffix == ".png" else "image/jpeg")

    @app.get("/api/gallery/video")
    async def gallery_video(path: str) -> FileResponse:
        """A video to play: an MP4 as it is, a SER solar recording as a short MP4 (made once, kept)."""
        def make() -> Path:
            kind = gallery.kind_of(path)
            if kind == "video":
                return gallery_local(path)
            if kind != "ser":
                raise ValueError("not a video")
            out = gallery.cached(cfg.state_dir, path, ".mp4")
            if not out.is_file():
                src = gallery_local(path)
                gallery.cache_trim(cfg.state_dir, need=60_000_000)
                gallery.ser_to_mp4(src, out)
            return out
        p = await gallery_run(make)
        return FileResponse(p, media_type="video/mp4")

    @app.get("/api/gallery/page")
    async def gallery_page(path: str) -> FileResponse:
        """A saved page (a Sun log) to read in the gallery: shown sandboxed, without scripts (gallery.PAGE_CSP)."""
        def local() -> Path:
            if gallery.kind_of(path) != "page":
                raise ValueError("not a page")
            return gallery_local(path)
        p = await gallery_run(local)
        return FileResponse(p, media_type="text/html; charset=utf-8", content_disposition_type="inline",
                            headers={"Content-Security-Policy": gallery.PAGE_CSP, "X-Content-Type-Options": "nosniff",
                                     "Cache-Control": "no-store"})

    @app.get("/api/gallery/file")
    async def gallery_file(path: str, packed: bool = False):
        """The original file, to keep (from the Pi, or brought back from the network drive). A file kept compressed
        (squeeze.py) comes as its original bytes, decoded on the fly and checked against its SHA-256; ``packed``: the
        compressed file itself (.zst / .fits.fz) instead."""
        try:
            local = gallery.local_path(cfg.data_dir, path)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        q = squeeze.packed_of(local) if not local.is_file() else None
        if q is not None and packed:
            return FileResponse(q, filename=q.name, content_disposition_type="attachment")
        if q is not None and squeeze.form_of(q) == "zst":
            f = await _run(lambda: squeeze.open_original(q))

            def chunks():
                with f:
                    while True:
                        b = f.read(1 << 20)
                        if not b:
                            return
                        yield b
            from urllib.parse import quote  # noqa: PLC0415
            name = squeeze.original_name(q.name)
            return StreamingResponse(chunks(), media_type="application/octet-stream",
                                     headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}",
                                              "Content-Length": str(squeeze.original_size(q))})
        p = await gallery_run(lambda: gallery_local(path))
        return FileResponse(p, filename=Path(path).name, content_disposition_type="attachment")

    # ---- touch-up (with crop and adjust angle, as a commercial smart telescope app offers): the page sends a
    # recipe; the rig makes a NEW 16-bit picture <stem>_touch<N>.tif beside the original
    # (never changed) with its recipe in <stem>_touch<N>.touch.json. The AI tools go to a processing computer.
    def touch_done(rec: dict) -> None:
        activity.record("file", f"touch-up saved: {Path(rec['path']).name} ({rec.get('describe', '')})", rec.get("by") or "page",
                        file=rec["path"], source=rec.get("source"))

    touch_jobs = touchup.Jobs(cfg.state_dir, on_done=touch_done)

    @app.post("/api/gallery/touchup")
    async def gallery_touchup(body: dict) -> dict:
        """{path, recipe, who}: make the touched-up picture. Answers {id, where: rig|computer, out}."""
        def go() -> dict:
            rel = gallery.clean_rel(str(body.get("path") or ""))
            if gallery.kind_of(rel) != "image" or not rel.lower().endswith((".tif", ".tiff", ".jpg", ".jpeg", ".png")):
                raise ValueError("only a picture (TIF, JPEG, PNG) can be touched up")
            recipe = touchup.clean_recipe(body.get("recipe"))
            if touchup.is_identity(recipe):
                raise ValueError("nothing is changed yet")
            folder = str(Path(rel).parent)
            if folder in (".", ""):
                raise ValueError("not inside a gallery folder")
            out_dir = gallery.local_path(cfg.data_dir, folder)
            copied = remote.copied()
            taken = {k.rsplit("/", 1)[-1] for k in copied if k.startswith(folder + "/")}
            out_name = touchup.next_name(out_dir, Path(rel).name, taken)
            out_rel = f"{folder}/{out_name}"
            src_local = gallery.local_path(cfg.data_dir, rel)
            on_pi = src_local.is_file()
            if not on_pi and rel not in copied:
                raise FileNotFoundError(rel)
            size = touchup.source_size(src_local) if on_pi else None
            st = src_local.stat() if on_pi else None
            record = {"touchup": 1, "path": out_rel, "source": rel, "recipe": recipe,
                      "describe": touchup.describe(recipe), "by": str(body.get("who") or "page")[:40],
                      "asked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "source_bytes": st.st_size if st else (copied.get(rel) or {}).get("size"),
                      "source_mtime": int(st.st_mtime) if st else (copied.get(rel) or {}).get("mtime"),
                      "source_size": list(size) if size else None}
            if touchup.needs_ai(recipe):   # PixInsight + the AI tools on a processing computer
                j = processing.create_stack("touchup", [rel], {"recipe": recipe, "out_name": out_name,
                                                               "stem": Path(out_name).stem, "record": record},
                                            reason="touch-up from the Gallery")
                activity.record("action", f"touch-up asked of the processing computer: {out_name} ({record['describe']})",
                                record["by"], file=rel, job=j["id"])
                return {"id": j["id"], "where": "computer", "out": out_rel, "state": j["state"]}
            # on the rig: room for the new picture, never eating the install reserve
            need = touchup.free_needed(*(size or (6248, 4176)), recipe)
            out_dir.mkdir(parents=True, exist_ok=True)
            if gallery.free_space(out_dir) - need < gallery.KEEP_FREE:
                raise ValueError(f"not enough room on the rig for the new picture ({need / 1e6:.0f} MB) while keeping "
                                 f"{gallery.KEEP_FREE / 1e9:.0f} GB free: archive older days to the network drive first")
            try:
                j = touch_jobs.start(src_local, out_dir / out_name, recipe, record,
                                     fetch=None if on_pi else (lambda: gallery_local(rel)))
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc
            activity.record("action", f"touch-up started on the rig: {out_name} ({record['describe']})", record["by"], file=rel)
            return {"id": j["id"], "where": "rig", "out": out_rel, "state": j["state"]}
        return await gallery_run(go)

    def touch_target(rel: str, ext: str = ".tif") -> tuple[str, str, str, dict]:
        """(the picture's path, its folder, the new picture's name, the record) for a new version of ``rel``."""
        rel = gallery.clean_rel(rel)
        if gallery.kind_of(rel) != "image" or not rel.lower().endswith((".tif", ".tiff", ".jpg", ".jpeg", ".png")):
            raise ValueError("only a picture (TIF, JPEG, PNG) can be edited")
        folder = str(Path(rel).parent)
        if folder in (".", ""):
            raise ValueError("not inside a gallery folder")
        copied = remote.copied()
        if not gallery.local_path(cfg.data_dir, rel).is_file() and rel not in copied:
            raise FileNotFoundError(rel)
        taken = {k.rsplit("/", 1)[-1] for k in copied if k.startswith(folder + "/")}
        out_name = touchup.next_name(gallery.local_path(cfg.data_dir, folder), Path(rel).name, taken)[:-4] + ext
        return rel, folder, out_name, {"touchup": 1, "path": f"{folder}/{out_name}", "source": rel,
                                       "asked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    @app.post("/api/gallery/edit/computer")
    async def gallery_edit_on_computer(body: dict) -> dict:
        """{path}: open a copy in the processing computer's registered editor (editjob.py); its save comes back as a
        new picture beside the original."""
        def go() -> dict:
            rel, folder, out_name, rec = touch_target(str(body.get("path") or ""))
            stem = Path(out_name).stem
            rec.update(by=str(body.get("who") or "page")[:40])
            j = processing.create_stack("edit", [rel], {"out_stem": stem, "stem": stem, "record": rec},
                                        reason="edit in the registered editor, from the Gallery")
            activity.record("action", f"edit in the processing computer's editor: {Path(rel).name} -> {stem}", rec["by"], file=rel, job=j["id"])
            return {"id": j["id"], "where": "computer", "out": f"{folder}/{out_name}", "state": j["state"]}
        return await gallery_run(go)

    @app.post("/api/gallery/edit/upload")
    async def gallery_edit_upload(body: dict) -> dict:
        """{path, name, size, editor}: an edited version made anywhere, sent in pieces like an event upload (then
        /api/gallery/event/upload/{id}?offset=N and .../finish); saved beside the original as <stem>_touch<N>."""
        def go() -> dict:
            ext = Path(str(body.get("name") or "")).suffix.lower()
            if ext not in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
                raise ValueError("the edited picture must be a TIF, PNG or JPEG")
            rel, folder, out_name, rec = touch_target(str(body.get("path") or ""), ext)
            editor = re.sub(r"[^\w .+()-]", "", str(body.get("editor") or "")).strip()[:60] or "an editor"
            rec.update(describe=f"edited by hand in {editor}", edited_in=editor, where="uploaded from the page",
                       by=str(body.get("who") or "page")[:40], uploaded_name=Path(str(body.get("name"))).name[:120])
            st = event_uploads.start_at(folder, out_name, int(body.get("size") or 0), touch=rec)
            activity.record("action", f"edited version uploading: {out_name} (edited in {editor})", rec["by"], file=rel)
            return st
        return await gallery_run(go)

    @app.get("/api/gallery/touchup/{jid}")
    async def gallery_touchup_status(jid: str) -> dict:
        """How a touch-up is going: the rig's own, or the processing computer's job."""
        try:
            return touch_jobs.get(jid)
        except KeyError:
            pass
        j = next((x for x in processing.status().get("jobs", []) if x.get("id") == jid
                  and x.get("preset") in ("touchup", "edit")), None)
        if j is None:
            raise HTTPException(404, "no such touch-up")
        state = {"queued": "queued", "claimed": "running", "running": "running"}.get(j["state"], j["state"])
        return {"id": jid, "where": "computer", "state": state, "progress": j.get("progress") or 0.0,
                "step": j.get("step") or (("waiting for the processing computer to open it in its editor"
                                           if j["preset"] == "edit" else "waiting for a processing computer that has "
                                           "PixInsight with the AI tools") if j["state"] == "queued" else ""),
                "out": f"{Path(j['files'][0]).parent}/" + ((j.get("written") or [""])[0] or (j.get("params") or {}).get(
                    "out_name") or (j.get("params") or {}).get("out_stem", "") + ".tif"),
                "error": j.get("error") or "", "worker": j.get("worker") or ""}

    @app.get("/api/guidevideo/file")
    async def guide_video_file(path: str, download: bool = False) -> FileResponse:
        p = await _run(lambda: recorder.path_of(path))
        kind = "video/mp4" if p.suffix == ".mp4" else "image/jpeg"
        return FileResponse(p, media_type=kind, filename=p.name if download else None,
                            content_disposition_type="attachment" if download else "inline")

    @app.delete("/api/guidevideo/file")
    async def guide_video_delete(path: str) -> dict:
        return await _run(lambda: recorder.delete(path))

    @app.get("/api/settings/export")
    async def settings_export() -> Response:
        """This rig's settings as one file (no passwords, keys, frames or caches), to set up another rig."""
        from . import settingsxfer  # noqa: PLC0415
        host = socket.gethostname()
        data, _man = await _run(lambda: settingsxfer.export(cfg.state_dir, version=VERSION, host=host))
        name = f"astrocave-settings-{host}-{time.strftime('%Y%m%d-%H%M')}.tar.gz"
        return Response(data, media_type="application/gzip",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/settings/import")
    async def settings_import(request: Request, etc: bool = False) -> dict:
        """Another rig's exported settings (the file itself as the body). Refused while anything runs; the current
        settings are saved first; AstroCave and PHD2 restart afterwards."""
        from . import settingsxfer  # noqa: PLC0415
        if data_busy():
            raise HTTPException(409, "not now: a plan, an exposure or a recording is running")
        body = await request.body()
        try:
            return await _run(lambda: settingsxfer.import_bundle(cfg.state_dir, body, include_etc=etc))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/storage/disks")
    async def storage_disks() -> dict:
        """Disks that can become the data drive (never the system disk), the current one, the last result."""
        from . import diskprep  # noqa: PLC0415

        def look() -> dict:
            try:
                found = diskprep.disks(diskprep.lsblk())
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                found, err = [], str(exc)
            else:
                err = ""
            res = cfg.state_dir / "storage.json"
            try:
                last = json.loads(res.read_text())
            except (OSError, ValueError):
                last = None
            return {"disks": found, "error": err, "drive": data_drive.status(), "last": last,
                    "pending": (cfg.state_dir / "storage.proposed").exists()}
        return await _run(look)

    @app.post("/api/storage/use")
    async def storage_use(body: dict) -> dict:  # {"disk": "/dev/sda", "erase": bool, "confirm": "/dev/sda"}
        from . import diskprep  # noqa: PLC0415
        if data_busy():
            raise HTTPException(409, "not now: a plan, an exposure or a recording is running")

        def ask() -> dict:
            req = {"disk": str(body.get("disk", "")), "erase": bool(body.get("erase")),
                   "confirm": str(body.get("confirm", ""))}
            now = time.time()   # one clock read: two reads could make the request look made after "now" and refuse it
            diskprep.check_request(req, diskprep.lsblk(), now, now)   # refused here already
            f = cfg.state_dir / "storage.proposed"
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(req) + "\n")
            os.replace(tmp, f)
            return {"ok": True, "message": "preparing the disk: the page reconnects when it is done"}
        try:
            return await _run(ask)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/remote/settings")
    async def remote_settings(body: dict) -> dict:
        return await _run(lambda: remote.update_settings(body))

    @app.get("/api/remote/key")
    async def remote_key() -> dict:
        """AstroCave's ssh public key, to add to the target's ~/.ssh/authorized_keys (ssh and sftp targets)."""
        return {"public_key": await _run(remote.public_key)}

    @app.post("/api/remote/test")
    async def remote_test() -> dict:
        return await _run(remote.test)

    @app.post("/api/remote/sync")
    async def remote_sync() -> dict:
        """Copy what is waiting now (otherwise it happens within a minute of each saved frame)."""
        n = await _run(remote.sync_once)
        return {"copied": n, **remote.status()}

    @app.get("/api/wheel/identify")
    async def wheel_identify_status() -> dict:
        """The last filter identification: per slot, the light it lets through and what it probably is."""
        return fid.status()

    @app.post("/api/wheel/identify/start")
    async def wheel_identify_start(body: dict) -> dict:
        """Measure what is in each slot (moves the filter wheel and uses the camera; never the mount)."""
        e = body.get("exposure_s")
        return asdict(await _run(lambda: fid.start(float(e) if e is not None else None)))

    @app.post("/api/wheel/identify/stop")
    async def wheel_identify_stop() -> dict:
        return asdict(await _run(fid.stop))

    @app.post("/api/wheel/default")
    async def wheel_default(body: dict) -> dict:
        slot = body.get("slot")
        return await _run(lambda: wheel.set_default(int(slot) if slot not in (None, "", 0) else None))

    @app.post("/api/wheel/names")
    async def wheel_names(body: NamesBody) -> dict:
        out = await _run(lambda: wheel.rename(body.names))
        await _run(profiles.remember)
        return out

    def need_guide() -> GuideService:
        if guide is None:
            raise HTTPException(409, "guiding is not running in this service")
        return guide

    @app.get("/api/guide")
    async def guide_status() -> dict:
        return guide.status() if guide else {"enabled": False}

    @app.get("/api/guide/history")
    async def guide_history(since: float = 0.0) -> dict:
        """The guide graph's steps and event marks newer than ``since`` (unix seconds)."""
        return guide.history_since(since) if guide else {"steps": [], "marks": [], "pixel_scale": None}

    def phd(fn):
        """Run a PHD2 settings call; PHD2's own refusals become readable 409s."""
        try:
            return fn()
        except AcaveGuideError as exc:
            raise DeviceError(f"PHD2: {exc}") from exc

    def guide_analysis(session: str = "", t0: float = 0.0, t1: float = 0.0) -> dict:
        """The live guiding since the last calibration, or an earlier session of this mount (from PHD2's logs);
        ``t0``/``t1`` (unix s) narrow it to a stretch of the graph."""
        g = need_guide()
        live = None
        if g.connected:
            try:
                live = phd(g.guide_params)
            except DeviceError:
                live = None
        name = mount_name()
        if session:
            s = glogs.session(session, name)
            if s is None:
                raise HTTPException(404, "no such guiding session for this mount")
            steps = [x for x in s["steps"] if (not t0 or x[0] >= t0) and (not t1 or x[0] <= t1)]
            steps, mm = tracked_only(name, steps)
            m = analyse(steps, s["pixel_scale"], s["params"], main_scale(), [], s.get("exposure_ms"))
            m.update(params=s["params"], source={"session": session, **s["summary"]})
            norm = s.get("norm_rates")
        else:
            if live is None:
                raise DeviceError("PHD2 is not connected")
            h = g.history_since(0.0)
            cal = [x[0] for x in h["marks"] if x[1] == "calibrated"]  # older guiding used another calibration
            steps = [x for x in h["steps"] if (not cal or x[0] > cal[-1]) and (not t0 or x[0] >= t0)
                     and (not t1 or x[0] <= t1)][-600:]
            steps, mm = tracked_only(name, steps)
            m = analyse(steps, g.pixel_scale, live, main_scale(), g.durations, g.exposure_ms)
            m["params"] = live
            latest = glogs.sessions(name, days=3, min_frames=0) if name else []
            norm = latest[0].get("norm_rates") if latest else None
        m["rig"] = rig_id()["label"]
        m["live_params"] = live
        m["mount"] = mm
        rate = mm.get("guide_rate") or (mount.telemetry() or {}).get("guide_rate")
        m["calibration"] = calibration_check(norm, rate)
        m = against_live(m, live)
        cc = m["calibration"]
        if cc and cc.get("recalibrate") and m.get("enough"):
            m["verdict"] = {"action": "check", "text": "Recalibrate first: the calibration PHD2 guided with does not "
                            "match the mount (see the mount notes). Setting changes cannot fix that."}
        return m

    def tracked_only(name: str, steps: list[list]) -> tuple[list[list], dict]:
        """Leave out frames taken while the mount slewed or did not track; the mount's tags for the rest."""
        if not steps or not name:
            return steps, {}
        rec = mount_marks(name, steps[0][0], steps[-1][0])
        spans = rec["untracked"]
        keep = [x for x in steps if not any(a <= x[0] <= b for a, b in spans)]
        return keep, {**rec["tags"], "recorded": rec["recorded"], "left_out": len(steps) - len(keep)}

    @app.get("/api/polar")
    async def polar_status(days: float = 14) -> dict:
        """The polar alignment, measured from guiding (night by night): how far the axis is off and what to turn."""
        return await _run(lambda: polar.status(max(1.0, min(days, 60.0))))

    @app.get("/api/polar/align")
    async def polar_align_status(step_deg: float = 25.0, start: str = "auto") -> dict:
        """The plate-solve alignment run, and the RA turns a new run would make (to confirm)."""
        def get() -> dict:
            out = {"run": aligner.status()}
            try:
                out["plan"] = aligner.plan(step_deg, start)
            except (DeviceError, ConfigError) as exc:
                out["plan"] = {"problem": str(exc)}
            return out
        return await _run(get)

    @app.post("/api/polar/align/start")
    async def polar_align_start(body: PolarAlignBody) -> dict:
        """Measure the polar error with three plate solves around the RA axis (turns it: needs confirm)."""
        if mount.locked_by():
            raise HTTPException(409, mount.locked_by())
        await _run(lambda: aligner.start(body.confirm, body.step_deg, body.start))
        return {"run": aligner.status()}

    @app.post("/api/polar/align/stop")
    async def polar_align_stop() -> dict:
        await _run(aligner.stop)
        return {"run": aligner.status()}

    @app.post("/api/polar/realigned")
    async def polar_realigned() -> dict:
        """The mount was moved or aligned again: earlier guiding no longer says anything about it."""
        return await _run(polar.realigned)

    @app.get("/api/guide/sessions")
    async def guide_sessions(days: float = 14) -> dict:
        """This mount's guiding sessions in PHD2's logs (newest first); other mounts' are only counted."""
        def get() -> dict:
            name = mount_name()
            others = {k: v for k, v in glogs.mounts().items() if k.lower() != name.lower()}
            return {"mount": name, "sessions": glogs.sessions(name, days) if name else [], "other_mounts": others}
        return await _run(get)

    @app.get("/api/guide/session")
    async def guide_session(id: str) -> dict:  # noqa: A002 - the query parameter's name
        def get() -> dict | None:
            name = mount_name()
            s = glogs.session(id, name)
            if s is not None and s["steps"]:
                rec = mount_marks(name, s["start"], s["steps"][-1][0])
                s = {**s, "marks": sorted(s["marks"] + rec["marks"], key=lambda m: m[0]), "mount": rec["tags"]}
            return s
        s = await _run(get)
        if s is None:
            raise HTTPException(404, "no such guiding session for this mount")
        return {"steps": s["steps"], "marks": s["marks"], "pixel_scale": s["pixel_scale"], "summary": s["summary"],
                "mount": s.get("mount") or {},
                "columns": ["t", "ra_px", "dec_px", "ra_ms", "dec_ms", "snr", "settling", "limited"]}

    @app.get("/api/subs")
    async def subs(hours: float = 24, target: str = "") -> dict:
        """Saved light frames with how well each was guided (newest first)."""
        return await _run(lambda: cam.quality.recent(hours, target) if cam.quality else {"frames": [], "counts": {}})

    @app.get("/api/guide/params")
    async def guide_params() -> dict:
        return await _run(lambda: phd(need_guide().guide_params))

    @app.post("/api/guide/params")
    async def guide_param_set(body: GuideParamBody) -> dict:
        return await _run(lambda: phd(lambda: need_guide().set_guide_param(body.axis, body.name, body.value)))

    @app.post("/api/guide/dec_mode")
    async def guide_dec_mode(body: DecModeBody) -> dict:
        return await _run(lambda: phd(lambda: need_guide().set_dec_mode(body.mode)))

    @app.get("/api/guide/analysis")
    async def guide_analysis_get(session: str = "", t0: float = 0.0, t1: float = 0.0) -> dict:
        return await _run(lambda: guide_analysis(session, t0, t1))

    @app.post("/api/guide/explain")
    async def guide_explain(session: str = "", t0: float = 0.0, t1: float = 0.0) -> dict:
        """Ask the chosen AI to explain the analysis (in the background; GET /api/guide/explain for the answer)."""
        if explain.get("state") == "running":
            raise HTTPException(409, "the AI is already working on it")
        m = await _run(lambda: guide_analysis(session, t0, t1))
        if not m.get("enough"):
            raise HTTPException(409, f"too few guide frames yet ({m['steps']} of {m['need']})")

        def go() -> None:
            try:
                who, text = ai.ask(explain_prompt(m, m["params"], m["rig"]))
                explain.update({"state": "done", "provider": who, "text": text, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            except DeviceError as exc:
                explain.update({"state": "failed", "error": str(exc)})
        explain.clear()
        explain.update({"state": "running"})
        threading.Thread(target=go, name="ai-explain", daemon=True).start()
        return explain

    @app.get("/api/guide/explain")
    async def guide_explain_get() -> dict:
        return explain

    @app.get("/api/guide/tune")
    async def guide_tune() -> dict:
        return await _run(tuner.status)

    @app.post("/api/guide/tune/start")
    async def guide_tune_start(body: TuneBody) -> dict:
        return await _run(lambda: tuner.start(body.confirm, body.use_ai, body.keep))

    @app.post("/api/guide/tune/stop")
    async def guide_tune_stop() -> dict:
        tuner.stop()
        return await _run(tuner.status)

    @app.post("/api/guide/tune/apply_saved")
    async def guide_tune_apply() -> dict:
        best = await _run(lambda: phd(lambda: tuner.apply_saved("asked")))
        if best is None:
            raise HTTPException(409, "no tuned settings saved for this rig yet (or PHD2 is not connected)")
        return best

    @app.get("/api/ai")
    async def ai_status() -> dict:
        def get() -> dict:
            out = ai.status()
            for k, p in out["providers"].items():
                p["signed_in"] = signin.signed_in(k)
            out["signin"] = signin.status()
            return out
        return await _run(get)

    @app.post("/api/ai/signin")
    async def ai_signin(body: SignInBody) -> dict:
        return await _run(lambda: signin.start(body.provider, body.mode))

    @app.get("/api/ai/signin")
    async def ai_signin_status() -> dict:
        return signin.status()

    @app.post("/api/ai/signin/input")
    async def ai_signin_input(body: SignInInput) -> dict:
        return await _run(lambda: signin.send(body.text))

    @app.post("/api/ai/signin/cancel")
    async def ai_signin_cancel() -> dict:
        await _run(signin.cancel)
        return signin.status()

    @app.post("/api/ai/signout")
    async def ai_signout(body: SignInBody) -> dict:
        await _run(lambda: signin.sign_out(body.provider))
        return {"ok": True}

    @app.post("/api/ai")
    async def ai_set(body: AiBody) -> dict:
        return await _run(lambda: ai.set(body.provider, body.fallback))

    @app.post("/api/guide/view")
    async def guide_view() -> dict:
        if guide:
            guide.keep_viewing()
        guide_cam.keep_live()
        return {"ok": True}

    @app.post("/api/guide/live")
    async def guide_live_direct(body: LiveBody) -> dict:
        """Guide camera straight from INDI (when PHD2 is not capturing with it)."""
        if body.on:
            return await _run(lambda: guide_cam.start_live(body.seconds, body.gain, body.binning))
        guide_cam.stop_live()
        return {"ok": True}

    @app.get("/api/guide/camera.jpg")
    async def guide_camera_frame() -> FileResponse:
        if not guide_cam.preview_file.exists():
            raise HTTPException(404, "no guide camera frame yet")
        return FileResponse(guide_cam.preview_file, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/camera/live")
    async def camera_live(body: LiveBody) -> dict:
        if body.on:
            return await _run(lambda: cam.start_live(body.seconds, body.gain, body.binning))
        cam.stop_live()
        return {"ok": True}

    @app.post("/api/camera/parked-lights")
    async def camera_parked_lights(body: dict) -> dict:
        allow = bool(body.get("allow"))
        cam.lights_when_parked = guide_cam.lights_when_parked = allow
        log.info("light frames while parked: %s (the user)", "allowed" if allow else "paused")
        return {"ok": True, "lights_when_parked": allow}

    @app.post("/api/solar/centre")
    async def solar_centre(body: dict) -> dict:
        if "after_goto" in body or "keep" in body:
            return suncentre.settings(body.get("after_goto"), body.get("keep"))
        if body.get("stop"):
            suncentre.stop()
            return suncentre.status()
        if not solar.active() and not on_moon():
            raise HTTPException(409, "centring the Sun needs solar mode (confirm the solar filter first); "
                                     "on the Moon, go to it with Moon tracking first")
        await _run(lambda: suncentre.start(bool(body.get("confirm")), body.get("exposure_s"), body.get("gain")))
        return suncentre.status()

    @app.post("/api/camera/video")
    async def camera_video(body: VideoBody) -> dict:
        if body.on and suncentre.run.state == "running":   # video would take the camera from centring
            raise HTTPException(409, "centring the Sun: live video can start when it has finished")
        # pressed during a Sun recording, the stream would break on a driver Alert and slow the recording
        if body.on and (why := camera_user()):
            raise HTTPException(409, f"the camera is busy ({why}): live video can start when it has finished")
        if body.on:
            ms, gain, auto, field = body.exposure_ms, body.gain, body.auto, body.field
            if body.display == "prom":
                # prominences live: what the watch's prominence
                # recording uses (the disk exposure x prom_factor, gain 0), the exposure held (auto would pull it
                # back down for the bright disk), the whole Sun
                ms = sunwatch.settings.video_exposure_ms * sunwatch.settings.prom_factor
                gain, auto, field = 0, False, "whole"
            elif auto and solar.active():   # the Sun: start short and let it climb (2 s at gain 100 is far too much)
                ms, gain = min(ms, 1.0), 0 if gain is None else gain
            at = (body.at_x, body.at_y) if body.at_x is not None and body.at_y is not None else None
            return await _run(lambda: video.start(ms, gain, field, body.fps, auto=auto, at=at, display=body.display))
        return await _run(lambda: video.stop(wait=True))

    @app.post("/api/solar/zoom")
    async def solar_zoom(body: dict) -> dict:
        """The live video zoomed onto a sunspot at full resolution (focusing on it by eye): {on: true}
        finds the darkest spot in the live view, or {on: true, at_x, at_y} a place (fractions of the picture);
        {on: false} the whole centre field again. Exposure, gain and auto exposure carry over."""
        v = video.state
        if not v.get("on"):
            raise HTTPException(409, "start the live video first")
        if solarfocus.run.state == "running":
            raise HTTPException(409, "Focus the Sun is running: it zooms by itself")
        gain = v.get("gain")
        if not body.get("on"):
            return await _run(lambda: video.start(float(v["exposure_ms"]), gain, "centre", auto=bool(v.get("auto"))))
        if body.get("at_x") is not None and body.get("at_y") is not None:
            if v.get("field") not in ("centre", "zoom"):   # in the zoom: moved by dragging
                raise HTTPException(409, "pick the place in the centre field")
            spot = {"at_x": float(body["at_x"]), "at_y": float(body["at_y"])}
        else:
            if v.get("field") != "centre":
                raise HTTPException(409, "show the centre field first: the sunspot is looked for there")
            spot = solarfocus.zoom_at()   # a sunspot, else a piece of the limb (not every day has a spot)
            if spot is None:
                raise HTTPException(404, "no Sun found in the live view to zoom onto")
        await _run(lambda: video.start(float(v["exposure_ms"]), gain, "zoom", auto=bool(v.get("auto")),
                                       at=(spot["at_x"], spot["at_y"])))
        return {**video.status(), "spot": spot}

    @app.post("/api/solar/focus")
    async def solar_focus(body: dict) -> dict:
        if body.get("stop"):
            solarfocus.stop()
        else:
            await _run(lambda: solarfocus.start(bool(body.get("confirm"))))
        return solarfocus.status()

    @app.post("/api/solar/focus/settings")
    async def solar_focus_settings(body: dict) -> dict:
        """This rig's Sun focus scan: {"coarse_step": 100, "span": 600, "quiet_moves": true}."""
        try:
            return await _run(lambda: solarfocus.update_settings(body))
        except ConfigError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/solar/focus")
    async def solar_focus_status(live: bool = False) -> dict:
        """``live``: the page's focus window is open (the edge meter runs while it asks). ``solar``: the window shows
        the Sun's focus (else the stars': night autofocus and frames, from the status)."""
        return {**solarfocus.status(live), "solar": solar.active()}

    def picture_north_now() -> dict | None:
        """Which way celestial north points in the picture now: the plate solve's (pier flips allowed for), else the
        Sun centring's own measure (turned half round if the pier side changed since it learned)."""
        # a camera angle adjuster that is not in the right position from the beginning is off for everything
        # afterwards: an old night solve, trusted because the adjuster *said* the same angle, would turn
        # every Sun picture of the day. The Sun's own measure from this session now comes first; a solve is only
        # the fallback, marked unchecked, and one that disagrees with the Sun is reported.
        n = north.now()
        sp = suncentre.picture()
        if sp:
            cur = pier_now()
            add = 180.0 if sp.get("pier") and cur and cur != sp["pier"] else 0.0
            sp = {**sp, "north_deg": (sp["north_deg"] + add) % 360.0, "east_deg": (sp["east_deg"] + add) % 360.0,
                  "pier": cur or sp.get("pier"), "source": "Sun centring"}
        if sp and sp.get("this_session"):
            out = {**sp, "checked": True}
            chk = PictureNorth.check(sp, n) if n else None
            if chk and not chk["mirror_agrees"]:
                # on pier west the mount's "north" nudge can move the scope south, so the Sun's measure reads
                # north reversed (and so mirrored); turned back it lay 4 deg from the SDO-checked solve. A measure
                # that agrees once its north is reversed is used that way.
                rev = {**sp, "north_deg": (sp["north_deg"] + 180.0) % 360.0, "mirrored": not sp.get("mirrored")}
                chk2 = PictureNorth.check(rev, n)
                if chk2 and chk2["agree"]:
                    log.info("picture north: the mount's north nudge is reversed on %s; the Sun's measure turned "
                             "back agrees with the plate solve (%.1f deg)", sp.get("pier"), chk2["north_off_deg"])
                    return {**rev, "checked": True, "north_nudge_reversed": True}
                # a mirror cannot change without new optics: a Sun measure that reads one the solve does not have
                # was taken on a disk partly hidden (e.g. by trees: mirrored, 171 deg off): the solve is used
                log.warning("picture north: the Sun's measure reads the picture %smirrored and the plate solve of %s "
                            "does not: the plate solve is used", "" if sp.get("mirrored") else "not ", n.get("solved_utc"))
                return {**n, "checked": False, "measured_utc": n.get("solved_utc"),
                        "warning": "the Sun's own measure disagreed on the mirror (a part-hidden disk?): the plate "
                                   "solve is used; centre the Sun again in a clear spell"}
            if n:
                if chk and not chk["agree"]:
                    out["solve_off_deg"] = chk["north_off_deg"]
                    log.warning("picture north: the plate solve of %s is %.1f deg from the Sun's own measure (the "
                                "rotator is not where it says?): the Sun's is used", n.get("solved_utc"),
                                chk["north_off_deg"])
            return out
        if n:
            return {**n, "checked": False, "measured_utc": n.get("solved_utc"),
                    "warning": "from a plate solve, not checked on the Sun this session: centre the Sun to check"}
        if sp:
            return {**sp, "checked": False,
                    "warning": "measured in an earlier session (or the rotator has turned since): centre the Sun"}
        return None

    def solar_orientation() -> dict | None:
        """How the page turns Sun pictures solar north up (picturenorth.solar_up), or None while unknown."""
        try:
            return solar_up(picture_north_now(), solar.bodies()["sun"].get("p_deg"))
        except Exception as exc:  # noqa: BLE001 - shown unturned
            log.info("solar orientation: %s", exc)
            return None
    def recording_orientation() -> dict | None:
        """The turn kept with each RECORDING. On some rigs the recordings come out transposed against the
        stills the centring measures on, so an SDO-verified orientation (picture-verified.json) wins for them; a
        centring measure that disagrees with it by more than 10 deg is kept in the sidecar as a warning."""
        try:
            measure = picture_north_now()
            return solar_up(recordings_north(verified_north.for_pier(pier_now()), measure),
                            solar.bodies()["sun"].get("p_deg"))
        except Exception as exc:  # noqa: BLE001 - recorded without a turn rather than not at all
            log.info("recording orientation: %s", exc)
            return None
    solar.orientation = recording_orientation   # kept with each recording

    @app.get("/api/crossings")
    async def crossings_list(hours: float = 12.0) -> dict:
        """What crossed the guide camera's view (and so the main camera's field): name, direction, speed, time, and
        what the crossing guard did. For the Crossings window and the ticker's flash."""
        def rows() -> dict:
            with recorder._lock:   # noqa: SLF001 - a copy of the events under the recorder's own lock
                events = list(recorder.index.get("events", []))
            since = time.time() - max(0.1, min(72.0, hours)) * 3600
            st = crossing.status()
            return {"crossings": crossing_rows(events, crossing.log, since)[:200], "mode": st["settings"]["mode"],
                    "waiting_s": st["waiting_s"]}
        return await _run(rows)

    @app.get("/api/crossguard")
    async def crossguard_status() -> dict:
        """The crossing guard: settings, and what it did (frames ended and taken again, or kept)."""
        return crossing.status()

    @app.post("/api/crossguard/settings")
    async def crossguard_settings(body: dict) -> dict:  # {"mode": "retake"|"keep", "max_retakes", ...}
        return await _run(lambda: crossing.update_settings(body))

    @app.get("/api/solar/orientation")
    async def solar_orientation_status() -> dict:
        """The turn that shows the Sun solar north up, east left."""
        o = await _run(solar_orientation)
        return {"orientation": o, "solar": solar.active(),
                "why": "" if o else "not known yet: centre the Sun (or plate solve once) so the picture's north is known"}

    @app.get("/api/solar/picture-verified")
    async def solar_picture_verified() -> dict:
        """The SDO-verified orientation of the recordings (per pier side), how today's centring
        measure compares with it, and what a recording made now would carry."""
        def build() -> dict:
            pier = pier_now() or None
            rec = verified_north.for_pier(pier)
            measure = picture_north_now()
            return {"saved": verified_north.saved, "pier_side": pier, "in_force": rec,
                    "compare": VerifiedNorth.compare(rec, measure) if rec else None, "measure": measure,
                    "recording_now": recording_orientation()}
        return await _run(build)

    @app.post("/api/solar/picture-verified")
    async def solar_picture_verified_set(body: dict) -> dict:
        """{"pier": "PIER_WEST", "north_deg": 199.7, "mirrored": true, "source": "SDO HMI fit",
        "measured": {"north_deg": 67.6, "mirrored": false} (the centring's measure then; optional), "note": ""};
        or {"pier": ..., "clear": true} / {"clear": true} (all). north_deg: celestial north in the RECORDING's
        picture, degrees clockwise from up (a solar-north-up fit gives it as rotate - P when mirrored, -rotate + P
        when not; orient_fix.py verify works it out)."""
        if body.get("clear"):
            await _run(lambda: verified_north.clear(body.get("pier")))
            return {"ok": True, "saved": verified_north.saved}
        try:
            pier, north_deg = str(body.get("pier") or "").upper(), float(body["north_deg"])
            mirrored, measured = body["mirrored"], body.get("measured")
            if pier not in ("PIER_WEST", "PIER_EAST") or not isinstance(mirrored, bool):
                raise ValueError('pier "PIER_WEST" or "PIER_EAST", and mirrored true or false')
            if measured is not None:
                measured = {"north_deg": float(measured["north_deg"]), "mirrored": bool(measured["mirrored"])}
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, f"bad verified orientation: {exc}") from exc
        rec = await _run(lambda: verified_north.set(pier, north_deg, mirrored, str(body.get("source") or "SDO fit"),
                                                    measured, str(body.get("note") or "")))
        return {"ok": True, "saved": rec}

    UPLOAD_DIRS = re.compile(r"^(Sun/SunLogs|Moon/MoonLogs|Reports/[A-Za-z][A-Za-z0-9 _-]{0,40}|Sun/\d{4}-\d{2}-\d{2})$")
    UPLOAD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _@.,()+-]{0,150}\.(html|tif|tiff|png|jpg|json|csv|txt)$")
    UPLOAD_MAX = 200 * 1024 * 1024

    @app.post("/api/reports/upload")
    async def reports_upload(request: Request, folder: str, name: str) -> dict:
        """A report or a picture made on the processing computer, put on the rig by AstroCave itself (as its own
        user), so the processing computer's tools need no sudo (a copy by sudo can fail every day). ``folder``:
        Sun/SunLogs, Moon/MoonLogs, Reports/<Kind> or Sun/<YYYY-MM-DD> (derived pictures beside the day's
        recordings); ``name``: a plain file name (.html .tif .png .jpg .json .csv .txt). The body is the file. A
        recording (.ser) is never written or replaced this way. Returns the SHA-1 written, for the sender to check."""
        if not UPLOAD_DIRS.match(folder or "") or not UPLOAD_NAME.match(name or "") or "/" in name or ".." in name:
            raise HTTPException(400, "folder must be Sun/SunLogs, Moon/MoonLogs, Reports/<Kind> or Sun/<date>; name a "
                                     "plain .html/.tif/.png/.jpg/.json/.csv/.txt file name")
        data = await request.body()
        if not data or len(data) > UPLOAD_MAX:
            raise HTTPException(400, f"the file must be 1 byte to {UPLOAD_MAX // (1024 * 1024)} MB")

        def write() -> dict:
            d = Path(cfg.data_dir) / folder
            d.mkdir(parents=True, exist_ok=True)
            dest = d / name
            existed = dest.is_file()
            fd, tmp = tempfile.mkstemp(dir=d, prefix=f".{name}.", suffix=".part")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                os.chmod(tmp, 0o644)
                os.replace(tmp, dest)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
            sha = hashlib.sha1(data).hexdigest()
            activity.record("file", f"{folder}/{name} from the processing computer ({len(data) // 1024} KB)", caller(request),
                            folder=folder, name=name, sha1=sha)
            if name.lower().endswith(".html") and not folder.startswith("Sun/2"):   # a report from the processing computer
                from .reportalerts import kind_of  # noqa: PLC0415
                m = re.search(r"\d{4}-\d{2}-\d{2}", name)
                report_alerts.done(kind_of(f"{folder}/{name}"), m[0] if m else "", f"{folder}/{name}",
                                   "Made on the processing computer.", existed)
            return {"ok": True, "path": f"{folder}/{name}", "bytes": len(data), "sha1": sha}
        return await _run(write)

    @app.post("/api/solar/picture-mirror")
    async def solar_picture_mirror(body: dict) -> dict:   # {"mirrored": false}: the rig's picture mirroring by hand
        if not isinstance(body.get("mirrored"), bool):
            raise HTTPException(400, 'send {"mirrored": true} or {"mirrored": false}')
        return await _run(lambda: suncentre.set_mirror(body["mirrored"]))

    @app.get("/api/mount/picture-directions")
    async def picture_directions() -> dict:
        """Where the sky's north and east point in the live picture as the user sees it (degrees
        clockwise from up; x right, y down), and which way each nudge moves the picture. From the Sun/Moon centring's
        test moves on this pier side (by day) or the last plate solve (by night). measured false: neither is known for
        now: offer POST /api/mount/picture-directions/measure (two short moves) rather than guess."""
        def build() -> dict:
            pier = pier_now() or None
            sun, moves = suncentre.picture(), suncentre.nudge_moves()
            # the live video is in the stills' frame; an SDO-verified record keeps the
            # centring's measure (stills' frame) from when it was verified: a check on today's, and a fallback
            ver = verified_north.for_pier(pier)
            ver_still = (ver or {}).get("measured")
            if sun and moves and sun.get("pier") and pier and sun["pier"] == pier and sun.get("this_session"):
                out = {"measured": True, "source": "Sun/Moon centring (test moves)", "north_deg": sun["north_deg"],
                       "east_deg": sun["east_deg"], "mirrored": sun["mirrored"], "pier_side": pier,
                       "measured_utc": sun.get("measured_utc"), "nudge_moves_picture_deg": moves,
                       "north_nudge_reversed": bool(sun.get("north_nudge_reversed"))}
                if ver_still:
                    off = PictureNorth.check({"north_deg": sun["north_deg"], "mirrored": sun["mirrored"]},
                                             ver_still)
                    out["verified_check"] = {"off_deg": off["north_off_deg"], "mirror_agrees": off["mirror_agrees"],
                                             "verified_utc": ver.get("utc")}
                    if abs(off["north_off_deg"]) > 10.0 or not off["mirror_agrees"]:
                        out["warning"] = (f"the centring's directions differ from the SDO-verified ones by "
                                          f"{abs(off['north_off_deg']):.0f} deg: measure again")
                return out
            if ver_still:
                nd = float(ver_still["north_deg"])
                ed = (nd + (90.0 if ver_still["mirrored"] else -90.0)) % 360.0
                mv = {"north": round((nd + 180.0) % 360.0, 1), "south": round(nd % 360.0, 1),
                      "east": round((ed + 180.0) % 360.0, 1), "west": round(ed % 360.0, 1)}
                return {"measured": True, "source": "SDO-verified orientation (the centring's measure then)",
                        "north_deg": nd, "east_deg": round(ed, 1), "mirrored": bool(ver_still["mirrored"]),
                        "pier_side": pier, "measured_utc": ver.get("utc"), "nudge_moves_picture_deg": mv,
                        "north_nudge_reversed": None}
            solve = north.now()
            if solve:
                nd, ed = float(solve["north_deg"]), float(solve["east_deg"])
                # a nudge north moves the scope north: the picture's content moves the other way (south in it)
                mv = {"north": round((nd + 180.0) % 360.0, 1), "south": round(nd % 360.0, 1),
                      "east": round((ed + 180.0) % 360.0, 1), "west": round(ed % 360.0, 1)}
                return {"measured": True, "source": "plate solve", "north_deg": nd, "east_deg": ed,
                        "mirrored": solve["mirrored"], "pier_side": solve.get("pier") or pier,
                        "measured_utc": solve.get("solved_utc"), "nudge_moves_picture_deg": mv,
                        "north_nudge_reversed": None}
            return {"measured": False, "source": "", "north_deg": None, "east_deg": None, "mirrored": None,
                    "pier_side": pier, "measured_utc": None, "nudge_moves_picture_deg": None,
                    "north_nudge_reversed": None,
                    "why": "not measured on this pier side yet: measure (two short moves on the Sun or Moon) or "
                           "plate solve once"}
        return await _run(build)

    @app.post("/api/mount/picture-directions/measure")
    async def picture_directions_measure(body: dict) -> dict:
        """{"confirm": true}: two short moves (north, west, then back) on the Sun or the Moon in
        view, to learn the picture's directions; progress in GET /api/solar/centre (run). At night: plate solve."""
        if not solar.active() and not on_moon():
            raise HTTPException(409, "measuring by two moves needs the Sun (solar mode) or the Moon in view; at night "
                                     "a plate solve gives the directions")
        if video.state["on"]:
            await _run(lambda: video.stop(wait=True))
        run = await _run(lambda: suncentre.measure(bool(body.get("confirm"))))
        return {"ok": True, "run": asdict(run)}

    @app.get("/api/solar/centre")
    async def solar_centre_status() -> dict:
        def status() -> dict:
            st, solve = suncentre.status(), north.now()
            return {**st, "picture_solve": solve, "picture_check": PictureNorth.check(st.get("picture"), solve)}
        return await _run(status)

    @app.get("/api/camera/video/status")
    async def camera_video_status() -> dict:
        return video.status()

    @app.get("/api/camera/video.mjpg")
    async def camera_video_stream(passive: bool = False) -> StreamingResponse:
        """``passive``: a viewer that only looks (the Sun / Moon view) does not count as watching, so it
        never keeps a video running that would otherwise stop: opening that view changes nothing."""
        if not video.state["on"]:
            raise HTTPException(404, "live video is off")

        async def frames():
            seq = -1
            while video.state["on"]:
                if not passive:
                    video.watching()
                seq, jpeg = await asyncio.to_thread(video.wait_frame, seq, 2.0)
                if jpeg:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                           + b"\r\n\r\n" + jpeg + b"\r\n")
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.post("/api/camera/view")
    async def camera_view() -> dict:
        cam.keep_live()
        return {"ok": True}

    @app.get("/api/cameras")
    async def cameras() -> dict:
        return roles.status()

    @app.post("/api/cameras")
    async def cameras_assign(body: RolesBody) -> dict:
        cam.stop_live(wait=True)
        guide_cam.stop_live(wait=True)
        return await _run(lambda: roles.assign(body.main, body.guide))

    @app.get("/api/autofocus")
    async def autofocus_status() -> dict:
        return af.status()

    @app.post("/api/autofocus/start")
    async def autofocus_start() -> dict:
        if flats.running():
            raise HTTPException(409, "flats are being taken: autofocus waits until they are done or stopped")
        run = await _run(af.start)
        return {"ok": True, "run": run.id}

    @app.post("/api/autofocus/stop")
    async def autofocus_stop() -> dict:
        af.cancel()
        return {"ok": True}

    @app.post("/api/autofocus/settings")
    async def autofocus_settings(body: dict) -> dict:
        out = await _run(lambda: af.update_settings(body))
        await _run(profiles.remember)
        return out

    @app.get("/api/guide/live.jpg")
    async def guide_live() -> FileResponse:
        g = need_guide()
        if not g.preview_file.exists():
            raise HTTPException(404, "no guide frame yet")
        age = g.frame_age()   # the picture's time and whether it is stale, for any reader
        return FileResponse(g.preview_file, media_type="image/jpeg",
                            headers={"Cache-Control": "no-store", "X-Frame-Utc": g.frame_utc or "",
                                     "X-Frame-Age-S": "" if age["age_s"] is None else str(age["age_s"]),
                                     "X-Frame-Stale": "1" if age["stale"] else "0"})

    @app.post("/api/guide/exposure")
    async def guide_exposure(body: GuideExposureBody) -> dict:
        await _run(lambda: need_guide().set_exposure(body.ms))
        return {"ok": True}

    @app.post("/api/guide/loop")
    async def guide_loop(body: OnBody) -> dict:
        await _run(lambda: need_guide().loop(body.on))
        return {"ok": True}

    @app.post("/api/guide/guide")
    async def guide_guide(body: OnBody) -> dict:
        await _run(lambda: need_guide().guide(body.on))
        return {"ok": True}

    def site() -> tuple[float, float]:
        dev = mount.device()
        return mount._site(dev)  # noqa: SLF001 - the mount knows the site

    def site_for(lat: float | None, lon: float | None) -> tuple[float, float, str]:
        """The place the sky map shows: given coordinates, else the telescope's site, else the GPS."""
        if lat is not None or lon is not None:
            if lat is None or lon is None or not -90 <= lat <= 90 or not -180 <= lon <= 360:
                raise ConfigError("give both lat (-90..90) and lon (-180..360, east positive)")
            return lat, lon % 360 if lon < 0 else lon, "custom"
        try:
            return (*site(), "telescope")
        except DeviceError:
            pos = gps.position()
            if pos is None:
                raise
            return pos[0], pos[1] % 360, "gps"

    # the forecast map, in the Sky group's
    # Forecast tab. The rig fetches Environment Canada's model maps for a box around the site (rounded: the site
    # itself is never sent), colours them and serves them with an hourly point panel (forecastmap.py)
    from .forecastmap import ForecastMap  # noqa: PLC0415
    fmap = ForecastMap(cfg.state_dir, lambda: site_for(None, None)[:2])
    if not os.environ.get("ACAVE_NO_IDLE_JOBS"):   # never from the tests (they would reach the internet)
        fmap.start()
    app.state.forecastmap = fmap

    @app.get("/api/forecastmap")
    async def forecastmap_info() -> dict:
        return await _run(fmap.info)

    @app.get("/api/forecastmap/point")
    async def forecastmap_point(lat: float | None = None, lon: float | None = None) -> dict:
        return await _run(lambda: fmap.point(lat, lon))

    # the map moved to other parts of the world, with Street/Topo bases: North America frames on
    # demand, the North America outlines (shipped), and street/topo pictures of the view from the cached tiles
    @app.get("/api/forecastmap/wide/{layer}")
    async def forecastmap_wide(layer: str) -> dict:
        return await _run(lambda: fmap.want_wide(layer))

    @app.get("/api/forecastmap/na_outlines.json")
    async def forecastmap_na_outlines() -> FileResponse:
        from .forecastmap import STATIC_FM  # noqa: PLC0415
        return FileResponse(STATIC_FM / "na_outlines.json", media_type="application/json",
                            headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/forecastmap/street.png")
    async def forecastmap_street(style: str, lat0: float, lat1: float, lon0: float, lon1: float, w: int = 900,
                                 h: int = 600) -> Response:
        try:
            b = await _run(lambda: fmap.street(style, lat0, lat1, lon0, lon1, w, h))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - no tiles (offline, refused): the page keeps its own base
            raise HTTPException(502, f"map tiles: {exc}"[:200]) from exc
        return Response(b, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/forecastmap/region.json")
    async def forecastmap_region() -> FileResponse:
        f = fmap.region()
        if f is None:
            raise HTTPException(404, "no map outlines on this rig yet")
        return FileResponse(f, media_type="application/json")

    @app.get("/api/forecastmap/img/{layer}.png")
    async def forecastmap_still(layer: str) -> FileResponse:
        f = fmap.image(layer, None)
        if f is None:
            raise HTTPException(404, "no such picture yet")
        return FileResponse(f, media_type="image/png", headers={"Cache-Control": "no-cache"})

    @app.get("/api/forecastmap/img/{layer}/{when}.png")
    async def forecastmap_frame(layer: str, when: str) -> FileResponse:
        f = fmap.image(layer, when)
        if f is None:
            raise HTTPException(404, "no such frame")
        return FileResponse(f, media_type="image/webp" if f.suffix == ".webp" else "image/png",
                            headers={"Cache-Control": "no-cache"})

    @app.post("/api/forecastmap/refresh")
    async def forecastmap_refresh() -> dict:
        return await _run(fmap.refresh_now)

    @app.post("/api/forecastmap/settings")
    async def forecastmap_settings(body: dict) -> dict:
        return await _run(lambda: fmap.set_enabled(bool(body.get("enabled", True))))

    def when_at(at: str) -> datetime:
        """For planning days or weeks out: ``at`` (UTC, ISO) or now."""
        if not at:
            return astro.now()
        try:
            t = datetime.fromisoformat(at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(400, "at: YYYY-MM-DDTHH:MM:SSZ") from exc
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        if abs((t - astro.now()).total_seconds()) > 2 * 366 * 86400:
            raise HTTPException(400, "at: within two years of now")
        return t

    @app.get("/api/sky/site")
    async def sky_site(lat: float | None = None, lon: float | None = None, comet_mag: float = 13.0,
                       at: str = "") -> dict:
        t = when_at(at)

        def get() -> dict:
            lat_, lon_, source = site_for(lat, lon)
            return sky_at(lat_, lon_, source, comet_mag, t)
        return await _run(get)

    def sky_at(lat: float, lon: float, source: str, comet_mag: float = 13.0, t: datetime | None = None) -> dict:
        t = t or astro.now()
        sra, sdec = astro.sun_radec(t)
        sun_alt, sun_az = astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)
        mo = astro.moon(t)
        m_alt, m_az = astro.altaz(astro.hour_angle(t, lon, mo["ra"]), mo["dec"], lat)
        m_alt -= 0.95 * math.cos(math.radians(m_alt))  # parallax: the Moon sits lower than from Earth's centre
        planets = []
        for name in ("Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"):
            ra, dec = astro.planet_radec(name, t)
            p_alt, p_az = astro.altaz_j2000(ra, dec, t, lat, lon)   # planets: J2000, as the catalogues
            planets.append({"name": name, "ra": round(ra, 4), "dec": round(dec, 3), "alt_deg": round(p_alt, 1),
                            "az_deg": round(p_az, 1)})
        cms = []
        for c in comets.visible(t, max(0.0, min(comet_mag, 20.0))):
            c_alt, c_az = astro.altaz_j2000(c["ra"], c["dec"], t, lat, lon)
            cms.append({**c, "alt_deg": round(c_alt, 1), "az_deg": round(c_az, 1)})
        return {"lat": lat, "lon": lon, "utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "lst_hours": astro.lst_hours(t, lon), "min_alt_deg": cfg.mount.min_goto_alt_deg,
                "sun_avoid_deg": cfg.mount.sun_avoid_deg,
                "sun": {"ra": round(sra, 5), "dec": round(sdec, 4), "alt_deg": round(sun_alt, 1), "az_deg": round(sun_az, 1)},
                "moon": {"ra": round(mo["ra"], 4), "dec": round(mo["dec"], 3), "alt_deg": round(m_alt, 1),
                         "az_deg": round(m_az, 1), "illumination": round(mo["illumination"], 3),
                         "waxing": mo["waxing"]},
                "planets": planets, "comets": cms, "comets_info": comets.status(), "quality": quality.data, "source": source,
                # the local horizon (trees, buildings) belongs to the telescope's place
                "horizon": horizon.points if source == "telescope" else [],
                "horizon_buffer_pct": horizon.buffer_pct if source == "telescope" else 0.0}

    @app.get("/api/sqm")
    async def sqm_status() -> dict:
        return await _run(sqm.status)

    @app.post("/api/sqm/measure")
    async def sqm_measure(body: SqmMeasureBody) -> dict:
        return await _run(lambda: sqm.measure(body.force))

    @app.post("/api/sqm/baseline")
    async def sqm_baseline(body: SqmBaselineBody) -> dict:
        return await _run(lambda: sqm.baseline(body.confirm_cap))

    @app.post("/api/sqm/use")
    async def sqm_use() -> dict:
        return await _run(sqm.use_last)

    @app.post("/api/sqm/settings")
    async def sqm_settings(body: dict) -> dict:
        return await _run(lambda: sqm.update_settings(body))

    @app.post("/api/sky/quality")
    async def sky_quality(body: QualityBody) -> dict:
        try:
            return quality.set(body.sqm, body.bortle, body.note)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/sky/search")
    async def sky_search(q: str = "", limit: int = 20, lat: float | None = None, lon: float | None = None) -> dict:
        def get() -> dict:
            try:
                lat_, lon_, _ = site_for(lat, lon)
            except DeviceError:
                lat_ = lon_ = None
            t = astro.now()
            n = max(1, min(limit, 100))
            out = [brief(o, lat_, lon_, t) for o in catalog.search(q, n)]
            for c in comets.search(q, t, n):   # comets by number or name ("161P", "Hartley", "C/2025 A6")
                c = {**c, "type": "Comet", "common": []}
                if lat_ is not None and lon_ is not None:
                    c["alt_deg"] = round(astro.altaz_j2000(c["ra"], c["dec"], t, lat_, lon_)[0], 1)
                out.append(c)
            return {"results": out}
        return await _run(get)

    @app.get("/api/sky/comet/{cid}")
    async def sky_comet(cid: str, lat: float | None = None, lon: float | None = None, at: str = "") -> dict:
        """A comet now (or at ``at``): position (J2000), brightness, motion, its path over the next two weeks."""
        t0 = when_at(at)

        def get() -> dict:
            t = t0
            d = comets.detail(cid, t)
            if d is None:
                raise HTTPException(404, f"no comet {cid!r} in the MPC orbits")
            lat_, lon_, source = site_for(lat, lon)
            hz = horizon.alt if source == "telescope" else None
            out = {**d, **where(d, lat_, lon_, t, cfg.mount.min_goto_alt_deg, horizon=hz)}
            ra, dec = astro.precess_from_j2000(d["ra"], d["dec"], t)
            out["goto"] = mount.describe_target(ra, dec, d["name"])
            return out
        return await _run(get)

    @app.get("/api/sky/comets")
    async def sky_comets() -> dict:
        return comets.status()

    @app.post("/api/sky/comets/refresh")
    async def sky_comets_refresh() -> dict:
        await _run(lambda: comets.refresh(force=True))
        return comets.status()

    @app.get("/api/sky/object/{oid}")
    async def sky_object(oid: str, lat: float | None = None, lon: float | None = None, at: str = "") -> dict:
        t0 = when_at(at)
        o = catalog.get(oid)
        mine = next((i for i in mytargets.items if i["id"] == oid), None)
        if mine:   # the user's own target: shown like a catalogue object, with its note
            o = {"id": mine["id"], "name": mine["name"], "aliases": [], "common": [], "type": "My target",
                 "ra": mine["ra"], "dec": mine["dec"], "mag": None, "size": None, "con": mine.get("con", "")}
        if o is None:
            raise HTTPException(404, f"no object {oid!r} in the catalogue")

        def get() -> dict:
            lat_, lon_, source = site_for(lat, lon)
            t = t0
            hz = horizon.alt if source == "telescope" else None
            out = {**brief(o, lat_, lon_, t), **where(o, lat_, lon_, t, cfg.mount.min_goto_alt_deg, horizon=hz)}
            ra, dec = astro.precess_from_j2000(o["ra"], o["dec"], astro.now())
            out["goto"] = mount.describe_target(ra, dec, o["name"])
            out["details"] = sky_mod.details(o["ra"], o["dec"], lat_, lon_, t)
            if o.get("more"):
                out["more"] = o["more"]   # OpenNGC: magnitudes, surface brightness, B-V, parallax, ...
            if mine:
                out.update(mine=True, note=mine.get("note", ""), added=mine.get("added"))
            return out
        return await _run(get)

    @app.get("/api/sky/details")
    async def sky_details(ra: float, dec: float, lat: float | None = None, lon: float | None = None,
                          at: str = "") -> dict:
        """Positions and times for any J2000 point (ra in hours): what the object panel shows for a star or a
        sky point."""
        if not (0 <= ra < 24 and -90 <= dec <= 90):
            raise HTTPException(400, "ra 0-24 h, dec -90..90 deg")
        t = when_at(at)
        lat_, lon_, _src = site_for(lat, lon)
        return await _run(lambda: sky_mod.details(ra, dec, lat_, lon_, t))

    deep = DeepStars(index=cfg.state_dir / "deepstars-bright.npy")   # the plate solver's Gaia tiles (/opt/astap)

    @app.get("/api/sky/deepstars")
    async def sky_deepstars(ra: float, dec: float, r: float = 5.0, mag: float = 10.0, min: float = 6.0) -> Response:
        """Stars around (ra, dec) J2000 deg within r deg, min < magnitude <= mag (at most 13), brightest first, as
        little-endian float32 [ra, dec, mag] triples (stage 2 of the fast map). Empty when the rig has
        no star database."""
        if not (0 <= ra <= 360 and -90 <= dec <= 90 and 0 < r <= 90):
            raise HTTPException(400, "ra 0-360, dec -90..90, r 0-90 deg")
        rows = await _run(lambda: deep.query(ra, dec, r, mag, min))
        return Response(rows.astype("<f4").tobytes(), media_type="application/octet-stream",
                        headers={"X-Stars": str(len(rows)), "X-Source": "Gaia DR3 via ASTAP D50" if deep.available else "",
                                 "X-Index": "ready" if deep._bright is not None else ("building" if deep._building else "none"),
                                 "Cache-Control": "max-age=600"})

    @app.get("/api/sky/tonight")
    async def sky_tonight(limit: int = 30, lat: float | None = None, lon: float | None = None, at: str = "") -> dict:
        """Tonight's best: Messier objects, the planets and comets brighter than magnitude 10, ranked by how long
        they are high enough (and above the local horizon) while it is dark; each marked whether it fits the main
        camera's field. ``at``: from that time instead of now (planning ahead)."""
        t0 = when_at(at)

        def get() -> dict:
            la, lo, source = site_for(lat, lon)
            hz = horizon.alt if source == "telescope" else None
            t = t0
            dark = dark_mask(la, lo, t)
            try:
                field = main_field_deg()
            except Exception:  # noqa: BLE001 - no camera or optics yet: no fit marks
                field = None

            def fit(size_arcmin) -> str:
                if not field or not isinstance(size_arcmin, (int, float)) or size_arcmin <= 0:
                    return ""
                return "fits" if size_arcmin / 60 <= field * 0.85 else "larger"

            def tonight(o: dict) -> dict | None:
                w = where(o, la, lo, t, cfg.mount.min_goto_alt_deg, dark, horizon=hz)
                if w["dark_hours_above_limit"] > 0 or w["alt_deg"] >= cfg.mount.min_goto_alt_deg:
                    return {"dark_hours": w["dark_hours_above_limit"], "max_alt_deg": w["max_alt_deg"],
                            "highest_utc": w["highest_utc"], "alt_deg": w["alt_deg"], "az_deg": w["az_deg"]}
                return None

            rows = []
            for o in catalog.objects:
                if not o["name"].startswith("M "):
                    continue
                w = tonight(o)
                if w:
                    rows.append({**brief(o, la, lo, t), **w, "kind": "deep sky", "fit": fit(o.get("size"))})
            for name in ("Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"):
                ra, dec = astro.planet_radec(name, t)
                w = tonight({"ra": ra, "dec": dec})
                if w and w["dark_hours"] > 0:
                    rows.append({"id": "planet:" + name, "name": name, "type": "planet", "common": [], "mag": None,
                                 "ra": round(ra, 4), "dec": round(dec, 3), **w, "kind": "planet", "fit": "fits"})
            try:
                bright = comets.visible(t, 10.0)
            except Exception:  # noqa: BLE001 - comet orbits not loaded yet
                bright = []
            for c in bright:
                w = tonight(c)
                if w and w["dark_hours"] > 0:
                    rows.append({"id": c["id"], "name": c["name"], "type": "comet", "common": [], "mag": c["mag"],
                                 "ra": c["ra"], "dec": c["dec"], **w, "kind": "comet", "fit": ""})
            rows.sort(key=lambda r: (-r["dark_hours"], -r["alt_deg"]))
            return {"objects": rows[: max(1, min(limit, 140))], "field_deg": field}
        return await _run(get)

    def _then_recheck(out):
        """A horizon line lowered while the Sun watch waits in place counts at once."""
        try:
            sunwatch.recheck_early()
        except Exception as exc:  # noqa: BLE001 - the change itself stands
            log.debug("sun watch recheck after a horizon change: %s", exc)
        return out

    @app.get("/api/sky/horizon")
    async def sky_horizon() -> dict:
        return await _run(lambda: {**horizon.status(), "scan": hscan.status(), "suggestions": hlearn.open()})

    @app.post("/api/sky/horizon/suggestions/{gid}/apply")
    async def sky_horizon_suggestion_apply(gid: str) -> dict:
        return await _run(lambda: _then_recheck(hlearn.apply(gid)))

    @app.get("/api/sky/horizon/suggestions/{gid}/picture.jpg")
    async def sky_horizon_suggestion_picture(gid: str) -> FileResponse:
        """The picture a horizon suggestion rests on, to check by eye before applying it."""
        f = hlearn.picture_file(gid) if gid.isalnum() else None
        if f is None:
            raise HTTPException(404, "no picture kept for that suggestion")
        return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/sky/horizon/suggestions/{gid}/dismiss")
    async def sky_horizon_suggestion_dismiss(gid: str) -> dict:
        return await _run(lambda: hlearn.dismiss(gid))

    @app.post("/api/sky/horizon/measured")
    async def sky_horizon_measured(body: dict) -> dict:
        """{"measured": true|false|null}: whether this site's line was measured for this rig.
        Only a measured line may call a dim Sun "trees" or refuse a Sun Go To. null: judged from its source again."""
        v = body.get("measured")
        if v is not None and not isinstance(v, bool):
            raise HTTPException(400, 'send {"measured": true}, {"measured": false} or {"measured": null}')
        return await _run(lambda: horizon.set_measured_here(v))

    @app.post("/api/sky/horizon")
    async def sky_horizon_set(body: dict) -> dict:
        return await _run(lambda: _then_recheck(horizon.set(body.get("points", []),
                                                             str(body.get("source", "edited")))))

    @app.post("/api/sky/horizon/buffer")
    async def sky_horizon_buffer(body: dict) -> dict:  # {"pct": -15..15}: move the line down / up
        def go() -> dict:
            try:
                pct = float(body.get("pct", 0))
            except (TypeError, ValueError) as exc:
                raise ConfigError("the buffer is a number of per cent") from exc
            return _then_recheck(horizon.set_buffer(pct))
        return await _run(go)

    @app.post("/api/sky/horizon/sites/{site_id}/rename")
    async def sky_horizon_rename(site_id: str, body: dict) -> dict:
        return await _run(lambda: horizon.rename(site_id, str(body.get("name", ""))))

    @app.post("/api/sky/horizon/sites/{site_id}/reset")
    async def sky_horizon_reset(site_id: str) -> dict:
        return await _run(lambda: horizon.reset(site_id))

    @app.delete("/api/sky/horizon/sites/{site_id}")
    async def sky_horizon_delete(site_id: str) -> dict:
        return await _run(lambda: horizon.delete(site_id))

    @app.get("/api/sky/horizon/export")
    async def sky_horizon_export(format: str = "hrz", site: str = "") -> Response:  # noqa: A002 - query name
        text, name = await _run(lambda: horizon.export(site or None, format))
        return Response(text, media_type="text/plain; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/sky/horizon/import")
    async def sky_horizon_import(body: dict) -> dict:  # {"text": "<horizon file>", "name": "file name"}
        return await _run(lambda: horizon.set(parse_horizon_text(str(body.get("text", ""))),
                                              f"imported {str(body.get('name', 'file'))[:60]}"))

    @app.post("/api/sky/horizon/scan")
    async def sky_horizon_scan(body: dict) -> dict:  # {"confirm": true, "settings": {...}}
        run = await _run(lambda: hscan.start(body.get("settings") or {}, bool(body.get("confirm")),
                                             resume=bool(body.get("resume"))))
        return {"ok": True, "run": run.id}

    @app.post("/api/sky/horizon/scan/discard")
    async def sky_horizon_scan_discard() -> dict:
        return hscan.discard()

    @app.post("/api/sky/horizon/scan/stop")
    async def sky_horizon_scan_stop() -> dict:
        hscan.cancel()
        return {"ok": True}

    @app.post("/api/sky/horizon/scan/apply")
    async def sky_horizon_scan_apply() -> dict:
        return await _run(hscan.apply)

    @app.get("/api/traffic")
    async def traffic_sky(lat: float | None = None, lon: float | None = None) -> dict:
        """Satellites and aircraft above the horizon now, for the sky map (seen from lat/lon when the map
        shows another place)."""
        def get() -> dict:
            if lat is None and lon is None:
                return traffic.sky()
            lat_, lon_, _ = site_for(lat, lon)
            return traffic.sky(lat_, lon_)
        return await _run(get)

    @app.post("/api/traffic/spacetrack")
    async def traffic_spacetrack(body: dict) -> dict:
        """{identity, password}: the Space-Track login for satellite lists when CelesTrak does not answer (both empty:
        forget it). Kept on the Pi only and never sent back."""
        try:
            return await _run(lambda: traffic.set_spacetrack(str(body.get("identity") or ""),
                                                             str(body.get("password") or "")))
        except ConfigError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/ticker")
    async def ticker_items() -> dict:
        """What is coming: crossings of the field, the meridian flip, the sequence's end, moon and twilight."""
        return await _run(ticker.items)

    @app.get("/api/traffic/check")
    async def traffic_check(seconds: float = 120.0) -> dict:
        """What will cross the camera's field in the next ``seconds``."""
        found = await _run(lambda: traffic.crossings(max(1.0, min(seconds, 1800.0))))
        return {"found": found, **traffic.last_check}

    @app.post("/api/traffic/settings")
    async def traffic_settings(body: dict) -> dict:
        return await _run(lambda: traffic.update_settings(body))

    @app.post("/api/traffic/refresh")
    async def traffic_refresh() -> dict:
        await _run(lambda: traffic.load_tles(force=True))
        return traffic.status()

    @app.get("/api/weather")
    async def weather_forecast(hours: int = 48) -> dict:
        def get() -> dict:
            weather.refresh()
            return {**weather.status(), "hours": weather.hours(max(1, min(hours, 72))), "tonight": weather.summary()}
        return await _run(get)

    @app.post("/api/weather/settings")
    async def weather_settings(body: dict) -> dict:
        return await _run(lambda: weather.update_settings(body))

    @app.post("/api/weather/refresh")
    async def weather_refresh() -> dict:
        await _run(lambda: weather.refresh(force=True))
        return weather.status()

    @app.get("/api/weather/site")
    async def weather_site(request: Request) -> dict:
        """The site rounded to the forecast grid, for the processing computer on the local network only."""
        from .netguard import is_local  # noqa: PLC0415
        if not is_local(request.client.host if request.client else ""):
            raise HTTPException(403, "local network only")
        try:
            return weather.grid_site()
        except DeviceError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/weather/astro")
    async def weather_astro(body: dict) -> dict:
        """Environment Canada's seeing and transparency for this site (0-5), from the processing computer."""
        try:
            return weather.set_astro(body)
        except ConfigError as exc:
            raise HTTPException(400, str(exc)) from exc

    # a weather station with a "custom server" upload pushes here, on the
    # local network only. Outside /api/ (a station cannot send a token); refused unless the weather settings say
    # "push", the sender is local and, when set, is the station's own address.
    async def station_push(request: Request, protocol: str) -> Response:
        fields = dict(request.query_params)
        if request.method == "POST":   # an url-encoded form body, read without a form library
            import urllib.parse as _up  # noqa: PLC0415
            body = (await request.body())[:20000].decode("utf-8", "replace")
            fields.update({k: v[0] for k, v in _up.parse_qs(body).items() if v})
        sender = request.client.host if request.client else ""
        try:
            weather.receive(fields, sender, protocol)
        except ConfigError as exc:
            log.info("station push refused from %s: %s", sender, exc)
            return Response("refused\n", status_code=403, media_type="text/plain")
        return Response("success\n", media_type="text/plain")

    @app.post("/data/report/")
    @app.post("/data/report")
    async def station_push_ecowitt(request: Request) -> Response:
        return await station_push(request, "Ecowitt")

    @app.get("/weatherstation/updateweatherstation.php")
    @app.post("/weatherstation/updateweatherstation.php")
    async def station_push_wu(request: Request) -> Response:
        return await station_push(request, "Wunderground")

    @app.get("/api/optics")
    async def optics_get() -> dict:
        return await _run(lambda: optics.status(centerer.last_scale, cam_pixel_um(), centerer.last_scale_utc))

    @app.post("/api/optics")
    async def optics_set(body: dict) -> dict:
        out = await _run(lambda: optics.update(body))
        await _run(profiles.remember)
        return out

    @app.get("/api/profiles")
    async def profiles_get() -> dict:
        return profiles.status()

    @app.post("/api/profiles/{camera}")
    async def profiles_set(camera: str, body: dict) -> dict:
        return await _run(lambda: profiles.set_profile(camera, body))

    @app.get("/api/traffic/sat")
    async def traffic_sat(name: str) -> dict:
        """One satellite now and the part of its pass that is inside the safe sky (for Track)."""
        return await _run(lambda: sattrack.pass_info(name))

    @app.post("/api/sattrack/start")
    async def sattrack_start(body: dict) -> dict:
        run = await _run(lambda: sattrack.start(str(body.get("name", "")), bool(body.get("confirm"))))
        return {"ok": True, "name": run.name}

    @app.get("/api/traffic/passes")
    async def traffic_passes(hours: float = 12.0, min_alt: float = 10.0) -> dict:
        """Visible satellite passes coming up (sunlit, dark sky, above min_alt)."""
        ps = await _run(lambda: sattrack.passes(max(0.5, min(hours, 48.0)), max(0.0, min(min_alt, 80.0))))
        return {"passes": ps[:200]}

    @app.post("/api/crossings/add")
    async def crossings_add(body: dict) -> dict:
        """A satellite caught by hand or by an earlier tracker run, into the crossings list: {name, utc, picture_b64?,
        clip_b64?} (a JPEG and an MP4, up to 20 MB). Speed and direction come from its orbit when it is loaded."""
        import base64  # noqa: PLC0415
        name, utc = str(body.get("name") or ""), str(body.get("utc") or "")
        try:
            t = datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise HTTPException(400, "utc as 2026-11-02T09:25:51Z") from exc
        pic = base64.b64decode(body["picture_b64"]) if body.get("picture_b64") else None
        clip = base64.b64decode(body["clip_b64"]) if body.get("clip_b64") else None
        if not name or len(pic or b"") + len(clip or b"") > 20_000_000:
            raise HTTPException(400, "a name, and a picture and clip up to 20 MB")
        if pic is not None and pic[:2] != b"\xff\xd8":
            raise HTTPException(400, "the picture must be a JPEG")
        def go() -> dict:
            try:
                sp, pa = sattrack.catch_info(name, t)
            except Exception:  # noqa: BLE001 - listed without them
                sp = pa = None
            return recorder.add_catch(name, t.timestamp(), norad_of(name), sp, pa, pic, clip,
                                      source=str(body.get("source") or "added"))
        return {"event": await _run(go)}

    @app.post("/api/sattrack/settings")
    async def sattrack_settings(body: dict) -> dict:
        return await _run(lambda: sattrack.update_settings(body))

    @app.post("/api/sattrack/stop")
    async def sattrack_stop() -> dict:
        await _run(sattrack.stop)
        return {"ok": True}

    @app.get("/api/nightplan")
    async def night_plan(date: str = "") -> dict:
        """The Night Planner for a local date (YYYY-MM-DD; default tonight)."""
        import datetime as _dt  # noqa: PLC0415
        try:
            day = _dt.date.fromisoformat(date) if date else None
        except ValueError as exc:
            raise HTTPException(400, "date must be YYYY-MM-DD") from exc
        return await _run(lambda: nightplan.plan(day))

    @app.post("/api/nightplan/settings")
    async def night_plan_settings(body: dict) -> dict:
        return await _run(lambda: nightplan.update_settings(body))

    @app.get("/api/gps")
    async def gps_status() -> dict:
        """Everything the GPS knows: the fix and its error estimates, every satellite, the receiver, time sync."""
        return await _run(lambda: gps.status(detail=True))

    @app.post("/api/gps/mount-site")
    async def gps_to_mount(body: HomeBody) -> dict:
        """Copy the GPS position to the mount's site (GEOGRAPHIC_COORD): a setting, never motion."""
        if not body.confirm:
            raise HTTPException(400, "changing the mount's site needs confirming")
        f = gps.fix if gps.position() is not None else None
        if not f:
            raise HTTPException(409, f"no GPS fix ({gps.error or 'waiting for satellites'})")
        elev = float(f["alt_m"]) if isinstance(f.get("alt_m"), (int, float)) else 0.0

        def send() -> None:
            dev = mount.device()
            hub.call(lambda c: c.set(dev, "GEOGRAPHIC_COORD", {"LAT": f["lat"], "LONG": f["lon"] % 360, "ELEV": elev},
                                     timeout=cfg.devices.indi.timeout))
        await _run(send)
        log.info("mount site set from GPS: lat %.5f lon %.5f elev %.0f m", f["lat"], f["lon"], elev)
        return {"ok": True, "lat": f["lat"], "lon": f["lon"] % 360, "elev_m": elev}

    @app.get("/api/launches")
    async def launch_list(days: float = 30.0) -> dict:
        items = await _run(lambda: launches.upcoming(max(0.1, min(days, 60.0))))
        return {"launches": items, **launches.status()}

    @app.get("/api/sky/map-objects")
    async def sky_map_objects() -> JSONResponse:
        return JSONResponse(catalog.map_objects(), headers={"Cache-Control": "max-age=86400"})

    @app.get("/sky/{name}")
    async def sky_file(name: str) -> FileResponse:
        types = {"stars.json": "application/json", "lines.json": "application/json", "labels.json": "application/json",
                 "mw.json": "application/json", "sky_4k.jpg": "image/jpeg", "sky_8k.jpg": "image/jpeg"}
        if name not in types:
            raise HTTPException(404, "no such sky file")
        return FileResponse(STATIC / "sky" / name, media_type=types[name],
                            headers={"Cache-Control": "max-age=604800"})

    @app.get("/brand/{name}")
    async def brand_file(name: str) -> FileResponse:
        """The AstroCave logo (the star disc with the Milky Way, Orion and the chrome AC)."""
        if name not in {"astrocave-mark-32.png", "astrocave-mark-64.png", "astrocave-mark-180.png", "astrocave-mark-192.png",
                        "astrocave-mark-512.png"}:
            raise HTTPException(404, "no such file")
        return FileResponse(STATIC / "brand" / name, media_type="image/png", headers={"Cache-Control": "max-age=604800"})

    @app.get("/favicon.ico")
    async def favicon() -> FileResponse:
        return FileResponse(STATIC / "brand" / "astrocave-mark-32.png", media_type="image/png",
                            headers={"Cache-Control": "max-age=604800"})

    @app.get("/klu/arabesque.m4a")
    async def klu_music() -> FileResponse:
        """Debussy, Arabesque No. 1 (Patrizia Prati, CC BY-SA 4.0): the opening, for the Easter egg."""
        return FileResponse(STATIC / "klu" / "arabesque.m4a", media_type="audio/mp4",
                            headers={"Cache-Control": "max-age=604800"})

    @app.get("/klu/music/{name}")
    async def gallery_music(name: str) -> FileResponse:
        """The gallery's music (static/klu/music: freely licensed recordings, credited in music.json)."""
        if not re.fullmatch(r"\d{2,3}\.m4a|music\.json", name):
            raise HTTPException(404, "not found")
        p = musicpack.path(name) or STATIC / "klu" / "music" / name   # the rig's own copy, else any shipped one
        if not p.is_file():
            raise HTTPException(404, "not found")
        # the list is checked on every load (or new pieces could stay unheard for days); the pieces never change
        return FileResponse(p, media_type="application/json" if name.endswith(".json") else "audio/mp4",
                            headers={"Cache-Control": "no-cache" if name.endswith(".json") else "max-age=604800"})

    @app.get("/api/music")
    async def music_status() -> dict:
        """The music pack on this rig: pieces, hours, and a sync under way."""
        return musicpack.status()

    @app.post("/api/music/sync")
    async def music_sync() -> dict:
        return await _run(musicpack.sync)

    @app.get("/api/klu")
    async def klu_status() -> dict:
        """Keep Looking Up: tonight from this sky, alerts worth going out for, the picture of the day, the news."""
        return await _run(klu.status)

    @app.post("/api/klu/say")
    async def klu_say(body: dict) -> Response:
        """The Easter egg's narration from its pieces recorded ahead (404: a piece missing; the page speaks it)."""
        parts = body.get("parts")
        if isinstance(parts, list) and parts:   # the pieces from the card ("say"): each recorded once
            audio = await _run(lambda: narrator.say_parts([str(p) for p in parts]))
        else:
            audio = await _run(lambda: narrator.say(str(body.get("text", ""))))
        if not audio:
            raise HTTPException(404, narrator.error or "no narrator voice set")
        return Response(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/klu/voice")
    async def klu_voice() -> dict:
        return narrator.status()

    @app.post("/api/klu/voice")
    async def klu_voice_set(body: dict) -> dict:
        """{treatment?, voice?, model?}: the finish; without a voice pack, which voice pieces sent in are named for.
        No speech-service key on the Pi: one sent is refused, not stored."""
        if body.get("api_key"):
            raise HTTPException(400, "the Pi keeps no speech-service key: the narration is recorded ahead on another "
                                     "computer and comes with updates")
        try:
            return await _run(lambda: narrator.configure(body.get("voice"), body.get("model"), body.get("treatment")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/klu/egg")
    async def klu_egg(pick: str) -> dict:
        """Is what was just picked on the sky map something the show would have covered tonight?"""
        highlight = await _run(klu.active_highlight)
        if highlight:   # the month's featured event (it came with the update): tonight's surprise, whatever was picked
            return {"egg": True, "card": highlight}
        card = await _run(lambda: klu.egg(pick[:200]))
        if card:   # the words as recorded ahead (9 pm of this night), so a voice recorded ahead has every piece
            say = await _run(lambda: klu.night_say(pick[:200]))
            card["say"] = say or spoken(card, datetime.now().astimezone().date())
        return {"egg": bool(card), "card": card}

    @app.post("/api/klu/prerecord")
    async def klu_prerecord(body: dict) -> dict:
        """{days (1-366, default 120), dry_run (default true)}: count, or record ahead, the narration pieces of every
        surprise of the coming nights against what this Pi has (the recording itself is done on another computer)."""
        days = max(1, min(KLU_MAX_DAYS, int(body.get("days") or 120)))
        dry = body.get("dry_run", True) is not False
        if narrator.ahead.get("state") in ("working out", "recording"):
            raise HTTPException(409, "already recording ahead")
        narrator.ahead = {"state": "working out", "days": days}

        def job() -> None:
            try:
                narrator.prerecord(klu.cards_ahead(days), dry_run=dry)
            except Exception as exc:  # noqa: BLE001 - reported in the status
                log.exception("Keep Looking Up: recording ahead")
                narrator.ahead = {"state": "failed", "error": str(exc)[:200]}
        threading.Thread(target=job, name="klu-prerecord", daemon=True).start()
        return narrator.ahead

    @app.get("/api/klu/prerecord")
    async def klu_prerecord_status() -> dict:
        return narrator.ahead

    klu_wanted: set[str] = set()   # the piece files the last listing asked for: only those are accepted
    KLU_MAX_DAYS = 366   # a year ahead

    @app.get("/api/klu/pieces")
    async def klu_pieces(days: int = 120) -> dict:
        """Every narration piece the coming nights need, with the file name it is kept under for the voice and model
        set now: for recording them elsewhere (e.g. in the user's own voice) and sending them back."""
        days = max(1, min(KLU_MAX_DAYS, int(days)))
        got = await _run(lambda: narrator.pieces(klu.cards_ahead(days),
                                                 [t for h in klu.highlights() for t in h.get("say", [])]))
        klu_wanted.clear()
        klu_wanted.update(p["name"] for p in got)
        return {"voice": narrator.settings["voice"], "model": narrator.settings["model"], "days": days,
                "pieces": got, "missing": sum(not p["have"] for p in got)}

    @app.get("/api/klu/parts/{name}")
    async def klu_part_get(name: str) -> FileResponse:
        """One kept piece (MP3): to copy the pieces one Pi recorded to another with the same narrator voice."""
        if not re.fullmatch(r"[0-9a-f]{24}\.mp3", name):
            raise HTTPException(404, "not found")
        p = narrator.parts / name
        if not p.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(p, media_type="audio/mpeg")

    @app.put("/api/klu/parts/{name}")
    async def klu_part_upload(name: str, request: Request) -> dict:
        """One piece recorded elsewhere (MP3 body), kept under the name the listing gave it."""
        audio = await request.body()
        try:
            await _run(lambda: narrator.keep_part(name, audio, klu_wanted))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "name": name, "bytes": len(audio)}

    @app.post("/api/klu/history")
    async def klu_remember(body: dict) -> dict:
        """{card, text}: keep a surprise the page just showed, for the history."""
        card = body.get("card")
        if not isinstance(card, dict) or not str(card.get("title") or "").strip():
            raise HTTPException(400, "a card with a title is needed")
        return await _run(lambda: klu.remember(card, str(body.get("text") or "")))

    @app.get("/api/klu/history")
    async def klu_history() -> list[dict]:
        return klu.history()

    @app.get("/api/health")
    async def health_status() -> dict:
        return health.status() if health else {"enabled": False, "problems": [], "alarms": []}

    @app.post("/api/health/mute")
    async def health_mute(body: dict) -> dict:  # {"what": "pi_power", "mute": true|false}
        """Mute a warning on this rig (every warning has a suppressor option)."""
        if not health:
            raise HTTPException(409, "the health monitor is off")
        try:
            return health.mute(str(body.get("what") or ""), bool(body.get("mute", True)))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/setup")
    async def setup_status() -> dict:
        return await _run(lambda: setup.status(auth.password_set))

    @app.get("/api/setup/drivers")
    async def setup_drivers() -> dict:
        return {"drivers": await _run(setup.drivers)}

    @app.post("/api/setup/gear")
    async def setup_gear(body: SetupGearBody) -> dict:
        choices: dict = {"roles": body.roles}
        if body.powerbox is not None:
            choices["powerbox"] = body.powerbox
        return await _run(lambda: setup.propose(choices))

    @app.post("/api/setup/site")
    async def setup_site(body: SetupSiteBody) -> dict:
        return await _run(lambda: setup.set_site(body.lat, body.lon, body.elev_m, body.from_gps))

    @app.post("/api/setup/password")
    async def setup_password(body: PasswordBody) -> dict:
        await _run(lambda: auth.set_password(body.password))
        return {"password_set": auth.password_set}

    @app.post("/api/setup/done")
    async def setup_done() -> dict:
        return await _run(setup.finish)

    @app.get("/api/features")
    async def features_get() -> dict:
        return await _run(features.status)

    @app.post("/api/features")
    async def features_set(body: dict) -> dict:   # {"solar": false, ...}: only the groups named change
        changes = dict(body.get("features", body))
        bad = [k for k in changes if k not in FEATURE_KEYS]
        if bad:
            raise HTTPException(400, f"unknown feature(s): {', '.join(bad)}")
        return await _run(lambda: features.save(changes))

    # back to the Sun between updates: an update restarts AstroCave, which
    # ends solar mode (the filter is confirmed by a person, never carried over). A solar session interrupted by an
    # update is remembered, and the page offers it back: one press confirms the filter again, unparks, goes back to
    # the Sun and centres it.
    solar_resume_file = cfg.state_dir / "solar-resume.json"
    SOLAR_RESUME_H = 3.0   # offered for this long after the update

    def remember_solar() -> None:
        if solar.active():
            write_atomic(solar_resume_file, json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "at": time.time(), "from": VERSION}) + "\n")

    updates.before_install = remember_solar

    def solar_resume_offer() -> dict | None:
        try:
            r = json.loads(solar_resume_file.read_text())
        except (OSError, ValueError):
            return None
        if time.time() - float(r.get("at") or 0) > SOLAR_RESUME_H * 3600:
            solar_resume_file.unlink(missing_ok=True)
            return None
        # still offered while solar mode is on but the Sun was not reached (a refused Go To keeps the file)
        return {"since_utc": r.get("utc"), "from": r.get("from")}

    @app.get("/api/solar")
    async def solar_status() -> dict:
        return {**await _run(solar.status), "centre": suncentre.status(), "focus": solarfocus.status(),
                "resume": solar_resume_offer()}

    @app.post("/api/solar/resume")
    async def solar_resume(body: dict) -> dict:
        """{confirm: true}: the solar filter is still on: solar mode again, unpark, the Sun, centring.
        {confirm: false}: not now (the offer is dropped)."""
        if not body.get("confirm"):
            solar_resume_file.unlink(missing_ok=True)
            return {"ok": True, "resumed": False}
        if solar_resume_offer() is None:
            raise HTTPException(409, "no solar session to go back to")
        # can the Sun be reached? Asked before anything changes (if the Sun is behind the trees, it would switch solar mode
        # on and unparked, then the Go To was refused and the mount was left unparked for nothing)
        def reachable() -> str:
            b = solar.bodies()["sun"]
            where = mount.describe_target(b["ra_hours"], b["dec_deg"], "the Sun", not body.get("ignore_horizon"), True)
            return where["problem"] or ""
        problem = await _run(reachable)
        if problem:
            raise HTTPException(409, f"not now: {problem} (the offer stays: try again when the Sun is clear)")
        await _run(lambda: solar.confirm(True))
        try:
            await _run(lambda: wheel.go_default("solar mode"))
        except Exception as exc:  # noqa: BLE001 - solar mode is on either way
            log.warning("default filter for solar mode: %s", exc)
        if (await _run(mount.status)).get("park", {}).get("parked"):
            await _run(mount.unpark)
        # the offer is used up only once the Go To starts (if the Sun is behind the trees, the Go To is
        # refused and the offer had gone): a refusal is shown, and the offer stays for another try
        out = await _run(lambda: solar.goto("sun", True, bool(body.get("ignore_horizon"))))
        solar_resume_file.unlink(missing_ok=True)
        suncentre.centre_after(mount.op)
        return {"ok": True, "resumed": True, "goto": out}

    @app.post("/api/solar/confirm")
    async def solar_confirm(body: SolarConfirmBody) -> dict:
        out = await _run(lambda: solar.confirm(body.confirm))
        if solar.active() and not cam._busy.locked():   # noqa: SLF001 - not in the middle of a frame
            try:   # start a solar session on the chosen first filter (not whatever filter the wheel was on)
                await _run(lambda: wheel.go_default("solar mode"))
            except Exception as exc:  # noqa: BLE001 - solar mode is on either way
                log.warning("default filter for solar mode: %s", exc)
        return out

    @app.post("/api/solar/end")
    async def solar_end() -> dict:
        return await _run(solar.end)

    @app.post("/api/solar/goto")
    async def solar_goto(body: SolarGotoBody) -> dict:
        if body.confirm:   # never at the Sun or the Moon with the wheel on Dark
            await _run(lambda: wheel.off_dark("the " + ("Sun" if body.body == "sun" else "Moon")))
        out = await _run(lambda: solar.goto(body.body, body.confirm, body.ignore_horizon))
        if body.body == "sun":
            suncentre.centre_after(mount.op)   # then centre the disk (a Go To can land a disk's width off)
            solar_resume_file.unlink(missing_ok=True)   # back at the Sun: an update's offer is done
        return out

    @app.post("/api/solar/track")
    async def solar_track(body: SolarTrackBody) -> dict:
        await _run(lambda: solar.track(body.mode))
        return await _run(solar.status)

    @app.post("/api/solar/record")
    async def solar_record(body: SolarRecordBody) -> dict:
        v0 = dict(video.state) if video.state["on"] else None
        if v0:   # the recorder needs the camera's stream: live video steps aside, and comes back after
            await _run(lambda: video.stop(wait=True))
        ms, gain = body.exposure_ms, body.gain
        g = video.good   # a fixed 2 ms default can leave the disk at 24 % (61 of 255) in 8 bits
        if ms is None and solar.active() and g and g[1] == "centre" and gain in (None, g[2]):
            ms, gain = g[0], g[2]   # what auto exposure settled at, at full resolution as the recording is
        out = await _run(lambda: solar.record(body.target, body.frames, ms, gain, box=body.box, bits=body.bits,
                                                  kind=body.kind))
        if v0:
            def back() -> None:
                # a recording switches the user's crater zoom off; this brings it back
                end = time.monotonic() + 6 * 3600
                while solar.rec.state == "recording" and time.monotonic() < end:
                    time.sleep(1.0)
                time.sleep(2.0)   # the camera put back to stills (solar._put_back)
                if video.state["on"] or solar.rec.state == "recording":
                    return   # someone started something else meanwhile
                try:
                    video.start(float(v0.get("exposure_ms") or 2.0), v0.get("gain"), v0.get("field") or "centre",
                                auto=bool(v0.get("auto")), at=tuple(v0["at"]) if v0.get("at") else None)
                    log.info("live video back after the recording (%s field)", v0.get("field"))
                except Exception as exc:  # noqa: BLE001 - the page's Start brings it back
                    log.info("live video not restarted after the recording: %s", exc)
            threading.Thread(target=back, name="video-after-record", daemon=True).start()
        return out

    @app.get("/api/solar/spotbox")
    async def solar_spotbox(size: int = 384) -> dict:
        """Where a spot box goes: the darkest spot on the newest whole-disk recording, in sensor pixels."""
        return await _run(lambda: solar.spot_box(size))

    @app.get("/api/solar/sharpen")
    async def solar_sharpen_status() -> dict:
        return sharpen.status()

    @app.post("/api/solar/sharpen")
    async def solar_sharpen(body: dict) -> dict:  # {"ser": "Sun/2026-11-09/sun_...ser", "strength": "strong"}
        """A stack of the sharpest frames, sharpened, as separate files next to the recording (imaging only)."""
        return await _run(lambda: sharpen.start(str(body.get("ser", "")), str(body.get("strength") or "strong")))

    @app.get("/api/solar/sharpened")
    async def solar_sharpened(ser: str) -> FileResponse:
        """The quick look of a sharpened recording."""
        p = await _run(lambda: sharpen.picture(ser))
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.delete("/api/solar/recordings")
    async def solar_recording_delete(name: str) -> dict:
        return {"recordings": await _run(lambda: solar.delete_recording(name))}

    # the assistant: the ✦ AI chip; an AI backend (Claude first) inside AstroCave's built-in rules
    def assistant_call(method: str, path: str, body: dict | None) -> tuple[int, object]:
        """AstroCave's own API, over loopback, with the assistant's key (the middleware lets through only what
        assistant/actions.py allows)."""
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{cfg.server.port}{path}", data=data, method=method,
                                     headers={"Authorization": f"Bearer {assistant_key}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                return exc.code, json.loads(raw)
            except ValueError:
                return exc.code, {"detail": raw.decode(errors="replace")[:500]}

    class AssistantCli:   # the Claude account backend: Claude Code on the rig, signed in from Settings › AI
        tool_url = f"http://127.0.0.1:{cfg.server.port}/api/assistant/tool"
        tool_token = assistant_tool_token

        @staticmethod
        def find() -> str | None:
            return ai.find("claude")

        @staticmethod
        def signed_in() -> bool:
            return bool(signin.signed_in("claude"))

        @staticmethod
        def env() -> dict:
            from .guidetune import _account_env  # noqa: PLC0415
            return _account_env()

    from .assistant import Assistant  # noqa: PLC0415
    from .journal import RigJournal  # noqa: PLC0415
    journal = RigJournal(cfg.state_dir)   # the rig's notes and journal, shared by everyone working it

    # ---------------------------------------------------------------- the day record's feeds
    journal.on_add = lambda e: activity.record("note", e.get("text", ""), f"{e.get('author', '?')} (journal)",
                                               journal_kind=e.get("kind"))
    seq.on_note = lambda text, level: activity.record("plan", text, "the plan", level=level)
    seq.sky_measure = sqm.measure_now   # sky (SQM) readings between targets (the plan's own option)

    def file_made(path, cap) -> None:
        from . import fits as _f  # noqa: PLC0415
        try:
            h = _f.header(path)
        except Exception:  # noqa: BLE001
            h = {}
        keep = ("IMAGETYP", "OBJECT", "EXPTIME", "FILTER", "GAIN", "OFFSET", "CCD-TEMP", "XBINNING", "FOCPOS", "FOCTEMP",
                "RA", "DEC", "PIERSIDE", "DATE-OBS", "AUDIT", "MNTRAIL", "GVEVENTS")
        try:
            rel = str(path.relative_to(cfg.data_dir))
        except ValueError:
            rel = str(path)
        activity.record("file", f"{h.get('IMAGETYP', getattr(cap, 'kind', 'frame'))}: {path.name}",
                        "the camera", file=rel, header={k: h[k] for k in keep if k in h},
                        audit=h.get("AUDIT"), target=getattr(cap, "target", ""))
    cam.on_file = file_made

    def video_made(path, rec, res) -> None:
        try:
            rel = str(path.relative_to(cfg.data_dir))
        except ValueError:
            rel = str(path)
        activity.record("file", f"{rec.kind or rec.target} recording: {path.name} ({rec.written} frames)", "the camera",
                        file=rel, exposure_ms=rec.exposure_ms, frames=rec.written, frame=rec.frame,
                        audit="ok" if res.get("ok") else res.get("faults"))
    solar.on_file = video_made

    def watch_states() -> None:
        """Every change of what the mount, focus, guiding, roof, Sun watch and plan are doing, and the weather each
        hour: polled (one place, nothing else to wire), recorded only when it changes."""
        last: dict = {}
        weather_at = 0.0
        track_at = 0.0

        def changed(key: str, value) -> bool:
            if last.get(key) == value:
                return False
            last[key] = value
            return True
        probes = (
            ("mount", lambda: (lambda o: (o.get("name"), o.get("state"), o.get("step") if o.get("state") != "running"
                                          else "", o.get("error")))(asdict(mount.op))),
            ("focus", lambda: (lambda r: (r.get("state"), r.get("best_position"), r.get("error")))(af.status().get("run") or {})),
            ("guide", lambda: (getattr(guide, "app_state", None),) if guide else None),
            ("roof", lambda: (roof.state(),)),
            ("sun", lambda: (sunwatch.status().get("state"),)),
            # each Centre run (who started it, how it ended, the offset) for the Sun log
            ("centre", lambda: (lambda r: (r.id, r.state, r.step if r.state != "running" else "", r.error,
                                           tuple(r.offset_arcmin or ()), r.started_by))(suncentre.run)
             if suncentre.run.id else None),
            ("plan", lambda: (seq.state, (seq.status().get("plan") or {}).get("name"))),
        )
        while True:
            for kind, fn in probes:
                try:
                    v = fn()
                except Exception:  # noqa: BLE001
                    continue
                if v is not None and changed(kind, v):
                    if kind == "centre":
                        rid, st, step, err, off, who = v
                        off_t = f"offset {', '.join(f'{x:.1f}' for x in off)} arcmin" if off else ""
                        text = (f"Centre {rid} started (by {who or 'unknown'})" if st == "running" else
                                " · ".join(x for x in (f"Centre {rid}", st, step, off_t, err,
                                                       f"by {who}" if who else "") if x))
                        activity.record("sun", text, "AstroCave")
                        continue
                    if kind == "mount" and v[1] == "running":
                        text = f"{v[0]} started"
                    else:
                        text = " · ".join(str(x) for x in v if x not in (None, ""))
                    activity.record(kind, text, "AstroCave")
            if time.time() - track_at >= 60:
                # for the replay: where the scope pointed, each minute, with guiding and temperatures
                track_at = time.time()
                try:
                    dev = mount.device()
                    pos = mount._position(dev)   # noqa: SLF001
                    sample = {"ra": round(pos["ra_j2000_hours"], 5), "dec": round(pos["dec_j2000_deg"], 4),
                              "alt": round(pos["alt_deg"], 2), "az": round(pos["az_deg"], 2), "pier": pos.get("pier_side"),
                              "tracking": bool(mount.status().get("tracking")), "parked": bool(mount.parked)}
                    try:
                        if guide is not None and guide.connected:
                            sample["guide"] = getattr(guide, "app_state", None)
                            sample["rms"] = (guide.rms() or {}).get("total_arcsec")
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        cs = cam.status() if hasattr(cam, "status") else {}
                        sample["ccd_c"] = ((cs.get("cooler") or {}) or {}).get("temperature_c", cs.get("temperature_c"))
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        sample["focus"] = focuser.status().get("position")
                    except Exception:  # noqa: BLE001
                        pass
                    activity.record("track", "pointing", "AstroCave", **sample)
                except Exception:  # noqa: BLE001 - no mount: nothing to track
                    pass
            if time.time() - weather_at >= 3600:
                weather_at = time.time()
                try:
                    st = weather.status() or {}
                    h0 = (weather.hours(1) or [{}])[0]
                    activity.record("weather", "hourly weather", "AstroCave",
                                    station={k: v for k, v in (((st.get("wunderground") or {}).get("station")) or {}).items()
                                             if k in ("temp_c", "dew_c", "humidity", "wind_kmh", "gust_kmh", "rain_rate_mm")},
                                    cloud_pct=h0.get("cloud_cover"), cloud_low=h0.get("cloud_cover_low"),
                                    cloud_mid=h0.get("cloud_cover_mid"), cloud_high=h0.get("cloud_cover_high"),
                                    dark=h0.get("dark"), sun_alt=h0.get("sun_alt"))
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(5.0)
    if mount is not None:
        threading.Thread(target=watch_states, name="day-record", daemon=True).start()

    @app.get("/api/activity")
    async def activity_day(date: str = "", night: bool = False, kinds: str = "", q: str = "") -> dict:
        """The day record: a local date (YYYY-MM-DD; empty: today), or the night from that day's noon to the next noon."""
        from datetime import date as _d  # noqa: PLC0415
        when = date or _d.today().isoformat()
        try:
            return await _run(lambda: activity.day(when, night, [k for k in kinds.split(",") if k] or None, q))
        except ValueError as exc:
            raise HTTPException(400, f"date as YYYY-MM-DD: {exc}") from exc

    @app.get("/api/activity/raw")
    async def activity_raw(date: str = "") -> FileResponse:
        """One day's daily audit record file as it is, for a
        backup off the rig."""
        try:
            d = datetime.strptime(date, "%Y-%m-%d").date()
        except ValueError as exc:
            raise HTTPException(400, "date: YYYY-MM-DD") from exc
        f = activity._file(d)  # noqa: SLF001
        if not f.is_file():
            raise HTTPException(404, "no record for that day")
        return FileResponse(f, media_type="application/x-ndjson", filename=f.name, headers={"Cache-Control": "no-store"})

    @app.get("/api/activity/days")
    async def activity_days() -> dict:
        return {"days": await _run(activity.days)}

    # the days before the day record, filled once from what the rig already kept
    from . import backfill as backfill_mod
    backfill_lock = threading.Lock()

    def backfill_now(force: bool = False) -> dict:
        if not backfill_lock.acquire(blocking=False):
            return {**backfill_mod.status(activity), "running": True}
        try:
            out = backfill_mod.run(activity, cfg.data_dir, cfg.state_dir, force=force)
            if out.get("done") and not out.get("skipped"):
                activity.record("note", f"daily audit record back-filled: {out.get('days')} earlier days from "
                                f"{out.get('first_day')}", "AstroCave", counts=out.get("counts"))
            return out
        finally:
            backfill_lock.release()

    def backfill_later() -> None:
        time.sleep(180)   # after start-up settles; once (the mark file says it is done)
        try:
            if not backfill_mod.status(activity).get("done"):
                backfill_now()
        except Exception as exc:  # noqa: BLE001
            log.warning("day record back-fill: %s", exc)
    threading.Thread(target=backfill_later, name="activity-backfill", daemon=True).start()

    @app.get("/api/activity/backfill")
    async def activity_backfill_status() -> dict:
        return {**backfill_mod.status(activity), "running": backfill_lock.locked()}

    @app.post("/api/activity/backfill")
    async def activity_backfill(body: dict | None = None) -> dict:  # {"force": true} runs it again
        return await _run(lambda: backfill_now(bool((body or {}).get("force"))))

    @app.get("/api/activity/file")
    async def activity_file(path: str) -> dict:
        """How a file was made: its entry, and what was done in the hour before it."""
        return await _run(lambda: activity.file_story(path))

    # the night replay video, a well-annotated mp4 of the sky (replay.py)
    from .replay import Replays  # noqa: PLC0415
    replays = Replays(cfg.data_dir)
    ALL_KINDS = ["action", "plan", "mount", "focus", "guide", "roof", "alarm", "alert", "weather", "file", "note",
                 "sun", "camera", "assistant", "install", "track"]

    def replay_thumb(rel: str):
        from PIL import Image as _Im  # noqa: PLC0415
        t = gallery.thumb_path(cfg.state_dir, rel)
        try:
            return _Im.open(t) if t.is_file() else None
        except Exception:  # noqa: BLE001
            return None

    def guardian_sky():
        """Guardian's sky pictures at a moment (its sweeps), if Guardian runs on this computer."""
        import urllib.request as _u  # noqa: PLC0415
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image as _Im  # noqa: PLC0415
        cache: dict = {}
        try:
            sweeps = json.loads(_u.urlopen("http://127.0.0.1:8097/history.json?n=500", timeout=5).read())
        except Exception:  # noqa: BLE001 - no Guardian here
            sweeps = []
        times = []
        for s in sweeps:
            try:
                times.append((datetime.strptime(s["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp(), s))
            except (KeyError, ValueError, TypeError):
                continue

        def at(t: float) -> list:
            best = max(((st, s) for st, s in times if st <= t), default=None, key=lambda x: x[0])
            if best is None or t - best[0] > 3600:
                return []
            out = []
            for sec in best[1].get("sections") or []:
                p = sec.get("picture")
                if not p or sec.get("compass") not in ("N", "S", "SE", "E"):
                    continue
                if p not in cache:
                    try:
                        url = f"http://127.0.0.1:8097/pictures/{Path(p).parent.name}/{Path(p).name}"
                        cache[p] = _Im.open(BytesIO(_u.urlopen(url, timeout=5).read()))
                    except Exception:  # noqa: BLE001
                        cache[p] = None
                if cache[p] is not None:
                    out.append(cache[p])
                if len(out) >= 2:
                    break
            return out
        return at

    @app.post("/api/activity/replay")
    async def activity_replay(body: dict | None = None) -> dict:
        """Make the night's replay video: {"date": "YYYY-MM-DD", "night": true, "step_s": 120}. It runs in the
        background on this rig; GET /api/activity/replay says how far it is and lists the videos."""
        b = body or {}
        from datetime import date as _d  # noqa: PLC0415
        when = str(b.get("date") or _d.today().isoformat())
        night = bool(b.get("night", True))
        try:
            _d.fromisoformat(when)
        except ValueError as exc:
            raise HTTPException(400, "date as YYYY-MM-DD") from exc
        step = max(30.0, min(float(b.get("step_s") or 120), 900.0))
        from . import replay as _rp  # noqa: PLC0415
        try:   # the page's temperature unit (kept on the rig)
            _rp.UNIT = "C" if str(prefs().get("temp_unit") or "F").upper() == "C" else "F"
        except Exception:  # noqa: BLE001
            _rp.UNIT = "F"
        name = f"{rig_label()}-{when}-{'night' if night else 'day'}"
        title = f"{rig_label()} · {'night of ' if night else ''}{when}"
        try:
            pts = horizon.points()
        except Exception:  # noqa: BLE001
            pts = []
        try:
            return await _run(lambda: replays.start(name, lambda: activity.day(when, night, ALL_KINDS)["entries"], title,
                                                    pts, replay_thumb, guardian_sky(), step))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/activity/replay")
    async def activity_replay_status() -> dict:
        return replays.status()

    @app.get("/api/activity/replay/video")
    async def activity_replay_video(name: str) -> FileResponse:
        p = cfg.data_dir / "Replays" / Path(name).name
        if p.suffix != ".mp4" or not p.is_file():
            raise HTTPException(404, "no such replay")
        return FileResponse(p, media_type="video/mp4")

    def roof_record(what: str, votes: list, checked: list) -> None:   # every roof move on the record
        said = "; ".join(f"{v.get('name')}: {v.get('why')}" for v in votes) or "no other rigs listed on the controller"
        journal.add("AstroCave", f"Roof {what} asked from this rig. Every mount under the roof: {said}"
                    + (f". Checked by eye: {', '.join(checked)}" if checked else ""), "action")
    roof.on_move = roof_record

    def roof_state_record(old: str, new: str, answer: dict) -> None:   # every roof state change
        how = {"declared": "the user's word, from the roof script", "switches": "the end switches"}.get(
            str(answer.get("source") or ""), "the roof controller")
        journal.add("Roof", f"Roof {new}" + (f" (was {old})" if old else "") + f": {how}"
                    + (f" at {answer['declared_utc']}" if answer.get("declared_utc") else ""), "event")
    roof.on_state = roof_state_record

    # ---------------------------------------------------------------- the Moon button
    import numpy as np  # noqa: PLC0415
    from . import fits as fitsio  # noqa: PLC0415
    from .camera import Capture, _utc  # noqa: PLC0415
    from .moonshot import MoonPicture  # noqa: PLC0415

    class MoonRig:
        """The Moon picture's hands on this rig (moonshot.py): the same camera, focuser and mount calls as the rest."""
        WAIT_S = 0.5

        def busy(self) -> str:
            p = plan_running()
            if p:
                return f"the plan {p} is running"
            if sunwatch.running():
                return "the Sun watch is running"
            if solar.active():
                return "solar mode is on (the Moon button is for night use: end solar mode first)"
            if af.run_state.state == "running":
                return "autofocus is running"
            if suncentre.run.state == "running" or solarfocus.run.state == "running":
                return "a centring or focus is running"
            if solar.rec.state == "recording":
                return "a video recording is running"
            if cam.capture.state in ("exposing", "saving"):
                return "the camera is taking a frame"
            if flip.run.state in ("waiting", "flipping"):   # say it is a flip, and that it ends
                return (f"a meridian flip is under way ({flip.run.step or flip.run.state}; it keeps Moon tracking): "
                        "press again when it ends")
            if mount.op.state == "running":
                return "the mount is moving"
            return ""

        def on_moon(self) -> bool:
            return on_moon()

        def goto_moon(self) -> None:
            if mount.status()["park"].get("parked"):
                mount.unpark()   # no motion: the press with Go To is the user's go
            solar.goto("moon", True)
            end = time.monotonic() + 420
            while mount.op.state == "running" and time.monotonic() < end:
                time.sleep(self.WAIT_S)
            if mount.op.state != "done":
                raise DeviceError(f"Go To the Moon: {mount.op.state} {mount.op.error or mount.op.step}".strip())

        def centre(self, exposure_s: float, gain: int) -> tuple[bool, str]:
            self._release()
            suncentre.start(True, exposure_s=max(0.0005, exposure_s), gain=gain, started_by="Moon picture")
            end = time.monotonic() + 600
            while suncentre.run.state == "running" and time.monotonic() < end:
                time.sleep(self.WAIT_S)
            if suncentre.run.state == "running":
                suncentre.stop()
                return False, "took over 10 min: stopped"
            r = suncentre.run
            return r.state == "done", (r.step if r.state == "done" else r.error or r.state)

        def _release(self) -> None:
            if video.state["on"]:
                video.stop(wait=True)

        def shot(self, exposure_s: float, gain: int) -> tuple[dict, np.ndarray]:
            self._release()
            with cam.exclusive(timeout=10.0) as dev:
                cam.configure(dev, "light", gain, None, 1)
                cap = Capture(f"moon{int(time.time())}", "exposing", "light", exposure_s, "none", "", _utc())
                cap.purpose = f"Moon: {moonpic.job.step or 'a test frame'}"   # the Sun / Moon view
                cam.capture = cap
                try:
                    cam.frame(dev, cap, 1, keep=True)
                    cap.state = "done"
                except BaseException as exc:   # a stopped frame must not stay "exposing" for ever
                    cap.state, cap.error = "failed", str(exc)[:200]
                    raise
                finally:
                    cap.finished_utc = _utc()
            path = Path(cap.path) if cap.path else None
            if path is None:
                raise DeviceError("the camera returned no frame")
            try:
                return fitsio.read_image(path)
            finally:
                path.unlink(missing_ok=True)

        def burst(self, n: int, exposure_s: float, gain: int, stop, note) -> list[Path]:
            self._release()
            out: list[Path] = []
            with cam.exclusive(timeout=10.0) as dev:
                cam.configure(dev, "light", gain, None, 1)
                cap = Capture(f"moon{int(time.time())}", "exposing", "light", exposure_s, "preview", "Moon", _utc(),
                              count=n)
                cam.capture = cap
                try:
                    for i in range(n):
                        if stop.is_set():
                            break
                        cap.purpose = f"Moon picture: frame {i + 1} of {n}"   # the Sun / Moon view
                        cam.frame(dev, cap, i + 1)
                        if cap.path:
                            out.append(cfg.data_dir / cap.path)
                        note(len(out))
                    cap.state = "done"
                except Exception as exc:   # noqa: BLE001 - a stopped or failed frame: what was taken stays
                    cap.state, cap.error = "failed", str(exc)[:200]
                    if not stop.is_set():
                        raise
                finally:
                    cap.finished_utc = _utc()
            return out

        def focuser(self) -> dict:
            f = focuser.status()
            last = af._last()   # noqa: SLF001 - the newest star focus (a stale Moon focus is checked by it)
            star = {k: last.get(k) for k in ("position", "filter", "utc", "temperature_c")} if last else {}
            return {"position": f.get("position"), "temperature_c": f.get("temperature_c"),
                    "step": af.settings.step, "backlash": af.settings.backlash, "star_focus": star}

        def focus_to(self, position: int) -> None:
            c = getattr(af, "_cancel", None)
            if c is not None:
                c.clear()   # a stopped autofocus left it set: these moves would give up at once
            af._move_to(int(position))   # noqa: SLF001 - the night autofocus's careful move (short stops, alerts)

        def wheel(self) -> dict:
            try:
                w = wheel.status()
            except Exception:  # noqa: BLE001 - no wheel
                return {}
            return {"slot": w.get("slot"), "names": w.get("names") or []} if w.get("device") else {}

        def set_filter(self, slot: int) -> None:
            wheel.set_slot(int(slot))
            wheel.wait_for(int(slot))

        def abort(self) -> None:
            for f in (suncentre.stop, cam.abort, focuser.abort):
                try:
                    f()
                except Exception:  # noqa: BLE001
                    pass

    def moon_done(st: dict) -> None:
        if st["state"] == "done":
            journal.add("AstroCave", f"Moon picture: {st['step']}. Files: {', '.join(st['files'])}", "event")
        elif st["state"] == "failed":
            journal.add("AstroCave", f"Moon picture failed: {st['error']}", "event")
        today = datetime.now().strftime("%Y-%m-%d")
        if st["state"] in ("done", "failed") and features.on("lunar") and moonlog.captures(today):
            try:
                moonlog.start(today)
            except ValueError:   # one is being built: the catch-up comes back to it
                pass
    moonpic = MoonPicture(MoonRig(), cfg.data_dir, cfg.state_dir, on_done=moon_done)

    # where the Sun / H-alpha / Moon stacks are made (wherestack.py): here, or a processing computer
    from . import mpstack as _mpstack  # noqa: PLC0415
    from .wherestack import Router as _StackRouter, StackStats as _StackStats  # noqa: PLC0415
    try:
        import cv2 as _cv2  # noqa: F401, PLC0415
        _rig_cv2 = True
    except Exception:  # noqa: BLE001
        _rig_cv2 = False

    def _stack_job(jid: str) -> dict:
        for j in processing.status()["jobs"]:
            if j["id"] == jid:
                return j
        raise KeyError(jid)
    stackstats = _StackStats(cfg.state_dir)
    stackrouter = _StackRouter(
        lambda kind, files, params: processing.create_stack(kind, files, params, reason="the rig's choice"),
        _stack_job, processing.cancel, lambda: computers.status().get("computers", []),
        lambda: {"budget_mb": _mpstack.BUDGET_MB, "has_cv2": _rig_cv2}, stackstats,
        record=lambda kind, text, who, **d: activity.record(kind, text, who, **d))
    sharpen.router = stackrouter
    moonpic.router = stackrouter
    app.state.stackrouter = stackrouter

    @app.get("/api/processing/where")
    async def processing_where() -> dict:
        """Where the rig's Sun / H-alpha / Moon stacks go and why: the last decision and the measured timings."""
        return {"last": stackrouter.last, "timings": stackstats.snapshot(), "rig_has_opencv": _rig_cv2}

    @app.get("/api/moon/picture")
    async def moon_picture_status() -> dict:
        return moonpic.status()

    @app.post("/api/moon/picture")
    async def moon_picture(body: dict) -> dict:
        """{"goto", "frames": 30, "gain": 100, "filter_slot", "focus": true, "restore": true} or {"stop": true}: the
        Moon picture method: Go To, exposure, focus sweep, 30 FITS, stack, sharpen."""
        if body.get("stop"):
            return moonpic.stop()
        fs = body.get("filter_slot")

        def go() -> dict:
            try:
                return moonpic.start(bool(body.get("goto")), int(body.get("frames") or 30), body.get("gain"),
                                     None if fs in (None, "") else int(fs), bool(body.get("focus", True)),
                                     bool(body.get("restore", True)),
                                     None if body.get("centre") is None else bool(body.get("centre")))
            except ValueError as exc:   # a refusal (not now, not on the Moon): 409 with why
                raise DeviceError(str(exc)) from exc
        return await _run(go)

    @app.get("/api/moon/picture/view")
    async def moon_picture_view() -> FileResponse:
        def find() -> Path:
            try:
                return moonpic.picture()
            except ValueError as exc:
                raise HTTPException(404, str(exc)) from exc
        p = await _run(find)
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    # the Sun / Moon view: what the solar camera sees now and what is being done; it only reads
    from .solarview import SolarView  # noqa: PLC0415
    solarview = SolarView(solar, cam, video, suncentre, solarfocus, sunwatch, moonpic)

    @app.get("/api/solar/view")
    async def solar_view_status() -> dict:
        """source (video | recording | still | none), what is happening now in plain words, and the picture's time
        and purpose. Reads only: nothing is started, stopped or changed."""
        return await _run(solarview.status)

    @app.get("/api/solar/view.jpg")
    async def solar_view_picture() -> Response:
        """The best current picture besides live video (the page streams that itself): a running recording's newest
        frame, else the last Sun / Moon still."""
        got = await _run(solarview.picture)
        if got is None:
            raise HTTPException(404, "no Sun or Moon picture yet")
        data, info = got
        return Response(data, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-AstroCave-Source": str(info.get("source", ""))})

    # ---------------------------------------------------------------- the run watcher and phone alerts
    from .nightwatch import NightWatch  # noqa: PLC0415
    from .notify import Notifier  # noqa: PLC0415

    def rig_label() -> str:
        try:
            return rigname.get().get("alias") or socket.gethostname()
        except Exception:  # noqa: BLE001
            return socket.gethostname()
    notifier = Notifier(cfg.state_dir, rig_name=rig_label)
    from .reportalerts import ReportAlerts  # noqa: PLC0415
    report_alerts = ReportAlerts(notifier, cfg.server.port)   # every finished report, with a link to it
    def alarm_out(a: dict) -> None:   # the phone, and a problem handed to the assistant to diagnose
        level, text = a.get("level", "info"), a.get("text", "")
        activity.record("alarm", text, "AstroCave", level=level)
        looked = False
        if level == "bad":
            try:
                looked = ai_jobs.diagnose(text)
            except Exception as exc:  # noqa: BLE001
                log.info("diagnosis: %s", exc)
        notifier.send({"bad": "Problem", "warn": "Warning"}.get(level, "Note"),
                      text + (" (the assistant is looking into it: see its chat)" if looked else ""), level)
    if health is not None:
        health.on_alarm = alarm_out
        # no device alarms while an install runs (the devices restart with AstroCave)
        health.quiet = lambda: "an install is running" if updates.status().get("state") == "installing" else ""
    # the mount's own alarms (a stall, a lost position after a power cut, a failed park) reach the phone
    # too; those raised before this line (the first look at the mount on starting) are sent now
    def mount_alarm(text: str) -> None:
        alarm_out({"level": "bad", "text": text})
    for a_ in list(getattr(mount, "alarms", []) or []):
        try:
            mount_alarm(a_["text"])
        except Exception as exc:  # noqa: BLE001
            log.info("mount alarm not sent: %s", exc)
    mount.on_alarm = mount_alarm
    # a focuser count that jumped on a reconnect (a USB power-hub cycle can reset it by thousands of steps)
    focuser.on_alarm = lambda text: alarm_out({"level": "bad", "text": text})

    # alerts the user can answer from the phone, and the idle-tracking guard (a scope left tracking the
    # Sun, roof open, for hours after a manual Sun session, with nothing to park it or ask)
    from .alertreply import IdleGuard, ReplyHub  # noqa: PLC0415

    def _st(obj, *path, default=""):
        try:
            v = obj
            for p in path:
                v = v.get(p) if isinstance(v, dict) else getattr(v, p)
            return v if v is not None else default
        except Exception:  # noqa: BLE001
            return default

    def mount_activity() -> dict:
        """What is using the mount now (the idle guard). Live video and keep-centred alone are not "use"."""
        busy = []
        try:
            ms = mount.status()
        except Exception:  # noqa: BLE001
            ms = {}
        checks = (("plan", lambda: seq.running()),
                  ("exposure", lambda: _st(cam, "capture", "state") in ("exposing", "saving")),
                  ("Sun recording", lambda: _st(solar, "rec", "state") == "recording"),
                  ("Sun watch", lambda: sunwatch.running()),
                  # a Sun run driven from another computer between its recordings: solar
                  # mode on and a Sun recording within the last 20 minutes is use (or the guard would park it)
                  ("Sun run", lambda: bool(solar.active()) and solar.rec.finished > 0
                   and time.time() - solar.rec.finished < SUN_RUN_GAP_S),
                  ("Sun focus", lambda: _st(solarfocus, "run", "state") == "running"),
                  ("Moon picture", lambda: _st(moonpic, "job", "state") == "running"),
                  ("autofocus", lambda: _st(af, "run_state", "state") == "running"),
                  ("flats", lambda: flats.running()),
                  ("guiding", lambda: bool(guide and guide.connected and guide.app_state in ("Guiding", "Paused"))),
                  ("mount move", lambda: _st(mount, "op", "state") == "running"))
        for name, fn in checks:
            try:
                if fn():
                    busy.append(name)
            except Exception:  # noqa: BLE001 - one unreadable part does not hide the rest
                pass
        lg = getattr(mount, "last_goto", None)
        return {"tracking": bool(ms.get("tracking")), "parked": bool(getattr(mount, "parked", False)),
                "slewing": bool(ms.get("slewing")), "busy": busy,
                "target": (lg.get("label") or lg.get("name") or "") if isinstance(lg, dict) else "",
                "roof": roof.state()}

    def reply_park(ctx: dict) -> tuple[bool, str]:
        roof_open = roof.state() == "open"   # the controller's state, never a form of words
        if video.state["on"]:
            video.stop(wait=True)
        op = mount.park(wait=True, roof_open=roof_open)
        journal.add("AstroCave", f"Phone reply: Park ({ctx.get('from', 'alert')}): {op.state} {op.error or op.step}",
                    "event")
        return op.state == "done", f"{op.state}: {op.error or op.step}"

    def reply_home(ctx: dict) -> tuple[bool, str]:
        if roof.state() != "open":
            return False, f"Home points the scope at the pole: the roof is {roof.state()}, not open"
        op = mount.home(confirm=True, wait=True)
        journal.add("AstroCave", f"Phone reply: Home: {op.state} {op.error or op.step}", "event")
        return op.state == "done", f"{op.state}: {op.error or op.step}"

    def reply_stop_plan(ctx: dict) -> tuple[bool, str]:
        if not seq.running():
            return True, "no plan was running"
        seq.stop()
        journal.add("AstroCave", "Phone reply: Stop plan", "event")
        return True, f"plan stopping ({seq.step})"

    def reply_stop_sun(ctx: dict) -> tuple[bool, str]:
        sunwatch.stop()
        if video.state["on"]:
            video.stop(wait=True)
        journal.add("AstroCave", "Phone reply: Stop Sun watch", "event")
        return True, "Sun watch stopped (the mount stays where it is: answer Park to park it)"

    replies = ReplyHub(cfg.state_dir, notifier, {
        "park": reply_park, "home": reply_home, "stop_plan": reply_stop_plan, "stop_sun": reply_stop_sun,
        "snooze": lambda c: idleguard.quiet(30, "snoozed 30 min from the phone"),
        "onit": lambda c: idleguard.quiet(120, "the user is on it (2 h)")})

    def guard_park() -> tuple[bool, str]:
        return reply_park({"from": "idle guard, no answer"})
    idleguard = IdleGuard(cfg.state_dir, replies, mount_activity, guard_park, rig_name=rig_label)
    if mount is not None:
        idleguard.start()
    app.state.replies, app.state.idleguard = replies, idleguard   # the tests answer alerts through these

    # cloud checks warn, they do not halt plans: AstroCave's own
    # sky checks (forecast cloud %, a frame with far fewer stars) warn on the page and the phone, with the frame's
    # numbers and Stop plan / Park buttons for the user; the plan goes on. Rain and the roof interlock still act.
    def sky_warn(text: str, info: dict) -> None:
        activity.record("alarm", text, "AstroCave", level="warn", sky_check=info)
        try:
            replies.ask("Sky warning", text, "warn", ["stop_plan", "park"] if seq.running() else ["park"],
                        {"from": "sky check"})
        except Exception as exc:  # noqa: BLE001 - the warning is in the record and on the page either way
            log.info("sky warning not sent: %s", exc)
    weather.on_warn = sky_warn

    def sun_watch_alert(text: str) -> None:   # no reading of the Sun for 10 min with the video on
        activity.record("alarm", text, "AstroCave", level="warn")
        try:
            replies.ask("Sun watch", text, "warn", ["stop_sun", "park"], {"from": "Sun watch"})
        except Exception as exc:  # noqa: BLE001 - in the record and the watch's log either way
            log.info("Sun watch alert not sent: %s", exc)
    sunwatch.on_alert = sun_watch_alert

    # the science copy (squeeze.py): capture fingerprints of every frame and recording, then lossless
    # compression on the rig while it is idle (off until the user turns it on), a weekly check, transparent reading
    def squeeze_busy() -> str:
        busy = list(mount_activity().get("busy") or [])
        p = plan_running()
        if p:
            busy.append(f"plan {p}")
        try:
            why = MoonRig().busy()
        except Exception:  # noqa: BLE001
            why = ""
        if why:
            busy.append(why)
        if _st(hscan, "run", "state") == "running" or _st(centerer, "run", "state") == "running":
            busy.append("a scan or centring")
        return ", ".join(dict.fromkeys(b for b in busy if b))

    def squeeze_nas_has(rel: str) -> bool:
        e = remote.copied().get(rel)
        if not e:
            return False
        try:
            st = (cfg.data_dir / rel).stat()
        except OSError:
            return False
        return e.get("size") == st.st_size and e.get("mtime") == int(st.st_mtime)
    sq = squeeze.Squeezer(cfg.data_dir, cfg.state_dir, busy=squeeze_busy,
                          journal=lambda kind, text, **d: activity.record(kind, text, "AstroCave", **d),
                          alert=lambda title, text, level: notifier.send(title, text, level),
                          nas_has=squeeze_nas_has).start()
    cam.after_frame.append(sq.wake)
    app.state.squeeze = sq

    @app.get("/api/squeeze")
    async def squeeze_status() -> dict:
        await _run(sq.count)
        return sq.status()

    @app.post("/api/squeeze/settings")
    async def squeeze_settings(body: dict, request: Request) -> dict:
        """{enabled?, fingerprint?, folders?: {sun, moon, light, calibration, other, preview}, level_recordings?,
        level_fits?, fits_form?, fz_type?, min_age_min?, cache_gb?, cache_idle_h?, scrub_days?, scrub_sample?}"""
        who = str(body.pop("who", "") or "").strip()[:60] or caller(request)
        try:
            st = await _run(lambda: sq.update_settings(body))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if st["changed"]:
            text = "science copy settings: " + "; ".join(f"{k} {v[0]} -> {v[1]}" for k, v in st["changed"].items())
            activity.record("action", text, who, setting="science_copy", changed=st["changed"])
        return st

    @app.post("/api/squeeze/run")
    async def squeeze_run_now(request: Request) -> dict:
        """One pass now (fingerprints; packing and the check only while the rig is idle)."""
        why = squeeze_busy()
        if why:
            return {"ran": False, "why": f"the rig is busy: {why}"}
        sq._idle_since = 0.0   # the user pressed it on an idle rig: no waiting for the two idle minutes
        sq.wake()              # the worker runs it (a backlog takes hours; it stops by itself when the rig gets busy)
        activity.record("action", "science copy: run now", caller(request), setting="science_copy")
        return {"ran": True}

    @app.post("/api/squeeze/scrub")
    async def squeeze_scrub(body: dict) -> dict:
        """{all?: bool}: decode packed files and check them against the manifest (nothing is changed)."""
        return await _run(lambda: sq.scrub(all_files=bool(body.get("all"))))

    @app.post("/api/squeeze/cache/clear")
    async def squeeze_cache_clear() -> dict:
        return {"freed_bytes": await _run(squeeze.clear_cache), "cache": squeeze.cache_status()}

    def watch_alarm(text: str, level: str) -> None:
        if health is not None:
            health._alarm(text, level, what="nightwatch")  # noqa: SLF001 - the banner, the sound and the phone
        else:
            notifier.send({"bad": "Problem", "warn": "Warning"}.get(level, "Note"), text, level)

    def night_ended(p: dict) -> None:
        from zoneinfo import ZoneInfo  # noqa: PLC0415

        from . import nightreport  # noqa: PLC0415
        try:
            tz = ZoneInfo(pi_timezone())
        except Exception:  # noqa: BLE001
            tz = ZoneInfo("UTC")
        try:
            rows = cam.quality.recent(hours=30)["frames"] if getattr(cam, "quality", None) else []
        except Exception:  # noqa: BLE001
            rows = []
        try:
            mz = [{"name": c["name"], "hours_left": c.get("hours_left")} for c in mosaics.status()["campaigns"]
                  if c.get("state") == "active"]
        except Exception:  # noqa: BLE001
            mz = []
        try:   # the frames that match no master dark
            masters = [{"kind": m.kind, **m.info} for m in calib.masters()]
        except Exception:  # noqa: BLE001
            masters = None
        r = nightreport.build(p, rows, list(health.alarms) if health is not None else [], tz, rig_label(),
                              {"mosaics": mz}, masters=masters)
        path = nightreport.write(cfg.data_dir, r, tz)
        night_ended.last = {"summary": r["summary"], "report": str(path.relative_to(cfg.data_dir))}
        summarised = False
        # a run stopped before its first frame keeps its report (Reports/Nights) and journal line, but asks
        # nobody to read it (no assistant summary or phone alert for a 0-frame "night report"). A finished or
        # failed run, or one with frames, is told as before.
        quiet = r.get("state") == "stopped" and not r.get("frames_taken")
        if not quiet:
            try:
                summarised = ai_jobs.night_summary(r["summary"])
            except Exception as exc:  # noqa: BLE001
                log.info("night summary: %s", exc)
            report_alerts.done("night", r.get("date", ""), str(path.relative_to(cfg.data_dir)),   # its link
                               r["summary"] + (" The assistant is writing a summary in its chat." if summarised else ""))
        else:
            log.info("night report %s: stopped before any frame: kept, not sent", night_ended.last["report"])
        try:   # then offer the darks and bias its frames are missing (the daily routine's banner)
            routine.after_run(p)
        except Exception as exc:  # noqa: BLE001
            log.warning("night report: darks offer: %s", exc)
        try:
            journal.add("AstroCave", f"Night report: {r['summary']} ({night_ended.last['report']})", "event")
        except Exception as exc:  # noqa: BLE001
            log.warning("night report: journal: %s", exc)
    night_ended.last = {}

    def mount_parked() -> bool | None:
        try:
            return bool(mount.status()["park"].get("parked"))
        except Exception:  # noqa: BLE001
            return None

    def disk_free_gb() -> float | None:
        try:
            return shutil.disk_usage(cfg.data_dir).free / 1e9
        except OSError:
            return None
    nightwatch = NightWatch(seq.status, cam.status, lambda: guide.status() if guide is not None else {},
                            mount_parked, disk_free_gb, watch_alarm, night_ended,
                            cooler_on=lambda: (cam.set_cooler(True, cam.cooler_target
                                                              if cam.cooler_target is not None else -20.0),
                                               parkcare.hold("night watch")))
    if not os.environ.get("ACAVE_NO_NIGHTWATCH"):
        nightwatch.start()

    # ---------------------------------------------------------------- the daily routine
    from zoneinfo import ZoneInfo as _Zone  # noqa: PLC0415

    from .routine import Routine  # noqa: PLC0415

    def local_hm(t: datetime) -> str:
        try:
            return t.astimezone(_Zone(pi_timezone())).strftime("%H:%M")
        except Exception:  # noqa: BLE001
            return t.strftime("%H:%M UTC")

    def routine_load(plan: dict) -> dict:
        if plan.get("calibration"):
            out = calibration_plan_for(30, 20, True)
            if not out.get("loaded"):
                raise ConfigError("no darks or bias are missing")
            return out["loaded"]
        return seq.set_plan(plan)

    def routine_ai(text: str) -> None:
        st = assistant.status()
        if (st.get("account") or {}).get("signed_in") or st.get("key_set"):   # the status calls it "account"
            assistant.send(text)

    def routine_cooler(c: float) -> None:
        if seq.state in ("running", "starting"):
            return   # a running plan keeps its set point (darks would no longer match)
        cam.set_cooler(True, c)
        parkcare.hold("daily routine")

    routine = Routine(cfg.state_dir, dark_window=dark_window, night=lambda: nightplan.plan(), build=plan_tonight,
                      calib=lambda: {**calib.needs(30), "dark_way": dark_way()}, plan_state=seq.status, load=routine_load,
                      cooler_on=routine_cooler, preflight=preflight_now,
                      notify=lambda title, text, level: (notifier.send(title, text, level),
                                                         journal.add("AstroCave", f"{title}: {text}", "plan")),
                      ai=routine_ai, local_hm=local_hm)
    if not os.environ.get("ACAVE_NO_NIGHTWATCH"):
        routine.start()

    # ---------------------------------------------------------------- plan by the weather
    from .planweather import PlanWeather  # noqa: PLC0415

    def pw_rows() -> list[dict]:
        try:
            weather.refresh()
        except DeviceError:
            pass
        return weather.hours(18, since=datetime.now(timezone.utc) - timedelta(hours=1))

    def pw_survey(a: datetime, b: datetime) -> list[dict]:
        """Transient targets for [a, b): the survey's own choice (due, up, away from the Moon), UV-IR as the rule."""
        got = trsurvey.tonight(a, b)
        uvir = slot_named(plan_wheel_names(), r"uv\W*ir")
        out = []
        for tg in (got.get("plan") or {}).get("targets") or []:
            tg = dict(tg, purpose="Both" if objflags.get(tg.get("name", "")) == "Both" else "Transient")
            for r in tg.get("rows") or []:
                if r.get("kind", "light") == "light" and r.get("filter") is None and uvir is not None:
                    r["filter"] = uvir
            out.append(tg)
        return out

    planweather = PlanWeather(cfg.state_dir, seq, pw_rows,
                              lambda: journal.entries(limit=80),
                              lambda now: dark_window(now, "nautical")[1], pw_survey,
                              notify=lambda title, text: notifier.send(title, text, "warn"),
                              journal_add=lambda author, text: journal.add(author, text, "plan"))

    def pw_sky_now() -> str:
        """A sky check before each 30-minute step: rain at the rig's own station, or a
        guide camera that sees almost no stars while guiding, holds an extension back."""
        try:
            ls = weather.station() or {}
            if (ls.get("rain_rate_mm") or 0) > 0:
                return f"rain at the station ({ls.get('source') or 'local'})"
        except Exception:  # noqa: BLE001
            pass
        try:
            g = guide.status() if guide is not None else {}
            stars = (((g or {}).get("frame") or {}).get("stats") or {}).get("stars")
            if g and g.get("state") == "Guiding" and stars is not None and stars < 3:
                return f"the guide camera sees {stars} star(s)"
        except Exception:  # noqa: BLE001
            pass
        return ""
    planweather.sky_now = pw_sky_now
    if not os.environ.get("ACAVE_NO_NIGHTWATCH"):
        planweather.start()

    @app.get("/api/plan/weather")
    async def plan_weather_status() -> dict:
        """The plan-by-the-weather check: the last result, the open proposal (with its evidence), automatic or not."""
        return planweather.status()

    @app.post("/api/plan/weather/check")
    async def plan_weather_check() -> dict:
        """Check the forecast against the running plan now (a proposal only; nothing changes)."""
        return await _run(lambda: planweather.check(force=True))

    @app.post("/api/plan/weather/apply")
    async def plan_weather_apply(body: dict) -> dict:
        """Apply the open proposal: the user's word. {"id", "who"?}"""
        def go() -> dict:
            try:
                return planweather.apply(str(body.get("id") or ""), str(body.get("who") or "you"))
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
        return await _run(go)

    @app.post("/api/plan/weather/dismiss")
    async def plan_weather_dismiss(body: dict) -> dict:
        def go() -> dict:
            try:
                return planweather.dismiss(str(body.get("id") or ""), str(body.get("who") or "you"))
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
        return await _run(go)

    @app.post("/api/plan/weather/auto")
    async def plan_weather_auto(body: dict) -> dict:
        """Automatic changes on or off (only on the user's word). {"on": bool}"""
        return await _run(lambda: planweather.set_auto(bool(body.get("on")), str(body.get("who") or "you")))

    @app.get("/api/routine")
    async def routine_status() -> dict:
        return routine.status()

    @app.post("/api/routine/answer")
    async def routine_answer(body: dict) -> dict:   # {"yes": bool, "calibration": bool}: the page's buttons
        return await checked(lambda: routine.answer(bool(body.get("yes")), bool(body.get("calibration"))))

    @app.post("/api/routine/propose")
    async def routine_propose() -> dict:   # work tonight out now (the page's "Plan tonight now")
        def go() -> dict:
            start, end = dark_window(datetime.now(timezone.utc))
            return routine.propose(start, end, start.strftime("%Y-%m-%dT%H"))
        return await checked(go)

    @app.post("/api/routine/settings")
    async def routine_settings(body: dict) -> dict:
        return await checked(lambda: routine.update_settings(body))

    @app.get("/api/nightwatch")
    async def nightwatch_status() -> dict:
        return {**nightwatch.status(), "last_report": night_ended.last, "ai_jobs": ai_jobs.status()}

    @app.get("/api/notify")
    async def notify_status() -> dict:
        return notifier.status(show_topic=True)

    @app.post("/api/notify/settings")
    async def notify_settings(body: dict) -> dict:
        return await _run(lambda: notifier.update(body))

    @app.post("/api/notify/relay")
    async def notify_relay(body: dict) -> dict:
        """A rig that has lost its power cannot say so. A watcher on the processing computer
        asks a rig that still answers to send the alert for it. Text only, cut short, and under
        the same limits as this rig's own alerts (repeats, the day's cap)."""
        title = re.sub(r"[^\w .,:()'-]", "", str(body.get("title") or "Watcher"))[:60]
        text = str(body.get("text") or "")[:400]
        level = body.get("level") if body.get("level") in ("bad", "warn", "ok") else "warn"
        if not text.strip():
            raise HTTPException(400, "text: what to say")
        return {"sent": notifier.send(title, text, level)}

    @app.post("/api/notify/test")
    async def notify_test() -> dict:
        if not notifier.send("Test", "AstroCave alerts reach this phone.", "warn", force=True):
            raise HTTPException(409, "not sent")
        return {"ok": True}

    @app.get("/api/alerts/replies")
    async def alert_replies() -> dict:   # answerable alerts (the reply topic is never shown)
        return replies.status()

    @app.post("/api/alerts/test-buttons")
    async def alert_test_buttons() -> dict:
        """A test alert with a harmless [I'm on it] button: the answer comes back as "I'm on it: done"."""
        pid = await _run(lambda: replies.ask("Test: answer me", "Tap the button: the rig answers back.", "warn",
                                             ["onit"], {"from": "test"}, force=True))
        if not pid:
            raise HTTPException(409, "not sent (alerts off?)")
        return {"ok": True, "alert": pid}

    @app.get("/api/idleguard")
    async def idleguard_status() -> dict:
        return {**idleguard.status(), "now": mount_activity()}

    @app.post("/api/idleguard/settings")
    async def idleguard_settings(body: dict) -> dict:   # {enabled, idle_min, auto_park, auto_park_min}
        try:
            return await _run(lambda: idleguard.update(body))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    assistant = Assistant(cfg.state_dir, socket.gethostname(), VERSION, assistant_call, cli=AssistantCli(),
                          journal=journal)
    # Telegram is a chat with the advisor
    from .telegramchat import TelegramChat  # noqa: PLC0415
    tgchat = TelegramChat(notifier, assistant)

    def tg_text(text: str) -> None:
        activity.record("assistant", "Telegram message to the advisor", "you (Telegram)", chars=len(text))
        tgchat.handle_text(text)
    replies.on_text, replies.on_button = tg_text, tgchat.handle_button
    replies.start()   # read Telegram all the time when the advisor chat is on (not only with an alert out)
    app.state.tgchat = tgchat

    # ---------------------------------------------------------------- the assistant's unattended jobs
    from .ai_jobs import AiJobs  # noqa: PLC0415

    def brain_ok() -> bool:
        st = assistant.status()
        return bool((st.get("account") or {}).get("signed_in") or st.get("key_set"))
    ai_jobs = AiJobs(brain=brain_ok, busy=assistant.running, send=assistant.send,
                     notify=lambda title, text, level: notifier.send(title, text, level),
                     signed_in=lambda: signin.signed_in("claude", fresh=True))
    if not os.environ.get("ACAVE_NO_NIGHTWATCH"):
        def signin_watch() -> None:
            while True:
                time.sleep(3600)
                try:
                    ai_jobs.check_signin()
                except Exception as exc:  # noqa: BLE001
                    log.info("sign-in watch: %s", exc)
        threading.Thread(target=signin_watch, name="signin-watch", daemon=True).start()

    @app.get("/api/journal")
    async def journal_entries(limit: int = 50, q: str = "", since: str = "") -> dict:
        return {"entries": await _run(lambda: journal.entries(limit, since, q))}

    @app.post("/api/journal")
    async def journal_add(body: dict) -> dict:   # {"text", "kind"?, "author"?}: the owner, a chat or a tool
        try:
            return await _run(lambda: journal.add(str(body.get("author") or "you"), str(body.get("text") or ""),
                                                  str(body.get("kind") or "event")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/journal/notes")
    async def journal_notes() -> dict:
        return journal.notes()

    @app.post("/api/journal/notes/append")
    async def journal_append_notes(body: dict) -> dict:   # {"text", "author"?}: one dated line at the end
        try:
            return await _run(lambda: journal.append_notes(str(body.get("text") or ""),
                                                           str(body.get("author") or "AstroCave assistant")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/journal/notes")
    async def journal_set_notes(body: dict) -> dict:   # {"text", "author"?}
        try:
            return await _run(lambda: journal.set_notes(str(body.get("text") or ""), str(body.get("author") or "you")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/assistant")
    async def assistant_status() -> dict:
        return assistant.status()

    @app.post("/api/assistant/message")
    async def assistant_message(body: dict) -> dict:   # {"text"}
        return await _run(lambda: assistant.send(str(body.get("text") or "")))

    @app.post("/api/assistant/tool")
    async def assistant_tool(request: Request, body: dict) -> dict:   # Claude Code's tool server only
        if computer_key(request.headers, request.query_params) != assistant_tool_token:
            raise HTTPException(403, "only the assistant's tool server")
        return await asyncio.to_thread(lambda: assistant.tool_call(str(body.get("name") or ""),
                                                                   body.get("input") or {}))

    @app.post("/api/assistant/answer")
    async def assistant_answer(body: dict) -> dict:   # {"id", "approve", "words"}: the user's click on a card
        return await _run(lambda: assistant.answer(str(body.get("id") or ""), bool(body.get("approve")),
                                                   bool(body.get("words"))))

    @app.post("/api/assistant/stop")
    async def assistant_stop() -> dict:
        return assistant.stop()

    @app.post("/api/assistant/new")
    async def assistant_new() -> dict:
        return await _run(assistant.new_chat)

    @app.post("/api/assistant/settings")
    async def assistant_settings(body: dict) -> dict:
        return await _run(lambda: assistant.update_settings(body))

    @app.post("/api/assistant/key")
    async def assistant_set_key(body: dict) -> dict:   # {"key"}: kept on the rig, never sent back ("" removes it)
        await _run(lambda: assistant.set_key(str(body.get("key") or "")))
        return assistant.status()

    @app.get("/api/sunwatch")
    async def sunwatch_status() -> dict:
        return sunwatch.status()

    @app.post("/api/sunwatch/start")
    async def sunwatch_start(body: dict) -> dict:  # {"confirm": the user's words, "end_utc": "...Z" (optional)}
        if mount.locked_by():
            raise HTTPException(409, mount.locked_by())
        """Watch the Sun and take every clear spell (centre, record, spot box); parks at the end."""
        return await _run(lambda: sunwatch.start(bool(body.get("confirm")), str(body.get("end_utc") or ""),
                                                 bool(body.get("go_now"))))

    @app.post("/api/sunwatch/go_now")
    async def sunwatch_go_now() -> dict:
        """The user's "go now" (the Sun in view): the watch's Go To goes past the learned horizon line."""
        if mount.locked_by():
            raise HTTPException(409, mount.locked_by())
        return await _run(sunwatch.go_now)

    @app.post("/api/sunwatch/stop")
    async def sunwatch_stop() -> dict:
        return sunwatch.stop()

    @app.post("/api/sunwatch/settings")
    async def sunwatch_settings(body: dict) -> dict:
        return await _run(lambda: sunwatch.update_settings(body))

    @app.post("/api/solar/record/stop")
    async def solar_record_stop() -> dict:
        cam_dev = solar.camera()
        if cam_dev:
            await _run(lambda: hub.call(lambda c: c.send(cam_dev, "RECORD_STREAM", {"RECORD_OFF": True}), timeout=10))
        return solar.status()

    @app.post("/api/solar/connect")
    async def solar_connect() -> dict:
        await _run(solar.connect_camera)
        return await _run(solar.status)

    @app.get("/api/dew")
    async def dew_status() -> dict:
        return dew.status() if dew else {"heater": None}

    @app.post("/api/dew")
    async def dew_set(body: DewBody) -> dict:
        if dew is None:
            raise HTTPException(409, "dew control is not running")
        return await _run(lambda: dew.set_mode(body.mode, body.percent, body.heater))

    @app.post("/api/dew/camera")
    async def dew_camera(body: dict) -> dict:  # {"device": "...", "mode": "auto" | "on" | "off"}: a camera's own heater
        if dew is None:
            raise HTTPException(409, "dew control is not running")
        return {"cameras": await _run(lambda: dew.cameras.set_mode(str(body.get("device", "")), str(body.get("mode", ""))))}

    @app.get("/api/mount")
    async def mount_status() -> dict:
        return await _run(mount.status)

    @app.post("/api/mount/stall/clear")
    async def mount_stall_clear(body: dict) -> dict:  # {"confirm": true}: a person checked the mount after a stall
        await _run(lambda: mount.clear_stall(bool(body.get("confirm"))))
        return {"ok": True}

    @app.post("/api/mount/stop")
    async def mount_stop() -> dict:
        if suncentre.run.state == "running":   # STOP ends a Sun centring (search) too
            suncentre.stop("STOP pressed on the page")
        centerer._cancel.set()  # noqa: SLF001 - STOP also ends a centring run
        flip.cancel()  # ... and a meridian flip (the Autorun stops with it)
        hscan.cancel()  # ... and a horizon scan
        sattrack._cancel.set()  # noqa: SLF001 - ... and satellite tracking
        await _run(rotator.stop)  # ... and the rotator
        guidecal.cancel()  # ... and a guide calibration trip
        aligner._stop.set()  # noqa: SLF001 - ... and a polar alignment run
        await _run(mount.stop)
        return {"ok": True}

    @app.post("/api/mount/nudge")
    async def mount_nudge(body: NudgeBody) -> dict:
        stopped = ""
        if suncentre.auto:
            # centring by hand must not be fought by an automatic Centre: a
            # nudge by hand ends an automatic centring first, and says so
            who = suncentre.run.started_by
            suncentre.stop(f"you nudged {body.direction} by hand")
            await _run(lambda: suncentre.wait_stopped(15.0))
            stopped = f"stopped the automatic Sun centring (started {who}): you are centring by hand"
        out = await _run(lambda: mount.nudge(body.direction, body.seconds, body.rate))
        if stopped and isinstance(out, dict):
            out = {**out, "stopped_centring": stopped}
        return out

    # the Sun master (sunmaster.py). "Sync on the Sun": the Sun is centred in the view (by hand or by eye),
    # so the mount is told it points at the Sun, through the app's own sync (the kept Sun offset and the Go To miss
    # record are updated, unlike a sync made behind the app's back); this rig is then the Sun master
    @app.get("/api/sun/master")
    async def sun_master() -> dict:
        return await _run(sunmaster.status)

    @app.post("/api/sun/master/settings")
    async def sun_master_settings(body: dict) -> dict:
        return await checked(lambda: sunmaster.set_peers(list(body.get("peers") or [])))

    @app.get("/api/sun/master/peer")
    async def sun_master_peer() -> dict:
        return {"peer": await _run(sunmaster.peer_master)}

    @app.post("/api/mount/sync_sun")
    async def mount_sync_sun(body: dict, request: Request) -> dict:
        def go() -> dict:
            if not body.get("confirm"):
                raise DeviceError("syncing tells the mount it points at the Sun: confirm the Sun is centred first")
            if suncentre.run.state == "running":
                raise DeviceError("a Sun centring is running: let it finish (it syncs by itself)")
            if suncentre.sun_radec is None:
                raise DeviceError("this rig does not know where the Sun is (no site yet)")
            ra, dec = suncentre.sun_radec()
            before = suncentre._radec()  # noqa: SLF001 - the mount's own idea before the sync
            mount.sync(ra, dec)
            note = suncentre._keep_offset(before, (ra, dec)) if before is not None else ""  # noqa: SLF001
            err = suncentre._sep_arcmin(before, (ra, dec)) if before is not None else None  # noqa: SLF001
            sunmaster.record_sync(err, "by hand")
            activity.record("mount", "synced on the Sun by hand" + (f" (it was {err:.1f}' off)" if err is not None
                                                                    else "") + ": this rig is the Sun master",
                            caller(request))
            return {"ok": True, "was_off_arcmin": None if err is None else round(err, 1), "note": note,
                    "master": sunmaster.status()}
        return await checked(go)

    @app.post("/api/mount/tracking")
    async def mount_tracking(body: TrackBody) -> dict:
        await _run(lambda: mount.set_tracking(body.on))
        return {"ok": True, "tracking": body.on}

    @app.post("/api/mount/park")
    async def mount_park(body: dict | None = None) -> dict:  # {roof_open?: Park may go by Home, direct?: mount's route}
        b = body or {}
        op = await _run(lambda: mount.park(roof_open=bool(b.get("roof_open")), direct=bool(b.get("direct"))))
        return {"ok": True, "operation": op.__dict__}

    @app.post("/api/mount/home")
    async def mount_home(body: HomeBody) -> dict:
        op = await _run(lambda: mount.home(body.confirm))
        return {"ok": True, "operation": op.name}

    def parse_target(body: GotoBody) -> tuple[float, float, bool]:
        try:
            ra, dec = astro.parse_hours(body.ra), astro.parse_degrees(body.dec)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if body.epoch.upper() not in ("J2000", "JNOW"):
            raise HTTPException(400, 'epoch must be "J2000" or "JNow"')
        return ra, dec, body.epoch.upper() == "J2000"

    @app.post("/api/mount/goto/check")
    async def mount_goto_check(body: GotoBody) -> dict:
        ra, dec, j2000 = parse_target(body)
        if j2000:
            ra, dec = astro.precess_from_j2000(ra, dec, astro.now())
        return await _run(lambda: mount.describe_target(ra, dec, body.label))

    def guiding_now() -> bool:
        return bool(guide and guide.connected and guide.app_state in ("Guiding", "LostLock", "Paused"))

    def guide_after(label: str, finished: Callable[[], str]) -> None:
        """A Go To from the page moved the scope while PHD2 guided: guide again once it is there (people forget,
        and the frames trail). ``finished``: the move's state ("running" until it ends)."""
        def wait_and_guide() -> None:
            deadline = time.monotonic() + 900
            state = "running"
            while time.monotonic() < deadline:
                state = finished()
                if state not in ("running", "idle", ""):
                    break
                time.sleep(1.0)
            if state != "done":
                log.info("not guiding again: the Go To to %s ended %s", label or "the target", state)
                return
            try:
                assert guide is not None
                guide.guide(True)
                log.info("guiding again after the Go To to %s", label or "the target")
                guide.alerts.append({"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     "text": f"guiding again on {label or 'the target'} after the Go To", "level": "ok"})
            except Exception as exc:  # noqa: BLE001 - reported on the guide panel
                log.warning("could not guide again after the Go To: %s", exc)
                if guide is not None:
                    guide.alerts.append({"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                         "text": f"guiding did not restart after the Go To: {exc}", "level": "warn"})
        threading.Thread(target=wait_and_guide, name="guide-after-goto", daemon=True).start()

    @app.post("/api/mount/goto")
    async def mount_goto(body: GotoBody) -> dict:
        busy = plan_running()
        if busy and not body.during_plan:
            # a stray click on the sky map must not send the scope off in the middle of a plan (frames would be
            # spoiled): a Go To during a plan needs its own confirm
            raise HTTPException(409, f"plan running: {busy}. A Go To now moves the scope off its target in the middle "
                                     "of the plan; stop the plan first, or confirm to go anyway")
        ra, dec, j2000 = parse_target(body)
        follow = body.confirm and body.resume_guiding and guiding_now()
        if follow:   # stopped first: PHD2 would chase its star across the sky during the slew
            await _run(lambda: guide.guide(False))  # type: ignore[union-attr]
        if body.center:  # the solver reports J2000: centre on the J2000 position
            r2000, d2000 = (ra, dec) if j2000 else astro.precess_to_j2000(ra, dec, astro.now())
            run = await _run(lambda: centerer.center(r2000, d2000, body.label, body.confirm,
                                                     check_horizon=not body.ignore_horizon))
            for _ in range(15):   # a refusal comes at once: say so (not "ok" for a parked mount)
                if run.state != "running":
                    break
                await asyncio.sleep(0.1)
            if run.state == "failed":
                raise HTTPException(409, run.error or "centring failed")
            if follow:
                guide_after(body.label, lambda: run.state)
            return {"ok": True, "operation": "center", "run": run.id, "guide_after": follow}
        op = await _run(lambda: mount.goto(ra, dec, body.confirm, body.label, j2000,
                                           check_horizon=not body.ignore_horizon))
        if follow:
            guide_after(body.label, lambda: op.state)
        return {"ok": True, "operation": op.name, "guide_after": follow}

    @app.post("/api/center/solve")
    async def center_solve() -> dict:
        run = await _run(centerer.solve_here)
        return {"ok": True, "operation": "solve", "run": run.id}

    @app.post("/api/center/stop")
    async def center_stop() -> dict:
        centerer.cancel()
        return {"ok": True}

    @app.post("/api/center/settings")
    async def center_settings(body: dict) -> dict:
        return await _run(lambda: centerer.update_settings(body))

    @app.get("/api/sequence")
    async def sequence_status() -> dict:
        return await _run(seq.status)

    @app.post("/api/sequence/plan")
    async def sequence_plan(body: dict) -> dict:
        return await _run(lambda: seq.set_plan(body))

    @app.get("/api/sequence/history")
    async def sequence_history(limit: int = 30) -> dict:
        """Every plan run's night report (Reports/Nights),
        newest first: date, plan, how it ended, frames taken of planned, hours, the objects, and its report page."""
        from . import nightreport  # noqa: PLC0415
        return await _run(lambda: {"runs": nightreport.history(cfg.data_dir, limit)})

    @app.post("/api/sequence/edit")
    async def sequence_edit(body: dict) -> dict:
        """Move, skip or delete targets, also while the plan runs; "dry_run": the consequences only.
        {"ops": [{"op": "move", "index", "to"} | {"op": "enabled", "index", "enabled"} | {"op": "delete", "index"}], "dry_run"}
        Live while it runs: {"op": "end", "end_utc" | "add_min": N | "at": "dawn"} and, before it
        starts, {"op": "start", "start_utc" | "earlier_min": N | "at": "dusk"}; no restart, no refocus.
        {"op": "controls", "index", "row"?, "gain"?, "offset"?} sets a row's gain / offset (null = the rig's
        default for lights)."""
        return await _run(lambda: seq.edit(body.get("ops") or [], bool(body.get("dry_run"))))

    @app.post("/api/sequence/import")
    async def sequence_import(body: Any) -> dict:  # an ASIAIR plan.json (list or object)
        return await _run(lambda: seq.import_plan(body))

    @app.post("/api/sequence/redate")
    async def sequence_redate(body: dict | None = None) -> dict:
        """Move the loaded plan to tonight (or by "days"); "reset_counts": the full counts
        again; "dry_run": the result only. {"days"?, "reset_counts"?, "dry_run"?}"""
        b = body or {}
        days = b.get("days")
        return await _run(lambda: seq.redate(None if days in (None, "") else int(days), bool(b.get("reset_counts")),
                                             bool(b.get("dry_run"))))

    @app.post("/api/alerts/send")
    async def alerts_send(body: dict) -> dict:
        """An alert to the user's phone from the assistant or another tool, with the usual
        limits (repeats, the day's cap). {"title", "text", "level": warn|bad|ok}"""
        title = re.sub(r"[^\w .,:()'-]", "", str(body.get("title") or "AstroCave"))[:60]
        text = str(body.get("text") or "")[:1500]
        level = body.get("level") if body.get("level") in ("bad", "warn", "ok") else "warn"
        if not text.strip():
            raise HTTPException(400, "text: what to say")
        sent = notifier.send(title, text, level)
        if not sent:
            raise HTTPException(409, "not sent: alerts are off, or the same alert went out a short while ago")
        return {"sent": True}

    @app.post("/api/sequence/preposition")
    async def sequence_preposition(body: dict) -> dict:
        """Pre-positioning before the plan (not at the last
        moment): while a loaded plan WAITS for its start, Go To its own first target (with frames left), without
        stopping the plan; its start time and counts stay. Only that target, only while waiting; the Go To's own
        checks (park, horizon, roof words on the page) still apply."""
        if not body.get("confirm"):
            raise HTTPException(400, "confirm the Go To to the plan's first target")
        st = seq.status()
        if st.get("state") != "waiting":
            raise HTTPException(409, f"the plan is {st.get('state') or 'not loaded'}: pre-positioning is only for a "
                                     "plan waiting for its start")
        first = next((t for t in (seq.plan.targets if seq.plan else []) if t.left), None)
        if first is None or first.ra_hours is None:
            raise HTTPException(409, "the plan's first target has no position to go to")
        return await mount_goto(GotoBody(ra=first.ra_hours, dec=first.dec_deg, label=first.name, confirm=True,
                                         center=bool(body.get("center", False)), during_plan=True))

    @app.post("/api/sequence/start")
    async def sequence_start() -> dict:
        await _run(seq.start)
        return {"ok": True}

    @app.post("/api/calibration/start")
    async def calibration_start() -> dict:
        """Start the loaded plan only when it is darks and bias alone, with the mount parked: no target with a place in the sky (so no Go To,
        no unpark), no lights or flats (the assistant's darks-and-bias start, without the roof's words;
        any other plan needs the plan start, with them)."""
        def go() -> dict:
            plan = seq.status().get("plan") or {}
            targets = plan.get("targets") or []
            if not targets:
                raise DeviceError("no plan is loaded: load the darks-and-bias plan first")
            for t in targets:
                if t.get("ra_hours") is not None or t.get("dec_deg") is not None:
                    raise DeviceError(f"the loaded plan has a target in the sky ({t.get('name')}): not a "
                                      "darks-and-bias plan; start it as a plan")
                kinds = {str(r.get("kind") or "light") for r in t.get("rows") or []}
                if not kinds or not kinds <= {"dark", "bias"}:
                    raise DeviceError(f"the loaded plan takes {', '.join(sorted(kinds)) or 'nothing'}: only darks "
                                      "and bias start here")
            try:   # darks and bias are best taken parked (the camera angle can still turn)
                parked = bool(mount.status()["park"].get("parked"))
            except Exception:  # noqa: BLE001 - cannot tell: not started
                parked = False
            if not parked:
                raise DeviceError("the mount is not parked: darks and bias are taken parked. Park it first")
            seq.start()
            return {"ok": True, "plan": plan.get("name")}
        return await _run(go)

    @app.post("/api/sequence/stop")
    async def sequence_stop(body: dict | None = None) -> dict:
        """Stop the plan. A frame within 30 s of its end is let finish and save first, unless {"now": true} or a
        second Stop."""
        now = bool((body or {}).get("now"))
        await _run(lambda: seq.stop(now=now))
        return {"ok": True, "step": seq.step}

    @app.post("/api/sequence/clear")
    async def sequence_clear() -> dict:
        """Unload the plan (so the assistant can cancel a loaded plan too). Refused
        while a plan runs or waits: Stop it first."""
        return await _run(lambda: seq.set_plan({"name": "Plan", "targets": []}))

    @app.post("/api/sequence/reset")
    async def sequence_reset() -> dict:
        return await _run(seq.reset)

    @app.get("/api/flip")
    async def flip_status() -> dict:
        return await _run(flip.status)

    @app.post("/api/guide/calibrate")
    async def guide_calibrate(body: dict) -> dict:
        """Slew to the calibration spot (Dec 0), calibrate PHD2, slew back and re-centre."""
        return asdict(await _run(lambda: guidecal.start(bool(body.get("confirm")), bool(body.get("resume_guiding")))))

    @app.post("/api/guide/calibrate/stop")
    async def guide_calibrate_stop() -> dict:
        guidecal.cancel()
        return {"ok": True}

    @app.post("/api/flip/now")
    async def flip_now(body: dict) -> dict:
        return asdict(await _run(lambda: flip.flip_now(bool(body.get("confirm")))))

    @app.post("/api/flip/hold")
    async def flip_hold(body: dict) -> dict:  # {"hold": true}: no automatic flip for this target; false: allow again
        return await _run(lambda: flip.hold(bool(body.get("hold", True))))

    @app.post("/api/flip/settings")
    async def flip_settings(body: dict) -> dict:
        return await _run(lambda: flip.update_settings(body))

    def calibration_for_now() -> dict:   # on the side of the target the scope is on (its last Go To)
        last = mount.last_goto or {}
        return mount.calibration_target(last.get("ra_hours"), last.get("dec_deg"))

    @app.get("/api/mount/calibration-spot")
    async def mount_calibration_spot() -> dict:
        return await _run(calibration_for_now)

    @app.post("/api/mount/goto-calibration-spot")
    async def mount_goto_calibration(body: HomeBody) -> dict:
        def go() -> Operation:
            t = calibration_for_now()
            return mount.goto(t["ra_hours"], t["dec_deg"], body.confirm, "the calibration spot")
        op = await _run(go)
        return {"ok": True, "operation": op.name}

    @app.post("/api/mount/unpark")
    async def mount_unpark() -> dict:
        await _run(mount.unpark)
        return {"ok": True}

    @app.post("/api/mount/park-position")
    async def mount_save_park() -> dict:
        pos = await _run(mount.save_park)
        return {"ok": True, "position": pos.__dict__}

    @app.post("/api/mount/options")
    async def mount_options(body: dict) -> dict:  # {"custom_park": bool}
        return await _run(lambda: mount.set_options(body))

    @app.post("/api/mount/park-here")
    async def mount_park_here(body: dict) -> dict:
        try:
            alt, az = float(body["alt"]), float(body["az"]) % 360.0
        except (KeyError, TypeError, ValueError):
            raise HTTPException(400, "alt and az (degrees) are needed") from None
        op = await _run(lambda: mount.park_here(alt, az, bool(body.get("confirm"))))
        return {"ok": True, "operation": op.__dict__}

    @app.websocket("/api/events")
    async def events(ws: WebSocket) -> None:
        if not authorized(ws.headers, ws.query_params, ws.cookies):
            await ws.close(code=4401)
            return
        await ws.accept()

        async def gone() -> None:
            # notice the browser leaving even when a send would not fail (older Starlette queues sends)
            try:
                while (await ws.receive()).get("type") != "websocket.disconnect":
                    pass
            except Exception:
                return

        watcher = asyncio.create_task(gone())
        try:
            while not watcher.done():
                await ws.send_json(await asyncio.to_thread(full_status))
                await asyncio.wait({watcher}, timeout=1.0)
        except (WebSocketDisconnect, RuntimeError, OSError):
            return
        finally:
            watcher.cancel()

    page_cache: dict = {}

    @app.get("/")
    async def index() -> Response:
        # always revalidate: an updated AstroCave must never leave an old page in the browser.
        # the page's version is the app's, written in as it is served. A page with a stale version would see
        # "AstroCave was updated" on every load and reload, over and over
        f = STATIC / "index.html"
        mt = f.stat().st_mtime
        if page_cache.get("mt") != mt:
            text = f.read_text(encoding="utf-8")
            text, n = re.subn(r"const PAGE_VERSION = '[^']*';", f"const PAGE_VERSION = '{VERSION}';", text, count=1)
            if n != 1:
                log.warning("index.html: no PAGE_VERSION line to set")
            page_cache.update(mt=mt, body=text.encode("utf-8"))
        return Response(page_cache["body"], media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-cache, must-revalidate"})

    # sign-in, accounts and API tokens; the scripts' stable reads (/api/v1)
    app.include_router(accounts_api.routes(
        accounts, lambda text, who, **d: activity.record("action", text, who, **d), _run))

    def v1_weather() -> dict:
        weather.refresh()   # as GET /api/weather: at most hourly from the internet, else the last forecast
        try:
            hours, tonight = weather.hours(1), weather.summary()
        except Exception:  # noqa: BLE001 - no forecast yet (or no site): the status alone
            hours, tonight = [], None
        return apiv1.weather(weather.status(), hours, tonight)

    from types import SimpleNamespace  # noqa: PLC0415
    from . import nightreport as _nights  # noqa: PLC0415
    app.include_router(apiv1.router(SimpleNamespace(
        version=VERSION, mount=mount.status, camera=cam.status, sequence=seq.status, roof=roof.brief,
        camera_user=camera_user, update=updates.status, weather=v1_weather,
        nights=lambda n: _nights.history(cfg.data_dir, n), jobs=transientjobs.status, discoveries=discoveries.list,
        survey=trsurvey.status), _run))

    def openapi_with_auth() -> dict:
        """/api/docs shows how to sign in: a personal API token (Bearer) or the page's session cookie."""
        if app.openapi_schema:
            return app.openapi_schema
        from fastapi.openapi.utils import get_openapi  # noqa: PLC0415
        s = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes,
                        tags=app.openapi_tags)
        s.setdefault("components", {})["securitySchemes"] = {
            "bearerAuth": {"type": "http", "scheme": "bearer", "bearerFormat": "acv_ token",
                           "description": "A personal API token (Settings → Accounts → My API tokens)"},
            "cookieAuth": {"type": "apiKey", "in": "cookie", "name": SESSION_COOKIE,
                           "description": "The page's sign-in (POST /api/auth/login)"}}
        s["security"] = [{"bearerAuth": []}, {"cookieAuth": []}]
        app.openapi_schema = s
        return s
    app.openapi = openapi_with_auth

    return app
