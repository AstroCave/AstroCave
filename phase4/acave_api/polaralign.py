"""Polar alignment with the main camera: three plate solves around the RA axis, then live knob readout.

1. Solve where the scope points; turn only the RA axis by ``step`` degrees (a goto that keeps the mount's
   own Dec, so the Dec axis does not move), solve again; once more, solve a third time; turn back to the
   start and solve a fourth time there (the knob readout works best near the meridian, where the user
   pointed). Moves go the way that keeps the mount on its pier side (it never flips): the user confirms
   them first.
2. The image centres, as directions in the local sky (east, north, up), lie on a circle around the
   mount's RA axis: the normal of their plane is the axis. Its distance from the celestial pole is the
   polar error (altitude: + too high; azimuth: + the axis points east of the pole, arcmin on the sky,
   as in polar.py). Only the image centres are used, not the solver's rotation angle.
3. Adjusting: tracking stays on and the camera keeps solving. Between two solves the mount turned about
   its axis A by the tracked time, and the knobs turned the whole mount by a small rotation Q: azimuth
   about the vertical, altitude about the east-west line. The image centre then is
   b = Q R(A, -w dt) b_ref (whenever the knobs were turned), which gives Q's two angles, and the axis
   is now Q A.

Directions are physical: the solved (catalogue) position lifted by refraction, since the camera points
where the star appears. The target is the true (unrefracted) pole.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np
from acave_devices.errors import ConfigError, DeviceError

from . import astro
from .polar import W, refraction_arcsec

log = logging.getLogger(__name__)

ARCMIN = 180 * 60 / math.pi
STEP_DEG = (10.0, 40.0)  # RA turn per move: allowed range
LIVE_MAX_S = 45 * 60  # the live readout stops by itself after this long


# ----------------------------------------------------------------------------------------- geometry
def enu(alt_deg: float, az_deg: float) -> np.ndarray:
    a, z = math.radians(alt_deg), math.radians(az_deg)
    return np.array([math.cos(a) * math.sin(z), math.cos(a) * math.cos(z), math.sin(a)])


def altaz_of(v: np.ndarray) -> tuple[float, float]:
    v = v / np.linalg.norm(v)
    return math.degrees(math.asin(max(-1.0, min(1.0, float(v[2]))))), math.degrees(math.atan2(v[0], v[1])) % 360.0


def rot(axis: np.ndarray, ang: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * kx + (1 - math.cos(ang)) * kx @ kx


def boresight(ra_j2000_h: float, dec_j2000: float, t: datetime, lat: float, lon: float) -> np.ndarray:
    """Where the camera physically points (east, north, up) when it solved at J2000 (ra, dec) at time t."""
    ra, dec = astro.precess_from_j2000(ra_j2000_h, dec_j2000, t)
    ha = astro.hour_angle(t, lon, ra)
    alt, az = astro.altaz(ha, dec, lat)
    return enu(alt + refraction_arcsec(alt) / 3600.0, az)


def pole(lat: float) -> np.ndarray:
    """The north celestial pole (east, north, up): below the horizon in the south."""
    return enu(lat, 0.0)


def axis_from_points(points: list[np.ndarray], lat: float) -> np.ndarray:
    """The mount's RA axis (towards its north end) from three or more image centres around it."""
    if len(points) < 3:
        raise ConfigError("need three image centres")
    p = np.array(points)
    c = p.mean(axis=0)
    # the plane's normal: the direction of least spread (exact for three points, least squares beyond)
    n = np.linalg.svd(p - c)[2][-1]
    n = n / np.linalg.norm(n)
    return n if n @ pole(lat) > 0 else -n


def errors(axis_north: np.ndarray, lat: float) -> dict:
    """Altitude (+ too high) and azimuth (+ east of the pole, on the sky) error of the axis's elevated end."""
    north = lat >= 0
    end = axis_north if north else -axis_north
    p = pole(lat) if north else -pole(lat)
    up = np.array([0.0, 0.0, 1.0])
    to_zenith = up - (up @ p) * p          # from the pole towards the zenith
    to_zenith /= np.linalg.norm(to_zenith)
    east = np.array([1.0, 0.0, 0.0])        # the pole is on the meridian: east is square to it
    d = end - (end @ p) * p
    alt, az = float(d @ to_zenith) * ARCMIN, float(d @ east) * ARCMIN
    return {"alt_arcmin": round(alt, 2), "az_arcmin": round(az, 2), "total_arcmin": round(math.hypot(alt, az), 2),
            "az_turn_arcmin": round(az / max(0.05, math.cos(math.radians(lat))), 2)}


def knob_separation(c: np.ndarray) -> float:
    """How differently an azimuth and an altitude turn move an image centre at ``c``: 1 square .. 0 alike."""
    m = np.stack([np.cross([0.0, 0.0, 1.0], c), np.cross([1.0, 0.0, 0.0], c)], axis=1)
    s = np.linalg.svd(m, compute_uv=False)
    return float(s[-1] / max(s[0], 1e-12))


def knob_turn(axis_north: np.ndarray, ref: np.ndarray, now: np.ndarray, tracked_s: float) -> tuple[np.ndarray, float, float, float]:
    """The axis after the knobs moved the image centre from ``ref`` to ``now`` (tracking turned it about the
    axis for ``tracked_s``): (new axis, azimuth turn rad, altitude turn rad, how well the two are told
    apart: 1 good .. 0 not at all)."""
    up, ew = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    # where tracking alone would have taken the centre: about the axis as it was (b = Q R(A, -w t) ref)
    c = rot(axis_north, -W * tracked_s) @ ref
    m = np.stack([np.cross(up, c), np.cross(ew, c)], axis=1)
    sol = np.zeros(2)
    for _ in range(3):   # Gauss-Newton: the turns are small, so this settles at once
        q = rot(up, sol[0]) @ rot(ew, sol[1])
        jac = np.stack([np.cross(up, q @ c), rot(up, sol[0]) @ np.cross(ew, rot(ew, sol[1]) @ c)], axis=1)
        step, *_ = np.linalg.lstsq(jac, now - q @ c, rcond=None)
        sol = sol + step
        if np.abs(step).max() < 1e-10:
            break
    a = rot(up, sol[0]) @ rot(ew, sol[1]) @ axis_north
    s = np.linalg.svd(m, compute_uv=False)
    return a, float(sol[0]), float(sol[1]), float(s[-1] / max(s[0], 1e-12))


# --------------------------------------------------------------------------------------- the run
@dataclass
class AlignRun:
    state: str = "idle"  # idle | measuring | adjusting | done | failed | cancelled
    step: str = ""
    error: str = ""
    direction: str = ""  # east | west: the way the RA axis turns
    step_deg: float = 0.0
    points: list[dict] = field(default_factory=list)
    result: dict = field(default_factory=dict)  # the measured error
    live: dict = field(default_factory=dict)  # the error now, while adjusting
    started_utc: str = ""
    finished_utc: str = ""


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PolarAlign:
    def __init__(self, mount, center, site: Callable[[], tuple[float, float]], clock=time.time, sleep=time.sleep,
                 settle_s: float = 2.0, moon: Callable[[], tuple[float, float, float]] | None = None) -> None:
        self.mount, self.center, self.site = mount, center, site
        # the Moon now: (RA of date h, Dec deg, illuminated fraction); its glare spoils solves near it
        self.moon = moon or (lambda: _moon_now(self.clock()))
        self.clock, self.sleep, self.settle_s = clock, sleep, settle_s
        self.run = AlignRun()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._axis: np.ndarray | None = None

    # ----------------------------------------------------------------- planning
    def plan(self, step_deg: float = 25.0, start: str = "auto") -> dict:
        """The moves the measurement will make, for the user to confirm. ``start``: "auto" slews first to a
        spot near the meridian that suits the measurement and the knob readout (unless the scope already
        points at one); "here" starts where the scope points now."""
        if not STEP_DEG[0] <= step_deg <= STEP_DEG[1]:
            raise ConfigError(f"the RA step must be {STEP_DEG[0]:g}-{STEP_DEG[1]:g} degrees")
        if start not in ("auto", "here"):
            raise ConfigError("start must be auto or here")
        st = self.mount.status()
        pos = st.get("position")
        if not st.get("connected") or not pos:
            raise DeviceError("the mount is not connected")
        if getattr(self.mount, "parked", False):
            raise DeviceError("the mount is parked; unpark it first")
        lat, _ = self.site()
        here = self._plan_from(pos, step_deg, lat)
        if start == "here" or (not here["problem"] and not here["warning"] and abs(pos["ha_hours"]) <= 1.5
                               and abs(pos["dec_deg"]) <= 70):
            if abs(pos["dec_deg"]) > 70:
                raise DeviceError("point away from the pole (Dec within +-70 deg; best near the meridian, Dec 0-40): "
                                  "near the pole an RA turn hardly moves the image centre")
            return {**here, "goto": None}
        spot = self._start_spot(pos, step_deg, lat)
        if spot is None:
            return {**here, "goto": None, "problem": "found no starting point near the meridian whose RA turns stay "
                    "above the horizon limits and away from the Moon: point the scope yourself and choose 'where it points now'"}
        p = spot["plan"]
        g = spot["goto"]
        p["text"] = (f"First the mount slews to a starting point near the meridian (RA {g['ra_hours']:.2f} h, Dec "
                     f"{g['dec_deg']:.0f} deg: altitude {g['alt_deg']:.0f}, azimuth {g['az_deg']:.0f}). " + p["text"]
                     .replace("back to where it is now", "back to that point")
                     .replace(f"to the {p['direction']}", "the way that keeps the pier side the mount takes there"))
        return {**p, "goto": g}

    def _plan_from(self, pos: dict, step_deg: float, lat: float, pier: str | None = None) -> dict:
        """The three RA moves from ``pos`` (mount coordinates, with its hour angle and pier side)."""
        pier = pos.get("pier_side", "") if pier is None else pier
        # keep the pier side: on the east side of the pier the scope looks west (hour angle > 0) and turning
        # further west never flips; on the west side the same holds for the east
        direction = "west" if pier == "PIER_EAST" else "east" if pier == "PIER_WEST" else \
            ("west" if pos["ha_hours"] >= 0 else "east")
        sign = 1.0 if direction == "west" else -1.0   # west: the hour angle grows, RA falls
        moves = []
        for k in (1, 2, 0):   # out twice, then back to the start
            ra = (pos["ra_hours"] - sign * k * step_deg / 15.0) % 24.0
            where = self.mount.describe_target(ra, pos["dec_deg"], f"polar alignment {k}")
            moves.append({"ra_hours": round(ra, 5), "dec_deg": pos["dec_deg"], "alt_deg": round(where["alt_deg"], 1),
                          "az_deg": round(where["az_deg"], 1), "problem": where["problem"]})
        names = ("the first turn", "the second turn", "the start position")
        problem = next((f"{names[i]}: {m['problem']}; point nearer the meridian, or use a smaller step"
                        for i, m in enumerate(moves) if m["problem"]), "")
        mra, mdec, lit = self.moon()
        limit = moon_limit_deg(lit)
        for i, m in enumerate(moves):
            m["moon_deg"] = round(astro.separation_deg(m["ra_hours"], m["dec_deg"], mra, mdec), 1)
        if not problem:
            near = next((i for i, m in enumerate(moves) if m["moon_deg"] < limit), None)
            if near is not None:
                problem = (f"{names[near]} is {moves[near]['moon_deg']:.0f} deg from the Moon ({lit * 100:.0f} % lit; "
                           f"solves need {limit:.0f} deg): start on the other side of the meridian, or use a "
                           "smaller step")
        text = (f"The mount turns only its RA axis: twice by {step_deg:g} deg to the {direction}, then back to where "
                f"it is now, with the Dec axis and pier side unchanged, solving a frame at each stop. Tracking stays on.")
        # how well the knob readout will tell azimuth from altitude here (it is weak near the zenith and
        # near the east and west horizon)
        alt0, az0 = astro.altaz(pos["ha_hours"], pos["dec_deg"], lat)
        sep = knob_separation(enu(alt0, az0))
        warning = "" if sep > 0.3 else ("the knob readout works best with the scope near the meridian, not near the "
                                        "zenith or low in the east or west: point there first for the adjusting")
        return {"direction": direction, "step_deg": step_deg, "moves": moves, "problem": problem, "text": text,
                "dec_deg": pos["dec_deg"], "pier_side": pier, "warning": warning, "separation": round(sep, 2)}

    def _start_spot(self, pos: dict, step_deg: float, lat: float) -> dict | None:
        """A starting point just off the meridian, about 50 deg up on the equator's side of the zenith (where
        the knob readout tells azimuth from altitude well), whose RA turns away from the meridian stay clear
        of the horizon limits. Of the two sides, the one whose lowest stop is highest."""
        lst = pos["ra_hours"] + pos["ha_hours"]   # the mount's own sidereal time: its coordinates stay consistent
        s = 1.0 if lat >= 0 else -1.0
        dec0 = lat - s * 40.0
        best = None
        for dd in (0.0, 10.0, -10.0, 20.0):
            dec = max(-60.0, min(60.0, dec0 + s * dd))
            for ha, pier in ((-0.3, "PIER_WEST"), (0.3, "PIER_EAST")):   # normal pier sides: turns go away from the meridian
                at = {"ra_hours": (lst - ha) % 24.0, "dec_deg": dec, "ha_hours": ha, "pier_side": pier}
                where = self.mount.describe_target(at["ra_hours"], dec, "polar alignment start")
                if where["problem"]:
                    continue   # (the Moon is checked with the moves: the start is one of them)
                p = self._plan_from(at, step_deg, lat)
                if p["problem"] or p["warning"]:
                    continue
                low = min(m["alt_deg"] for m in p["moves"])
                if best is None or low > best[0]:
                    best = (low, {"plan": p, "goto": {"ra_hours": round(at["ra_hours"], 5), "dec_deg": round(dec, 3),
                                                      "alt_deg": where["alt_deg"], "az_deg": where["az_deg"]}})
            if best:
                break   # the nearest Dec to the best one that works
        return best[1] if best else None

    # ------------------------------------------------------------------- control
    def start(self, confirm: bool, step_deg: float = 25.0, start: str = "auto") -> AlignRun:
        if not confirm:
            raise DeviceError("polar alignment slews the mount: it needs confirming")
        if self._thread and self._thread.is_alive():
            raise DeviceError("polar alignment is already running")
        p = self.plan(step_deg, start)
        if p["problem"]:
            raise DeviceError(f"cannot turn the RA axis that way: {p['problem']}")
        self._stop.clear()
        self.center._cancel.clear()  # noqa: SLF001 - an earlier STOP must not cancel this run's frames
        self.run = AlignRun("measuring", "starting", direction=p["direction"], step_deg=step_deg, started_utc=_utc())
        self._thread = threading.Thread(target=self._work, args=(self.run, p), name="polar-align", daemon=True)
        self._thread.start()
        return self.run

    def stop(self) -> AlignRun:
        """Stop measuring or end the live readout (the mount stays where it is, tracking)."""
        self._stop.set()
        if self.run.state in ("measuring",):
            try:
                self.mount.stop()
            except Exception:  # noqa: BLE001 - stopping must not fail
                log.exception("stopping the mount")
        return self.run

    def status(self) -> dict:
        return asdict(self.run)

    # --------------------------------------------------------------------- work
    def _solve(self) -> tuple[np.ndarray, float, dict]:
        """Take and solve a frame: (where the camera points, when (unix s, mid-exposure), the solution)."""
        lat, lon = self.site()
        sol, t_mid = self.center.solve_for_alignment()
        t = datetime.fromtimestamp(t_mid, timezone.utc)
        return boresight(sol["ra_deg"] / 15.0, sol["dec_deg"], t, lat, lon), t_mid, sol

    def _turn(self, ra: float, dec: float, pier: str, k: int) -> None:
        op = self.mount.goto(ra, dec, confirm=True, label=f"polar alignment {k}", wait=True)
        if op.state != "done":
            raise DeviceError(f"the RA turn did not finish: {op.error or op.state}")
        pos = self.mount.status().get("position") or {}
        if pier and pos.get("pier_side") and pos["pier_side"] != pier:
            raise DeviceError("the mount changed pier side during the turn: point closer to the meridian on the "
                              "other side, or use a smaller step, and start again")
        if abs(pos.get("dec_deg", dec) - dec) > 0.02:
            raise DeviceError(f"the Dec axis moved during the turn ({pos.get('dec_deg')} vs {dec}): the result would "
                              "be wrong")

    def _work(self, run: AlignRun, p: dict) -> None:
        try:
            lat, _ = self.site()
            if p.get("goto"):
                g = p["goto"]
                run.step = "slewing to the starting point near the meridian"
                op = self.mount.goto(g["ra_hours"], g["dec_deg"], confirm=True, label="polar alignment start", wait=True)
                if op.state != "done":
                    raise DeviceError(f"the slew to the starting point did not finish: {op.error or op.state}")
                if self._stop.is_set():
                    raise _Stopped
                self.sleep(self.settle_s)
                # the RA turns from where the mount really is now (its pier side decides their direction)
                p = self.plan(p["step_deg"], "here")
                if p["problem"]:
                    raise DeviceError(f"cannot turn the RA axis from the starting point: {p['problem']}")
                run.direction = p["direction"]
            pts, sols = [], []
            for k in range(4):
                if self._stop.is_set():
                    raise _Stopped
                if k:
                    m = p["moves"][k - 1]
                    run.step = (f"turning the RA axis {p['step_deg']:g} deg to the {p['direction']} ({k} of 2)" if k < 3
                                else "turning the RA axis back to the start")
                    self._turn(m["ra_hours"], p["dec_deg"], p["pier_side"], k)
                    self.sleep(self.settle_s)
                run.step = f"solving frame {k + 1} of 4"
                b, t, sol = self._solve()
                pts.append(b)
                sols.append((b, t))
                alt, az = altaz_of(b)
                run.points.append({"utc": datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%S"),
                                   "ra_hours": round(sol["ra_deg"] / 15.0, 5), "dec_deg": round(sol["dec_deg"], 4),
                                   "alt_deg": round(alt, 2), "az_deg": round(az, 2)})
            axis = axis_from_points(pts, lat)
            # each turn should be about the step (tracking adds a little): otherwise something else moved
            turns = []
            for (b0, _), (b1, _) in zip(sols[:3], sols[1:3]):
                u0, u1 = b0 - (b0 @ axis) * axis, b1 - (b1 @ axis) * axis
                turns.append(math.degrees(math.acos(max(-1.0, min(1.0, float(u0 @ u1) / (np.linalg.norm(u0) * np.linalg.norm(u1)))))))
            if any(not 0.6 * p["step_deg"] <= x <= 1.5 * p["step_deg"] + 1 for x in turns):
                raise DeviceError(f"the image centre turned {', '.join(f'{x:.1f}' for x in turns)} deg about the axis "
                                  f"for {p['step_deg']:g} deg steps: a solve or a move was wrong; try again")
            self._axis = axis
            run.result = {**errors(axis, lat), "turns_deg": [round(x, 2) for x in turns],
                          "axis_alt_deg": round(altaz_of(axis if lat >= 0 else -axis)[0], 4),
                          "axis_az_deg": round(altaz_of(axis if lat >= 0 else -axis)[1], 4),
                          "advice": advice(errors(axis, lat), lat)}
            log.info("polar alignment measured: %s", run.result)
            self._adjust(run, axis, sols[-1][0], sols[-1][1], lat)
        except _Stopped:
            run.state = "done" if run.result else "cancelled"
            run.step = "stopped"
        except Exception as exc:  # noqa: BLE001 - reported through the run
            run.state, run.error = "failed", str(exc)
            log.error("polar alignment failed: %s", exc)
        finally:
            restore = getattr(self.center, "restore_filter", None)
            if restore:
                restore()   # the imaging filter back, if the solve frames used another
            run.finished_utc = _utc()

    def _tracking(self) -> bool:
        try:
            return bool(self.mount.status().get("tracking"))
        except DeviceError:
            return False

    def _adjust(self, run: AlignRun, axis: np.ndarray, ref: np.ndarray, t_ref: float, lat: float) -> None:
        """Keep solving while the user turns the knobs; show the error that is left."""
        run.state, run.step = "adjusting", "turn the knobs; the error updates after each frame"
        run.live = {**run.result, "frames": 0}
        tracked, t_prev, on_prev = 0.0, t_ref, self._tracking()
        began = self.clock()
        while not self._stop.is_set():
            if self.clock() - began > LIVE_MAX_S:
                run.step = "live readout ended after 45 minutes: start again to check"
                break
            try:
                b, t, _ = self._solve()
            except Exception as exc:  # noqa: BLE001 - one failed solve (clouds, a knob turning) is not the end
                if self._stop.is_set():
                    break
                run.live = {**run.live, "problem": str(exc)}
                self.sleep(1.0)
                continue
            on = self._tracking()
            tracked += (t - t_prev) * (1.0 if on and on_prev else 0.5 if on or on_prev else 0.0)
            t_prev, on_prev = t, on
            new, d_az, d_alt, sep = knob_turn(axis, ref, b, tracked)
            e = errors(new, lat)
            run.live = {**e, "frames": run.live.get("frames", 0) + 1, "utc": _utc(), "advice": advice(e, lat),
                        "turned_az_arcmin": round(d_az * ARCMIN, 2), "turned_alt_arcmin": round(d_alt * ARCMIN, 2),
                        "tracking": on, "problem": "" if sep > 0.2 else
                        "the image centre is close to the zenith or the east/west horizon: azimuth and altitude "
                        "turns look alike there; the readout is unreliable"}
        run.state = "done"
        run.step = run.step if run.step.startswith("live readout ended") else "finished"


class _Stopped(Exception):
    pass


def moon_limit_deg(lit: float) -> float:
    """How far from the Moon a solve frame should be: 5 deg at new Moon, 25 deg at full."""
    return 5.0 + 20.0 * max(0.0, min(1.0, lit))


def _moon_now(t: float) -> tuple[float, float, float]:
    m = astro.moon(datetime.fromtimestamp(t, timezone.utc))
    return m["ra"], m["dec"], m["illumination"]


def advice(e: dict, lat: float) -> list[str]:
    north = lat >= 0
    out = []
    v = e["alt_arcmin"]
    out.append(f"Altitude: {abs(v):.1f}' too {'high' if v > 0 else 'low'}: {'lower' if v > 0 else 'raise'} it.")
    v = e["az_arcmin"]
    to = "west" if v > 0 else "east"
    hand = ("left" if to == "west" else "right") if north else ("right" if to == "west" else "left")
    out.append(f"Azimuth: {abs(v):.1f}' {'east' if v > 0 else 'west'} of the pole: turn it to the {to} "
               f"(to your {hand}, standing behind the mount facing the pole).")
    return out
