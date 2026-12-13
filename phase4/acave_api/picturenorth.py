"""Which way north points in the main camera's picture, without the Sun: from a night plate solve.

The Sun centring measures it with two test moves (``SunCentre.picture``), but only on a clear Sun. A plate solve's CD
matrix says the same of a star field, with no Sun picture needed. It holds while the
camera keeps its place on the rotator: a meridian flip turns the picture half round, and a rotator turn by an unknown
direction voids it until the next solve. The first clear Sun centring after a solve checks one against the other.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SAME_ROTATOR_DEG = 0.5   # the rotator this close to where it was at the solve: the picture lies the same way


def picture_angle(v: np.ndarray) -> float:
    """A direction in the picture (x right, y down) as degrees clockwise from up."""
    return round(float(np.degrees(np.arctan2(v[0], -v[1]))) % 360.0, 1)


def from_cd(cd: list[float] | tuple[float, ...]) -> dict:
    """North, east and mirror in the picture from a solve's CD matrix (east, north = CD @ (x, y); rows top-down,
    as the camera writes them: ROWORDER TOP-DOWN)."""
    inv = np.linalg.inv(np.array(cd, float).reshape(2, 2))
    north, east = inv @ np.array([0.0, 1.0]), inv @ np.array([1.0, 0.0])
    # seen on the sky, east is 90 deg anticlockwise of north (north up, east left); the other way: a mirror
    mirrored = float(north[0] * east[1] - north[1] * east[0]) > 0
    return {"north_deg": picture_angle(north), "east_deg": picture_angle(east), "mirrored": mirrored}


def turned(a: float, b: float) -> float:
    """b - a in degrees, -180..180."""
    return round((b - a + 540.0) % 360.0 - 180.0, 1)


class PictureNorth:
    def __init__(self, state_dir: Path, rotator_angle: Callable[[], float | None],
                 pier: Callable[[], str]) -> None:
        self.file = Path(state_dir) / "picture-north.json"
        self.rotator_angle, self.pier = rotator_angle, pier
        self.saved: dict | None = None
        try:
            self.saved = json.loads(self.file.read_text())
        except (OSError, ValueError):
            pass

    def solved(self, sol: dict) -> None:
        """A plate solve of the main camera: keep which way north lies (with the rotator angle and pier side)."""
        cd = sol.get("cd")
        if not cd:
            return
        try:
            got = from_cd(cd)
        except np.linalg.LinAlgError:
            return
        try:
            rot = self.rotator_angle()
        except Exception:  # noqa: BLE001 - no rotator: the camera is fixed
            rot = None
        got.update(rotator_deg=rot, pier=self.pier() or None,
                   utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), source="plate solve")
        self.saved = got
        tmp = self.file.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(got))
            os.replace(tmp, self.file)
        except OSError as exc:
            log.warning("picture north not saved: %s", exc)
        log.info("picture north from a plate solve: north %.1f, east %.1f%s", got["north_deg"], got["east_deg"],
                 " (mirrored)" if got["mirrored"] else "")

    def now(self) -> dict | None:
        """Which way north and east point in the picture now, from the last solve; None if unknown (no solve yet,
        or the rotator has turned since)."""
        s = self.saved
        if not s:
            return None
        try:
            rot = self.rotator_angle()
        except Exception:  # noqa: BLE001
            rot = None
        if s.get("rotator_deg") is not None and rot is not None and abs(turned(s["rotator_deg"], rot)) > SAME_ROTATOR_DEG:
            return None
        half = bool(s.get("pier") and self.pier() and self.pier() != s["pier"])   # a flip: half round
        add = 180.0 if half else 0.0
        return {"north_deg": round((s["north_deg"] + add) % 360.0, 1), "east_deg": round((s["east_deg"] + add) % 360.0, 1),
                "mirrored": s["mirrored"], "pier": self.pier() or s.get("pier"), "source": "plate solve",
                "solved_utc": s.get("utc")}

    @staticmethod
    def check(sun: dict | None, solve: dict | None) -> dict | None:
        """The Sun centring's measure against the plate solve's: how far apart (degrees) and whether they agree on
        the mirror. None until both are known."""
        if not sun or not solve:
            return None
        off = turned(solve["north_deg"], sun["north_deg"])
        return {"north_off_deg": off, "mirror_agrees": sun["mirrored"] == solve["mirrored"],
                "agree": abs(off) <= 5.0 and sun["mirrored"] == solve["mirrored"]}


def solar_up(north: dict | None, p_deg: float | None) -> dict | None:
    """How to show a picture of the Sun solar north up, east left .

    ``north``: which way celestial north points in the picture now (now(), or the Sun centring's measure), degrees
    clockwise from up, and whether the picture is mirrored. ``p_deg``: the Sun's P angle (its north pole's position
    angle, from celestial north toward east). Solar north lies P from celestial north toward east; east is
    anticlockwise of north in an unmirrored picture, clockwise in a mirrored one. ``css``: the turn that puts it up,
    for a picture whose transform origin is its middle: mirror first (if mirrored), then rotate. Checked against
    SDO: a sunspot landed 1 deg from where SDO showed it."""
    if not north or north.get("north_deg") is None or p_deg is None:
        return None
    mirrored = bool(north.get("mirrored"))
    s = (float(north["north_deg"]) + (1.0 if mirrored else -1.0) * float(p_deg)) % 360.0
    rotate = s if mirrored else (-s) % 360.0   # after a mirror an angle a reads -a, so turning by +s brings it up
    return {"solar_north_deg": round(s, 1), "mirrored": mirrored, "rotate_deg": round(rotate, 1),
            "css": (f"rotate({rotate:.1f}deg) scaleX(-1)" if mirrored else f"rotate({rotate:.1f}deg)"),
            "p_deg": round(float(p_deg), 2), "source": north.get("source"), "pier": north.get("pier"),
            # where the north came from and whether it was checked on the Sun this session
            **{k: north[k] for k in ("measured_utc", "rotator_deg", "checked", "warning", "solve_off_deg",
                                         "north_nudge_reversed")
               if north.get(k) is not None}}


# ----------------------------------------------------------------------------------------------------------------------
# An orientation checked against SDO wins over the Sun centring's own measure for recordings.
#
# On one rig the Sun centring kept writing "north 52.1 (solar), not mirrored" into its recordings' sidecars while a
# 3-spot fit to SDO/HMI (confirmed to ~0.02 disk radii) says: mirrored, then turned 144.8 deg anticlockwise. The
# centring measures on binned whole-field stills; that rig's recordings (a 640x640 crop through the driver's video
# record) come out transposed against those stills (a mirror plus a quarter turn). The measure is right for the stills and the live video, wrong for the
# recordings. So a rig keeps, per pier side, the recordings' orientation as an SDO fit found it, with the centring's
# measure at that time, and the turn between the two frames is learned from that pair.

def _vec(deg: float) -> np.ndarray:
    a = np.radians(float(deg))
    return np.array([np.sin(a), -np.cos(a)])   # x right, y down; degrees clockwise from up


def _frame(north_deg: float, mirrored: bool) -> np.ndarray:
    """Columns: where celestial north and east point (unit vectors) for a picture with this north and mirroring."""
    east = float(north_deg) + (90.0 if mirrored else -90.0)
    return np.column_stack([_vec(north_deg), _vec(east)])


def _from_frame(f: np.ndarray) -> dict:
    north, east = f[:, 0], f[:, 1]
    mirrored = float(north[0] * east[1] - north[1] * east[0]) > 0
    return {"north_deg": picture_angle(north), "east_deg": picture_angle(east), "mirrored": mirrored}


VERIFY_WARN_DEG = 10.0   # a centring measure this far from the verified orientation (or the other mirror): a warning


class VerifiedNorth:
    """The recordings' orientation as an SDO fit verified it, per pier side (state_dir/picture-verified.json):
    {"PIER_WEST": {"north_deg", "mirrored", "measured": {"north_deg", "mirrored"} | null, "source", "utc", "note",
    "rotator_deg"}}. ``north_deg``: celestial north in the recording's picture (degrees clockwise from up), as
    picturenorth.solar_up() takes it. ``measured``: the Sun centring's measure in force then (the stills' frame)."""

    def __init__(self, state_dir: Path, rotator_angle: Callable[[], float | None] | None = None) -> None:
        self.file = Path(state_dir) / "picture-verified.json"
        self.rotator_angle = rotator_angle
        self.saved: dict = {}
        try:
            d = json.loads(self.file.read_text())
            self.saved = d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            pass

    def _write(self) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.saved, indent=1) + "\n")
        os.replace(tmp, self.file)

    def set(self, pier: str, north_deg: float, mirrored: bool, source: str, measured: dict | None = None,
            note: str = "") -> dict:
        pier = str(pier or "").upper()
        if pier not in ("PIER_WEST", "PIER_EAST"):
            raise ValueError('pier must be "PIER_WEST" or "PIER_EAST"')
        if measured is not None:
            measured = {"north_deg": round(float(measured["north_deg"]) % 360.0, 1),
                        "mirrored": bool(measured["mirrored"])}
        try:
            rot = self.rotator_angle() if self.rotator_angle else None
        except Exception:  # noqa: BLE001 - no rotator
            rot = None
        rec = {"north_deg": round(float(north_deg) % 360.0, 1), "mirrored": bool(mirrored), "measured": measured,
               "source": str(source or "SDO fit")[:200], "note": str(note or "")[:400], "rotator_deg": rot,
               "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        self.saved[pier] = rec
        self._write()
        log.info("picture north: the recordings' orientation on %s verified (%s): north %.1f%s", pier, rec["source"],
                 rec["north_deg"], ", mirrored" if rec["mirrored"] else "")
        return rec

    def clear(self, pier: str | None = None) -> None:
        if pier:
            self.saved.pop(str(pier).upper(), None)
        else:
            self.saved = {}
        self._write()

    def for_pier(self, pier: str | None) -> dict | None:
        """The verified record for this pier side; from the other side turned half round (a flip) if only that one
        is known. None: nothing verified, or the rotator has turned since."""
        pier = str(pier or "").upper()
        rec, add = self.saved.get(pier), 0.0
        if rec is None:
            other = next((k for k in self.saved if k != pier), None)
            if other is None or not pier:
                rec = self.saved.get(other) if other and not pier else None
            else:
                rec, add = self.saved[other], 180.0
        if rec is None:
            return None
        try:
            rot = self.rotator_angle() if self.rotator_angle else None
        except Exception:  # noqa: BLE001
            rot = None
        if rec.get("rotator_deg") is not None and rot is not None and abs(turned(rec["rotator_deg"], rot)) > SAME_ROTATOR_DEG:
            return None
        out = {**rec, "north_deg": round((rec["north_deg"] + add) % 360.0, 1), "pier": pier or None,
               "from_other_pier": bool(add)}
        if rec.get("measured") and add:
            out["measured"] = {**rec["measured"], "north_deg": round((rec["measured"]["north_deg"] + add) % 360.0, 1)}
        return out

    @staticmethod
    def predict(rec: dict, measure: dict | None) -> dict | None:
        """The recordings' orientation the centring's measure ``measure`` (stills' frame) implies, by the turn
        learned when ``rec`` was verified (none recorded: the frames are taken to be the same)."""
        if not measure or measure.get("north_deg") is None:
            return None
        m_now = _frame(measure["north_deg"], bool(measure.get("mirrored")))
        then = rec.get("measured")
        if not then:
            return _from_frame(m_now)
        t = _frame(rec["north_deg"], rec["mirrored"]) @ np.linalg.inv(_frame(then["north_deg"], then["mirrored"]))
        return _from_frame(t @ m_now)

    @classmethod
    def compare(cls, rec: dict, measure: dict | None) -> dict | None:
        """How far today's centring measure (as it implies the recordings' orientation) lies from the verified one."""
        p = cls.predict(rec, measure)
        if p is None:
            return None
        off = turned(rec["north_deg"], p["north_deg"])
        agree = abs(off) <= VERIFY_WARN_DEG and p["mirrored"] == rec["mirrored"]
        return {"predicted": p, "off_deg": off, "mirror_agrees": p["mirrored"] == rec["mirrored"], "agree": agree}


def recordings_north(verified: dict | None, measure: dict | None) -> dict | None:
    """Which way north lies in a RECORDING: the SDO-verified orientation when there is one (a disagreeing measure is
    reported as a warning, never used silently), else the centring's / solve's measure as before."""
    if not verified:
        return measure
    out = {"north_deg": verified["north_deg"], "mirrored": verified["mirrored"], "pier": verified.get("pier"),
           "source": f"SDO-verified ({verified.get('source') or 'fit'}, {str(verified.get('utc') or '')[:10]})",
           "checked": True, "verified_utc": verified.get("utc")}
    if measure:
        cmp = VerifiedNorth.compare(verified, measure)
        if cmp is not None:
            out["measure_off_deg"] = cmp["off_deg"]
            if not cmp["agree"]:
                out["warning"] = (f"today's Sun-centring measure differs from the SDO-verified orientation by "
                                  f"{abs(cmp['off_deg']):.0f} deg" + ("" if cmp["mirror_agrees"] else " and the mirror")
                                  + ": the verified one is used; check a recording against SDO (camera or diagonal "
                                    "moved?)")
        if measure.get("measured_utc"):
            out["measured_utc"] = measure["measured_utc"]
    return out
