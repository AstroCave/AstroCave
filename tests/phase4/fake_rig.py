"""The moving-mount simulator plus a main camera, a guide camera, a focuser and a filter wheel.

* Cameras ("ZWO CCD ASI585MC Pro", colour; "ZWO CCD ASI120MM-S", mono): CCD_EXPOSURE counts down
  (Busy); then, with UPLOAD_MODE local, as INDI's local upload does, the frame is written to
  ``<UPLOAD_DIR>/<UPLOAD_PREFIX with XXX -> 001>.fits`` and CCD_FILE_PATH is set. Frames show
  Gaussian stars whose size grows with the focuser's distance from ``best_focus`` (no stars with
  ``no_stars``). ``fail_next`` makes the next exposure end in Alert; CCD_ABORT_EXPOSURE stops it.
* "ZWO EAF": ABS_FOCUS_POSITION is Busy for ``move_s`` then Ok at the target.
* "ZWO EFW": FILTER_SLOT likewise; FILTER_NAME holds the names.
* "ZWO CAA" (rotator, as indi_asi_rotator): ABS_ROTATOR_ANGLE is Busy while it turns at ``rot_speed``
  deg/s, then Ok; it always takes the short way round (the worst case for cables) and records every angle
  it passes in ``rot_path``. A target above ROTATOR_LIMITS (the CAA's max degree) is refused (Alert).
  ``rot_stuck``: says Busy and never moves (a status read failing). SYNC_ROTATOR_ANGLE redefines the angle.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from acave_api import fits
from fake_indiserver import P, _vec
from fake_mount import FakeMountServer

CAM, GCAM, EAF, EFW, ROT = "ZWO CCD ASI585MC Pro", "ZWO CCD ASI120MM-S", "ZWO EAF", "ZWO EFW", "ZWO CAA"
STARS = [(14, 18), (30, 60), (50, 30), (60, 90), (20, 100), (70, 50), (45, 110), (12, 70)]


def _on() -> P:
    return P("Switch", {"CONNECT": True, "DISCONNECT": False}, rule="OneOfMany")


def _camera(w: int, h: int, bayer: str | None, cooler: bool) -> dict:
    props = {
        "CONNECTION": _on(),
        "CCD_EXPOSURE": P("Number", {"CCD_EXPOSURE_VALUE": 1.0}),
        "CCD_ABORT_EXPOSURE": P("Switch", {"ABORT": False}, rule="AtMostOne"),
        "CCD_FRAME_TYPE": P("Switch", {"FRAME_LIGHT": True, "FRAME_BIAS": False, "FRAME_DARK": False,
                                       "FRAME_FLAT": False}, rule="OneOfMany"),
        "CCD_BINNING": P("Number", {"HOR_BIN": 1.0, "VER_BIN": 1.0}),
        "CCD_CONTROLS": P("Number", {"Gain": 200.0, "Offset": 3.0}),
        "CCD_TEMPERATURE": P("Number", {"CCD_TEMPERATURE_VALUE": 2.0}),
        "CCD_INFO": P("Number", {"CCD_MAX_X": float(w), "CCD_MAX_Y": float(h), "CCD_PIXEL_SIZE": 2.9}, perm="ro"),
        "UPLOAD_MODE": P("Switch", {"UPLOAD_CLIENT": True, "UPLOAD_LOCAL": False, "UPLOAD_BOTH": False},
                         rule="OneOfMany"),
        "UPLOAD_SETTINGS": P("Text", {"UPLOAD_DIR": "/tmp", "UPLOAD_PREFIX": "IMAGE_XXX"}),
        "ACTIVE_DEVICES": P("Text", {"ACTIVE_TELESCOPE": "Telescope Simulator", "ACTIVE_ROTATOR": "Rotator Simulator",
                                     "ACTIVE_FOCUSER": "Focuser Simulator", "ACTIVE_FILTER": "CCD Simulator",
                                     "ACTIVE_SKYQUALITY": "SQM"}),
        "SCOPE_INFO": P("Number", {"FOCAL_LENGTH": 0.0, "APERTURE": 0.0}),
        "CCD_FILE_PATH": P("Text", {"FILE_PATH": ""}, perm="ro"),
    }
    if bayer:
        props["CCD_CFA"] = P("Text", {"CFA_OFFSET_X": "0", "CFA_OFFSET_Y": "0", "CFA_TYPE": bayer}, perm="ro")
    if cooler:
        props["CCD_COOLER"] = P("Switch", {"COOLER_ON": False, "COOLER_OFF": True}, perm="wo", rule="OneOfMany")
        props["CCD_COOLER_POWER"] = P("Number", {"CCD_COOLER_VALUE": 0.0}, perm="ro")
    return props


class FakeRigServer(FakeMountServer):
    def __init__(self, move_s: float = 0.2, best_focus: float = 25900.0, rotator: bool = False,
                 rot_speed: float = 90.0, **kw) -> None:
        super().__init__(**kw)
        self.rot_speed, self.rot_stuck, self.rot_path = rot_speed, False, []
        self._rot_gen = 0
        self.move_s, self.best_focus = move_s, best_focus
        self.fail_next = False
        self.no_stars = False
        self.frames: dict[str, int] = {CAM: 0, GCAM: 0}
        self._exp_gen = {CAM: 0, GCAM: 0}
        self._focus_gen = 0
        w = self.world.devices
        w[CAM] = _camera(128, 96, "RGGB", cooler=True)
        w[GCAM] = _camera(128, 96, None, cooler=False)
        w[EAF] = {
            "CONNECTION": _on(),
            "ABS_FOCUS_POSITION": P("Number", {"FOCUS_ABSOLUTE_POSITION": 25685.0}),
            "FOCUS_MAX": P("Number", {"FOCUS_MAX_VALUE": 100000.0}),
            "FOCUS_TEMPERATURE": P("Number", {"TEMPERATURE": 5.6}, perm="ro"),
            "FOCUS_ABORT_MOTION": P("Switch", {"ABORT": False}, rule="AtMostOne"),
        }
        w[EFW] = {
            "CONNECTION": _on(),
            "FILTER_SLOT": P("Number", {"FILTER_SLOT_VALUE": 1.0}),
            "FILTER_NAME": P("Text", {f"FILTER_SLOT_NAME_{i}": n for i, n in
                                      enumerate(["Red", "Green", "Blue", "H_Alpha", "SII"], 1)}),
        }

        if rotator:
            w[ROT] = {
                "CONNECTION": _on(),
                "ABS_ROTATOR_ANGLE": P("Number", {"ANGLE": 10.0}),
                "ROTATOR_ABORT_MOTION": P("Switch", {"ABORT": False}, rule="AtMostOne"),
                "SYNC_ROTATOR_ANGLE": P("Number", {"ANGLE": 0.0}),
                "ROTATOR_REVERSE": P("Switch", {"INDI_ENABLED": False, "INDI_DISABLED": True}, rule="OneOfMany"),
                "ROTATOR_LIMITS": P("Number", {"ROTATOR_LIMITS_VALUE": 360.0}),
                "ROTATOR_TEMPERATURE": P("Number", {"TEMPERATURE": 7.5}, perm="ro"),
            }

    def rot_angle(self) -> float:
        return self.dev(ROT, "ABS_ROTATOR_ANGLE").values["ANGLE"]

    def dev(self, d: str, name: str) -> P:
        return self.world.devices[d][name]

    def _push(self, d: str, name: str) -> None:
        self._broadcast(_vec("set", d, name, self.dev(d, name)))

    def set_focuser(self, position: float) -> None:
        with self.lock:
            p = self.dev(EAF, "ABS_FOCUS_POSITION")
            p.values["FOCUS_ABSOLUTE_POSITION"] = float(position)
            self._push(EAF, "ABS_FOCUS_POSITION")

    def _handle(self, conn, tag, a, kids) -> None:
        d, name = a.get("device"), a.get("name")
        mine = (d in (CAM, GCAM) and name in ("CCD_EXPOSURE", "CCD_ABORT_EXPOSURE")) or \
            (d, name) in {(EAF, "ABS_FOCUS_POSITION"), (EAF, "FOCUS_ABORT_MOTION"), (EFW, "FILTER_SLOT"),
                          (ROT, "ABS_ROTATOR_ANGLE"), (ROT, "ROTATOR_ABORT_MOTION"), (ROT, "SYNC_ROTATOR_ANGLE")}
        if not mine:
            super()._handle(conn, tag, a, kids)
            return
        values = {k: (v == "On") if tag == "newSwitchVector" else float(v) for k, v in kids}
        self.world.log.append((d, name, values))
        if name == "CCD_EXPOSURE":
            self._exp_gen[d] += 1
            gen, secs = self._exp_gen[d], values["CCD_EXPOSURE_VALUE"]
            p = self.dev(d, name)
            p.values, p.state = {"CCD_EXPOSURE_VALUE": secs}, "Busy"
            self._push(d, name)
            threading.Thread(target=self._expose, args=(d, gen, secs), daemon=True).start()
        elif name == "CCD_ABORT_EXPOSURE":
            self._exp_gen[d] += 1
            self.dev(d, "CCD_EXPOSURE").state = "Idle"
            self._push(d, "CCD_EXPOSURE")
            self.dev(d, name).state = "Ok"
            self._push(d, name)
        elif name == "ABS_FOCUS_POSITION":
            self._move(EAF, name, "FOCUS_ABSOLUTE_POSITION", values["FOCUS_ABSOLUTE_POSITION"])
        elif name == "FOCUS_ABORT_MOTION":
            self._focus_gen += 1  # cancels the pending move
            self.dev(EAF, "ABS_FOCUS_POSITION").state = "Ok"
            self._push(EAF, "ABS_FOCUS_POSITION")
        elif name == "FILTER_SLOT":
            self._move(EFW, name, "FILTER_SLOT_VALUE", values["FILTER_SLOT_VALUE"])
        elif name == "ABS_ROTATOR_ANGLE":
            self._rotate(values["ANGLE"])
        elif name == "ROTATOR_ABORT_MOTION":
            self._rot_gen += 1
            p = self.dev(ROT, "ABS_ROTATOR_ANGLE")
            p.state = "Ok"
            self._push(ROT, "ABS_ROTATOR_ANGLE")
        elif name == "SYNC_ROTATOR_ANGLE":
            p = self.dev(ROT, "ABS_ROTATOR_ANGLE")
            p.values["ANGLE"] = values["ANGLE"] % 360
            self._push(ROT, "ABS_ROTATOR_ANGLE")

    def _rotate(self, target: float) -> None:
        p = self.dev(ROT, "ABS_ROTATOR_ANGLE")
        if target > self.dev(ROT, "ROTATOR_LIMITS").values["ROTATOR_LIMITS_VALUE"]:
            p.state = "Alert"
            self._push(ROT, "ABS_ROTATOR_ANGLE")
            return
        p.state = "Busy"
        self._push(ROT, "ABS_ROTATOR_ANGLE")
        self._rot_gen += 1
        gen = self._rot_gen

        def turn() -> None:
            while True:
                time.sleep(0.05)
                with self.lock:
                    if gen != self._rot_gen:
                        return
                    if self.rot_stuck:
                        continue
                    cur = p.values["ANGLE"]
                    d = (target - cur + 180) % 360 - 180  # the short way round
                    stepd = self.rot_speed * 0.05
                    if abs(d) <= stepd:
                        p.values["ANGLE"], p.state = target % 360, "Ok"
                        self.rot_path.append(target % 360)
                        self._push(ROT, "ABS_ROTATOR_ANGLE")
                        return
                    p.values["ANGLE"] = (cur + (stepd if d > 0 else -stepd)) % 360
                    self.rot_path.append(p.values["ANGLE"])
                    self._push(ROT, "ABS_ROTATOR_ANGLE")

        threading.Thread(target=turn, daemon=True).start()

    def _move(self, d: str, name: str, elem: str, target: float) -> None:
        p = self.dev(d, name)
        p.state = "Busy"
        self._push(d, name)
        self._focus_gen += d == EAF
        gen = self._focus_gen

        def done() -> None:
            time.sleep(self.move_s)
            with self.lock:
                if d == EAF and gen != self._focus_gen:
                    return
                p.values[elem], p.state = target, "Ok"
                self._push(d, name)

        threading.Thread(target=done, daemon=True).start()

    def _expose(self, d: str, gen: int, secs: float) -> None:
        end = time.monotonic() + secs
        p = self.dev(d, "CCD_EXPOSURE")
        while time.monotonic() < end:
            time.sleep(0.05)
            if gen != self._exp_gen[d]:
                return
            with self.lock:
                p.values["CCD_EXPOSURE_VALUE"] = round(max(0.0, end - time.monotonic()), 2)
                self._push(d, "CCD_EXPOSURE")
        with self.lock:
            if gen != self._exp_gen[d]:
                return
            if self.fail_next:
                self.fail_next = False
                p.state = "Alert"
                self._push(d, "CCD_EXPOSURE")
                return
            up = self.dev(d, "UPLOAD_SETTINGS").values
            local = self.dev(d, "UPLOAD_MODE").values["UPLOAD_LOCAL"]
            path = Path(up["UPLOAD_DIR"]) / (up["UPLOAD_PREFIX"].replace("XXX", "001") + ".fits")
            if local:
                self._write_frame(d, path, secs)
                fp = self.dev(d, "CCD_FILE_PATH")
                fp.values, fp.state = {"FILE_PATH": str(path)}, "Ok"
                self._push(d, "CCD_FILE_PATH")
            p.values, p.state = {"CCD_EXPOSURE_VALUE": 0.0}, "Ok"
            self._push(d, "CCD_EXPOSURE")

    def star_sigma(self) -> float:
        pos = self.dev(EAF, "ABS_FOCUS_POSITION").values["FOCUS_ABSOLUTE_POSITION"]
        return 1.2 + abs(pos - self.best_focus) / 120.0

    def _write_frame(self, d: str, path: Path, secs: float) -> None:
        self.frames[d] += 1
        cam = self.world.devices[d]
        w, h = int(cam["CCD_INFO"].values["CCD_MAX_X"]), int(cam["CCD_INFO"].values["CCD_MAX_Y"])
        rng = np.random.default_rng(self.frames[d])
        img = rng.normal(1000, 20, (h, w))
        if not self.no_stars:
            yy, xx = np.mgrid[0:h, 0:w]
            s = self.star_sigma()
            for y, x in STARS:
                img += 30000 / (s * s) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s * s))
        ftype = next(k for k, v in cam["CCD_FRAME_TYPE"].values.items() if v).replace("FRAME_", "").capitalize()
        slot = int(self.dev(EFW, "FILTER_SLOT").values["FILTER_SLOT_VALUE"])
        extra = {"EXPTIME": (float(secs), "s"), "GAIN": (int(cam["CCD_CONTROLS"].values["Gain"]), ""),
                 "XBINNING": (int(cam["CCD_BINNING"].values["HOR_BIN"]), ""),
                 "CCD-TEMP": (float(cam["CCD_TEMPERATURE"].values["CCD_TEMPERATURE_VALUE"]), "C"),
                 "FRAME": (ftype, ""), "FILTER": (self.dev(EFW, "FILTER_NAME").values[f"FILTER_SLOT_NAME_{slot}"], "")}
        if "CCD_CFA" in cam:
            extra["BAYERPAT"] = (cam["CCD_CFA"].values["CFA_TYPE"], "")
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.write_image(path, img.clip(0, 65535).astype(np.uint16), extra)
