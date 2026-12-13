"""Which connected camera is the main camera and which is the guide camera.

devices.toml gives the defaults (name prefixes per role); the page can override them. The choice
is kept in ``<state_dir>/cameras.json`` by INDI device name and used whenever that camera is present.
"""

from __future__ import annotations

import json
import logging

from acave_devices.errors import ConfigError

from .files import write_atomic
from .config import ApiConfig
from .hub import DeviceHub

log = logging.getLogger(__name__)
CAMERA_ROLES = ("main_camera", "guide_camera")


class CameraRoles:
    def __init__(self, hub: DeviceHub, cfg: ApiConfig) -> None:
        self.hub, self.cfg = hub, cfg
        self.file = cfg.state_dir / "cameras.json"
        self.assigned: dict[str, str] = {}
        try:
            data = json.loads(self.file.read_text())
            self.assigned = {r: str(data[r]) for r in CAMERA_ROLES if data.get(r)}
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            log.error("ignoring unreadable %s: %s", self.file, exc)

    def cameras(self) -> list[str]:
        """INDI devices that are cameras: they have CCD_EXPOSURE (once connected), or their driver says so before
        (DRIVER_INTERFACE's CCD bit, so an unconnected camera can still be chosen)."""
        keys = list(self.hub.snapshot())
        out = {d for d, p in keys if p == "CCD_EXPOSURE"}
        for d, p in keys:
            if p == "DRIVER_INFO":
                prop = self.hub.prop(d, p)
                try:
                    if prop is not None and int(float(prop.values.get("DRIVER_INTERFACE") or 0)) & 2:
                        out.add(d)
                except (TypeError, ValueError):
                    pass
        return sorted(out)

    def device_for(self, role: str, names: set[str] | None = None) -> str | None:
        names = self.hub.devices() if names is None else names
        chosen = self.assigned.get(role)
        if chosen and chosen in names:
            return chosen
        try:
            prefixes = tuple(self.cfg.devices.device(role).prefixes)
        except ConfigError:
            prefixes = ()
        other = self.assigned.get(next(r for r in CAMERA_ROLES if r != role)) if role in CAMERA_ROLES else None
        # the default must not pick the camera that was assigned to the other role
        found = [d for d in sorted(names) if prefixes and d.startswith(prefixes) and d != other]
        if role == "guide_camera" and not other:
            # nor the main camera: a one-camera rig has no guide camera (PHD2 must never take the imaging camera)
            main = self.device_for("main_camera", names)
            found = [d for d in found if d != main]
        if role not in CAMERA_ROLES or len(found) < 2:
            return found[0] if found else None
        # several cameras match (a new install's template names no model, "ZWO CCD"): the main camera is the cooled
        # one, else the one with the bigger sensor; the guide camera is the smallest other one. Setup confirms it.
        def rank(d: str) -> tuple:
            info = self.hub.values(d, "CCD_INFO")
            px = (info.get("CCD_MAX_X") or 0) * (info.get("CCD_MAX_Y") or 0)
            return (self.hub.prop(d, "CCD_COOLER") is not None, px if isinstance(px, (int, float)) else 0, d)
        return max(found, key=rank) if role == "main_camera" else min(found, key=rank)

    def assign(self, main: str, guide: str) -> dict:
        cams = self.cameras()
        for name in (main, guide):
            if name and name not in cams:
                raise ConfigError(f"{name!r} is not a connected camera (have: {', '.join(cams) or 'none'})")
        if main and main == guide:
            raise ConfigError("the main and guide camera must be different cameras")
        self.assigned = {r: n for r, n in (("main_camera", main), ("guide_camera", guide)) if n}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(self.assigned, indent=2) + "\n")
        log.info("cameras: main %s, guide %s", main or "(default)", guide or "(default)")
        return self.status()

    def status(self) -> dict:
        return {"cameras": self.cameras(), "main_camera": self.device_for("main_camera"),
                "guide_camera": self.device_for("guide_camera"), "assigned": dict(self.assigned)}
