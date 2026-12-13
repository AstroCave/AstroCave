"""First-run setup: what the setup page shows and changes.

The page walks through gear, telescopes, location, Sun safety, password and network. It reuses the rest of
the API where a setting already has a home (camera roles, optics, the mount's site); this module adds:

* **gear**: what INDI sees now (cameras, mount, focuser, filter wheel, rotator, power box, by the properties
  each driver defines), the installed drivers (INDI's catalogue) and USB serial adapters, and a proposal
  for /etc/acave/devices.toml built from the user's choices. The web service cannot write /etc/acave: it
  leaves the proposal in ``<state_dir>/devices.toml.proposed`` for the root unit acave-devices-apply
  (phase 2), which validates and installs it and reports in ``devices-apply.json``;
* **location**: the mount's site from the GPS or typed in (a setting, never motion);
* **done**: ``<state_dir>/setup.json``. The page opens the setup by itself only when first boot of an image
  marked it pending (``{"pending": true}``), so a working AstroCave is never interrupted.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from acave_devices import catalog, identify, ports
from acave_devices.config import DeviceConf, DevicesConfig, render
from acave_devices.config import load as load_devices
from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic
from .config import ApiConfig
from .hub import DeviceHub

log = logging.getLogger(__name__)
ROLES = ("main_camera", "guide_camera", "mount", "focuser", "filter_wheel", "rotator")
# INDI property that marks what a device is
KINDS = {"CCD_EXPOSURE": "camera", "EQUATORIAL_EOD_COORD": "mount", "ABS_FOCUS_POSITION": "focuser",
         "FOCUS_MOTION": "focuser", "FILTER_SLOT": "filter_wheel", "ABS_ROTATOR_ANGLE": "rotator",
         "POWER_CHANNELS": "power"}
# A camera chosen on the page must be recognised before it connects: CCD_EXPOSURE and the
# like appear only once a device is connected, and nothing connects a camera no role names yet. Every driver says
# what it is before that, in DRIVER_INFO.DRIVER_INTERFACE (INDI's interface bits): the ASI432MM said 6 (CCD+guider).
INTERFACE_KINDS = ((2, "camera"), (1, "mount"), (8, "focuser"), (16, "filter_wheel"), (4096, "rotator"),
                   (262144, "power"))


def interface_kind(value) -> str:
    """The kind of device a DRIVER_INTERFACE bit mask says, or ""."""
    try:
        bits = int(float(value))
    except (TypeError, ValueError):
        return ""
    return next((kind for bit, kind in INTERFACE_KINDS if bits & bit), "")


ROLE_KIND = {"main_camera": "camera", "guide_camera": "camera", "mount": "mount", "focuser": "focuser",
             "filter_wheel": "filter_wheel", "rotator": "rotator"}
HEADER = "# Written by the AstroCave setup page (the previous file is kept as devices.toml.bak)."


class SetupService:
    def __init__(self, hub: DeviceHub, cfg: ApiConfig, mount, gps=None, catalog_dir: Path = catalog.DIR,
                 scan: Callable[[], list] = identify.scan, clock: Callable[[], float] = time.time) -> None:
        self.hub, self.cfg, self.mount, self.gps, self.clock = hub, cfg, mount, gps, clock
        self.catalog_dir, self.scan = catalog_dir, scan
        self.state = cfg.state_dir / "setup.json"
        self.proposed = cfg.state_dir / "devices.toml.proposed"
        self.result = cfg.state_dir / "devices-apply.json"
        self._catalog: list[dict] | None = None

    # ------------------------------------------------------------------ done
    def _load(self) -> dict:
        try:
            return json.loads(self.state.read_text())
        except (OSError, ValueError):
            return {}

    def needed(self) -> bool:
        """Open the setup by itself? Only when first boot marked it pending and it was not finished."""
        data = self._load()
        return bool(data.get("pending")) and not data.get("done")

    def finish(self) -> dict:
        data = {**self._load(), "done": True, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))}
        self.state.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.state, json.dumps(data, indent=2) + "\n")
        log.info("first-run setup finished")
        return {"done": True}

    # ------------------------------------------------------------------ gear
    def detected(self) -> list[dict]:
        """Every INDI device, with what it is and its driver."""
        kinds: dict[str, str] = {}
        drivers: dict[str, str] = {}
        connected: dict[str, bool] = {}
        announced: dict[str, str] = {}   # what the driver says the device is (known before it connects)
        for (dev, name), p in self.hub.snapshot().items():
            if name in KINDS:
                kinds.setdefault(dev, KINDS[name])
            elif name == "DRIVER_INFO":
                drivers[dev] = str(p.values.get("DRIVER_EXEC", ""))
                said = interface_kind(p.values.get("DRIVER_INTERFACE"))
                if said:
                    announced[dev] = said
            elif name == "CONNECTION":
                connected[dev] = bool(p.values.get("CONNECT"))
        return [{"device": d, "kind": kinds.get(d) or announced.get(d, ""), "driver": drivers.get(d, ""),
                 "connected": connected.get(d, False)}
                for d in sorted(set(kinds) | set(drivers))]

    def drivers(self) -> list[dict]:
        if self._catalog is None:
            self._catalog = catalog.load(self.catalog_dir)
        return self._catalog

    def serial_adapters(self) -> list[dict]:
        out = []
        try:
            for d in self.scan():
                out.append({"node": d.node, "usb_id": f"{d.vendor_id}:{d.model_id}",
                            "name": f"{d.vendor} {d.model}".replace("_", " ").strip(), "guess": d.guess})
        except Exception as exc:  # noqa: BLE001 - the page works without the list
            log.warning("setup: serial adapters: %s", exc)
        return out

    def current(self) -> dict:
        dc = self.cfg.devices
        roles = {d.role: {"driver": d.driver, "prefix": d.prefixes[0] if d.prefixes else "", "usb_ids": d.usb_ids,
                          "optional": d.optional} for d in dc.devices}
        return {"roles": roles, "powerbox": dc.powerbox.enabled}

    def propose(self, choices: dict) -> dict:
        """Build devices.toml from ``choices`` and hand it to the root unit.

        ``choices``: {"roles": {role: {"driver", "prefix", "usb_id", "optional"} or null}, "powerbox": bool}.
        A role keeps its other settings (port, baud, power box outputs) when its driver stays the same."""
        roles = choices.get("roles") or {}
        if not isinstance(roles, dict) or set(roles) - set(ROLES):
            raise ConfigError(f"roles must be some of {', '.join(ROLES)}")
        # the file as it is now, not the copy read at start (a second change made from the
        # start-up copy would put the old camera back)
        try:
            new: DevicesConfig = load_devices(self.cfg.devices_config) if Path(self.cfg.devices_config).is_file() \
                else copy.deepcopy(self.cfg.devices)
        except Exception as exc:  # noqa: BLE001 - an unreadable file: start from what is running
            log.warning("setup: %s unreadable (%s): starting from the running configuration", self.cfg.devices_config, exc)
            new = copy.deepcopy(self.cfg.devices)
        if "powerbox" in choices:
            new.powerbox.enabled = bool(choices["powerbox"])
        old = {d.role: d for d in new.devices}
        devices: list[DeviceConf] = []
        for role in ROLES:
            if role not in roles:
                if role in old:
                    devices.append(old[role])
                continue
            c = roles[role]
            if not c or not c.get("driver"):
                continue  # this rig has none
            driver, prefix = str(c["driver"]).strip(), str(c.get("prefix") or "").strip()
            if not re.fullmatch(r"indi_[a-z0-9_]+", driver):
                raise ConfigError(f"{role}: {driver!r} is not an INDI driver")
            if not prefix or len(prefix) > 80 or any(ch in prefix for ch in "\n\r\""):
                raise ConfigError(f"{role}: give the device name (or its start), e.g. \"ZWO CCD ASI2600\"")
            usb = str(c.get("usb_id") or "").strip().lower()
            if usb and not ports.valid_usb_id(usb):
                raise ConfigError(f"{role}: USB id must look like 1a86:7523")
            d = copy.deepcopy(old[role]) if role in old and old[role].driver == driver else DeviceConf(role, driver, [prefix])
            d.prefixes = [prefix] + [p for p in d.prefixes if p != prefix]
            if usb:
                d.usb_ids = [usb]
            d.optional = bool(c.get("optional", d.optional))
            devices.append(d)
        if not new.powerbox.enabled:
            for d in devices:
                d.usb_group, d.dc = 0, []
        new.devices = devices
        text = render(new, HEADER)  # validates
        self.proposed.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.proposed.with_suffix(".tmp")
        tmp.write_text(text)
        try:
            self.result.unlink()
        except OSError:
            pass
        os.replace(tmp, self.proposed)  # the root path unit picks it up
        log.info("setup: proposed a device configuration (%s)", ", ".join(f"{d.role}={d.driver}" for d in devices))
        return {"proposed": True, "drivers": new.drivers(), "toml": text}

    def apply_result(self) -> dict:
        if self.proposed.exists():
            return {"state": "waiting", "note": "waiting for acave-devices-apply (phase 2 sets it up)"}
        try:
            return {"state": "done", **json.loads(self.result.read_text())}
        except (OSError, ValueError):
            return {"state": "none"}

    # -------------------------------------------------------------- location
    def set_site(self, lat: float | None, lon: float | None, elev_m: float = 0.0, from_gps: bool = False) -> dict:
        """The mount's site (GEOGRAPHIC_COORD): a setting, never motion."""
        if from_gps:
            pos = self.gps.position() if self.gps else None
            if pos is None:
                raise DeviceError("no GPS position yet")
            lat, lon = pos[0], pos[1]
            fix = getattr(self.gps, "fix", None) or {}
            if isinstance(fix.get("alt_m"), (int, float)):
                elev_m = float(fix["alt_m"])
        if lat is None or lon is None or not -90 <= lat <= 90 or not -180 <= lon <= 360:
            raise ConfigError("latitude -90..90 and longitude -180..360 (east positive)")
        if not -500 <= elev_m <= 9000:
            raise ConfigError("elevation -500..9000 m")
        dev = self.mount.device()
        lon360 = lon % 360
        self.hub.call(lambda c: c.set(dev, "GEOGRAPHIC_COORD", {"LAT": lat, "LONG": lon360, "ELEV": elev_m},
                                      timeout=self.cfg.devices.indi.timeout))
        log.info("setup: mount site set to lat %.3f lon %.3f elev %.0f m", lat, lon360, elev_m)
        return {"lat": lat, "lon": lon360, "elev_m": elev_m}

    def site(self) -> dict:
        out: dict = {}
        try:
            dev = self.mount.device()
            v = self.hub.values(dev, "GEOGRAPHIC_COORD")
            if isinstance(v.get("LAT"), (int, float)):
                out["mount"] = {"lat": v["LAT"], "lon": v.get("LONG"), "elev_m": v.get("ELEV")}
        except DeviceError:
            pass
        pos = self.gps.position() if self.gps else None
        if pos:
            out["gps"] = {"lat": pos[0], "lon": pos[1]}
        return out

    # --------------------------------------------------------------- network
    @staticmethod
    def hotspot() -> dict:
        try:
            r = subprocess.run(["nmcli", "-t", "-g", "802-11-wireless.ssid", "connection", "show", "acave-hotspot"],
                               capture_output=True, text=True, timeout=5, check=False)
            ssid = r.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            ssid = ""
        return {"ssid": ssid, "address": "http://10.0.0.1:8080/",
                "passphrase_where": "astrocave.txt on the SD card's boot partition (or /etc/acave/hotspot.psk)"}

    # ---------------------------------------------------------------- status
    def status(self, password_set: bool) -> dict:
        return {"needed": self.needed(), "done": bool(self._load().get("done")), "detected": self.detected(),
                "current": self.current(), "serial": self.serial_adapters(), "apply": self.apply_result(),
                "site": self.site(), "password_set": password_set, "hotspot": self.hotspot(),
                "solar": {"enabled": self.cfg.solar.enabled, "telescope": self.cfg.solar.telescope,
                          "sun_avoid_deg": self.cfg.mount.sun_avoid_deg}}
