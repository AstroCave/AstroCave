"""Flat-field light panels, driven the same way for every user (the Pegasus FlatMaster WiFi is the first known one).

Every panel AstroCave drives speaks INDI's standard LightBox interface: FLAT_LIGHT_CONTROL (FLAT_LIGHT_ON /
FLAT_LIGHT_OFF) and FLAT_LIGHT_INTENSITY.FLAT_LIGHT_INTENSITY_VALUE (0-100). So one adapter fits the Pegasus
FlatMaster family, FlipFlat, Gemini, Dragon Light and the rest: only finding the panel and naming its driver differ.

* Found by its USB id (and the name its USB adapter reports) on whichever socket it is plugged into, never a pinned
  port; the port given to the driver is its /dev/serial/by-id name.
* Its driver is loaded into AstroCave's OWN indiserver through the control FIFO (``start <driver>``), not a second
  indiserver (a second one clashes with the first's socket and needs another user). Stopped the same
  way when the flats are done, if AstroCave started it.
* DEVICE_AUTO_SEARCH is turned off before connecting: with it on the FlatMaster's driver opened the GPS's and the
  ZWO devices' serial ports looking for itself.
* Optional: a rig without a panel works as before; nothing here runs until flats are asked for with a panel.

Panels not in KNOWN can be added on the rig (``<state_dir>/lightpanel.json``, {"panels": [{"usb_ids": [...],
"model": "regex", "driver": "indi_...", "baud": "9600", "label": "..."}]}).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from acave_devices.errors import ConfigError, DeviceError

log = logging.getLogger(__name__)

BY_ID = Path("/dev/serial/by-id")
DRIVER_START_S = 20.0    # the driver's device appears in INDI within this
CONNECT_S = 15.0

# usb_ids: the adapter's vendor:model; model: a pattern for the USB vendor + model names (spaces, "_" and "-" alike).
# A rule matches when the names match the pattern, or the id matches and either the rule has no pattern or the
# adapter reports no name at all (shared ids such as FTDI's 0403:6015 need the name).
# Seen: 303a:9008 "PegasusAstro FlatMaster WiFi", indi_pegasus_flatmaster_wifi at 115200 baud, firmware 1.2.
KNOWN: list[dict] = [
    {"label": "Pegasus FlatMaster WiFi", "usb_ids": ["303a:9008"], "model": r"flat\W*master\W*wi\W*fi",
     "driver": "indi_pegasus_flatmaster_wifi", "baud": "115200"},
    {"label": "Pegasus FlatMaster Neo", "usb_ids": [], "model": r"flat\W*master\W*neo",
     "driver": "indi_pegasus_flatmaster_neo", "baud": ""},
    {"label": "Pegasus FlatMaster", "usb_ids": ["0403:6015"], "model": r"flat\W*master",
     "driver": "indi_pegasus_flatmaster", "baud": ""},
]


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", str(text or "")).strip().lower()


def match(dev, rules: list[dict]) -> dict | None:
    """The panel rule a serial device (identify.SerialDevice) fits, or None."""
    names = _norm(f"{dev.vendor} {dev.model}")
    uid = f"{dev.vendor_id}:{dev.model_id}".lower()
    for r in rules:
        pat = r.get("model") or ""
        named = bool(pat) and re.search(pat, names, re.I) is not None
        by_id = uid in {u.lower() for u in r.get("usb_ids") or []}
        if named or (by_id and (not pat or not names)):   # a rule with no name pattern goes by the id alone
            return r
    return None


def by_id_name(node: str, folder: Path = BY_ID) -> str:
    """The /dev/serial/by-id link for ``node`` (the same device on any socket), else the node itself."""
    try:
        target = os.path.realpath(node)
        for link in sorted(folder.iterdir()):
            if os.path.realpath(link) == target:
                return str(link)
    except OSError:
        pass
    return node


class LightPanel:
    """One flat panel on this rig: found, its driver started in AstroCave's indiserver, connected, switched."""

    def __init__(self, hub, cfg, state_dir: Path, fifo: Callable[[str, str], None] | None = None,
                 scan: Callable[[], list] | None = None, which: Callable[[str], str | None] = shutil.which,
                 by_id: Path = BY_ID, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.hub, self.cfg = hub, cfg
        self.file = Path(state_dir) / "lightpanel.json"
        if fifo is None:
            from .health import _fifo_write  # noqa: PLC0415 - the one FIFO writer AstroCave has
            fifo = _fifo_write
        self.fifo, self.which, self.by_id, self.sleep, self.clock = fifo, which, by_id, sleep, clock
        self._scan = scan
        self.device = ""          # the panel's INDI device name once its driver runs
        self.driver = ""
        self.port = ""
        self.started_driver = False   # AstroCave loaded the driver (so it unloads it again)
        self.note = ""

    # ------------------------------------------------------------ finding
    def rules(self) -> list[dict]:
        extra: list[dict] = []
        try:
            extra = [r for r in json.loads(self.file.read_text()).get("panels", []) if isinstance(r, dict)]
        except (OSError, ValueError, AttributeError):
            pass
        return extra + KNOWN

    def set_panels(self, panels: list[dict]) -> dict:
        """The rig's own panel list (panels not in KNOWN): each needs a driver and a USB id or a name pattern."""
        clean = []
        for p in panels or []:
            drv = str(p.get("driver") or "")
            ids = [str(u).lower() for u in p.get("usb_ids") or []]
            if not re.fullmatch(r"indi_[\w.+-]+", drv):
                raise ConfigError("a panel needs its INDI driver's name (indi_...)")
            if any(not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{4}", u) for u in ids) or not (ids or p.get("model")):
                raise ConfigError("a panel needs USB ids as vendor:model (e.g. 303a:9008) or a name pattern")
            try:
                re.compile(str(p.get("model") or ""))
            except re.error as exc:
                raise ConfigError(f"the name pattern does not read: {exc}") from exc
            clean.append({"label": str(p.get("label") or drv), "usb_ids": ids, "model": str(p.get("model") or ""),
                          "driver": drv, "baud": str(p.get("baud") or "")})
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps({"panels": clean}, indent=1) + "\n")
        return self.detect()

    def _devices(self) -> list:
        if self._scan is not None:
            return self._scan()
        from acave_devices import identify  # noqa: PLC0415
        return identify.scan()

    def _busy_ports(self) -> set[str]:
        """Ports other connected drivers hold (never opened again by the panel's driver)."""
        out = set()
        for (n, pn), p in self.hub.snapshot().items():
            if pn == "DEVICE_PORT" and n != self.device and self.hub.values(n, "CONNECTION").get("CONNECT"):
                port = p.values.get("PORT")
                if port:
                    out.add(os.path.realpath(str(port)))
        return out

    def detect(self) -> dict:
        """What panel is plugged in (no driver started, nothing switched): for the page."""
        rules = self.rules()
        found = []
        try:
            devs = self._devices()
        except Exception as exc:  # noqa: BLE001 - no udev (a test computer): no panel
            devs, self.note = [], f"could not list USB serial devices: {exc}"
        for d in devs:
            r = match(d, rules)
            if r is not None:
                found.append({"label": r["label"], "driver": r["driver"], "baud": r.get("baud") or "",
                              "usb_id": f"{d.vendor_id}:{d.model_id}", "port": by_id_name(d.node, self.by_id),
                              "installed": bool(self.which(r["driver"]))})
        return {"found": found, "device": self.device, "driver": self.driver, "port": self.port,
                "connected": self.connected(), "light_on": self.light_on(), "intensity": self.intensity(),
                "note": self.note}

    # ------------------------------------------------------------ driver
    def _device_of(self, driver: str) -> str:
        for (n, pn), p in self.hub.snapshot().items():
            if pn == "DRIVER_INFO" and p.values.get("DRIVER_EXEC") == driver:
                return n
        return ""

    def connected(self) -> bool:
        return bool(self.device) and self.hub.values(self.device, "CONNECTION").get("CONNECT") is True

    def light_on(self) -> bool:
        return bool(self.device) and self.hub.values(self.device, "FLAT_LIGHT_CONTROL").get("FLAT_LIGHT_ON") is True

    def intensity(self) -> float | None:
        v = self.hub.values(self.device, "FLAT_LIGHT_INTENSITY").get("FLAT_LIGHT_INTENSITY_VALUE") if self.device else None
        return float(v) if isinstance(v, (int, float)) else None

    def _wait(self, pred: Callable[[], bool], seconds: float) -> bool:
        end = self.clock() + seconds
        while self.clock() < end:
            if pred():
                return True
            self.sleep(0.25)
        return pred()

    def open(self) -> str:
        """Find the panel, load its driver, auto-search off, its port, connect. Returns the INDI device name."""
        if self.connected():
            return self.device
        rules = self.rules()
        busy = self._busy_ports()
        cands = [(d, r) for d in self._devices() for r in [match(d, rules)] if r is not None
                 and os.path.realpath(d.node) not in busy]
        if not cands:
            raise DeviceError("no flat panel found on USB (plugged into the rig's hub and powered? Known: "
                              + ", ".join(sorted({r['label'] for r in rules})) + ")")
        dev, rule = cands[0]
        driver = rule["driver"]
        if not re.fullmatch(r"indi_[\w.+-]+", driver):
            raise DeviceError(f"not a driver name: {driver}")
        if not self.which(driver):
            raise DeviceError(f"the {rule['label']} needs the INDI driver {driver}, which is not installed on this rig")
        port = by_id_name(dev.node, self.by_id)
        name = self._device_of(driver)
        if not name:
            path = self.cfg.devices.indi.control_fifo
            try:
                self.fifo(path, f"start {driver}\n")
            except OSError as exc:
                raise DeviceError(f"could not load {driver} into AstroCave's INDI server ({exc}): rerun phase 2 "
                                  "setup (it adds INDI's control channel)") from exc
            self.started_driver = True
            log.info("light panel: started %s for %s on %s", driver, rule["label"], port)
            if not self._wait(lambda: bool(self._device_of(driver)), DRIVER_START_S):
                raise DeviceError(f"{driver} started but its panel did not appear in INDI within {DRIVER_START_S:.0f} s")
            name = self._device_of(driver)
        self.device, self.driver, self.port = name, driver, port
        to = self.cfg.devices.indi.timeout
        self._wait(lambda: self.hub.prop(name, "DEVICE_PORT") is not None, 5.0)

        def setup(c) -> None:
            # with auto-search on, the FlatMaster's driver probes the GPS's and the ZWO ports first
            if c.get(name, "DEVICE_AUTO_SEARCH") is not None:
                c.set(name, "DEVICE_AUTO_SEARCH", {"INDI_DISABLED": True}, timeout=to)
            c.set(name, "DEVICE_PORT", {"PORT": port}, timeout=to)
            baud = str(rule.get("baud") or "")
            if baud and c.get(name, "DEVICE_BAUD_RATE") is not None:
                c.set(name, "DEVICE_BAUD_RATE", {baud: True}, timeout=to)
            c.send(name, "CONNECTION", {"CONNECT": True})

        self.hub.call(setup, timeout=4 * to + 10)

        def state() -> str:
            p = self.hub.prop(name, "CONNECTION")
            return p.state if p else ""
        self._wait(lambda: state() == "Alert" or (self.connected() and state() == "Ok"), CONNECT_S)
        if not self.connected():
            raise DeviceError(f"{rule['label']} did not connect on {port}")
        self._wait(lambda: self.hub.prop(name, "FLAT_LIGHT_CONTROL") is not None, 5.0)
        if self.hub.prop(name, "FLAT_LIGHT_CONTROL") is None:
            raise DeviceError(f"{name} has no FLAT_LIGHT_CONTROL: not an INDI light box")
        self.note = f"{rule['label']} connected on {port}"
        log.info("light panel: %s", self.note)
        return name

    def on(self, level: float) -> None:
        """Light on at ``level`` % (1-100)."""
        if not self.connected():
            self.open()
        lvl = int(round(min(100.0, max(1.0, float(level)))))
        to, name = self.cfg.devices.indi.timeout, self.device

        def go(c) -> None:
            if not self.light_on():
                c.set(name, "FLAT_LIGHT_CONTROL", {"FLAT_LIGHT_ON": True, "FLAT_LIGHT_OFF": False}, timeout=to)
            if c.get(name, "FLAT_LIGHT_INTENSITY") is not None:
                c.set(name, "FLAT_LIGHT_INTENSITY", {"FLAT_LIGHT_INTENSITY_VALUE": lvl}, timeout=to)
        self.hub.call(go, timeout=2 * to + 5)
        self.sleep(2.0)   # let the light settle 2 s, as the hand-run procedure did

    def off(self) -> None:
        if not self.connected():
            return
        to, name = self.cfg.devices.indi.timeout, self.device
        self.hub.call(lambda c: c.set(name, "FLAT_LIGHT_CONTROL", {"FLAT_LIGHT_ON": False, "FLAT_LIGHT_OFF": True},
                                      timeout=to), timeout=to + 5)

    def close(self) -> None:
        """Light off, disconnect, and unload the driver if AstroCave loaded it."""
        try:
            self.off()
        except Exception as exc:  # noqa: BLE001 - still disconnect
            log.warning("light panel: could not switch off: %s", exc)
        if self.device and self.connected():
            try:
                self.hub.call(lambda c: c.send(self.device, "CONNECTION", {"DISCONNECT": True}), timeout=10)
            except Exception as exc:  # noqa: BLE001
                log.warning("light panel: could not disconnect: %s", exc)
        if self.started_driver and self.driver:
            try:
                self.fifo(self.cfg.devices.indi.control_fifo, f"stop {self.driver}\n")
                log.info("light panel: stopped %s", self.driver)
            except OSError as exc:
                log.warning("light panel: could not stop %s: %s", self.driver, exc)
            self.started_driver = False
        self.device = ""
