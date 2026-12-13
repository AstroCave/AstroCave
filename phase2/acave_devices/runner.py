"""Execute planned steps against indiserver."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from . import ports
from .config import DevicesConfig
from .errors import AcaveError, DeviceError, DeviceTimeout
from .indi import IndiClient
from .log import event
from .plan import Step

CAMERA_ROLES = ("main_camera", "guide_camera")

log = logging.getLogger(__name__)
CONNECT_RETRIES = 3


@dataclass
class Outcome:
    ok: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return not self.failed


class Runner:
    def __init__(self, client: IndiClient, cfg: DevicesConfig, sleep=time.sleep, scan=None) -> None:
        self.c, self.cfg, self.sleep = client, cfg, sleep
        self.scan = scan  # serial devices on USB (tests); default: identify.scan()
        self.names: dict[str, str] = {}  # role -> resolved INDI device name
        self.box_down = False  # the power box failed to connect: skip its steps, still bring up the rest

    # ------------------------------------------------------------------ helpers

    def _candidates(self, dev) -> list[str]:
        """Devices this role may take, best first. Two roles can share a prefix (a new install's template says only
        "ZWO CCD" for both cameras): a device another role already holds is never taken twice, and of several
        cameras the main role prefers a cooled ZWO model (named "... Pro") and the guide role an uncooled one.
        The page refines the choice once the cameras are connected (cooler, sensor size)."""
        taken = {n for r, n in self.names.items() if r != dev.role}
        found = sorted(d for d in self.c.devices() if d.startswith(tuple(dev.prefixes)) and d not in taken)
        if dev.role in CAMERA_ROLES and len(found) > 1:
            pro = [d for d in found if d.endswith(" Pro")]
            plain = [d for d in found if not d.endswith(" Pro")]
            found = pro + plain if dev.role == "main_camera" else plain + pro
        return found

    def _find(self, dev) -> str:
        """Wait (up to the INDI timeout) for a device this role may take; "" when the only match is another role's."""
        try:
            self.c.wait_for(lambda: bool(self._candidates(dev)), self.cfg.indi.timeout,
                            f"a device named {' or '.join(dev.prefixes)}*")
        except DeviceTimeout:
            shared = [n for r, n in self.names.items() if r != dev.role and n.startswith(tuple(dev.prefixes))]
            if shared:  # one camera for two roles: it stays with the first (PHD2 never takes the imaging camera)
                return ""
            raise
        return self._candidates(dev)[0]

    def _has(self, device: str, prop: str) -> bool:
        return self.c.get(device, prop) is not None

    def _connected(self, device: str) -> bool:
        p = self.c.get(device, "CONNECTION")
        return bool(p and p.values.get("CONNECT") is True and p.state != "Alert")

    def _connect(self, device: str) -> None:
        if not self._connected(device):
            self.c.set(device, "CONNECTION", {"CONNECT": True}, timeout=self.cfg.indi.timeout)

    def _busy_ports(self, device: str) -> list[str]:
        """Ports other connected drivers hold, and gpsd's: never tried for ``device``."""
        out = ports.gpsd_ports()
        for d in self.c.devices():
            port = self.c.get(d, "DEVICE_PORT")
            if d != device and port and port.values.get("PORT") and self._connected(d):
                out.append(str(port.values["PORT"]))
        return out

    def _attach(self, device: str, port: str, usb_ids: list[str]) -> None:
        """Connect a serial device on whichever port it is plugged into (see ports.py)."""
        if not port and not usb_ids:
            self._connect(device)
            return
        if self._connected(device):
            return
        self.c.wait_property(device, "DEVICE_PORT", timeout=self.cfg.indi.timeout)
        if self._has(device, "DEVICE_AUTO_SEARCH"):  # INDI's own search would also open other drivers' ports
            self.c.set(device, "DEVICE_AUTO_SEARCH", {"INDI_DISABLED": True}, timeout=5)

        def try_port(p: str) -> None:
            if self.c.get(device, "DEVICE_PORT").values.get("PORT") != p:
                self.c.set(device, "DEVICE_PORT", {"PORT": p}, timeout=5)
            try:
                self.c.set(device, "CONNECTION", {"CONNECT": True}, timeout=self.cfg.indi.timeout)
            except AcaveError:
                try:
                    self.c.set(device, "CONNECTION", {"DISCONNECT": True}, timeout=5)
                except AcaveError:
                    pass
                raise
            if not self._connected(device):
                raise DeviceError("the driver did not connect")

        cands = ports.candidates(usb_ids, port, self._busy_ports(device), self.scan() if self.scan else None)
        found = ports.search(device, cands, try_port, usb_ids)
        event(log, "serial.port", device=device, port=found, tried=len(cands))

    def _save_config(self, device: str) -> None:
        if self._has(device, "CONFIG_PROCESS"):
            try:
                self.c.set(device, "CONFIG_PROCESS", {"CONFIG_SAVE": True}, timeout=5, expect=lambda p: True)
            except AcaveError as exc:
                log.warning("could not save INDI config for %s: %s", device, exc)

    # -------------------------------------------------------------------- steps
    def run(self, steps: list[Step]) -> Outcome:
        out = Outcome()
        for step in steps:
            label = f"{step.op}:{step.target or step.prop}"
            try:
                self._do(step)
                out.ok.append(label)
            except AcaveError as exc:
                out.failed[label] = str(exc)
                event(log, "step.failed", level=logging.ERROR, step=label, error=str(exc))
                if step.op == "powerbox_connect":
                    # Not plugged in, or unpowered. Devices with their own power (a rotator or mount
                    # cabled straight to the Pi) can still come up; the box's own steps are skipped.
                    self.box_down = True
                    event(log, "powerbox.absent", level=logging.WARNING,
                          note="continuing without the power box; devices it powers will be missing")
        return out

    def _do(self, s: Step) -> None:
        if self.box_down and (s.op == "wait" or (s.op in ("switch", "number", "powerbox_disconnect")
                                                  and s.target == self.cfg.powerbox.device)):
            event(log, "step.skipped", op=s.op, target=s.target, prop=s.prop, note="power box not connected")
            return
        event(log, "step", op=s.op, target=s.target, prop=s.prop, note=s.note)
        if s.op == "wait":
            self.sleep(s.seconds)  # the socket buffers server updates meanwhile
            self.c.pump(0.2)
            return
        if s.op in ("switch", "number"):
            self.c.set(s.target, s.prop, s.values, timeout=self.cfg.indi.timeout)
            return
        if s.op == "powerbox_connect":
            pb = self.cfg.powerbox
            self.c.wait_for(lambda: pb.device in self.c.devices(), self.cfg.indi.timeout,
                            f"INDI device {pb.device!r} (is indi_svbony_powerbox loaded?)")
            self._attach(pb.device, pb.port, pb.usb_ids)
            self._save_config(pb.device)
            return
        if s.op == "powerbox_disconnect":
            if self._connected(s.target):
                self.c.set(s.target, "CONNECTION", {"DISCONNECT": True}, timeout=self.cfg.indi.timeout)
            return
        dev = self.cfg.device(s.target)
        if s.op == "device_connect":
            if dev.optional and not self.names.get(dev.role):
                try:
                    self.names[dev.role] = self._find(dev)
                    if not self.names[dev.role]:
                        raise DeviceTimeout("held by another role")
                except DeviceTimeout:
                    event(log, "device.absent", role=dev.role, note="optional: not plugged in")
                    return
            last: AcaveError | None = None
            # without the box, a device it powers cannot appear: one try, not three (start-up has a time limit)
            tries = 1 if self.box_down and (dev.usb_group or dev.dc) else CONNECT_RETRIES
            for attempt in range(1, tries + 1):
                try:
                    name = self.names.get(dev.role) or self._find(dev)
                    if not name:
                        event(log, "device.absent", role=dev.role, note="its only camera is held by the other role")
                        return
                    self.names[dev.role] = name
                    if dev.connection_mode and self._has(name, "CONNECTION_MODE"):
                        self.c.set(name, "CONNECTION_MODE", {dev.connection_mode: True}, timeout=5)
                    if dev.baud and self._has(name, "DEVICE_BAUD_RATE"):
                        self.c.set(name, "DEVICE_BAUD_RATE", {dev.baud: True}, timeout=5)
                    self._attach(name, dev.port, dev.usb_ids)
                    event(log, "device.connected", role=dev.role, device=name, attempt=attempt)
                    return
                except AcaveError as exc:
                    last = exc
                    log.warning("connect %s failed (attempt %d/%d): %s", dev.role, attempt, tries, exc)
                    if attempt < tries:
                        self.sleep(5)
            assert last is not None
            raise last
        if s.op == "device_disconnect":
            name = self.names.get(dev.role) or next(iter(self._candidates(dev)), "")
            if not name:
                log.info("%s not present; nothing to disconnect", dev.role)
                return
            self.names[dev.role] = name
            if self._connected(name):
                self.c.set(name, "CONNECTION", {"DISCONNECT": True}, timeout=self.cfg.indi.timeout)
            return
        raise DeviceError(f"unknown step {s.op}")
