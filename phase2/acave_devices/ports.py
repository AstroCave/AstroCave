"""Finding a serial device's port by what it is, not by which USB socket it is plugged into.

USB-serial adapters without a unique serial number (the SV241 Pro's CH340, many mount cables) cannot be
told apart by udev, and pinning them to a USB socket breaks as soon as a cable moves, or on another rig.
So each serial device lists the USB ids (``vendor:model``) its adapter may have, and AstroCave lets the
device's own INDI driver decide: it tries the matching ports one by one and keeps the first one whose
handshake succeeds (the driver only connects when the device answers as expected).

Ports held by other connected drivers and by gpsd are skipped, so a search never interrupts a working
device. The configured port (e.g. the udev name ``/dev/svbony-powerbox``) is tried first when it exists.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
from collections.abc import Callable, Iterable
from pathlib import Path

from . import identify
from .errors import DeviceError

log = logging.getLogger(__name__)
GPSD_DEFAULTS = Path("/etc/default/gpsd")
_USB_ID = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{4}$")


def valid_usb_id(s: str) -> bool:
    return bool(_USB_ID.match(s))


def real(path: str) -> str:
    try:
        return os.path.realpath(path)
    except OSError:
        return path


def gpsd_ports(path: Path = GPSD_DEFAULTS) -> list[str]:
    """The serial ports gpsd reads (DEVICES= in /etc/default/gpsd)."""
    try:
        text = path.read_text()
    except OSError:
        return []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("DEVICES="):
            try:
                return [p for p in shlex.split(line.split("=", 1)[1]) if p.startswith("/dev/")]
            except ValueError:
                return []
    return []


def candidates(usb_ids: Iterable[str], preferred: str = "", busy: Iterable[str] = (),
               devices: list[identify.SerialDevice] | None = None) -> list[str]:
    """Ports worth trying, best first: ``preferred`` when it exists, then every serial port whose USB id is
    in ``usb_ids``. Ports in ``busy`` (other drivers', gpsd's) are left out."""
    want = {u.lower() for u in usb_ids}
    taken = {real(p) for p in busy}
    out: list[str] = []
    seen: set[str] = set()

    def add(node: str) -> None:
        r = real(node)
        if r not in seen and r not in taken:
            seen.add(r)
            out.append(node)

    if preferred and (not preferred.startswith("/dev/") or os.path.exists(preferred)):
        add(preferred)  # not a device node (e.g. a network address): the driver's to judge
    if want:
        for d in identify.scan() if devices is None else devices:
            if f"{d.vendor_id}:{d.model_id}".lower() in want:
                add(d.node)
    return out


def search(device: str, ports: list[str], try_port: Callable[[str], None], usb_ids: Iterable[str] = ()) -> str:
    """Try ``ports`` in order with ``try_port`` (raises when the driver cannot connect there); the first
    that works is returned."""
    if not ports:
        ids = ", ".join(usb_ids)
        raise DeviceError(f"{device}: no free USB serial port{f' with USB id {ids}' if ids else ''} "
                          "(unplugged from USB, or unpowered?)")
    errors: list[str] = []
    for port in ports:
        try:
            try_port(port)
        except Exception as exc:  # noqa: BLE001 - the next port may be the right one
            log.info("%s: not on %s (%s)", device, port, exc)
            errors.append(f"{port}: {exc}")
            continue
        if len(ports) > 1 or errors:
            log.info("%s: found on %s", device, port)
        return port
    raise DeviceError(f"{device}: did not answer on any of {', '.join(ports)} ({'; '.join(errors)})")
