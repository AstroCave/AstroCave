"""Find serial devices (power box, mount) and the udev attributes needed to pin them."""

from __future__ import annotations

import glob
import subprocess
import time
from dataclasses import dataclass

# USB-serial bridges commonly used on ESP32 boards such as the SV241 Pro (not a guarantee).
BRIDGES = {"1a86": "WCH CH34x", "10c4": "Silicon Labs CP210x", "0403": "FTDI", "303a": "Espressif native USB"}


@dataclass(frozen=True)
class SerialDevice:
    node: str
    vendor_id: str
    model_id: str
    vendor: str
    model: str
    id_path: str
    serial: str

    @property
    def guess(self) -> str:
        if self.vendor_id == "03c3":
            return "ZWO device (AM-series mount)"
        if self.vendor_id in BRIDGES:
            return f"USB-serial bridge ({BRIDGES[self.vendor_id]}): could be the SV241 Pro"
        return ""


def parse_udev_properties(node: str, text: str) -> SerialDevice:
    props = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    return SerialDevice(node, props.get("ID_VENDOR_ID", ""), props.get("ID_MODEL_ID", ""),
                        props.get("ID_VENDOR", ""), props.get("ID_MODEL", ""), props.get("ID_PATH", ""),
                        props.get("ID_SERIAL_SHORT", ""))


def scan() -> list[SerialDevice]:
    out = []
    for node in sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")):
        res = subprocess.run(["udevadm", "info", "-q", "property", "-n", node], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            out.append(parse_udev_properties(node, res.stdout))
    return out


def diff(before: list[SerialDevice], after: list[SerialDevice]) -> list[SerialDevice]:
    seen = {(d.id_path, d.serial, d.vendor_id, d.model_id) for d in before}
    return [d for d in after if (d.id_path, d.serial, d.vendor_id, d.model_id) not in seen]


def watch(seconds: float) -> list[SerialDevice]:
    before = scan()
    time.sleep(seconds)
    return diff(before, scan())
