"""INDI's driver catalogue (/usr/share/indi/*.xml): which drivers are installed, for the setup page.

Each entry: the catalogue group (Telescopes, CCDs, Focusers, Filter Wheels, Rotators, Auxiliary, ...), the
device label (usually the start of the INDI device name the driver creates), manufacturer and executable.
Only drivers whose executable is installed are listed.
"""

from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET  # noqa: S405 - INDI's own catalogue files on this Pi
from pathlib import Path

DIR = Path("/usr/share/indi")
# catalogue group -> AstroCave role(s) its drivers can fill
ROLES = {"Telescopes": ["mount"], "CCDs": ["main_camera", "guide_camera"], "Focusers": ["focuser"],
         "Filter Wheels": ["filter_wheel"], "Rotators": ["rotator"], "Auxiliary": ["powerbox"],
         "Power": ["powerbox"]}


def load(directory: Path = DIR, installed=None) -> list[dict]:
    installed = installed or (lambda exe: bool(shutil.which(exe)) or os.path.exists(f"/usr/bin/{exe}"))
    out: dict[tuple[str, str], dict] = {}
    for f in sorted(directory.glob("*.xml")):
        try:
            root = ET.parse(f).getroot()  # noqa: S314
        except (ET.ParseError, OSError):
            continue
        for grp in root.iter("devGroup"):
            group = grp.get("group", "")
            for dev in grp.iter("device"):
                drv = dev.find("driver")
                exe = (drv.text or "").strip() if drv is not None else ""
                if not exe.startswith("indi_") or not installed(exe):
                    continue
                label = dev.get("label", "") or (drv.get("name", "") if drv is not None else "")
                out.setdefault((group, label), {"group": group, "label": label, "driver": exe,
                                                "manufacturer": dev.get("manufacturer", ""),
                                                "roles": ROLES.get(group, [])})
    return sorted(out.values(), key=lambda d: (d["group"], d["manufacturer"], d["label"]))
