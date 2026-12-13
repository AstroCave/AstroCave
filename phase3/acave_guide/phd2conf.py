"""Change single settings in PHD2's saved configuration (~/.PHDGuidingV2), keeping everything else.

PHD2 keeps its settings, including calibrations, in a wxFileConfig INI file that it rewrites on
exit, so it must not be running while the file is edited; set_option() refuses if it is. The file
is rewritten in place (same inode), so its owner and permissions stay those of the PHD2 user even
when this runs as root.
"""

from __future__ import annotations

import socket
from pathlib import Path

from .errors import AcaveGuideError, ConfigError

DEFAULT_FILE = Path("/var/lib/acave/.PHDGuidingV2")
# option name -> (group, key, kind); groups are per profile ("{p}" = profile id)
OPTIONS = {
    "multistar": ("profile/{p}/guider/multistar", "enabled", bool),
    # load the last calibration when PHD2 connects to the mount: calibrate once, not after every restart
    "restore_calibration": ("profile/{p}", "AutoLoadCalibration", bool),
    # calibration pulse length in ms ("auto": PHD2's step calculator for the configured guide scope)
    "calibration_step_ms": ("profile/{p}/scope", "CalibrationDuration", int),
    # guide scope focal length (mm): PHD2's pixel scale. Its calibration (pixels per second) stays valid.
    "focal_length_mm": ("profile/{p}/frame", "focalLength", int),
}
LIMITS = {"calibration_step_ms": (50, 10000), "focal_length_mm": (20, 5000)}


def phd2_running(port: int = 4400) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def set_value(text: str, group: str, key: str, value: str) -> str:
    """Return ``text`` with ``key=value`` set in ``[group]`` (added if missing)."""
    lines = text.splitlines()
    header = f"[{group}]"
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == header)
    except StopIteration:
        if lines and lines[-1].strip():
            lines.append("")
        lines += [header, f"{key}={value}"]
        return "\n".join(lines) + "\n"
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    for i in range(start + 1, end):
        if lines[i].split("=", 1)[0].strip() == key:
            lines[i] = f"{key}={value}"
            break
    else:
        lines.insert(end, f"{key}={value}")
    return "\n".join(lines) + "\n"


def get_value(text: str, group: str, key: str) -> str | None:
    in_group = False
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("["):
            in_group = s == f"[{group}]"
        elif in_group and s.split("=", 1)[0].strip() == key:
            return s.split("=", 1)[1].strip() if "=" in s else ""
    return None


def set_option(name: str, on: bool | int, path: Path = DEFAULT_FILE, profile: int = 1, port: int = 4400) -> dict:
    if name not in OPTIONS:
        raise ConfigError(f"unknown PHD2 option {name!r} (known: {', '.join(OPTIONS)})")
    if phd2_running(port):
        raise AcaveGuideError("PHD2 is running: stop it first (sudo systemctl stop acave-phd2); it rewrites its "
                              "settings when it exits")
    if not path.exists():
        raise ConfigError(f"{path} not found (has PHD2 run once?)")
    group, key, _ = OPTIONS[name]
    group = group.format(p=profile)
    old_text = path.read_text()
    old = get_value(old_text, group, key)
    kind = OPTIONS[name][2]
    value = ("1" if on else "0") if kind is bool else str(int(on))
    lo, hi = LIMITS.get(name, (0, 0))
    if kind is int and not lo <= int(on) <= hi:
        raise ConfigError(f"{name} must be {lo}-{hi}")
    new_text = set_value(old_text, group, key, value)
    with open(path, "r+") as f:  # in place: keep the file's owner and mode
        f.write(new_text)
        f.truncate()
    return {"file": str(path), "option": name, "profile": profile, "was": old, "now": value}
