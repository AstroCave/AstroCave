"""Point PHD2 at the rig's actual guide gear, as the web page asks (root side).

PHD2's profile names its INDI guide camera and mount exactly. Written once at install from guiding.toml, it
went stale when the gear differed: a fresh package install named one fixed guide camera, so any other guide
camera would never connect. The web service (unprivileged) knows the real guide camera, mount,
pixel size and guide focal length; it writes ``/var/lib/acave/phd2-gear.proposed`` (JSON), and a root path unit
(acave-phd2-apply.path) runs ``acave-guide apply-gear``, which:

* validates the request (INDI device names, numbers in range) and refuses anything else;
* updates [guide] in /etc/acave/guiding.toml (other lines kept; the previous file kept as guiding.toml.bak);
* stops PHD2 (it rewrites its settings on exit), sets the gear profile's camera, mount, pixel size and focal
  length, and starts it again; the calibration is kept unless the camera or mount changed (PHD2 then needs a
  new one anyway);
* writes the outcome to ``/var/lib/acave/phd2-gear.json`` for the page, and removes the request.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path

from . import phd2conf
from .config import parse
from .errors import ConfigError

log = logging.getLogger(__name__)
PROPOSED = Path("/var/lib/acave/phd2-gear.proposed")
RESULT = Path("/var/lib/acave/phd2-gear.json")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+\-()/]{0,79}$")   # an INDI device name, nothing that edits a file
GEAR_PROFILE = 1


def _write(path: Path, text: str, mode: int = 0o644) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def check(req: dict) -> dict:
    """The request's fields, validated: camera / mount (INDI device names), pixel_size_um, focal_length_mm."""
    out: dict = {}
    for k in ("camera", "mount"):
        v = req.get(k)
        if v in (None, ""):
            continue
        if not isinstance(v, str) or not NAME.fullmatch(v):
            raise ConfigError(f"{k}: {v!r} is not an INDI device name")
        out[k] = v
    for k, lo, hi in (("pixel_size_um", 1.0, 30.0), ("focal_length_mm", 20, 5000)):
        v = req.get(k)
        if v in (None, "", 0):
            continue
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo <= float(v) <= hi:
            raise ConfigError(f"{k} must be {lo:g}-{hi:g}")
        out[k] = round(float(v), 2) if k == "pixel_size_um" else int(round(float(v)))
    if not out:
        raise ConfigError("nothing to change")
    return out


def toml_value(v: object) -> str:
    return json.dumps(v) if isinstance(v, str) else str(v)


def edit_guide_section(text: str, values: dict) -> str:
    """``text`` (guiding.toml) with these keys set in [guide]; comments and every other line kept."""
    lines = text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == "[guide]")
    except StopIteration:
        lines += ["", "[guide]"]
        start = len(lines) - 1
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    for key, v in values.items():
        new = f"{key} = {toml_value(v)}"
        for i in range(start + 1, end):
            if lines[i].split("=", 1)[0].strip() == key:
                comment = lines[i][lines[i].index("#"):] if "#" in lines[i].split("=", 1)[1] else ""
                lines[i] = f"{new:<34}{comment}".rstrip() if comment else new
                break
        else:
            lines.insert(end, new)
            end += 1
    return "\n".join(lines) + "\n"


def edit_profile(text: str, values: dict, profile: int = GEAR_PROFILE) -> str:
    p = f"profile/{profile}"
    if "camera" in values:
        text = phd2conf.set_value(text, f"{p}/camera", "LastMenuChoice", f"INDI Camera [{values['camera']}]")
        text = phd2conf.set_value(text, f"{p}/indi", "INDIcam", values["camera"])
    if "mount" in values:
        text = phd2conf.set_value(text, f"{p}/scope", "LastMenuChoice", f"INDI Mount [{values['mount']}]")
        text = phd2conf.set_value(text, f"{p}/indi", "INDImount", values["mount"])
    if "pixel_size_um" in values:
        text = phd2conf.set_value(text, f"{p}/camera", "pixelsize", f"{values['pixel_size_um']:g}")
    if "focal_length_mm" in values:
        text = phd2conf.set_value(text, f"{p}/frame", "focalLength", str(values["focal_length_mm"]))
    return text


def apply_proposed(proposed: Path = PROPOSED, guiding: Path = Path("/etc/acave/guiding.toml"),
                   phd2_file: Path = phd2conf.DEFAULT_FILE, result: Path = RESULT, run=subprocess.run,
                   running=phd2conf.phd2_running, wait_s: float = 15.0) -> dict:
    out: dict = {"ok": False, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    started = False
    try:
        if not proposed.is_file():
            raise FileNotFoundError(f"no request at {proposed}")
        values = check(json.loads(proposed.read_text()))
        old_toml = guiding.read_text()
        new_toml = edit_guide_section(old_toml, values)
        import tomllib
        parse(tomllib.loads(new_toml))  # the whole file must still be a valid guiding.toml
        run(["systemctl", "stop", "acave-phd2.service"], check=True)
        deadline = time.monotonic() + wait_s
        while running() and time.monotonic() < deadline:
            time.sleep(0.5)
        if running():
            raise RuntimeError("PHD2 did not stop")
        if new_toml != old_toml:
            _write(guiding.with_name(guiding.name + ".bak"), old_toml)
            _write(guiding, new_toml)
        if phd2_file.is_file():
            old_p = phd2_file.read_text()
            new_p = edit_profile(old_p, values)
            if new_p != old_p:
                with open(phd2_file, "r+") as f:   # in place: the file stays PHD2's (owner, mode)
                    f.write(new_p)
                    f.truncate()
        run(["systemctl", "start", "acave-phd2.service"], check=True)
        started = True
        out.update(ok=True, applied=values)
        log.info("PHD2 gear set: %s", values)
    except Exception as exc:  # noqa: BLE001 - reported to the page
        out["error"] = str(exc)
        log.error("PHD2 gear request refused: %s", exc)
    finally:
        if not started:
            run(["systemctl", "start", "acave-phd2.service"], check=False)  # never leave guiding off
        try:
            proposed.unlink()
        except OSError:
            pass
        _write(result, json.dumps(out, indent=2) + "\n")
    return out
