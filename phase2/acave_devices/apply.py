"""Apply a device configuration proposed by the web page (the setup page's gear step).

The web service runs unprivileged and cannot write /etc/acave or restart INDI. It writes its proposal to
``/var/lib/acave/devices.toml.proposed``; a root systemd path unit (acave-devices-apply.path) then runs
``acave-devices apply-proposed``, which:

* validates it like any devices.toml (driver names, USB ids, ...) and refuses it otherwise;
* installs it as /etc/acave/devices.toml (the previous one kept as devices.toml.bak);
* regenerates the udev rules and INDI's driver list;
* restarts indiserver only when the driver list changed (a restart reboots the power box's controller),
  then the device bring-up;
* writes the outcome to ``/var/lib/acave/devices-apply.json`` for the page, and removes the proposal.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path

from . import udev
from .config import load

log = logging.getLogger(__name__)
UDEV_RULES = Path("/etc/udev/rules.d/99-zz-acave.rules")
INDI_ENV = Path("/etc/acave/indi.env")


def _write(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def apply_proposed(proposed: Path, target: Path, result: Path, udev_rules: Path = UDEV_RULES,
                   indi_env: Path = INDI_ENV, run=subprocess.run) -> dict:
    out: dict = {"ok": False, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        if not proposed.is_file():
            raise FileNotFoundError(f"no proposal at {proposed}")
        cfg = load(proposed)  # validates; refuses anything a devices.toml may not hold
        text = proposed.read_text()
        drivers = " ".join(cfg.drivers())
        env = f'ACAVE_INDI_DRIVERS="{drivers}"\n'
        old_env = indi_env.read_text() if indi_env.is_file() else ""
        if target.is_file():
            _write(target.with_name(target.name + ".bak"), target.read_text())
        _write(target, text)
        _write(udev_rules, udev.render(cfg))
        _write(indi_env, env)
        run(["udevadm", "control", "--reload"], check=False)
        run(["udevadm", "trigger", "--subsystem-match=tty", "--subsystem-match=usb"], check=False)
        restart = env != old_env
        if restart:
            run(["systemctl", "restart", "acave-indi.service"], check=True)
        run(["systemctl", "restart", "acave-devices.service"], check=True)
        # the web service keeps the devices.toml it read at start, so a new main camera would stay unused
        # until a power cycle. Restarted (without waiting) so the change takes effect now
        run(["systemctl", "--no-block", "restart", "acave-api.service"], check=False)
        out.update(ok=True, drivers=drivers, indi_restarted=restart, api_restarted=True)
        log.info("applied the proposed device configuration (drivers: %s%s)", drivers,
                 ", INDI restarted" if restart else "")
    except Exception as exc:  # noqa: BLE001 - reported to the page
        out["error"] = str(exc)
        log.error("proposed device configuration refused: %s", exc)
    finally:
        try:
            proposed.unlink()
        except OSError:
            pass
        _write(result, json.dumps(out, indent=2) + "\n")
    return out
