"""acave-devices: INDI device bring-up, power control and diagnostics for AstroCave."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path

from . import __version__, identify, plan, udev
from .config import DEFAULT_PATH, DevicesConfig, load
from .errors import AcaveError, ConfigError, DeviceTimeout
from .indi import IndiClient
from .log import setup
from .runner import Runner

log = logging.getLogger("acave_devices")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="acave-devices", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--config", type=Path, default=DEFAULT_PATH)
    p.add_argument("-v", "--verbose", action="count", default=0)
    p.add_argument("--log-json", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("drivers", help="print the indiserver driver list (power box first)")
    sub.add_parser("udev-rules", help="print udev rules for /etc/udev/rules.d/99-zz-acave.rules")
    idp = sub.add_parser("identify", help="list serial devices; --diff N to spot a newly plugged device")
    idp.add_argument("--diff", type=float, metavar="SECONDS")
    pl = sub.add_parser("plan", help="show the steps of bringup / shutdown / recover without running them")
    pl.add_argument("which", choices=["bringup", "shutdown", "recover"])
    pl.add_argument("role", nargs="?")
    sub.add_parser("bringup", help="power box first, then USB enumeration wait, then devices")
    sub.add_parser("shutdown", help="devices first, then power box outputs off, then power box")
    rc = sub.add_parser("recover", help="power-cycle the SV241 USB group of a device and reconnect it")
    rc.add_argument("role")
    sub.add_parser("status", help="devices, connection state, power box outputs and sensors")
    ap = sub.add_parser("apply-proposed", help="(root) install the device configuration proposed by the web page")
    ap.add_argument("--proposed", type=Path, default=Path("/var/lib/acave/devices.toml.proposed"))
    ap.add_argument("--result", type=Path, default=Path("/var/lib/acave/devices-apply.json"))
    pw = sub.add_parser("power", help="manual power box control")
    pw.add_argument("what", choices=["dc", "usb", "dew", "volts"])
    pw.add_argument("channel", type=int, nargs="?", default=1)
    pw.add_argument("value", help="on|off|cycle for dc/usb, 0-100 for dew, 0-15.3 for volts. "
                    "cycle = off, 2 s, on: use it when a port went dead but INDI still shows it On")
    return p


def _client(cfg: DevicesConfig) -> IndiClient:
    c = IndiClient(cfg.indi.host, cfg.indi.port, cfg.indi.timeout).connect()
    c.pump(1.0)  # receive the initial property definitions
    return c


def _onoff(v: str) -> bool:
    if v.lower() in ("on", "1", "true", "yes"):
        return True
    if v.lower() in ("off", "0", "false", "no"):
        return False
    raise ConfigError(f"expected on/off, got {v!r}")


def cmd_status(cfg: DevicesConfig) -> int:
    with _client(cfg) as c:
        c.pump(1.5)
        report: dict = {"devices": {}, "powerbox": None}
        roles = Runner(c, cfg)  # the same choice as bring-up: two "ZWO CCD" cameras never report as one
        for d in cfg.devices:
            name = next(iter(roles._candidates(d)), None)
            if name:
                roles.names[d.role] = name
            conn = c.get(name, "CONNECTION") if name else None
            report["devices"][d.role] = {"device": name, "connected": bool(conn and conn.values.get("CONNECT"))}
        pb = cfg.powerbox.device
        if cfg.powerbox.enabled:
            # The SV241 driver answers getProperties late while it is busy polling the box over serial,
            # so wait for its switch definitions, not just for any update from it.
            try:
                c.wait_for(lambda: c.get(pb, "USB_PORTS") is not None or c.get(pb, "CONNECTION") is not None,
                           min(cfg.indi.timeout, 10.0), f"{pb} properties")
                c.pump(0.5)
            except DeviceTimeout:
                pass
        if cfg.powerbox.enabled and pb not in c.devices():
            report["powerbox_problem"] = (f"no INDI device named {pb!r}: the SV241 driver is not running or not "
                                          "answering. Check: pgrep -a indi_svbony; journalctl -u acave-indi -b")
        if cfg.powerbox.enabled and pb in c.devices():
            def vals(prop: str) -> dict:
                p = c.get(pb, prop)
                return dict(p.values) if p else {}
            report["powerbox"] = {k: vals(k) for k in ("CONNECTION", "POWER_CHANNELS", "USB_PORTS", "DEW_CHANNELS",
                                                       "DEW_DUTY_CYCLES", "VARIABLE_VOLTAGES", "POWER_SENSORS",
                                                       "WEATHER_SV_SENSORS")}
        print(json.dumps(report, indent=2, default=str))
    return 0


def power_cycle(c: IndiClient, cfg: DevicesConfig, what: str, ch: int, off_seconds: float = 2.0,
                sleep: Callable[[float], None] = time.sleep) -> None:
    """Off, wait, on. INDI's PowerInterface only sends a port command when the requested state differs
    from its cached state, so "on" for a port the SV241 already dropped by itself is a silent no-op."""
    prop, elem = ("USB_PORTS", plan.usb(ch)) if what == "usb" else ("POWER_CHANNELS", plan.dc(ch))
    c.set(cfg.powerbox.device, prop, {elem: False}, timeout=cfg.indi.timeout)
    sleep(off_seconds)
    c.set(cfg.powerbox.device, prop, {elem: True}, timeout=cfg.indi.timeout)


def apply_power(c: IndiClient, cfg: DevicesConfig, what: str, ch: int, value: str) -> None:
    """dc/usb on|off|cycle, dew 0-100 (%), volts 0-15.3, on an open client."""
    if not cfg.powerbox.enabled:
        raise ConfigError("powerbox.enabled = false")
    limit = {"dc": 5, "usb": 2, "dew": 2, "volts": 1}.get(what)
    if limit is None:
        raise ConfigError(f"unknown output {what!r} (dc, usb, dew, volts)")
    if not 1 <= ch <= limit:
        raise ConfigError(f"{what} channel must be 1-{limit}")
    dev = cfg.powerbox.device
    if value == "cycle":
        if what not in ("dc", "usb"):
            raise ConfigError("cycle applies to dc and usb only")
        power_cycle(c, cfg, what, ch)
        return
    vals: dict[str, object]
    if what == "dc":
        prop, vals = "POWER_CHANNELS", {plan.dc(ch): _onoff(value)}
    elif what == "usb":
        prop, vals = "USB_PORTS", {plan.usb(ch): _onoff(value)}
    elif what == "dew":
        pct = _float(value)
        if not 0 <= pct <= 100:
            raise ConfigError("dew duty cycle must be 0-100")
        prop, vals = "DEW_DUTY_CYCLES", {plan.dew(ch): pct}
    else:
        volts = _float(value)
        if not 0 <= volts <= 15.3:
            raise ConfigError("regulated output must be 0-15.3 V")
        prop, vals = "VARIABLE_VOLTAGES", {"VAR_CHANNEL_1": volts}
    c.set(dev, prop, vals, timeout=cfg.indi.timeout)
    if what == "dew":
        c.set(dev, "DEW_CHANNELS", {plan.dew(ch): _float(value) > 0}, timeout=cfg.indi.timeout)
    if what == "volts":
        c.set(dev, "VARIABLE_CHANNELS", {"VAR_CHANNEL_1": _float(value) > 0}, timeout=cfg.indi.timeout)


def _float(v: str) -> float:
    try:
        return float(v)
    except ValueError:
        raise ConfigError(f"expected a number, got {v!r}") from None


def cmd_power(cfg: DevicesConfig, what: str, ch: int, value: str) -> int:
    with _client(cfg) as c:
        apply_power(c, cfg, what, ch, value)
    if value == "cycle":
        print(f"{what} {ch} -> cycled (off, on)")
        return 0
    print(f"{what} {ch} -> {value}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup(args.verbose, args.log_json)
    try:
        if args.cmd == "identify":
            if args.diff:   # before watching, or the prompt only appears once the window has closed
                print(f"plug the device in now... (watching {args.diff:.0f}s)", file=sys.stderr, flush=True)
            devs = identify.watch(args.diff) if args.diff else identify.scan()
            for d in devs:
                print(f"{d.node:14} {d.vendor_id}:{d.model_id} {d.vendor} {d.model}\n"
                      f"{'':14} ID_PATH={d.id_path}\n{'':14} ID_SERIAL_SHORT={d.serial or '-'}  {d.guess}")
                if d.vendor_id and d.model_id:
                    print(f"{'':14} -> to find this device on any USB socket, list its id in /etc/acave/devices.toml:\n"
                          f'{"":17}usb_ids = ["{d.vendor_id}:{d.model_id}"]')
            if not devs:
                print("no new serial devices" if args.diff else "no serial devices found")
            return 0
        if args.cmd == "apply-proposed":
            from .apply import apply_proposed  # noqa: PLC0415
            return 0 if apply_proposed(args.proposed, args.config, args.result)["ok"] else 1
        cfg = load(args.config)
        if args.cmd == "drivers":
            print(" ".join(cfg.drivers()))
            return 0
        if args.cmd == "udev-rules":
            sys.stdout.write(udev.render(cfg))
            return 0
        if args.cmd == "plan":
            steps = {"bringup": lambda: plan.bringup(cfg), "shutdown": lambda: plan.shutdown(cfg),
                     "recover": lambda: plan.recover(cfg, args.role or "")}[args.which]()
            for i, s in enumerate(steps, 1):
                detail = s.values or (f"{s.seconds:g}s" if s.op == "wait" else "")
                print(f"{i:2}. {s.op:20} {s.target:18} {s.prop:18} {detail} {s.note}".rstrip())
            return 0
        if args.cmd == "status":
            return cmd_status(cfg)
        if args.cmd == "power":
            return cmd_power(cfg, args.what, args.channel, args.value)
        steps = {"bringup": lambda: plan.bringup(cfg), "shutdown": lambda: plan.shutdown(cfg),
                 "recover": lambda: plan.recover(cfg, args.role)}[args.cmd]()
        with _client(cfg) as c:
            out = Runner(c, cfg).run(steps)
        for label, err in out.failed.items():
            print(f"FAILED {label}: {err}", file=sys.stderr)
        print(f"{args.cmd}: {len(out.ok)} step(s) ok, {len(out.failed)} failed")
        return 0 if out.success else 1
    except ValueError as exc:
        log.error("%s", exc)
        return 2
    except AcaveError as exc:
        log.error("%s", exc)
        return exc.exit_code
