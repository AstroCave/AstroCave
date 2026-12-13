"""devices.toml: which INDI drivers to run, how the SV241 Pro is reached and what it powers."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ConfigError
from .ports import valid_usb_id

DEFAULT_PATH = Path("/etc/acave/devices.toml")
_SAFE_UDEV = re.compile(r"^[A-Za-z0-9._:+-]*$")
POWERBOX_DRIVER = "indi_svbony_powerbox"
DC_CHANNELS, DEW_CHANNELS, USB_GROUPS = 5, 2, 2  # SV241 Pro: DC 1-5, PWM 1-2, USB groups "C,1,2" and "3,4,5"


@dataclass
class IndiConf:
    host: str = "127.0.0.1"
    port: int = 7624
    timeout: float = 15.0
    control_fifo: str = "/run/acave-indi/control"  # indiserver -f: AstroCave restarts single drivers through it


@dataclass
class PowerboxConf:
    enabled: bool = True
    device: str = "SVBONY PowerBox"
    port: str = "/dev/svbony-powerbox"
    # the box's USB-serial adapter (SV241 Pro: WCH CH340). Its port is found by these, wherever it is plugged in
    usb_ids: list[str] = field(default_factory=lambda: ["1a86:7523"])
    udev_id_path: str = ""  # optional pin to one USB socket (not needed: usb_ids find it anywhere)
    udev_serial: str = ""
    dc_on: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    usb_on: list[int] = field(default_factory=lambda: [1, 2])
    dew_percent: dict[int, float] = field(default_factory=dict)
    regulated_volts: float = 0.0
    enumerate_wait: float = 10.0
    shutdown_dc_off: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    shutdown_usb_off: list[int] = field(default_factory=list)


@dataclass
class DeviceConf:
    role: str
    driver: str
    prefixes: list[str]
    port: str = ""
    usb_ids: list[str] = field(default_factory=list)  # serial devices: "vendor:model" of its USB adapter (any socket)
    connection_mode: str = ""  # e.g. CONNECTION_SERIAL for drivers that also speak TCP/Wi-Fi
    baud: str = ""
    usb_group: int = 0  # SV241 USB group powering it (0 = not behind the power box)
    dc: list[int] = field(default_factory=list)  # SV241 DC outputs it depends on
    connect: bool = True
    optional: bool = False  # not always plugged in (e.g. a rotator on another rig): absent is not a failure


@dataclass
class DevicesConfig:
    indi: IndiConf = field(default_factory=IndiConf)
    powerbox: PowerboxConf = field(default_factory=PowerboxConf)
    devices: list[DeviceConf] = field(default_factory=list)

    def device(self, role: str) -> DeviceConf:
        for d in self.devices:
            if d.role == role:
                return d
        raise ConfigError(f"no device with role {role!r} (known: {', '.join(d.role for d in self.devices)})")

    def drivers(self) -> list[str]:
        """Driver executables for indiserver, power box first, de-duplicated in order."""
        out: list[str] = [POWERBOX_DRIVER] if self.powerbox.enabled else []
        for d in self.devices:
            if d.driver not in out:
                out.append(d.driver)
        return out


def _take(table: dict, cls, where: str):
    known = set(cls.__dataclass_fields__)
    unknown = set(table) - known
    if unknown:
        raise ConfigError(f"unknown key(s) in [{where}]: {', '.join(sorted(unknown))} "
                          f"(valid keys: {', '.join(sorted(known))})")
    try:
        return cls(**table)
    except TypeError as exc:
        raise ConfigError(f"[{where}]: {exc}") from exc


def _check_list(name: str, values: list[int], upper: int) -> None:
    bad = [v for v in values if not isinstance(v, int) or not 1 <= v <= upper]
    if bad:
        raise ConfigError(f"{name}: values must be 1..{upper}, got {bad}")


def parse(data: dict) -> DevicesConfig:
    unknown = set(data) - {"indi", "powerbox", "device"}
    if unknown:
        raise ConfigError(f"unknown section(s): {', '.join(sorted(unknown))}")
    cfg = DevicesConfig()
    if "indi" in data:
        cfg.indi = _take(data["indi"], IndiConf, "indi")
    if "powerbox" in data:
        pb = dict(data["powerbox"])
        if "dew_percent" in pb:
            try:
                pb["dew_percent"] = {int(k): float(v) for k, v in pb["dew_percent"].items()}
            except (TypeError, ValueError, AttributeError) as exc:
                raise ConfigError("powerbox.dew_percent must map channel numbers to percentages") from exc
        cfg.powerbox = _take(pb, PowerboxConf, "powerbox")
    for i, d in enumerate(data.get("device", [])):
        dev = _take(d, DeviceConf, f"device #{i + 1}")
        if not dev.prefixes:
            raise ConfigError(f"device {dev.role!r}: prefixes must list at least one INDI device-name prefix")
        cfg.devices.append(dev)
    validate(cfg)
    return cfg


def validate(cfg: DevicesConfig) -> None:
    pb = cfg.powerbox
    _check_list("powerbox.dc_on", pb.dc_on, DC_CHANNELS)
    _check_list("powerbox.shutdown_dc_off", pb.shutdown_dc_off, DC_CHANNELS)
    _check_list("powerbox.usb_on", pb.usb_on, USB_GROUPS)
    _check_list("powerbox.shutdown_usb_off", pb.shutdown_usb_off, USB_GROUPS)
    _check_list("powerbox.dew_percent channels", list(pb.dew_percent), DEW_CHANNELS)
    if any(not 0 <= v <= 100 for v in pb.dew_percent.values()):
        raise ConfigError("powerbox.dew_percent values must be 0-100")
    if not 0 <= pb.regulated_volts <= 15.3:
        raise ConfigError("powerbox.regulated_volts must be 0-15.3 V")
    if not 0 <= pb.enumerate_wait <= 120:
        raise ConfigError("powerbox.enumerate_wait must be 0-120 s")
    for name in ("udev_id_path", "udev_serial"):
        if not _SAFE_UDEV.match(getattr(pb, name)):
            raise ConfigError(f"powerbox.{name} contains characters not allowed in a udev rule")
    for where, ids in [("powerbox", pb.usb_ids), *((f"device {d.role!r}", d.usb_ids) for d in cfg.devices)]:
        bad = [u for u in ids if not isinstance(u, str) or not valid_usb_id(u)]
        if bad:
            raise ConfigError(f"{where}: usb_ids must look like \"1a86:7523\" (vendor:model from lsusb), got {bad}")
    roles = [d.role for d in cfg.devices]
    if len(roles) != len(set(roles)):
        raise ConfigError("device roles must be unique")
    for d in cfg.devices:
        if not re.fullmatch(r"indi_[a-z0-9_]+", d.driver):
            raise ConfigError(f"device {d.role!r}: driver must be an indi_* executable name")
        if d.usb_group and not 1 <= d.usb_group <= USB_GROUPS:
            raise ConfigError(f"device {d.role!r}: usb_group must be 0-{USB_GROUPS}")
        _check_list(f"device {d.role!r} dc", d.dc, DC_CHANNELS)
        if (d.usb_group or d.dc) and not pb.enabled:
            raise ConfigError(f"device {d.role!r} depends on the power box but powerbox.enabled = false")
    if not 1 <= cfg.indi.port <= 65535:
        raise ConfigError("indi.port out of range")


def load(path: Path = DEFAULT_PATH) -> DevicesConfig:
    if not path.is_file():
        raise ConfigError(f"config not found: {path} (copy phase2/config/devices.toml.example)")
    try:
        return parse(tomllib.loads(path.read_text()))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc


# ----------------------------------------------------------------------------------------- writing back
def _toml_value(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def render(cfg: DevicesConfig, header: str = "") -> str:
    """devices.toml text for ``cfg`` (only values that differ from the defaults, so it stays readable)."""
    def table(obj, defaults) -> list[str]:
        return [f"{k} = {_toml_value(getattr(obj, k))}" for k in obj.__dataclass_fields__
                if getattr(obj, k) != getattr(defaults, k)]

    lines = [header.rstrip()] if header else []
    lines += ["[indi]", *table(cfg.indi, IndiConf()), "", "[powerbox]",
              *[f"{k} = {_toml_value(getattr(cfg.powerbox, k))}" for k in ("enabled", "device")],
              *[x for x in table(cfg.powerbox, PowerboxConf()) if not x.startswith(("enabled ", "device "))]]
    for d in cfg.devices:
        base = DeviceConf(d.role, d.driver, d.prefixes)
        lines += ["", "[[device]]", f"role = {_toml_value(d.role)}", f"driver = {_toml_value(d.driver)}",
                  f"prefixes = {_toml_value(d.prefixes)}",
                  *[x for x in table(d, base) if not x.startswith(("role ", "driver ", "prefixes "))]]
    text = "\n".join(lines) + "\n"
    parse(tomllib.loads(text))  # what is written must load back
    return text
