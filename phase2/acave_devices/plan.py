"""Pure planning of bring-up / shutdown / recovery as ordered steps (executed by runner.py).

Rules (from the design note): the power box connects first and disconnects last; USB-powered
devices are connected only after their USB group is on and the bus has had time to enumerate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import DevicesConfig

ON, OFF = True, False


@dataclass(frozen=True)
class Step:
    op: str  # powerbox_connect | switch | number | wait | device_connect | device_disconnect | powerbox_disconnect
    target: str = ""  # device name or role
    prop: str = ""
    values: dict = field(default_factory=dict, hash=False, compare=True)
    seconds: float = 0.0
    note: str = ""


def dc(n: int) -> str:
    return f"POWER_CHANNEL_{n}"


def usb(n: int) -> str:
    return f"USB_PORT_{n}"


def dew(n: int) -> str:
    return f"DEW_CHANNEL_{n}"


def bringup(cfg: DevicesConfig) -> list[Step]:
    pb, steps = cfg.powerbox, []
    if pb.enabled:
        steps.append(Step("powerbox_connect", pb.device, note=f"port {pb.port}"))
        needed_dc = sorted(set(pb.dc_on) | {c for d in cfg.devices for c in d.dc})
        needed_usb = sorted(set(pb.usb_on) | {d.usb_group for d in cfg.devices if d.usb_group})
        if needed_dc:
            steps.append(Step("switch", pb.device, "POWER_CHANNELS", {dc(n): ON for n in needed_dc}, note="DC outputs on"))
        if pb.dew_percent:
            steps.append(Step("number", pb.device, "DEW_DUTY_CYCLES", {dew(n): v for n, v in sorted(pb.dew_percent.items())}))
            steps.append(Step("switch", pb.device, "DEW_CHANNELS",
                              {dew(n): v > 0 for n, v in sorted(pb.dew_percent.items())}, note="dew heaters"))
        if pb.regulated_volts > 0:
            steps.append(Step("number", pb.device, "VARIABLE_VOLTAGES", {"VAR_CHANNEL_1": pb.regulated_volts}))
            steps.append(Step("switch", pb.device, "VARIABLE_CHANNELS", {"VAR_CHANNEL_1": ON}))
        if needed_usb:
            steps.append(Step("switch", pb.device, "USB_PORTS", {usb(n): ON for n in needed_usb}, note="USB groups on"))
        if needed_dc or needed_usb:
            steps.append(Step("wait", seconds=pb.enumerate_wait, note="let USB devices enumerate"))
    for d in cfg.devices:
        if d.connect:
            steps.append(Step("device_connect", d.role))
    return steps


def shutdown(cfg: DevicesConfig) -> list[Step]:
    pb, steps = cfg.powerbox, []
    for d in reversed(cfg.devices):
        if d.connect:
            steps.append(Step("device_disconnect", d.role))
    if pb.enabled:
        if pb.dew_percent:
            steps.append(Step("switch", pb.device, "DEW_CHANNELS", {dew(n): OFF for n in sorted(pb.dew_percent)}))
        if pb.shutdown_usb_off:
            steps.append(Step("switch", pb.device, "USB_PORTS", {usb(n): OFF for n in pb.shutdown_usb_off}))
        if pb.shutdown_dc_off:
            steps.append(Step("switch", pb.device, "POWER_CHANNELS", {dc(n): OFF for n in pb.shutdown_dc_off}))
        # The box stays connected: closing its serial port reboots its controller, which drops every output
        # and USB port for a moment (2026-10-23 this took the PoE-powered Pi down during a service restart).
        # The driver lets go of it when indiserver stops; bring-up finds it still connected and leaves it.
    return steps


def recover(cfg: DevicesConfig, role: str, off_seconds: float = 3.0) -> list[Step]:
    """Power-cycle the USB group feeding ``role``, then reconnect every device on that group."""
    dev = cfg.device(role)
    if not dev.usb_group:
        raise ValueError(f"{role} is not powered through an SV241 USB group; unplug/replug it instead")
    group = dev.usb_group
    affected = [d for d in cfg.devices if d.usb_group == group and d.connect]
    steps = [Step("device_disconnect", d.role) for d in affected]
    steps += [
        Step("switch", cfg.powerbox.device, "USB_PORTS", {usb(group): OFF}, note=f"USB group {group} off"),
        Step("wait", seconds=off_seconds),
        Step("switch", cfg.powerbox.device, "USB_PORTS", {usb(group): ON}, note=f"USB group {group} on"),
        Step("wait", seconds=cfg.powerbox.enumerate_wait, note="let USB devices enumerate"),
    ]
    steps += [Step("device_connect", d.role) for d in affected]
    return steps
