"""udev rules: ZWO USB permissions and stable names for the mount and the SV241 Pro."""

from __future__ import annotations

from .config import DevicesConfig

HEADER = "# Managed by acave-devices (phase 2). Regenerate with: acave-devices udev-rules > this file\n"


def render(cfg: DevicesConfig) -> str:
    lines = [
        HEADER,
        "# ZWO cameras, EAF focuser, EFW filter wheel: group access instead of world-writable (0666)",
        'SUBSYSTEMS=="usb", ATTRS{idVendor}=="03c3", GROUP="plugdev", MODE="0660"',
        "",
        "# ZWO AM-series mount (USB CDC-ACM, e.g. AM3 03c3:4001) -> /dev/zwo-mount",
        'SUBSYSTEM=="tty", ATTRS{idVendor}=="03c3", SYMLINK+="zwo-mount", GROUP="dialout", MODE="0660"',
        "",
    ]
    pb = cfg.powerbox
    if pb.enabled and (pb.udev_id_path or pb.udev_serial):
        match = f'ENV{{ID_PATH}}=="{pb.udev_id_path}"' if pb.udev_id_path else f'ENV{{ID_SERIAL_SHORT}}=="{pb.udev_serial}"'
        lines += [
            "# SVBony SV241 Pro (USB serial), pinned in devices.toml -> /dev/svbony-powerbox",
            f'SUBSYSTEM=="tty", {match}, SYMLINK+="svbony-powerbox", GROUP="dialout", MODE="0660"',
        ]
    elif pb.enabled and pb.usb_ids:
        # any USB socket. With two adapters of the same kind the name may point at the other one: AstroCave
        # then tries every matching port and keeps the one where the power box's driver connects.
        lines.append("# SVBony SV241 Pro (USB serial adapter, any USB socket) -> /dev/svbony-powerbox")
        for u in pb.usb_ids:
            vid, pid = u.lower().split(":")
            lines.append(f'SUBSYSTEM=="tty", ENV{{ID_VENDOR_ID}}=="{vid}", ENV{{ID_MODEL_ID}}=="{pid}", '
                         'SYMLINK+="svbony-powerbox", GROUP="dialout", MODE="0660"')
    return "\n".join(lines) + "\n"
