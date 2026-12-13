"""A small simulated indiserver for tests (real TCP, INDI XML protocol).

Models what matters for bring-up ordering:
* "SVBONY PowerBox" (indi_svbony_powerbox): standard PowerInterface properties; output switches
  are rejected (Alert) until the box is connected.
* ZWO USB devices only *exist* (are defined) once the SV241 USB group feeding them is on, and
  disappear (delProperty) when it is switched off, as real INDI ASI drivers behave on enumeration.
* "ZWO AM5" (mount) is always defined; connecting needs CONNECTION_MODE serial and the right port.
Every client command is recorded in ``log`` for ordering assertions.
"""

from __future__ import annotations

import socket
import threading
import xml.parsers.expat
from dataclasses import dataclass, field
from xml.sax.saxutils import escape, quoteattr

PB = "SVBONY PowerBox"
USB_DEVICES = {  # device -> SV241 USB group (1 = "C,1,2", 2 = "3,4,5")
    "ZWO CCD ASI585MC Pro": 2,
    "ZWO CCD ASI120MM-S": 1,
    "ZWO EAF": 1,
    "ZWO EFW": 1,
}
MOUNT = "ZWO AM5"


@dataclass
class P:
    kind: str
    values: dict
    perm: str = "rw"
    rule: str = "AnyOfMany"
    state: str = "Idle"


def _conn() -> P:
    return P("Switch", {"CONNECT": False, "DISCONNECT": True}, rule="OneOfMany")


@dataclass
class World:
    pb_port_expected: str
    mount_port_expected: str
    devices: dict[str, dict[str, P]] = field(default_factory=dict)
    log: list[tuple[str, str, dict]] = field(default_factory=list)
    usb_hw: dict[int, bool] = field(default_factory=lambda: {1: False, 2: False})  # real port power

    def __post_init__(self) -> None:
        self.devices[PB] = {
            "CONNECTION": _conn(),
            "DEVICE_PORT": P("Text", {"PORT": "/dev/ttyUSB0"}),
            "DEVICE_AUTO_SEARCH": P("Switch", {"INDI_ENABLED": True, "INDI_DISABLED": False}, rule="OneOfMany"),
            "CONFIG_PROCESS": P("Switch", {"CONFIG_LOAD": False, "CONFIG_SAVE": False, "CONFIG_DEFAULT": False,
                                           "CONFIG_PURGE": False}, rule="AtMostOne"),
            "POWER_CHANNELS": P("Switch", {f"POWER_CHANNEL_{i}": False for i in range(1, 6)}),
            "DEW_CHANNELS": P("Switch", {f"DEW_CHANNEL_{i}": False for i in range(1, 3)}),
            "DEW_DUTY_CYCLES": P("Number", {f"DEW_CHANNEL_{i}": 0.0 for i in range(1, 3)}),
            "USB_PORTS": P("Switch", {"USB_PORT_1": False, "USB_PORT_2": False}),
            "VARIABLE_CHANNELS": P("Switch", {"VAR_CHANNEL_1": False}),
            "VARIABLE_VOLTAGES": P("Number", {"VAR_CHANNEL_1": 0.0}),
            "WEATHER_SV_SENSORS": P("Number", {"SHT40_TEMP": 6.5, "SHT40_HUMI": 80.0, "DEW_POINT": 3.2}, perm="ro"),
        }
        self.devices[MOUNT] = {
            "CONNECTION": _conn(),
            "CONNECTION_MODE": P("Switch", {"CONNECTION_SERIAL": False, "CONNECTION_TCP": True}, rule="OneOfMany"),
            "DEVICE_PORT": P("Text", {"PORT": "/dev/ttyACM0"}),
            "DEVICE_BAUD_RATE": P("Switch", {"9600": False, "115200": True}, rule="OneOfMany"),
        }

    def pb_connected(self) -> bool:
        return self.devices[PB]["CONNECTION"].values["CONNECT"]

    def usb_on(self, group: int) -> bool:
        return self.usb_hw[group]


def _vec(verb: str, dev: str, name: str, p: P) -> str:
    kind = p.kind
    inner = []
    for k, v in p.values.items():
        body = ("On" if v else "Off") if kind == "Switch" else (repr(float(v)) if kind == "Number" else escape(str(v)))
        inner.append(f"<{'def' if verb == 'def' else 'one'}{kind} name={quoteattr(k)}>{body}"
                     f"</{'def' if verb == 'def' else 'one'}{kind}>")
    extra = f" perm={quoteattr(p.perm)} rule={quoteattr(p.rule)}" if verb == "def" else ""
    return (f"<{verb}{kind}Vector device={quoteattr(dev)} name={quoteattr(name)} state={quoteattr(p.state)}{extra}>"
            + "".join(inner) + f"</{verb}{kind}Vector>")


class FakeIndiServer:
    def __init__(self, pb_port: str, mount_port: str) -> None:
        self.world = World(pb_port, mount_port)
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.port = self.sock.getsockname()[1]
        self.lock = threading.Lock()
        self.clients: list[socket.socket] = []
        threading.Thread(target=self._accept, daemon=True).start()

    # ------------------------------------------------------------- plumbing
    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.clients.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _broadcast(self, xml: str) -> None:
        for c in list(self.clients):
            try:
                c.sendall(xml.encode())
            except OSError:
                self.clients.remove(c)

    def close(self) -> None:
        self.sock.close()
        for c in self.clients:
            c.close()

    def _serve(self, conn: socket.socket) -> None:
        stack: list[tuple[str, dict, list]] = []
        text: list[str] = []

        def start(tag, attrs):
            if tag == "root":
                return
            stack.append((tag, attrs, []))
            text.clear()

        def chars(t):
            text.append(t)

        def end(tag):
            if tag == "root" or not stack:
                return
            t, a, kids = stack.pop()
            if stack:
                stack[-1][2].append((a.get("name"), "".join(text).strip()))
            else:
                with self.lock:
                    self._handle(conn, t, a, kids)
            text.clear()

        parser = xml.parsers.expat.ParserCreate()
        if hasattr(parser, "SetReparseDeferralEnabled"):
            parser.SetReparseDeferralEnabled(False)
        parser.StartElementHandler, parser.EndElementHandler, parser.CharacterDataHandler = start, end, chars
        parser.Parse("<root>", False)
        while True:
            try:
                data = conn.recv(65536)
            except OSError:
                return
            if not data:
                return
            parser.Parse(data, False)

    # ---------------------------------------------------------------- model
    def _defs(self, dev: str) -> str:
        return "".join(_vec("def", dev, n, p) for n, p in self.world.devices[dev].items())

    def _visible(self) -> list[str]:
        return list(self.world.devices)

    def _handle(self, conn: socket.socket, tag: str, a: dict, kids: list) -> None:
        w = self.world
        if tag == "getProperties":   # one device when asked for one; a hung driver's devices never answer
            devs = [a["device"]] if a.get("device") in w.devices else self._visible()
            conn.sendall("".join(self._defs(d) for d in devs if d not in getattr(w, "hung", ())).encode())
            return
        if not tag.startswith("new"):
            return
        dev, name = a["device"], a["name"]
        values = {}
        for k, v in kids:
            values[k] = (v == "On") if tag == "newSwitchVector" else (float(v) if tag == "newNumberVector" else v)
        w.log.append((dev, name, values))
        if dev not in w.devices or name not in w.devices[dev]:
            return
        p = w.devices[dev][name]
        if p.rule == "OneOfMany" and tag == "newSwitchVector":
            on = next((k for k, v in values.items() if v), None)
            if on:
                values = {k: k == on for k in p.values}
        ok = True
        if dev == PB and name not in ("CONNECTION", "DEVICE_PORT", "DEVICE_AUTO_SEARCH", "CONFIG_PROCESS") \
                and not w.pb_connected():
            ok = False
        if name == "CONNECTION" and values.get("CONNECT"):
            if dev == PB:
                ok = w.devices[PB]["DEVICE_PORT"].values["PORT"] == w.pb_port_expected
            elif dev == MOUNT:
                m = w.devices[MOUNT]
                ok = (m["CONNECTION_MODE"].values["CONNECTION_SERIAL"]
                      and m["DEVICE_PORT"].values["PORT"] == w.mount_port_expected
                      and m["DEVICE_BAUD_RATE"].values["9600"]) or (
                    # the mount's network (TCP 4030) with an address set
                    m["CONNECTION_MODE"].values.get("CONNECTION_TCP") and "DEVICE_ADDRESS" in m
                    and m["DEVICE_ADDRESS"].values.get("ADDRESS") not in ("", "192.168.4.1"))
            else:
                ok = w.usb_on(USB_DEVICES[dev]) if dev in USB_DEVICES else True  # devices on the Pi's own USB
        if not ok:
            p.state = "Alert"
            self._broadcast(_vec("set", dev, name, p))
            return
        if name == "CONFIG_PROCESS":
            p.state = "Ok"
            self._broadcast(_vec("set", dev, name, p))
            return
        if dev == PB and name == "USB_PORTS":
            # As INDI's PowerInterface does: compare element i of the property with the i-th value
            # *as sent* (positional, whatever its name), and only changed ports reach the hardware.
            sent = list(values.values())
            for i, (k, cached) in enumerate(list(p.values.items())):
                if i < len(sent) and cached != sent[i]:
                    self.world.usb_hw[i + 1] = sent[i]
                    p.values[k] = sent[i]
            p.state = "Ok"
            self._broadcast(_vec("set", dev, name, p))
            self._sync_usb()
            return
        p.values.update(values)
        p.state = "Ok"
        self._broadcast(_vec("set", dev, name, p))

    def trip_usb(self, group: int) -> None:
        """The SV241 drops a USB group by itself (INDI's cached state still says On)."""
        with self.lock:
            self.world.usb_hw[group] = False
            self._sync_usb()

    def _sync_usb(self) -> None:
        w = self.world
        for d, group in USB_DEVICES.items():
            present = d in w.devices
            if w.usb_on(group) and not present:
                w.devices[d] = {"CONNECTION": _conn()}
                self._broadcast(self._defs(d))
            elif not w.usb_on(group) and present:
                del w.devices[d]
                self._broadcast(f'<delProperty device={quoteattr(d)}/>')
