"""Minimal INDI client (XML over TCP, protocol 1.7), standard library only.

The protocol is a stream of XML elements with no enclosing root:
``def*Vector`` defines a property, ``set*Vector`` updates it, ``delProperty`` removes it,
``message`` carries device log lines. Clients change properties with ``new*Vector``.

:class:`IndiStream` turns bytes into an up-to-date property cache and is pure (unit-tested
with canned server output). :class:`IndiClient` adds the socket, blocking waits and setters.
"""

from __future__ import annotations

import codecs
import logging
import re
import socket
import time
import xml.parsers.expat
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from xml.etree.ElementTree import Element, SubElement
from xml.sax.saxutils import escape, quoteattr

from .errors import DeviceError, DeviceTimeout, IndiConnectionError

log = logging.getLogger(__name__)

KINDS = {"Switch", "Number", "Text", "Light", "BLOB"}
# Characters XML 1.0 forbids. A driver that echoes raw serial bytes into a message (e.g. a power
# box rebooting mid-line) puts them on the wire, and one of them would make expat reject the rest
# of the stream.
_BAD_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_SEXA = re.compile(r"^\s*([+-]?)(\d+(?:\.\d*)?)[:\s](\d+(?:\.\d*)?)(?:[:\s](\d+(?:\.\d*)?))?\s*$")


def parse_number(text: str) -> float:
    """INDI numbers may be plain floats or sexagesimal ('12:30:00', '-05 30 15')."""
    t = (text or "").strip()
    try:
        return float(t)
    except ValueError:
        pass
    m = _SEXA.match(t)
    if not m:
        raise ValueError(f"not an INDI number: {text!r}")
    sign = -1.0 if m.group(1) == "-" else 1.0
    deg, mins, secs = float(m.group(2)), float(m.group(3)), float(m.group(4) or 0)
    return sign * (deg + mins / 60 + secs / 3600)


@dataclass
class Property:
    device: str
    name: str
    kind: str  # Switch | Number | Text | Light | BLOB
    state: str = "Idle"  # Idle | Ok | Busy | Alert
    perm: str = "ro"
    rule: str = ""
    label: str = ""
    group: str = ""
    values: dict[str, object] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)

    def on(self) -> list[str]:
        """Names of switch elements currently On."""
        return [k for k, v in self.values.items() if v is True]


@dataclass
class Message:
    device: str
    text: str
    timestamp: str


def _value(kind: str, raw: str | None) -> object:
    raw = (raw or "").strip()
    if kind == "Switch":
        return raw == "On"
    if kind == "Number":
        try:
            return parse_number(raw)
        except ValueError:
            return float("nan")
    return raw  # Text, Light (Idle/Ok/Busy/Alert), BLOB (ignored content)


class IndiStream:
    """Incremental parser: feed() raw bytes, read .props / .messages."""

    def __init__(self) -> None:
        self.props: dict[tuple[str, str], Property] = {}
        self.messages: list[Message] = []
        self._changed: list[tuple[str, str]] = []
        self._stack: list[Element] = []
        p = xml.parsers.expat.ParserCreate()
        # expat >= 2.6 may defer parsing small chunks ("reparse deferral"), which would hold back
        # the last update of a burst until the next packet arrives. Turn it off where supported.
        if hasattr(p, "SetReparseDeferralEnabled"):
            p.SetReparseDeferralEnabled(False)
        p.StartElementHandler = self._start
        p.EndElementHandler = self._end
        p.CharacterDataHandler = self._chars
        p.Parse("<indistream>", False)  # the INDI stream has no root element; give it one
        self._parser = p
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")  # chunks may split a character

    def feed(self, data: bytes | str) -> list[tuple[str, str]]:
        """Parse a chunk; return (device, property) keys that changed.

        Invalid UTF-8 and characters XML forbids are replaced or dropped first. Anything expat
        still cannot read raises :class:`IndiConnectionError`: the stream is out of step and the
        caller must reconnect (a fresh connection resends every property).
        """
        text = data if isinstance(data, str) else self._utf8.decode(data)
        try:
            self._parser.Parse(_BAD_XML.sub("", text), False)
        except xml.parsers.expat.ExpatError as exc:
            raise IndiConnectionError(f"unreadable data from indiserver ({exc}): reconnecting") from exc
        changed, self._changed = self._changed, []
        return changed

    def _start(self, tag: str, attrs: dict[str, str]) -> None:
        if tag == "indistream":
            return
        el = SubElement(self._stack[-1], tag, attrs) if self._stack else Element(tag, attrs)
        el.text = ""
        self._stack.append(el)

    def _chars(self, text: str) -> None:
        if self._stack:
            self._stack[-1].text = (self._stack[-1].text or "") + text

    def _end(self, tag: str) -> None:
        if tag == "indistream" or not self._stack:
            return
        el = self._stack.pop()
        if not self._stack:  # a complete top-level element
            key = self._apply(el)
            if key:
                self._changed.append(key)

    def _apply(self, el: Element) -> tuple[str, str] | None:
        tag, a = el.tag, el.attrib
        dev, name = a.get("device", ""), a.get("name", "")
        if tag == "message":
            self.messages.append(Message(dev, a.get("message", ""), a.get("timestamp", "")))
            return None
        if tag == "delProperty":
            if name:
                self.props.pop((dev, name), None)
            else:
                for k in [k for k in self.props if k[0] == dev]:
                    del self.props[k]
            return (dev, name or "*")
        m = re.fullmatch(r"(def|set)(Switch|Number|Text|Light|BLOB)Vector", tag)
        if not m:
            return None
        verb, kind = m.groups()
        key = (dev, name)
        prop = self.props.get(key)
        if verb == "def" or prop is None:
            prop = Property(dev, name, kind, a.get("state", "Idle"), a.get("perm", "ro"), a.get("rule", ""),
                            a.get("label", name), a.get("group", ""))
            self.props[key] = prop
        else:
            prop.state = a.get("state", prop.state)
        for child in el:
            ename = child.attrib.get("name", "")
            if not ename:
                continue
            if kind != "BLOB":
                prop.values[ename] = _value(kind, child.text)
            if verb == "def":
                prop.labels[ename] = child.attrib.get("label", ename)
        if a.get("message"):
            self.messages.append(Message(dev, a["message"], a.get("timestamp", "")))
        return key

    def devices(self) -> set[str]:
        return {d for d, _ in self.props}


def full_vector(prop: Property, values: Mapping[str, object]) -> dict[str, object]:
    """Every element of ``prop``, in its defined order, with ``values`` applied.

    Some drivers index the incoming values by element position (INDI's PowerInterface does:
    ``USBPortSP[i] != states[i]``), so a partial vector such as just USB_PORT_2 would be applied
    to USB_PORT_1. Standard clients always send the whole vector; so do we. For one-of-many
    switches, turning one element On turns the others Off.
    """
    unknown = set(values) - set(prop.values)
    if prop.values and unknown:
        raise DeviceError(f"{prop.device}.{prop.name} has no element(s) {sorted(unknown)}")
    if not prop.values or prop.kind == "Text" and set(values) == set(prop.values):
        return dict(values)
    out = {k: values.get(k, v) for k, v in prop.values.items()}
    if prop.kind == "Switch" and prop.rule in ("OneOfMany", "AtMostOne") and any(values.values()):
        out = {k: bool(values.get(k, False)) for k in prop.values}
    return out


def new_vector_xml(kind: str, device: str, name: str, values: Mapping[str, object]) -> str:
    """Build a client ``new*Vector`` command."""
    if kind not in {"Switch", "Number", "Text"}:
        raise ValueError(f"cannot set a {kind} property")
    parts = []
    for k, v in values.items():
        if kind == "Switch":
            body = "On" if v else "Off"
        elif kind == "Number":
            body = repr(float(v))  # type: ignore[arg-type]
        else:
            body = escape(str(v))
        parts.append(f"<one{kind} name={quoteattr(k)}>{body}</one{kind}>")
    return f"<new{kind}Vector device={quoteattr(device)} name={quoteattr(name)}>{''.join(parts)}</new{kind}Vector>"


class IndiClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 7624, timeout: float = 5.0) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.stream = IndiStream()
        self._sock: socket.socket | None = None
        self.on_message: Callable[[Message], None] | None = None  # device log lines, as they arrive

    # ----------------------------------------------------------- connection
    def connect(self) -> IndiClient:
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        except OSError as exc:
            raise IndiConnectionError(f"indiserver not reachable at {self.host}:{self.port} ({exc}); "
                                      "is acave-indi.service running?") from exc
        self._send('<getProperties version="1.7"/>')
        return self

    def close(self) -> None:
        if self._sock:
            self._sock.close()
            self._sock = None

    def __enter__(self) -> IndiClient:  # noqa: PYI034 - connect() returns self
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _send(self, xml: str) -> None:
        if self._sock is None:
            raise IndiConnectionError("not connected")
        log.debug("indi >> %s", xml)
        try:
            self._sock.sendall(xml.encode())
        except OSError as exc:
            raise IndiConnectionError(f"lost connection to indiserver: {exc}") from exc

    def pump(self, seconds: float = 0.2) -> list[tuple[str, str]]:
        """Read whatever arrives within ``seconds`` and apply it to the cache."""
        if self._sock is None:
            raise IndiConnectionError("not connected")
        self._sock.settimeout(max(seconds, 0.01))
        changed: list[tuple[str, str]] = []
        try:
            while True:
                chunk = self._sock.recv(65536)
                if not chunk:
                    raise IndiConnectionError("indiserver closed the connection")
                changed += self.stream.feed(chunk)
                self._sock.settimeout(0.01)
        except TimeoutError:
            pass
        except OSError as exc:
            raise IndiConnectionError(f"lost connection to indiserver: {exc}") from exc
        for m in self.stream.messages:
            log.debug("indi message [%s] %s", m.device, m.text)
            if self.on_message:
                self.on_message(m)
        self.stream.messages.clear()
        return changed

    # ------------------------------------------------------------- queries
    def get(self, device: str, name: str) -> Property | None:
        return self.stream.props.get((device, name))

    def devices(self) -> set[str]:
        return self.stream.devices()

    def wait_for(self, predicate: Callable[[], bool], timeout: float, what: str) -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise DeviceTimeout(f"timed out after {timeout:.0f}s waiting for {what}")
            self.pump(0.25)

    def wait_property(self, device: str, name: str, timeout: float = 10.0) -> Property:
        self.wait_for(lambda: self.get(device, name) is not None, timeout, f"{device}.{name}")
        prop = self.get(device, name)
        assert prop is not None
        return prop

    def find_device(self, prefixes: Iterable[str], timeout: float = 10.0) -> str:
        """First device whose name starts with any prefix (driver device names include the model)."""
        prefixes = tuple(prefixes)
        found: list[str] = []

        def match() -> bool:
            found[:] = sorted(d for d in self.devices() if d.startswith(prefixes))
            return bool(found)

        self.wait_for(match, timeout, f"a device named {' or '.join(prefixes)}*")
        return found[0]

    # ------------------------------------------------------------- setters
    def send(self, device: str, name: str, values: Mapping[str, object]) -> Property:
        """Send new values (whole vector) without waiting for the device to finish."""
        prop = self.get(device, name)
        if prop is None:
            raise DeviceError(f"{device}.{name} is not defined")
        if prop.perm == "ro":
            raise DeviceError(f"{device}.{name} is read-only")
        self._send(new_vector_xml(prop.kind, device, name, full_vector(prop, values)))
        prop.state = "Busy"
        return prop

    def set(self, device: str, name: str, values: Mapping[str, object], timeout: float = 15.0,
            expect: Callable[[Property], bool] | None = None) -> Property:
        """Send new values and wait until the device reports Ok (or Idle with the values applied)."""
        prop = self.wait_property(device, name, timeout)
        if prop.perm == "ro":
            raise DeviceError(f"{device}.{name} is read-only")
        self._send(new_vector_xml(prop.kind, device, name, full_vector(prop, values)))
        prop.state = "Busy"  # until the server answers

        def done() -> bool:
            p = self.get(device, name)
            if p is None:
                return False
            if p.state == "Alert":
                raise DeviceError(f"{device}.{name} reported Alert")
            if p.state == "Busy":
                return False
            return expect(p) if expect else all(_same(p.values.get(k), v) for k, v in values.items())

        self.wait_for(done, timeout, f"{device}.{name} to accept {values}")
        result = self.get(device, name)
        assert result is not None
        return result


def _same(have: object, want: object) -> bool:
    if isinstance(want, bool) or isinstance(have, bool):
        return bool(have) == bool(want)
    if isinstance(want, (int, float)) and isinstance(have, float):
        return abs(have - float(want)) < 1e-6 + 1e-3 * abs(float(want))
    return str(have) == str(want)
