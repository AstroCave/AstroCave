"""The mount's own network link: a lasting way to reach the mounts over the network, beside USB.

ZWO mounts on the local network answer the maker's app discovery (UDP 3333, {"method":"scan_am5"}) with a guid
that stays the mount's identity whatever its IP, and take the same text commands as over USB on plain TCP 4030.
Seen on an AM5 and an AM3, firmware 1.8.8: ":Gps#" answers 0 (not parked) or 2 (parked).

What AstroCave does with it, beside INDI's USB link to the same mount:
  * find: discovery; the mount is known by its guid (never the IP, never the USB port);
  * watch, read-only: every few seconds ":Gps#" (park state) and ":GU#" (status) — the mount's own word, so a park
    or unpark made by the maker's app is seen as it happens;
  * release: the maker's app's own Unpark (":Spu#", then ":Gps#" until 0), used when AstroCave's Unpark through the
    driver leaves the mount parked (this has happened).
Each exchange connects, asks one thing, reads up to '#', and closes: port 4030 is not held, so the maker's app and the
driver keep their way in (whether the mount takes two clients at once is not known). A timeout is a failure, never
an old answer (the maker's app's own read returns "success" on a timeout).
Only the commands in ALLOWED go out: queries and the release. Nothing here can move the mount, and the firmware
update commands (:UP#, :HCUP, :WEBUP) can never be sent. Port 4030 has no password: it stays on the local network.
No host imports.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Callable

DISCOVERY_PORT = 3333
CONTROL_PORT = 4030
SCAN = json.dumps({"id": 1, "method": "scan_am5", "params": "123"}).encode()
MAX_DATAGRAM = 4096
QUERIES = (":GVP#", ":GV#", ":Gps#", ":GU#", ":Gh#", ":GR#", ":GD#", ":GA#", ":GZ#", ":Gm#", ":GAT#")
RELEASE = ":Spu#"
ALLOWED = QUERIES + (RELEASE,)
PARK_STATE = {"0": "not parked", "1": "parking", "2": "parked"}   # firmware 1.8.8 (1 seen mid-park); others as they are


def parse_reply(data: bytes, sender: str) -> dict | None:
    """One discovery answer, checked: a JSON object with result.guid; anything else is ignored."""
    if not data or len(data) > MAX_DATAGRAM:
        return None
    try:
        d = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    r = d.get("result") if isinstance(d, dict) else None
    if not isinstance(r, dict) or d.get("method") != "scan_am5":
        return None
    guid = str(r.get("guid") or "")
    if not (4 <= len(guid) <= 40 and guid.isalnum()):
        return None
    return {"guid": guid, "ip": sender, "said_ip": str(r.get("ip") or "")[:40],
            "device": str(r.get("device") or "")[:16], "model": str(r.get("model") or "")[:16],
            "ssid": str(r.get("ssid") or "")[:32], "fw_rpc": str(d.get("jsonrpc") or "")[:16]}


def discover(timeout: float = 3.0, targets=("255.255.255.255",), port: int = DISCOVERY_PORT) -> list[dict]:
    """Every mount that answers, once each (by guid). The sender's address is trusted over the one it states."""
    found: dict[str, dict] = {}
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.settimeout(0.3)
        s.bind(("", 0))
        end = time.monotonic() + timeout
        next_send = 0.0
        while time.monotonic() < end:
            if time.monotonic() >= next_send:
                for t in targets:
                    try:
                        s.sendto(SCAN, (t, port))
                    except OSError:
                        pass
                next_send = time.monotonic() + 1.0
            try:
                data, addr = s.recvfrom(MAX_DATAGRAM + 1)
            except (socket.timeout, OSError):
                continue
            rec = parse_reply(data, addr[0])
            if rec and rec["guid"] not in found:
                found[rec["guid"]] = rec
    finally:
        s.close()
    return sorted(found.values(), key=lambda r: r["guid"])


def local_networks() -> list[str]:
    """This computer's IPv4 /24 networks as "a.b.c." prefixes (Linux "ip -4 -o addr"; none elsewhere)."""
    import ipaddress  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show", "scope", "global"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    nets = []
    for line in out.splitlines():
        parts = line.split()
        if "inet" not in parts:
            continue
        try:
            iface = ipaddress.ip_interface(parts[parts.index("inet") + 1])
        except ValueError:
            continue
        if iface.ip.is_private and not iface.ip.is_loopback and parts[1] not in ("docker0",) \
                and not parts[1].startswith(("tailscale", "br-", "veth")):
            p3 = ".".join(str(iface.ip).split(".")[:3]) + "."
            if p3 not in nets:
                nets.append(p3)
    return nets


def discover_any(timeout: float = 3.0, known: tuple = (), nets=None, port: int = DISCOVERY_PORT) -> list[dict]:
    """A rig's firewall drops the answers to a broadcast (they are not replies to
    anything it sent), but lets through the answers to a message sent to the mount's own address. So: the known
    addresses first, then a broadcast, and if nothing answered, each address on this computer's /24 networks
    (254 small datagrams, once) — no firewall change needed."""
    found = discover(timeout, targets=tuple(known) + ("255.255.255.255",), port=port) if known else \
        discover(timeout, port=port)
    if found:
        return found
    targets = tuple(f"{n}{i}" for n in (local_networks() if nets is None else nets) for i in range(1, 255))
    return discover(timeout, targets=targets, port=port) if targets else []


def ask(ip: str, cmd: str, timeout: float = 2.0, port: int = CONTROL_PORT) -> str:
    """One command, one answer (up to '#'); connect, send, read, close. Raises on anything but a whole answer."""
    if cmd not in ALLOWED:
        raise ValueError(f"not sent: {cmd!r} is not a query or the release")
    with socket.create_connection((ip, port), timeout=timeout) as s:
        s.settimeout(timeout)
        s.sendall(cmd.encode())
        buf = b""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                chunk = s.recv(256)
            except socket.timeout:
                break
            if not chunk:
                break
            buf += chunk
            if cmd == RELEASE and buf:            # ":Spu#" answers one character, no '#'
                return buf[:1].decode("latin-1")
            if b"#" in buf:
                return buf.split(b"#", 1)[0].decode("latin-1")
            if len(buf) > 256:
                break
        if cmd == RELEASE:
            return ""                              # the app does not wait for it either: the park state is checked
        raise TimeoutError(f"{cmd}: no whole answer in {timeout:g} s (got {buf[:40]!r})")


def parse_sexa(text: str) -> float | None:
    """'19:03:22' (hours) or '+42*12:25' / '-01*54:55' (degrees) -> float."""
    t = str(text or "").strip()
    if not t:
        return None
    sign = -1.0 if t.startswith("-") else 1.0
    t = t.lstrip("+-")
    parts = [p for p in t.replace("*", ":").replace("'", ":").split(":") if p != ""]
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    if not vals:
        return None
    return sign * (vals[0] + (vals[1] if len(vals) > 1 else 0) / 60 + (vals[2] if len(vals) > 2 else 0) / 3600)


def where(ip: str, ask_fn=ask) -> dict:
    """RA (h), Dec (deg) and pier side as the mount says over the network (read-only)."""
    return {"ra_hours": parse_sexa(ask_fn(ip, ":GR#")), "dec_deg": parse_sexa(ask_fn(ip, ":GD#")),
            "pier": ask_fn(ip, ":Gm#").strip()[:1].upper()}


def match(candidates: list[dict], rig_pos: dict, ask_fn=ask) -> tuple[dict | None, list[dict]]:
    """Which network mount is this rig's: the one, and only one, that points where the rig's own driver says
    (RA within 20 s, Dec within 0.05 deg, same pier side). Returns (the match or None, every candidate checked)."""
    checked = []
    ra0, dec0 = rig_pos.get("ra_hours"), rig_pos.get("dec_deg")
    pier0 = str(rig_pos.get("pier_side") or "").replace("PIER_", "")[:1].upper()
    for c in candidates:
        try:
            w = where(c["ip"], ask_fn)
        except (OSError, TimeoutError, ValueError) as exc:
            checked.append({**c, "error": str(exc)[:80], "agrees": False})
            continue
        ok = None not in (ra0, dec0, w["ra_hours"], w["dec_deg"])
        if ok:
            dra = abs((w["ra_hours"] - ra0 + 12) % 24 - 12)
            ok = dra <= 20 / 3600 and abs(w["dec_deg"] - dec0) <= 0.05 and (not pier0 or w["pier"] == pier0)
        checked.append({**c, **w, "agrees": bool(ok)})
    agree = [c for c in checked if c["agrees"]]
    return (agree[0] if len(agree) == 1 else None), checked


class MountLink:
    """One rig's mount on the network: found by guid, watched read-only, released on request."""

    def __init__(self, guid: str = "", ip: str = "", on_change: Callable[[str, dict], None] | None = None,
                 clock=time.time, ask_fn=ask, discover_fn=discover, every_s: float = 10.0) -> None:
        self.guid, self.ip = guid, ip
        self.ask, self.discover_fn, self.clock, self.every_s = ask_fn, discover_fn, clock, every_s
        self.on_change = on_change or (lambda what, st: None)
        self.state: dict = {}
        self.error = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ finding
    def find(self) -> bool:
        """The guid's current address (an IP change follows the mount)."""
        if not self.guid:
            return False
        for r in self.discover_fn():
            if r["guid"] == self.guid:
                if r["ip"] != self.ip:
                    old, self.ip = self.ip, r["ip"]
                    self.on_change("address", {"from": old, "to": self.ip})
                return True
        return False

    # ------------------------------------------------------------------ reading
    def read(self) -> dict:
        """The mount's own park state and status, now. Never raises: an error is kept, the state marked unknown."""
        if not self.ip and not self.find():
            self.error = "the mount does not answer on the network (discovery)"
            return self.snapshot()
        try:
            gps = self.ask(self.ip, ":Gps#")
            gu = self.ask(self.ip, ":GU#")
        except (OSError, TimeoutError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"[:160]
            if self.find():                        # moved to another address?
                try:
                    gps, gu = self.ask(self.ip, ":Gps#"), self.ask(self.ip, ":GU#")
                except (OSError, TimeoutError) as exc2:
                    self.error = f"{type(exc2).__name__}: {exc2}"[:160]
                    with self._lock:
                        self.state = {**self.state, "park": "unknown", "age_s": None}
                    return self.snapshot()
            else:
                with self._lock:
                    self.state = {**self.state, "park": "unknown"}
                return self.snapshot()
        self.error = ""
        new = {"park": PARK_STATE.get(gps, f"answer {gps!r}"), "gps": gps, "gu": gu,
               "gu_state": {"0": "idle", "1": "tracking", "5": "parked"}.get(gu[-1:], gu[-1:]) if gu else "",
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock())), "t": self.clock()}
        with self._lock:
            old = self.state.get("park")
            self.state = new
        if old and old != new["park"] and "unknown" not in (old, new["park"]):
            self.on_change("park", {"from": old, "to": new["park"]})
        return self.snapshot()

    def identify(self) -> dict:
        """Model and firmware (read-only)."""
        out = {}
        for k, cmd in (("model", ":GVP#"), ("firmware", ":GV#")):
            try:
                out[k] = self.ask(self.ip, cmd)
            except (OSError, TimeoutError) as exc:
                out[k] = None
                self.error = str(exc)[:160]
        with self._lock:
            self.state.update(out)
        return out

    def parked(self) -> bool | None:
        p = self.state.get("park")
        if p is None or p == "unknown" or self.stale():
            return None
        return p == "parked"

    def stale(self) -> bool:
        t = self.state.get("t")
        return t is None or self.clock() - t > max(30.0, 3 * self.every_s)

    def snapshot(self) -> dict:
        with self._lock:
            st = dict(self.state)
        t = st.pop("t", None)
        st["age_s"] = None if t is None else round(self.clock() - t, 1)
        return {"guid": self.guid, "ip": self.ip, "error": self.error, **st}

    # ------------------------------------------------------------------ releasing
    def release(self, wait_s: float = 6.0) -> bool:
        """The ZWO app's Unpark (:Spu#), then the park state read until it says not parked."""
        if not self.ip and not self.find():
            return False
        try:
            self.ask(self.ip, RELEASE)
        except (OSError, TimeoutError) as exc:
            self.error = f"release: {exc}"[:160]
            return False
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            st = self.read()
            if st.get("park") == "not parked":
                return True
            time.sleep(0.5)
        return False

    # ------------------------------------------------------------------ the watcher
    def start(self) -> "MountLink":
        if self.guid and (self._thread is None or not self._thread.is_alive()):
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="mountlink", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        self.identify() if self.ip or self.find() else None
        while not self._stop.is_set():
            self.read()
            if not self.state.get("model") and not self.error:   # the first try can come back empty
                self.identify()
            self._stop.wait(self.every_s)


class LinkService:
    """The rig's side: which mount is ours (adopted once by position, or chosen by the user), kept in
    ``<state>/mountlink.json``, watched, and offered to the mount service (park state, release)."""

    def __init__(self, state_dir, rig_pos: Callable[[], dict | None], record: Callable[..., None] | None = None,
                 clock=time.time, ask_fn=ask, discover_fn=None, every_s: float = 10.0) -> None:
        from pathlib import Path  # noqa: PLC0415
        self.file = Path(state_dir) / "mountlink.json"
        self.rig_pos, self.clock = rig_pos, clock
        self.ask_fn, self.every_s = ask_fn, every_s
        self.record = record or (lambda *a, **k: None)
        self.candidates: list[dict] = []
        self.note = ""
        saved = {}
        try:
            saved = json.loads(self.file.read_text())
        except (OSError, ValueError):
            pass
        if discover_fn is None:   # the remembered address first, then broadcast, then the local /24 one by one
            discover_fn = lambda: discover_any(known=tuple(x for x in (self.link.ip,) if x))  # noqa: E731
        self.discover_fn = discover_fn
        self.link = MountLink(saved.get("guid", ""), saved.get("ip", ""), on_change=self._changed, clock=clock,
                              ask_fn=ask_fn, discover_fn=discover_fn, every_s=every_s)
        self.chosen_by = saved.get("chosen_by", "")
        self._thread: threading.Thread | None = None

    def _save(self) -> None:
        try:
            self.file.write_text(json.dumps({"guid": self.link.guid, "ip": self.link.ip, "chosen_by": self.chosen_by,
                                             "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))},
                                            indent=1))
        except OSError:
            pass

    def _changed(self, what: str, info: dict) -> None:
        if what == "address":
            self._save()
            self.record("mount", f"the mount's network address changed {info.get('from') or '?'} -> {info.get('to')}",
                        "AstroCave", **info)
        elif what == "park":
            self.record("mount", f"the mount's own park state: {info.get('from')} -> {info.get('to')} (seen on its "
                        "network link: by AstroCave, the ZWO app or its hand controller)", "the mount", **info)

    # ------------------------------------------------------------------ adopting
    def adopt(self) -> dict:
        """Find the mounts and take the one that points where this rig's driver says (only when exactly one does)."""
        self.candidates = self.discover_fn()
        pos = self.rig_pos() or {}
        if not self.candidates:
            self.note = "no mount answered on the network"
            return self.status()
        if not pos:
            self.note = "this rig's mount position is not known yet: waiting to compare"
            return self.status()
        best, checked = match(self.candidates, pos, self.ask_fn)
        self.candidates = checked
        if best is None:
            n = sum(1 for c in checked if c.get("agrees"))
            self.note = ("several mounts point the same way: choose yours" if n > 1
                         else "no network mount points where this rig's mount does: choose it, or none")
            return self.status()
        self.choose(best["guid"], by="matched by position")
        return self.status()

    def choose(self, guid: str, by: str = "you") -> dict:
        c = next((c for c in self.candidates if c["guid"] == guid), None)
        if c is None:
            raise ValueError("no such mount found on the network: look again first")
        self.link.stop()
        self.link = MountLink(guid, c["ip"], on_change=self._changed, clock=self.clock, ask_fn=self.ask_fn,
                              discover_fn=self.discover_fn, every_s=self.every_s)
        self.chosen_by, self.note = by, ""
        self._save()
        self.record("mount", f"mount network link: {c.get('device') or 'mount'} {guid} at {c['ip']} ({by})", "AstroCave",
                    guid=guid, ip=c["ip"])
        self.link.start()
        return self.status()

    def forget(self) -> dict:
        self.link.stop()
        self.link = MountLink(on_change=self._changed, clock=self.clock, ask_fn=self.ask_fn,
                              discover_fn=self.discover_fn, every_s=self.every_s)
        self.chosen_by = ""
        self._save()
        return self.status()

    # ------------------------------------------------------------------ for the mount service
    def parked(self) -> bool | None:
        return self.link.parked() if self.link.guid else None

    def release(self) -> bool:
        ok = bool(self.link.guid) and self.link.release()
        self.record("mount", "the ZWO app's Unpark sent over the network link: " + ("released" if ok else
                    "still parked"), "AstroCave")
        return ok

    def status(self) -> dict:
        return {"link": self.link.snapshot() if self.link.guid else None, "chosen_by": self.chosen_by,
                "note": self.note, "candidates": self.candidates}

    def start(self) -> "LinkService":
        def first() -> None:
            if self.link.guid:
                self.link.start()
                return
            for _ in range(30):            # the driver's position may take a while after start
                try:
                    self.adopt()
                except Exception as exc:  # noqa: BLE001
                    self.note = f"looking for the mount: {exc}"[:160]
                if self.link.guid or (self.candidates and "choose" in self.note):
                    return
                time.sleep(20)
        self._thread = threading.Thread(target=first, name="mountlink-adopt", daemon=True)
        self._thread.start()
        return self
