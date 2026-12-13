"""PHD2 event-server client (newline-delimited JSON-RPC 2.0 over TCP, port 4400 + instance - 1).

PHD2 interleaves asynchronous event notifications ({"Event": ...}) with RPC responses ({"id": ...}).
Every line read is kept: responses resolve calls, events go to ``events`` for waits and statistics.
"""

from __future__ import annotations

import json
import logging
import math
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .errors import Phd2Error, Timeout

log = logging.getLogger(__name__)


@dataclass
class GuideStats:
    steps: int = 0
    ra: list[float] = field(default_factory=list)    # RADistanceRaw, pixels
    dec: list[float] = field(default_factory=list)   # DECDistanceRaw, pixels

    def add(self, ev: dict) -> None:
        self.steps += 1
        self.ra.append(float(ev.get("RADistanceRaw", 0.0)))
        self.dec.append(float(ev.get("DECDistanceRaw", 0.0)))

    @staticmethod
    def _rms(v: list[float]) -> float:
        return math.sqrt(sum(x * x for x in v) / len(v)) if v else float("nan")

    def summary(self, arcsec_per_px: float | None = None) -> dict:
        out = {"steps": self.steps, "rms_ra_px": round(self._rms(self.ra), 3),
               "rms_dec_px": round(self._rms(self.dec), 3)}
        tot = math.hypot(self._rms(self.ra), self._rms(self.dec)) if self.steps else float("nan")
        out["rms_total_px"] = round(tot, 3)
        if arcsec_per_px:
            out["rms_total_arcsec"] = round(tot * arcsec_per_px, 2)
        return out


class Phd2Client:
    def __init__(self, host: str = "127.0.0.1", port: int = 4400, timeout: float = 10.0) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.events: list[dict] = []
        self.version: str | None = None
        self._sock: socket.socket | None = None
        self._buf = b""
        self._next_id = 1
        self._responses: dict[int, dict] = {}

    # ---------------------------------------------------------------- socket
    def connect(self) -> Phd2Client:
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        except OSError as exc:
            raise Phd2Error(f"PHD2 not reachable at {self.host}:{self.port} ({exc}); "
                            "is acave-phd2.service running?") from exc
        return self

    def close(self) -> None:
        if self._sock:
            self._sock.close()
            self._sock = None

    def __enter__(self) -> Phd2Client:  # noqa: PYI034
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _read(self, seconds: float) -> None:
        """Read and dispatch whatever arrives within ``seconds``."""
        if self._sock is None:
            raise Phd2Error("not connected")
        deadline = time.monotonic() + seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return
            self._sock.settimeout(left)
            try:
                chunk = self._sock.recv(65536)
            except TimeoutError:
                return
            except OSError as exc:
                raise Phd2Error(f"lost connection to PHD2: {exc}") from exc
            if not chunk:
                raise Phd2Error("PHD2 closed the connection")
            self._buf += chunk
            while b"\n" in self._buf:
                line, self._buf = self._buf.split(b"\n", 1)
                if line.strip():
                    self._dispatch(json.loads(line))
            # keep reading only while data keeps flowing; return promptly once quiet
            deadline = min(deadline, time.monotonic() + 0.05)

    def _dispatch(self, msg: dict) -> None:
        if "Event" in msg:
            if msg["Event"] == "Version":
                self.version = msg.get("PHDVersion")
            log.debug("phd2 event %s", msg)
            self.events.append(msg)
        elif "id" in msg:
            self._responses[int(msg["id"])] = msg

    # ------------------------------------------------------------------- rpc
    def call(self, method: str, params: object = None, timeout: float | None = None) -> object:
        if self._sock is None:
            raise Phd2Error("not connected")
        rid = self._next_id
        self._next_id += 1
        req: dict = {"method": method, "id": rid}
        if params is not None:
            req["params"] = params
        log.debug("phd2 >> %s", req)
        self._sock.sendall((json.dumps(req) + "\r\n").encode())
        deadline = time.monotonic() + (timeout or self.timeout)
        while rid not in self._responses:
            if time.monotonic() > deadline:
                raise Timeout(f"PHD2 did not answer {method}")
            self._read(0.2)
        resp = self._responses.pop(rid)
        if "error" in resp:
            err = resp["error"]
            raise Phd2Error(f"PHD2 {method}: {err.get('message', err)}")
        return resp.get("result")

    # ---------------------------------------------------------------- events
    def wait_event(self, names: set[str], timeout: float, what: str,
                   on_event: Callable[[dict], None] | None = None, since: int | None = None) -> dict:
        """Wait for an event whose name is in ``names``, looking at events from index ``since`` on.

        Pass ``since=len(client.events)`` taken *before* the request that triggers the event: PHD2 can
        send the event in the same packet as the RPC response, i.e. before call() returns.
        """
        start = len(self.events) if since is None else since
        deadline = time.monotonic() + timeout
        while True:
            for ev in self.events[start:]:
                start += 1
                if on_event:
                    on_event(ev)
                if ev.get("Event") in names:
                    return ev
                if ev.get("Event") == "Alert" and ev.get("Type") == "error":
                    log.warning("PHD2 alert: %s", ev.get("Msg"))
            if time.monotonic() > deadline:
                raise Timeout(f"timed out after {timeout:.0f}s waiting for {what}")
            self._read(0.5)

    def collect(self, seconds: float, on_event: Callable[[dict], None]) -> None:
        start = len(self.events)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._read(min(0.5, max(0.0, deadline - time.monotonic())))
            for ev in self.events[start:]:
                on_event(ev)
            start = len(self.events)

    # ------------------------------------------------------------ operations
    def state(self) -> str:
        return str(self.call("get_app_state"))

    def profiles(self) -> list[dict]:
        res = self.call("get_profiles")
        return res if isinstance(res, list) else []

    def select_profile(self, name_or_id: str | int) -> dict:
        for p in self.profiles():
            if p.get("id") == name_or_id or p.get("name") == name_or_id or str(p.get("id")) == str(name_or_id):
                if self.call("get_connected"):
                    self.stop()
                    self.set_connected(False)
                self.call("set_profile", [p["id"]])
                return p
        raise Phd2Error(f"no PHD2 profile {name_or_id!r} (have: {[p.get('name') for p in self.profiles()]})")

    def set_connected(self, on: bool) -> None:
        self.call("set_connected", [on], timeout=max(self.timeout, 60.0))

    def guide(self, settle_px: float, settle_s: int, settle_timeout_s: int, recalibrate: bool = False,
              wait: float | None = None, stats: GuideStats | None = None, check: bool = True) -> dict:
        """Start guiding (PHD2 loops, auto-selects a star and calibrates as needed) and wait for settling.

        With ``check=False`` a settle failure (PHD2 is still guiding, just not within tolerance in time)
        returns the SettleDone event instead of raising.
        """
        mark = len(self.events)
        self.call("guide", {"settle": {"pixels": settle_px, "time": settle_s, "timeout": settle_timeout_s},
                            "recalibrate": recalibrate})

        def on_event(ev: dict) -> None:
            if stats is not None and ev.get("Event") == "GuideStep":
                stats.add(ev)
        ev = self.wait_event({"SettleDone"}, wait or settle_timeout_s + 600, "PHD2 to calibrate and settle",
                             on_event, since=mark)
        if check and int(ev.get("Status", 1)) != 0:
            raise Phd2Error(f"guiding did not settle: {ev.get('Error', 'unknown error')}")
        return ev

    def dither(self, amount_px: float, settle_px: float, settle_s: int, settle_timeout_s: int,
               ra_only: bool = False) -> dict:
        mark = len(self.events)
        self.call("dither", {"amount": amount_px, "raOnly": ra_only,
                             "settle": {"pixels": settle_px, "time": settle_s, "timeout": settle_timeout_s}})
        ev = self.wait_event({"SettleDone"}, settle_timeout_s + 30, "PHD2 to settle after dither", since=mark)
        if int(ev.get("Status", 1)) != 0:
            raise Phd2Error(f"dither did not settle: {ev.get('Error', 'unknown error')}")
        return ev

    def stop(self, timeout: float = 30.0) -> None:
        """Stop looping/guiding and wait until PHD2 is idle.

        stop_capture returns at once, but the exposure in progress still finishes; until then PHD2
        refuses set_connected(false) ("cannot disconnect equipment while capture active").
        """
        self.call("stop_capture")
        deadline = time.monotonic() + timeout
        while (st := self.state()) not in ("Stopped", "Paused"):
            if time.monotonic() > deadline:
                raise Timeout(f"PHD2 still {st} {timeout:.0f}s after stop_capture")
            time.sleep(0.25)
