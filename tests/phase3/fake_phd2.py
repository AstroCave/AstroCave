"""Simulated PHD2 event server: newline JSON-RPC + events, modelled on PHD2 v2.6.14 event_server.cpp."""

from __future__ import annotations

import json
import socket
import threading
import time


class FakePhd2:
    def __init__(self, settle_ok: bool = True, profiles=None) -> None:
        self.settle_ok = settle_ok
        self.profiles = profiles or [{"id": 1, "name": "AstroCave"}, {"id": 2, "name": "AstroCave Simulator"},
                                     {"id": 3, "name": "AstroCave INDI Simulator"}]
        self.profile = 1
        self.connected = False
        self.calibrated = False
        self.state = "Stopped"
        self.stop_delay = 0.6
        self.star = True  # find_star finds one
        self.stall = False  # "guide" can answer OK, then PHD2 just keeps looping (no events)
        self.requests: list[dict] = []
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(2)
        self.port = self.sock.getsockname()[1]
        self.conns: list[socket.socket] = []
        self._guiding = threading.Event()
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self._guiding.clear()
        self.sock.close()
        for c in self.conns:
            c.close()

    def _send(self, conn: socket.socket, obj: dict) -> None:
        try:
            conn.sendall((json.dumps(obj) + "\r\n").encode())
        except OSError:
            pass

    def _event(self, conn, name: str, **kw) -> None:
        self._send(conn, {"Event": name, "Timestamp": time.time(), "Host": "pi", "Inst": 1, **kw})

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.conns.append(conn)
            self._event(conn, "Version", PHDVersion="2.6.14", PHDSubver="", MsgVersion=1)
            self._event(conn, "AppState", State=self.state)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        buf = b""
        while True:
            try:
                data = conn.recv(65536)
            except OSError:
                return
            if not data:
                return
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip():
                    self._handle(conn, json.loads(line))

    def _result(self, conn, rid, result) -> None:
        self._send(conn, {"jsonrpc": "2.0", "result": result, "id": rid})

    def _error(self, conn, rid, msg) -> None:
        self._send(conn, {"jsonrpc": "2.0", "error": {"code": 1, "message": msg}, "id": rid})

    def _guide_loop(self, conn) -> None:
        if not self.calibrated:
            self.state = "Calibrating"
            self._event(conn, "StartCalibration", Mount="On-camera")
            self._event(conn, "CalibrationComplete", Mount="On-camera")
            self.calibrated = True
        self.state = "Guiding"
        self._event(conn, "StartGuiding")
        frame = 0
        for _ in range(3):
            frame += 1
            self._event(conn, "GuideStep", Frame=frame, RADistanceRaw=0.3, DECDistanceRaw=-0.4)
        if self.settle_ok:
            self._event(conn, "SettleDone", Status=0, TotalFrames=3, DroppedFrames=0)
        else:
            self._event(conn, "SettleDone", Status=1, Error="timed-out waiting for guider to settle",
                        TotalFrames=3, DroppedFrames=0)
        while self._guiding.is_set():
            frame += 1
            self._event(conn, "GuideStep", Frame=frame, RADistanceRaw=0.3, DECDistanceRaw=-0.4)
            time.sleep(0.05)

    def _handle(self, conn, req: dict) -> None:
        self.requests.append(req)
        m, rid, params = req.get("method"), req.get("id"), req.get("params")
        if m == "get_app_state":
            return self._result(conn, rid, self.state)
        if m == "get_profiles":
            return self._result(conn, rid, self.profiles)
        if m == "get_profile":
            return self._result(conn, rid, next(p for p in self.profiles if p["id"] == self.profile))
        if m == "set_profile":
            if self.connected:
                return self._error(conn, rid, "cannot change profile when connected")
            self.profile = params[0]
            return self._result(conn, rid, 0)
        if m == "get_connected":
            return self._result(conn, rid, self.connected)
        if m == "set_connected":
            if not params[0] and self.state != "Stopped":   # PHD2 v2.6.14 event_server.cpp
                return self._error(conn, rid, "cannot disconnect equipment while capture active")
            self.connected = bool(params[0])
            return self._result(conn, rid, 0)
        if m == "get_calibrated":
            return self._result(conn, rid, self.calibrated)
        if m == "find_star":
            if not self.star:
                self._event(conn, "Alert", Msg="No star found", Type="info")
                return self._error(conn, rid, "could not find a star")
            self.state = "Selected"
            self._event(conn, "StarSelected", X=711.8, Y=720.1)
            return self._result(conn, rid, [711.8, 720.1])
        if m == "guide":
            if not self.connected:
                return self._error(conn, rid, "equipment not connected")
            self._result(conn, rid, 0)
            if self.stall:
                self._event(conn, "Alert", Msg="Guide star lost before calibration", Type="warning")
                return None
            self._guiding.set()
            threading.Thread(target=self._guide_loop, args=(conn,), daemon=True).start()
            return None
        if m == "loop":
            self.state = "Looping"
            self._result(conn, rid, 0)
            for i in range(3):
                self._event(conn, "LoopingExposures", Frame=i + 1)
            return None
        if m == "dither":
            self._result(conn, rid, 0)
            self._event(conn, "GuidingDithered", dx=1.0, dy=1.0)
            self._event(conn, "SettleDone", Status=0, TotalFrames=2, DroppedFrames=0)
            return None
        if m == "stop_capture":
            # like PHD2, return at once; the exposure in progress finishes before the state is Stopped
            self._guiding.clear()
            self._result(conn, rid, 0)
            threading.Timer(self.stop_delay, lambda: setattr(self, "state", "Stopped")).start()
            return None
        return self._error(conn, rid, f"method not found: {m}")
