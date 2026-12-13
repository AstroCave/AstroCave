"""GPS position (and time) from gpsd, when a GPS receiver is attached.

gpsd (Debian package) owns the receiver; AstroCave only reads its JSON stream on localhost:2947
(``?WATCH``) and keeps the latest fix. Without gpsd or a receiver nothing breaks: the status says so.
The sky map can show the sky from the GPS position, and the Mount panel can copy it to the mount's
site (a setting, after confirming; never motion).
"""

from __future__ import annotations

import json
import logging
import shutil
import socket
import subprocess
import threading
import time

GNSS = {0: "GPS", 1: "SBAS", 2: "Galileo", 3: "BeiDou", 4: "IMES", 5: "QZSS", 6: "GLONASS", 7: "NavIC"}
DOPS = ("hdop", "vdop", "pdop", "tdop", "gdop", "xdop", "ydop")

log = logging.getLogger(__name__)


class GpsService:
    def __init__(self, host: str = "127.0.0.1", port: int = 2947, connect=None) -> None:
        self.host, self.port = host, port
        self.connect = connect or (lambda: socket.create_connection((self.host, self.port), timeout=5))
        self.fix: dict = {}  # lat, lon, alt_m, mode (2 = 2D, 3 = 3D), utc, at (monotonic)
        self.devices: list[str] = []
        self.sats: dict = {}  # {"seen": n, "used": n, "at": monotonic} from gpsd's SKY reports
        self.sky: list[dict] = []  # each satellite: system, PRN, elevation, azimuth, signal (dB-Hz), used
        self.dops: dict = {}  # dilution of precision (hdop, vdop, pdop, ...): how good the geometry is
        self.receiver: dict = {}  # driver, model/firmware, baud (gpsd's DEVICE report)
        self.first_fix_utc = ""
        self._chrony: tuple[float, dict | None] = (0.0, None)
        self.error = "not started"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> GpsService:
        self._thread = threading.Thread(target=self._loop, name="gps", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                with self.connect() as s:
                    s.settimeout(10)
                    s.sendall(b'?WATCH={"enable":true,"json":true}\n')
                    self.error = ""
                    buf = b""
                    while not self._stop.is_set():
                        try:
                            chunk = s.recv(4096)
                        except socket.timeout:
                            continue
                        if not chunk:
                            raise OSError("gpsd closed the connection")
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            self.handle(line)
            except OSError as exc:
                self.error = f"gpsd not reachable ({exc}): no GPS"
            self._stop.wait(30)

    def handle(self, line: bytes | str) -> None:
        try:
            m = json.loads(line)
        except ValueError:
            return
        cls = m.get("class")
        if cls == "DEVICES":
            self.devices = [d.get("path", "") for d in m.get("devices", [])]
            for d in m.get("devices", []):
                self._device(d)
        elif cls == "DEVICE":
            self._device(m)
        elif cls == "SKY":
            dops = {k: round(float(m[k]), 2) for k in DOPS if isinstance(m.get(k), (int, float))}
            if dops:
                self.dops = dops
            sats = m.get("satellites")
            if isinstance(sats, list):
                seen, used = len(sats), sum(1 for s in sats if s.get("used"))
                self.sky = [{"system": GNSS.get(s.get("gnssid"), "GPS" if s.get("PRN", 0) <= 32 else "other"),
                             "prn": s.get("PRN"), "el": s.get("el"), "az": s.get("az"), "snr": s.get("ss"),
                             "used": bool(s.get("used")), "health": s.get("health")}
                            for s in sats if isinstance(s, dict)]
            elif "nSat" in m:   # newer gpsd may send counts without the list
                seen, used = int(m["nSat"]), int(m.get("uSat", 0))
            else:
                return
            self.sats = {"seen": seen, "used": used, "at": time.monotonic()}
        elif cls == "TPV" and m.get("mode", 0) >= 2 and "lat" in m and "lon" in m:
            self.fix = {"lat": float(m["lat"]), "lon": float(m["lon"]), "alt_m": m.get("altMSL", m.get("alt")),
                        "height_m": m.get("altHAE"),  # above the WGS84 ellipsoid (what geometry needs)
                        "mode": int(m["mode"]), "utc": m.get("time", ""), "at": time.monotonic(),
                        # gpsd's error estimates (95%, m / s), speed (m/s), geoid separation (m), leap seconds
                        **{k: m[k] for k in ("eph", "epv", "ept", "epx", "epy", "speed", "climb", "geoidSep",
                                              "leapseconds", "status") if isinstance(m.get(k), (int, float))}}
            if not self.first_fix_utc:
                self.first_fix_utc = m.get("time", "")

    def _device(self, d: dict) -> None:
        if d.get("path") and (not self.receiver or self.receiver.get("path") == d.get("path")):
            self.receiver = {**self.receiver, **{k: d[k] for k in ("path", "driver", "subtype", "subtype1", "bps",
                                                                   "cycle", "activated") if k in d}}

    def position(self, max_age_s: float = 600.0) -> tuple[float, float] | None:
        """(lat, lon east-positive) of a recent 2D/3D fix, or None."""
        f = self.fix
        if not f or time.monotonic() - f["at"] > max_age_s:
            return None
        return f["lat"], f["lon"]

    def height_m(self) -> float | None:
        """Height above the WGS84 ellipsoid from a recent 3D fix, else None."""
        f = self.fix
        if self.position() is None or f.get("mode") != 3:
            return None
        h = f.get("height_m")
        return float(h) if isinstance(h, (int, float)) else None

    def status(self, detail: bool = False) -> dict:
        """The fix, satellite counts and precision; ``detail`` adds every satellite, the receiver and the
        Pi clock's time sync (chrony)."""
        f = dict(self.fix)
        age = round(time.monotonic() - f.pop("at"), 1) if f else None
        sats = None
        fresh = self.sats and time.monotonic() - self.sats["at"] < 60
        if fresh:
            sats = {"seen": self.sats["seen"], "used": self.sats["used"]}
        out = {"fix": f or None, "age_s": age, "devices": self.devices, "error": self.error,
               "has_fix": self.position() is not None, "satellites": sats, "dops": self.dops if fresh else {},
               "first_fix_utc": self.first_fix_utc}
        if detail:
            out["sky"] = self.sky if fresh else []
            out["receiver"] = dict(self.receiver)
            out["time_sync"] = self.chrony()
        return out

    def chrony(self) -> dict | None:
        """The Pi clock's time sync from chrony (read-only ``chronyc``, cached 30 s): the source in use,
        its offset, and every source (the GPS among them when chrony uses it)."""
        at, cached = self._chrony
        if at and time.monotonic() - at < 30:
            return cached
        out = None
        exe = shutil.which("chronyc")
        if exe:
            try:
                run = lambda what: subprocess.run([exe, "-n", "-c", what], capture_output=True, text=True,  # noqa: E731
                                                  timeout=3).stdout.strip()
                t = run("tracking").split(",")
                if len(t) >= 14:
                    out = {"reference": t[1], "stratum": _int(t[2]), "offset_ms": _ms(t[4]), "rms_ms": _ms(t[6]),
                           "leap": t[13], "sources": []}
                    for line in run("sources").splitlines():
                        c = line.split(",")
                        if len(c) >= 10:
                            out["sources"].append({"mode": c[0], "state": c[1], "name": c[2], "stratum": _int(c[3]),
                                                   "reach": c[5], "offset_ms": _ms(c[7]), "error_ms": _ms(c[9])})
            except (OSError, subprocess.SubprocessError):
                out = None
        self._chrony = (time.monotonic(), out)
        return out


def _ms(v: str) -> float | None:
    try:
        return round(float(v) * 1000.0, 3)
    except ValueError:
        return None


def _int(v: str) -> int | None:
    try:
        return int(v)
    except ValueError:
        return None
