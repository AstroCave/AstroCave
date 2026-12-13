"""Satellite positions worked out in a separate process.

SGP4 over a thousand satellites holds Python's interpreter lock for its whole run: on a Pi 4 a crossing check over
the 1 206 stations + geostationary satellites took ~30 s, and for that long AstroCave answered nothing (pages,
devices, the plan). The satellite crossing check was left off while imaging because of it.

Here the heavy part (propagation, Earth-fixed position, altitude/azimuth, sunlit or not) runs in one worker
process. The element sets go to it once per loaded list (``gen``) and are kept there; each call then sends only
the times and the site. The geometry is plain numpy so the worker loads nothing else of AstroCave.
"""
from __future__ import annotations

import atexit
import logging
import math
import os
import pickle
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
EARTH_A, EARTH_F, EARTH_R = 6378.137, 1 / 298.257223563, 6371.0  # km
SAT_BLOCK = 1000      # satellites propagated together (a block's temporaries are a few MB)
CALL_TIMEOUT_S = 300.0
PYLIB = Path(os.environ.get("ACAVE_PYLIB", "/opt/acave/pylib"))   # official compiled sgp4 wheel, unpacked by setup


def observer_ecef(lat: float, lon: float, h_km: float = 0.0) -> np.ndarray:
    p, lo = math.radians(lat), math.radians(lon)
    e2 = EARTH_F * (2 - EARTH_F)
    n = EARTH_A / math.sqrt(1 - e2 * math.sin(p) ** 2)
    return np.array([(n + h_km) * math.cos(p) * math.cos(lo), (n + h_km) * math.cos(p) * math.sin(lo),
                     (n * (1 - e2) + h_km) * math.sin(p)])


def enu_altaz(d: np.ndarray, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Earth-fixed difference vectors (..., 3) -> (altitude, azimuth) in degrees."""
    p, lo = math.radians(lat), math.radians(lon)
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    e = -math.sin(lo) * dx + math.cos(lo) * dy
    n = -math.sin(p) * math.cos(lo) * dx - math.sin(p) * math.sin(lo) * dy + math.cos(p) * dz
    u = math.cos(p) * math.cos(lo) * dx + math.cos(p) * math.sin(lo) * dy + math.sin(p) * dz
    return np.degrees(np.arctan2(u, np.hypot(e, n))), np.degrees(np.arctan2(e, n)) % 360.0


def altaz_block(arr, jd: np.ndarray, gmst_rad: np.ndarray, sun: np.ndarray, lat: float, lon: float, h_km: float
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(alt, az, sunlit), shaped (satellites, times), of one SatrecArray. ``sun``: (times, 3) unit vectors of the
    Sun in the equator-of-date frame."""
    jd0 = np.floor(jd)
    err, r, _ = arr.sgp4(jd0, jd - jd0)  # r: (N, T, 3) km, TEME
    cg, sg = np.cos(gmst_rad)[None, :], np.sin(gmst_rad)[None, :]
    ecef = np.stack([cg * r[..., 0] + sg * r[..., 1], -sg * r[..., 0] + cg * r[..., 1], r[..., 2]], axis=-1)
    alt, az = enu_altaz(ecef - observer_ecef(lat, lon, h_km), lat, lon)
    s = sun[None, :, :]
    along = (r * s).sum(-1)
    perp = np.linalg.norm(r - along[..., None] * s, axis=-1)
    sunlit = (along > 0) | (perp > EARTH_A)
    bad = err != 0
    return np.where(bad, -90.0, alt), az, sunlit & ~bad


# ---------------------------------------------------------------- in the worker process
_SETS: dict[int, list] = {}      # gen -> Satrec list (the last two lists kept)


class UnknownList(Exception):
    """The worker does not hold this list (new, or the worker was restarted)."""


def _work(gen: int, pairs: list[tuple[str, str]] | None, index: list[int] | None, jd: np.ndarray,
          gmst_rad: np.ndarray, sun: np.ndarray, site: tuple[float, float, float]):
    from sgp4.api import Satrec, SatrecArray  # noqa: PLC0415 - only in the worker
    if gen not in _SETS:
        if pairs is None:
            raise UnknownList(gen)       # the parent sends the element sets again
        sats = []
        for l1, l2 in pairs:
            try:
                sats.append(Satrec.twoline2rv(l1, l2))
            except Exception:  # noqa: BLE001 - the parent kept only sets that parse
                sats.append(None)
        _SETS[gen] = sats
        while len(_SETS) > 2:
            _SETS.pop(next(iter(_SETS)))
    sats = _SETS[gen]
    pick = sats if index is None else [sats[i] for i in index]
    parts = [altaz_block(SatrecArray(pick[i:i + SAT_BLOCK]), jd, gmst_rad, sun, *site)
             for i in range(0, len(pick), SAT_BLOCK)]
    if not parts:
        e = np.zeros((0, len(jd)))
        return e, e, e.astype(bool)
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))


def compiled() -> bool:
    """Will the worker run compiled SGP4 (the unpacked wheel, or a compiled system package)?"""
    if PYLIB.is_dir() and any((PYLIB / "sgp4").glob("vallado_cpp*.so")):
        return True
    try:
        from sgp4.api import accelerated  # noqa: PLC0415
        return bool(accelerated)
    except ImportError:
        return False


# ---------------------------------------------------------------- the pipe
def _send(f, obj) -> None:
    blob = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<Q", len(blob)))
    f.write(blob)
    f.flush()


def _recv(f):
    head = f.read(8)
    if len(head) < 8:
        raise EOFError("satellite worker closed")
    n = struct.unpack("<Q", head)[0]
    blob = f.read(n)
    if len(blob) < n:
        raise EOFError("satellite worker closed")
    return pickle.loads(blob)  # noqa: S301 - our own child process, over its own pipe


def serve(inp=None, out=None) -> int:
    """The worker: read calls from stdin, answer on stdout, until stdin closes."""
    inp, out = inp or sys.stdin.buffer, out or sys.stdout.buffer
    sys.stdout = sys.stderr          # nothing else may write on the answer pipe
    try:
        import sgp4  # noqa: PLC0415
        from sgp4.api import accelerated  # noqa: PLC0415
        print(f"satellite worker: sgp4 {sgp4.__version__}, {'compiled' if accelerated else 'pure Python (slow)'}",
              file=sys.stderr, flush=True)
    except ImportError:
        print("satellite worker: no sgp4", file=sys.stderr, flush=True)
    while True:
        try:
            args = _recv(inp)
        except EOFError:
            return 0
        try:
            _send(out, ("ok", _work(*args)))
        except UnknownList:
            _send(out, ("unknown", None))
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            _send(out, ("error", f"{type(exc).__name__}: {exc}"))


# ---------------------------------------------------------------- in AstroCave
class SatWorker:
    """One worker process (``python3 -m acave_api.satworker``: numpy and sgp4 only, not the rest of AstroCave) for
    every caller (crossing check, sky map, passes, transients); calls queue."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._known: set[int] = set()
        self._lock = threading.Lock()          # one call at a time on the pipe

    def _start(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            here = str(Path(__file__).resolve().parent.parent)
            path = [str(PYLIB)] if PYLIB.is_dir() else []      # the compiled sgp4 first (phase4/setup.sh)
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(path + [here, os.environ.get("PYTHONPATH", "")])}
            self._proc = subprocess.Popen([sys.executable, "-m", "acave_api.satworker"], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, env=env, cwd=here)
            self._known = set()
        return self._proc

    def _reset(self) -> None:
        proc, self._proc, self._known = self._proc, None, set()
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            for f in (proc.stdin, proc.stdout):
                try:
                    f.close()
                except OSError:
                    pass

    def _call(self, proc: subprocess.Popen, args: tuple):
        _send(proc.stdin, args)
        timer = threading.Timer(CALL_TIMEOUT_S, proc.kill)   # a hung worker: end it (the read then fails)
        timer.start()
        try:
            return _recv(proc.stdout)
        finally:
            timer.cancel()

    def altaz(self, gen: int, pairs: list[tuple[str, str]], index: list[int] | None, jd: np.ndarray,
              gmst_rad: np.ndarray, sun: np.ndarray, site: tuple[float, float, float]):
        with self._lock:
            for attempt in range(3):
                try:
                    proc = self._start()
                    send = None if gen in self._known else pairs
                    kind, res = self._call(proc, (gen, send, index, jd, gmst_rad, sun, site))
                except (EOFError, OSError, ValueError) as exc:
                    log.warning("satellite worker: %s; starting a new one", exc)
                    self._reset()
                    if attempt == 2:
                        raise RuntimeError(f"satellite worker failed: {exc}") from None
                    continue
                if kind == "ok":
                    self._known.add(gen)
                    return res
                if kind == "unknown":
                    self._known.discard(gen)
                    continue
                raise RuntimeError(f"satellite worker: {res}")
            raise RuntimeError("satellite worker did not take the list")

    def close(self) -> None:
        with self._lock:
            self._reset()


WORKER = SatWorker()
atexit.register(WORKER.close)


if __name__ == "__main__":
    sys.exit(serve())
