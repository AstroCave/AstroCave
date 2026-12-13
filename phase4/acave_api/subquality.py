"""How well each light frame was guided, written into the frame's FITS header and listed for stacking.

A sub can look fine as a thumbnail and still be soft because the guiding wandered during it. AstroCave knows
what PHD2 measured during every exposure (the guide graph's steps) and what the mount did (its own record),
so each saved light frame gets:

* ``GUIDERMS`` / ``GUIDERA`` / ``GUIDEDEC``: guide RMS during the exposure (arcsec; settling not counted),
  ``GUIDEPK`` the largest error, ``GUIDEN`` the guide frames it is based on;
* ``GUIDELOS`` stars lost and ``GUIDEDTH`` dithers during the exposure;
* ``GUIDEQ``: ``good`` / ``check`` / ``bad`` / ``unguided`` (see ``grade``), with the reason in the log;
* ``PIERSIDE`` and ``OBJCTALT`` from the mount, ``GUIDECAM`` and ``SET-TEMP`` (the cooler's target).

The grade compares the guide RMS with the imaging scale: up to half a main-camera pixel the stars stay
round; up to one pixel they may be slightly soft; beyond that, or with a lost star or the mount slewing or
not tracking during the exposure, the frame is worth checking before stacking. The same values are kept in
``<state_dir>/sub-quality.jsonl`` (60 days) for the list on the page.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)
FILE = "sub-quality.jsonl"
DAYS = 60
GOOD, FAIR = 0.5, 1.0  # guide RMS as a share of the main camera's pixel scale


def grade(rms: float | None, main_scale: float | None, lost: int, untracked: bool, n: int) -> tuple[str, list[str]]:
    """``good`` / ``check`` / ``bad`` / ``unguided`` and why."""
    if untracked:
        return "bad", ["the mount slewed or was not tracking during the exposure"]
    if n < 2 or rms is None:
        return "unguided", ["not guided during this exposure"]
    why: list[str] = []
    q = "good"
    if lost:
        q, why = "bad", [f"guide star lost {lost}x"]
    if main_scale:
        r = rms / main_scale
        if r > FAIR:
            q = "bad"
            why.append(f"guide RMS {rms:.2f}\" is {r:.1f} imaging pixels: stars likely elongated")
        elif r > GOOD and q == "good":
            q = "check"
            why.append(f"guide RMS {rms:.2f}\" is {r:.1f} imaging pixels: stars may be slightly soft")
    return q, why


class SubQuality:
    def __init__(self, state_dir: Path, history: Callable[[], dict], mount_record: Callable[[float, float], dict],
                 main_scale: Callable[[], float | None], extra: Callable[[], dict] | None = None) -> None:
        """``history()``: the guide graph's data ({steps, marks, pixel_scale}); ``mount_record(t0, t1)``: the
        mount track's summary for that time; ``extra()``: more FITS cards (guide camera, cooler target)."""
        self.file = Path(state_dir) / FILE
        self.history, self.mount_record, self.main_scale = history, mount_record, main_scale
        self.extra = extra
        self._trimmed = 0.0

    def measure(self, t0: float, t1: float) -> dict:
        """The guiding between ``t0`` and ``t1`` (unix s)."""
        h = self.history()
        steps = [s for s in h.get("steps", []) if t0 <= s[0] <= t1]
        marks = [m for m in h.get("marks", []) if t0 <= m[0] <= t1]
        scale = h.get("pixel_scale")
        rows = [s for s in steps if not s[6]]
        out: dict = {"t0": round(t0, 1), "t1": round(t1, 1), "n": len(rows), "scale": scale,
                     "lost": sum(1 for m in marks if m[1] == "star lost"),
                     "dithers": sum(1 for m in marks if m[1] == "dither"), "settling": len(steps) - len(rows)}
        if len(rows) >= 2:
            k = scale or 1.0
            ra = math.sqrt(sum(s[1] ** 2 for s in rows) / len(rows)) * k
            dec = math.sqrt(sum(s[2] ** 2 for s in rows) / len(rows)) * k
            peak = max(math.hypot(s[1], s[2]) for s in rows) * k
            out.update(ra=round(ra, 2), dec=round(dec, 2), rms=round(math.hypot(ra, dec), 2), peak=round(peak, 2),
                       unit="arcsec" if scale else "px")
        try:
            rec = self.mount_record(t0, t1)
        except Exception as exc:  # noqa: BLE001 - the grade works without the mount's record
            log.warning("sub quality: mount record: %s", exc)
            rec = {}
        tg = rec.get("tags") or {}
        out["untracked"] = any(a < t1 and b > t0 for a, b in rec.get("untracked", []))
        out["pier"] = "/".join(tg.get("pier", [])) or None
        out["alt"] = round(sum(tg["alt"]) / 2, 1) if tg.get("alt") else None
        main = self.main_scale()
        rms = out.get("rms") if out.get("unit") == "arcsec" else None
        out["quality"], out["why"] = grade(rms, main, out["lost"], out["untracked"], out["n"])
        out["main_scale"] = main
        return out

    def cards(self, t0: float, t1: float) -> tuple[dict[str, tuple[object, str]], dict]:
        """FITS cards for a light frame exposed from ``t0`` to ``t1``, and the measurement."""
        m = self.measure(t0, t1)
        c: dict[str, tuple[object, str]] = {"GUIDEQ": (m["quality"], "AstroCave guiding grade during the exposure"),
                                            "GUIDEN": (m["n"], "guide frames during the exposure")}
        if m.get("rms") is not None:
            u = "arcsec" if m.get("unit") == "arcsec" else "guide px"
            c.update(GUIDERMS=(m["rms"], f"guide RMS total ({u})"), GUIDERA=(m["ra"], f"guide RMS RA ({u})"),
                     GUIDEDEC=(m["dec"], f"guide RMS Dec ({u})"), GUIDEPK=(m["peak"], f"largest guide error ({u})"))
        c["GUIDELOS"] = (m["lost"], "guide star lost during the exposure")
        c["GUIDEDTH"] = (m["dithers"], "dithers during the exposure")
        if m["pier"]:
            c["PIERSIDE"] = (m["pier"].upper(), "side of pier (from the mount)")
        if m["alt"] is not None:
            c["OBJCTALT"] = (m["alt"], "altitude (deg, from the mount)")
        if self.extra:
            try:
                c.update(self.extra())
            except Exception as exc:  # noqa: BLE001
                log.warning("sub quality: %s", exc)
        return c, m

    def saved(self, path: str, target: str, filt: str, seconds: float, m: dict) -> None:
        """Remember a saved frame's measurement for the list."""
        row = {"path": path, "target": target, "filter": filt, "exp_s": seconds, **m}
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with self.file.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError as exc:
            log.warning("sub quality: %s", exc)
        if time.time() - self._trimmed > 86400:
            self._trimmed = time.time()
            self._trim()

    def _rows(self) -> list[dict]:
        out: list[dict] = []
        try:
            lines = self.file.read_text().splitlines()
        except OSError:
            return out
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and "t0" in r:
                out.append(r)
        return out

    def _trim(self) -> None:
        cut = time.time() - DAYS * 86400
        keep = [r for r in self._rows() if r["t0"] >= cut]
        try:
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
            tmp.replace(self.file)
        except OSError as exc:
            log.warning("sub quality: %s", exc)

    def recent(self, hours: float = 24, target: str = "") -> dict:
        """Saved light frames of the last ``hours`` (newest first) and how many of each grade."""
        cut = time.time() - hours * 3600
        rows = [r for r in self._rows() if r["t0"] >= cut and (not target or r.get("target") == target)]
        rows.sort(key=lambda r: -r["t0"])
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["quality"]] = counts.get(r["quality"], 0) + 1
        return {"frames": rows[:500], "counts": counts}
