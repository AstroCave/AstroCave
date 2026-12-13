"""PHD2's own guide logs: every guiding session, kept on the Pi, read back for the graph and the analysis.

PHD2 writes ``PHD2_GuideLog_<date>_<time>.txt`` in its home folder (``~/PHD2``): for each guiding run a
header (equipment, pixel scale, exposure, the guide algorithm settings, calibration angles, where the scope
pointed) then one CSV row per guide frame, with INFO lines for settling, dithers and lost stars. The
format is PHD2's documented guide log (the same one PHD Log Viewer reads).

AstroCave keeps the graph's history in memory, so a restart of the service (an update) used to empty the
graph. With these logs the graph is filled again on start, and any earlier session can be shown and
analysed. Rows become the graph's steps: ``[unix s, RA px, Dec px, RA ms (+W -E), Dec ms (+N -S), SNR,
settling 0/1, limited 0/1]``. Times in the log are the Pi's local time.

Each session records its mount ("INDI Mount [ZWO AM5]"); sessions are only ever listed, shown and analysed
with the mount they were guided on (one Pi may be moved between rigs).

Settings changed through PHD2's server while guiding are not written to its log; AstroCave's own graph marks
(``setting``) are saved separately (``guide-marks.jsonl``) and merged in.

PHD2 turns pixels into arcseconds with the guide scope's focal length from its profile. When that was wrong
(for example, a profile saying 120 mm for a 200 mm guide scope), the logged pixel scale is corrected
with the guide focal length set on the page (``true_focal``); the pixels themselves are what PHD2 measured.

Each session's header also has the calibration PHD2 guided with ("Norm rates": how fast a guide pulse moves
the star, in arcsec per second at Dec 0). A guide pulse moves the mount at its guide rate (the AM5 reports
0.5x sidereal = 7.5"/s), so the two must agree: ``calibration_check`` says when they do not (a wrong focal
length, a calibration spoilt by clouds, backlash or a calibration near the pole).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)
NAME = "PHD2_GuideLog_*.txt"
MARKS_FILE = "guide-marks.jsonl"
MARKS_DAYS = 14

_BEGIN = re.compile(r"^Guiding Begins at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
_END = re.compile(r"^Guiding Ends at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
_CAL_BEGIN = re.compile(r"^Calibration Begins at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
_NUM = r"(-?[\d.]+)"
SIDEREAL_ARCSEC_S = 15.041  # the sky's motion; a guide rate of 0.5 moves the mount at half of it


def _epoch(text: str) -> float:
    return time.mktime(datetime.strptime(text, "%Y-%m-%d %H:%M:%S").timetuple())


def _f(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def mount_name(text: str) -> str:
    """The mount's own name from PHD2's description: "INDI Mount [ZWO AM5]" -> "ZWO AM5"."""
    m = re.search(r"\[(.+?)\]", text or "")
    return (m.group(1) if m else text or "").strip()


def same_mount(session: dict, mount: str | None) -> bool:
    """Is this session from ``mount`` (the INDI device name)? Sessions without a mount line never match."""
    return bool(mount) and session.get("mount_name", "").lower() == str(mount).strip().lower()


def _header(line: str, s: dict) -> None:
    """One header line of a guiding session into the session's info and settings."""
    p = s["params"]
    if m := re.search(r"Pixel scale = " + _NUM + r" arc-sec/px", line):
        s["pixel_scale"] = float(m.group(1))
    if m := re.search(r"Focal length = " + _NUM + r" mm", line):
        s["focal_mm"] = float(m.group(1))
    if m := re.match(r"Exposure = (\d+) ms", line):
        s["exposure_ms"] = int(m.group(1))
    if m := re.match(r"Equipment Profile = (.*)", line):
        s["profile"] = m.group(1).strip()
    if m := re.match(r"\s*Camera = ([^,]*)", line):
        s["camera"] = m.group(1).strip()
    if m := re.match(r"Mount = ([^,]*), connected", line):
        s["mount"] = m.group(1).strip()
        s["mount_name"] = mount_name(s["mount"])
        if a := re.search(r"xAngle = " + _NUM + r".*yAngle = " + _NUM, line):
            s["cal_angles"] = [float(a.group(1)), float(a.group(2))]
    if line.startswith("X guide algorithm = "):
        s["ra_algorithm"] = line.split("=", 1)[1].split(",", 1)[0].strip()
        for key, name in (("Hysteresis", "hysteresis"), ("Aggression", "aggression"), ("Minimum move", "minMove")):
            if m := re.search(key + r" = " + _NUM, line):
                p["ra"][name] = float(m.group(1))
    if line.startswith("Y guide algorithm = "):
        s["dec_algorithm"] = line.split("=", 1)[1].split(",", 1)[0].strip()
        if m := re.search(r"Minimum move = " + _NUM, line):
            p["dec"]["minMove"] = float(m.group(1))
        if m := re.search(r"Aggression = " + _NUM + r"%", line):
            p["dec"]["aggression"] = float(m.group(1)) / 100.0
        if m := re.search(r"FastSwitch = (\w+)", line):
            p["dec"]["fastSwitch"] = m.group(1) == "enabled"
    if m := re.search(r"Max RA duration = (\d+), Max DEC duration = (\d+), DEC guide mode = (\w+)", line):
        s["max_ms"] = [int(m.group(1)), int(m.group(2))]
        p["dec_mode"] = m.group(3)
    if m := re.match(r'Norm rates RA = ' + _NUM + r'"/s @ dec 0, Dec = ' + _NUM + r'"/s(?:; ortho.err. = ' + _NUM + ")?", line):
        s["norm_rates"] = {"ra": float(m.group(1)), "dec": float(m.group(2)),
                           "ortho": float(m.group(3)) if m.group(3) else None}
    if m := re.search(r"Cal Dec = " + _NUM, line):
        s["cal_dec"] = float(m.group(1))
    if m := re.match(r"RA = " + _NUM + r" hr, Dec = " + _NUM + r" deg", line):
        s["ra"], s["dec"] = float(m.group(1)), float(m.group(2))
        if h := re.search(r"Hour angle = " + _NUM + r" hr", line):
            s["ha"] = float(h.group(1))   # where the scope pointed when guiding began (polar alignment)
    if m := re.search(r"Pier side = (\w+)", line):
        s["pier"] = m.group(1)
    if m := re.search(r"Alt = " + _NUM + r" deg", line):
        s["alt"] = float(m.group(1))


def parse(text: str, source: str = "") -> list[dict]:
    """Guiding sessions in a PHD2 guide log, oldest first: info, settings, steps and marks."""
    out: list[dict] = []
    s: dict | None = None
    in_header = settling = dropped = False
    calibrated_at: float | None = None
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip("\r")
        if m := _BEGIN.match(line):
            start = _epoch(m.group(1))
            s = {"id": f"{source}:{no}", "start": start, "end": None, "steps": [], "marks": [[start, "start", ""]],
                 "params": {"ra": {}, "dec": {}}, "pixel_scale": None, "exposure_ms": None, "max_ms": [0, 0]}
            if calibrated_at is not None:
                s["marks"].insert(0, [calibrated_at, "calibrated", ""])
                s["calibrated"] = True
                calibrated_at = None
            out.append(s)
            in_header, settling, dropped = True, False, False
            continue
        if m := _CAL_BEGIN.match(line):
            s, in_header = None, False
            calibrated_at = _epoch(m.group(1))
            continue
        if s is None:
            continue
        if m := _END.match(line):
            s["end"] = _epoch(m.group(1))
            s["marks"].append([s["end"], "stopped", ""])
            s = None
            continue
        if line.startswith("Frame,"):
            in_header = False
            continue
        if in_header:
            _header(line, s)
            continue
        if line.startswith("INFO:"):
            t = s["steps"][-1][0] if s["steps"] else s["start"]
            if "Settling started" in line:
                settling = True
            elif "Settling complete" in line:
                settling = False
                s["marks"].append([t, "settled", ""])
            elif "Settling failed" in line:
                settling = False
                s["marks"].append([t, "not settled", ""])
            elif line.startswith("INFO: DITHER"):
                s["marks"].append([t, "dither", line[6:].split(", new lock")[0].strip()])
            continue
        if not line[:1].isdigit():
            continue
        f = line.split(",")
        if len(f) < 18:
            continue
        t = round(s["start"] + _f(f[1]), 1)
        if f[2].strip('"') == "DROP":
            if not dropped:
                why = f[18].strip('"') if len(f) > 18 else ""
                s["marks"].append([t, "star lost", why])
            dropped = True
            continue
        dropped = False
        ra_ms = _f(f[9]) * (-1 if f[10].strip().upper().startswith("E") else 1)
        dec_ms = _f(f[11]) * (-1 if f[12].strip().upper().startswith("S") else 1)
        mx_ra, mx_dec = s["max_ms"]
        limited = (mx_ra and abs(ra_ms) >= mx_ra) or (mx_dec and abs(dec_ms) >= mx_dec)
        s["steps"].append([t, round(_f(f[5]), 3), round(_f(f[6]), 3), round(ra_ms), round(dec_ms),
                           round(_f(f[16]), 1), 1 if settling else 0, 1 if limited else 0])
    return out


def summary(s: dict) -> dict:
    """A session without its steps, with its RMS (settling left out), for a list."""
    rows = [x for x in s["steps"] if not x[6]]
    k = s.get("pixel_scale") or 1.0
    out = {k2: v for k2, v in s.items() if k2 not in ("steps", "marks")}
    out["frames"] = len(s["steps"])
    out["end"] = s["end"] or (s["steps"][-1][0] if s["steps"] else s["start"])
    out["minutes"] = round((out["end"] - s["start"]) / 60, 1)
    out["lost"] = sum(1 for m in s["marks"] if m[1] == "star lost")
    if rows:
        ra = (sum(x[1] ** 2 for x in rows) / len(rows)) ** 0.5 * k
        dec = (sum(x[2] ** 2 for x in rows) / len(rows)) ** 0.5 * k
        out["rms"] = {"ra": round(ra, 2), "dec": round(dec, 2), "total": round((ra * ra + dec * dec) ** 0.5, 2),
                      "unit": "arcsec" if s.get("pixel_scale") else "px"}
    return out


def rescaled(s: dict, focal_mm: float | None) -> dict:
    """``s`` with its arcseconds for the guide scope's real focal length (when PHD2 logged another one)."""
    logged = s.get("focal_mm")
    if not focal_mm or not logged or not s.get("pixel_scale") or abs(logged - focal_mm) / focal_mm < 0.02:
        return s
    k = logged / focal_mm
    out = {**s, "pixel_scale": round(s["pixel_scale"] * k, 3), "logged_pixel_scale": s["pixel_scale"],
           "logged_focal_mm": logged, "focal_mm": focal_mm}
    if s.get("norm_rates"):
        nr = s["norm_rates"]
        out["norm_rates"] = {**nr, "ra": round(nr["ra"] * k, 2), "dec": round(nr["dec"] * k, 2)}
    return out


def calibration_check(norm_rates: dict | None, guide_rate: float | None) -> dict | None:
    """The calibration PHD2 guided with against the mount's guide rate: {expected, ra, dec, ortho, ok, notes}.

    PHD2's rates are arcsec per second at Dec 0; the mount moves at guide_rate x 15.04"/s. More than 30 % off,
    or axes more than 10 degrees from square, means the calibration (or the guide scale) is not right."""
    if not norm_rates or not guide_rate:
        return None
    exp = guide_rate * SIDEREAL_ARCSEC_S
    out = {"expected": round(exp, 2), "ra": norm_rates.get("ra"), "dec": norm_rates.get("dec"),
           "ortho": norm_rates.get("ortho"), "guide_rate": guide_rate, "notes": []}
    for axis in ("ra", "dec"):
        v = out[axis]
        if not v:
            continue
        r = v / exp
        out[f"{axis}_ratio"] = round(r, 2)
        if not 0.7 <= r <= 1.3:
            out["notes"].append(f"{axis.upper()} moves {v:g}\"/s per second of guide pulse; the mount's guide rate "
                                f"({guide_rate:g}x) gives {exp:.1f}\"/s ({r:.1f}x): "
                                + ("check the guide scope focal length, or recalibrate" if 0.4 <= r <= 2.5
                                   else "the calibration is wrong: recalibrate (Dec 0, near the meridian)"))
    if out["ortho"] is not None and abs(out["ortho"]) > 10:
        out["notes"].append(f"the RA and Dec axes came out {abs(out['ortho']):g} degrees from square: recalibrate "
                            "(clouds, a bad star or backlash during calibration)")
    out["ok"] = not out["notes"]
    out["recalibrate"] = any(not 0.4 <= out.get(f"{a}_ratio", 1) <= 2.5 for a in ("ra", "dec")) \
        or (out["ortho"] is not None and abs(out["ortho"]) > 10)
    return out


class GuideLogs:
    """The guide logs in PHD2's folder, parsed once per file version, plus AstroCave's saved graph marks."""

    def __init__(self, folder: Path, state_dir: Path | None = None) -> None:
        self.folder = Path(folder)
        self.marks_file = Path(state_dir) / MARKS_FILE if state_dir else None
        self._cache: dict[str, tuple[tuple[float, int], list[dict]]] = {}
        self.true_focal: Callable[[], float | None] = lambda: None  # the guide scope's focal length (mm) if known

    def _fix(self, s: dict) -> dict:
        try:
            return rescaled(s, self.true_focal())
        except Exception:  # noqa: BLE001 - a settings problem must not hide the logs
            return s

    def _files(self, days: float) -> list[Path]:
        cut = time.time() - days * 86400
        try:
            files = [f for f in self.folder.glob(NAME) if f.stat().st_mtime >= cut]
        except OSError:
            return []
        return sorted(files, key=lambda f: f.stat().st_mtime)

    def _sessions(self, f: Path) -> list[dict]:
        try:
            st = f.stat()
            key = (st.st_mtime, st.st_size)
            hit = self._cache.get(f.name)
            if hit and hit[0] == key:
                return hit[1]
            sessions = parse(f.read_text(errors="replace"), f.stem)
        except OSError as exc:
            log.warning("guide log %s: %s", f.name, exc)
            return []
        self._cache[f.name] = (key, sessions)
        return sessions

    def sessions(self, mount: str | None, days: float = 14, min_frames: int = 10) -> list[dict]:
        """``mount``'s guiding sessions of the last ``days``, newest first (without their steps).

        Guiding depends on the mount (its gears, periodic error, backlash), so another mount's sessions
        (the same Pi used with another rig) are never listed with this one's."""
        out = [summary(self._fix(s)) for f in self._files(days) for s in self._sessions(f)
               if len(s["steps"]) >= min_frames and same_mount(s, mount)]
        return sorted(out, key=lambda s: -s["start"])

    def mounts(self, days: float = 60) -> dict[str, int]:
        """Mounts found in the logs, with their number of sessions."""
        out: dict[str, int] = {}
        for f in self._files(days):
            for s in self._sessions(f):
                if s.get("mount_name"):
                    out[s["mount_name"]] = out.get(s["mount_name"], 0) + 1
        return out

    def session(self, sid: str, mount: str | None = None) -> dict | None:
        stem = sid.rsplit(":", 1)[0]
        f = self.folder / f"{stem}.txt"
        if not f.name.startswith("PHD2_GuideLog_") or "/" in stem or not f.exists():
            return None
        for s in self._sessions(f):
            if s["id"] == sid and (mount is None or same_mount(s, mount)):
                s = self._fix(s)
                end = s["end"] or (s["steps"][-1][0] if s["steps"] else s["start"])
                extra = [m for m in self.saved_marks() if s["start"] <= m[0] <= end + 1 and m[1] == "setting"]
                return {**s, "marks": sorted(s["marks"] + extra, key=lambda m: m[0]), "summary": summary(s)}
        return None

    def recent(self, mount: str | None, hours: float = 16) -> tuple[list[list], list[list]]:
        """Steps and marks of ``mount``'s guiding in the last ``hours`` (to fill the graph after a restart)."""
        cut = time.time() - hours * 3600
        steps: list[list] = []
        marks: list[list] = []
        spans: list[tuple[float, float]] = []
        for f in self._files(hours / 24 + 1):
            for s in self._sessions(f):
                if not same_mount(s, mount):
                    continue
                steps += [x for x in s["steps"] if x[0] >= cut]
                marks += [m for m in s["marks"] if m[0] >= cut]
                spans.append((s["start"], s["end"] or time.time()))
        marks += [m for m in self.saved_marks() if m[0] >= cut and m[1] == "setting"
                  and any(a <= m[0] <= b + 1 for a, b in spans)]
        return sorted(steps, key=lambda x: x[0]), sorted(marks, key=lambda m: m[0])

    # ------------------------------------------------------ AstroCave's own marks
    def save_mark(self, mark: list) -> None:
        if not self.marks_file:
            return
        try:
            self.marks_file.parent.mkdir(parents=True, exist_ok=True)
            with self.marks_file.open("a") as fh:
                fh.write(json.dumps(mark) + "\n")
        except OSError as exc:
            log.warning("guide marks: %s", exc)

    def saved_marks(self) -> list[list]:
        if not self.marks_file or not self.marks_file.exists():
            return []
        cut = time.time() - MARKS_DAYS * 86400
        out: list[list] = []
        try:
            lines = self.marks_file.read_text().splitlines()
        except OSError:
            return []
        for line in lines:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if isinstance(m, list) and len(m) >= 2 and m[0] >= cut:
                out.append(m)
        if len(out) < len(lines) - 200:  # trim old marks now and then
            try:
                self.marks_file.write_text("".join(json.dumps(m) + "\n" for m in out))
            except OSError:
                pass
        return out
