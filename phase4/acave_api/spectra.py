"""Spectra on the rig: grating frames found, stacked, reported and calibrated from the page.

The engine is spectro.py (ported from an earlier spectroscopy app). Here:

* ``scan``       the light frames under Autorun/Light shot through a grating (the FILTER header names one: "SA200",
                 "SA2", "Star Analyser", "grating"), each target's frames grouped by their settings;
* ``start``      one group stacked in the background with nothing typed in (spectro.auto_settings on its first
                 frame), a saved calibration applied if one is chosen; the result is a report in Reports/Spectra
                 (an HTML page the Science panel lists) with its data beside it (Reports/Spectra/data/<id>/);
* ``calibrate``  a wavelength calibration from a result and the lines the observer assigns (a known reference
                 star's Balmer lines), kept in the state folder and offered for later stacks;
* ``apply``      a saved calibration applied to an earlier result: a new result, the old one left as it was.

Nothing here names an element as found: the report shows the spectrum, its checks and its limitations.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import fits, spectro
from .files import write_atomic

log = logging.getLogger(__name__)

GRATING = re.compile(r"\bSA ?\d{2,3}\b|\bSA2\b|star ?analy[sz]er|grating", re.IGNORECASE)
# Balmer lines (air, nm), as the Menkalinan reference spectrum uses; the observer places each on the spectrum
BALMER = [("H alpha", 656.28), ("H beta", 486.13), ("H gamma", 434.05), ("H delta", 410.17), ("H epsilon", 397.01)]


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-") or "star"


@dataclass
class SpectraJob:
    state: str = "idle"   # idle | working | done | failed
    target: str = ""
    step: str = ""
    error: str = ""
    result: str = ""
    started_utc: str = ""
    log: list = field(default_factory=list)


class SpectraService:
    def __init__(self, data_dir: Path, state_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.out = self.data_dir / "Reports" / "Spectra"
        self.cal_dir = Path(state_dir) / "spectra" / "calibrations"
        self.job = SpectraJob()
        self._lock = threading.Lock()
        self._pending: list[tuple] = []   # stacks asked for while one was running (a plan's targets, one by one)
        # told of each finished or failed spectrum report (the phone alert with a link):
        # on_report(day, relative report path or None, summary, error)
        self.on_report = None

    # ---------------------------------------------------------------------------------------------- finding
    def scan(self, all_filters: bool = False) -> list[dict]:
        """Targets with grating frames: [{target, folder, groups: [{id, frames, settings}]}], newest first."""
        light = self.data_dir / "Autorun" / "Light"
        out = []
        if not light.is_dir():
            return out
        folders = set()   # os.walk follows links (a target folder linked onto the stick is still found)
        for root, _dirs, names in os.walk(light, followlinks=True):
            if any(n.lower().endswith((".fit", ".fits")) for n in names):
                folders.add(Path(root))
        for folder in sorted(folders, key=lambda p: p.stat().st_mtime, reverse=True):
            files = sorted(str(f) for f in folder.glob("*.fit*") if f.is_file())
            gs = []
            for g in spectro.groups(files):
                if not all_filters and not GRATING.search(str(g["settings"].get("FILTER") or "")):
                    continue
                gs.append({"id": self._group_id(folder, g["settings"]), "frames": len(g["files"]),
                           "settings": {k: g["settings"].get(k) for k in ("OBJECT", "FILTER", "EXPTIME", "GAIN",
                                                                          "INSTRUME", "FOCUSPOS")},
                           "first": Path(g["files"][0]).name, "last": Path(g["files"][-1]).name})
            if gs:
                out.append({"target": folder.name, "folder": str(folder.relative_to(self.data_dir)), "groups": gs})
        return out

    def _group_id(self, folder: Path, settings: dict) -> str:
        key = str(folder.relative_to(self.data_dir)) + json.dumps(settings, sort_keys=True, default=str)
        return hashlib.sha256(key.encode()).hexdigest()[:12]

    def _group_files(self, folder: str, gid: str) -> tuple[Path, list[str], dict]:
        # checked as given, not resolved: the rigs' data folders are links onto the USB stick (storage.py)
        rel = Path(folder or ".")
        if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[:2] != ("Autorun", "Light"):
            raise ValueError("that folder is not in the frames")
        d = self.data_dir / rel
        if not d.is_dir():
            raise ValueError("that folder is not in the frames")
        for g in spectro.groups(sorted(str(f) for f in d.glob("*.fit*") if f.is_file())):
            if self._group_id(self.data_dir / folder, g["settings"]) == gid:
                return d, g["files"], g["settings"]
        raise ValueError("those frames are no longer there (scan again)")

    # ---------------------------------------------------------------------------------------------- stacking
    def status(self) -> dict:
        return {"job": asdict(self.job), "results": self.results(), "calibrations": self.calibrations(),
                "balmer": [{"name": n, "wavelength": w} for n, w in BALMER]}

    def start(self, folder: str, group: str, calibration: str = "", options: dict | None = None) -> dict:
        d, files, settings = self._group_files(folder, group)
        cal = self._calibration(calibration) if calibration else None
        with self._lock:
            if self.job.state == "working":
                raise ValueError(f"a stack is running ({self.job.target})")
            self.job = SpectraJob("working", str(settings.get("OBJECT") or d.name), "starting",
                                  started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        threading.Thread(target=self._run, args=(d, folder, files, settings, cal, dict(options or {})), daemon=True,
                         name="spectra-stack").start()
        return asdict(self.job)

    def after_target(self, target: str, group: str = "") -> dict | None:
        """A plan's spectrum target is done: its newest grating frames stacked with the newest
        calibration, now or after the stack that is running."""
        from .camera import safe_name  # noqa: PLC0415
        name, grp = safe_name(target), safe_name(group)
        for entry in self.scan():
            parts = Path(entry["folder"]).parts
            if parts[-1] != name or (grp and grp not in parts):
                continue
            g = max(entry["groups"], key=lambda g: g["last"])
            cals = sorted(self.calibrations(), key=lambda c: str(c.get("made_utc") or ""))
            cal = cals[-1]["id"] if cals else ""
            try:
                return self.start(entry["folder"], g["id"], cal)
            except ValueError as exc:
                if "a stack is running" not in str(exc):
                    raise
                self._pending.append((entry["folder"], g["id"], cal))
                return None
        raise ValueError(f"no grating frames of {target} found")

    def _next_pending(self) -> None:
        while self._pending:
            folder, gid, cal = self._pending.pop(0)
            try:
                self.start(folder, gid, cal)
                return
            except ValueError as exc:
                log.warning("queued spectrum stack not started: %s", exc)

    def _say(self, s: str) -> None:
        self.job.step = s
        self.job.log.append(s)
        del self.job.log[:-30]

    def _run(self, d: Path, folder: str, files: list[str], settings: dict, cal: dict | None, options: dict) -> None:
        try:
            self._say(f"{len(files)} frames: finding the star and its spectrum in the first")
            a, h, _ = spectro.read(files[0])
            auto = spectro.auto_settings(a, h)
            opts = {k: auto[k] for k in ("min_distance", "max_distance", "slope", "direction")}
            opts.update({k: v for k, v in options.items() if k in opts})
            self._say(f"star at {auto['seed']}, spectrum {'left' if auto['direction'] < 0 else 'right'} of it, "
                      f"{opts['min_distance']}-{opts['max_distance']} px out")
            result, chart = spectro.stack(files, auto["seed"], opts, progress=self._say)
            result["auto"] = auto
            result["frames_from"] = folder
            target = str(settings.get("OBJECT") or d.name)
            day = _night_of(files[0])
            exp = settings.get("EXPTIME")
            rid = f"{day}_{slug(target)}_{_num(exp)}s"
            rid = self._unique(rid)
            result.update(id=rid, target=target, night=day, exptime_s=exp, filter=settings.get("FILTER"),
                          instrument=settings.get("INSTRUME"))
            self._save(rid, result, chart)
            if cal:
                self._say(f"applying the calibration {cal.get('name') or cal['id']}")
                self._apply(rid, cal)
            self.job.result = rid
            self._say(f"done: {result['used_frames']} of {result['input_frames']} frames used")
            self.job.state = "done"
            if self.on_report is not None:
                try:
                    self.on_report(day, f"Reports/Spectra/{rid}.html",
                                   f"{target}: {result['used_frames']} of {result['input_frames']} frames used", "")
                except Exception:  # noqa: BLE001 - an alert never fails the report
                    pass
        except Exception as exc:  # noqa: BLE001 - shown on the page
            log.exception("spectrum stack failed")
            self.job.error, self.job.state = str(exc), "failed"
            if self.on_report is not None:
                try:
                    self.on_report("", None, "", str(exc))
                except Exception:  # noqa: BLE001
                    pass
        finally:
            threading.Thread(target=self._next_pending, daemon=True, name="spectra-next").start()

    def _unique(self, rid: str) -> str:
        base, n = rid, 2
        while (self.out / "data" / rid).exists():
            rid, n = f"{base}-{n}", n + 1
        return rid

    def _save(self, rid: str, result: dict, chart: dict) -> None:
        spectro.save(self.out / "data" / rid, result, chart)
        write_atomic(self.out / f"{rid}.html", report_html(result, chart))

    # ---------------------------------------------------------------------------------------------- results
    def results(self) -> list[dict]:
        out = []
        for ev in sorted((self.out / "data").glob("*/evidence.json"), reverse=True) if (self.out / "data").is_dir() else []:
            try:
                r = json.loads(ev.read_text())
            except (OSError, ValueError):
                continue
            out.append({"id": ev.parent.name, "target": r.get("target", ""), "night": r.get("night", ""),
                        "used": r.get("used_frames"), "of": r.get("input_frames"), "axis": r.get("axis"),
                        "calibration": r.get("calibration_status"),
                        "repeatability": r.get("repeatability_correlation"),
                        "report": f"Reports/Spectra/{ev.parent.name}.html"})
        return out

    def result(self, rid: str) -> dict:
        d = self._result_dir(rid)
        return {"id": rid, "result": json.loads((d / "evidence.json").read_text()),
                "chart": json.loads((d / "chart.json").read_text())}

    def _result_dir(self, rid: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", rid or ""):
            raise ValueError("no such result")
        d = self.out / "data" / rid
        if not (d / "evidence.json").is_file():
            raise ValueError("no such result")
        return d

    # ---------------------------------------------------------------------------------------------- calibration
    def calibrations(self) -> list[dict]:
        out = []
        for f in sorted(self.cal_dir.glob("*.json")) if self.cal_dir.is_dir() else []:
            try:
                c = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            out.append({k: c.get(k) for k in ("id", "name", "model", "scale_nm_per_pixel", "offset_nm", "rms_nm",
                                               "fit_count", "check_count", "made_utc", "reference")})
        return out

    def _calibration(self, cid: str) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", cid or ""):
            raise ValueError("no such calibration")
        f = self.cal_dir / f"{cid}.json"
        if not f.is_file():
            raise ValueError("no such calibration")
        return json.loads(f.read_text())

    def calibrate(self, rid: str, rows: list, model: str = "origin", name: str = "") -> dict:
        """A calibration from the lines assigned on result ``rid`` (distances in sensor pixels from the zero order),
        saved for later stacks. The result must be in pixels (not already calibrated)."""
        src = self.result(rid)
        if src["result"].get("settings", {}).get("scale"):
            raise ValueError("calibrate on an uncalibrated (pixel) result")
        rec = spectro.fit_calibration(rows, model)
        made = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        cid = f"{time.strftime('%Y%m%d-%H%M%S')}_{slug(src['result'].get('target', 'ref'))}"
        rec.update(id=cid, name=(name or f"{src['result'].get('target', '')} {src['result'].get('night', '')}").strip()[:80],
                   made_utc=made, reference={"result": rid, "chart_sha256": spectro.digest(src["chart"]),
                                             "instrument": src["result"].get("instrument"),
                                             "filter": src["result"].get("filter")})
        self.cal_dir.mkdir(parents=True, exist_ok=True)
        write_atomic(self.cal_dir / f"{cid}.json", json.dumps(rec, indent=1, allow_nan=False) + "\n")
        return rec

    def apply(self, rid: str, cid: str) -> dict:
        return self._apply(rid, self._calibration(cid))

    def _apply(self, rid: str, cal: dict) -> dict:
        src = self.result(rid)
        result, chart = spectro.apply_calibration(src, cal)
        new = self._unique(f"{rid}_cal")
        result["id"] = new
        self._save(new, result, chart)
        return {"id": new, "report": f"Reports/Spectra/{new}.html"}


def _num(v) -> str:
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return "x"


def _night_of(path: str) -> str:
    """The night's date from the frame's DATE-OBS (UTC), else its file time."""
    try:
        d = str(fits.header(Path(path)).get("DATE-OBS") or "")[:10]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            return d
    except (OSError, ValueError):
        pass
    return time.strftime("%Y-%m-%d", time.gmtime(Path(path).stat().st_mtime))


# -------------------------------------------------------------------------------------------------- the report
def _svg(chart: dict, w: int = 900, h: int = 340) -> str:
    x = np.asarray(chart["axis"], float)
    series = [("full", "var(--fg)")] + [(k, c) for k, c in (("odd", "#d08a3a"), ("even", "#3a8ad0"))
                                       if chart.get(k) is not None]
    ys = [np.asarray(chart[k], float) for k, _ in series]
    lo, hi = min(float(y.min()) for y in ys), max(float(y.max()) for y in ys)
    hi = hi if hi > lo else lo + 1
    L, R, T, B = 56, 12, 12, 36
    def px(v):
        return L + (v - x[0]) / ((x[-1] - x[0]) or 1) * (w - L - R)
    def py(v):
        return T + (hi - v) / (hi - lo) * (h - T - B)
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="spectrum">',
             f'<rect x="{L}" y="{T}" width="{w - L - R}" height="{h - T - B}" fill="none" stroke="var(--line)"/>']
    for t in np.linspace(x[0], x[-1], 7):
        parts.append(f'<text x="{px(t):.1f}" y="{h - 14}" text-anchor="middle">{t:.0f}</text>')
    parts.append(f'<text x="{(L + w - R) / 2:.0f}" y="{h - 1}" text-anchor="middle">{html.escape(chart.get("label", ""))}</text>')
    for (k, color), y in zip(series, ys):
        width = 1.6 if k == "full" else 0.9
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, y))
        op = "1" if k == "full" else "0.55"
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" opacity="{op}"/>')
    parts.append("</svg>")
    return "".join(parts)


def report_html(result: dict, chart: dict) -> str:
    e = html.escape
    rep = result.get("repeatability_correlation")
    auto = result.get("auto") or {}
    rej = result.get("rejected") or []
    reasons: dict[str, int] = {}
    for r in rej:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    diag = result.get("calibration_diagnostics") or {}
    rows = [("Target", result.get("target", "")), ("Night (UTC)", result.get("night", "")),
            ("Frames used", f"{result.get('used_frames')} of {result.get('input_frames')}"),
            ("Exposure", f"{_num(result.get('exptime_s'))} s"), ("Filter", result.get("filter") or ""),
            ("Camera", result.get("instrument") or ""),
            ("Axis", result.get("axis", "")), ("Calibration", result.get("calibration_status", "")),
            ("Repeatability (odd vs even frames)", f"{rep:.5f}" if isinstance(rep, (int, float)) else "one frame"),
            ("Star (zero order, px)", str(auto.get("seed", ""))),
            ("Spectrum", f"{'left' if auto.get('direction', -1) < 0 else 'right'} of the star, slope "
                         f"{auto.get('slope', '')}, {result['settings'].get('min_distance')}-"
                         f"{result['settings'].get('max_distance')} px out" if auto else "")]
    if diag:
        rows.append(("Calibration fit", f"RMS {diag.get('rms_fit_nm', 0):.2f} nm; {diag.get('extrapolated_samples')} "
                                        f"of {diag.get('total_samples')} samples outside the fit's lines"))
    table = "".join(f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>" for k, v in rows if v != "")
    left = "".join(f"<li>{e(k)}: {n}</li>" for k, n in reasons.items())
    lim = "".join(f"<li>{e(s)}</li>" for s in result.get("limitations", []))
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spectrum {e(result.get('target', ''))} {e(result.get('night', ''))}</title>
<style>:root{{--fg:#1d2430;--bg:#fff;--line:#c9ced6;--sub:#5b6573}}
@media (prefers-color-scheme:dark){{:root{{--fg:#e6e9ee;--bg:#11151b;--line:#3a424d;--sub:#9aa4b1}}}}
body{{font:15px/1.45 system-ui,sans-serif;color:var(--fg);background:var(--bg);margin:0 auto;max-width:960px;padding:16px}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:var(--sub)}} svg text{{fill:var(--sub);font-size:11px}}
table{{border-collapse:collapse;margin:10px 0}} th,td{{text-align:left;padding:3px 10px 3px 0;vertical-align:top}}
th{{color:var(--sub);font-weight:500}} .key span{{display:inline-block;width:18px;height:3px;vertical-align:middle;margin:0 4px 0 10px}}</style>
</head><body><h1>Spectrum: {e(result.get('target', ''))}</h1>
<div class="sub">AstroCave · Star Analyser stack · {e(result.get('id', ''))}</div>
{_svg(chart)}
<div class="sub key"><span style="background:var(--fg)"></span>all frames (median) <span style="background:#d08a3a"></span>odd frames
<span style="background:#3a8ad0"></span>even frames. Signal per second, not flux-calibrated.</div>
<table>{table}</table>
{f'<div><b>Left out</b><ul>{left}</ul></div>' if left else ''}
<div><b>Limitations</b><ul>{lim}<li>No element or molecule is named as found here.</li></ul></div>
<div class="sub">Data: Reports/Spectra/data/{e(result.get('id', ''))}/ (spectrum.csv, evidence.json, chart.json).</div>
</body></html>
"""
