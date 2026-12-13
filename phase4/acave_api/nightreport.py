"""The night's report: a report when the night is over.

Written when a plan ends (done, stopped or failed) to ``Reports/Nights/Night-<local date>.html`` (listed in Science ›
Reports) with its data beside it (``.json``). It says what ran, frame by frame counts against the plan, how well the
frames were guided, what went wrong and what the plan did about it, and what is left for the next night. A short
summary goes to the phone and to the rig's journal.

No site position, no network addresses: the report may be shared.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from .files import write_atomic


def _t(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")) if text else None
    except ValueError:
        return None


def dark_mismatches(p: dict, masters: list[dict]) -> list[str]:
    """Targets shot at settings no master matches (e.g. gain 0 lights with only gain 100 / offset 50 masters): each target
    whose light frames (exposure, binning, gain, offset as taken) match no master dark. ``masters``: the rig's masters
    ({"kind", "exposure_s", "binning", "gain", "offset", ...})."""
    darks = [m for m in masters if m.get("kind") == "dark"]
    controls = p.get("controls") or []
    out, seen = [], set()
    for ti, t in enumerate((p.get("plan") or {}).get("targets") or []):
        for ri, r in enumerate(t.get("rows") or []):
            if r.get("kind") != "light" or not int(r.get("done") or 0):
                continue
            c = (controls[ti][ri] if ti < len(controls) and ri < len(controls[ti]) else None) or r
            g, o = c.get("gain"), c.get("offset")
            exp, b = float(r.get("exposure_s") or 0), int(r.get("binning") or 1)
            key = (t.get("name"), exp, b, g, o)
            if key in seen:
                continue
            seen.add(key)
            what = f"{exp:g} s, bin{b}, gain {'?' if g is None else g} / offset {'?' if o is None else o}"
            if g is None or o is None:
                out.append(f"{t.get('name')}: {what}: the gain or offset is not known, no master dark can be matched")
                continue
            if not any(abs(float(m.get("exposure_s") or 0) - exp) < 0.01 and int(m.get("binning") or 1) == b
                       and m.get("gain") is not None and float(m["gain"]) == float(g)
                       and m.get("offset") is not None and float(m["offset"]) == float(o) for m in darks):
                have = sorted({f"{float(m.get('exposure_s') or 0):g} s g{float(m['gain']):g}/o{float(m['offset']):g}"
                               for m in darks if m.get("gain") is not None and m.get("offset") is not None})
                out.append(f"{t.get('name')}: {what} match no master dark"
                           + (f" (masters: {', '.join(have[:6])})" if have else " (no master darks yet)"))
    return out


def build(p: dict, quality_rows: list[dict], alarms: list[dict], tz: ZoneInfo, rig: str = "",
          extras: dict | None = None, masters: list[dict] | None = None) -> dict:
    """The report's data. ``p``: the plan's status at its end; ``quality_rows``: subquality rows (t0 unix, target,
    quality); ``alarms``: health alarms ({"utc", "text", "level"}); ``masters``: the rig's master frames (for
    a warning for frames no master dark matches; None: not checked)."""
    plan = p.get("plan") or {}
    t0, t1 = _t(p.get("started_utc")), _t(p.get("finished_utc")) or datetime.now(timezone.utc)
    rows_out, taken, planned, seconds = [], 0, 0, 0.0
    by_target: dict[str, dict] = {}
    for t in plan.get("targets") or []:
        if not t.get("enabled", True):
            continue
        for r in t.get("rows") or []:
            if not r.get("enabled", True) or r.get("kind") != "light":
                continue
            e = by_target.setdefault(t["name"], {"name": t["name"], "purpose": t.get("purpose") or "",
                                                  "group": t.get("group") or "", "filter": r.get("filter"),
                                                 "exposure_s": float(r.get("exposure_s") or 0), "planned": 0, "taken": 0})
            e["planned"] += int(r.get("count") or 0)
            e["taken"] += int(r.get("done") or 0)
            seconds += int(r.get("done") or 0) * float(r.get("exposure_s") or 0)
    lo = t0.timestamp() if t0 else 0.0
    hi = t1.timestamp() + 60
    q = [r for r in quality_rows if lo <= float(r.get("t0") or 0) <= hi]
    for e in by_target.values():
        grades: dict[str, int] = {}
        for r in q:
            if r.get("target") == e["name"]:
                grades[r.get("quality", "?")] = grades.get(r.get("quality", "?"), 0) + 1
        e["guiding"] = grades
        taken += e["taken"]
        planned += e["planned"]
        rows_out.append(e)
    grades_all: dict[str, int] = {}
    for r in q:
        grades_all[r.get("quality", "?")] = grades_all.get(r.get("quality", "?"), 0) + 1
    in_night = [a for a in alarms if (_t(a.get("utc")) or t1).timestamp() >= lo - 60
                and (_t(a.get("utc")) or t1).timestamp() <= hi + 900]
    problems = [a for a in in_night if a.get("level") in ("bad", "warn")]
    log_lines = [x for x in p.get("log") or [] if x.get("level") in ("warn", "bad")
                 or "recover" in str(x.get("text", "")).lower()]
    left = [e for e in rows_out if e["taken"] < e["planned"]]
    local = (t0 or t1).astimezone(tz)
    state = p.get("state", "")
    head = {"done": "finished", "stopped": "was stopped", "failed": "failed"}.get(state, state)
    summary = (f"Plan {head}: {taken} of {planned} frames ({seconds / 3600:.1f} h)"
               + (f"; guiding {', '.join(f'{v} {k}' for k, v in sorted(grades_all.items()))}" if grades_all else "")
               + (f"; {len(problems)} alert(s)" if problems else "; no alerts")
               + (f"; {len(left)} target(s) not finished" if left else ""))
    dark_warn = dark_mismatches(p, masters) if masters is not None else []
    if dark_warn:
        summary += f"; {len(dark_warn)} set(s) of frames match no master dark"
    if state == "failed" and p.get("error"):
        summary += f". Error: {p['error']}"
    return {"rig": rig, "date": local.strftime("%Y-%m-%d"), "plan": plan.get("name", ""), "state": state,
            "error": p.get("error", ""), "started_utc": p.get("started_utc", ""), "finished_utc": p.get("finished_utc", ""),
            "frames_taken": taken, "frames_planned": planned, "hours": round(seconds / 3600, 2),
            "guiding": grades_all, "targets": rows_out, "alerts": in_night, "plan_log": log_lines, "left": left,
            "sky": list(p.get("sky_readings") or []), "dark_warnings": dark_warn, "summary": summary, **(extras or {})}


def _hm(utc: str, tz: ZoneInfo) -> str:
    t = _t(utc)
    return t.astimezone(tz).strftime("%H:%M") if t else ""


def page(r: dict, tz: ZoneInfo) -> str:
    e = html.escape
    rows = "".join(
        f"<tr><td>{e(x['name'])}</td><td>{e(x.get('purpose') or '')}</td><td>{e(x['group'])}</td><td>{x['filter'] if x['filter'] is not None else ''}</td>"
        f"<td>{x['exposure_s']:g} s</td><td>{x['taken']} / {x['planned']}</td>"
        f"<td>{e(', '.join(f'{v} {k}' for k, v in sorted(x['guiding'].items())) or '—')}</td></tr>"
        for x in r["targets"])
    alerts = "".join(f"<li class='{e(a.get('level', ''))}'>{_hm(a.get('utc', ''), tz)} {e(a.get('text', ''))}</li>"
                     for a in r["alerts"]) or "<li>None.</li>"
    plog = "".join(f"<li>{_hm(x.get('utc', ''), tz)} {e(x.get('text', ''))}</li>" for x in r["plan_log"]) or "<li>None.</li>"
    left = "".join(f"<li>{e(x['name'])}: {x['planned'] - x['taken']} frame(s) of {x['exposure_s']:g} s</li>"
                   for x in r["left"]) or "<li>Nothing: every target got its frames.</li>"
    extra = ""
    if r.get("sky"):   # the sky readings taken between targets
        def sky_line(x: dict) -> str:
            if x.get("sqm") is None:
                return f"<li class='warn'>{_hm(x.get('utc', ''), tz)} not taken: {e(str(x.get('problem') or 'no result'))}</li>"
            cloud = " <span class='warn'>(through cloud or haze)</span>" if x.get("transparency") == "low" else ""
            return (f"<li>{_hm(x.get('utc', ''), tz)} SQM {float(x['sqm']):.2f} ± {float(x.get('error') or 0):.2f}"
                    f" (Bortle {e(str(x.get('bortle', '?')))}), {e(str(x.get('stars', '?')))} stars{cloud}</li>")
        extra += "<h2>Sky readings (near the zenith, between targets)</h2><ul>" + "".join(
            sky_line(x) for x in r["sky"]) + "</ul>"
    if r.get("dark_warnings"):
        extra += ("<h2>Master darks</h2><ul>" + "".join(f"<li class='warn'>{e(x)}</li>" for x in r["dark_warnings"])
                  + "</ul><p class='sub'>Take darks at these settings (Camera › Calibration), or set the rows' gain "
                    "and offset to match the masters.</p>")
    if r.get("mosaics"):
        extra += "<h2>Mosaics</h2><ul>" + "".join(
            f"<li>{e(m['name'])}: {m.get('hours_left', '?')} h left</li>" for m in r["mosaics"]) + "</ul>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Night {e(r['date'])} · {e(r['rig'])}</title>
<style>body{{font:15px system-ui,sans-serif;max-width:900px;margin:20px auto;padding:0 16px;background:#0e1116;color:#d6dde6}}
h1{{font-size:22px}}h2{{font-size:17px;margin-top:22px}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #2a3240;padding:5px 8px;text-align:left}}th{{color:#8a96a3;font-weight:500}}
.bad{{color:#ff7b72}}.warn{{color:#e3b341}}.ok{{color:#56d364}}.sub{{color:#8a96a3}}</style></head><body>
<h1>Night of {e(r['date'])} · {e(r['rig'])}</h1>
<p><b>{e(r['summary'])}</b></p>
<p class="sub">{e(r['plan'])} · {_hm(r['started_utc'], tz)}–{_hm(r['finished_utc'], tz)} local</p>
<h2>Targets</h2><table><tr><th>Target</th><th>Purpose</th><th>Folder</th><th>Filter</th><th>Exposure</th><th>Frames</th><th>Guiding</th></tr>{rows}</table>
<h2>Alerts</h2><ul>{alerts}</ul>
<h2>What the plan noted (problems and recoveries)</h2><ul>{plog}</ul>
<h2>Left for the next night</h2><ul>{left}</ul>{extra}
<p class="sub">Build tonight's plan (Sky › Night planner) picks up what is left. Data: {e(r['date'])}.json beside this page.</p>
</body></html>"""


def write(data_dir: Path, r: dict, tz: ZoneInfo) -> Path:
    out = data_dir / "Reports" / "Nights"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"Night-{r['date']}"
    n = 1
    while (out / f"{stem}.json").exists() and json.loads((out / f"{stem}.json").read_text()).get("started_utc") != r["started_utc"]:
        n += 1
        stem = f"Night-{r['date']}-{n}"
    write_atomic(out / f"{stem}.json", json.dumps(r, indent=1, default=str))
    write_atomic(out / f"{stem}.html", page(r, tz))
    return out / f"{stem}.html"


def history(data_dir: Path, limit: int = 30) -> list[dict]:
    """Every plan run's night report (Reports/Nights), newest first: date, plan, how it ended, frames taken of
    planned, hours, the objects, and its report page. (Kept here, not in app.py, so /api/sequence/history
    and the scripts' /api/v1/nights read the same thing.)"""
    out = []
    d = Path(data_dir) / "Reports" / "Nights"
    for f in sorted(d.glob("Night-*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:max(1, min(limit, 200))]:
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out.append({"date": r.get("date", ""), "plan": r.get("plan", ""), "state": r.get("state", ""),
                    "started_utc": r.get("started_utc", ""), "finished_utc": r.get("finished_utc", ""),
                    "frames_taken": r.get("frames_taken", 0), "frames_planned": r.get("frames_planned", 0),
                    "hours": r.get("hours", 0), "summary": r.get("summary", ""),
                    "targets": [{"name": t.get("name", ""), "taken": t.get("taken", 0), "planned": t.get("planned", 0)}
                                for t in r.get("targets") or [] if isinstance(t, dict)],
                    "page": str(f.with_suffix(".html").relative_to(data_dir))})
    return out
