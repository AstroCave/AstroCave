"""The Moon log, built on the rig: a record of a day's Moon session, filed like the Sun log.

Without it the Moon panel's "Moon logs" button would open the full Reports list, whose first group is the Sun
logs. Each day with Moon data gets
``<data>/Moon/MoonLogs/MoonLog-<date>.html`` (📰 Reports lists it under ☾ Moon), built after each Moon picture and
by a catch-up for days with Moon data and no log (which also fills in the days before this release).

What it holds (all read from what is on the stick and the day's records; nothing is measured again):
* the captures: Moon recordings (SER, times in UT in their names), FITS bursts (the Moon button's 30 frames; times in
  the rig's local time in their names) with exposure, gain, filter and sensor temperature, and the stacks
  (``_stack.tif``, ``_sharp.tif``, ``_sharp.png``) with a small picture of the newest sharpened one;
* the Moon at each capture: lit share, waxing or waning, and its altitude (from the site; the site itself is never
  written on the page);
* the timeline: Moon pictures, Go To / Park / Home, Centre and flash-watch notes from the daily audit record and the
  journal, and the captures' own times; any flash-watch result files in the day's folder;
* gaps: a stretch inside a session (captures less than 2 h apart) with nothing captured for more than 30 min, and every
  failure the timeline shows, with the cause when known.

No marks are drawn on any picture (the picture is the stack's own quick look, only made smaller). A log written by
hand (without this module's mark) is never overwritten: the automatic one goes beside it as ``-auto``. Times on the
page are the rig's local time.
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import astro
from .sunlog import scrub

MARK = '<meta name="acave-moonlog" content="generated">'
# each automatic log says which builder made it; an older one is rebuilt once (never a log
# written by hand: that one has no MARK and the automatic log goes beside it as -auto)
LOG_VERSION = 2
VMARK = f'<meta name="acave-moonlog-version" content="{LOG_VERSION}">'
_VER = re.compile(r'<meta name="acave-moonlog-version" content="(\d+)">')
NEAR_SESSION_S = 30 * 60         # a Go To / Centre line without "Moon" in it counts only this close to a capture
# lines that mention the Moon but are not about it (the advisor's hourly "plan: Tonight: Not tonight:
# ... the Moon (100% lit) is up all night" would otherwise fill the timeline)
_NOT_MOON = re.compile(r"^\s*(plan|advisor|weather|tonight|notify|alert|survey|transient)s?\b|tonight:|not tonight",
                       re.I)
CATCHUP_FROM = "2026-11-01"
SESSION_SPLIT_S = 2 * 3600       # captures further apart than this are separate sessions
GAP_S = 30 * 60                  # inside a session, longer than this with nothing captured is a gap
LOG_DIR = ("Moon", "MoonLogs")

_SER = re.compile(r"(\d{4}-\d\d-\d\d)@(\d\d)-(\d\d)-(\d\d)")         # moon_2026-11-16@22-28-33.ser (UT)
_FITS_T = re.compile(r"_(\d{8})-(\d{6})_")                        # ..._20261124-220850_... (local)
_FITS = re.compile(r"^Light_(?P<target>[^_]+)_(?P<exp>[\d.]+)s_Bin(?P<bin>\d+)(?:_(?P<rest>.*?))?_(?P<d>\d{8})-"
                   r"(?P<t>\d{6})(?:_(?P<temp>-?[\d.]+)C)?_(?P<seq>\d{4,})\.fits?$", re.I)
_FAIL = re.compile(r"fail|refused|not found|stopped|error|did not|lost", re.I)
_MOONISH = re.compile(r"\bmoon\b|lunar|flash watch|earthshine", re.I)


def e(s) -> str:
    return html.escape(scrub(str(s)))


@dataclass
class Job:
    state: str = "idle"   # idle | working | done | failed
    day: str = ""
    step: str = ""
    error: str = ""
    file: str = ""
    started: float = 0.0
    finished: float = 0.0


def _local(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%H:%M")


class MoonLog:
    """``events(day)``: the day's timeline as (UTC ISO or "HH:MM:SS", text) pairs (any text; Moon lines are kept).
    ``site()``: (lat, lon) degrees or None. ``info()``: {"version", "rig"} (any key may be missing)."""

    def __init__(self, data_dir: Path, events: Callable[[str], list[tuple[str, str]]] | None = None,
                 site: Callable[[], tuple[float, float] | None] | None = None,
                 info: Callable[[], dict] | None = None, clock: Callable[[], float] = time.time,
                 nas: Callable[[], dict] | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.events, self.site, self.info, self.clock = events, site, info, clock
        # older Moon days may have had their files cleared from the stick and be only on the network drive. ``nas()`` is the offload's ledger ({rel path: {size,
        # mtime}}, the Gallery's own list of what is on the drive): those files count too (names, sizes and times are
        # enough for the log; a picture preview needs the file on the stick)
        self.nas = nas
        self.log_dir = self.data_dir.joinpath(*LOG_DIR)
        self.job = Job()
        self._lock = threading.Lock()
        self.on_report: Callable[..., None] | None = None   # on_report(day, path or None, summary, updated, error)
        self.last_summary = ""

    # ------------------------------------------------------------------ the job
    def status(self) -> dict:
        return dict(self.job.__dict__)

    def start(self, day: str, alert: bool = True) -> dict:
        dt.date.fromisoformat(day)
        with self._lock:
            if self.job.state == "working":
                raise ValueError("a Moon log is being built: wait for it")
            self.job = Job("working", day, "reading the day's Moon files", started=self.clock())
        threading.Thread(target=self.run, args=(day, alert), name="moonlog", daemon=True).start()
        return self.status()

    def run(self, day: str, alert: bool = True) -> Path | None:
        """Build now (in this thread). Returns the file, or None when it failed."""
        if self.job.state != "working" or self.job.day != day:
            self.job = Job("working", day, "reading the day's Moon files", started=self.clock())
        p, err, updated = None, "", False
        try:
            updated = self.path_for(day).is_file()
            p = self.build(day)
            self.job.file = p.relative_to(self.data_dir).as_posix()
            self.job.state, self.job.step = "done", f"saved {p.name}"
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.job.state, self.job.error = "failed", str(exc)
            err = str(exc)
        finally:
            self.job.finished = self.clock()
        if alert and self.on_report is not None:
            try:
                self.on_report(day, p, self.last_summary if p else "", updated, err)
            except Exception:  # noqa: BLE001 - an alert never fails the log
                pass
        return p

    # ------------------------------------------------------------------ where things are
    def path_for(self, day: str) -> Path:
        out = self.log_dir / f"MoonLog-{day}.html"
        try:
            if out.is_file() and MARK not in out.read_text(errors="replace"):
                return self.log_dir / f"MoonLog-{day}-auto.html"   # never over a log written by hand
        except OSError:
            return self.log_dir / f"MoonLog-{day}-auto.html"
        return out

    def has_log(self, day: str) -> bool:
        return any((self.log_dir / f"MoonLog-{day}{x}.html").is_file() for x in ("", "-auto"))

    def _ledger(self) -> dict:
        try:
            return dict(self.nas() or {}) if self.nas else {}
        except Exception:  # noqa: BLE001 - the drive's list unreadable: the stick alone
            return {}

    def day_entries(self, day: str, ledger: dict | None = None) -> list[dict]:
        """The day's files, on the stick and on the network drive: {"name", "path", "size", "mtime", "local"}."""
        out: dict[str, dict] = {}
        d = self.data_dir / "Moon" / day
        if d.is_dir():
            for p in d.iterdir():
                if p.is_file() and not p.name.startswith("."):
                    st = p.stat()
                    out[p.name] = {"name": p.name, "path": p, "size": st.st_size, "mtime": st.st_mtime, "local": True}
        prefix = f"Moon/{day}/"
        for rel, meta in (self._ledger() if ledger is None else ledger).items():
            if not rel.startswith(prefix) or "/" in rel[len(prefix):]:
                continue
            name = rel[len(prefix):]
            if name in out or not name or name.startswith("."):
                continue
            meta = meta if isinstance(meta, dict) else {}
            out[name] = {"name": name, "path": d / name, "size": int(meta.get("size") or 0),
                         "mtime": float(meta.get("mtime") or 0), "local": False}
        return sorted(out.values(), key=lambda r: r["name"])

    def day_files(self, day: str) -> list[Path]:
        return [r["path"] for r in self.day_entries(day)]

    def moon_days(self, ledger: dict | None = None) -> list[str]:
        out = set()
        root = self.data_dir / "Moon"
        if root.is_dir():
            out.update(p.name for p in root.iterdir() if p.is_dir())
        for rel in (self._ledger() if ledger is None else ledger):
            parts = rel.split("/")
            if len(parts) >= 3 and parts[0] == "Moon":
                out.add(parts[1])
        days = []
        for name in out:
            try:
                dt.date.fromisoformat(name)
            except ValueError:
                continue
            days.append(name)
        return sorted(days)

    def log_file(self, day: str) -> Path | None:
        """This builder's log for the day (the plain name when it is ours, else -auto), if there is one."""
        p = self.path_for(day)
        return p if p.is_file() else None

    def stale(self, day: str, ledger: dict | None = None) -> bool:
        """An automatic log older than this builder (LOG_VERSION), or older than the day's newest file (a stack the
        processing computer sent back later). A hand-written log is never stale: ours goes beside it."""
        p = self.log_file(day)
        if p is None:
            return False
        try:
            text = p.read_text(errors="replace")
            if MARK not in text:
                return False
            m = _VER.search(text)
            if not m or int(m[1]) < LOG_VERSION:
                return True
            built = p.stat().st_mtime
        except OSError:
            return False
        newest = max((r["mtime"] for r in self.day_entries(day, ledger)), default=0.0)
        return newest > built + 60

    def missing(self, today: str, since: str = CATCHUP_FROM) -> list[str]:
        """Days (up to today) with Moon captures and no log, or an automatic log that is out of date, oldest first."""
        ledger = self._ledger()
        return [d for d in self.moon_days(ledger)
                if since <= d <= today and (not self.has_log(d) or self.stale(d, ledger)) and self.captures(d, ledger)]

    def last_capture(self, day: str) -> float | None:
        caps = self.captures(day)
        return max(c["t"] for c in caps) if caps else None

    # ------------------------------------------------------------------ reading the day
    def captures(self, day: str, ledger: dict | None = None) -> list[dict]:
        """One row per capture file: {"t" epoch, "kind": ser|fits|stack|sharp|preview|other, "path", ...}
        (stick and network drive; "local": False for a file only on the drive)."""
        rows = []
        for ent in self.day_entries(day, ledger):
            p, local = ent["path"], ent["local"]
            from .squeeze import original_name  # noqa: PLC0415 - kept-compressed files count as themselves
            n = original_name(ent["name"])
            low = n.lower()
            row: dict = {"path": p, "name": n, "size": ent["size"], "local": local}
            mtime = ent["mtime"]
            if low.endswith(".ser"):
                m = _SER.search(n)
                if not m:
                    continue
                t = dt.datetime.fromisoformat(f"{m[1]}T{m[2]}:{m[3]}:{m[4]}").replace(tzinfo=dt.UTC)
                row.update(kind="ser", t=t.timestamp(), frames=_ser_frames(p) if local else None)
            elif low.endswith((".fit", ".fits")):
                m = _FITS.match(n)
                if not m:
                    continue
                t = dt.datetime.strptime(m["d"] + m["t"], "%Y%m%d%H%M%S")   # local time
                rest = (m["rest"] or "").split("_")
                gain = next((x[4:] for x in rest if x.startswith("gain")), "")
                filt = rest[0] if rest and not rest[0].startswith("gain") and len(rest) > 2 else ""
                row.update(kind="fits", t=t.timestamp(), exp_s=float(m["exp"]), gain=gain, filter=filt,
                           temp=m["temp"])
            elif low.endswith(("_stack.tif",)):
                row.update(kind="stack", t=mtime)
            elif low.endswith("_sharp.tif"):
                row.update(kind="sharp", t=mtime)
            elif low.endswith("_sharp.png"):
                row.update(kind="preview", t=mtime)
            elif "flash" in low:
                row.update(kind="flash", t=mtime)
            else:
                continue
            rows.append(row)
        return sorted(rows, key=lambda r: r["t"])

    def moon_at(self, t: float) -> dict:
        when = dt.datetime.fromtimestamp(t, dt.UTC)
        m = astro.moon(when)
        out = {"lit": m["illumination"], "waxing": m["waxing"]}
        try:
            s = self.site() if self.site else None
        except Exception:  # noqa: BLE001
            s = None
        if s:
            lat, lon = s
            ra, dec = astro.topocentric(m["ra"], m["dec"], m["parallax_deg"], lat, lon, when)
            out["alt"] = astro.altaz(astro.hour_angle(when, lon, ra), dec, lat)[0]
        return out

    def timeline(self, day: str, caps: list[dict]) -> list[tuple[float, str, str]]:
        """(epoch, source, text), Moon-related lines only, plus each capture group."""
        rows: list[tuple[float, str, str]] = []
        shots = [c["t"] for c in caps if c["kind"] in ("ser", "fits")] or [c["t"] for c in caps]
        def near(t: float) -> bool:
            return any(abs(t - x) <= NEAR_SESSION_S for x in shots)
        for stamp, text in (self.events(day) if self.events else []):
            text = str(text)
            if _NOT_MOON.search(text):
                continue   # the advisor's / plan's lines that only mention the Moon
            t = _stamp(stamp, day)
            if t is None:
                continue
            if _MOONISH.search(text) or (text.startswith(("mount: goto", "mount: park", "mount: home", "Centre "))
                                         and near(t)):
                rows.append((t, "record", text))
        for g in groups(caps):
            kinds = sorted({c["kind"] for c in g})
            rows.append((g[0]["t"], "files", f"{len(g)} file(s): {', '.join(kinds)}"))
        rows.sort(key=lambda r: r[0])
        return rows

    def find_gaps(self, caps: list[dict], tl: list[tuple[float, str, str]]) -> list[str]:
        out = []
        shots = [c for c in caps if c["kind"] in ("ser", "fits")]
        for a, b in zip(shots, shots[1:]):
            gap = b["t"] - a["t"]
            if GAP_S < gap <= SESSION_SPLIT_S:
                why = [x[2] for x in tl if a["t"] < x[0] < b["t"] and _FAIL.search(x[2])]
                out.append(f"{_local(a['t'])}-{_local(b['t'])}: nothing captured for {gap / 60:.0f} min"
                           + (f" ({why[0]})" if why else " (cause unknown)"))
        for t, src, text in tl:
            if src == "record" and _FAIL.search(text):
                out.append(f"{_local(t)}: {text}")
        return out

    # ------------------------------------------------------------------ the page
    def build(self, day: str) -> Path:
        caps = self.captures(day)
        if not caps:
            raise ValueError(f"no Moon captures on {day}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        page = self.render(day, caps)
        out = self.path_for(day)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(page)
        tmp.replace(out)
        return out

    def render(self, day: str, caps: list[dict] | None = None) -> str:
        caps = caps if caps is not None else self.captures(day)
        info = {}
        try:
            info = self.info() if self.info else {}
        except Exception:  # noqa: BLE001
            info = {}
        tl = self.timeline(day, caps)
        gaps = self.find_gaps(caps, tl)
        sers = [c for c in caps if c["kind"] == "ser"]
        fits = [c for c in caps if c["kind"] == "fits"]
        stacks = [c for c in caps if c["kind"] in ("stack", "sharp", "preview")]
        flashes = [c for c in caps if c["kind"] == "flash"]
        bursts = [g for g in groups(fits, split_s=600)]
        sessions = groups([c for c in caps if c["kind"] in ("ser", "fits")])
        self.last_summary = (f"{len(sers)} recording(s), {len(bursts)} FITS burst(s), "
                             f"{len([c for c in stacks if c['kind'] == 'sharp'])} stack(s); "
                             + (f"{len(gaps)} gap(s)/warning(s)" if gaps else "no gaps"))
        moon0 = self.moon_at(caps[0]["t"])

        def moon_cell(t: float) -> str:
            m = self.moon_at(t)
            s = f"{m['lit'] * 100:.0f} % lit, {'waxing' if m['waxing'] else 'waning'}"
            return s + (f", alt {m['alt']:.0f}°" if "alt" in m else "")

        def rel(p: Path) -> str:
            return "../" + p.relative_to(self.data_dir / "Moon").as_posix()

        h = [f"<!doctype html><html><head><meta charset=utf-8>{MARK}{VMARK}<title>Moon log {e(day)}</title>"
             f"<meta name=viewport content='width=device-width'><style>{CSS}</style></head><body>",
             f"<h1>☾ Moon log · {e(day)}</h1>",
             f"<p class=sub>{e(info.get('rig') or '')} · AstroCave {e(info.get('version') or '')} · built "
             f"{dt.datetime.fromtimestamp(self.clock()).strftime('%Y-%m-%d %H:%M')} · times are local</p>",
             f"<p><b>{e(self.last_summary)}</b>. The Moon was {moon0['lit'] * 100:.0f} % lit "
             f"({'waxing' if moon0['waxing'] else 'waning'}). {len(sessions)} session(s).</p>"]
        prev = next((c for c in reversed(stacks) if c["kind"] == "preview"), None)
        if prev is not None and prev.get("local", True):   # only on the drive: listed under Stacks, no preview
            uri = _thumb(prev["path"])
            if uri:
                h.append(f"<h2>The picture</h2><p><a href='{e(rel(prev['path']))}'><img src='{uri}' "
                         f"alt='the newest sharpened Moon stack'></a><br><span class=sub>{e(prev['name'])} "
                         "(the stack's own quick look, made smaller; nothing drawn on it)</span></p>")
        h.append("<h2>Gaps and warnings</h2>" + ("<ul>" + "".join(f"<li>{e(g)}</li>" for g in gaps) + "</ul>"
                                                if gaps else "<p>None.</p>"))
        if bursts:
            h.append("<h2>FITS bursts</h2><table><tr><th>Start</th><th>Frames</th><th>Exposure</th><th>Gain</th>"
                     "<th>Filter</th><th>Sensor</th><th>Moon</th></tr>")
            for b in bursts:
                c = b[0]
                temps = [float(x["temp"]) for x in b if x.get("temp")]
                h.append(f"<tr><td>{_local(c['t'])}</td><td>{len(b)}</td><td>{c['exp_s'] * 1000:.2f} ms</td>"
                         f"<td>{e(c['gain'])}</td><td>{e(c['filter'])}</td>"
                         f"<td>{e(_temp_f(sum(temps) / len(temps))) if temps else ''}</td>"
                         f"<td>{e(moon_cell(c['t']))}</td></tr>")
            h.append("</table>")
        if sers:
            h.append("<h2>Recordings</h2><table><tr><th>Start</th><th>File</th><th>Frames</th><th>Size</th>"
                     "<th>Moon</th></tr>")
            for c in sers:
                h.append(f"<tr><td>{_local(c['t'])}</td><td><a href='{e(rel(c['path']))}'>{e(c['name'])}</a>"
                         f"{'' if c.get('local', True) else ' <span class=sub>(network drive)</span>'}</td>"
                         f"<td>{c.get('frames') or ''}</td><td>{c['size'] / 1e6:.0f} MB</td>"
                         f"<td>{e(moon_cell(c['t']))}</td></tr>")
            h.append("</table>")
        if stacks:
            h.append("<h2>Stacks</h2><ul>" + "".join(
                f"<li><a href='{e(rel(c['path']))}'>{e(c['name'])}</a> <span class=sub>{c['size'] / 1e6:.1f} MB"
                f"</span></li>" for c in stacks) + "</ul>")
        if flashes:
            h.append("<h2>Flash watch</h2><ul>" + "".join(
                f"<li><a href='{e(rel(c['path']))}'>{e(c['name'])}</a></li>" for c in flashes) + "</ul>")
        h.append("<h2>Timeline</h2><table><tr><th>Time</th><th>What</th></tr>" + "".join(
            f"<tr><td>{_local(t)}</td><td>{e(text)}</td></tr>" for t, _src, text in tl) + "</table>")
        h.append("</body></html>")
        return "\n".join(h)


def _temp_f(c: float) -> str:
    """User rule: temperatures in °F (the camera's °C in brackets)."""
    return f"{c * 9 / 5 + 32:.0f} °F ({c:.0f} °C)"


def groups(caps: list[dict], split_s: float = SESSION_SPLIT_S) -> list[list[dict]]:
    out: list[list[dict]] = []
    for c in sorted(caps, key=lambda r: r["t"]):
        if out and c["t"] - out[-1][-1]["t"] <= split_s:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def _stamp(stamp: str, day: str) -> float | None:
    s = str(stamp or "")
    try:
        if "T" in s:
            t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=dt.UTC)
            return t.timestamp()
        if re.match(r"^\d\d:\d\d(:\d\d)?$", s):
            return dt.datetime.fromisoformat(f"{day}T{s}").replace(tzinfo=dt.UTC).timestamp()
    except ValueError:
        return None
    return None


def _ser_frames(p: Path) -> int | None:
    try:
        from .squeeze import open_original  # noqa: PLC0415 - a recording kept compressed (.ser.zst) reads too
        with open_original(p) as f:
            head = f.read(178)
        return int.from_bytes(head[38:42], "little") if len(head) >= 42 else None
    except OSError:
        return None


def _thumb(p: Path, size: int = 700) -> str:
    try:
        from PIL import Image  # noqa: PLC0415
        im = Image.open(p)
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001 - the log is still useful without it
        return ""


CSS = """body{font:15px system-ui;margin:16px;max-width:1000px;background:#111;color:#ddd}
h1{font-size:22px}h2{font-size:17px;margin-top:22px;border-bottom:1px solid #333}
table{border-collapse:collapse}td,th{padding:3px 8px;text-align:left;border-bottom:1px solid #222}
a{color:#8cf}.sub{color:#999;font-size:13px}img{max-width:100%;border:1px solid #333}"""
