"""Lengthen or shorten a running night plan by the weather.

The advisor looks at the weather and decides whether a plan should be lengthened or shortened, as an observer would.
The forecast is the trigger:

* cloud forecast before the plan's end: propose ending at the cloud time (the plan then parks: the cloud time is the
  end time);
* clear forecast past the plan's projected end: propose running to dawn, with the plan's end moved and transient
  targets (the survey's own choice: up, due, away from the Moon, UV-IR) added to fill the time.

Checked about once an hour while a plan runs or waits. Each change is a PROPOSAL first: the user's phone and the
daily audit record get it with its evidence (source, cloud time, confidence) and it is applied only on the user's
word (the page, the phone reply or the advisor's card), or by itself when the user has turned auto_apply on.
Confidence: the share of forecast models that agree; a change needs MIN_CONF. The sky cameras' cloud warnings
(sky camera journal events, e.g. "Cloud arriving from the S in ~18 min") count only together with the
forecast, never alone, and an "Unknown" sky never counts at all.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

CLOUD_PCT = 60        # an hour is cloudy when the models' middle value is this or more
CLEAR_PCT = 30        # ... and clear under this (as weather.CLEAR_PCT)
MODEL_SPLIT_PCT = 50  # a model "says cloud" at this or more
MIN_CONF = 0.7        # the share of models that must agree
GAP = timedelta(minutes=15)   # less than this is not worth a change
CHECK_EVERY_S = 3600
# clear past the end -> 30 minutes more at a time, the sky looked at before each step (not the
# whole forecast at once): an extension is EXTEND_STEP, and the next is weighed as the end comes near
EXTEND_STEP = timedelta(minutes=30)
STEP_LOOK = timedelta(minutes=35)   # check again when the plan's end is this close
SKY_EVENT_AGE = timedelta(minutes=45)
SKY_AGREE = timedelta(minutes=75)   # a camera's cloud time and the forecast's agree within this
_SKY_RE = re.compile(r"cloud\w*\s+(?:arriv|approach|com)\w*.*?(?:in\s*)?~?\s*(\d{1,3})\s*min", re.I)


def _t(text: str) -> datetime | None:
    if not text:
        return None
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hour_conf(row: dict, cloudy: bool) -> float | None:
    """The share of the models agreeing that the hour is cloudy (or clear); None without model values."""
    models = [v for v in (row.get("cloud_models") or {}).values() if v is not None]
    if not models:
        return None
    agree = sum((v >= MODEL_SPLIT_PCT) == cloudy for v in models)
    return agree / len(models)


def _rows_between(rows: list[dict], a: datetime, b: datetime) -> list[tuple[datetime, dict]]:
    out = []
    for r in rows:
        t = _t(r.get("utc", ""))
        if t is not None and t + timedelta(hours=1) > a and t < b:
            out.append((t, r))
    return sorted(out, key=lambda x: x[0])


def forecast_cloud(rows: list[dict], a: datetime, b: datetime) -> dict | None:
    """The first hour in [a, b) the forecast calls cloudy with confidence, and the next hour not clear either (one
    cloudy hour between clear ones does not end a night): {"utc", "cloud_pct", "confidence"}."""
    hrs = _rows_between(rows, a, b + timedelta(hours=1))
    for k, (t, r) in enumerate(hrs):
        if t >= b:
            break
        c = r.get("cloud_cover")
        conf = hour_conf(r, True)
        if c is None or c < CLOUD_PCT or conf is None or conf < MIN_CONF:
            continue
        nxt = hrs[k + 1][1] if k + 1 < len(hrs) else None
        if nxt is not None and (nxt.get("cloud_cover") is None or nxt["cloud_cover"] < CLEAR_PCT):
            continue
        return {"utc": max(t, a), "cloud_pct": c, "confidence": round(conf, 2)}
    return None


def forecast_clear(rows: list[dict], a: datetime, b: datetime) -> dict:
    """How long from ``a`` (up to ``b``) the forecast stays clear with confidence: {"until", "confidence", "hours"}.
    ``until`` == a: not clear (or no forecast) from the start."""
    until, confs = a, []
    for t, r in _rows_between(rows, a, b):
        c = r.get("cloud_cover")
        conf = hour_conf(r, False)
        if c is None or c >= CLEAR_PCT or conf is None or conf < MIN_CONF:
            break
        confs.append(conf)
        until = min(b, t + timedelta(hours=1))
    return {"until": until, "confidence": round(min(confs), 2) if confs else 0.0, "hours": len(confs)}


def sky_warnings(entries: list[dict], now: datetime) -> list[dict]:
    """Recent sky camera / Guardian cloud warnings in the journal: {"eta", "text", "author"}. "Unknown" never counts."""
    out = []
    for e in entries:
        text = str(e.get("text") or "")
        if "unknown" in text.lower():
            continue
        t = _t(e.get("utc", ""))
        if t is None or now - t > SKY_EVENT_AGE or t > now + timedelta(minutes=1):
            continue
        m = _SKY_RE.search(text)
        if m:
            out.append({"eta": t + timedelta(minutes=int(m.group(1))), "text": text[:200],
                        "author": str(e.get("author") or "")})
    return out


def decide(now: datetime, plan_end: datetime | None, proj_end: datetime, dawn: datetime, rows: list[dict],
           sky: list[dict], sky_now: str = "") -> dict:
    """What the weather says about the plan: {"kind": "shorten"|"extend"|"none", ...}. Pure: no plan changes."""
    evidence: list[dict] = []
    end = plan_end or proj_end
    # 1. shorten: cloud forecast before the plan's (or its projection's) end
    stop_by = min(end, proj_end) if plan_end else proj_end
    cloud = forecast_cloud(rows, now, stop_by) if stop_by - now > GAP else None
    if cloud:
        evidence.append({"source": "forecast (models' middle value)", "cloud_utc": _iso(cloud["utc"]),
                         "cloud_pct": cloud["cloud_pct"], "confidence": cloud["confidence"]})
        cams = [s for s in sky if abs(s["eta"] - cloud["utc"]) <= SKY_AGREE or s["eta"] < cloud["utc"]]
        at = cloud["utc"]
        for s in cams:
            evidence.append({"source": f"sky camera ({s['author']})", "cloud_utc": _iso(s["eta"]), "text": s["text"]})
        if cams:
            at = max(now, min([at] + [s["eta"] for s in cams]))
        if stop_by - at > GAP:
            return {"kind": "shorten", "new_end_utc": _iso(at), "old_end_utc": _iso(end) if plan_end else "",
                    "confidence": cloud["confidence"], "evidence": evidence,
                    "why": f"cloud forecast from {_iso(at)[11:16]}Z ({cloud['cloud_pct']:.0f} %, "
                           f"{cloud['confidence']:.0%} of the models agree)"
                           + (f"; the sky cameras agree ({len(cams)} warning{'s' if len(cams) > 1 else ''})" if cams else "")}
    elif sky:
        evidence += [{"source": f"sky camera ({s['author']})", "cloud_utc": _iso(s["eta"]), "text": s["text"]} for s in sky]
        return {"kind": "none", "evidence": evidence,
                "why": "a sky camera warns of cloud but the forecast does not agree: no change on one source alone; "
                       "watching"}
    # 2. extend: clear forecast past where the plan would stop, up to dawn
    stops = min(end, proj_end)
    if dawn - stops <= GAP:
        return {"kind": "none", "evidence": evidence, "why": "the plan runs to dawn" if not cloud else
                "cloud is forecast only at the very end"}
    clear = forecast_clear(rows, stops, dawn)
    if sky_now:
        return {"kind": "none", "evidence": evidence, "why": f"the forecast is clear but the sky check says: {sky_now}"}
    if clear["until"] - stops <= GAP:
        return {"kind": "none", "evidence": evidence,
                "why": f"the plan stops at {_iso(stops)[11:16]}Z and the forecast is not clear (or not sure) after it"}
    evidence.append({"source": "forecast (models' middle value)", "clear_from_utc": _iso(stops),
                     "clear_until_utc": _iso(clear["until"]), "confidence": clear["confidence"]})
    step_end = min(clear["until"], stops + EXTEND_STEP)
    return {"kind": "extend", "new_end_utc": _iso(step_end), "clear_until_utc": _iso(clear["until"]), "old_end_utc": _iso(end) if plan_end else "",
            "fill_from_utc": _iso(stops), "confidence": clear["confidence"], "evidence": evidence,
            "why": f"clear forecast from {_iso(stops)[11:16]}Z to {_iso(clear['until'])[11:16]}Z "
                   f"({clear['confidence']:.0%} of the models agree) while the plan stops at {_iso(stops)[11:16]}Z; "
                   f"30 minutes more, then the sky is looked at again"}


class PlanWeather:
    """The hourly check, the proposal in hand, and applying it on the user's word."""

    def __init__(self, state_dir: Path, seq, rows: Callable[[], list[dict]], journal_entries: Callable[[], list[dict]],
                 dawn: Callable[[datetime], datetime], survey: Callable[[datetime, datetime], list[dict]],
                 notify: Callable[[str, str], None], journal_add: Callable[[str, str], None],
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.path = Path(state_dir) / "planweather.json"
        self.seq, self.rows, self.entries, self.dawn, self.survey = seq, rows, journal_entries, dawn, survey
        self.notify, self.journal_add, self.clock = notify, journal_add, clock
        # the sky looked at before an extension: "" = fine, else why not (the guide camera's stars)
        self.sky_now: Callable[[], str] = lambda: ""
        self.lock = threading.Lock()
        self.proposal: dict | None = None
        self.last: dict = {}
        self.auto_apply = False
        self.last_check_utc = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            d = json.loads(self.path.read_text())
            self.auto_apply = bool(d.get("auto_apply"))
            self.proposal = d.get("proposal")
        except (OSError, ValueError):
            pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".part")
            tmp.write_text(json.dumps({"auto_apply": self.auto_apply, "proposal": self.proposal}, indent=1))
            tmp.replace(self.path)
        except OSError as exc:
            log.warning("plan weather: could not save (%s)", exc)

    def set_auto(self, on: bool, who: str = "you") -> dict:
        with self.lock:
            self.auto_apply = bool(on)
            self._save()
        self.journal_add("AstroCave", f"Plan by the weather: automatic changes turned {'ON' if on else 'OFF'} ({who})")
        return self.status()

    # ------------------------------------------------------------------ the check
    def _ops(self, d: dict) -> tuple[list, list[str], list[str], dict | None]:
        """(ops, targets added, targets cut, the dry run's projection)."""
        new_end = _t(d["new_end_utc"])
        ops: list = [{"op": "end", "end_utc": d["new_end_utc"]}]
        added: list[str] = []
        cut: list[str] = []
        st = self.seq.status()
        plan_end = _t(((st.get("plan") or {}).get("options") or {}).get("end_utc", ""))
        if d["kind"] == "extend":
            if plan_end and new_end <= plan_end:
                ops = []
            dry = self.seq.edit(ops, dry_run=True) if ops else {"projection": st.get("projection") or {}}
            pe = _t((dry.get("projection") or {}).get("end_utc", "")) or new_end
            if new_end - pe > GAP:
                have = {t.get("name") for t in (st.get("plan") or {}).get("targets") or []
                        if t.get("enabled", True) and any(r.get("count", 0) > r.get("done", 0) for r in t.get("rows") or [])}
                for tg in self.survey(pe, new_end):
                    if tg.get("name") in have:
                        continue
                    tg = dict(tg)
                    tg["purpose"] = tg.get("purpose") or "Transient"
                    tg["end_utc"] = d["new_end_utc"]
                    ops.append({"op": "add", "target": tg})
                    added.append(str(tg.get("name")))
            if not ops:
                return [], [], [], None
        else:
            for r in ((st.get("projection") or {}).get("targets") or []):
                a = _t(r.get("start_utc", ""))
                if r.get("state") in ("ahead", "later", "now") and a and a >= new_end:
                    cut.append(r["name"])
                elif r.get("state") in ("ahead", "later", "now") and a and _t(r.get("end_utc", "")) and _t(r["end_utc"]) > new_end:
                    cut.append(r["name"] + " (cut short)")
        dry = self.seq.edit(ops, dry_run=True)
        return ops, added, cut, dry.get("projection")

    def check(self, force: bool = False) -> dict:
        now = self.clock()
        st = self.seq.status()
        if st.get("state") not in ("running", "waiting"):
            self.last = {"kind": "none", "why": "no plan running or waiting", "utc": _iso(now)}
            return self.status()
        plan_end = _t(((st.get("plan") or {}).get("options") or {}).get("end_utc", ""))
        proj_end = _t((st.get("projection") or {}).get("end_utc", "")) or now
        try:
            rows = self.rows() or []
        except Exception as exc:  # noqa: BLE001
            rows = []
            log.warning("plan weather: no forecast (%s)", exc)
        try:
            sky = sky_warnings(self.entries() or [], now)
        except Exception:  # noqa: BLE001
            sky = []
        try:
            sky_now = self.sky_now() or ""
        except Exception:  # noqa: BLE001 - no sky look: the forecast alone, as before
            sky_now = ""
        d = decide(now, plan_end, proj_end, self.dawn(now), rows, sky, sky_now)
        d["utc"] = _iso(now)
        if not rows:
            d = {"kind": "none", "why": "no forecast to go by: no change", "utc": _iso(now), "evidence": []}
        self.last = d
        self.last_check_utc = d["utc"]
        if d["kind"] == "none":
            return self.status()
        ops, added, cut, proj = self._ops(d)
        if not ops:
            self.last = {**d, "kind": "none", "why": d["why"] + "; but nothing is up to add"}
            return self.status()
        with self.lock:
            old = self.proposal
            same = (old and old.get("state") == "proposed" and old.get("kind") == d["kind"]
                    and abs((_t(old["new_end_utc"]) - _t(d["new_end_utc"])).total_seconds()) < 1800)
            if same and not force:
                return self.status()
            self.proposal = {"id": uuid.uuid4().hex[:8], "state": "proposed", "made_utc": _iso(now), **d,
                             "ops": ops, "added": added, "cut": cut,
                             "projection_end_before_utc": _iso(proj_end),
                             "projection_end_after_utc": (proj or {}).get("end_utc", "")}
            p = self.proposal
            self._save()
        text = self.describe(p)
        self.journal_add("AstroCave", f"Plan by the weather, PROPOSAL {p['id']}: {text}")
        if self.auto_apply:
            return self.apply(p["id"], "automatic (the user turned automatic changes on)")
        self.notify("Plan by the weather", text + " Apply it on the rig page (Plan), or say so to the advisor.")
        return self.status()

    @staticmethod
    def describe(p: dict) -> str:
        what = ("End the plan early and park at " if p["kind"] == "shorten" else "Run the plan longer, to ") + \
               p["new_end_utc"][11:16] + "Z"
        bits = [what + f" ({p['why']})."]
        if p.get("added"):
            bits.append("Adds " + ", ".join(p["added"]) + ".")
        if p.get("cut"):
            bits.append("Cuts " + ", ".join(p["cut"]) + ".")
        if p.get("projection_end_after_utc"):
            bits.append(f"Projected end {p.get('projection_end_before_utc', '')[11:16]}Z -> "
                        f"{p['projection_end_after_utc'][11:16]}Z.")
        return " ".join(bits)

    def apply(self, pid: str, who: str = "you") -> dict:
        with self.lock:
            p = self.proposal
            if not p or p.get("id") != pid:
                raise ValueError("no such proposal (a newer check may have replaced it)")
            if p.get("state") != "proposed":
                raise ValueError(f"that proposal is already {p.get('state')}")
        self.seq.edit(p["ops"], dry_run=False)
        with self.lock:
            p["state"], p["applied_utc"], p["applied_by"] = "applied", _iso(self.clock()), who
            self._save()
        self.journal_add("AstroCave", f"Plan by the weather, APPLIED {pid} ({who}): {self.describe(p)}")
        self.notify("Plan changed by the weather", self.describe(p))
        return self.status()

    def dismiss(self, pid: str, who: str = "you") -> dict:
        with self.lock:
            p = self.proposal
            if not p or p.get("id") != pid or p.get("state") != "proposed":
                raise ValueError("no such open proposal")
            p["state"], p["dismissed_by"] = "dismissed", who
            self._save()
        self.journal_add("AstroCave", f"Plan by the weather, proposal {pid} declined ({who})")
        return self.status()

    def status(self) -> dict:
        return {"auto_apply": self.auto_apply, "proposal": self.proposal, "last_check": self.last,
                "check_every_s": CHECK_EVERY_S, "min_confidence": MIN_CONF}

    # ------------------------------------------------------------------ the loop
    def start(self) -> PlanWeather:
        def loop() -> None:
            while not self._stop.wait(60):
                try:
                    st = self.seq.status().get("state")
                    since = (self.clock() - _t(self.last_check_utc)).total_seconds() if self.last_check_utc else 1e9
                    due = since >= CHECK_EVERY_S
                    if not due and since >= 600:   # the 30-minute steps: look again as the end comes near
                        sq = self.seq.status()
                        end = _t(((sq.get("plan") or {}).get("options") or {}).get("end_utc", "")) or \
                            _t((sq.get("projection") or {}).get("end_utc", ""))
                        due = bool(end and end - self.clock() <= STEP_LOOK)
                    if st in ("running", "waiting") and due:
                        self.check()
                except Exception:  # noqa: BLE001
                    log.exception("plan weather check failed")
                    self.last_check_utc = _iso(self.clock())
        self._thread = threading.Thread(target=loop, name="planweather", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
