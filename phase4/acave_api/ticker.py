"""What is coming, for the ticker along the bottom of the page.

Only things that will happen, soonest first, each dropped once it has passed: a satellite or aircraft about to cross
the camera's field, the meridian flip, the end of the running sequence, moonrise and moonset, dusk and dawn. Nothing
here does heavy work on request: the crossings are refreshed in the background (a minute apart), and only when the
loaded satellite catalogue is small enough to check quickly (all ~16 000 "active" satellites can take over
a minute for one check; the ticker then shows aircraft only and says so).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from . import astro
from . import satworker

log = logging.getLogger(__name__)

AHEAD_S = 6 * 3600          # how far ahead the sky events go
CROSS_AHEAD_S = 300.0       # crossings: the next five minutes
CROSS_EVERY_S = 60.0        # how often crossings are worked out again
MAX_SATS = 3000             # more satellites loaded than this: too slow to check every minute (pure-Python sgp4)
MAX_SATS_COMPILED = 20000   # with the compiled sgp4 (16 000 satellites in 4.2 s on a small x86 rig)
STEP_MIN = 2                # minutes between samples when finding rises and sets


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def item(at: datetime, now: datetime, kind: str, text: str, level: str = "info") -> dict:
    return {"at_utc": _iso(at), "in_s": round((at - now).total_seconds()), "kind": kind, "text": text, "level": level}


def crossings_items(found: list[dict], checked: datetime, now: datetime) -> list[dict]:
    """The crossing check's finds (``in_s`` from when it was made) as ticker items still to come."""
    out = []
    for f in found:
        at = checked + timedelta(seconds=float(f.get("in_s") or 0.0))
        if at < now:
            continue
        what = "Satellite" if f.get("kind") == "satellite" else "Aircraft"
        out.append(item(at, now, "crossing", f"{what} {f.get('name')} crosses the field "
                        f"({f.get('miss_deg', 0):.1f}° from the middle)", "warn"))
    return out


def rises_and_sets(now: datetime, lat: float, lon: float, altitude: Callable[[datetime], float],
                   levels: tuple[tuple[float, str, str], ...]) -> list[dict]:
    """Times in the next ``AHEAD_S`` when ``altitude`` passes each (degrees, rising text, setting text)."""
    out: list[dict] = []
    prev_t, prev_a = now, altitude(now)
    for k in range(1, AHEAD_S // (STEP_MIN * 60) + 1):
        t = now + timedelta(minutes=k * STEP_MIN)
        a = altitude(t)
        for deg, up, down in levels:
            if (prev_a < deg) != (a < deg):
                # straight line between the two samples: a minute or so is plenty for a ticker
                f = (deg - prev_a) / (a - prev_a) if a != prev_a else 0.0
                at = prev_t + (t - prev_t) * f
                text = up if a > prev_a else down
                if text:
                    out.append(item(at, now, "sky", text))
        prev_t, prev_a = t, a
    return out


def sky_items(now: datetime, lat: float, lon: float) -> list[dict]:
    def sun_alt(t: datetime) -> float:
        ra, dec = astro.sun_radec(t)
        return astro.altaz(astro.hour_angle(t, lon, ra), dec, lat)[0]

    def moon_alt(t: datetime) -> float:
        m = astro.moon(t)
        return astro.altaz(astro.hour_angle(t, lon, m["ra"]), m["dec"], lat)[0]

    out = rises_and_sets(now, lat, lon, sun_alt, ((-18.0, "Dawn begins (astronomical twilight)", "Fully dark"),
                                                   (0.0, "Sunrise", "Sunset")))
    lit = round(100 * astro.moon(now)["illumination"])
    out += rises_and_sets(now, lat, lon, moon_alt, ((0.0, f"Moonrise ({lit}% lit)", "Moonset"),))
    return out


def flip_item(outlook: dict | None, now: datetime) -> list[dict]:
    if not outlook or not outlook.get("flip_ahead") or not outlook.get("tracking"):
        return []
    mins = outlook.get("minutes_to_limit")
    if not isinstance(mins, (int, float)) or mins < 0:
        return []
    return [item(now + timedelta(minutes=float(mins)), now, "flip", "Meridian flip", "warn")]


def sequence_items(seq: dict | None, now: datetime) -> list[dict]:
    if not seq or seq.get("state") != "running":
        return []
    out = []
    left_s = seq.get("seconds_left")
    if isinstance(left_s, (int, float)) and left_s > 0:
        out.append(item(now + timedelta(seconds=float(left_s)), now, "sequence",
                        f"Sequence done ({seq.get('frames_left')} frames left)"))
    end = ((seq.get("plan") or {}).get("options") or {}).get("end_utc")
    if end:
        try:
            at = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
            if at > now:
                out.append(item(at, now, "sequence", "Sequence stops (its end time)"))
        except ValueError:
            pass
    return out


SKY_KINDS = {"conjunction", "meteors", "comet", "satellite"}   # tonight's items worth a line (planets: only at their best)
NEWS_DAYS = 3                     # headlines this recent
HIGHLIGHT_AHEAD_DAYS = 30         # a highlight is announced this far ahead


def _when(t: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(str(t).replace("Z", "+00:00")) if t else None
    except ValueError:
        return None


def sky_items(klu: dict | None, now: datetime) -> list[dict]:
    """Keep Looking Up's night: conjunctions, showers, comets, bright passes, a planet at its best, the full and new
    Moon; and its alerts (an aurora likely from here, a bright comet). A space station's modules pass as one."""
    if not klu:
        return []
    out: list[dict] = []
    passes: dict[str, list[str]] = {}
    for it in (klu.get("tonight") or {}).get("items") or []:
        kind, at = it.get("kind"), _when(it.get("best_utc") or it.get("from_utc"))
        if at is None or at < now or not it.get("up", True):
            continue
        note = str(it.get("note") or "")
        if kind == "satellite":
            key = at.strftime("%H:%M")
            name = re.sub(r"\s*\(.*\)$", "", str(it.get("title", "")))    # "CSS (TIANHE-1)" -> "CSS"
            if name not in passes.setdefault(key, []):
                passes[key].append(name)
                out.append(item(at, now, "sky", f"{name} passes over, {it.get('best_alt', '?')}° up ({note})"))
            continue
        if kind in SKY_KINDS or (kind == "planet" and note) or (kind == "moon" and re.search(r"\b(full|new)\b",
                                                                                         str(it.get("title", "")))):
            out.append(item(at, now, "sky", str(it.get("title", "")) + (f" ({note})" if note else ""),
                            "warn" if it.get("alert") else "info"))
    for a in klu.get("alerts") or []:
        at = _when(a.get("when_utc")) or now
        out.append(item(max(at, now), now, "alert", str(a.get("title", "")), "warn"))
    return out


def news_items(klu: dict | None, now: datetime, limit: int = 4) -> list[dict]:
    """The newest astronomy headlines (NASA, ESA), a few days old at most."""
    out = []
    from .klu import news_time
    for n in (klu or {}).get("news") or []:
        if now - news_time(n) > timedelta(days=NEWS_DAYS):
            continue
        link = str(n.get("link") or "")
        out.append({"source": n.get("source", ""), "title": n.get("title", ""),
                    "link": link if link.startswith("https://") else ""})   # https only: it opens from the page
        if len(out) >= limit:
            break
    return out


def highlight_items(highlights: list[dict], now: datetime) -> list[dict]:
    """The featured events that came with the update: announced up to a month ahead, and while they last."""
    out = []
    for h in highlights or []:
        start, end = _when(h.get("from")), _when(h.get("to"))
        if start is None:
            continue
        end = end or start
        if start.tzinfo is None:
            start, end = start.replace(tzinfo=timezone.utc), end.replace(tzinfo=timezone.utc)
        if end < now or start - now > timedelta(days=HIGHLIGHT_AHEAD_DAYS):
            continue
        it = item(max(start, now), now, "highlight", "★ " + str(h.get("title", "")), "warn")
        day = str(h.get("from") or "")
        if len(day) == 10 and start > now:   # a date with no time (a meteor peak, a conjunction): shown as that date
            it["date"] = day
        src = str(h.get("source") or "")
        if src.startswith("https://"):   # where it came from (the ticker's outside news opens in a new tab)
            it["link"] = src
        out.append(it)
    return out


class Ticker:
    """The ticker's items: cheap to ask for; the crossings are refreshed in the background."""

    def __init__(self, traffic, site: Callable[[], tuple[float, float]], sequence: Callable[[], dict],
                 flip: Callable[[], dict], clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 klu: Callable[[], dict] | None = None, highlights: Callable[[], list[dict]] | None = None) -> None:
        self.traffic, self.site, self.sequence, self.flip, self.clock = traffic, site, sequence, flip, clock
        self.klu, self.highlights = klu, highlights   # Keep Looking Up's night and news; the update's highlights
        self._found: list[dict] = []
        self._checked: datetime | None = None
        self.note = ""
        self._sky: tuple[float, list[dict]] = (0.0, [])
        self._stop = threading.Event()

    def start(self) -> Ticker:
        threading.Thread(target=self._loop, name="ticker", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def refresh_crossings(self) -> None:
        tr = self.traffic
        s = tr.settings
        limit = MAX_SATS_COMPILED if satworker.compiled() else MAX_SATS
        too_many = s.satellites and len(getattr(tr, "_sat_names", []) or []) > limit
        if not (s.satellites or s.aircraft != "off"):
            self._found, self.note = [], "crossings: satellites and aircraft are both off"
            return
        if too_many:   # with too many satellites loaded, aircraft alone for the ticker
            found = tr.crossings(CROSS_AHEAD_S, satellites=False) if s.aircraft != "off" else []
            self.note = (f"crossings: aircraft only ({len(tr._sat_names)} satellites loaded is too many to check "  # noqa: SLF001
                         "every minute: choose fewer groups)")
        else:
            found = tr.crossings(CROSS_AHEAD_S)
            self.note = ""
        self._found, self._checked = found, self.clock()

    def _loop(self) -> None:
        while not self._stop.wait(0 if self._checked is None else CROSS_EVERY_S):
            try:
                self.refresh_crossings()
            except Exception as exc:  # noqa: BLE001 - the ticker never stops anything else
                log.info("ticker crossings: %s", exc)
                self._checked = self.clock()

    def items(self) -> dict:
        now = self.clock()
        out: list[dict] = []
        if self._checked is not None:
            out += crossings_items(self._found, self._checked, now)
        try:
            out += flip_item((self.flip() or {}).get("outlook"), now)
        except Exception:  # noqa: BLE001
            pass
        try:
            out += sequence_items(self.sequence(), now)
        except Exception:  # noqa: BLE001
            pass
        if time.monotonic() - self._sky[0] > 300:   # rises and sets move slowly: worked out every 5 minutes
            try:
                lat, lon = self.site()
                self._sky = (time.monotonic(), sky_items(now, lat, lon))
            except Exception:  # noqa: BLE001 - no site yet
                pass
        out += [dict(i, in_s=round((datetime.fromisoformat(i["at_utc"].replace("Z", "+00:00")) - now).total_seconds()))
                for i in self._sky[1]]
        news: list[dict] = []
        if self.klu is not None:
            try:
                k = self.klu()
                out += sky_items(k, now)
                news = news_items(k, now)
            except Exception as exc:  # noqa: BLE001 - the ticker never stops anything else
                log.info("ticker sky: %s", exc)
        if self.highlights is not None:
            try:
                out += highlight_items(self.highlights(), now)
            except Exception as exc:  # noqa: BLE001
                log.info("ticker highlights: %s", exc)
        out = sorted((i for i in out if i["in_s"] >= 0), key=lambda i: i["in_s"])
        return {"items": out[:16], "news": news, "note": self.note, "utc": _iso(now)}
