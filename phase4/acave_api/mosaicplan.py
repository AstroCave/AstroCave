"""Mosaics: panels on the sky, long campaigns, and each night's plan.

A mosaic here can gather, say, 80 hours over many nights, rather than shooting a fixed grid panel by panel
in one go. Here:

* the grid is laid on the sky with true gnomonic geometry from the camera's measured field and angle (from plate
  solves, not the nominal values), with 20-25 % overlap by default (only 150-200 px of overlap gives soft stars
  where the panels meet), or sized to a catalogue object;
* a mosaic is a campaign: a goal in hours, kept per panel and balanced, gathered over as many nights as it takes;
* each night's plan gives every half hour to the panel that is up (above the measured horizon and the minimum
  altitude) and furthest behind, so a short clear spell still goes to the right panel, and panels sinking into
  the trees are taken first; when the object is not up at all the campaign simply waits for its season;
* one filter, gain, offset, binning and exposure for the whole mosaic (a panel in another filter, such as
  a triband filter, does not match its neighbours);
* frames count as they are taken (a finished plan reports them); when every panel has its share, a processing job
  goes to the processing computer (tools/mosaic.py: stacking, MosaicByCoordinates, blending, the v6 finish).
"""

from __future__ import annotations

import json
import math
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from acave_devices.errors import ConfigError

from . import astro
from .camera import safe_name

BLOCK_MIN = 30           # the night is given out in blocks this long
OVERHEAD_S = 60.0        # a panel change: Go To, centring, guiding settling (per block)
MIN_ALT_DEG = 25.0
HORIZON_MARGIN_DEG = 2.0
MAX_PANELS = 49


# ---------------------------------------------------------------------------------------------------- geometry
def _deproject(xi_deg: float, eta_deg: float, ra0_h: float, dec0_deg: float) -> tuple[float, float]:
    """Standard coordinates (xi east, eta north, degrees) around (ra0, dec0) to RA (hours) and Dec (degrees)."""
    xi, eta = math.radians(xi_deg), math.radians(eta_deg)
    a0, d0 = math.radians(ra0_h * 15.0), math.radians(dec0_deg)
    den = math.cos(d0) - eta * math.sin(d0)
    ra = a0 + math.atan2(xi, den)
    dec = math.atan2(math.sin(d0) + eta * math.cos(d0), math.hypot(xi, den))
    return (math.degrees(ra) / 15.0) % 24.0, math.degrees(dec)


def _project(ra_h: float, dec_deg: float, ra0_h: float, dec0_deg: float) -> tuple[float, float]:
    """RA (hours) and Dec (degrees) to standard coordinates (xi east, eta north, degrees) around (ra0, dec0)."""
    a, d = math.radians(ra_h * 15.0), math.radians(dec_deg)
    a0, d0 = math.radians(ra0_h * 15.0), math.radians(dec0_deg)
    c = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(a - a0)
    xi = math.cos(d) * math.sin(a - a0) / c
    eta = (math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(a - a0)) / c
    return math.degrees(xi), math.degrees(eta)


OVERLAP_TIGHT, OVERLAP_GAP = 0.12, 0.05   # overlap left (fraction of the field): tight below, a gap risk below


def overlap_check(c: "Campaign", p: "Panel", ra_h: float, dec_deg: float, rotation_deg: float | None) -> dict:
    """How much overlap a panel still has with its neighbours, from where the centring solve found it: the offset
    from its planned centre along the frame's width and height and the camera angle's error each eat into it."""
    xi, eta = _project(ra_h, dec_deg, p.ra_hours, p.dec_deg)
    r = math.radians(c.angle_deg)
    # the frame's own x (width) and y (height) from xi/eta, the inverse of Framing's convention (panel_centres)
    dx, dy = xi * math.cos(r) + eta * math.sin(r), xi * math.sin(r) - eta * math.cos(r)
    drot = None
    if rotation_deg is not None:
        drot = (rotation_deg - c.angle_deg + 90.0) % 180.0 - 90.0   # a frame turned 180 deg covers the same sky
    turn = abs(math.sin(math.radians(drot))) if drot is not None else 0.0
    left = []
    if c.cols > 1:
        left.append(c.overlap - abs(dx) / c.field_w_deg - turn * (c.field_h_deg / 2) / c.field_w_deg)
    if c.rows > 1:
        left.append(c.overlap - abs(dy) / c.field_h_deg - turn * (c.field_w_deg / 2) / c.field_h_deg)
    worst = min(left) if left else c.overlap
    verdict = "gap risk" if worst < OVERLAP_GAP else "tight" if worst < OVERLAP_TIGHT else "ok"
    return {"offset_arcmin": [round(dx * 60, 1), round(dy * 60, 1)],
            "angle_error_deg": round(drot, 1) if drot is not None else None,
            "overlap_left": round(max(worst, -1.0), 3), "verdict": verdict}


def panel_centres(ra_h: float, dec_deg: float, rows: int, cols: int, field_w_deg: float, field_h_deg: float,
                  overlap: float = 0.22, angle_deg: float = 0.0, style: str = "rc") -> list[dict]:
    """The panels' centres, the grid lined up with the camera's frame. ``angle_deg`` is the plate solver's rotation,
    the same number the Framing view and the Rotator section show; a position (x along the frame's width, y along
    its height) lies on the sky at xi = x cos r + y sin r (east), eta = x sin r - y cos r (north), exactly as the
    Framing view draws the frame, so the panels it draws are the panels shot. Panels are named "row-col"; at angle
    0, row 1 is the southern row and column 1 the western column. Overlap is a fraction of the field each way.
    Names are "R1C2" (row 1, column 2: unambiguous and they sort); ``style="dash"`` gives the old "1-2"."""
    if not (1 <= rows <= 7 and 1 <= cols <= 7) or rows * cols > MAX_PANELS:
        raise ConfigError("a mosaic is 1-7 rows by 1-7 columns")
    if not 0.05 <= overlap <= 0.5:
        raise ConfigError("overlap 5-50 %")
    if not (0.05 < field_w_deg < 20 and 0.05 < field_h_deg < 20):
        raise ConfigError("the camera's field must be known (a plate solve measures it)")
    th = math.radians(angle_deg)
    cs, sn = math.cos(th), math.sin(th)
    sx, sy = field_w_deg * (1 - overlap), field_h_deg * (1 - overlap)
    out = []
    for r in range(rows):
        for c in range(cols):
            x = (c - (cols - 1) / 2) * sx           # along the frame's width
            y = -(r - (rows - 1) / 2) * sy          # along its height (rows climb north at angle 0)
            xi = x * cs + y * sn
            eta = x * sn - y * cs
            ra, dec = _deproject(xi, eta, ra_h, dec_deg)
            out.append({"name": f"R{r + 1}C{c + 1}" if style == "rc" else f"{r + 1}-{c + 1}", "row": r + 1, "col": c + 1,
                        "ra_hours": round(ra, 6),
                        "dec_deg": round(dec, 5)})
    return out


def grid_for(size_w_deg: float, size_h_deg: float, field_w_deg: float, field_h_deg: float,
             overlap: float = 0.22, margin: float = 0.10) -> tuple[int, int]:
    """Rows and columns that cover an object ``size_w`` x ``size_h`` (in the picture's directions) with a margin."""
    need_w, need_h = size_w_deg * (1 + margin), size_h_deg * (1 + margin)
    cols = 1 if need_w <= field_w_deg else 1 + math.ceil((need_w - field_w_deg) / (field_w_deg * (1 - overlap)))
    rows = 1 if need_h <= field_h_deg else 1 + math.ceil((need_h - field_h_deg) / (field_h_deg * (1 - overlap)))
    return min(rows, 7), min(cols, 7)


# ---------------------------------------------------------------------------------------------------- campaigns
@dataclass
class Panel:
    name: str
    ra_hours: float
    dec_deg: float
    row: int = 1
    col: int = 1
    frames: int = 0
    seconds: float = 0.0
    check: dict = field(default_factory=dict)   # the overlap check from the last centring solve
    # never two filters in one stack: seconds per wheel slot ("" = none).
    # Each filter is its own stack: the mosaic's filter under the panel's own name, a Moon filter under
    # "<mosaic> <filter> <panel>" in "Mosaic <mosaic> <filter>" (for example a narrowband filter's panels).
    filter_s: dict = field(default_factory=dict)
    scanned: bool = False   # its frames on disk read once for their filters (panels shot before filters were recorded)


@dataclass
class Campaign:
    id: str
    name: str
    ra_hours: float
    dec_deg: float
    rows: int
    cols: int
    overlap: float
    angle_deg: float
    field_w_deg: float
    field_h_deg: float
    goal_hours: float
    exposure_s: float
    filter: int | None = None
    # a narrowband filter works well for nebulae when the Moon is out: the slot and exposure
    # for blocks with a bright Moon up. None: the caller's default (the rig's narrowband slot for a nebula mosaic).
    moon_filter: int | None = None
    moon_exposure_s: float | None = None
    gain: int | None = None
    offset: int | None = None
    binning: int = 1
    min_alt_deg: float = MIN_ALT_DEG
    panels: list[Panel] = field(default_factory=list)
    state: str = "active"            # active | paused | done
    priority: int = 0                # 1 first: the night goes to the first mosaic that is up
    folder: str = ""                 # "Mosaic <name>": its panels' frames in Autorun/Light/<folder>/ ("" for older campaigns)
    created: float = 0.0
    finished: float = 0.0
    log: list[str] = field(default_factory=list)

    def panel_name(self, p: Panel) -> str:
        return f"{self.name} {p.name}"

    def variant_name(self, p: Panel, label: str) -> str:
        """A panel's stack in another filter: "Orion Constellation Ha R6C1"."""
        return f"{self.name} {label} {p.name}"

    def variant_dir(self, p: Panel, label: str) -> str:
        folder = f"{self.folder} {label}" if self.folder else ""
        return "/".join(["Autorun", "Light"] + ([folder] if folder else []) + [self.variant_name(p, label)])

    def panel_dir(self, p: Panel) -> str:
        """Where the panel's frames are, from the data folder (what the processing computer fetches)."""
        return "/".join(["Autorun", "Light"] + ([self.folder] if self.folder else []) + [self.panel_name(p)])

    @property
    def per_panel_s(self) -> float:
        return self.goal_hours * 3600.0 / max(1, len(self.panels))

    def summary(self) -> dict:
        done = sum(p.seconds for p in self.panels)
        d = asdict(self)
        d.update(hours_done=round(done / 3600, 2), hours_left=round(max(0.0, self.goal_hours - done / 3600), 2),
                 # seams show every bit of vignetting and dust; flats matter more for a mosaic
                 flats_reminder=("take flats before the camera, focus or rotator are moved: every seam of a mosaic "
                                 "shows vignetting and dust" if done > 0 and self.state != "done" else ""),
                 fraction=round(min(1.0, done / max(1.0, self.goal_hours * 3600)), 3),
                 panel_names=[self.panel_name(p) for p in self.panels],
                 panel_dirs=[self.panel_dir(p) for p in self.panels])
        return d


class Mosaics:
    def __init__(self, state_dir: Path, site: Callable[[], tuple[float, float] | None],
                 horizon_alt: Callable[[float], float] | None = None, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(state_dir) / "mosaics.json"
        self.site, self.horizon_alt, self.clock = site, horizon_alt, clock
        self._lock = threading.Lock()
        self.campaigns: list[Campaign] = []
        self.on_complete: Callable[[dict], None] | None = None   # a finished campaign: the processing job
        try:
            raw = self.path.read_text()
        except OSError:
            raw = ""
        if raw:
            try:
                for c in json.loads(raw).get("campaigns") or []:
                    panels = [Panel(**p) for p in c.pop("panels", [])]
                    self.campaigns.append(Campaign(**{k: v for k, v in c.items() if k in Campaign.__annotations__}, panels=panels))
                self._renumber()
            except (ValueError, TypeError, AttributeError):
                # never overwrite a record we could not read: kept aside for a look
                self.campaigns = []
                self.path.replace(self.path.with_name(f"mosaics.bad-{int(time.time())}.json"))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"campaigns": [asdict(c) for c in self.campaigns]}, indent=1))
        tmp.replace(self.path)

    def _renumber(self) -> None:
        """Priorities 1, 2, 3 ... in their order (records from before priorities: in the order they were made)."""
        order = sorted(self.campaigns, key=lambda c: (c.priority or 10**6, c.created))
        for i, c in enumerate(order, 1):
            c.priority = i

    def _ordered(self) -> list[Campaign]:
        """In progress, then planned, then paused (each by priority), then finished (newest first)."""
        rank = lambda c: (0 if c.state == "active" and any(p.seconds for p in c.panels) else 1 if c.state == "active"
                          else 2 if c.state == "paused" else 3)
        live = sorted((c for c in self.campaigns if c.state != "done"), key=lambda c: (rank(c), c.priority))
        done = sorted((c for c in self.campaigns if c.state == "done"), key=lambda c: -(c.finished or 0))
        return live + done

    def move(self, cid: str, step: int) -> dict:
        """Up (-1) or down (+1) one place in the priority order."""
        with self._lock:
            order = sorted(self.campaigns, key=lambda c: c.priority)
            c = self._get(cid)
            i = order.index(c)
            j = max(0, min(len(order) - 1, i + (1 if step > 0 else -1)))
            order.insert(j, order.pop(i))
            for k, x in enumerate(order, 1):
                x.priority = k
            self._save()
            return c.summary()

    def _get(self, cid: str) -> Campaign:
        for c in self.campaigns:
            if c.id == cid:
                return c
        raise KeyError(cid)

    def status(self) -> dict:
        with self._lock:
            return {"campaigns": [c.summary() for c in self._ordered()]}

    def preview(self, d: dict) -> dict:
        """The panels a set of choices gives, without keeping anything (the page draws them)."""
        for k in ("ra_hours", "dec_deg", "field_w_deg", "field_h_deg"):
            if d.get(k) is None:
                raise ConfigError(f"mosaic: {k} is needed")
        rows, cols = int(d.get("rows") or 0), int(d.get("cols") or 0)
        fw, fh, ov = float(d["field_w_deg"]), float(d["field_h_deg"]), float(d.get("overlap", 0.22))
        if not rows or not cols:
            if d.get("size_w_deg") is None:
                raise ConfigError("give rows and columns, or the object's size")
            rows, cols = grid_for(float(d["size_w_deg"]), float(d.get("size_h_deg") or d["size_w_deg"]), fw, fh, ov)
        panels = panel_centres(float(d["ra_hours"]), float(d["dec_deg"]), rows, cols, fw, fh, ov, float(d.get("angle_deg") or 0))
        return {"rows": rows, "cols": cols, "panels": panels, "ra_hours": float(d["ra_hours"]), "dec_deg": float(d["dec_deg"]),
                "total_w_deg": round(fw * (cols - (cols - 1) * ov), 3), "total_h_deg": round(fh * (rows - (rows - 1) * ov), 3)}

    def create(self, d: dict) -> dict:
        # the name exactly as the sequence keeps it (otherwise "Heart & Soul" could be saved as "Heart  Soul", and
        # no frame would ever be counted to the campaign)
        name = safe_name(str(d.get("name") or ""))[:40].strip()
        if not name:
            raise ConfigError("a mosaic needs a name")
        goal, exp = float(d.get("goal_hours") or 0), float(d.get("exposure_s") or 0)
        if not 0.25 <= goal <= 1000:
            raise ConfigError("goal 0.25-1000 hours")
        if not 1 <= exp <= 1800:
            raise ConfigError("exposure 1-1800 s")
        pv = self.preview(d)
        with self._lock:
            if any(c.name == name and c.state != "done" for c in self.campaigns):
                raise ConfigError(f"a mosaic called {name!r} is under way already")
            c = Campaign(id=secrets.token_hex(5), name=name, ra_hours=float(d["ra_hours"]), dec_deg=float(d["dec_deg"]),
                         rows=pv["rows"], cols=pv["cols"], overlap=float(d.get("overlap", 0.22)),
                         angle_deg=float(d.get("angle_deg") or 0), field_w_deg=float(d["field_w_deg"]),
                         field_h_deg=float(d["field_h_deg"]), goal_hours=goal, exposure_s=exp,
                         filter=d.get("filter"), gain=d.get("gain"), offset=d.get("offset"),
                         binning=int(d.get("binning") or 1), min_alt_deg=float(d.get("min_alt_deg") or MIN_ALT_DEG),
                         panels=[Panel(**p) for p in pv["panels"]], created=self.clock(),
                         priority=max((x.priority for x in self.campaigns), default=0) + 1, folder=f"Mosaic {name}")
            c.log.append(f"{c.rows} x {c.cols} panels, {goal:g} h at {exp:g} s ({c.per_panel_s / 3600:.1f} h a panel)")
            self.campaigns.append(c)
            self._save()
            return c.summary()

    def set_state(self, cid: str, state: str) -> dict:
        if state not in ("active", "paused"):
            raise ConfigError("state: active or paused")
        with self._lock:
            c = self._get(cid)
            if c.state == "done":
                raise ConfigError("the mosaic is finished")
            c.state = state
            c.log.append(state)
            self._save()
            return c.summary()

    def delete(self, cid: str) -> None:
        with self._lock:
            self.campaigns.remove(self._get(cid))
            self._renumber()
            self._save()

    # ------------------------------------------------------------------ tonight
    def _visible(self, c: Campaign, p: Panel, t: datetime, lat: float, lon: float) -> float | None:
        """The panel's altitude at ``t`` if it can be imaged then (above the minimum and the horizon), else None."""
        alt, az = astro.altaz_j2000(p.ra_hours, p.dec_deg, t, lat, lon)
        floor = c.min_alt_deg
        if self.horizon_alt is not None:
            floor = max(floor, self.horizon_alt(az) + HORIZON_MARGIN_DEG)
        return alt if alt >= floor else None

    def tonight(self, cid: str, start: datetime, end: datetime) -> dict:
        """Tonight's plan for one campaign (see ``tonight_all``)."""
        c = self._get(cid)
        if c.state != "active":
            raise ConfigError(f"the mosaic is {c.state}")
        return self.tonight_all(start, end, [c])

    def tonight_all(self, start: datetime, end: datetime, only: list[Campaign] | None = None,
                    moon_bright: Callable[[datetime], bool] | None = None,
                    moon_slot: Callable[["Campaign"], tuple[int, float, str] | None] | None = None) -> dict:
        """Tonight's plan from ``start`` to ``end`` (UTC), in blocks of BLOCK_MIN minutes. Each block goes to the
        first mosaic in priority order that has a panel up for the whole block and still short of its share
        (several mosaics in one night, e.g. one in the evening and another after midnight); within it,
        to the panel furthest behind (then the lowest, which sets first). Neighbouring blocks of the same panel
        are joined. Every panel's frames go to its mosaic's own folder.

        A narrowband filter works well when the Moon is out, and a stack never mixes two filters:
        ``moon_bright(t)``: a bright Moon is up at ``t``; ``moon_slot(c)``: the (slot, exposure, label) a campaign
        uses then (None: it keeps its own filter). A block with the Moon up goes to the panel furthest behind in the
        Moon filter, as its own stack: "<mosaic> <label> <panel>" in "Mosaic <mosaic> <label>" (for example
        narrowband panels); the mosaic's own filter keeps the panel's own name. A stack never gets a second filter."""
        site = self.site()
        if site is None:
            raise ConfigError("the site's position is not known")
        lat, lon = site
        if end <= start:
            raise ConfigError("the night has no time left")
        camps = only if only is not None else sorted((c for c in self.campaigns if c.state == "active"),
                                                     key=lambda c: c.priority)
        # frames still wanted per panel, carried through the night (counted per block, a panel could
        # be planned past its goal); a block must hold the change-over and at least one frame
        # seconds still wanted per panel and filter, carried through the night (counted per block, a
        # panel could be planned past its goal); a block must hold the change-over and at least one frame. The Moon
        # filter's stack of a panel has the same share as the mosaic's own.
        def done_in(c: Campaign, p: Panel, slot: int | None) -> float:
            if slot == c.filter or slot is None:
                return p.seconds
            return float((p.filter_s or {}).get(str(slot), 0.0))
        want: dict[tuple, float] = {}
        blocks: list[list] = []          # [campaign, panel, start, end, frames, slot, exposure, label]
        usable = BLOCK_MIN * 60 - OVERHEAD_S
        t = start
        while t < end:
            t2 = min(end, t + timedelta(minutes=BLOCK_MIN))
            mid = t + (t2 - t) / 2
            moon = moon_bright is not None and any(moon_bright(x) for x in (t, mid, t2))
            for c in camps:
                ms = moon_slot(c) if (moon and moon_slot is not None) else None
                slot, exp, label = (int(ms[0]), float(ms[1]), str(ms[2])) if ms else (c.filter, c.exposure_s, "")
                fits = int(((t2 - t).total_seconds() - OVERHEAD_S) // exp)
                if fits < 1:
                    continue
                best = None
                for p in c.panels:
                    k = (c.id, p.name, slot)
                    if k not in want:
                        want[k] = max(0.0, c.per_panel_s - done_in(c, p, slot))
                    if want[k] <= 0:
                        continue
                    # up for the whole block: at its start, middle and end (otherwise a rising panel can be skipped at its Go To)
                    alts = [self._visible(c, p, x, lat, lon) for x in (t, mid, t2)]
                    if any(a is None for a in alts):
                        continue
                    key = (round(want[k] / usable), -alts[1])   # furthest behind, then lowest
                    if best is None or key > best[0]:
                        best = (key, p)
                if best is None:
                    continue
                p = best[1]
                k = (c.id, p.name, slot)
                n = min(fits, math.ceil(want[k] / exp))
                want[k] -= n * exp
                if blocks and blocks[-1][1] is p and blocks[-1][3] == t and blocks[-1][5] == slot:
                    blocks[-1][3], blocks[-1][4] = t2, blocks[-1][4] + n
                else:
                    blocks.append([c, p, t, t2, n, slot, exp, label])
                break
            t = t2
        targets, per = [], {}
        for c, p, a, b, n, slot, exp, label in blocks:
            targets.append({"name": c.variant_name(p, label) if label else c.panel_name(p),
                            "group": (f"{c.folder} {label}" if c.folder else "") if label else c.folder,
                            "ra_hours": p.ra_hours, "dec_deg": p.dec_deg,
                            "center": True, "min_alt_deg": c.min_alt_deg, "end_utc": b.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "purpose": "Image",
                            "rows": [{"kind": "light", "filter": slot, "exposure_s": exp,
                                      "count": n, "gain": c.gain, "offset": c.offset, "binning": c.binning}]})
            if not label:
                per[c.id] = per.get(c.id, 0.0) + n * exp / 3600
        mosaics = []
        for c in camps:
            left = c.goal_hours - sum(p.seconds for p in c.panels) / 3600
            h = per.get(c.id, 0.0)
            mosaics.append({"id": c.id, "name": c.name, "hours_tonight": round(h, 2), "hours_left": round(max(0.0, left), 2),
                            "nights_left": math.ceil(left / h) if h > 0.05 else None})
        one = camps[0] if len(camps) == 1 else None
        hours_tonight = sum(per.values())
        return {"plan": {"name": f"Mosaic {one.name}" if one else "Mosaics tonight", "targets": targets,
                         "options": {"guide": True, "dither_every": 3,
                                     # no start in daylight: the plan waits for the dark
                                     "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     "end_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ")}},
                "hours_tonight": round(hours_tonight, 2), "mosaics": mosaics,
                "hours_left": mosaics[0]["hours_left"] if one else round(sum(m["hours_left"] for m in mosaics), 2),
                "nights_left": mosaics[0]["nights_left"] if one else None,
                "note": "" if targets else ("no panel is up tonight above the horizon and the minimum altitude: "
                                            "the mosaic waits for its season" if one else
                                            "no mosaic has a panel up tonight above the horizon and the minimum altitude")}

    def backfill_filters(self, scan: Callable[["Campaign", Panel], dict]) -> int:
        """Panels never read for their filters (shot before filters were recorded): ``scan(c, p)`` gives {slot: seconds} from
        the frames on disk, the panel's own stack and its other-filter stacks. Returns how many panels got some."""
        n, changed = 0, False
        with self._lock:
            for c in self.campaigns:
                for p in c.panels:
                    if p.scanned:
                        continue
                    try:
                        got = scan(c, p) or {}
                    except Exception:  # noqa: BLE001 - unreadable frames: tried again next time
                        continue
                    p.scanned = changed = True
                    if got:
                        p.filter_s = {str(k): float(v) for k, v in got.items()}
                        n += 1
            if changed:
                self._save()
        return n

    def up_tonight(self, start: datetime, end: datetime) -> dict[str, float]:
        """Hours tonight each unfinished mosaic has some panel up (on its own, before sharing the night)."""
        site = self.site()
        if site is None or end <= start:
            return {}
        lat, lon = site
        out = {}
        with self._lock:
            for c in self.campaigns:
                if c.state == "done":
                    continue
                n, t = 0, start
                while t < end:
                    t2 = min(end, t + timedelta(minutes=BLOCK_MIN))
                    if any(self._visible(c, p, t + (t2 - t) / 2, lat, lon) is not None for p in c.panels):
                        n += (t2 - t).total_seconds()
                    t = t2
                out[c.id] = round(n / 3600, 1)
        return out

    # ------------------------------------------------------------------ progress
    def centred(self, name: str, result: dict) -> str:
        """A plan centred a target: when it is a panel of a campaign, the overlap left with its neighbours is
        worked out from the solve and kept on the panel; a warning for the plan log ("" when fine or not a panel)."""
        if not result or result.get("ra_hours") is None:
            return ""
        with self._lock:
            for c in self.campaigns:
                for p in c.panels:
                    if c.panel_name(p) != name:
                        continue
                    chk = overlap_check(c, p, float(result["ra_hours"]), float(result["dec_deg"]),
                                        result.get("rotation_deg"))
                    chk["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))
                    p.check = chk
                    self._save()
                    if chk["verdict"] == "ok":
                        return ""
                    why = (f"{chk['offset_arcmin'][0]:+.1f}' x {chk['offset_arcmin'][1]:+.1f}' off its planned centre"
                           + (f", camera angle {chk['angle_error_deg']:+.1f} deg off" if chk["angle_error_deg"] is not None else ""))
                    left = f"{chk['overlap_left'] * 100:.0f} %"
                    if chk["verdict"] == "gap risk":
                        return (f"mosaic {c.name}: panel {p.name} is {why}: only {left} overlap left with its "
                                f"neighbours (planned {c.overlap * 100:.0f} %): the finished mosaic may have a gap. "
                                f"Check the centring (and the rotator angle) before the next night.")
                    return (f"mosaic {c.name}: panel {p.name} is {why}: {left} overlap left (planned "
                            f"{c.overlap * 100:.0f} %): tight but should join")
        return ""

    def record(self, imaged: dict) -> list[dict]:
        """A finished plan's frames ({target name: {"frames": n}}): counted to their panels; a campaign that
        reaches its goal is done and handed on (``on_complete``)."""
        finished = []
        with self._lock:
            own = {c.panel_name(p) for c in self.campaigns for p in c.panels}   # never another mosaic's panel
            for c in self.campaigns:
                if c.state == "done":
                    continue
                changed = False
                for p in c.panels:
                    # a panel's stack in another filter ("<mosaic> <label> <panel>") counts to that filter
                    for name, info in imaged.items():
                        if name in own or not (name.startswith(c.name + " ") and name.endswith(" " + p.name)):
                            continue
                        label = name[len(c.name) + 1:-len(p.name) - 1]
                        if not label or " " in label:
                            continue
                        if int(info.get("frames") or 0) > 0:
                            p.filter_s = dict(p.filter_s or {})
                            for k, v in (info.get("filters") or {}).items():
                                p.filter_s[str(k)] = p.filter_s.get(str(k), 0.0) + float(v)
                            changed = True
                    info = imaged.get(c.panel_name(p))
                    if info and int(info.get("frames") or 0) > 0:
                        n = int(info["frames"])
                        p.frames += n
                        # the plan's own seconds and filters when it reports them (a Moon block's 300 s
                        # narrowband frames); older reports: the campaign's exposure and filter
                        sec = float(info.get("seconds") or n * c.exposure_s)
                        p.seconds += sec
                        fs = info.get("filters") or {"" if c.filter is None else str(c.filter): sec}
                        p.filter_s = dict(p.filter_s or {})
                        for k, v in fs.items():
                            p.filter_s[str(k)] = p.filter_s.get(str(k), 0.0) + float(v)
                        changed = True
                if not changed:
                    continue
                if all(p.seconds >= c.per_panel_s for p in c.panels):
                    c.state, c.finished = "done", self.clock()
                    c.log.append(f"goal reached: {c.goal_hours:g} h")
                    finished.append(c.summary())
                self._save()
        for s in finished:
            if self.on_complete is not None:
                self.on_complete(s)
        return finished
