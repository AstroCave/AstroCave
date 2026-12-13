"""The blink viewer of a transient search: every night of an object, stacked, to check by eye, with a coordinate
grid under the pointer for anything of interest.

Every searched night, aligned to the reference and matched in brightness exactly as the search compared it, plus the
reference itself, shown one at a time with ONE stretch for all (so a change is a change, not a different stretch).
The pictures are plain: nothing is drawn into them. The RA/Dec grid, the sources the search listed and the points
the user marks are overlays that can be switched off. Hovering shows RA/Dec (from the reference's plate solve, as a
grid of solved points interpolated, so its distortion terms are kept) and the reference pixel.

One self-contained page (blink.html): the pictures are JPEGs inside it, kept under MAX_BYTES in all.
"""

from __future__ import annotations

import base64
import html
import json
import math

import cv2
import numpy as np

MAX_W = 2400            # pictures this wide at most (the reference's 6240 px shown at about 0.4)
MAX_BYTES = 20e6        # the page's pictures, all nights together (sent to the rig in one request)
GRID_N = (25, 17)
SKY_BOX = 32           # a night's sky matched to the reference's over squares this big       # solved points across and down, for the coordinates under the pointer


def _jpeg(img8: np.ndarray, q: int) -> bytes:
    ok, b = cv2.imencode(".jpg", img8, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("could not encode a picture")
    return b.tobytes()


def _nice(step_deg: float) -> float:
    """A round grid spacing (arcminutes or degrees) near step_deg."""
    for s in (1 / 60, 2 / 60, 5 / 60, 10 / 60, 15 / 60, 20 / 60, 30 / 60, 1, 2, 5, 10):
        if s >= step_deg:
            return s
    return 10.0


class Blink:
    def __init__(self, ref_bg: np.ndarray, sm, target: str, reference: str):
        self.h, self.w = ref_bg.shape
        self.k = min(1.0, MAX_W / self.w)
        self.size = (max(1, int(round(self.w * self.k))), max(1, int(round(self.h * self.k))))
        v = np.nan_to_num(ref_bg)[::4, ::4]
        # one stretch for every night: the sky at black, the bright stars near white, asinh between
        self.lo = float(np.percentile(v, 30))
        self.hi = float(np.percentile(v, 99.85))
        self.sm, self.target, self.reference = sm, target, reference
        self.frames: list[dict] = []   # {"name", "label", "img8"}
        self.ref = np.nan_to_num(ref_bg).astype(np.float32)
        self.add(reference, ref_bg, "the reference")

    def picture(self, img: np.ndarray) -> np.ndarray:
        small = cv2.resize(np.nan_to_num(img).astype(np.float32), self.size, interpolation=cv2.INTER_AREA)
        span = max(self.hi - self.lo, 1e-6)
        x = np.clip((small - self.lo) / span, 0, None)
        v = np.arcsinh(x * 12.0) / np.arcsinh(12.0)
        return (np.clip(v, 0, 1) * 255).astype(np.uint8)

    def add(self, name: str, img: np.ndarray, label: str) -> None:
        if len(self.frames) and getattr(self, "ref", None) is not None and np.shape(img) == self.ref.shape:
            img = self.sky_as_reference(img)
        self.frames.append({"name": name, "label": label, "img8": self.picture(img)})

    def sky_as_reference(self, img: np.ndarray) -> np.ndarray:
        """A clean background (M 51: blotchy grey sky, a sky level that jumps
        from night to night, the uncovered corner black). A night's sky is made the reference's: its difference from
        the reference, smoothed over SKY_BOX-pixel squares (a median, so stars, a galaxy present in both, and a
        new point source do not move it), is taken away. Only the picture changes, never what the search measured;
        where the night has no cover the plain sky stands in."""
        a = np.asarray(img, np.float32)
        ok = np.isfinite(a) & (a != 0)
        if ok.mean() < 0.2:
            return np.where(ok, a, 0).astype(np.float32)
        d = np.where(ok, a - self.ref, np.nan)
        b = SKY_BOX
        th, tw = max(d.shape[0] // b, 1), max(d.shape[1] // b, 1)
        t = d[:th * b, :tw * b].reshape(th, b, tw, b).transpose(0, 2, 1, 3).reshape(th, tw, -1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                small = np.nanmedian(t, axis=2)
                few = np.sum(np.isfinite(t), axis=2) < b * b // 4
        small[few] = np.nan
        if np.isnan(small).all():
            return np.where(ok, a, 0).astype(np.float32)
        small = np.where(np.isnan(small), np.nanmedian(small), small).astype(np.float32)
        small = cv2.medianBlur(small, 3) if min(small.shape) >= 3 else small
        bg = cv2.resize(small, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.where(ok, a - bg, 0).astype(np.float32)

    # ---------------------------------------------------------------------------------------- sky
    def grid(self) -> dict:
        """RA/Dec at GRID_N points over the full-size reference (x, y in reference pixels)."""
        nx, ny = GRID_N
        xs = np.linspace(0, self.w - 1, nx)
        ys = np.linspace(0, self.h - 1, ny)
        ra, dec = [], []
        for y in ys:
            r_row, d_row = [], []
            for x in xs:
                r, d = self.sm.to_sky(float(x), float(y))
                r_row.append(round(r, 6)); d_row.append(round(d, 6))
            ra.append(r_row); dec.append(d_row)
        return {"xs": [round(float(x), 2) for x in xs], "ys": [round(float(y), 2) for y in ys], "ra": ra, "dec": dec}

    def lines(self, g: dict) -> list[dict]:
        """RA and Dec lines across the field, as polylines in reference pixels, for the grid overlay."""
        ra = np.array(g["ra"]); dec = np.array(g["dec"])
        ra_u = np.unwrap(np.radians(ra.ravel())).reshape(ra.shape)
        ra_lo, ra_hi = math.degrees(ra_u.min()), math.degrees(ra_u.max())
        d_lo, d_hi = float(dec.min()), float(dec.max())
        dstep = _nice((d_hi - d_lo) / 6)
        cosd = max(0.05, math.cos(math.radians((d_lo + d_hi) / 2)))
        rstep = _nice((ra_hi - ra_lo) * cosd / 6) / cosd
        # RA steps in time: round to whole seconds/minutes of time
        rs_time = rstep * 240   # seconds of time
        for t in (5, 10, 15, 20, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600):
            if t >= rs_time:
                rstep = t / 240; break
        out = []

        def trace(points, label, kind):
            seg, segs = [], []
            for ra_, de_ in points:
                try:
                    x, y = self.sm.to_pixel(ra_ % 360, de_)
                except Exception:  # noqa: BLE001 - off the projection
                    x = y = float("nan")
                if np.isfinite(x) and -0.05 * self.w <= x <= 1.05 * self.w and -0.05 * self.h <= y <= 1.05 * self.h:
                    seg.append([round(x, 1), round(y, 1)])
                elif seg:
                    segs.append(seg); seg = []
            if seg:
                segs.append(seg)
            for s in segs:
                if len(s) >= 2:
                    out.append({"kind": kind, "label": label, "pts": s})

        d0 = math.floor(d_lo / dstep) * dstep
        for i in range(int((d_hi - d0) / dstep) + 2):
            de_ = d0 + i * dstep
            if d_lo - dstep <= de_ <= d_hi + dstep:
                pts = [(ra_lo + (ra_hi - ra_lo) * t / 80, de_) for t in range(-4, 85)]
                trace(pts, fmt_dec(de_, short=True), "dec")
        r0 = math.floor(ra_lo / rstep) * rstep
        for i in range(int((ra_hi - r0) / rstep) + 2):
            ra_ = r0 + i * rstep
            if ra_lo - rstep <= ra_ <= ra_hi + rstep:
                pts = [(ra_, d_lo + (d_hi - d_lo) * t / 80) for t in range(-4, 85)]
                trace(pts, fmt_ra(ra_ % 360, short=True), "ra")
        return out

    # ---------------------------------------------------------------------------------------- page
    def jumps(self, points: list[dict]) -> list[dict]:
        """The jump-to-spot list: points to go to on this picture, each
        {"label", "ra", "dec", "note"}: the dismissed ones and earlier searches' finds. Those off the picture left out."""
        out = []
        for p in points:
            try:
                x, y = self.sm.to_pixel(float(p["ra"]), float(p["dec"]))
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= x < self.w and 0 <= y < self.h:
                out.append({"label": str(p.get("label", ""))[:80], "x": round(float(x), 1), "y": round(float(y), 1),
                            "note": str(p.get("note", ""))[:160]})
        return out

    def build(self, sources: list[dict], nights_info: dict, hidden: list | None = None, tracks: list | None = None,
              advice: dict | None = None, jumps: list | None = None) -> str:
        g = self.grid()
        q = 85
        while True:
            pics = [base64.b64encode(_jpeg(f["img8"], q)).decode() for f in self.frames]
            if sum(len(p) for p in pics) <= MAX_BYTES or q <= 50:
                break
            q -= 10
        # a blink for each night, to see the timeline (blinking over several nights is how a nova is
        # found): the nights in date order, the reference
        # among them where it falls
        frames = sorted(({"name": f["name"], "label": f["label"], "src": "data:image/jpeg;base64," + p}
                         for f, p in zip(self.frames, pics)), key=lambda f: f["name"])
        ref_i = next(i for i, f in enumerate(frames) if f["name"] == self.reference)
        srcs = [{"x": s["x"], "y": s["y"], "ra": s["ra"], "dec": s["dec"], "nights": s["nights"], "rank": s.get("rank"),
                 "moving": s.get("moving"), "known": s.get("identified") is True,
                 "poor": s.get("poor_only"), "name": ((s.get("known") or [{}])[0] or {}).get("name", ""),
                 "flags": s.get("flags") or [], "track": s.get("track"),
                 "hist": ((s.get("history") or {}).get("summary") or ""), "aladin": ((s.get("history") or {}).get("aladin") or ""),
                 "survey": ((s.get("history") or {}).get("picture") or ""),
                 "fc": ((s.get("frames_check") or {}).get("verdict") or ""), "rb": s.get("real_score")} for s in sources]
        data = {"target": self.target, "reference": self.reference, "ref": ref_i, "w": self.w, "h": self.h, "k": self.k,
                "grid": g, "lines": self.lines(g), "frames": [{k: v for k, v in f.items() if k != "src"} for f in frames],
                "sources": srcs, "nights": nights_info, "quality": q, "hidden": sorted(hidden or []),
                "tracks": tracks or [], "jumps": self.jumps(jumps or [])}
        imgs = "\n".join(f'<img id="f{i}" src="{f["src"]}" alt="{html.escape(f["name"])}" hidden>'
                         for i, f in enumerate(frames))
        # the search's advisor notes on the page
        from . import advisor as _adv
        box = ""
        if advice:
            box = ('<details id="advbox" open><summary><b>Advisor</b> <span class="sub">' + html.escape(advice.get("summary", ""))
                   + "</span></summary>" + _adv.html_box({k: v for k, v in advice.items() if k != "summary"}, html.escape)
                   .replace('<p class="eyebrow">Advisor</p><h2>Advisor notes</h2>', "") + "</details>")
        return PAGE.replace("__TITLE__", html.escape(f"Blink: {self.target}")).replace("__ADVICE__", box) \
                   .replace("__IMGS__", imgs).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))


def fmt_ra(ra: float, short: bool = False) -> str:
    t = (ra % 360) / 15
    h = int(t); m = int((t - h) * 60); s = ((t - h) * 60 - m) * 60
    return f"{h:02d}h{m:02d}m" + ("" if short and s < 0.5 else f"{s:04.1f}s")


def fmt_dec(dec: float, short: bool = False) -> str:
    sg = "-" if dec < 0 else "+"
    a = abs(dec); d = int(a); m = int((a - d) * 60); s = ((a - d) * 60 - m) * 60
    return f"{sg}{d:02d}°{m:02d}′" + ("" if short and s < 0.5 else f"{s:04.1f}″")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#0b0d12; --panel:#151922; --fg:#e6e8ee; --dim:#9aa3b2; --accent:#7cc4ff; --warn:#ffb86b; --mark:#7dffa8; }
  * { box-sizing:border-box; }
  [hidden] { display:none !important; }   /* "#stage img {display:block}" outranks [hidden]: without this every night
                                            shows, stacked, and the blink never changes the picture in view */
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.4 -apple-system,system-ui,sans-serif; height:100vh; display:flex; flex-direction:column; }
  header { padding:8px 12px; background:var(--panel); display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  header h1 { font-size:16px; margin:0 8px 0 0; }
  button, select { background:#222838; color:var(--fg); border:1px solid #333b50; border-radius:6px; padding:4px 9px; font:inherit; cursor:pointer; }
  button.on { border-color:var(--accent); color:var(--accent); }
  /* the blink run/stop chip in colour, easy to find */
  #play { background:#1f7a43; border-color:#34b36a; color:#fff; font-weight:700; padding:5px 14px; }
  #play.on { background:#9b2f2a; border-color:#e0524c; color:#fff; }
  .thisnight { display:flex; gap:6px; align-items:center; padding:3px 8px; border:1px solid #333b50; border-radius:8px; }
  .nights .dot.hid { opacity:.35; border-style:dashed; }
  .nights .dot.myref { box-shadow:0 0 0 2px #ffd24a; }
  /* so the dates never get crowded: one timeline, a dot per night, a row per
     season (Aug-Jul), with quick picks; click a dot to show it, shift-click (or the In blink box) to blink it */
  .nights { display:flex; flex-direction:column; gap:3px; min-width:220px; }
  .nights .picks { display:flex; flex-wrap:wrap; gap:4px; align-items:center; }
  .nights .picks button { padding:2px 7px; font-size:12px; }
  .nights .season { display:flex; align-items:center; gap:3px; flex-wrap:wrap; }
  .nights .season > span { color:var(--dim); font-size:11px; width:52px; }
  .nights .dot { width:13px; height:13px; padding:0; border-radius:50%; border:2px solid var(--dim); background:transparent; }
  .nights .dot.in { background:var(--dim); }
  .nights .dot.ref { border-radius:2px; border-color:var(--warn); }
  .nights .dot.ref.in { background:var(--warn); }
  .nights .dot.cur { outline:2px solid var(--accent); outline-offset:2px; }
  .nights .dot.gap { margin-left:9px; }
  #view { position:relative; flex:1; overflow:hidden; cursor:crosshair; background:#000; touch-action:none; user-select:none; -webkit-user-select:none; }
  #view.grabbing { cursor:grabbing; }
  #stage { position:absolute; left:0; top:0; transform-origin:0 0; }
  #stage img { display:block; image-rendering:auto; -webkit-user-drag:none; pointer-events:none; }
  #stage.px img { image-rendering:pixelated; }
  #stage.neg img, #stage.neg canvas { filter:invert(1); }
  #stage canvas { display:block; }
  .weak { color:#f59e0b; } .dot.weak { box-shadow:0 0 0 2px #f59e0b inset; }   /* a night that shows less */   /* negatives can be easier to see */
  #view.neg { background:#fff; }
  #over { position:absolute; left:0; top:0; overflow:visible; pointer-events:none; }
  #read { position:absolute; left:10px; bottom:10px; background:rgba(10,12,18,.85); padding:6px 10px; border-radius:8px; font:13px ui-monospace,Menlo,monospace; pointer-events:none; }
  #which { position:absolute; left:10px; top:10px; background:rgba(10,12,18,.85); padding:6px 12px; border-radius:8px; font-weight:700; font-size:20px; pointer-events:none; }
  #which small { font-size:13px; font-weight:400; color:var(--dim); }
  #toast { position:absolute; left:50%; bottom:14px; transform:translateX(-50%); background:#1d6b3a; color:#fff; padding:6px 14px; border-radius:8px; pointer-events:none; }
  #side textarea { width:100%; height:90px; background:#0b0d12; color:var(--fg); border:1px solid #333b50; border-radius:6px; font:12px ui-monospace,Menlo,monospace; }
  #side .src { display:flex; gap:6px; align-items:baseline; cursor:pointer; padding:2px 4px; border-radius:4px; }
  #side .src:hover, #side .src.cur { background:#26304a; }
  #side .src b { color:var(--warn); min-width:18px; }
  #side { position:absolute; right:10px; top:10px; width:300px; max-height:calc(100% - 20px); overflow:auto; background:rgba(21,25,34,.92); border-radius:8px; padding:8px 10px; font-size:13px; }
  #side h3 { margin:6px 0 4px; font-size:13px; color:var(--dim); }
  #side .row { display:flex; gap:6px; align-items:center; margin:2px 0; }
  #side code { user-select:all; }
  .sub { color:var(--dim); font-size:12px; }
  a { color:var(--accent); }
#advbox{margin:4px 0 10px} #advbox summary{cursor:pointer} #advbox h3{font-size:13px;margin:8px 0 2px} #advbox ul{list-style:none;padding-left:0;margin:2px 0;font-size:12px} #advbox li{margin:2px 0}
.adv-ok span{color:#16a34a} .adv-warn span{color:#d97706} .adv-bad span{color:#dc2626} .adv-info span{color:#888}
</style></head><body>
<header>
  <h1>__TITLE__</h1>
  <div class="nights" id="nights"></div>
  <span class="thisnight"><span class="sub">This night:</span>
  <label class="sub" title="Blink this night (shift-click a dot does the same)"><input type="checkbox" id="inBlink"> in blink</label>
  <button id="bHide" title="Hide this night: the next search leaves it out (its files stay; unhide in the panel). Its dot goes dim and dashed">Hide night</button>
  <button id="bRef" title="Make this night the reference: the next search compares every night with it (the search's own choice is the deepest night). Its dot gets a yellow ring">Use as reference</button></span>
  <button id="play" title="Space">▶ Blink</button>
  <label class="sub">every <select id="speed"><option value="300">0.3 s</option><option value="500" selected>0.5 s</option><option value="800">0.8 s</option><option value="1200">1.2 s</option><option value="2000">2 s</option></select></label>
  <button id="bNeg" class="on" title="N: dark stars on a white sky (display only)">Negative</button>
  <button id="bDiff" title="D: each night minus the reference; grey = no change">Difference</button>
  <label class="sub" title="In Difference, show the reference night as itself minus itself (plain grey), so the blink does not jump to a normal picture on it"><input type="checkbox" id="refGrey"> reference grey</label>
  <button id="bGrid" title="G">Grid</button>
  <button id="bSrc" class="on" title="S: show or hide what the search found (numbered orange squares; grey = known star or variable, dim = likely artefact). Click one in the panel to go to it">Search finds</button>
  <button id="bAside" title="A: also show what the search checked and set aside (existing catalogued stars measured differently, hot pixels, poor-night spots), in grey">Set aside</button>
  <button id="bMarks" class="on" title="M">Marks</button>
  <button id="bPath" title="P: a mover's path over the nights (dashed line, a dot a night; hollow = too faint that night on its own). An overlay, off to start, so the frames are seen clean; remembered">Mover paths</button>
  <button id="bTrk" title="T: known asteroids and comets: each one's path over the nights (dotted), where it is on the night in view (ring and name), from the MPC orbits via SkyBoT. An overlay: nothing is drawn into the pictures">Asteroids</button>
  <label class="sub" title="How your marks are drawn (remembered)">mark <select id="mShape"><option value="square">▢ square</option><option value="circle">○ circle</option></select>
    <select id="mColour"><option value="magenta">magenta</option><option value="red">red</option><option value="cyan">cyan</option><option value="yellow">yellow</option><option value="green">green</option></select></label>
  <select id="jump" title="Go to a spot: this search's finds (S), your saved points (F), dismissed points and earlier searches' finds; zoomed in, with a dashed ring"><option value="">Jump to…</option></select>
  <button id="bOut" title="− key: zoom out">−</button>
  <button id="bIn" title="+ key: zoom in">+</button>
  <button id="bFit" title="F">Fit</button>
  <button id="b11" title="1">1:1</button>
  <button id="bSide">Panel</button>
</header>
<div id="view">
  <div id="stage">__IMGS__<canvas id="dif" hidden></canvas></div>
  <svg id="over"></svg>
  <div id="which"></div>
  <div id="read">move over the picture</div>
  <div id="toast" hidden></div>
  <div id="side">
    <div class="sub">← → step · Space blink · dots = nights by season (square = reference): click shows one, shift-click adds it to the blink, or use the quick picks · drag moves the picture · wheel, pinch, + − or double-click zoom · click marks a point · click a mark (or Z) removes it · D difference (a night minus the reference: only changes show) · N negative · G grid · S the search's finds (orange squares S1, S2 ...) · Save for follow-up keeps your points (purple F1, F2 ...)</div>
    __ADVICE__
    <h3>Your marked points</h3><div id="marks" class="sub">none yet: click the picture</div>
    <textarea id="copybox" hidden readonly></textarea>
    <h3>Saved for follow-up</h3><div id="saved" class="sub">nothing saved for this object yet</div>
    <h3>What the search found <span class="sub">(click one to go to it)</span></h3><div id="slist"></div>
    <h3>Nights</h3><div id="ninfo" class="sub"></div>
    <h3>Hidden nights</h3><div id="hidlist" class="sub">none</div>
    <h3>Dismissed finds</h3><div id="dislist" class="sub">none</div>
  </div>
</div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const imgs = D.frames.map((_, i) => $('f' + i));
let cur = 0, timer = 0, zoom = 1, ox = 0, oy = 0, showGrid = false, showSrc = true, showMarks = true, neg = true, showTrk = false;
// the line path is an optional overlay, so the raw data can be seen without it
let hiddenN = D.hidden || [], refChoice = '';
let showPath = false; try { showPath = localStorage.getItem('acaveBlinkPath') === '1'; } catch (e) { /* private window */ }
let srcAt = -1, showAside = false;
const ASIDE = new Set([4, 5, 6, 7]);   // existing stars measured differently (5), hot pixels (6), poor-night spots (4)
const KIND = { 0: 'not catalogued, more than one night: look at this', 1: 'not catalogued, one night', 2: 'flagged: check',
  3: 'known', 4: 'poor night only: likely artefact', 5: 'existing star (Gaia), measured differently: not new',
  6: 'hot pixel or cosmic ray: sharper than any star', 7: 'dismissed by you' };   // the search find picked in the panel: drawn bigger, with its number
try { neg = localStorage.getItem('acaveBlinkNeg') !== '0'; } catch (e) {}
function setNeg(on) { neg = on; stage.classList.toggle('neg', on); view.classList.toggle('neg', on); drawOver();
  $('bNeg').classList.toggle('on', on); try { localStorage.setItem('acaveBlinkNeg', on ? '1' : '0'); } catch (e) {} }
const marks = [];
let aim = null;   // the spot the report opened this page on
const MCOL = { magenta: ['#c2007a', '#ff4fd8'], red: ['#d00000', '#ff5050'], cyan: ['#007a99', '#3fe6ff'],
               yellow: ['#9a7a00', '#ffe14f'], green: ['#00873a', '#7dffa8'] };   // [on a white sky, on a black sky]
let mStyle = { shape: 'square', colour: 'magenta' };
try { mStyle = { ...mStyle, ...JSON.parse(localStorage.getItem('acaveBlinkMark') || '{}') }; } catch (e) {}
const pick = D.frames.map(() => true);
const view = $('view'), stage = $('stage'), over = $('over');
const W = Math.round(D.w * D.k), H = Math.round(D.h * D.k);
over.setAttribute('width', W); over.setAttribute('height', H);

function esc(t) { return String(t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
function toast(t) { const e = $('toast'); e.textContent = t; e.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => e.hidden = true, 2500); }
function pad(n, w) { return String(n).padStart(w, '0'); }
function fmtRA(ra) { let t = ((ra % 360) + 360) % 360 / 15; const h = Math.floor(t); t = (t - h) * 60; const m = Math.floor(t); const s = (t - m) * 60;
  return `${pad(h, 2)}h${pad(m, 2)}m${s.toFixed(2).padStart(5, '0')}s`; }
function fmtDec(d) { const sg = d < 0 ? '-' : '+'; let a = Math.abs(d); const g = Math.floor(a); a = (a - g) * 60; const m = Math.floor(a); const s = (a - m) * 60;
  return `${sg}${pad(g, 2)}°${pad(m, 2)}′${s.toFixed(1).padStart(4, '0')}″`; }
// RA/Dec from the solved grid: bilinear between the four nearest solved points (RA unwrapped near 0/360)
function sky(x, y) {
  const g = D.grid, xs = g.xs, ys = g.ys;
  const fx = Math.min(Math.max(x / xs[xs.length - 1] * (xs.length - 1), 0), xs.length - 1.0001);
  const fy = Math.min(Math.max(y / ys[ys.length - 1] * (ys.length - 1), 0), ys.length - 1.0001);
  const i = Math.floor(fx), j = Math.floor(fy), u = fx - i, v = fy - j;
  const r = [g.ra[j][i], g.ra[j][i + 1], g.ra[j + 1][i], g.ra[j + 1][i + 1]];
  const r0 = r[0]; const ru = r.map(a => a - r0 > 180 ? a - 360 : a - r0 < -180 ? a + 360 : a);
  const d = [g.dec[j][i], g.dec[j][i + 1], g.dec[j + 1][i], g.dec[j + 1][i + 1]];
  const bl = q => q[0] * (1 - u) * (1 - v) + q[1] * u * (1 - v) + q[2] * (1 - u) * v + q[3] * u * v;
  return [((bl(ru) % 360) + 360) % 360, bl(d)];
}
// Matched nights SHOULD look the same: only
// something new, gone or changed flickers. Difference shows a night minus the reference (grey: no change; a new or
// brighter thing one way, a faded one the other), three times stronger, so a change stands out from the sky.
let diffOn = false; const difCache = {};
// the reference grey, with a checkbox: in Difference, the reference night is itself
// minus itself (all grey) instead of its own picture; kept in this browser, on by default
let refGrey = true; try { refGrey = localStorage.getItem('acaveBlinkRefGrey') !== '0'; } catch (e) { /* private window */ }
const dif = $('dif'); dif.width = W; dif.height = H;
function pixels(img) { const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d'); g.drawImage(img, 0, 0, W, H); return g.getImageData(0, 0, W, H); }
function difference(i) {
  if (!difCache[i]) { const a = pixels(imgs[i]), b = pixels(imgs[D.ref]), o = new ImageData(W, H);
    for (let k = 0; k < a.data.length; k += 4) { const v = 128 + 3 * (a.data[k] - b.data[k]);
      o.data[k] = o.data[k + 1] = o.data[k + 2] = v < 0 ? 0 : v > 255 ? 255 : v; o.data[k + 3] = 255; }
    difCache[i] = o; }
  return difCache[i];
}
function show(i) {
  imgs[cur].hidden = true; cur = (i + imgs.length) % imgs.length;
  const d = diffOn && (cur !== D.ref || refGrey);
  imgs[cur].hidden = d; dif.hidden = !d;
  if (d) dif.getContext('2d').putImageData(difference(cur), 0, 0);
  const f = D.frames[cur], n = D.nights[f.name] || {};
  // matched stacks of a galaxy DO look alike; the night in
  // view is said big, with its place in the timeline, so a blink that changes nothing visible is still seen to run
  $('which').innerHTML = `${esc(f.name)} <small>night ${cur + 1} of ${D.frames.length} · ${esc(f.label)}`
    + (n.frames ? ` · ${esc(String(n.frames))}` : '')
    + (d && cur === D.ref ? ' · the reference, minus itself (all grey)' : d ? ` · minus ${esc(D.frames[D.ref].name)} (grey = no change)` : diffOn ? ' · the reference' : '')
    + (n.quality ? ` · <span class="weak">⚠ ${esc(n.quality)}</span>` : '') + '</small>';
  dots();
}
function place() { stage.style.transform = over.style.transform = `translate(${ox}px,${oy}px) scale(${zoom})`;
  stage.classList.toggle('px', zoom >= 2); drawOver(); }
function fit() { const r = view.getBoundingClientRect(); zoom = Math.min(r.width / W, r.height / H); ox = (r.width - W * zoom) / 2; oy = (r.height - H * zoom) / 2; place(); }
function one() { const r = view.getBoundingClientRect(); const cx = (r.width / 2 - ox) / zoom, cy = (r.height / 2 - oy) / zoom;
  zoom = 1 / D.k; ox = r.width / 2 - cx * zoom; oy = r.height / 2 - cy * zoom; place(); }
over.style.transformOrigin = '0 0';
function drawOver() {
  const k = D.k, sw = 1.2 / zoom, fs = 12 / zoom; let s = '';
  // colours that read on a white sky (negative) and on a black one
  const cGrid = neg ? 'rgba(0,70,170,.75)' : 'rgba(124,196,255,.55)', cGridT = neg ? '#0046aa' : 'rgba(124,196,255,.9)';
  const cMark = neg ? '#00873a' : '#7dffa8', cSrc = neg ? '#c2410c' : '#ffb86b', cMove = neg ? '#a16207' : '#ffd166';
  if (showGrid) for (const l of D.lines) {
    s += `<polyline points="${l.pts.map(p => (p[0] * k).toFixed(1) + ',' + (p[1] * k).toFixed(1)).join(' ')}" fill="none" stroke="${cGrid}" stroke-width="${sw}"/>`;
    const p = l.pts[l.kind === 'dec' ? 0 : l.pts.length - 1];
    s += `<text x="${(p[0] * k + 4 / zoom).toFixed(1)}" y="${(p[1] * k - 4 / zoom).toFixed(1)}" fill="${cGridT}" font-size="${fs}">${l.label}</text>`;
  }
  // marked points must be easy to identify when clicked: the
  // search's finds are numbered orange squares (as in its list); the one picked in the panel is big and thick
  const sq = (x, y, r, c, w, dash) => `<rect x="${(x - r).toFixed(1)}" y="${(y - r).toFixed(1)}" width="${(2 * r).toFixed(2)}" height="${(2 * r).toFixed(2)}" fill="none" stroke="${c}" stroke-width="${w}"${dash ? ` stroke-dasharray="${(5 / zoom).toFixed(2)} ${(4 / zoom).toFixed(2)}"` : ''}/>`;
  if (showSrc) D.sources.forEach((q, i) => {
    const aside = ASIDE.has(q.rank);
    if (aside && !showAside && i !== srcAt) return;
    const c = q.known ? (neg ? '#555' : '#9aa3b2') : aside || q.poor ? (neg ? '#888' : '#777') : q.moving ? cMove : cSrc;
    const big = i === srcAt, r = (big ? 22 : 12) / zoom, x = q.x * k, y = q.y * k;
    if (showPath && q.track && q.track.length > 1) {   // a mover linked over nights: its path, a dot a night (hollow = faint)
      s += `<polyline points="${q.track.map(p => (p.x * k).toFixed(1) + ',' + (p.y * k).toFixed(1)).join(' ')}" fill="none" stroke="${c}" stroke-width="${(1.2 / zoom).toFixed(2)}" stroke-dasharray="${(6 / zoom).toFixed(2)} ${(3 / zoom).toFixed(2)}"/>`;
      for (const p of q.track) s += `<circle cx="${(p.x * k).toFixed(1)}" cy="${(p.y * k).toFixed(1)}" r="${((p.night === D.frames[cur].name ? 7 : 3) / zoom).toFixed(2)}" fill="${p.faint ? 'none' : c}" stroke="${c}" stroke-width="${(1.4 / zoom).toFixed(2)}"/>`;
    }
    s += sq(x, y, r, c, (big ? 3 : 1.6) / zoom)
      + `<text x="${(x + r + 3 / zoom).toFixed(1)}" y="${(y + r).toFixed(1)}" fill="${c}" font-size="${(big ? 16 : 12) / zoom}" font-weight="700">S${i + 1}</text>`;
  });
  // asteroid tracks: each known asteroid's path over the nights, a small dot per night,
  // a ring and its name on the night in view (none when it was not in the field that night)
  if (showTrk) { const cT = neg ? '#0e7490' : '#67e8f9', now = D.frames[cur].name;
    for (const t of D.tracks || []) {
      const P = t.points.slice().sort((a, b) => a.night < b.night ? -1 : 1);
      if (P.length > 1) s += `<polyline points="${P.map(p => (p.x * k).toFixed(1) + ',' + (p.y * k).toFixed(1)).join(' ')}" fill="none" stroke="${cT}" stroke-width="${(1 / zoom).toFixed(2)}" stroke-dasharray="${(3 / zoom).toFixed(2)} ${(4 / zoom).toFixed(2)}" opacity=".7"/>`;
      // a night the search saw it is a filled dot (S<n> or faint), not seen a hollow one
      for (const p of P) { const x = p.x * k, y = p.y * k, here = p.night === now, seen = !!p.seen;
        s += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${((here ? 10 : seen ? 3 : 2.5) / zoom).toFixed(2)}" fill="${here || !seen ? 'none' : cT}" stroke="${cT}" stroke-width="${((here ? 1.8 : seen ? 0 : 1) / zoom).toFixed(2)}"/>`;
        if (here) s += `<text x="${(x + 12 / zoom).toFixed(1)}" y="${(y + 4 / zoom).toFixed(1)}" fill="${cT}" font-size="${fs}">${esc(t.name)} ${p.vmag > 0 ? 'V ' + p.vmag : '(brightness unknown)'}`
          + `${p.seen === undefined ? '' : p.seen ? ' · seen ' + esc(p.seen) + (p.sigma ? ' ' + p.sigma + 'σ' : '') : ' · not seen'}</text>`; } } }
  if (showMarks && aim) s += sq(aim.x * k, aim.y * k, 22 / zoom, cMark, 3 / zoom, true);
  const cS = neg ? '#6b21a8' : '#d8b4fe';   // saved follow-up points: purple dashed squares with their label
  if (showMarks) saved.forEach((m, i) => { const x = m.x * k, y = m.y * k, r = 14 / zoom;
    s += sq(x, y, r, cS, 2 / zoom, true) + `<text x="${(x + r + 3 / zoom).toFixed(1)}" y="${(y - r).toFixed(1)}" fill="${cS}" font-size="${fs}" font-weight="700">F${i + 1}</text>`; });
  // the user's marks in their
  // own shape and colour (square, magenta by default), thicker than the sources' rings, so they cannot be mixed up
  const cU = (MCOL[mStyle.colour] || MCOL.magenta)[neg ? 0 : 1], swU = 2.2 / zoom, rU = 11 / zoom;
  if (showMarks) marks.forEach((m, i) => {
    const mx = m.x * k, my = m.y * k;
    s += (mStyle.shape === 'circle'
      ? `<circle cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="${rU.toFixed(2)}" fill="none" stroke="${cU}" stroke-width="${swU}"/>`
      : `<rect x="${(mx - rU).toFixed(1)}" y="${(my - rU).toFixed(1)}" width="${(2 * rU).toFixed(2)}" height="${(2 * rU).toFixed(2)}" fill="none" stroke="${cU}" stroke-width="${swU}"/>`)
      + `<text x="${(mx + rU + 3 / zoom).toFixed(1)}" y="${(my - rU).toFixed(1)}" fill="${cU}" font-size="${fs}" font-weight="700">${i + 1}</text>`;
  });
  over.innerHTML = s;
}
function at(ev) { const r = view.getBoundingClientRect(); const px = (ev.clientX - r.left - ox) / zoom, py = (ev.clientY - r.top - oy) / zoom;
  return [px / D.k, py / D.k]; }
let drag = null;
const MOVE_PX = 5;   // a click may wobble this far and still mark (more: the picture is being moved)
function readout(ev) {
  const [x, y] = at(ev);
  if (x < 0 || y < 0 || x >= D.w || y >= D.h) { $('read').textContent = 'off the picture'; return; }
  const [ra, dec] = sky(x, y);
  $('read').innerHTML = `RA ${fmtRA(ra)}  Dec ${fmtDec(dec)}<br>${ra.toFixed(5)}°  ${dec >= 0 ? '+' : ''}${dec.toFixed(5)}°  · x ${x.toFixed(0)} y ${y.toFixed(0)}`;
}
function zoomAt(mx, my, z) { z = Math.min(Math.max(z, 0.05), 12); ox = mx - (mx - ox) * z / zoom; oy = my - (my - oy) * z / zoom; zoom = z; place(); }
function zoomMid(f) { const r = view.getBoundingClientRect(); zoomAt(r.width / 2, r.height / 2, zoom * f); }
function markNear(ev) {   // the mark under the pointer (within 12 screen px), or -1
  const r = view.getBoundingClientRect(); let best = -1, bd = 12;
  marks.forEach((m, i) => { if (!showMarks) return; const sx = m.x * D.k * zoom + ox, sy = m.y * D.k * zoom + oy;
    const d = Math.hypot(ev.clientX - r.left - sx, ev.clientY - r.top - sy); if (d < bd) { bd = d; best = i; } });
  return best;
}
view.addEventListener('pointerdown', ev => {
  if (ev.target.closest('#side') || ev.button !== 0) return;
  ev.preventDefault(); view.setPointerCapture(ev.pointerId);
  drag = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, ox, oy, moved: false };
});
view.addEventListener('pointermove', ev => {
  if (drag && drag.id === ev.pointerId) {
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < MOVE_PX) return;
    if (!drag.moved) { drag.moved = true; view.classList.add('grabbing'); }
    ox = drag.ox + dx; oy = drag.oy + dy; place(); return;
  }
  if (!ev.target.closest('#side')) readout(ev);
});
function endDrag(ev, click) {
  if (!drag || drag.id !== ev.pointerId) return;
  const was = drag; drag = null; view.classList.remove('grabbing');
  if (!click || was.moved) return;
  const hit = markNear(ev);
  if (hit >= 0) { marks.splice(hit, 1); listMarks(); drawOver(); return; }   // a click on a mark removes it
  const [x, y] = at(ev);
  if (x >= 0 && y >= 0 && x < D.w && y < D.h) { const [ra, dec] = sky(x, y); marks.push({ x, y, ra, dec, night: D.frames[cur].name }); listMarks(); drawOver(); }
}
view.addEventListener('pointerup', ev => endDrag(ev, true));
view.addEventListener('pointercancel', ev => endDrag(ev, false));
view.addEventListener('dragstart', ev => ev.preventDefault());
view.addEventListener('dblclick', ev => { if (ev.target.closest('#side')) return; const r = view.getBoundingClientRect();
  // its first click marked a point and its second removed that mark again: nothing left, it only zooms in there
  zoomAt(ev.clientX - r.left, ev.clientY - r.top, zoom * 2); });
view.addEventListener('wheel', ev => { if (ev.target.closest('#side')) return; ev.preventDefault();
  const r = view.getBoundingClientRect();
  if (!ev.ctrlKey && ev.deltaMode === 0 && Math.abs(ev.deltaX) > Math.abs(ev.deltaY) / 2) {   // trackpad: two fingers move it
    ox -= ev.deltaX; oy -= ev.deltaY; place(); return; }
  zoomAt(ev.clientX - r.left, ev.clientY - r.top, zoom * Math.exp(-ev.deltaY * (ev.ctrlKey ? 0.01 : 0.0015))); }, { passive: false });
function listMarks() {
  $('marks').innerHTML = marks.length ? marks.map((m, i) => `<div class="row"><b>${i + 1}</b><code>${fmtRA(m.ra)} ${fmtDec(m.dec)}</code></div>`
    + `<div class="sub" style="margin-left:14px">${m.ra.toFixed(5)} ${m.dec.toFixed(5)} · on ${m.night} · <a href="#" onclick="goto(${m.x},${m.y});return false">go</a> · <a href="#" onclick="marks.splice(${i},1);listMarks();drawOver();return false">✕ remove</a></div>`).join('')
    + `<div class="row"><button onclick="saveMarks()" title="Keep these for follow-up (on the rig, with this object)"><b>Save for follow-up</b></button><button onclick="copyMarks()">Copy all</button><button onclick="marks.pop();listMarks();drawOver()" title="Z">Undo last</button><button id="bClear" onclick="clearAll()">Clear all</button></div>` : 'none yet: click the picture';
}
let clearArm = 0;
function clearAll() {   // twice to clear: a slip of the mouse must not lose every mark
  const b = $('bClear');
  if (!clearArm) { b.textContent = 'Click again to clear'; clearArm = setTimeout(() => { clearArm = 0; b.textContent = 'Clear all'; }, 3000); return; }
  clearTimeout(clearArm); clearArm = 0; marks.length = 0; listMarks(); drawOver();
}
function marksText(list) { return 'n\tRA\tDec\tRA_deg\tDec_deg\tnight\tnote\n' + list.map((m, i) =>
  `${i + 1}\t${fmtRA(m.ra)}\t${fmtDec(m.dec)}\t${m.ra.toFixed(5)}\t${m.dec.toFixed(5)}\t${m.night}\t${m.note || ''}`).join('\n'); }
// Copy all: navigator.clipboard exists only on https or localhost, and the
// rig's page is plain http. The old way (a selected text box + copy) works there; if even that fails, the text
// stays in the box, selected, for Cmd+C
function copyText(t) {
  const box = $('copybox'); box.hidden = false; box.value = t; box.focus(); box.select();
  let ok = false; try { ok = document.execCommand('copy'); } catch (e) {}
  if (!ok && navigator.clipboard && window.isSecureContext) { navigator.clipboard.writeText(t).then(() => toast('Copied')); return; }
  toast(ok ? 'Copied' : 'Press Cmd+C to copy the selected text');
}
function copyMarks() { copyText(marksText(marks)); }
// "you have to have a save for the ones i find for future followup": kept on the rig (with this object's other
// saved points, every job), and in this browser as well; Download gives a file
const SKEY = 'acaveFollowup:' + D.target;
let saved = [];
function jobId() { const m = /\/jobs\/([^/]+)\//.exec(location.pathname); return m ? m[1] : ''; }
async function loadSaved() {
  try { saved = JSON.parse(localStorage.getItem(SKEY) || '[]'); } catch (e) { saved = []; }
  if (location.protocol === 'file:') { listSaved(); drawOver(); return; }   // a copy opened from disk: this browser only
  try { const r = await fetch('/api/transients/followup?target=' + encodeURIComponent(D.target));
    if (r.ok) { const j = await r.json(); if (Array.isArray(j.points)) saved = j.points; } } catch (e) {}
  listSaved(); drawOver(); checkSaved(true);
}
async function storeSaved(msg) {
  try { localStorage.setItem(SKEY, JSON.stringify(saved)); } catch (e) {}
  let where = 'in this browser';
  if (location.protocol !== 'file:') try { const r = await fetch('/api/transients/followup', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target: D.target, points: saved }) });
    if (r.ok) where = 'on the rig'; } catch (e) {}
  toast(`${msg} (kept ${where})`); listSaved(); drawOver();
}
// "Measure here": the light at the point on every night (a Follow job on the processing computer: a
// measured brightness, or "fainter than" what that night could show)
async function measurePoint(i, quiet) {
  const m = saved[i]; if (!m || location.protocol === 'file:') return;
  try { const r = await fetch('/api/transients/followup/measure', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target: D.target, ra: m.ra, dec: m.dec, label: `F${i + 1}` }) });
    if (!r.ok) throw new Error(await r.text());
    const j = await r.json(); m.measure = { job: j.id, state: 'queued' };
    await storeSaved(quiet ? 'Measuring the saved points' : `F${i + 1}: measuring its light on every night`);
  } catch (e) { toast('Could not start the measurement: ' + e.message); }
}
// what the search did at the point, told by the app itself
async function whyNot(i) {
  const m = saved[i]; if (!m || location.protocol === 'file:') return;
  if (!m.night) { toast('This point has no night: mark it again on a night'); return; }
  try { const r = await fetch('/api/transients/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ kind: 'whynot', frames_target: D.target, object: `${D.target} F${i + 1} why`, ra_deg: m.ra, dec_deg: m.dec, since: m.night }) });
    if (!r.ok) throw new Error(await r.text());
    const j = await r.json(); m.whynot = { job: j.id };
    await storeSaved(`F${i + 1}: checking why the search did not list it (a few minutes)`);
  } catch (e) { toast('Could not start the check: ' + e.message); }
}
async function measureStates() {
  if (location.protocol === 'file:' || !saved.some(m => (m.measure && m.measure.job) || (m.whynot && m.whynot.job))) return;
  try { const r = await fetch('/api/transients/jobs'); if (!r.ok) return; const jobs = (await r.json()).jobs || [];
    saved.forEach((m, i) => { if (!m.whynot) return; const j = jobs.find(x => x.id === m.whynot.job); const el = $('wn' + i);
      if (j && el) el.textContent = j.state === 'done' ? `(${(j.summary || {}).verdict || 'done'})` : `(${j.state})`; });
    saved.forEach((m, i) => { if (!m.measure) return; const j = jobs.find(x => x.id === m.measure.job); const el = $('ms' + i);
      if (j && el) el.textContent = j.state === 'done' ? `(done: ${j.summary ? `${j.summary.detections || 0} night(s) with light above the noise of ${j.summary.nights || 0}` : 'see the report'})` : `(${j.state})`; });
  } catch (e) {}
}
setInterval(measureStates, 30000); setTimeout(measureStates, 3000);
function saveMarks() {
  if (!marks.length) { toast('Mark a point first: click the picture'); return; }
  const note = prompt('A note for these points (optional), e.g. "faint, only on 11-19":', '') || '';
  const when = new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
  for (const m of marks) saved.push({ ...m, note, saved_utc: when, job: jobId(), reference: D.reference });
  const n = marks.length; marks.length = 0; listMarks(); storeSaved(`Saved ${n} for follow-up`);
  checkSaved();
  for (let i = saved.length - n; i < saved.length; i++) measurePoint(i, true);   // measured by itself on saving
}
// a point marked while blinking may be a discovery: each
// saved point is looked up on the rig at once (VSX, SkyBoT at that night's time, Gaia) and labelled; only a point
// none of them explains reads "unknown: worth a follow-up"
const CHK = { asteroid: '#38bdf8', variable: '#a3e635', star: '#94a3b8', unknown: '#f97316', unchecked: '#eab308' };
function nightJd(n) { const mu = ((D.nights || {})[n] || {}).mid_utc; if (!mu) return null;
  const t = Date.parse(mu.replace(' ', 'T') + (mu.endsWith('Z') ? '' : 'Z')); return isFinite(t) ? t / 86400000 + 2440587.5 : null; }
async function checkPoint(m) {
  if (location.protocol === 'file:') return false;
  const jd = nightJd(m.night);
  try { const r = await fetch(`/api/transients/check?ra=${m.ra.toFixed(6)}&dec=${m.dec.toFixed(6)}` + (jd ? `&jd=${jd.toFixed(5)}` : ''));
    if (r.ok) { m.check = await r.json(); return true; } } catch (e) {}
  return false;
}
async function checkSaved(all) {
  // all: every point again (on opening the page: the rig's rules improve, e.g. a faint comet no longer counts)
  let n = 0;
  for (const m of saved) if (all || !m.check || m.check.verdict === 'unchecked') {
    const was = m.check ? m.check.label : null;
    if (await checkPoint(m) && m.check.label !== was) n++; listSaved(); }
  if (n) storeSaved(`Checked ${n} point${n > 1 ? 's' : ''} against the catalogues`);
}
function unsave(i) { saved.splice(i, 1); storeSaved('Removed'); }
function download() {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([marksText(saved.length ? saved : marks)], { type: 'text/tab-separated-values' }));
  a.download = `followup-${D.target.replace(/\W+/g, '_')}.tsv`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function listSaved() {
  $('saved').innerHTML = saved.length ? saved.map((m, i) => `<div class="row"><b style="color:#a78bfa">F${i + 1}</b><code>${fmtRA(m.ra)} ${fmtDec(m.dec)}</code></div>`
    + `<div class="sub" style="margin-left:18px">${m.night ? 'on ' + esc(m.night) + ' · ' : ''}${esc(m.saved_utc || '')}${m.note ? ' · ' + esc(m.note) : ''} · <a href="#" onclick="goto(${m.x},${m.y});return false">go</a> · <a href="#" onclick="unsave(${i});return false">✕</a></div>`
    + (m.check ? `<div class="sub" style="margin-left:18px;color:${CHK[m.check.verdict] || '#ccc'}">● ${esc(m.check.label)}</div>`
               : `<div class="sub" style="margin-left:18px">checking the catalogues…</div>`)
    // M 74 F1: the catalogue says what SHOULD be there; this says whether the frames SHOW it
    + `<div class="sub" style="margin-left:18px">${m.measure && m.measure.job
        ? `light measured here on every night: <a href="/api/transients/jobs/${encodeURIComponent(m.measure.job)}/report.html" target="_blank">report</a> <span id="ms${i}">${esc(m.measure.state || '')}</span> · `
        : ''}<a href="#" onclick="measurePoint(${i});return false">${m.measure && m.measure.job ? 'measure again' : 'Measure here'}</a>`
    + ` · ${m.whynot && m.whynot.job ? `<a href="/api/transients/jobs/${encodeURIComponent(m.whynot.job)}/report.html" target="_blank">why not caught</a> <span id="wn${i}"></span>`
        : `<a href="#" onclick="whyNot(${i});return false" title="What the search did at this point on its night: in the frames? the light there? on its lists? what that night could reach? known objects?">Why not caught?</a>`}</div>`).join('')
    + `<div class="row"><button onclick="copyText(marksText(saved))">Copy saved</button><button onclick="download()">Download</button></div>`
    : 'nothing saved for this object yet';
}
function goto(x, y) { const r = view.getBoundingClientRect(); zoom = Math.max(zoom, 1.5 / D.k); ox = r.width / 2 - x * D.k * zoom; oy = r.height / 2 - y * D.k * zoom; place(); }
function play(on) {
  clearInterval(timer); $('play').classList.toggle('on', on); $('play').textContent = on ? '❚❚ Stop' : '▶ Blink';
  if (!on) { timer = 0; return; }
  timer = setInterval(() => { const ix = pick.map((p, i) => p ? i : -1).filter(i => i >= 0); if (ix.length < 2) return;
    const k = ix.indexOf(cur); show(ix[(k + 1) % ix.length]); }, +$('speed').value);
}
const season = n => { const y = +n.slice(0, 4), m = +n.slice(5, 7), s0 = m >= 8 ? y : y - 1; return `${s0}-${String(s0 + 1).slice(2)}`; };
const SEASONS = [...new Set(D.frames.map(f => season(f.name)))];
const NEWEST = D.frames.length - 1;
function setPick(fn) { D.frames.forEach((f, i) => { pick[i] = i === D.ref || fn(f, i); }); dots(); }
const PICKS = { 'Ref + newest': (f, i) => i === NEWEST, 'Last 5': (f, i) => i > NEWEST - 5,
  'This season': f => season(f.name) === season(D.frames[NEWEST].name), 'All': () => true };
function dots() {
  document.querySelectorAll('.nights .dot').forEach(b => { const i = +b.dataset.i;
    b.classList.toggle('cur', i === cur); b.classList.toggle('in', !!pick[i]);
    b.classList.toggle('hid', hiddenN.includes(D.frames[i].name)); b.classList.toggle('myref', D.frames[i].name === refChoice); });
  if ($('bHide')) { const h = hiddenN.includes(D.frames[cur].name); $('bHide').textContent = h ? 'Unhide night' : 'Hide night'; }
  if ($('bRef')) { const m = D.frames[cur].name === refChoice;
    $('bRef').textContent = m ? 'Reference: yours ✓ (undo)' : 'Use as reference'; $('bRef').classList.toggle('on', m); }
  if ($('inBlink')) $('inBlink').checked = !!pick[cur];
  const n = pick.filter(Boolean).length; if ($('nPick')) $('nPick').textContent = `blinking ${n} of ${D.frames.length}`;
}
function dotClick(ev, i) { play(false); if (ev.shiftKey) { pick[i] = !pick[i]; dots(); } else show(i); }
$('nights').innerHTML = `<div class="picks">${Object.keys(PICKS).map(k => `<button onclick="setPick(PICKS['${k}'])">${k}</button>`).join('')}<span class="sub" id="nPick"></span></div>`
  + SEASONS.map(sn => `<div class="season"><span>${sn}</span>` + D.frames.map((f, i) => [f, i]).filter(([f]) => season(f.name) === sn)
    .map(([f, i], k, a) => { const gap = k && (Date.parse(f.name) - Date.parse(a[k - 1][0].name)) > 20 * 864e5;
      const n = D.nights[f.name] || {};
      return `<button class="dot${i === D.ref ? ' ref' : ''}${gap ? ' gap' : ''}${n.quality ? ' weak' : ''}" data-i="${i}" onclick="dotClick(event,${i})" title="${f.name}${i === D.ref ? ' (reference)' : ''} · ${esc(String(n.frames || ''))} · ${esc(f.label)}${n.quality ? ' · ⚠ ' + esc(n.quality) : ''}"></button>`; }).join('') + '</div>').join('');
// the default blink: every night when there are few, else the reference and the newest five
D.frames.forEach((f, i) => { pick[i] = D.frames.length <= 8 || i === D.ref || i > NEWEST - 5; });
$('inBlink').onchange = () => { pick[cur] = $('inBlink').checked; dots(); };
// hiding a night: kept on the rig, the next search leaves it out (its files stay)

function listHidden() {
  $('hidlist').innerHTML = hiddenN.length ? hiddenN.map(n => `<div class="row"><code>${esc(n)}</code> <a href="#" onclick="setHidden('${esc(n)}',false);return false">unhide</a></div>`).join('')
    + '<div>Hidden nights stay on the NAS; the next search of this object leaves them out (unhide brings them back).</div>' : 'none';
}
async function setHidden(n, h) {
  if (location.protocol === 'file:') { toast('Open the page from the rig to hide nights'); return; }
  try { const r = await fetch('/api/transients/hidden', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target: D.target, night: n, hidden: h }) });
    if (!r.ok) throw new Error(r.status); hiddenN = (await r.json()).nights || [];
    toast(h ? `${n} hidden: the next search leaves it out` : `${n} unhidden: back in the next search`); listHidden(); dots();
  } catch (e) { toast('Could not reach the rig: nothing changed'); }
}
(async () => { if (location.protocol !== 'file:') try { const r = await fetch('/api/transients/hidden?target=' + encodeURIComponent(D.target));
  if (r.ok) hiddenN = (await r.json()).nights || hiddenN; } catch (e) {} listHidden(); dots(); })();
// a reference other than the default can be chosen: kept on the rig per object
(async () => { if (location.protocol !== 'file:') try { const r = await fetch('/api/transients/reference?target=' + encodeURIComponent(D.target));
  if (r.ok) refChoice = (await r.json()).night || ''; } catch (e) {} dots(); })();
$('bRef').onclick = async () => {
  if (location.protocol === 'file:') { toast('Open the page from the rig to choose the reference'); return; }
  const n = D.frames[cur].name, undo = n === refChoice;
  if (!undo && hiddenN.includes(n)) { toast('Unhide this night first: a hidden night cannot be the reference'); return; }
  if (!undo && !confirm(`Use ${n} as the reference for ${D.target}? The next search compares every night with it.`)) return;
  try { const r = await fetch('/api/transients/reference', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target: D.target, night: undo ? '' : n }) });
    if (!r.ok) throw new Error(r.status); refChoice = (await r.json()).night || '';
    toast(undo ? 'Back to the search\'s own choice (the deepest night) from the next search' : `${n} is the reference from the next search`); dots();
  } catch (e) { toast('Could not reach the rig: nothing changed'); }
};
$('bHide').onclick = () => { const n = D.frames[cur].name;
  if (hiddenN.includes(n)) { setHidden(n, false); return; }
  if (n === refChoice) { toast('This is your chosen reference: undo that first'); return; }
  if (cur === D.ref && !refChoice) { toast('The reference cannot be hidden: every night is compared with it (choose another reference first)'); return; }
  if (confirm(`Hide ${n}? Its files stay on the NAS; the next search leaves it out. You can unhide it in the panel.`)) setHidden(n, true); };
$('play').onclick = () => play(!timer);
$('speed').onchange = () => { if (timer) play(true); };
$('bNeg').onclick = () => setNeg(!neg);
$('bDiff').onclick = () => { diffOn = !diffOn; $('bDiff').classList.toggle('on', diffOn); show(cur); };
$('refGrey').checked = refGrey;
$('refGrey').onchange = () => { refGrey = $('refGrey').checked;
  try { localStorage.setItem('acaveBlinkRefGrey', refGrey ? '1' : '0'); } catch (e) { /* private window */ } show(cur); };
$('bGrid').onclick = () => { showGrid = !showGrid; $('bGrid').classList.toggle('on', showGrid); drawOver(); };
$('bSrc').onclick = () => { showSrc = !showSrc; $('bSrc').classList.toggle('on', showSrc); drawOver(); };
$('bTrk').onclick = () => { showTrk = !showTrk; $('bTrk').classList.toggle('on', showTrk); drawOver(); };
$('bPath').classList.toggle('on', showPath);
$('bPath').onclick = () => { showPath = !showPath; $('bPath').classList.toggle('on', showPath);
  try { localStorage.setItem('acaveBlinkPath', showPath ? '1' : '0'); } catch (e) { /* private window */ } drawOver(); };
$('bTrk').textContent = `Asteroids (${(D.tracks || []).length})`;
$('bMarks').onclick = () => { showMarks = !showMarks; $('bMarks').classList.toggle('on', showMarks); drawOver(); };
$('bFit').onclick = fit; $('b11').onclick = one;
$('mShape').value = mStyle.shape; $('mColour').value = mStyle.colour;
const mSave = () => { mStyle = { shape: $('mShape').value, colour: $('mColour').value };
  try { localStorage.setItem('acaveBlinkMark', JSON.stringify(mStyle)); } catch (e) {} drawOver(); };
$('mShape').onchange = mSave; $('mColour').onchange = mSave;
$('bIn').onclick = () => zoomMid(1.5); $('bOut').onclick = () => zoomMid(1 / 1.5);
$('bSide').onclick = () => { $('side').hidden = !$('side').hidden; };
window.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'SELECT') return;
  if (ev.key === 'ArrowRight') { play(false); show(cur + 1); } else if (ev.key === 'ArrowLeft') { play(false); show(cur - 1); }
  else if (ev.key === ' ') { ev.preventDefault(); play(!timer); } else if (ev.key === 'g' || ev.key === 'G') $('bGrid').click();
  else if (ev.key === 'n' || ev.key === 'N') setNeg(!neg); else if (ev.key === 'd' || ev.key === 'D') $('bDiff').click();
  else if (ev.key === 's' || ev.key === 'S') $('bSrc').click(); else if (ev.key === 'a' || ev.key === 'A') $('bAside').click(); else if (ev.key === 'm' || ev.key === 'M') $('bMarks').click(); else if (ev.key === 't' || ev.key === 'T') $('bTrk').click(); else if (ev.key === 'p' || ev.key === 'P') $('bPath').click();
  else if (ev.key === 'f' || ev.key === 'F') fit(); else if (ev.key === '1') one();
  else if (ev.key === '+' || ev.key === '=') zoomMid(1.5); else if (ev.key === '-' || ev.key === '_') zoomMid(1 / 1.5);
  else if ((ev.key === 'z' || ev.key === 'Z') && marks.length) { marks.pop(); listMarks(); drawOver(); }
});
function pickSrc(i) { srcAt = i; if (!showSrc) $('bSrc').click(); const q = D.sources[i]; goto(q.x, q.y);
  document.querySelectorAll('#slist .src').forEach((e, k) => e.classList.toggle('cur', k === i)); }
// points dismissed so they do not come up in the search again: kept on the rig per
// object; the next search sets a source at that point aside as "dismissed by you" (undismiss here brings it back)
let dismissedP = [];
function listDismissed() {
  $('dislist').innerHTML = dismissedP.length ? dismissedP.map((p, k) => `<div class="row"><code>${fmtRA(p.ra)} ${fmtDec(p.dec)}</code>`
    + ` <span>${esc(p.note || '')}</span> <a href="#" onclick="undismiss(${k});return false">undo</a></div>`).join('')
    + '<div>Later searches set these points aside (the current list changes on the next search).</div>' : 'none';
}
async function sendDismissed(msg) {
  if (location.protocol === 'file:') { toast('Open the page from the rig to dismiss finds'); return false; }
  try { const r = await fetch('/api/transients/dismissed', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target: D.target, points: dismissedP }) });
    if (!r.ok) throw new Error(r.status); dismissedP = (await r.json()).points || []; toast(msg); listDismissed(); return true;
  } catch (e) { toast('Could not reach the rig: nothing changed'); return false; }
}
function dismissSrc(ev, i) { ev.stopPropagation(); const q = D.sources[i];
  if (dismissedP.some(p => Math.abs(p.ra - q.ra) < 2e-4 && Math.abs(p.dec - q.dec) < 2e-4)) { toast(`S${i + 1} is already dismissed`); return; }
  if (!confirm(`Dismiss S${i + 1}? Later searches of ${D.target} set it aside and never raise it again. Undo in the panel.`)) return;
  dismissedP.push({ ra: q.ra, dec: q.dec, note: `S${i + 1}${q.name ? ' ' + q.name : ''}`, utc: new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC' });
  sendDismissed(`S${i + 1} dismissed: later searches set it aside`); }
function undismiss(k) { dismissedP.splice(k, 1); sendDismissed('Undone: back in the next search'); }
(async () => { if (location.protocol !== 'file:') try { const r = await fetch('/api/transients/dismissed?target=' + encodeURIComponent(D.target));
  if (r.ok) dismissedP = (await r.json()).points || []; } catch (e) {} listDismissed(); })();
// finds of interest need follow-up: each find can go straight to the
// follow-up list (the same list as saved marks: kept on the rig per object)
function followSrc(ev, i) { ev.stopPropagation(); const q = D.sources[i];
  if (saved.some(m => Math.abs(m.ra - q.ra) < 2e-4 && Math.abs(m.dec - q.dec) < 2e-4)) { toast(`S${i + 1} is already saved`); return; }
  const note = prompt(`A note for S${i + 1} (optional):`, q.known ? q.name : '') ;
  if (note === null) return;
  saved.push({ x: q.x, y: q.y, ra: q.ra, dec: q.dec, night: q.nights[q.nights.length - 1] || '', note: `S${i + 1}${note ? ': ' + note : ''}`,
    saved_utc: new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC', job: jobId(), reference: D.reference });
  storeSaved(`S${i + 1} saved for follow-up`); checkSaved(); }
const srcRow = (q, i) => `<div class="src" onclick="pickSrc(${i})"><b>S${i + 1}</b><span><code>${fmtRA(q.ra)} ${fmtDec(q.dec)}</code> <a href="#" title="Add to the follow-up list" onclick="followSrc(event,${i});return false">follow up</a> · <a href="#" title="Never raise this spot again: later searches set it aside (undo in the panel)" onclick="dismissSrc(event,${i});return false">dismiss</a>`
  + `<br><span class="sub">${q.known ? 'known: ' + esc(q.name || 'catalogued') : q.moving ? 'moving' : esc(KIND[q.rank] || (q.poor ? 'likely artefact' : 'unidentified'))}`
  + ` · ${q.nights.map(esc).join(', ')}${q.flags.length ? ' · ' + esc(q.flags[0]) : ''}</span>`
  // the find's public record and the survey picture, with Aladin to look round
  + (q.fc ? `<br><span class="sub">single frames: ${esc(q.fc)}</span>` : '')
  + (q.rb != null ? `<br><span class="sub">sorter ${q.rb.toFixed(2)} (${q.rb >= 0.7 ? 'looks real' : q.rb < 0.3 ? 'looks false' : 'undecided'})</span>` : '')
  + (q.hist ? `<br><span class="sub">${esc(q.hist)}</span>` : '')
  + (q.survey ? `<br><img src="${q.survey}" alt="Pan-STARRS 2010-14" title="Pan-STARRS 2010-14, 1′, north up" style="width:96px;height:96px;margin-top:3px;border-radius:4px">` : '')
  + (q.aladin ? `<br><a href="${esc(q.aladin)}" target="_blank" rel="noopener" onclick="event.stopPropagation()">open in Aladin</a>` : '')
  + `</span></div>`;
const lookAt = D.sources.map((q, i) => [q, i]).filter(([q]) => !ASIDE.has(q.rank));
const setAside = D.sources.map((q, i) => [q, i]).filter(([q]) => ASIDE.has(q.rank));
$('slist').innerHTML = (lookAt.length ? lookAt.map(([q, i]) => srcRow(q, i)).join('') : '<div class="sub">nothing new passed every check</div>')
  + (setAside.length ? `<details><summary class="sub">set aside, not new: ${setAside.length} (existing stars measured differently, hot pixels, poor-night spots, dismissed by you)</summary>`
    + setAside.map(([q, i]) => srcRow(q, i)).join('') + '</details>' : '');
$('bAside').textContent = `Set aside (${setAside.length})`;
$('bAside').onclick = () => { showAside = !showAside; $('bAside').classList.toggle('on', showAside); drawOver(); };
$('ninfo').innerHTML = D.frames.map(f => { const n = D.nights[f.name] || {}; return `<div><b>${f.name}</b> ${n.frames || ''} ${f.label}${n.quality ? ` <span class="weak">⚠ ${esc(n.quality)}</span>` : ''}</div>`; }).join('')
  + `<div style="margin-top:6px">Every night aligned to ${D.reference} and matched in brightness as the search compared it; one stretch for all. Nothing is drawn into the pictures. Coordinates from the reference's plate solve.</div>`;
window.addEventListener('resize', fit);
setNeg(neg); show(NEWEST); fit(); listMarks(); loadSaved();
// the jump-to-spot list: a warm pixel or a faint find is a few pixels of a
// 3000 px picture and does not show at Fit; the list zooms straight to it. Rebuilt on opening (the saved points load late)
function jumpList() {
  const L = [];
  D.sources.forEach((q, i) => L.push({ label: `S${i + 1} (this search)`, x: q.x, y: q.y, note: (q.flags || [])[0] || '' }));
  saved.forEach((m, i) => L.push({ label: `F${i + 1} (saved)`, x: m.x, y: m.y, note: m.note || '' }));
  (D.jumps || []).forEach(p => L.push(p));
  return L;
}
function fillJump() {
  const L = jumpList(), sel = $('jump');
  sel.innerHTML = '<option value="">Jump to…</option>' + L.map((p, i) => `<option value="${i}" title="${esc(p.note)}">${esc(p.label)}${p.note ? ' · ' + esc(p.note.slice(0, 50)) : ''}</option>`).join('');
  sel._list = L;
}
$('jump').addEventListener('mousedown', fillJump);
$('jump').addEventListener('focus', fillJump);
$('jump').addEventListener('change', ev => {
  const p = (ev.target._list || [])[+ev.target.value]; if (!p) return;
  aim = { x: p.x, y: p.y }; goto(p.x, p.y);
  const r = view.getBoundingClientRect(); zoomAt(r.width / 2, r.height / 2, Math.max(zoom, 4 / D.k));
  toast(p.label + (p.note ? ': ' + p.note.slice(0, 90) : '')); ev.target.value = ''; });
fillJump();
// the report's "Blink every night at this spot" opens blink.html#x=..&y=.. (reference pixels): zoomed
// there, with a dashed ring round it (an overlay; M hides it with the marks)
(function () { const m = /x=([\d.]+)&y=([\d.]+)/.exec(location.hash);
  if (m) { aim = { x: +m[1], y: +m[2] }; zoom = 1; goto(aim.x, aim.y); zoomAt(view.getBoundingClientRect().width / 2, view.getBoundingClientRect().height / 2, Math.max(zoom, 2 / D.k)); } })();
</script></body></html>
"""
