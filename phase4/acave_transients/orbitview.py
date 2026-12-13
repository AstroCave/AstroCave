"""An orbit viewer with OUR observations on it, for example (5222) Ioffe: JPL's orbit viewer shows the orbit, this
also shows where the observer measured it.

One self-contained HTML page (no outside scripts, no network: the AstroCave rule): the Sun, Mercury to Jupiter, the
minor planet's orbit from the MPCORB copy on this computer, Earth and the object moving along their orbits on a time
slider, and for each night our frames saw it, the line of sight from Earth to where it was, labelled with the night
and the S/N (the track stack). Drag to turn, wheel or pinch to zoom, the slider moves time. Positions: heliocentric
ecliptic J2000, au (two-body from the file's epoch; planets from astropy's built-in ephemeris).

    python -m acave_transients.orbitview --object 5222 [--trackstack DIR/result.json] [--out page.html]
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import mpcorblocal

OBL = math.radians(23.4392911)
PLANETS = (("Mercury", 88), ("Venus", 225), ("Earth", 365), ("Mars", 687), ("Jupiter", 4333))
COLORS = {"Mercury": "#9ca3af", "Venus": "#e5c07b", "Earth": "#38bdf8", "Mars": "#f87171", "Jupiter": "#d6a36a"}


def _ecl(v: np.ndarray) -> np.ndarray:
    """Equatorial -> ecliptic (rotate about x by the obliquity)."""
    c, s = math.cos(OBL), math.sin(OBL)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([x, c * y + s * z, -s * y + c * z], axis=-1)


def _planet(name: str, jds: np.ndarray) -> np.ndarray:
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    t = Time(jds, format="jd")
    v = (get_body_barycentric(name.lower(), t) - get_body_barycentric("sun", t)).xyz.to_value("au").T
    return _ecl(v)


def _index(ident: str) -> int:
    z = mpcorblocal._load(mpcorblocal.ARRAYS)
    names = z["name"]
    key = str(ident).strip().lower()
    for i, n in enumerate(names):
        s = str(n).lower()
        if s == key or s.startswith(f"({key})") or s.endswith(f" {key}"):
            return i
    raise ValueError(f"{ident} is not in the MPCORB copy")


def data(ident: str, obs: list[dict], center_jd: float, days: int = 400) -> dict:
    z = mpcorblocal._load(mpcorblocal.ARRAYS)
    i = _index(ident)
    sel = np.array([i])
    a, e = float(z["a"][i]), float(z["e"][i])
    jds = center_jd + np.arange(-days // 2, days // 2 + 1, 2.0)
    body = np.array([_ecl(mpcorblocal._helio(z, float(j), sel))[0] for j in jds])
    # the whole orbit: one period sampled evenly in time
    per = 365.25 * a ** 1.5 if a > 0 else 365.0
    ring_j = float(z["epoch"][i]) + np.linspace(0, per, 361)
    ring = np.array([_ecl(mpcorblocal._helio(z, float(j), sel))[0] for j in ring_j])
    planets = {}
    for name, period in PLANETS:
        pj = center_jd + np.linspace(0, period, 241)
        planets[name] = np.round(_planet(name, pj), 4).tolist()
    earth_now = _planet("Earth", jds)
    sights = []
    for o in obs:
        jd = float(o["jd"])
        ep = _planet("Earth", np.array([jd]))[0]
        bp = _ecl(mpcorblocal._helio(z, jd, sel))[0]
        sights.append({"jd": jd, "label": o.get("label", ""), "earth": np.round(ep, 4).tolist(),
                       "body": np.round(bp, 4).tolist()})
    return {"name": str(z["name"][i]), "a": round(a, 4), "e": round(e, 4), "i": round(float(z["incl"][i]), 3),
            "H": float(z["H"][i]), "jds": jds.round(3).tolist(), "body": np.round(body, 4).tolist(),
            "earth": np.round(earth_now, 4).tolist(), "ring": np.round(ring, 4).tolist(), "planets": planets,
            "sights": sights, "colors": COLORS}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Orbit: __NAME__</title>
<style>
:root{--bg:#0b1020;--fg:#e5e7eb;--muted:#9ca3af;--acc:#a78bfa}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,Segoe UI,sans-serif}
header{padding:10px 16px} h1{font-size:18px;margin:0} .sub{color:var(--muted);font-size:13px}
#c{display:block;width:100%;height:70vh;touch-action:none;cursor:grab} .bar{display:flex;gap:10px;align-items:center;padding:8px 16px;flex-wrap:wrap}
input[type=range]{flex:1;min-width:200px} a{color:var(--acc)} ul{margin:4px 0 12px 16px;padding:0}
</style></head><body>
<header><h1>__NAME__</h1><div class="sub">a __A__ au · e __E__ · i __I__° · H __H__ · heliocentric, ecliptic J2000 (two-body from the MPCORB epoch) ·
<a href="__MPC__" target="_blank">MPC</a> · <a href="__JPL__" target="_blank">JPL</a></div></header>
<canvas id="c"></canvas>
<div class="bar"><span id="date"></span><input id="t" type="range" min="0" max="0" value="0"><button id="play">▶</button>
<span class="sub">drag: turn · wheel/pinch: zoom</span></div>
<div style="padding:0 16px 16px"><b>Our observations</b> (purple lines: Earth to the object at that time)<ul id="obs"></ul></div>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), cx = cv.getContext('2d');
let yaw = -0.6, pitch = 0.9, zoom = 1, idx = Math.floor(D.jds.length / 2), timer = 0;
const T = document.getElementById('t'); T.max = D.jds.length - 1; T.value = idx;
function jdDate(jd) { return new Date((jd - 2440587.5) * 86400000).toISOString().slice(0, 10); }
function size() { const r = cv.getBoundingClientRect(); cv.width = r.width * devicePixelRatio; cv.height = r.height * devicePixelRatio; draw(); }
function P(v) {   // rotate (yaw about z, pitch about x), then orthographic with a little depth
  const [x, y, z] = v, cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x - sy * y, y1 = sy * x + cy * y, y2 = cp * y1 - sp * z, z2 = sp * y1 + cp * z;
  const s = Math.min(cv.width, cv.height) / 2 / 5.6 * zoom;
  return [cv.width / 2 + x1 * s, cv.height / 2 - y2 * s, z2];
}
function line(pts, col, w, dash) { cx.beginPath(); cx.setLineDash(dash || []); cx.strokeStyle = col; cx.lineWidth = w * devicePixelRatio;
  pts.forEach((p, k) => { const q = P(p); k ? cx.lineTo(q[0], q[1]) : cx.moveTo(q[0], q[1]); }); cx.stroke(); cx.setLineDash([]); }
function dot(p, col, r, label, below) { const q = P(p); cx.fillStyle = col; cx.beginPath(); cx.arc(q[0], q[1], r * devicePixelRatio, 0, 7); cx.fill();
  if (label) { cx.font = `${12 * devicePixelRatio}px sans-serif`; cx.fillText(label, q[0] + 6 * devicePixelRatio, q[1] + (below ? 16 : -6) * devicePixelRatio); } }
function draw() {
  cx.fillStyle = getComputedStyle(document.body).getPropertyValue('--bg'); cx.fillRect(0, 0, cv.width, cv.height);
  for (const [n, pts] of Object.entries(D.planets)) { line(pts, D.colors[n] + '88', 1); }
  line(D.ring, '#a3e635', 1.6);
  line(D.body.slice(0, idx + 1), '#a3e635', 2.5);
  dot([0, 0, 0], '#fde047', 7, 'Sun');
  for (const s of D.sights) { line([s.earth, s.body], '#a78bfa', 1.2, [4, 3]); dot(s.body, '#a78bfa', 3.5, s.label, true); }
  dot(D.earth[idx], D.colors.Earth, 5, 'Earth'); dot(D.body[idx], '#a3e635', 5, D.name);
  document.getElementById('date').textContent = jdDate(D.jds[idx]);
}
let drag = null;
cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY, yaw, pitch]; cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing'; });
cv.addEventListener('pointermove', e => { if (!drag) return; yaw = drag[2] + (e.clientX - drag[0]) / 200; pitch = Math.max(-1.55, Math.min(1.55, drag[3] + (e.clientY - drag[1]) / 200)); draw(); });
cv.addEventListener('pointerup', () => { drag = null; cv.style.cursor = 'grab'; });
cv.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(0.3, Math.min(20, zoom * Math.exp(-e.deltaY / 400))); draw(); }, { passive: false });
T.oninput = () => { idx = +T.value; draw(); };
document.getElementById('play').onclick = function () { if (timer) { clearInterval(timer); timer = 0; this.textContent = '▶'; return; }
  this.textContent = '❚❚'; timer = setInterval(() => { idx = (idx + 1) % D.jds.length; T.value = idx; draw(); }, 60); };
document.getElementById('obs').innerHTML = D.sights.map(s => `<li>${jdDate(s.jd)}: ${s.label}</li>`).join('') || '<li>none yet</li>';
addEventListener('resize', size); size();
</script></body></html>"""


def page(d: dict, ident: str) -> str:
    E = html.escape
    return (PAGE.replace("__DATA__", json.dumps(d)).replace("__NAME__", E(d["name"]))
            .replace("__A__", str(d["a"])).replace("__E__", str(d["e"])).replace("__I__", str(d["i"]))
            .replace("__H__", str(d["H"]))
            .replace("__MPC__", E(f"https://minorplanetcenter.net/db_search/show_object?object_id={ident}"))
            .replace("__JPL__", E(f"https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr={ident}")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True, help="number or name, e.g. 5222 or Ioffe")
    ap.add_argument("--obs", default="", help='JSON list [{"jd":..., "label":...}]')
    ap.add_argument("--center", type=float, default=None, help="JD at the middle of the slider (default: the first obs)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    obs = json.loads(a.obs) if a.obs else []
    center = a.center or (obs[0]["jd"] if obs else float(np.median(mpcorblocal._load(mpcorblocal.ARRAYS)["epoch"])))
    d = data(a.object, obs, center)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page(d, a.object))
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
