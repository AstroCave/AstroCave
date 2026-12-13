"""The Transients report: one self-contained HTML page from a result (no AI: every sentence is built from numbers).

Layout follows the Nova M31 2025-10a review page: the verdict first, the pictures
(as stacked, then with the neighbours removed; centred on the catalogue position, ticks outside the picture area,
nothing drawn into the images), the light curve, the table with the cross-checks, every check with its outcome,
and the AAVSO file for the user to upload (never submitted by AstroCave).
"""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime

import numpy as np

E = html.escape

CSS = """
:root{--bg:#f6f7f9;--panel:#fff;--ink:#18202b;--ink-2:#4a5566;--ink-3:#768195;--rule:#d9dee6;--accent:#2f6fb0;--sky:#05070b;--ok:#2c7a4b;--warn:#9a5b00;--bad:#b3261e;
--display:Georgia,"Times New Roman",serif;--body:system-ui,-apple-system,"Segoe UI",sans-serif;--mono:ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0d1117;--panel:#151b24;--ink:#e6ebf2;--ink-2:#aab4c3;--ink-3:#7c8799;--rule:#2a3340;--accent:#5b97d8;--ok:#5fbf86;--warn:#e0a54a;--bad:#f2867c;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0d1117;--panel:#151b24;--ink:#e6ebf2;--ink-2:#aab4c3;--ink-3:#7c8799;--rule:#2a3340;--accent:#5b97d8;--ok:#5fbf86;--warn:#e0a54a;--bad:#f2867c;color-scheme:dark}
body{background:var(--bg);color:var(--ink);font:400 15px/1.55 var(--body);margin:0}
main{max-width:1100px;margin:0 auto;padding:32px 16px 64px;display:grid;gap:36px}
h1{font:650 clamp(28px,5vw,42px)/1.1 var(--display);margin:0}
h2{font:600 21px/1.25 var(--display);margin:0 0 6px}
.eyebrow{font:500 12px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--accent);margin:0 0 10px}
p{margin:0;max-width:70ch;color:var(--ink-2)} .lede{font-size:17px;color:var(--ink);margin-top:12px}
section{display:grid;gap:14px;min-width:0}
.strip{display:flex;gap:10px;overflow-x:auto;padding-bottom:8px}
.cut{margin:0;flex:0 0 auto;display:grid;gap:6px}
.frame{position:relative;width:150px;height:150px;background:var(--sky);border-radius:3px;overflow:hidden}
.frame img{width:100%;height:100%;display:block;image-rendering:pixelated}
.guide{position:absolute;inset:0;pointer-events:none}
.guide::before,.guide::after{content:"";position:absolute;background:color-mix(in srgb,var(--accent) 85%,white)}
.guide::before{left:50%;top:calc(50% - 26px);width:1.5px;height:12px;box-shadow:0 40px 0 0 color-mix(in srgb,var(--accent) 85%,white)}
.guide::after{top:50%;left:calc(50% - 26px);height:1.5px;width:12px;box-shadow:40px 0 0 0 color-mix(in srgb,var(--accent) 85%,white)}
figcaption{font:500 12px/1.35 var(--mono);color:var(--ink-2)}
.panel{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:18px;min-width:0}
svg{width:100%;height:auto;display:block;overflow:visible}
.tablewrap{overflow-x:auto} table{border-collapse:collapse;width:100%;font-size:14px;min-width:640px}
th{text-align:left;font:500 11px/1.2 var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--ink-3);padding:8px 10px;border-bottom:1px solid var(--rule)}
td{padding:8px 10px;border-bottom:1px solid var(--rule);vertical-align:top} .num{font-family:var(--mono);text-align:right;white-space:nowrap}
tr.out td{color:var(--ink-3)}
.checks{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}
.check{border-top:2px solid var(--rule);padding-top:10px;display:grid;gap:4px;min-width:0}
.check.ok{border-color:var(--ok)} .check.warn{border-color:var(--warn)} .check.bad{border-color:var(--bad)}
.tag{font:500 11px/1 var(--mono);letter-spacing:.06em;text-transform:uppercase}
.check.ok .tag{color:var(--ok)} .check.warn .tag{color:var(--warn)} .check.bad .tag{color:var(--bad)}
pre{font:400 12px/1.5 var(--mono);color:var(--ink-2);background:var(--bg);border:1px solid var(--rule);border-radius:4px;padding:12px;margin:0;overflow-x:auto}
"""


def png(a: np.ndarray) -> str:
    import cv2
    big = cv2.resize(a, (150, 150), interpolation=cv2.INTER_NEAREST)
    ok, b = cv2.imencode(".png", big)
    return "data:image/png;base64," + base64.b64encode(b.tobytes()).decode()


def _date(utc: str) -> str:
    return datetime.fromisoformat(utc.replace(" ", "T")).strftime("%-d %b %Y")


def _when(utc: str) -> str:
    """'10 Oct 08:09': two observations can share a UTC date (an evening and the next morning)."""
    return datetime.fromisoformat(utc.replace(" ", "T")).strftime("%-d %b %H:%M")


def verdict(result: dict) -> str:
    """The summary sentence, built from the reportable rows only."""
    rows = [r for r in result["rows"] if r.get("reportable")]
    det = [r for r in rows if r.get("detected")]
    obj = E(result["object"])
    if not rows:
        return f"No night passed every check, so nothing about {obj} can be reported from these frames."
    if not det:
        lims = ", ".join(f"{_when(r['mid_utc'])} (fainter than {r['limit']:.2f})" for r in rows)
        return f"{obj} was not seen on any night that passed the checks: {lims}."
    first = det[0]
    before = [r for r in rows if not r.get("detected") and r["mid_jd"] < first["mid_jd"]]
    mags = [r["mag"] for r in det]
    s = (f"{obj} was first seen on <b>{_date(first['mid_utc'])}</b> at magnitude <b>{first['mag']:.2f}</b> "
         f"and measured on {len(det)} night{'s' if len(det) > 1 else ''} between {min(mags):.2f} and {max(mags):.2f}.")
    if before:
        last = before[-1]
        s += (f" It was <b>not visible</b> on {', '.join(_when(r['mid_utc']) for r in before)} UTC (fainter than "
              f"{', '.join(f'{r['limit']:.2f}' for r in before)}), so it brightened between "
              f"<b>{last['mid_utc']} UTC</b> and <b>{first['mid_utc']} UTC</b>.")
    return s


def checks_html(result: dict) -> str:
    out = []
    for st in result.get("steps", []):
        cls, tag = ("ok", "Passed") if st["ok"] else ("bad", "Failed")
        out.append(f'<div class="check {cls}"><span class="tag">{tag}</span><strong>{E(st["step"].capitalize())}</strong><p>{E(st["why"])}</p></div>')
    for nb in result.get("neighbours", []):
        how = (f"measured on {nb['measured_from_nights']} nights without the target" if nb.get("measured_from_nights")
               else "taken from the catalogue (no night without the target)")
        cls = "ok" if nb.get("measured_from_nights") else "warn"
        out.append(f'<div class="check {cls}"><span class="tag">Neighbour</span><strong>{E(nb["name"])}, {nb["sep_arcsec"]}″ away</strong>'
                   f'<p>Held at {nb["held_mag"]:.2f} ({how}; catalogue {nb["catalogue_mag"]}) and subtracted before the target is measured.</p></div>')
    if result.get("check_scatter") is not None:
        out.append(f'<div class="check ok"><span class="tag">Errors</span><strong>Check star {E(result["check"]["auid"])}</strong>'
                   f'<p>Its night-to-night scatter, {result["check_scatter"]:.2f} mag, is part of every error bar.</p></div>')
    for n in result.get("notes", []):
        out.append(f'<div class="check warn"><span class="tag">Note</span><p>{E(n)}</p></div>')
    return "".join(out)


def build(result: dict, cutouts: dict | None = None, aavso_text: str = "") -> str:
    rows = result["rows"]
    cutouts = cutouts or {}
    trs, data = [], []
    for r in rows:
        if r.get("reportable"):
            status = "reported"
            mag = f"{r['mag']:.3f}" if r.get("detected") else f"&lt;{r['limit']:.2f}"
            err = f"±{r['err']:.2f}" if r.get("detected") and r.get("err") is not None else "not seen"
            data.append({"utc": r["mid_utc"], "label": _date(r["mid_utc"]), "mag": r.get("mag") if r.get("detected") else None,
                         "err": r.get("err"), "limit": None if r.get("detected") else r.get("limit")})
        else:
            status = "left out: " + E("; ".join(r.get("flags") or ["checks failed"]))
            mag, err = (f"{r['mag']:.2f}" if r.get("mag") else (f"&lt;{r['limit']:.2f}" if r.get("limit") else "—")), ""
        cross = f"S/N {r.get('snr_psf', 0):.0f} / {r.get('snr_ap', 0):.0f}"
        trs.append(f'<tr class="{"" if r.get("reportable") else "out"}"><td>{_date(r["mid_utc"])}</td><td class="num">{r["mid_utc"]}</td>'
                   f'<td class="num">{E(r["frames"])}</td><td class="num">{mag}</td><td class="num">{err}</td><td class="num">{cross}</td>'
                   f'<td>{status}</td></tr>')
    fig = lambda img, cap: (f'<figure class="cut"><div class="frame"><img src="{img}" alt="{E(cap)}"><span class="guide" aria-hidden="true">'
                            f'</span></div><figcaption>{E(cap)}</figcaption></figure>')
    by = {r["night"]: r for r in rows}
    s1 = "".join(fig(png(c[0]), _when(by[n]["mid_utc"]) + " UTC") for n, c in cutouts.items() if n in by)
    s2 = "".join(fig(png(c[1]), _when(by[n]["mid_utc"]) + " UTC") for n, c in cutouts.items() if n in by)
    nbtxt = (" Bottom: the same with the neighbour" + ("s" if len(result.get("neighbours", [])) > 1 else "") +
             " subtracted at constant brightness, leaving only the target." if result.get("neighbours") else "")
    pics = (f'<section><div><p class="eyebrow">Pictures</p><h2>Every night, centred on the catalogue position</h2>'
            f'<p>The ticks mark the centre; nothing is drawn into the pictures.{nbtxt}</p></div><div class="strip">{s1}</div>'
            + (f'<div class="strip">{s2}</div>' if result.get("neighbours") else "") + "</section>") if s1 else ""
    av = (f'<section class="panel"><div><p class="eyebrow">AAVSO</p><h2>Ready for you to upload</h2><p>Only the nights that passed '
          f'every check. AstroCave never submits: read the report, then upload this file in WebObs (Submit Data → Photometry). '
          f'Observations more than a year old need AAVSO\'s permission first.</p></div><pre>{E(aavso_text)}</pre></section>') if aavso_text else ""
    chart = CHART_JS.replace("__DATA__", json.dumps(data))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(result['object'])}</title><style>{CSS}</style></head><body><main>
<header><p class="eyebrow">AstroCave Transients · {E(result.get('engine', ''))}</p><h1>{E(result['object'])}</h1>
<p class="lede">{verdict(result)}</p></header>
{pics}
<section class="panel"><div><p class="eyebrow">Light curve</p><h2>Brightness by night ({E(str(result.get('filter_code') or 'CV'))})</h2><p>Calibrated on AAVSO chart {E(str(result.get('chart', '')))} (V), {'the green channel of the colour camera, so TG' if result.get('filter_code') == 'TG' else 'unfiltered, so CV'}. Open circles with arrows: not seen, at the faintest that night could show. Only nights that passed every check.</p></div><div id="chart"></div></section>
<section><div><p class="eyebrow">Measurements</p><h2>Every night</h2><p>Times are UTC, the exposure-weighted middle of each stack, from the frames' own headers. S/N: the PSF fit / an aperture after the neighbours are removed; a detection needs both.</p></div>
<div class="tablewrap"><table><thead><tr><th>Date</th><th class="num">Mid-time UTC</th><th class="num">Frames</th><th class="num">Magnitude</th><th class="num">Error</th><th class="num">S/N</th><th>Status</th></tr></thead><tbody>{''.join(trs)}</tbody></table></div></section>
<section><div><p class="eyebrow">Checks</p><h2>What was checked</h2></div><div class="checks">{checks_html(result)}</div></section>
{av}
</main>{chart}</body></html>"""


CHART_JS = """<script>
(function(){const D=__DATA__;const el=document.getElementById('chart');if(!D.length){el.textContent='No night passed every check.';return;}
const W=960,H=360,L=56,R=18,T=18,B=46,t=s=>new Date(s.replace(' ','T')+':00Z').getTime();
const xs=D.map(d=>t(d.utc)),pad=Math.max(3*864e5,(Math.max(...xs)-Math.min(...xs))*0.04),x0=Math.min(...xs)-pad,x1=Math.max(...xs)+pad;
const ms=D.map(d=>d.mag??d.limit),ymin=Math.floor((Math.min(...ms)-0.4)*2)/2,ymax=Math.ceil((Math.max(...ms)+0.5)*2)/2;
const X=v=>L+(v-x0)/(x1-x0)*(W-L-R),Y=m=>T+(m-ymin)/(ymax-ymin)*(H-T-B);
let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Light curve">`;
for(let m=ymin;m<=ymax+1e-9;m+=0.5)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(m)}" y2="${Y(m)}" stroke="var(--rule)"/><text x="${L-8}" y="${Y(m)+4}" text-anchor="end" font-family="var(--mono)" font-size="12" fill="var(--ink-3)">${m.toFixed(1)}</text>`;
const st=new Date(x0);let yy=st.getUTCFullYear(),mm=st.getUTCMonth();
for(let k=0;k<36;k++){for(const day of [1,15]){const v=Date.UTC(yy,mm,day);if(v<x0||v>x1)continue;const lab=day+' '+new Date(v).toLocaleString('en',{month:'short',timeZone:'UTC'});
 s+=`<line x1="${X(v)}" x2="${X(v)}" y1="${H-B}" y2="${H-B+5}" stroke="var(--ink-3)"/><text x="${X(v)}" y="${H-B+20}" text-anchor="middle" font-family="var(--mono)" font-size="12" fill="var(--ink-3)">${lab}</text>`;}
 mm++;if(mm>11){mm=0;yy++;}if(Date.UTC(yy,mm,1)>x1)break;}
s+=`<text transform="translate(14 ${(T+H-B)/2}) rotate(-90)" text-anchor="middle" font-family="var(--mono)" font-size="11" fill="var(--ink-3)">magnitude, brighter up</text>`;
const det=D.filter(d=>d.mag!=null);if(det.length>1)s+=`<polyline points="${det.map(d=>X(t(d.utc))+','+Y(d.mag)).join(' ')}" fill="none" stroke="var(--accent)" stroke-width="2" opacity=".55"/>`;
D.forEach(d=>{const x=X(t(d.utc));if(d.mag!=null){if(d.err)s+=`<line x1="${x}" x2="${x}" y1="${Y(d.mag-d.err)}" y2="${Y(d.mag+d.err)}" stroke="var(--accent)" stroke-width="2"/>`;
 s+=`<circle cx="${x}" cy="${Y(d.mag)}" r="5" fill="var(--accent)" stroke="var(--panel)" stroke-width="2"><title>${d.label}: ${d.mag.toFixed(2)}</title></circle>`;}
 else{const y=Y(d.limit);s+=`<circle cx="${x}" cy="${y}" r="5" fill="var(--panel)" stroke="var(--ink-3)" stroke-width="2"><title>${d.label}: fainter than ${d.limit.toFixed(2)}</title></circle><path d="M${x} ${y+7} v14 m-4 -5 l4 5 l4 -5" fill="none" stroke="var(--ink-3)" stroke-width="1.5"/>`;}});
el.innerHTML=s+'</svg>';})();
</script>"""
