"""The search report: one self-contained HTML page (no AI: every sentence is built from numbers).

Sources the catalogues do not know, seen on two or more nights, come first: those are the ones to look at. Each has
its pictures (the night, the reference, the difference; plain pictures, centre marks are an overlay only), what
the catalogues hold there, and every flag. Then every night (searched or not, and why) and every check.
"""

from __future__ import annotations

import json

import html
from pathlib import Path

from astropy.coordinates import Angle

from . import advisor, framephot, variables
from .report import CSS, _when, checks_html, png

E = html.escape
MAX_PICTURED = 60
EXTRA_CSS = """
.blinktop{font-size:16px;font-weight:600} .blinkat{font-weight:600} details.files code{font-size:12px}
.src{display:grid;gap:12px} .src h3{font:600 17px/1.3 var(--display);margin:0}
.meta{font:500 12px/1.5 var(--mono);color:var(--ink-3)}
.flag{color:var(--warn);font-size:14px} .known{color:var(--ok);font-size:14px}
.pill{display:inline-block;font:500 11px/1 var(--mono);letter-spacing:.05em;text-transform:uppercase;padding:4px 7px;border-radius:3px;border:1px solid currentColor}
.r0{color:var(--bad)} .r1{color:var(--warn)} .r2{color:var(--ink-3)} .r3{color:var(--ok)} .r4,.r5,.r6{color:var(--ink-3)}
details.aside{margin-top:18px} details.aside>summary{cursor:pointer;font-weight:600;color:var(--ink-3);padding:6px 0} details.aside .src{opacity:.85;margin-top:12px}
.trip{display:flex;gap:6px} .trip .frame{width:110px;height:110px}
.spotrow{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
.spot{display:grid;gap:6px}
"""
RANK = {0: ("Look at this", "Not in any catalogue, on more than one night"),
        1: ("Unidentified", "Not in any catalogue, on one night"),
        2: ("Check", "Flagged, or a catalogue could not be asked"),
        3: ("Known", "A catalogue has it"),
        4: ("Poor night", "Seen only on a night that measured poorly: most likely an artefact"),
        5: ("Existing star", "A catalogued (Gaia) star measured differently on a poor or single night: not new, not a change that held up"),
        6: ("Hot pixel", "Sharper than any star: a hot pixel or a cosmic ray, not something in the sky"),
        7: ("Dismissed", "You dismissed this point on the blink page: set aside on every search")}
SET_ASIDE = (4, 5, 6, 7)   # listed apart, folded, after everything worth a look


def _pos(ra: float, dec: float) -> str:
    return (f"{Angle(ra, 'deg').to_string(unit='hourangle', sep=':', precision=1, pad=True)} "
            f"{Angle(dec, 'deg').to_string(unit='deg', sep=':', precision=0, alwayssign=True, pad=True)}")


def verdict(r: dict) -> str:
    s = r["summary"]
    known = [k for src in r["sources"] if not src.get("poor_only") for k in (src.get("known") or [])]
    names = sorted({k["name"] for k in known})
    parts = [f"{s['searched']} night{'s' if s['searched'] != 1 else ''} of {E(r['target'])} searched against the deepest, "
             f"{E(r['reference'])}."]
    if not s["sources"]:
        parts.append("Nothing changed that passed every check.")
    else:
        if s["repeated_unidentified"]:
            parts.append(f"<strong>{s['repeated_unidentified']} unidentified source{'s' if s['repeated_unidentified'] != 1 else ''} "
                         f"on more than one night: look at {'these' if s['repeated_unidentified'] != 1 else 'this'} first.</strong>")
        single = s["unidentified"] - s["repeated_unidentified"]
        if single:
            parts.append(f"{single} unidentified on one night (or flagged).")
        kg = sum(1 for x in r["sources"] if x.get("identified") is True and not x.get("poor_only"))
        kp = sum(1 for x in r["sources"] if x.get("identified") is True and x.get("poor_only"))
        if not s["unidentified"] and not s["unknown"]:
            parts.append("Nothing unidentified on the nights that measured well.")
        if kg:
            parts.append(f"{kg} known: {E(', '.join(names[:6]))}{' and more' if len(names) > 6 else ''}.")
        if kp:
            parts.append(f"{kp} more known variable{'s' if kp != 1 else ''} seen only on nights that measured poorly.")
        if s["unknown"]:
            parts.append(f"{s['unknown']} could not be looked up (a catalogue did not answer).")
        if s.get("poor_only"):
            parts.append(f"{s['poor_only']} unidentified seen only on nights that measured poorly, set aside (most likely artefacts).")
        if s.get("existing_stars"):
            parts.append(f"{s['existing_stars']} existing catalogued star{'s' if s['existing_stars'] != 1 else ''} measured "
                         "differently on a poor or single night, set aside (not new).")
        if s.get("sharp"):
            parts.append(f"{s['sharp']} hot pixel{'s' if s['sharp'] != 1 else ''} or cosmic ray{'s' if s['sharp'] != 1 else ''} "
                         "(sharper than any star), set aside.")
    return " ".join(parts)


def known_link(k: dict) -> str:
    """The reference link: where to check a known object's own record (opened in the
    reader's browser; the app fetches none of these)."""
    from urllib.parse import quote, quote_plus
    cat = str(k.get("catalogue") or "")
    name = str(k.get("name") or "")
    if cat == "VSX":
        return f"https://vsx.aavso.org/index.php?view=results.get&ident={quote_plus(name)}"
    if "M 31 novae" in cat:
        return "https://www.mpe.mpg.de/~m31novae/opt/m31/index.php"
    num = k.get("number")
    ident = str(num) if num not in (None, "") else name
    return f"https://minorplanetcenter.net/db_search/show_object?object_id={quote(ident)}"


def follow_path_link(name: str, field: str = "", motion: dict | None = None) -> str:
    """A predicted-path capture on other nights, to check the orbit: one click
    asks the rig for a path follow-up (POST /api/transients/paths): the path, its best slot added to the end of the
    plan (nothing starts), its frames checked along the path. Inline: these pages carry no outside scripts."""
    body = json.dumps({"object": name, "field": field, "motion": motion or None, "why": "from the search report"})
    js = ("var a=this;if(location.protocol==='file:'){a.textContent='open this page from the rig to ask';return false}"
          f"fetch('/api/transients/paths',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({body})}})"
          ".then(function(r){return r.ok?r.json():r.text().then(function(t){throw new Error(t)})})"
          ".then(function(e){a.textContent='Path follow-up: '+e.state+' (the plan gets it when the path is in)'})"
          ".catch(function(x){a.textContent='Could not ask: '+x.message});return false")
    return f'<a href="#" onclick="{E(js)}" title="Point the scope where it will be on a coming night and check it is on its path">Follow its path</a>'


def known_html(known: list[dict]) -> str:
    """Each known object once, with its catalogue, where (and on which night) it matched, and its record's link."""
    groups: dict[str, list[dict]] = {}
    for k in known:
        groups.setdefault(f"{k.get('catalogue')}|{k.get('name')}", []).append(k)
    parts = []
    for ks in list(groups.values())[:4]:
        k = ks[0]
        sep = min(x.get("sep_arcsec", 99) for x in ks)
        ref = sorted({x["matched_night"] for x in ks if x.get("in_reference")})
        on = sorted({x.get("night") for x in ks if x.get("night") and not x.get("in_reference")})
        where = (f"; there on the reference night {', '.join(ref)}, so the spot is gone on the others" if ref else
                 f" on {', '.join(on)}" if on and "VSX" not in str(k.get("catalogue")) else "")
        extra = ""
        if k.get("number") not in (None, "") and "VSX" not in str(k.get("catalogue")):
            extra = (f' · <a href="https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr={E(str(k["number"]))}" '
                     f'target="_blank" rel="noopener">JPL</a>')
        if "VSX" not in str(k.get("catalogue")) and "GCVS" not in str(k.get("catalogue")) and k.get("name"):
            extra += f' · {follow_path_link(str(k.get("name")))}'

        parts.append(f"{E(str(k.get('catalogue')))}: <b>{E(str(k.get('name')))}</b>"
                     + (f" ({E(str(k.get('type')))})" if k.get("type") else "")
                     + f", {sep}″ away{E(where)} · <a href=\"{E(known_link(k))}\" target=\"_blank\" rel=\"noopener\">record</a>{extra}")
    return "; ".join(parts)


def _source(i: int, src: dict, nights: dict, pics: dict, pictured: bool, blink: bool = False) -> str:
    label, hint = RANK[src["rank"]]
    if src.get("known"):
        hint = "; ".join(f"{k['catalogue']}: {k['name']}" + (f" ({k['type']})" if k.get("type") else "") +
                         f", {k['sep_arcsec']}″ away" for k in src["known"][:4])
    kind = src.get("kind") or ("moving" if src["moving"] else ", ".join(sorted({q["kind"] for q in src["spots"]})))
    g = src.get("gaia")
    gaia = (f"Gaia star there: {E(g['name'])}, G {g['G']:.1f}, {g['sep_arcsec']}″" if g
            else "no Gaia star there (the field's list goes to about G 16)")
    flags = "".join(f'<p class="flag">⚠ {E(f)}</p>' for f in src["flags"])
    fc = src.get("frames_check") or {}
    if fc.get("verdict"):   # in the single frames, or only in the stack
        flags += f'<p class="meta">Single frames: {E(fc["verdict"])}</p>'
    sn = src.get("same_night") or {}
    if sn:   # a mover between two looks of one night: where it was at each look's time
        flags += (f'<p class="meta">Moving (same night) on {E(sn.get("night", ""))}: {sn.get("rate_deg_day")} deg/day'
                  + (f' toward PA {sn["pa_deg"]:.0f}°' if sn.get("pa_deg") is not None else "")
                  + f', two looks {sn.get("minutes_apart")} min apart</p><details class="files" open><summary>Positions (UTC, J2000)</summary>'
                  + "".join(f'<div><code>look {L["look"]}  {E(L["utc"])}  {L["ra"]:.6f} {L["dec"]:+.6f}  {L["sigma"]}σ</code></div>'
                            for L in sn.get("looks", []) if L.get("ra") is not None)
                  + "</details>")
    mo = src.get("motion") or {}
    if mo.get("ok"):   # the find's path within its night
        who = (mo.get("skybot") or {}).get("name")
        flags += (f'<p class="meta">Moves {mo["rate_arcsec_min"]}″/min toward PA {mo["pa_deg"]:.0f}° over {mo["span_min"]:.0f} min '
                  f'on {E(mo.get("night", ""))} ('
                  + (f'{mo["points"]} frames added up along its path (shift-and-stack): {mo["synthetic"]["sigma"]}σ there, '
                     f'{mo["synthetic"]["sigma_still"]}σ with no shift; too faint in any one frame'
                     if mo.get("method") == "shift-and-stack" else f'{mo["points"]} frames, scatter {mo["scatter_px"]} px') + ")"
                  + (f': <b>{E(who)}</b> (SkyBoT, {mo["skybot"]["sep_arcsec"]}″ from the path)' if who else ": no asteroid list has it")
                  + '</p><details class="files"><summary>Positions (UTC, J2000)</summary>'
                  + "".join(f'<div><code>{E(q["utc"])}  {q["ra"]:.6f} {q["dec"]:+.6f}  {q["sigma"]}σ</code></div>' for q in mo["positions"])
                  + "</details>")
    elif mo and mo.get("positions"):
        flags += (f'<p class="meta">Possibly moving (~{mo.get("rate_arcsec_min")}″/min toward PA {mo.get("pa_deg", 0):.0f}°, '
                  f'{mo.get("points")} frames), not confirmed: {E(mo.get("why", ""))}</p>'
                  '<details class="files"><summary>Positions (UTC, J2000)</summary>'
                  + "".join(f'<div><code>{E(q["utc"])}  {q["ra"]:.6f} {q["dec"]:+.6f}  {q["sigma"]}σ</code></div>' for q in mo["positions"])
                  + "</details>")
    elif mo.get("camera_fixed"):
        flags += f'<p class="meta">Not a mover: {E(mo.get("why", ""))}</p>'
    elif mo:
        flags += f'<p class="meta">Not followed as a mover: {E(mo.get("why", ""))}</p>'
    sy = mo.get("synthetic") or {}
    if sy and not sy.get("moving") and not mo.get("camera_fixed"):   # the frames added up along every path
        flags += (f'<p class="meta">Shift-and-stack ({sy["frames"]} frames over {sy["span_min"]:.0f} min, about {sy["paths_tried"]} '
                  f'paths): not a mover ({E(sy.get("why", ""))}; best path {sy["sigma"]}σ, no shift {sy["sigma_still"]}σ)</p>')
    if src.get("real_score") is not None:
        v = src["real_score"]
        flags += f'<p class="meta">Real-or-false sorter: {v:.2f} ({"looks real" if v >= 0.7 else "looks false" if v < 0.3 else "undecided"})</p>'
    known = f'<p class="known">{known_html(src["known"])}</p>' if src.get("known") else f"<p>{E(hint)}</p>"
    spots = []
    for q in sorted(src["spots"], key=lambda q: q["night"])[:4]:
        when = _when(nights[q["night"]]["mid_utc"]) + " UTC" if nights.get(q["night"], {}).get("mid_utc") else \
            (f'{q["night"]}, {q["utc"][:16]} UTC' if q.get("utc") else q["night"])
        nums = [f"{q['sigma']:.0f}σ"]
        if q.get("half_sigma"):
            nums.append("halves " + " / ".join(f"{v:.0f}σ" if v is not None else "?" for v in q["half_sigma"]))
        if q.get("change_mag") is not None:
            nums.append(f"change ≈ G {q['change_mag']}")
        if q.get("shift_px"):
            nums.append(f"shift {q['shift_px']} px")
        pic = ""
        if pictured and q["id"] in pics:
            a, b, c = pics[q["id"]]
            fig = lambda im, cap: (f'<figure class="cut"><div class="frame"><img src="{png(im)}" alt="{E(cap)}">'
                                   f'<span class="guide" aria-hidden="true"></span></div><figcaption>{E(cap)}</figcaption></figure>')
            caps = (f"look {q['look']}", f"look {3 - q['look']}", "difference") if q.get("look") else ("night", "reference", "difference")
            pic = f'<div class="trip">{fig(a, caps[0])}{fig(b, caps[1])}{fig(c, caps[2])}</div>'
        spots.append(f'<div class="spot">{pic}<span class="meta">{E(when)} · {E(q["kind"])} · {E(" · ".join(nums))}</span></div>')
    h = src.get("history") or {}
    hist = ""
    if h:   # history and survey pictures
        sv = (f'<figure class="cut"><div class="frame"><img src="{h["picture"]}" alt="Pan-STARRS picture"></div>'
              f'<figcaption>Pan-STARRS 2010-14 (1′, north up)</figcaption></figure>') if h.get("picture") else ""
        hist = (f'<div class="hist">{sv}<p class="meta">{E(h.get("summary", ""))}</p>'
                + (f'<p><a href="{E(h["aladin"])}" target="_blank" rel="noopener">Open in Aladin (Pan-STARRS, DSS, catalogues)</a></p>' if h.get("aladin") else "")
                + '</div>')
    return (f'<article class="panel src"><div><span class="pill r{src["rank"]}">{E(label)}</span></div>'
            f'<h3>S{i}. {E(_pos(src["ra"], src["dec"]))} <span class="meta">({src["ra"]:.5f} {src["dec"]:+.5f})</span></h3>'
            f'<p class="meta">{E(kind)} · on {len(src["nights"])} night{"s" if len(src["nights"]) != 1 else ""} · {E(gaia)}</p>'
            f'{known}{flags}<div class="spotrow">{"".join(spots)}</div>{hist}'
            + (f'<p><a class="blinkat" href="blink.html#x={src["x"]:.1f}&amp;y={src["y"]:.1f}" target="_blank" rel="noopener">'
               f'&#9654; Blink every night at this spot</a></p>' if blink and src.get("x") is not None else "")
            + '</article>')


def nights_table(r: dict) -> str:
    trs = []
    for n, v in sorted(r["nights"].items()):
        when = E(v.get("mid_utc") or "")
        if v.get("reference"):
            st = "the reference"
        elif v.get("searched"):
            st = f"searched: {v['spots']} spot{'s' if v['spots'] != 1 else ''}" + (f" · measured poorly: {E(v['poor'])}" if v.get("poor") else "")
        else:
            st = "not searched: " + E(v.get("why", ""))
        depth = f"G {v['depth_mag']}" if v.get("depth_mag") is not None else ""
        lim = (v.get("limit") or {}).get("limit_mag")
        if lim is not None:   # measured with fake stars (half found)
            depth = f"G {lim} <span class='meta'>(fake stars)</span>"
        qn = v.get("quality") or {}
        if qn.get("moon_near"):
            st_moon = f" · the Moon {qn['moon']['sep_deg']:.0f}° away, {qn['moon']['lit']:.0%} lit"
        else:
            st_moon = ""
        st += E(st_moon)
        size = f"{v['fwhm_px']} px" if v.get("fwhm_px") else ""
        scat = f"{v['star_scatter']:.2f}" if v.get("star_scatter") is not None else ""
        sn_ = v.get("same_night") or {}
        if sn_.get("left_out"):   # frames the gate left out of the night's looks, each with why
            st += (f'<details class="files"><summary>{len(sn_["left_out"])} frame{"s" if len(sn_["left_out"]) != 1 else ""} '
                   'left out of the looks (trailed or swollen stars)</summary>'
                   + "".join(f'<div><code>{E(d.get("name", ""))}</code>: {E(d.get("why", ""))}</div>' for d in sn_["left_out"])
                   + "</details>")
        elif sn_.get("gate"):
            st += f'<div class="meta">frame gate: {E(sn_["gate"])}</div>'
        if v.get("frame_source"):   # NAS, the backup copy or the rig
            st += f'<div class="meta">frames from {E(v["frame_source"])}</div>'
        files = v.get("files") or []
        if files:   # the night's own frames, to open in any FITS viewer (where they are on the NAS)
            folders = sorted({str(Path(f).parent) for f in files})
            st += (f'<details class="files"><summary>{len(files)} frame file{"s" if len(files) != 1 else ""}</summary>'
                   + "".join(f'<div class="meta">folder <code>{E(d)}</code></div>' for d in folders)
                   + "".join(f'<div><code>{E(Path(f).name)}</code></div>' for f in files) + "</details>")
        trs.append(f'<tr class="{"" if v.get("searched") or v.get("reference") else "out"}"><td>{E(n)}</td><td class="num">{when}</td>'
                   f'<td class="num">{E(v.get("frames", ""))}</td><td class="num">{depth}</td><td class="num">{size}</td><td class="num">{scat}</td><td>{st}</td></tr>')
    return ('<div class="tablewrap"><table><thead><tr><th>Night</th><th class="num">Mid-time UTC</th><th class="num">Frames</th>'
            '<th class="num">Shows changes to</th><th class="num">Star size</th><th class="num">Star scatter</th><th>Status</th></tr></thead><tbody>'
            + "".join(trs) + "</tbody></table></div>")


def sources_note(r: dict) -> str:
    """Where the frames came from (the NAS, a backup copy, the rig) and the sources that could not be
    reached, under the nights table."""
    fs = r.get("frame_sources") or {}
    if not fs:
        return ""
    used = [u for u in fs.get("sources") or [] if u.get("frames")]
    parts = [f"{E(u['name'])}: {u['frames']} frame{'s' if u['frames'] != 1 else ''}, {len(u.get('nights') or [])} "
             f"night{'s' if len(u.get('nights') or []) != 1 else ''}"
             + (f" ({u['copied_mb']:.0f} MB copied)" if u.get("copied_mb") else "") for u in used]
    miss = [f"{E(u['name'])} ({E(u.get('why', ''))})" for u in fs.get("unreachable") or []]
    return ('<p class="meta" id="frame-sources"><b>Where the frames came from:</b> ' + ("; ".join(parts) or "none")
            + (". The NAS was paused: no frame was read from it" if fs.get("nas_paused") else "")
            + (". <b>Not reached:</b> " + "; ".join(miss) if miss else "") + ".</p>")


def seen_html(caught: list[dict]) -> str:
    """The known asteroids this search caught, night by night (S<n>: a source; faint: the faint list only;
    blank: where its orbit put it, nothing seen)."""
    if not caught:
        return ""
    rows = "".join(
        f"<tr><td><b>{E(c['name'])}</b></td><td>" + " · ".join(
            f"{E(n['night'][5:])} " + (f"<b>{E(n['seen'])}</b>" + (f" ({n['sigma']}σ)" if n.get('sigma') else "")
                                       if n.get("seen") else "<span class='muted'>not seen</span>")
            for n in c["nights"]) + "</td></tr>" for c in caught)
    return ("<h2>Known asteroids caught</h2><p class='muted'>Each night where the asteroid's orbit put it: the search's "
            "source (S<i>n</i>), its faint list only, or not seen. Known objects: not candidates.</p>"
            f"<table>{rows}</table>")


def build(r: dict, pics: dict | None = None, blink: bool = False) -> str:
    """``blink``: the job has a blink page beside the report (blink.html): linked at the top and at each source."""
    pics = pics or {}
    # numbered as in the blink (S1, S2 ...): the order of r["sources"]; the set-aside ones fold away at the end
    look = "".join(_source(i + 1, s, r["nights"], pics, i < MAX_PICTURED, blink) for i, s in enumerate(r["sources"])
                   if s.get("rank") not in SET_ASIDE)
    aside = [(i, s) for i, s in enumerate(r["sources"]) if s.get("rank") in SET_ASIDE]
    srcs = look + (f'<details class="aside"><summary>Set aside, not new: {len(aside)} '
                   f'({", ".join(f"{sum(1 for _, s in aside if s.get("rank") == k)} {RANK[k][0].lower()}" for k in SET_ASIDE if any(s.get("rank") == k for _, s in aside))}): '
                   'open to check them</summary>'
                   + "".join(_source(i + 1, s, r["nights"], pics, i < MAX_PICTURED, blink) for i, s in aside)
                   + "</details>" if aside else "")
    if not look and aside:
        srcs = "<p>Nothing new passed every check.</p>" + srcs
    top = ('<p class="blinktop"><a href="blink.html" target="_blank" rel="noopener">&#9654; Blink every night</a>: the nights '
           'in date order, aligned to the reference, with the RA/Dec under the pointer. Each source below opens it on '
           'its own spot.</p>' if blink else "")
    more = (f"<p>Pictures for the first {MAX_PICTURED} sources only.</p>" if len(r["sources"]) > MAX_PICTURED else "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(r['target'])} search</title><style>{CSS}{EXTRA_CSS}{advisor.CSS}{variables.CSS}{framephot.CSS}</style></head><body><main>
<header><p class="eyebrow">AstroCave Transients · search · {E(r.get('engine', ''))}</p><h1>What changed in {E(r['target'])}</h1>
<p class="lede">{verdict(r)}</p>{top}</header>
{advisor.html_box(r.get("advisor") or {}, E)}
<section><div><p class="eyebrow">Sources</p><h2>Everything that changed and passed every check</h2>
<p>Each source: the night, the reference and the difference (bright = brighter that night, dark = fainter), centred on the spot; nothing is drawn into the pictures.
σ: how far above the noise; "halves": the same in each half of the night (a real source is in both). Brightness is rough (Gaia G, from stars in the same picture): it is for finding, not reporting. To measure a source for AAVSO, follow it.</p>{more}</div>
{srcs or '<p>None.</p>'}</section>
{seen_html(r.get("asteroids_seen") or [])}
{variables.html(r.get("variables") or {}, E)}
<section><div><p class="eyebrow">Nights</p><h2>Every night</h2><p>"Shows changes to": the faintest change that night could show (6σ, rough G). "Star scatter": how much steady stars disagree with the reference after matching (over 0.15: the night measured poorly).</p></div>{nights_table(r)}{sources_note(r)}</section>
<section><div><p class="eyebrow">Checks</p><h2>What was checked</h2></div><div class="checks">{checks_html(r)}</div></section>
</main></body></html>"""
