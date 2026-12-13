"""Advisor notes: what a search's numbers mean and what to do next, in plain words.

Every note is a fixed rule over
the search's own result (no AI, nothing sent anywhere), so it is the same on every computer and costs nothing. The
AstroCave assistant can read these notes and explain them further; it never makes them up.

``notes(result)`` -> {"summary": str, "nights": [note], "sources": {"S1": [note]}, "next": [note]}; a note is
{"level": "ok" | "info" | "warn" | "bad", "text": str}.
"""

from __future__ import annotations

SOURCE_RANKS = (0, 1, 2, 3)   # the finds worth a word (the set-aside ones speak for themselves)


def _n(level: str, text: str) -> dict:
    return {"level": level, "text": text}


def _night_notes(r: dict) -> list[dict]:
    out = []
    nights = r.get("nights") or {}
    ref = r.get("reference")
    for n, v in sorted(nights.items()):
        q = v.get("quality") or {}
        why = v.get("why") or ""
        if why.startswith("washed out"):
            out.append(_n("bad", f"{n}: {why}. Not searched and never the reference; shoot it again on a darker night."))
            continue
        m = q.get("moon") or {}
        if q.get("bright") and (v.get("searched") or v.get("reference")):
            out.append(_n("warn", f"{n}: {q.get('why')}: searched, but it reaches less deep than a dark night."))
        elif q.get("moon_near") and (v.get("searched") or v.get("reference")):
            out.append(_n("warn", f"{n}: the Moon was {m.get('sep_deg', 0):.0f}° away and {m.get('lit', 0):.0%} lit; "
                                  f"the sky {q.get('sky_x', 1):.1f}x the darkest night's, so this night reaches less deep."))
        if q.get("thin") and v.get("searched"):
            out.append(_n("warn", f"{n}: only {q.get('frames')} frames. Finds seen only on such nights are held until a "
                                  "fuller night agrees."))
        if v.get("poor"):
            out.append(_n("warn", f"{n}: measured poorly ({v['poor']}); anything seen only there is listed last."))
    raw = sorted(n for n, v in nights.items() if (v.get("searched") or v.get("reference")) and not v.get("dark"))
    if raw and any(x.get("dark") for x in nights.values()):
        out.append(_n("info", f"No matching master dark for {', '.join(raw)} (other camera settings or temperature): "
                              "those frames were used raw."))
    lim = [(n, v.get("limit") or {}) for n, v in nights.items() if (v.get("limit") or {}).get("limit_mag") is not None]
    if lim:
        lim.sort(key=lambda kv: kv[1]["limit_mag"])
        lo, hi = lim[0], lim[-1]
        if len(lim) == 1:
            out.append(_n("info", f"Fake-star test: half of the artificial new stars were found down to G {hi[1]['limit_mag']} "
                                  f"on {hi[0]} ({hi[1].get('limit_sigma')}σ)."))
        else:
            out.append(_n("info", f"Fake-star test: half of the artificial new stars were found down to G {hi[1]['limit_mag']} on "
                                  f"{hi[0]} (the deepest) and G {lo[1]['limit_mag']} on {lo[0]} (the shallowest)."))
    rv = nights.get(ref) or {}
    if ref:
        out.insert(0, _n("info", f"Reference: {ref} ({rv.get('frames', '')}); every other night is compared with it."))
        rq = rv.get("quality") or {}
        chosen = any("your choice on the blink page" in (st.get("why") or "") for st in r.get("steps") or [])
        if rq.get("bright") or rq.get("moon_near") or (rq.get("sky_x") or 1) > 2:
            better = sorted((n for n, v in nights.items() if (v.get("searched") or v.get("reference")) and
                             (v.get("quality") or {}).get("sky_x") is not None),
                            key=lambda n: (nights[n]["quality"]["sky_x"]))
            alt = next((n for n in better if n != ref), None)
            # NGC 891: a chosen reference night had the Moon 31 deg away; eleven catalogued stars all
            # read about 2x brighter on both other nights
            out.insert(1, _n("warn", f"The reference {ref} had a bright sky ({rq.get('why') or 'sky ' + str(rq.get('sky_x')) + 'x the darkest'})"
                                     + ("; it is the night you chose on the blink page" if chosen else "")
                                     + ". Stars measured against it can read brighter on every other night together. "
                                     + (f"{alt} had the darkest sky: choose it as the reference" + (", or undo your choice," if chosen else "")
                                        + " and search again." if alt else "")))
    return out


def _source_notes(i: int, s: dict, r: dict) -> list[dict]:
    out = []
    one = len(s.get("nights") or []) == 1
    if s.get("identified") is True:
        k = (s.get("known") or [{}])[0]
        what = k.get("type") or k.get("catalogue") or "catalogue"
        out.append(_n("ok", f"Known: {k.get('name', '?')} ({what}). Nothing new here."))
        mo = s.get("motion") or {}
        if mo.get("ok"):   # a named asteroid's measured path, as a check of the name
            out.append(_n("info", f"Its path on {mo.get('night')}: {mo['rate_arcsec_min']}\"/min toward PA {mo['pa_deg']:.0f}° "
                                  f"over {mo['span_min']:.0f} min ({mo['points']} frames)."))
        return out
    mo = s.get("motion") or {}
    if mo.get("ok"):
        who = (mo.get("skybot") or {}).get("name")
        faint = (" (too faint in any one frame: found by adding the frames up along its path, "
                 f"{mo['synthetic']['sigma']} sigma)") if mo.get("method") == "shift-and-stack" else ""
        out.append(_n("ok" if who else "warn",
                      f"Moves {mo['rate_arcsec_min']}\"/min over {mo['span_min']:.0f} min on {mo.get('night')}{faint}: "
                      + (f"the asteroid {who}, along its path. Nothing new here." if who else
                         "an asteroid or comet that no list has there. Its positions are in the report: check them with "
                         "the Minor Planet Center's checker, and look for it again on the next night.")))
        return out
    sy = mo.get("synthetic") or {}
    if sy and not sy.get("moving"):
        # shift-and-stack settles a "possibly moving": a faint mover would add up along its path
        out.append(_n("info", f"Not a mover: its {sy['frames']} frames on {mo.get('night')} were added up along every straight "
                              f"path a body could take, and {sy.get('why')}."))
    elif mo and not mo.get("ok") and (mo.get("points") or 0) >= 4 and mo.get("rate_arcsec_min"):
        out.append(_n("warn", f"Possibly moving: about {mo['rate_arcsec_min']}\"/min toward PA {mo.get('pa_deg', 0):.0f}° over "
                              f"{mo.get('points')} frames on {mo.get('night')}, but too faint for a clean path ({mo.get('why')}). "
                              "Its positions are in the report; a fuller night would tell."))
    if s.get("track"):
        out.append(_n("warn", f"Moves over {len(s['nights'])} nights and no asteroid list has it at that place: check the "
                              "asteroid lists for that time again, then follow it on the next night."))
    elif s.get("moving"):
        out.append(_n("warn", "Moves between the two halves of its night and no asteroid list has it there: most likely an "
                              "asteroid too faint or too new for the lists. Check MPC's MPChecker for that time; it counts "
                              "only if it is seen moving on another night too."))
    if not s.get("moving") and all(q.get("kind") == "fainter / gone" for q in s.get("spots") or []) and not s.get("gaia"):
        out.append(_n("info", f"A light in the reference night ({r.get('reference')}) with no catalogued star under it, gone "
                              "on this night: most likely an asteroid passing on the reference night, or something there "
                              "that has faded. The reference night's asteroids were looked up as well."))
    fc = s.get("frames_check")
    if fc:
        lvl = "bad" if fc.get("warm_pixel") or fc.get("seen") == 0 else "ok" if fc["seen"] >= max(2, fc["of"] // 2) else "warn"
        out.append(_n(lvl, "Single frames: " + fc["verdict"] + "."))
    g = s.get("gaia")
    if g and not s.get("moving"):
        out.append(_n("info", f"A catalogued star (G {g['G']:.1f}) sits {g['sep_arcsec']}″ away: this is a known star that "
                              "measured differently, not a new object. It matters only if it really varies; no variable "
                              "catalogue lists it."))
    elif not s.get("moving"):
        out.append(_n("warn", "No catalogued star there (to about G 16): if real, it is new or a faint star that brightened."))
    rb = s.get("real_score")
    if rb is not None:
        out.append(_n("ok" if rb >= 0.7 else "bad" if rb < 0.3 else "info",
                      f"Real-or-false sorter: {rb:.2f} ({'looks real' if rb >= 0.7 else 'looks false' if rb < 0.3 else 'undecided'}; "
                      "trained on this rig's own fake stars and your verdicts)."))
    if one and not s.get("moving"):
        out.append(_n("warn", "Seen on one night only: it needs a second night before it counts."))
    for f in s.get("flags") or []:
        if "held" in f:
            out.append(_n("info", "Held: " + f + "."))
    good = (fc is None or (fc.get("seen", 0) >= 2 and not fc.get("warm_pixel"))) and not s.get("poor_only")
    if good and not one and not g and s.get("identified") is False:
        out.append(_n("bad", "Worth following: on more than one night, in the single frames, at no catalogued star. "
                             "Use Follow for a measured brightness before anything is reported."))
    return out


def notes(r: dict) -> dict:
    nights = _night_notes(r)
    sources = {}
    for i, s in enumerate(r.get("sources") or []):
        if s.get("rank") in SOURCE_RANKS:
            got = _source_notes(i + 1, s, r)
            if got:
                sources[f"S{i + 1}"] = got
    nxt = []
    nn = r.get("nights") or {}
    usable = [n for n, v in nn.items() if v.get("searched") or v.get("reference")]
    if len(usable) < 2:
        nxt.append(_n("warn", f"Only {len(usable)} usable night: nothing could be compared. The next clear, dark night of "
                              "this object makes the first real search."))
    elif len(usable) < 3:
        nxt.append(_n("info", f"Only {len(usable)} usable night{'s' if len(usable) != 1 else ''}: a third clear night makes "
                              "a one-night find a two-night one, or rules it out."))
    worth = [k for k, v in sources.items() if any(x["text"].startswith("Worth following") for x in v)]
    if worth:
        nxt.append(_n("bad", f"Follow {', '.join(worth)} (Follow measures it against AAVSO comparison stars)."))
    washed = [n for n, v in nn.items() if str(v.get("why", "")).startswith("washed out")]
    if washed:
        nxt.append(_n("info", f"Washed-out night{'s' if len(washed) != 1 else ''} {', '.join(sorted(washed))}: you can hide "
                              f"{'them' if len(washed) != 1 else 'it'} on the blink page; the planner now keeps targets away from the Moon."))
    single = [k for k, v in sources.items() if any(x["text"].startswith("Single frames: not in any") for x in v)]
    if single:
        nxt.append(_n("info", f"{', '.join(single)}: only in the stack, not in any frame; most likely noise. Dismiss on the "
                              "blink page, or wait for the next night."))
    vr = r.get("variables") or {}
    if vr.get("stars"):   # the known variables' own record
        far = [v for v in vr["stars"] if v.get("far")]
        chg = [v for v in vr["stars"] if v.get("changed") and not v.get("far")]
        for v in far[:3]:
            nxt.append(_n("warn", f"Known variable {v['name']} ({v.get('type') or '?'}): {v.get('note')}. Look at it on the blink "
                                  "page; if it is real, it is worth following and reporting."))
        if chg:
            names = ", ".join(f"{v['name']} ({v.get('type') or '?'}, " + (
                f"{abs(max(v['within'], key=lambda q: abs(q['mag']))['mag']):.2f} mag within a night"
                if v.get("within") and not (v.get("spread") or 0) >= 0.12 else f"{v.get('spread') or 0:.2f} mag") + ")" for v in chg[:4])
            nxt.append(_n("info", f"Known variables: {vr['measured']} measured, {len(chg)} changed as such stars "
                                  f"do: {names}{' and more' if len(chg) > 4 else ''}. Their nights"
                                  + (" and frames" if vr.get("method") == "frames" else "") + " are in the report."))
        elif not far:
            lim = f" (these nights show changes from about {vr['shows_changes_from_mag']:.2g} mag)" if vr.get("shows_changes_from_mag") else ""
            nxt.append(_n("info", f"Known variables: {vr['measured']} measured, none changed between nights by more than "
                                  f"its errors{lim}. Their nights are in the report."))
    if not worth:
        nxt.append(_n("ok", "Nothing to report from this search."))
    s = r.get("summary") or {}
    summary = (f"{len(usable)} usable night{'s' if len(usable) != 1 else ''}; "
               f"{s.get('known', 0)} known, {s.get('unidentified', 0)} unidentified; "
               + ("worth following: " + ", ".join(worth) if worth else "nothing worth following"))
    return {"summary": summary, "nights": nights, "sources": sources, "next": nxt}


def html_box(adv: dict, esc) -> str:
    """The notes as an HTML section (the report and the blink page share it)."""
    if not adv:
        return ""
    sym = {"ok": "✓", "info": "•", "warn": "⚠", "bad": "!"}
    li = lambda n: f'<li class="adv-{n["level"]}"><span aria-hidden="true">{sym.get(n["level"], "•")}</span> {esc(n["text"])}</li>'  # noqa: E731
    parts = [f'<p class="advsum">{esc(adv.get("summary", ""))}</p>']
    if adv.get("next"):
        parts.append("<h3>What to do</h3><ul>" + "".join(li(n) for n in adv["next"]) + "</ul>")
    if adv.get("nights"):
        parts.append("<h3>Nights</h3><ul>" + "".join(li(n) for n in adv["nights"]) + "</ul>")
    if adv.get("sources"):
        parts.append("<h3>Finds</h3>" + "".join(f"<p><b>{esc(k)}</b></p><ul>" + "".join(li(n) for n in v) + "</ul>"
                                               for k, v in adv["sources"].items()))
    return '<section class="advisor" id="advisor"><p class="eyebrow">Advisor</p><h2>Advisor notes</h2>' + "".join(parts) + "</section>"


CSS = """
.advisor ul{list-style:none;padding-left:0;margin:6px 0 12px} .advisor li{margin:4px 0}
.advisor h3{font:600 15px/1.3 var(--display, inherit);margin:14px 0 4px} .advsum{font-weight:600}
.adv-ok span{color:var(--ok,#16a34a)} .adv-warn span{color:var(--warn,#d97706)} .adv-bad span{color:var(--bad,#dc2626)} .adv-info span{color:var(--ink-3,#888)}
"""
