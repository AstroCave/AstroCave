"""Verify a candidate in new frames (the TESS follow-up, step 4).

After a candidate has been re-shot, this answers "is it real, is it new, and what do I report?":

  measure    the follow pipeline (acave_transients.run) over every night of the target: plate solved and checked,
             AAVSO chart stars with a check star held out, PSF photometry with honest "fainter than" limits
  compare    the nights from ``since`` on (the event: TESS's peak, or the night it was found) against the nights
             before it: seen now and not before (deep enough to tell) is new; seen before at the same brightness is
             something that was always there
  look up    TNS (if a TNS bot is set up), VSX, SIMBAD and Gaia within a ground-sized radius, and SkyBoT for a known
             asteroid at the night's mid-time (from the Earth's centre: the site is not sent)
  draft      a TNS discovery report (new and unknown) or the AAVSO file (already named): drafts only, the user
             reviews and sends them; AstroCave never submits anything

Nothing is drawn on the pictures; the comparison pictures are the follow pipeline's own, plus links to Pan-STARRS
and Legacy Survey at the position.
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from typing import Callable

RADIUS_ARCSEC = 8.0      # a ground-based match: a few of our pixels, not a TESS pixel
NEW_BY_MAG = 0.5         # "not there before" needs a limit at least this much fainter than now


def _detected(r: dict) -> bool:
    return bool(r.get("reportable") and r.get("detected") and r.get("mag") is not None)


def _cv(r: dict) -> bool:
    return not any(str(f).startswith("filter:") for f in r.get("flags") or [])


def compare(rows: list[dict], since: str) -> dict:
    """The nights from ``since`` (YYYY-MM-DD) on against the nights before."""
    rows = sorted([r for r in rows if _cv(r)], key=lambda r: r.get("mid_utc") or r.get("night") or "")
    after = [r for r in rows if (r.get("night") or "") >= since] if since else rows[-1:]
    before = [r for r in rows if r not in after]
    seen_now = [r for r in after if _detected(r)]
    seen_before = [r for r in before if _detected(r)]
    limits_before = [r for r in before if not _detected(r) and r.get("limit") is not None]
    out = {"since": since, "nights_after": len(after), "nights_before": len(before),
           "seen_now": seen_now, "seen_before": seen_before, "first": None, "last_non_detection": None}
    if seen_now:
        first = min(seen_now, key=lambda r: r.get("mid_utc") or r["night"])
        out["first"] = first
        brightest = min(r["mag"] for r in seen_now)
        earlier = [r for r in limits_before if (r.get("mid_utc") or r["night"]) < (first.get("mid_utc") or first["night"])]
        if earlier:
            out["last_non_detection"] = max(earlier, key=lambda r: r.get("mid_utc") or r["night"])
        deep = [r for r in limits_before if r["limit"] >= brightest + NEW_BY_MAG]
        if seen_before:
            old = min(r["mag"] for r in seen_before)
            out["kind"] = "always there" if abs(old - brightest) < NEW_BY_MAG else "brightened"
            out["text"] = (f"seen before {since or 'the event'} too ({old:.2f}; now {brightest:.2f}): "
                           + ("the same brightness: something that was always there" if out["kind"] == "always there"
                              else f"{old - brightest:+.2f} mag brighter now: a variable or an outburst"))
        elif deep:
            out["kind"] = "new"
            out["text"] = (f"new: {brightest:.2f} now, and fainter than {max(r['limit'] for r in deep):.1f} on "
                           f"{len(deep)} night(s) before")
        else:
            out["kind"] = "seen, history shallow"
            out["text"] = (f"seen now at {brightest:.2f}; the nights before are not deep enough to say it was not "
                           "there" if limits_before else f"seen now at {brightest:.2f}; no earlier nights to compare")
    elif after:
        lim = [r["limit"] for r in after if r.get("limit") is not None]
        out["kind"] = "not seen"
        out["text"] = ("not seen in the new frames" + (f": fainter than {max(lim):.1f}" if lim else "")
                       + (f" (it was {min(r['mag'] for r in seen_before):.2f} before)" if seen_before else ""))
    else:
        out["kind"] = "no new nights"
        out["text"] = f"no night of this target on or after {since}: re-shoot it first" if since else "no nights"
    return out


def identify(xm: dict) -> dict:
    """What the catalogues hold at the position (ground-sized radius). Look-ups that failed never count as "nothing
    there" (with VizieR and SIMBAD down, a known variable would have read as unknown)."""
    failed = {str(e).split(":")[0].strip().lower() for e in xm.get("errors") or []}
    if xm.get("skybot"):
        a = xm["skybot"][0]
        return {"kind": "asteroid", "name": str(a.get("name") or ""), "text": f"a known asteroid: {a.get('name')}"}
    if xm.get("tns"):
        t = xm["tns"][0]
        return {"kind": "tns", "name": str(t.get("name") or ""),
                "text": f"already reported to TNS: {t.get('name')} {t.get('type') or ''}".strip()}
    if xm.get("vsx"):
        v = xm["vsx"][0]
        return {"kind": "vsx", "name": str(v.get("name") or ""), "text": f"a known variable (VSX): {v.get('name')} [{v.get('type')}]"}
    for s in xm.get("simbad") or []:
        ot = str(s.get("otype", ""))
        if ot in ("SN*", "SN", "Nova", "No*", "NL*", "CV*", "DN*", "QSO", "AGN", "Sy1", "Sy2", "Bla", "BLL"):
            return {"kind": "simbad", "name": str(s.get("name") or ""), "text": f"known to SIMBAD: {s.get('name')} [{ot}]"}
    stars = [g for g in xm.get("gaia") or [] if (g.get("sep_arcsec") or 99) < 2.0]
    if stars:
        g = min(stars, key=lambda g: g.get("gmag") or 99)
        return {"kind": "star", "name": f"Gaia DR3 {g.get('source_id')}",
                "text": f"a catalogued star sits there (Gaia G {g.get('gmag')}): a variable star, not a new object, "
                        "unless it is far brighter than G"}
    missing = [k for k in ("vsx", "simbad") if k in failed]
    if missing:
        return {"kind": "unchecked", "name": "", "text": f"not checked: {' and '.join(m.upper() for m in missing)} could "
                "not be reached, so a known star or variable cannot be ruled out (use the links, or verify again later)"}
    return {"kind": "none", "name": "", "text": "nothing known at the position"}


def tns_draft(name: str, ra: float, dec: float, cmp: dict, instrument: str, reporter: str) -> dict | None:
    """The TNS AT report's content (their bulk-report fields), for the user to review and send. None when there is
    nothing new to report."""
    first, non = cmp.get("first"), cmp.get("last_non_detection")
    if cmp.get("kind") != "new" or not first:
        return None
    def when(r):
        return str(r.get("mid_utc") or r["night"]).replace("T", " ").rstrip("Z")
    draft = {
        "ra": {"value": f"{ra:.6f}", "error": "1.0", "units": "arcsec"},
        "dec": {"value": f"{dec:.6f}", "error": "1.0", "units": "arcsec"},
        "reporting_group": "(your TNS group, e.g. none)",
        "discovery_data_source": "(your data source / observatory)",
        "reporter": reporter or "(your name as it appears in TNS)",
        "discovery_datetime": when(first),
        "at_type": "1 (PSN: a possible supernova; 0 = other, 2 = possible nova...)",
        "internal_name": name,
        "remarks": "Found by AstroCave's search; measured against AAVSO chart stars (unfiltered, CV).",
        "photometry": [{"obsdate": when(r), "flux": f"{r['mag']:.2f}", "flux_error": f"{(r.get('err') or 0.1):.2f}",
                        "flux_units": "ABMag (TNS asks for a unit: CV is close to V)", "filter": "Clear-",
                        "instrument": instrument, "exptime": str(r.get("frames") or ""),
                        "observer": reporter or "(you)"} for r in cmp["seen_now"]],
    }
    if non:
        draft["non_detection"] = {"obsdate": when(non), "limiting_flux": f"{non['limit']:.1f}",
                                  "flux_units": "ABMag", "filter": "Clear-", "instrument": instrument}
    else:
        draft["non_detection"] = {"archiveid": "(no earlier night of yours: TNS asks for a last non-detection or an "
                                               "archive, e.g. PS1 / DSS)"}
    return draft


def run(name: str, ra: float, dec: float, since: str, rows_result: dict, xm: dict, instrument: str = "",
        reporter: str = "", aavso_text: str = "") -> dict:
    cmp = compare(rows_result.get("rows") or [], since)
    ident = identify(xm)
    res = {"object": name, "ra_deg": ra, "dec_deg": dec, "since": since, "compare": cmp, "identified": ident,
           "lookup_errors": xm.get("errors") or [], "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    tns = None
    if ident["kind"] == "asteroid":
        verdict = ("asteroid", f"{ident['text']}: not a transient")
    elif cmp["kind"] == "new" and ident["kind"] in ("none",):
        tns = tns_draft(name, ra, dec, cmp, instrument, reporter)
        verdict = ("report to TNS", cmp["text"] + "; nothing known there: a TNS draft is below for you to check and send")
    elif ident["kind"] in ("tns", "vsx", "simbad") and cmp.get("seen_now"):
        verdict = ("report to AAVSO", f"{ident['text']}; " + cmp["text"]
                   + ("; the AAVSO file is below" if aavso_text else "; no AAVSO file (set your observer code)"))
    elif cmp["kind"] == "new" and ident["kind"] == "star":
        verdict = ("variable star?", cmp["text"] + f"; but {ident['text']}")
    else:
        verdict = (cmp["kind"], cmp["text"] + (f"; {ident['text']}" if ident["kind"] != "none" else ""))
    res["verdict"] = {"kind": verdict[0], "text": verdict[1]}
    res["tns_draft"] = tns
    res["aavso"] = bool(aavso_text) and verdict[0] == "report to AAVSO"
    return res


def report(res: dict, follow_html: str = "", aavso_text: str = "") -> str:
    """The verify page (shown sandboxed in the gallery): the verdict, the comparison, the look-ups, the drafts, then
    the follow pipeline's own report (its pictures and light curve) below."""
    e = html.escape
    v, cmp, ident = res["verdict"], res["compare"], res["identified"]
    ra, dec = res["ra_deg"], res["dec_deg"]
    links = (f'<a href="https://ps1images.stsci.edu/cgi-bin/ps1cutouts?pos={ra:.5f}+{dec:+.5f}&filter=color" '
             f'target="_blank" rel="noopener">Pan-STARRS</a> · '
             f'<a href="https://www.legacysurvey.org/viewer?ra={ra:.5f}&dec={dec:.5f}&layer=ls-dr10&zoom=15" '
             f'target="_blank" rel="noopener">Legacy Survey</a> · '
             f'<a href="https://www.wis-tns.org/search?ra={ra:.5f}&decl={dec:.5f}&radius=10&coords_unit=arcsec" '
             f'target="_blank" rel="noopener">TNS here</a>')
    rows = "".join(f"<tr><td>{e(r['night'])}</td><td>{e(str(r.get('mid_utc') or ''))}</td><td>"
                   + (f"<b>{r['mag']:.2f}</b> ± {(r.get('err') or 0):.2f}" if _detected(r) else
                      f"fainter than {r['limit']:.1f}" if r.get("limit") is not None else "not measured")
                   + f"</td><td>{'after' if (r.get('night') or '') >= (cmp.get('since') or '') else 'before'}</td></tr>"
                   for r in cmp.get("seen_before", []) + cmp.get("seen_now", []))
    tns = res.get("tns_draft")
    tns_html = (f"<h2>TNS discovery report (draft: check it, then send it yourself)</h2>"
                f"<p>On wis-tns.org: log in, <i>Report → AT report</i>, and copy these in (or send it with your TNS "
                f"bot). Fields in parentheses are yours to fill.</p><pre>{e(json.dumps(tns, indent=1, ensure_ascii=False))}</pre>"
                if tns else "")
    av = (f"<h2>AAVSO file (draft: upload it yourself in WebObs)</h2><pre>{e(aavso_text)}</pre>"
          if res.get("aavso") and aavso_text else "")
    body = re.sub(r"(?is)^.*?<body[^>]*>|</body>.*$", "", follow_html) if follow_html else ""
    errs = "".join(f"<li>{e(x)}</li>" for x in res.get("lookup_errors") or [])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Verify: {e(res['object'])}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:16px;max-width:960px}}table{{border-collapse:collapse}}
td,th{{border-bottom:1px solid #ccc;padding:4px 8px;text-align:left}}pre{{background:#f4f4f4;padding:8px;overflow:auto}}
.v{{font-size:19px;margin:10px 0}}</style></head><body>
<h1>Verify: {e(res['object'])}</h1>
<p>RA {ra:.5f}°, Dec {dec:+.5f}° · event {e(cmp.get('since') or '?')} · {e(res['utc'])} · {links}</p>
<p class="v"><b>{e(v['kind'])}:</b> {e(v['text'])}</p>
<h2>Before and after</h2><table><tr><th>Night</th><th>Mid-time (UTC)</th><th>Measured (CV)</th><th></th></tr>{rows or '<tr><td colspan=4>no night measured</td></tr>'}</table>
<p>{e(cmp.get('text', ''))}</p>
<h2>What is known there</h2><p>{e(ident['text'])} (within {RADIUS_ARCSEC:.0f}″)</p>
{('<p>Look-ups that failed: </p><ul>' + errs + '</ul>') if errs else ''}
{tns_html}{av}
<p>Nothing was sent anywhere: the drafts are yours to check and send.</p>
{('<hr><h2>The measurements (the follow report)</h2>' + body) if body else ''}
</body></html>"""


class _mirrors:
    """CDS's Harvard mirrors for VizieR and SIMBAD, for the length of a ``with``."""

    def __enter__(self):
        self.saved = []
        try:
            from astroquery.vizier import conf as vconf   # noqa: PLC0415
            self.saved.append((vconf, "server", vconf.server))
            vconf.server = "vizier.cfa.harvard.edu"
        except Exception:  # noqa: BLE001
            pass
        try:
            from astroquery.simbad import conf as sconf   # noqa: PLC0415
            self.saved.append((sconf, "server", sconf.server))
            sconf.server = "simbad.cfa.harvard.edu"
        except Exception:  # noqa: BLE001
            pass
        return self

    def __exit__(self, *exc):
        for obj, name, value in self.saved:
            setattr(obj, name, value)
        return False


def lookups(ra: float, dec: float, mid_jd: float | None, tns: bool = True) -> dict:
    """The catalogue look-ups (acave_tess.crossmatch's queries, ground-sized radius; SkyBoT from the Earth's centre)."""
    import astropy.units as u   # noqa: PLC0415
    from astropy.coordinates import SkyCoord   # noqa: PLC0415
    from acave_tess import crossmatch as xmod   # noqa: PLC0415
    c = SkyCoord(ra * u.deg, dec * u.deg)
    r = RADIUS_ARCSEC * u.arcsec
    out, errs = {}, []
    queries: list[tuple[str, Callable]] = [("vsx", xmod.query_vsx), ("simbad", xmod.query_simbad),
                                           ("gaia", xmod.query_gaia)]
    if tns:
        queries.insert(0, ("tns", xmod.query_tns))
    def ask(key, fn):
        try:
            return fn(c, r)
        except Exception as exc:  # noqa: BLE001 - one dead service never stops the check
            return [], f"{key}: {exc}"
    for key, fn in queries:
        rows, err = ask(key, fn)
        if err and key in ("vsx", "simbad", "gaia"):
            # CDS's own VizieR and SIMBAD can answer 404 for hours while their Harvard mirrors still work
            with _mirrors():
                rows2, err2 = ask(key, fn)
            if not err2:
                rows, err = rows2, None
        out[key] = rows
        if err:
            errs.append(err)
    if mid_jd:
        try:
            from astropy.time import Time   # noqa: PLC0415
            from astroquery.imcce import Skybot   # noqa: PLC0415
            tab = Skybot.cone_search(c, 1 * u.arcmin, Time(mid_jd, format="jd"), location="500")
            out["skybot"] = [{"name": str(row["Name"]), "sep_arcsec": round(float(row["centerdist"]), 1)}
                             for row in tab if float(row["centerdist"]) < 30]
        except Exception as exc:  # noqa: BLE001
            out["skybot"] = []
            if "No solar system object" not in str(exc):
                errs.append(f"SkyBoT: {exc}")
    out["errors"] = errs
    return out
