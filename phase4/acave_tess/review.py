"""Turn a shortlist into a page you can review by eye.

For each of the top candidates: re-download a small cutout around it, redo the
search, plot reference / difference / light curve, and write review.html with
the plot, the numbers, and one-click links to sky surveys and TNS. A
`verdict` column is left blank in review.csv for your notes.
"""
from __future__ import annotations

import html
import os

import numpy as np
import pandas as pd

from .fetch import to_coord, download_cutouts, load_cutout
from .diffimg import detect, box3
from .crossmatch import crossmatch, verdict
from .pipeline import plot_candidate, _drop
from pathlib import Path


def links(ra, dec):
    return {
        "Legacy Survey": f"https://www.legacysurvey.org/viewer?ra={ra:.5f}&dec={dec:.5f}&layer=ls-dr10&zoom=15&mark={ra:.5f},{dec:.5f}",
        "Aladin (DSS/PanSTARRS)": f"https://aladin.cds.unistra.fr/AladinLite/?target={ra:.5f}%20{dec:+.5f}&fov=0.08",
        "TNS cone 30\"": f"https://www.wis-tns.org/search?ra={ra:.5f}&decl={dec:.5f}&radius=30&coords_unit=arcsec",
        "SIMBAD 1'": f"https://simbad.harvard.edu/simbad/sim-coo?Coord={ra:.5f}+{dec:+.5f}&Radius=1&Radius.unit=arcmin",
        "VizieR 1'": f"https://vizier.cfa.harvard.edu/viz-bin/VizieR?-c={ra:.5f}+{dec:+.5f}&-c.rs=60",
    }


def run_review(shortlist_csv, outdir="review", top=30, min_score=0.0, size=25, cache_dir="tess_cache",
               keep=False, mode="general", recheck=True, tns_csv=None):
    os.makedirs(os.path.join(outdir, "plots"), exist_ok=True)
    df = pd.read_csv(shortlist_csv)
    if "real_score" in df:
        df = df[df["real_score"].fillna(0) >= min_score].sort_values("real_score", ascending=False)
    df = df.head(top).reset_index(drop=True)
    for col in ("status", "match", "xmatch_errors"):
        if col not in df:
            df[col] = ""
        df[col] = df[col].astype(object).where(df[col].notna(), "")
    rows = []
    for i, r in df.iterrows():
        coord = to_coord(r["ra"], r["dec"])
        s = int(r["sector"])
        tag = f"{i + 1:03d}_{str(r.get('field', 'f'))}_S{s}"
        print(f"[{i + 1}/{len(df)}] {tag}", flush=True)
        img = ""
        new_status = None
        if recheck:
            try:
                xm = crossmatch(coord, epoch_mjd=float(r["mjd_peak"]), tns_csv=tns_csv)
                new_status, new_match = verdict(xm, dict(class_guess=str(r.get("class_guess", ""))))
                df.loc[i, "status"], df.loc[i, "match"] = new_status, new_match
                df.loc[i, "xmatch_errors"] = "; ".join(xm["errors"])
                r = df.loc[i]
            except Exception as exc:
                print(f"   ! cross-match: {exc}")
        try:
            paths = download_cutouts(coord, size=size, sectors=[s], cache_dir=cache_dir, verbose=False)
            if paths:
                cube = load_cutout(paths[0])
                if not keep:
                    _drop(paths[0], cache_dir)
                cands, dr, _ = detect(cube, mode=mode)
                x, y = [float(v) for v in cube.wcs.all_world2pix(coord.ra.deg, coord.dec.deg, 0)]
                near = sorted(cands, key=lambda c: np.hypot(c["x"] - x, c["y"] - y))
                if near and np.hypot(near[0]["x"] - x, near[0]["y"] - y) < 2.5:
                    c = near[0]
                else:  # not re-detected in the small cutout: still plot that spot
                    xi, yi = int(round(x)), int(round(y))
                    lc = box3(dr.diff)[:, yi, xi]
                    err = float(np.sqrt(box3(np.where(np.isfinite(dr.sigma), dr.sigma, 0) ** 2)[yi, xi]))
                    ipk = int(np.argmax(lc))
                    c = dict(x=xi, y=yi, ra=coord.ra.deg, dec=coord.dec.deg, sector=s,
                             t_peak_btjd=float(dr.tbin[ipk]), t_start_btjd=float(dr.tbin[ipk]),
                             t_end_btjd=float(dr.tbin[ipk]), class_guess="not re-detected",
                             _lc=(dr.tbin, lc, err))
                c["status"] = new_status or r.get("status", "")
                img = os.path.join("plots", f"{tag}.png")
                plot_candidate(c, dr, os.path.join(outdir, img))
        except Exception as exc:
            print(f"   ! {exc}")
        # the TESS event in context: ZTF round the event, Pan-STARRS near it, a picture, Aladin
        ev = {}
        try:
            from acave_transients import history
            em = r.get("peak_tmag_diff")
            ev = history.tess_event(float(r["ra"]), float(r["dec"]), float(r["mjd_peak"]),
                                    Path.home() / "ACave-dev" / "transients" / "catalogues" / "history",
                                    event_mag=float(em) if em is not None and str(em) != "nan" else None)
            df.loc[i, "ztf_event"] = (ev.get("ztf") or {}).get("verdict", "ZTF not reachable")
            p = ev.get("ps1") or {}
            df.loc[i, "ps1_near"] = (f"{p['n']} objects within 30\" ({p['galaxies']} galaxies)" if p else "Pan-STARRS not reachable")
            r = df.loc[i]
        except Exception as exc:
            print(f"   ! public record: {exc}")
        rows.append((r, img, tag, ev))
    _write_html(rows, os.path.join(outdir, "review.html"))
    out = df.copy()
    out["plot"] = [im for _, im, _, _ in rows]
    out["verdict"] = ""
    out.to_csv(os.path.join(outdir, "review.csv"), index=False)
    print(f"\nopen {os.path.join(outdir, 'review.html')}  (notes go in {os.path.join(outdir, 'review.csv')})")


def _write_html(rows, path):
    cards = []
    for r, img, tag, ev in rows:
        ra, dec = float(r["ra"]), float(r["dec"])
        lk = " · ".join(f'<a href="{u}" target="_blank">{html.escape(n)}</a>' for n, u in links(ra, dec).items())
        facts = [("score", r.get("real_score")), ("class", r.get("class_guess")),
                 ("peak Tmag (diff)", r.get("peak_tmag_diff")), ("peak MJD", r.get("mjd_peak")),
                 ("rise d", r.get("rise_days")), ("duration d", r.get("duration_days")),
                 ("S/N", r.get("peak_sigma_ap")), ("common-mode", r.get("common_mode")),
                 ("status", r.get("status")), ("match", r.get("match"))]
        ft = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
                     for k, v in facts if v is not None and str(v) != "nan")
        im = f'<img src="{html.escape(img)}" loading="lazy">' if img else '<div class="noimg">no plot (re-detection failed)</div>'
        pub = ""
        if ev:
            z, p = ev.get("ztf"), ev.get("ps1")
            zl = html.escape(z["verdict"]) if z else "ZTF not reachable just now"
            objs = "".join(f"<li>{html.escape(o['oid'])}: {o['sep_arcsec']}\" away, {o['band']} {o['baseline']:.2f} "
                           f"(scatter {o['scatter']:.2f}), brightest in the window {o['event_mag']:.2f} on {o['event_date']}"
                           f"{' <b>brighter</b>' if o['brightened'] else ''}</li>" for o in (z or {}).get("objects", [])[:5])
            pl = (f"Pan-STARRS within 30\": {p['n']} objects ({p['galaxies']} galaxies); brightest r "
                  + ", ".join(f"{o['r']:.1f}{' (galaxy)' if o['extended'] else ''} at {o['sep_arcsec']}\"" for o in p["brightest"][:3])
                  if p else "Pan-STARRS not reachable just now")
            pic = (f'<figure><img src="{ev["picture"]}" alt="Pan-STARRS 2010-14" style="width:240px">'
                   '<figcaption>Pan-STARRS 2010-14, 2′, north up</figcaption></figure>') if ev.get("picture") else ""
            pub = (f'<div class="pub"><h3>Public record round the event</h3><p class="{"ok" if z and z.get("confirmed") else ""}">{zl}</p>'
                   f'{"<ul>" + objs + "</ul>" if objs else ""}<p>{pl}</p>{pic}'
                   f'<p><a href="{html.escape(ev["aladin"])}" target="_blank">Open in Aladin</a></p></div>')
        cards.append(f'''<section><h2>{html.escape(tag)} <small>RA {ra:.5f} Dec {dec:+.5f}</small></h2>
{im}<div class="meta"><table>{ft}</table><p>{lk}</p></div>{pub}</section>''')
    page = f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TESS candidate review</title><style>
body{{font:14px system-ui,sans-serif;margin:16px;background:#fff;color:#111}}
section{{border-bottom:1px solid #ddd;padding:12px 0}} h2{{font-size:16px;margin:0 0 8px}} small{{color:#666;font-weight:normal}}
img{{max-width:100%;height:auto}} .meta{{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start}}
th{{text-align:left;padding-right:10px;color:#555;font-weight:normal}} .pub h3{{font-size:14px;margin:8px 0 4px}} .pub .ok{{color:#0a7d32;font-weight:600}} a{{color:#0b57d0}} .noimg{{color:#999}}
@media (prefers-color-scheme:dark){{body{{background:#111;color:#eee}} th{{color:#aaa}} a{{color:#8ab4f8}} section{{border-color:#333}}}}
</style></head><body><h1>TESS transient candidates</h1>
<p>Check each one: is it a point source in the difference image? Is anything at that spot in Legacy Survey / Pan-STARRS?
Is it already in TNS? Write your call in review.csv (verdict column).</p>
{"".join(cards)}</body></html>'''
    with open(path, "w") as fh:
        fh.write(page)
