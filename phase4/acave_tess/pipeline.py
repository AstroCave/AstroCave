"""High-level search and validation runs."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from .fetch import download_cutouts, load_cutout, get_sectors, btjd_to_mjd, to_coord
from .diffimg import detect
from .crossmatch import crossmatch, verdict


def plot_candidate(cand, dr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tb, lc, err = cand["_lc"]
    x, y = cand["x"], cand["y"]
    ipk = int(np.argmin(np.abs(dr.tbin - cand["t_peak_btjd"])))
    h = 6
    ys = slice(max(y - h, 0), y + h + 1)
    xs = slice(max(x - h, 0), x + h + 1)
    fig = plt.figure(figsize=(11, 3.4))
    ax1 = fig.add_subplot(1, 3, 1)
    ref = dr.ref[ys, xs]
    ax1.imshow(np.arcsinh(ref - np.nanmin(ref)), origin="lower", cmap="gray")
    ax1.set_title("reference")
    ax2 = fig.add_subplot(1, 3, 2)
    d = dr.diff[ipk, ys, xs]
    v = np.nanpercentile(np.abs(d), 99)
    ax2.imshow(d, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
    ax2.set_title(f"difference at peak (BTJD {cand['t_peak_btjd']:.2f})")
    for a in (ax1, ax2):
        a.plot(x - xs.start, y - ys.start, "+", color="lime", ms=12)
        a.set_xticks([]); a.set_yticks([])
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.errorbar(tb, lc, yerr=err, fmt=".", ms=3, color="k", alpha=0.7)
    ax3.axvspan(cand["t_start_btjd"], cand["t_end_btjd"], color="orange", alpha=0.2)
    ax3.axhline(0, color="gray", lw=0.5)
    ax3.set_xlabel("BTJD"); ax3.set_ylabel("diff flux (e-/s)")
    ax3.set_title(f"{cand['class_guess']} | {cand.get('status', '')}", fontsize=9)
    fig.suptitle(f"S{cand['sector']} RA {cand['ra']:.5f} Dec {cand['dec']:.5f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def search_cube(cube, mode="general", xmatch=True, tns_csv=None, outdir=None, plots=True,
                tag="", model=None, xmatch_min_score=0.3, **kw):
    cands, dr, params = detect(cube, mode=mode, **kw)
    if model:
        from .vetting import score
        score(cands, model)
        cands.sort(key=lambda c: -c.get("real_score", 0))
    for i, c in enumerate(cands):
        c["cand_id"] = f"{tag}S{cube.sector:02d}_{i:03d}"
        low = model and c.get("real_score") is not None and c["real_score"] < xmatch_min_score
        if xmatch and low:
            c["status"], c["match"] = "low vetting score", ""
        elif xmatch:
            xm = crossmatch(SkyCoord(c["ra"] * u.deg, c["dec"] * u.deg), epoch_mjd=c["mjd_peak"],
                            tns_csv=tns_csv)
            c["status"], c["match"] = verdict(xm, c)
            c["xmatch_errors"] = "; ".join(xm["errors"])
            c["_xm"] = xm
        else:
            c["status"], c["match"] = ("artifact" if c["class_guess"].startswith(("artifact", "moving"))
                                       else "not cross-matched"), ""
        if plots and outdir:
            os.makedirs(os.path.join(outdir, "plots"), exist_ok=True)
            plot_candidate(c, dr, os.path.join(outdir, "plots", f"{c['cand_id']}.png"))
    return cands, dr, params


def _drop(path, cache_dir):
    """Delete a cached cutout and forget it in the manifest."""
    import json
    try:
        os.remove(path)
        mpath = os.path.join(cache_dir, "manifest.json")
        if os.path.exists(mpath):
            with open(mpath) as fh:
                m = json.load(fh)
            m = {k: v for k, v in m.items() if v != path}
            with open(mpath, "w") as fh:
                json.dump(m, fh, indent=1)
    except OSError:
        pass


def _public(cands):
    return [{k: v for k, v in c.items() if not k.startswith("_")} for c in cands]


def search_region(coord, size=50, sectors=None, mode="general", cache_dir="tess_cache",
                  outdir="results", xmatch=True, tns_csv=None, tag="", keep=True, **kw):
    os.makedirs(outdir, exist_ok=True)
    paths = download_cutouts(coord, size=size, sectors=sectors, cache_dir=cache_dir)
    allc = []
    for p in paths:
        cube = load_cutout(p)
        if not keep:
            _drop(p, cache_dir)
        print(f"  sector {cube.sector} cam {cube.camera} ccd {cube.ccd}: {len(cube.time)} frames")
        try:
            cands, _, _ = search_cube(cube, mode=mode, xmatch=xmatch, tns_csv=tns_csv,
                                      outdir=outdir, tag=tag, **kw)
        except ValueError as exc:
            print(f"  ! skipped: {exc}")
            continue
        print(f"    {len(cands)} candidates")
        allc += cands
    return allc


def write_results(cands, outdir):
    os.makedirs(outdir, exist_ok=True)
    df = pd.DataFrame(_public(cands))
    df.to_csv(os.path.join(outdir, "candidates.csv"), index=False)
    if len(df):
        unk = df[df["status"].astype(str).str.startswith("UNKNOWN")]
        unk.to_csv(os.path.join(outdir, "candidates_unknown.csv"), index=False)
        with open(os.path.join(outdir, "xmatch.json"), "w") as fh:
            json.dump({c["cand_id"]: c.get("_xm", {}) for c in cands}, fh, indent=1, default=str)
        print(f"\n{len(df)} candidates, {len(unk)} with no catalog counterpart -> "
              f"{os.path.join(outdir, 'candidates_unknown.csv')}")
        print(df["status"].value_counts().to_string())
    else:
        print("\nno candidates")
    return df


def validate(known_csv, size=40, mode="general", cache_dir="tess_cache", outdir="validation",
             match_radius_arcsec=42.0, xmatch=False, max_sectors=3, keep=True, **kw):
    """Run the search on known transients and report which ones it recovers.

    known_csv columns: name, ra, dec [, disc_date (YYYY-MM-DD or MJD), type]
    """
    known = pd.read_csv(known_csv, comment="#")
    rows = []
    for _, k in known.iterrows():
        coord = to_coord(k["ra"], k["dec"])
        disc = None
        if "disc_date" in k and pd.notna(k["disc_date"]):
            d = str(k["disc_date"])
            disc = float(d) if d.replace(".", "", 1).isdigit() else Time(d).mjd
        print(f"\n== {k['name']}")
        try:
            secs = get_sectors(coord)
        except Exception as exc:
            rows.append(dict(name=k["name"], result=f"sector lookup failed: {exc}"))
            continue
        sec_ids = [s["sector"] for s in secs]
        if not sec_ids:
            rows.append(dict(name=k["name"], result="never observed by TESS"))
            continue
        paths = []
        for s in sec_ids:
            if len(paths) >= max_sectors:
                break
            if disc is not None:
                # cheap pre-filter from approximate sector dates (~27.3 d each, +/-15 d slack)
                est0 = 58324.8 + (s - 1) * 27.33
                if not (est0 + 27.3 + 15 > disc - 30 and est0 - 15 < disc + 60):
                    continue
            ps = download_cutouts(coord, size=size, sectors=[s], cache_dir=cache_dir)
            if not ps:
                continue
            if disc is not None:
                # keep only sectors overlapping discovery date -30/+60 days
                cube = load_cutout(ps[0])
                t0, t1 = btjd_to_mjd(cube.time.min()), btjd_to_mjd(cube.time.max())
                if not (t1 > disc - 30 and t0 < disc + 60):
                    if not keep:
                        _drop(ps[0], cache_dir)
                    continue
            paths.append(ps[0])
        if not paths:
            rows.append(dict(name=k["name"], sectors=",".join(map(str, sec_ids)),
                             result="no TESS sector near discovery date"))
            continue
        for p in paths[:max_sectors]:
            cube = load_cutout(p)
            if not keep:
                _drop(p, cache_dir)
            try:
                cands, _, _ = search_cube(cube, mode=mode, xmatch=xmatch, outdir=outdir,
                                          tag=f"{k['name'].replace(' ', '')}_", **kw)
            except ValueError as exc:
                rows.append(dict(name=k["name"], sector=cube.sector, result=f"skipped: {exc}"))
                continue
            best = None
            for c in cands:
                sep = coord.separation(SkyCoord(c["ra"] * u.deg, c["dec"] * u.deg)).arcsec
                if sep < match_radius_arcsec and (best is None or c["peak_sigma_ap"] > best[0]["peak_sigma_ap"]):
                    best = (c, sep)
            r = dict(name=k["name"], type=k.get("type", ""), sector=cube.sector,
                     n_candidates_in_field=len(cands))
            if best:
                c, sep = best
                art = c["class_guess"].startswith(("artifact", "moving"))
                r.update(result="detected but flagged as artifact" if art else "RECOVERED",
                         common_mode=c.get("common_mode"), sep_arcsec=round(sep, 1), class_guess=c["class_guess"],
                         mjd_peak=c["mjd_peak"], peak_sigma_ap=c["peak_sigma_ap"],
                         peak_tmag_diff=c["peak_tmag_diff"])
            else:
                r.update(result="missed")
            print(f"  sector {cube.sector}: {r['result']}")
            rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "validation.csv"), index=False)
    print("\n" + df.to_string(index=False))
    return df
