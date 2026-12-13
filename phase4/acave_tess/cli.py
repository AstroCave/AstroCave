"""AstroCave TESS transient hunter (the command line; moved here from tess_transients).

Run from phase4:  python3 -m acave_tess <command> ...   (tess_hunt.py <command> before the move)

Find brightening events in TESS full-frame-image cutouts and flag the ones
with no known counterpart.

  # which sectors cover a position
  python3 -m acave_tess sectors --ra 64.5256 --dec -63.6157

  # search one field (all sectors, or pick some)
  python3 -m acave_tess search --ra 105.0475 --dec -66.0403 --size 60 --sectors 4 5

  # search many fields from a CSV (name,ra,dec[,size,sectors])
  python3 -m acave_tess search --regions examples/regions.csv

  # search a FITS cutout you already have (no network needed for detection)
  python3 -m acave_tess search --cutout tess-s0001-4-2_..._astrocut.fits --no-xmatch

  # validation: does the pipeline recover known transients?
  python3 -m acave_tess validate --known examples/known_transients.csv

  # characterise a periodic variable (period, class, VSX match, eclipse times)
  python3 -m acave_tess characterize --cutout file.fits --x 25 --y 25
"""
import argparse
import os
import sys

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")

import numpy as np
import pandas as pd

from acave_tess.fetch import to_coord, get_sectors, load_cutout
from acave_tess.pipeline import search_region, search_cube, write_results, validate


def add_detect_args(p):
    p.add_argument("--mode", default="general", choices=["general", "extragalactic", "galactic"],
                   help="tuning preset (default general = all transient types)")
    p.add_argument("--nsigma", type=float, help="per-pixel detection threshold")
    p.add_argument("--min-bins", type=int, help="consecutive bins required")
    p.add_argument("--bin-hours", type=float, help="time bin size in hours")
    p.add_argument("--ref-days", type=float, help="length of start/end reference windows")
    p.add_argument("--size", type=int, default=50, help="cutout size in pixels (21\"/px)")
    p.add_argument("--cache", default="tess_cache", help="download cache folder")
    p.add_argument("--no-keep", action="store_true",
                   help="delete each downloaded cutout after it is searched (saves disk)")


def det_kw(a):
    return dict(nsigma=a.nsigma, min_bins=a.min_bins, bin_hours=a.bin_hours, ref_days=a.ref_days)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sectors", help="list TESS sectors covering a position")
    s.add_argument("--ra", required=True); s.add_argument("--dec", required=True)

    s = sub.add_parser("search", help="search for transients")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--ra"); g.add_argument("--regions"); g.add_argument("--cutout", nargs="+")
    s.add_argument("--dec")
    s.add_argument("--sectors", type=int, nargs="*")
    s.add_argument("--out", default="results")
    s.add_argument("--no-xmatch", action="store_true", help="skip catalog cross-match")
    s.add_argument("--tns-csv", help="local TNS export instead of the TNS API")
    s.add_argument("--no-plots", action="store_true")
    s.add_argument("--model", default="models/vetter.joblib", help="vetting model (from 'train')")
    add_detect_args(s)

    s = sub.add_parser("validate", help="recover a list of known transients")
    s.add_argument("--known", required=True)
    s.add_argument("--out", default="validation")
    s.add_argument("--max-sectors", type=int, default=3)
    add_detect_args(s)
    s.set_defaults(size=30)

    s = sub.add_parser("characterize", help="period/class/VSX/eclipse times for one pixel or position")
    s.add_argument("--cutout", required=True)
    s.add_argument("--x", type=int); s.add_argument("--y", type=int)
    s.add_argument("--ra"); s.add_argument("--dec")
    s.add_argument("--ap", type=int, default=1, help="aperture half-width in px")

    s = sub.add_parser("train", help="injection tests + train the candidate vetting model")
    s.add_argument("--cutouts", nargs="+", required=True, help="cutout FITS files (e.g. tess_cache/*.fits)")
    s.add_argument("--runs", type=int, default=8, help="injection runs per cutout")
    s.add_argument("--n", type=int, default=6, help="fake events per run")
    s.add_argument("--known", default=os.path.join(EXAMPLES, "known_transients.csv"),
                   help="real transients to leave out of the training labels")
    s.add_argument("--model", default="models/vetter.joblib")
    s.add_argument("--mode", default="general", choices=["general", "extragalactic", "galactic"])
    s.add_argument("--labels", default="review/review.csv",
                   help="your verdicts (review.csv) to learn from, if the file exists")

    s = sub.add_parser("review", help="plots + an HTML page with survey/TNS links for the top shortlist entries")
    s.add_argument("--shortlist", default="runs/shortlist.csv")
    s.add_argument("--out", default="review")
    s.add_argument("--top", type=int, default=30)
    s.add_argument("--min-score", type=float, default=0.8)
    s.add_argument("--no-recheck", action="store_true", help="don't redo the catalog cross-match")
    s.add_argument("--tns-csv")
    s.add_argument("--cache", default="tess_cache")

    sub.add_parser("doctor", help="check which catalog/archive services this computer can reach")

    s = sub.add_parser("make-fields", help="build a field list of nearby galaxies (2MASS Redshift Survey)")
    s.add_argument("--out", default="fields.csv")
    s.add_argument("--max-cz", type=float, default=6000, help="max recession velocity, km/s (6000 ~ 85 Mpc)")
    s.add_argument("--kmax", type=float, default=11.0, help="galaxies brighter than this K mag")
    s.add_argument("--limit", type=int, default=500)
    s.add_argument("--dec-min", type=float, default=-90); s.add_argument("--dec-max", type=float, default=90)

    s = sub.add_parser("batch", help="unattended, resumable search over a field list")
    s.add_argument("--fields", required=True, help="CSV with name,ra,dec")
    s.add_argument("--out", default="runs")
    s.add_argument("--sectors-per-field", type=int, default=2, help="newest N sectors per field (0 = all)")
    s.add_argument("--sector-min", type=int, default=1); s.add_argument("--sector-max", type=int)
    s.add_argument("--workers", type=int, default=3, help="parallel downloads")
    s.add_argument("--model", default="models/vetter.joblib")
    s.add_argument("--no-xmatch", action="store_true")
    s.add_argument("--tns-csv")
    s.add_argument("--keep", action="store_true", help="keep downloaded cutouts (default: delete)")
    add_detect_args(s)
    s.set_defaults(size=40)

    a = ap.parse_args(argv)

    if a.cmd == "review":
        from acave_tess.review import run_review
        run_review(a.shortlist, outdir=a.out, top=a.top, min_score=a.min_score, cache_dir=a.cache,
                   recheck=not a.no_recheck, tns_csv=a.tns_csv)
        return

    if a.cmd == "doctor":
        from acave_tess.doctor import run
        run()
        return

    if a.cmd == "make-fields":
        from acave_tess.batch import make_fields
        try:
            df = make_fields(a.out, max_cz=a.max_cz, kmax=a.kmax, dec_min=a.dec_min,
                             dec_max=a.dec_max, limit=a.limit)
        except Exception as exc:
            print(f"make-fields failed: {exc}")
            if "bundled" not in str(exc):
                print("Use the bundled list instead:  --fields " + os.path.join(EXAMPLES, "fields_nearby_galaxies.csv"))
            sys.exit(1)
        print(f"{len(df)} fields -> {a.out}")
        return

    if a.cmd == "batch":
        from acave_tess.batch import run_batch
        run_batch(a.fields, outdir=a.out, size=a.size, sectors_per_field=a.sectors_per_field,
                  sector_min=a.sector_min, sector_max=a.sector_max, workers=a.workers, mode=a.mode,
                  model=a.model, xmatch=not a.no_xmatch, tns_csv=a.tns_csv, keep=a.keep,
                  cache_dir=a.cache, **det_kw(a))
        return

    if a.cmd == "train":
        from acave_tess.vetting import run_training, recovery_table
        known = []
        if a.known and os.path.exists(a.known):
            k = pd.read_csv(a.known, comment="#")
            known = [(to_coord(r["ra"], r["dec"]).ra.deg, to_coord(r["ra"], r["dec"]).dec.deg)
                     for _, r in k.iterrows()]
        summ, tt = run_training(a.cutouts, runs=a.runs, n=a.n, model_path=a.model, known=known,
                                mode=a.mode, labels_csv=a.labels, report_path=os.path.join(os.path.dirname(a.model) or ".",
                                                                      "injections.csv"))
        print("\nRecovered fraction of fake events (rows: peak TESS mag, columns: type):")
        print(recovery_table(tt).to_string())
        print("\nVetting model:", summ)
        print(f"saved {a.model}  (used automatically by search if present)")
        return

    if a.cmd == "sectors":
        for r in get_sectors(to_coord(a.ra, a.dec)):
            print(f"sector {r['sector']:3d}  camera {r['camera']}  ccd {r['ccd']}")
        return

    if a.cmd == "search":
        allc = []
        common = dict(mode=a.mode, xmatch=not a.no_xmatch, tns_csv=a.tns_csv, model=a.model,
                      **det_kw(a))
        if a.cutout:
            for p in a.cutout:
                cube = load_cutout(p)
                print(f"{p}: sector {cube.sector}, {len(cube.time)} frames")
                c, _, _ = search_cube(cube, outdir=a.out, plots=not a.no_plots, **common)
                allc += c
        elif a.regions:
            reg = pd.read_csv(a.regions, comment="#")
            for _, r in reg.iterrows():
                print(f"\n== {r['name']}")
                secs = None
                if "sectors" in r and pd.notna(r["sectors"]):
                    secs = [int(x) for x in str(r["sectors"]).replace(";", " ").split()]
                size = int(r["size"]) if "size" in r and pd.notna(r["size"]) else a.size
                allc += search_region(to_coord(r["ra"], r["dec"]), size=size, sectors=secs,
                                      cache_dir=a.cache, outdir=a.out, keep=not a.no_keep,
                                      tag=f"{str(r['name']).replace(' ', '')}_", **common)
        else:
            if a.dec is None:
                ap.error("--dec is required with --ra")
            allc = search_region(to_coord(a.ra, a.dec), size=a.size, sectors=a.sectors,
                                 cache_dir=a.cache, outdir=a.out, keep=not a.no_keep, **common)
        write_results(allc, a.out)
        return

    if a.cmd == "validate":
        validate(a.known, size=a.size, mode=a.mode, cache_dir=a.cache, outdir=a.out,
                 max_sectors=a.max_sectors, keep=not a.no_keep, **det_kw(a))
        return

    if a.cmd == "characterize":
        from acave_tess.variability import characterize
        from acave_tess.diffimg import DEFAULT_BITMASK, remove_background
        cube = load_cutout(a.cutout)
        if a.x is None:
            if a.ra is None:
                ap.error("give --x/--y or --ra/--dec")
            c = to_coord(a.ra, a.dec)
            x, y = cube.wcs.all_world2pix(c.ra.deg, c.dec.deg, 0)
            a.x, a.y = int(round(float(x))), int(round(float(y)))
        good = (cube.quality & DEFAULT_BITMASK) == 0
        f = remove_background(cube.flux[good])
        ys = slice(a.y - a.ap, a.y + a.ap + 1); xs = slice(a.x - a.ap, a.x + a.ap + 1)
        lc = np.nansum(f[:, ys, xs], axis=(1, 2))
        lc = lc / np.nanmedian(lc)
        res = characterize(cube.time[good], lc, coord=cube.pix_to_sky(a.x, a.y))
        for k, v in res.items():
            if k == "eclipse_times":
                print(f"eclipse_times (BTJD; +2457000 for BJD_TDB): {len(v)}")
                for e in v:
                    print(f"   E={e['epoch']:4d}  {e['t_min']:.5f} +/- {e['err']:.5f}")
            else:
                print(f"{k}: {v}")


if __name__ == "__main__":
    main()
