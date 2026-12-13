"""Follow a known object through every night of a target, with every check, on the processing computer.

    python -m acave_transients.run --frames "M 31" --object "Nova M31 2025-10a" --ra 9.70235 --dec 40.768861 \
        --out nova-m31-2025-10a  FOLDER [FOLDER ...]  [--obscode XXXX] [--workers 8]

Steps (each logged in result.json, so the report can show what was checked):
  1. the target's frames grouped into nights; each night stacked (2x2 luminance), several nights at once
  2. the reference: the deepest night whose header claims no filter (or a UV/IR cut)
  3. its plate solution (Siril, local Gaia), CONFIRMED on bright Gaia stars; the run stops if that fails
  4. every night's filter fingerprint against the reference: nights that are not a CV band are never reported
  5. the AAVSO chart's comparison stars (VSP, online: the position only is sent); one near the object's
     brightness held out as the check star
  6. the light curve (target.follow): neighbours subtracted, check-star gate, position check, honest limits
  7. result.json, an AAVSO Extended Format file of the reportable nights (validated), cutouts for the report
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from .packed import fits  # frames kept compressed (.fz/.zst) read too
from astropy.wcs import WCS

from . import ENGINE_VERSION, aavso, align, checks, frames, report, target
from .photometry import Star

def _first(*cands) -> str:
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    return str(next((c for c in cands if c), ""))


# a Linux computer can be a second search computer: Siril and its local Gaia catalogue are found on either
# system; ACAVE_SIRIL / ACAVE_SIRIL_GAIA override. Same Siril (1.4.5) and the same catalogue file on both.
SIRIL = os.environ.get("ACAVE_SIRIL") or _first("/Applications/Siril.app/Contents/MacOS/siril-cli",
                                                 shutil.which("siril-cli") or "", "/usr/bin/siril-cli")
GAIA = Path(os.environ.get("ACAVE_SIRIL_GAIA") or _first(
    Path.home() / "Library/Application Support/org.siril.Siril/siril/siril_cat_healpix8_astro.dat",
    Path.home() / ".local/share/siril/siril_cat_healpix8_astro.dat"))
VSP = "https://apps.aavso.org/vsp/api/chart/?ra={ra:.5f}&dec={dec:.5f}&fov={fov}&maglimit={lim}&format=json"
UA = {"User-Agent": "AstroCave transient engine (amateur observatory)"}
MIN_SEQUENCE = 6   # an AAVSO sequence needs 5 measurable comparison stars plus the check star


def say(s: str) -> None:
    print(time.strftime("%H:%M:%S"), s, flush=True)


def _stack(job):
    name, paths, cache = job
    cache = Path(cache)
    key = "|".join(Path(p).name for p in paths) + ("|G" if align.band() == "G" else "")   # band
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["key"]) == key and "transparency" in z:
            return name, str(cache)
    r = align.stack_night([Path(p) for p in paths])
    if r is None:
        return name, None
    np.savez(cache, key=key, full=r[0], used=np.array([str(p) for p in r[1]]), transparency=json.dumps(r[2]))
    return name, str(cache)


def solve(img: np.ndarray, work: Path, ra: float, dec: float, focal_mm: float, pixel_um: float) -> WCS | None:
    work.mkdir(parents=True, exist_ok=True)
    v = np.nan_to_num(img - np.nanpercentile(img, 1))
    v = np.clip(v / np.nanpercentile(v, 99.9) * 60000, 0, 65535).astype(np.uint16)
    h = fits.Header()
    h["RA"], h["DEC"], h["FOCALLEN"], h["XPIXSZ"], h["YPIXSZ"] = ra, dec, focal_mm, pixel_um * 2, pixel_um * 2
    fits.writeto(work / "ref.fit", v, h, overwrite=True)
    (work / "solve.ssf").write_text("requires 1.2.0\n" f'set "core.catalogue_gaia_astro={GAIA}"\n'
                                    f"load ref\nplatesolve {ra},{dec} -focal={focal_mm} -pixelsize={pixel_um * 2} "
                                    "-catalog=localgaia\nsave ref_solved\n"
                                    "conesearch 16 -cat=localgaia -out=gaia_field.csv\n")
    subprocess.run([SIRIL, "-d", str(work), "-s", str(work / "solve.ssf")], capture_output=True, text=True, timeout=900)
    out = work / "ref_solved.fit"
    return WCS(fits.getheader(out)) if out.exists() else None


def gaia_field(path: Path) -> list[Star]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines()[1:]:
            f = line.split(",")
            try:
                out.append(Star(float(f[0]), float(f[1]), float(f[4]), "Gaia " + (f[6] if len(f) > 6 and f[6] else f"{f[0]} {f[1]}")))
            except (ValueError, IndexError):
                continue
    return out


def chart(ra: float, dec: float, cache: Path, fov: int = 60, lim: float = 16.5) -> dict:
    if not cache.exists():
        req = urllib.request.Request(VSP.format(ra=ra, dec=dec, fov=fov, lim=lim), headers=UA)
        cache.write_text(urllib.request.urlopen(req, timeout=60).read().decode())
    return json.loads(cache.read_text())


def chart_stars(vsp: dict) -> list[Star]:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    out = []
    for s in vsp.get("photometry", []):
        v = [b["mag"] for b in s["bands"] if b["band"] == "V"]
        if v:
            c = SkyCoord(s["ra"], s["dec"], unit=(u.hourangle, u.deg))
            out.append(Star(float(c.ra.deg), float(c.dec.deg), float(v[0]), s["auid"]))
    return out


def pick_checks(chart: list[Star], field: list[Star], ra: float, dec: float, expect: float, scale: float,
                clear_px: float = 8.0, within: float = 1.0) -> list[Star]:
    """The check star: a chart star within 1 mag of the object's expected brightness, ISOLATED (no Gaia star within
    clear_px pixels unless 3 mag fainter: once the nearest chart star sat in M 31's crowded disk and read
    0.8 mag off), the nearest such to the object."""
    cosd = np.cos(np.radians(dec))
    def isolated(s: Star) -> bool:
        for g in field:
            d = np.hypot((g.ra - s.ra) * cosd, g.dec - s.dec) * 3600 / scale
            if 0.3 < d < clear_px and g.mag < s.mag + 3:
                return False
        return True
    near_mag = sorted((s for s in chart if abs(s.mag - expect) < within),
                      key=lambda s: np.hypot((s.ra - ra) * cosd, s.dec - dec))
    return [s for s in near_mag if isolated(s)]


def pick_checks_widening(chart: list[Star], field: list[Star], ra: float, dec: float, expect: float,
                         scale: float) -> tuple[list[Star], str]:
    """Why widen (M 106 S1 and F1 at mag 15.4-15.9: AAVSO's chart there stops near 14, so "within 1 mag" found
    nothing and both follow-ups failed). Within 1 mag, then 2, then any isolated chart star, nearest in brightness
    first; with no chart star at all, an isolated Gaia star near the object's brightness (said so: G band, not for
    AAVSO reports). Returns (stars, how); how is "" for the usual 1 mag."""
    got = pick_checks(chart, field, ra, dec, expect, scale)
    if got:
        return got, ""
    for width in (2.0, 99.0):
        wide = pick_checks(chart, field, ra, dec, expect, scale, within=width)
        if wide:
            wide.sort(key=lambda s: abs(s.mag - expect))
            how = (f"no chart star within 1 mag of {expect:.1f}: the check star is within {width:.0f} mag ({wide[0].mag:.1f})"
                   if width < 50 else f"no chart star within 2 mag of {expect:.1f}: the nearest in brightness ({wide[0].mag:.1f})")
            return wide, how
    gaia = [Star(g.ra, g.dec, g.mag, f"Gaia G{g.mag:.1f}") for g in field if abs(g.mag - expect) < 1.5]
    gaia = pick_checks(gaia, field, ra, dec, expect, scale, within=1.5)
    if gaia:
        gaia.sort(key=lambda s: abs(s.mag - expect))
        return gaia[:10], "no usable chart star: a Gaia star is the check (G band, not V: not for AAVSO reports)"
    return [], ""


def vsx_position(name: str) -> tuple[float, float] | None:
    """A variable star's (or nova's) catalogued position by its exact VSX name (VizieR B/vsx; only the name is sent)."""
    import urllib.parse
    q = urllib.parse.urlencode({"-source": "B/vsx/vsx", "Name": name, "-out": "Name,RAJ2000,DEJ2000", "-out.max": "5"})
    try:
        req = urllib.request.Request("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q, headers=UA)
        txt = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    except OSError:
        return None
    for line in txt.splitlines():
        f = line.split("\t")
        if len(f) >= 3 and f[0].strip() == name:
            try:
                return float(f[1]), float(f[2])
            except ValueError:
                continue
    return None


def main(argv=None) -> int:
    from acave_api import netguard   # the allowed sites, the processing computer's list; each site's use in a day file
    netguard.install("mac", netguard.day_file_recorder(Path.home() / "ACave-dev" / "transients" / "netlog"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--frames", required=True, help="the target name in the frame files, e.g. 'M 31'")
    ap.add_argument("--object", required=True)
    ap.add_argument("--ra", type=float, help="degrees; without it the name is looked up in VSX")
    ap.add_argument("--dec", type=float)
    ap.add_argument("--expect-mag", type=float, default=15.0, help="roughly how bright: picks the check star")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--obscode", default="")
    ap.add_argument("--camera", default="ZWO ASI2600MC Pro")
    ap.add_argument("--cache", type=Path, help="where night stacks are kept between runs (default OUT/cache)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--band", choices=("G", "L"), default="G",
                    help="G: the green channel, reported to AAVSO as TG (AAVSO's rule for colour cameras; default); "
                         "L: 2x2 luminance, reported as CV")
    a = ap.parse_args(argv)
    os.environ[align.BAND_ENV] = a.band   # before any stacking: the worker processes read it
    out = a.out.expanduser()
    cache = (a.cache or out / "cache").expanduser()
    if a.ra is None or a.dec is None:
        found = vsx_position(a.object)
        if found is None:
            say(f"{a.object}: not found in VSX by name; give --ra and --dec"); return 2
        a.ra, a.dec = found
        say(f"{a.object}: VSX position {a.ra:.5f} {a.dec:+.5f}")
    cache.mkdir(parents=True, exist_ok=True)
    log: dict = {"engine": ENGINE_VERSION, "object": a.object, "ra": a.ra, "dec": a.dec, "steps": [],
                 "band": a.band, "filter_code": "TG" if a.band == "G" else "CV"}
    step = lambda name, ok, why: (log["steps"].append({"step": name, "ok": bool(ok), "why": why}), say(f"{name}: {why}"))

    paths, repeats = frames.drop_repeats(frames.target_frames(a.frames, a.folders))
    groups = frames.group_nights(paths)
    step("frames", bool(groups), f"{sum(len(v) for v in groups.values())} frames in {len(groups)} nights")
    if repeats:
        log["repeats"] = [p.name for p in repeats]
        step("repeats", True, f"{len(repeats)} files left out: the same exposure saved twice")
    if not groups:
        return 2
    jobs = [(n, [str(p) for p in ps], str(cache / f"{n}.npz")) for n, ps in groups.items()]
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(jobs)))) as pool:
        stacked = dict(pool.map(_stack, jobs))
    nights = {}
    for n, c in stacked.items():
        if c is None:
            continue
        z = np.load(c, allow_pickle=False)
        here = {p.name: p for p in paths}   # cached paths from an older network storage mount name
        used = [here.get(Path(p).name, Path(p)) for p in z["used"]]
        nights[n] = (np.nan_to_num(z["full"]).astype(np.float32), frames.night_from(n, used))
        tr = json.loads(str(z["transparency"]))
        dropped = [k for k, v in tr.items() if v is not None and v < align.CLOUD_KEEP]
        log.setdefault("transparency", {})[n] = tr
        if dropped:
            step(f"cloud {n}", True, f"{len(dropped)} of {len(tr)} frames left out (under {align.CLOUD_KEEP:.0%} of the night's clear-sky light)")
    step("stacks", len(nights) >= 1, f"{len(nights)} nights stacked")

    cv_nights = [n for n, (_, nt) in nights.items() if all(frames.filter_is_cv(f) for f in nt.filters)]
    if not cv_nights:
        # Cygnus R3C1, all nights through one narrowband filter (every marked point failed "no night without a
        # filter"): as the search does, when every night went through one filter the nights are measured against each
        # other through it; brightness then is only a rough Gaia-G scale, and the filter flag keeps every row out of
        # any AAVSO file
        names = {f for _, nt in nights.values() for f in nt.filters if f}
        same = {f.strip().lower().replace(" ", "") for f in names}
        if len(same) == 1 and all(nt.filters for _, nt in nights.values()):
            cv_nights = list(nights)
            step("filter", True, f"every night through {sorted(names)[0]}: nights measured against each other through it "
                                 "(seen / not seen and S/N; magnitudes are only a rough Gaia G scale, never for AAVSO)")
        else:
            step("reference", False, "no night without a filter in its header, and the nights' filters differ "
                                     f"({', '.join(sorted(names)) or 'none given'})"); return 2
    refn = max(cv_nights, key=lambda n: sum(f.exptime_s for f in nights[n][1].frames))
    ref_img, ref_night = nights[refn]
    h0 = fits.getheader(ref_night.frames[0].path)
    step("reference", True, f"{refn} ({ref_night.frames_text})")
    w = solve(ref_img, out / "solve", a.ra, a.dec, float(h0.get("FOCALLEN") or 360), float(h0.get("XPIXSZ") or 3.76))
    if w is None:
        step("plate solve", False, "Siril could not solve the reference"); return 2
    sm = align.SkyMap(w, ref_img.shape[0])
    field = gaia_field(out / "solve" / "gaia_field.csv")
    ok, why = checks.solve_ok(ref_img, sm, [(s.ra, s.dec, s.mag) for s in field if s.mag < 13.5])
    step("plate solve", ok, why)
    if not ok:
        return 2

    rs = align.stars(ref_img, 4000)
    fps = checks.night_fingerprints({n: (nt.frames, nt.filters) for n, (_, nt) in nights.items()}, ref_img,
                                      cache=cache / "frame_light.json")
    nds = []
    for n, (img, nt) in nights.items():
        M = np.array([[1, 0, 0], [0, 1, 0]], float) if n == refn else align.match(rs, align.stars(img, 4000))
        if M is None:
            step(f"align {n}", False, "could not be aligned with the reference"); continue
        nds.append(target.NightData(nt, img, M, fps[n]))
    step("filters", True, ", ".join(f"{nd.night.name}: {'CV' if nd.fingerprint.cv_ok else 'not CV'}" for nd in nds))

    vsp = chart(a.ra, a.dec, out / "vsp.json")
    cs = chart_stars(vsp)
    h, wd = ref_img.shape
    inside = [s for s in cs if 30 < sm.to_pixel(s.ra, s.dec)[0] < wd - 30 and 30 < sm.to_pixel(s.ra, s.dec)[1] < h - 30]
    # no AAVSO sequence in the frame (M 106's chart has no stars with photometry): isolated Gaia stars
    # are the comparison stars, G band, said so; the light curve is then for looking, not for an AAVSO report.
    # M 74 F2 (5 chart stars, 4 left as comparisons; photometry needs 5 measurable, so every night was
    # refused and the job said "done" with nothing measured): a sequence too thin to measure with is treated the
    # same as none, and the check star then comes from Gaia too (one band for the check and the comparisons).
    seq = [s for s in inside if 10.5 < s.mag < 16.0]
    gaia_comps = []
    if len(seq) < MIN_SEQUENCE:
        cand = [Star(g.ra, g.dec, g.mag, f"Gaia G{g.mag:.1f}") for g in field if 11.0 < g.mag < 15.5
                and 30 < sm.to_pixel(g.ra, g.dec)[0] < wd - 30 and 30 < sm.to_pixel(g.ra, g.dec)[1] < h - 30]
        gaia_comps = pick_checks(cand, field, a.ra, a.dec, 13.25, sm.scale_arcsec(), within=2.3)[:30]
        if gaia_comps:
            inside = gaia_comps
            step("comparison stars", True,
                 ("no AAVSO sequence here" if not seq else
                  f"the AAVSO sequence here has only {len(seq)} usable stars (needs {MIN_SEQUENCE})")
                 + f": {len(gaia_comps)} isolated Gaia stars (G band) are the comparison and check stars: the light "
                 "curve is for looking, not for an AAVSO report")
    checks_list, check_how = pick_checks_widening([] if gaia_comps else inside, field, a.ra, a.dec, a.expect_mag,
                                                  sm.scale_arcsec())
    if not checks_list:
        step("chart", False, "no isolated star in the frame, chart or Gaia, near the object's brightness for a check star")
        return 2
    if check_how:
        step("check star", True, check_how)
    check = checks_list[0]
    comps = [s for s in inside if s is not check and 10.5 < s.mag < 16.0]
    step("chart", True, f"chart {vsp.get('chartid')}: {len(inside)} chart stars in the frame, {len(checks_list)} isolated check-star candidates")

    # a check star that fails on most good nights is itself the problem (blended, variable, badly catalogued):
    # the next isolated candidate is tried, up to three, and the report says which were rejected and why
    obj = Star(a.ra, a.dec, a.expect_mag, a.object)
    tried = []
    for check in checks_list[:3]:
        comps = [s for s in inside if s is not check and 10.5 < s.mag < 16.0]
        lc = target.follow(obj, nds, sm, comps, check, field)
        cv = [r for r in lc.rows if not any(f.startswith("filter:") for f in r["flags"])]
        bad = [r for r in cv if any(f.startswith("check star") for f in r["flags"])]
        tried.append((len(bad), check, comps, lc, len(cv)))
        if not bad:
            break
    tried.sort(key=lambda t: t[0])
    nbad, check, comps, lc, ncv = tried[0]
    for b_, c_, _, _, n_ in tried[1:]:
        step("check star", False, f"{c_.name} (V {c_.mag}) failed on {b_} of {n_} nights: not used")
    step("check star", nbad <= max(1, ncv // 5), f"{check.name} (V {check.mag}), held out of the {len(comps)} comparison "
         f"stars; failed on {nbad} of {ncv} nights")
    if lc.rows and not any(r.get("limit") is not None or r.get("mag") is not None for r in lc.rows):
        # M 74 F2: no night measured at all is a failure, not "done, 0 detections"
        why = sorted({f for r in lc.rows for f in r.get("flags", []) if not f.startswith("filter:")})
        step("measure", False, "no night could be measured: " + ("; ".join(why[:3]) or "no reason given"))
        return 2
    result = {**log, "chart": vsp.get("chartid"), "check": {"auid": check.name, "V": check.mag}, "reference": refn,
              "neighbours": lc.neighbours, "check_scatter": lc.check_scatter, "notes": lc.notes, "rows": lc.rows,
              "fingerprints": {nd.night.name: {"throughput": nd.fingerprint.throughput, "colour": nd.fingerprint.colour,
                                               "kind": nd.fingerprint.kind, "cv_ok": nd.fingerprint.cv_ok} for nd in nds}}
    gaia_based = check.name.startswith("Gaia") or bool(gaia_comps)
    if gaia_based:   # G-band Gaia stars are no AAVSO sequence: no AAVSO file, and no row is reportable
        for r in lc.rows:
            r["reportable"] = False
        result["aavso_error"] = ("not written: the check or comparison stars are Gaia stars (G band), not an AAVSO "
                                 "sequence; this light curve is for looking only")
    if a.obscode and not gaia_based:
        try:
            aavso.write(out / f"aavso_{a.obscode}.txt", a.object, lc.rows, a.obscode, check.name, vsp.get("chartid", ""),
                        a.camera, lc.neighbours, f"AstroCave transients {ENGINE_VERSION}", band=a.band)
            result["aavso_file"] = str(out / f"aavso_{a.obscode}.txt")
        except aavso.FileError as e:
            result["aavso_error"] = str(e)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
    av = Path(result["aavso_file"]).read_text() if result.get("aavso_file") else ""
    (out / "report.html").write_text(report.build(json.loads((out / "result.json").read_text()), lc.cutouts, av))
    rep = [r for r in lc.rows if r["reportable"]]
    say(f"done: {len(lc.rows)} nights, {len(rep)} reportable ({sum(r['detected'] for r in rep)} detections) -> {out / 'result.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
