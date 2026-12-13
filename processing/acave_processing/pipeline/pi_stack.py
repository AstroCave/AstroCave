#!/usr/bin/env python3
"""Stack a night with this computer's PixInsight, unattended. Takes the frames stack_night.py fetched
(<stack>/data/Autorun/{Light/<target>,Dark,Bias}), keeps the calibration frames that match the lights (gain, offset,
exposure for darks, sensor within 1.5 C), writes them as 16-bit FITS (PixInsight reads floating point FITS as 0-1),
then runs the companion's stack.js in a headless PixInsight and reports each step."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
from astropy.io import fits

import _env  # the companion: PixInsight, its rendered scripts, the Gaia catalogue
PI = _env.PI
HERE = _env.SCRIPTS

ap = argparse.ArgumentParser()
ap.add_argument("--stack", required=True, help="the stack_night.py output folder")
ap.add_argument("--target", required=True)
ap.add_argument("--exclude", action="append", default=[], help="part of a light's file name to leave out")
ap.add_argument("--name", required=True)
ap.add_argument("--ra-deg", type=float, required=True, help="the target's RA (J2000, degrees): a hint for the plate solve")
ap.add_argument("--dec-deg", type=float, required=True)
ap.add_argument("--focal-mm", type=float, default=None, help="default: the frames' FOCALLEN")
ap.add_argument("--pixel-um", type=float, default=None, help="default: the frames' XPIXSZ (x binning)")
ap.add_argument("--preset", choices=("galaxy", "nebula"), default="galaxy", help="galaxy: the v6 standard; nebula: SH2-229 preset")
ap.add_argument("--event", help="the Gallery event for the final TIF (default: the target)")
ap.add_argument("--no-finalize", action="store_true", help="leave the working files here (no Gallery, no NAS move)")
ap.add_argument("--no-grade", action="store_true", help="stack every light (no grading against the night's median)")
ap.add_argument("--palette", choices=("auto", "none", "dynamic_o3", "dynamic", "hoo"), default="auto",
                help="auto: a dual/tri-band filter (AntT, L-eXtreme, ...) gets the Hubble-like dynamic + OIII palette")
ap.add_argument("--flat", choices=("auto", "on", "off"), default="auto",
                help="auto: the flat only if it makes the lights more even (tested); on / off: always / never")
# deconvolution is gated, not run on every picture (blurx_gate.py).
# SPCC can use the light's own filter curves instead of the sensor's UV/IR-cut curves through every filter.
ap.add_argument("--spcc-curves", choices=("auto", "on", "off"), default="auto",
                help="auto: colour calibration through the light's own filter where it was shown to help (AntT); on: "
                     "any filter with a curve (AntT, L-Pro, UV/IR); off: the sensor's UV/IR-cut curves (as before)")
ap.add_argument("--blurx", choices=("auto", "on", "off"), default="auto",
                help="auto: deconvolution only when the master has enough sharp (>=8x sky noise), "
                     "round stars and real faint structure (tested, blurx.json); on / off: always / never")
# multi-session combine: multi_stack.py runs this once per group of lights
# (one gain/offset/exposure/filter) with --stop-after-debayer, then once with --combine: every group's debayered frames
# aligned, locally normalized and integrated together, then processed and finished as usual.
ap.add_argument("--stop-after-debayer", action="store_true", help="calibrate and debayer this group only (multi_stack.py)")
ap.add_argument("--combine", help="JSON {deb: [...debayered frames], lights: [...], reference: stem}: integrate them all")
ap.add_argument("--local-normalization", action="store_true", help="LocalNormalization before integration (many nights)")
# the integration's rejection (default: by the number of frames) and its limits; stop after it
ap.add_argument("--rejection", choices=("PercentileClip", "SigmaClip", "WinsorizedSigmaClip", "LinearFit", "ESD"))
ap.add_argument("--sigma-low", type=float); ap.add_argument("--sigma-high", type=float)
ap.add_argument("--stop-after-integration", action="store_true", help="the integrated master only (no processing, no finish)")
ap.add_argument("--edge-crop", type=int, default=0, help="trim this many px from every frame's edges before registration")
ap.add_argument("--ln-scale", type=int, default=0, help="LocalNormalization scale in px (default: PixInsight's)")
ap.add_argument("--frame-gradient", action="store_true", help="flatten every frame's sky before alignment")
ap.add_argument("--common-crop", action="store_true",
                help="crop to the area every frame covers (off by default: on M 31 two nights turned 56 deg left 38 %% of the width)")
a = ap.parse_args()
COMBINE = json.loads(Path(a.combine).read_text()) if a.combine else None
data = Path(a.stack).expanduser() / "data" / "Autorun"
work = Path(a.stack).expanduser() / "pixinsight"
(work / "in").mkdir(parents=True, exist_ok=True)

lights = [p for p in sorted((data / "Light" / a.target).glob("*.fit")) if not any(x in p.name for x in a.exclude)]
if COMBINE:
    lights = [Path(p) for p in COMBINE["lights"]]
if not lights:
    # stack_night.py fetches a plan group's lights to
    # Light/<group> <target>/<target> (e.g. "Narrowband NGC 281 Pacman/NGC 281 Pacman"): look one level down
    for g in sorted((data / "Light").glob("*")):
        if g.is_dir() and g.name != a.target and g.name.endswith((" " + a.target, "_" + a.target)):
            for d in (g / a.target, g):
                found = [p for p in sorted(d.glob("*.fit")) if not any(x in p.name for x in a.exclude)]
                if found:
                    lights = found
                    print(f"{len(found)} lights in {d.relative_to(data)} (a plan group's folder)", flush=True)
                    break
        if lights:
            break
if not lights:
    raise SystemExit(f"no lights of {a.target} in {data / 'Light'}")
# (M 81: 47 lights at offset 50, 4 at offset 10 from another plan block): one bias cannot calibrate two
# offsets; the frames at the other offset came out clipped near black, one became the alignment reference and nothing
# aligned. One gain and offset per picture: the setting most of the lights have; the others left out, named.
def _setting(p):
    h = fits.getheader(p)
    return float(h.get("GAIN", -1)), float(h.get("OFFSET", -1))
_sets = [_setting(p) for p in lights]
_main = max(set(_sets), key=lambda s: (_sets.count(s), s[1]))
if len(set(_sets)) > 1 and not COMBINE:
    _other = sorted({s for s in _sets if s != _main})
    print(f"lights at another gain/offset left out: {sum(1 for s in _sets if s != _main)} at "
          + ", ".join(f"gain {g:g} offset {o:g}" for g, o in _other)
          + f" (one bias for one setting: kept {_sets.count(_main)} at gain {_main[0]:g} offset {_main[1]:g})", flush=True)
    lights = [p for p, s in zip(lights, _sets) if s == _main]
h0 = fits.getheader(lights[0])
want = {"GAIN": float(h0["GAIN"]), "OFFSET": float(h0["OFFSET"]), "TEMP": float(h0.get("CCD-TEMP", -20)),
        "EXPTIME": float(h0["EXPTIME"]), "W": int(h0["NAXIS1"])}
# the telescope and camera from the frames themselves (not one rig's fixed optics and camera)
if a.focal_mm is None:
    a.focal_mm = float(h0.get("FOCALLEN") or 0) or None
if a.pixel_um is None and h0.get("XPIXSZ"):
    a.pixel_um = float(h0["XPIXSZ"])   # AstroCave writes the binned pixel size
if not a.focal_mm or not a.pixel_um:
    raise SystemExit("the frames do not say the focal length (FOCALLEN) or the pixel size (XPIXSZ): the plate solve "
                     "needs them (set the telescope's focal length on the rig's page)")
print(f"{len(lights)} lights: gain {want['GAIN']:g}, offset {want['OFFSET']:g}, {want['EXPTIME']:g} s, "
      f"{want['TEMP']:.1f} C, {want['W']} px wide", flush=True)


def fnorm(v):   # "UV/IR" (header) = "UVIR" (file name); case and spaces ignored
    return "".join(ch for ch in str(v or "").lower() if ch.isalnum())


def matching(kind, offset=None, temp_tol=1.5):
    """offset: the offset frames must have (default the lights'). Flats can be at another offset than the lights
    (e.g. flats at offset 50, lights at offset 10); a flat is calibrated with its own flat-darks (stack.js), never the
    lights' bias, so its offset only has to match theirs (else such lights go without flats)."""
    out = []
    off = want["OFFSET"] if offset is None else offset
    for p in sorted((data / kind).glob("*.fit")):
        h = fits.getheader(p)
        # a flat (with its own flat-darks) only gives the light's shape (vignetting, dust), so its gain
        # need not be the lights' (e.g. lights at gain 0, flats at gain 100)
        if (kind not in ("Flat", "FlatDark") and float(h.get("GAIN", -1)) != want["GAIN"]) \
                or (off != "any" and float(h.get("OFFSET", -1)) != off):
            continue
        if kind == "Flat" and fnorm(h.get("FILTER")) != fnorm(h0.get("FILTER")):
            continue   # a flat is for its own filter only
        if (kind not in ("Flat", "FlatDark") and abs(float(h.get("CCD-TEMP", 99)) - want["TEMP"]) > temp_tol) \
                or int(h["NAXIS1"]) != want["W"]:
            continue   # (flats and flat-darks: seconds long, the sensor's temperature matters little)
        if kind == "Dark" and abs(float(h["EXPTIME"]) - want["EXPTIME"]) > 0.5:
            continue
        dst = work / "in" / (p.stem + ".fits")
        if not dst.exists():   # 16-bit, as the camera wrote it (stack_night.py stored the trimmed ones as float)
            hd = fits.getheader(p); img = fits.getdata(p)
            hdu = fits.PrimaryHDU(np.clip(np.rint(img), 0, 65535).astype(np.uint16))
            for k in ("IMAGETYP", "EXPTIME", "GAIN", "OFFSET", "CCD-TEMP", "BAYERPAT", "XBAYROFF", "YBAYROFF",
                      "ROWORDER", "DATE-OBS", "INSTRUME", "XBINNING", "YBINNING", "FILTER", "ROTATANG"):
                if k in hd:
                    hdu.header[k] = hd[k]
            hdu.writeto(dst, overwrite=True)
        out.append(str(dst))
    return out


darks, bias = ([], []) if COMBINE else (matching("Dark"), matching("Bias"))
optimize_darks = False
if not COMBINE and not bias:
    # (e.g. SH2-131: lights at -15.5 C, every bias at -20 C): a bias is a zero-second frame, its level
    # hardly depends on the sensor's temperature, so any temperature will do
    bias = matching("Bias", temp_tol=99)
    if bias:
        print(f"bias: none at {want['TEMP']:.1f} C: {len(bias)} taken at another temperature (a bias hardly changes)",
              flush=True)
if not COMBINE and not darks:
    # the darks nearest in temperature, up to 6 C away, scaled to the lights by ImageCalibration's dark optimization
    darks = matching("Dark", temp_tol=6)
    if darks:
        optimize_darks = True
        print(f"darks: none within 1.5 C of the lights ({want['TEMP']:.1f} C): {len(darks)} up to 6 C away, "
              f"scaled to the lights (dark optimization)", flush=True)
flats = [] if COMBINE else matching("Flat", "any")
# with flats at several camera angles, each night's lights
# take the flats of their own angle (within 2 deg); without such flats, as before (the evenness test decides)
_la = h0.get("ROTATANG")
if flats and _la is not None:
    def _turn(f):
        fa = fits.getheader(f).get("ROTATANG")
        return abs((float(fa) - float(_la) + 180) % 360 - 180) if fa is not None else 999.0
    _same = [f for f in flats if _turn(f) <= 2.0]
    if _same:
        if len(_same) < len(flats):
            print(f"flats: {len(_same)} of {len(flats)} taken at this camera angle ({float(_la):.1f} deg): only those",
                  flush=True)
        flats = _same
if flats:   # one gain for the flats (a set is taken at one gain)
    _gs = [float(fits.getheader(f).get("GAIN", -1)) for f in flats]
    _g = max(set(_gs), key=_gs.count)
    flats = [f for f, g in zip(flats, _gs) if g == _g]
if flats:   # one offset for the flats (the one most of them have) and flat-darks of that same offset
    offs = [float(fits.getheader(f).get("OFFSET", -1)) for f in flats]
    foff = max(set(offs), key=offs.count)
    flats = [f for f, o in zip(flats, offs) if o == foff]
    flatdarks = matching("FlatDark", foff)
    # (multi-session combine: one calibration folder for several filters): only the flat-darks taken at
    # the flats' own exposure (a rig may have 0.493, 0.623, 1.706 and 6.559 s sets side by side)
    _fexp = float(fits.getheader(flats[0]).get("EXPTIME", -1))
    _fgain = float(fits.getheader(flats[0]).get("GAIN", -1))
    flatdarks = [f for f in flatdarks if abs(float(fits.getheader(f).get("EXPTIME", -9)) - _fexp) < 0.01
                 and float(fits.getheader(f).get("GAIN", -2)) == _fgain]
    if foff != want["OFFSET"] and len(flatdarks) < 3:
        print(f"flats: {len(flats)} at offset {foff:g} (lights {want['OFFSET']:g}) without flat-darks of that offset: "
              "left out (the lights' bias does not fit them)", flush=True)
        flats, flatdarks = [], []
    elif foff != want["OFFSET"]:
        print(f"flats at offset {foff:g}, lights at {want['OFFSET']:g}: the flats are calibrated with their own "
              f"{len(flatdarks)} flat-darks", flush=True)
else:
    flatdarks = []
if len(flats) < 5:
    flats, flatdarks = [], []
if flats:
    fa = fits.getheader(flats[0]).get("ROTATANG")
    la = h0.get("ROTATANG")
    turn = (abs(float(fa) - float(la)) + 180) % 360 - 180 if fa is not None and la is not None else None
    print(f"flats: {len(flats)} ({h0.get('FILTER')}), {len(flatdarks)} flat-darks"
          + (f"; taken {abs(turn):.1f} deg of camera turn from the lights (dust on the sensor or filter turns with it:"
             " the evenness test decides)" if turn is not None and abs(turn) > 2 else ""), flush=True)
elif not COMBINE:
    print("flats: none matching (the stack goes without; take flats through this filter)", flush=True)
print(f"matching calibration: {len(darks)} darks, {len(bias)} bias (16-bit copies in {work / 'in'})", flush=True)
if len(bias) < 3 and not COMBINE:
    raise SystemExit("not enough matching bias")
# each light graded against the night's own median; the outliers left out, named
reference = ""
if not a.no_grade and len(lights) >= 8 and not COMBINE:
    import grade  # noqa: E402
    ped = float(np.median(fits.getdata(bias[0]).astype(np.float32)[::8, ::8]))
    rows = []
    for i, p in enumerate(lights, 1):
        try:
            rows.append(grade.measure(p, ped))
        except Exception as exc:  # noqa: BLE001 - an unreadable frame is left out, named
            rows.append({"file": p.name, "sky": 0, "stars": 0, "fwhm": None, "ecc": None, "guide": "bad",
                         "error": str(exc)[:100]})
        if i % 10 == 0 or i == len(lights):
            print(f"  graded {i}/{len(lights)}", flush=True)
    keep, why = grade.grade(rows)
    (work / "grade.json").write_text(json.dumps({"rows": rows, "left_out": why}, indent=1))
    fw = [r["fwhm"] for r in rows if r.get("fwhm")]
    print(f"grading: {len(keep)} of {len(lights)} kept; night median FWHM {np.median(fw) if fw else float('nan'):.2f} px",
          flush=True)
    for w in why:
        print(f"  LEFT OUT {w}", flush=True)
    lights = [p for p in lights if p.name in set(keep)]
    # the reference for alignment: the best kept frame (many stars, small and round), not the middle one by name
    good = [r for r in rows if r["file"] in set(keep) and r.get("fwhm")]
    if good:
        best = max(good, key=lambda r: r["stars"] / (r["fwhm"] ** 2 * (1 + (r.get("ecc") or 0))))
        reference = Path(best["file"]).stem
        print(f"alignment reference: {best['file']} ({best['stars']} stars, FWHM {best['fwhm']:.2f} px)", flush=True)
# darks brighter than the lights (light leaking in, or other settings) would cut sky
# out of every frame: checked here, and left out (bias only) with the reason
if len(darks) >= 3:
    def med(p):
        d = fits.getdata(p).astype(np.float32)
        h, w = d.shape
        return float(np.median(d[h // 4:3 * h // 4:4, w // 4:3 * w // 4:4]))
    dm = float(np.median([med(p) for p in darks[:5]]))
    step = max(1, len(lights) // 12)
    lm = sorted(med(p) for p in lights[::step])
    low = lm[max(0, int(len(lm) * 0.05))]
    print(f"darks' level {dm:.0f}, the darkest lights' sky {low:.0f}", flush=True)
    if dm >= low:
        print(f"DARKS LEFT OUT: brighter than the lights' sky ({dm:.0f} against {low:.0f}): light got in when they "
              "were taken, or they do not match; calibrated with bias only. Take new darks with the cap on.", flush=True)
        darks = []
elif darks:
    darks = []
if not darks and not COMBINE:
    print("no usable darks: bias only (hot pixels are left to the rejection; dithering helps)", flush=True)
job = {"work": str(work), "lights": [str(p) for p in lights], "darks": darks, "bias": bias, "optimize_darks": optimize_darks,
       "flats": [] if a.flat == "off" else flats, "flatdarks": flatdarks, "reference": reference, "flat_mode": a.flat,
       "cfa": str(h0.get("BAYERPAT") or "RGGB"), "name": a.name, "preset": a.preset,
       "ra_deg": a.ra_deg, "dec_deg": a.dec_deg, "focal_mm": a.focal_mm, "pixel_um": a.pixel_um,
       "gaia_dir": _env.GAIA}
if a.stop_after_debayer:
    job["stop_after"] = "debayer"
if COMBINE:
    job["combine"] = COMBINE["deb"]
    job["reference"] = COMBINE.get("reference") or ""
    print(f"combining {len(COMBINE['deb'])} calibrated frames from {COMBINE.get('groups', '?')} groups", flush=True)
job["local_normalization"] = bool(a.local_normalization)
for k, v in (("rejection", a.rejection), ("sigma_low", a.sigma_low), ("sigma_high", a.sigma_high),
             ("edge_crop", a.edge_crop), ("ln_scale", a.ln_scale), ("frame_gradient", a.frame_gradient)):
    if v:
        job[k] = v
# (NGC 281 through a dual-band filter came out too red, the dark regions washed out by the bright core; "dynamic +
# OIII" fixed it): a dual/tri-band filter is two emission lines, not colour: the palette finish (finish_palette.js)
DUALBAND = ("antt", "triband", "tribnd", "duo", "dual", "lextreme", "lenhance", "lultimate", "alpt", "nbz", "uhs")
fn = fnorm(h0.get("FILTER"))
palette = a.palette if a.palette != "auto" else ("dynamic_o3" if any(k in fn for k in DUALBAND) else "none")
if palette != "none":
    print(f"filter {h0.get('FILTER')}: a dual/tri-band filter: the {palette} palette finish", flush=True)
job["palettes"] = [palette] if palette != "none" else []
job["input"] = str(work / "process" / f"{a.name}_2_abe.xisf")
# the light's own filter curves for SPCC (process.js overrides the R/G/B curves with them)
import spcc_filters  # noqa: E402
job["spcc_curves"] = (spcc_filters.curves_for(h0.get("FILTER"), force=(a.spcc_curves == "on"))
                      if a.spcc_curves != "off" else {})
print(f"colour calibration curves: {job['spcc_curves'].get('filter') or 'sensor UV/IR-cut (as before)'} "
      f"(filter {h0.get('FILTER')})", flush=True)
(HERE / "job.json").write_text(json.dumps(job, indent=1))
(work / "status.json").unlink(missing_ok=True)

t0 = time.time()
log = open(work / "pixinsight.log", "w")
proc = subprocess.Popen([PI, "-n", "--automation-mode", "--no-startup-check-updates", "--no-splash",
                         f"-r={HERE / 'stack.js'}", "--force-exit"], stdout=log, stderr=subprocess.STDOUT)
last = ""
while proc.poll() is None:
    time.sleep(5)
    try:
        st = json.loads((work / "status.json").read_text())
    except (OSError, ValueError):
        continue
    line = f"{st['step']}" + (f" ({st['frames']} frames)" if "frames" in st else "")
    if line != last:
        print(f"{time.strftime('%H:%M:%S')} {line}", flush=True); last = line
    if time.time() - t0 > 4 * 3600:
        proc.kill(); raise SystemExit("PixInsight ran over 4 hours: stopped")
st = json.loads((work / "status.json").read_text())
print(f"PixInsight finished in {(time.time() - t0) / 60:.1f} min: {st}", flush=True)
if a.stop_after_debayer:   # multi_stack.py: this group is calibrated and debayered; the combine comes later
    print(f"group done: {st.get('frames')} debayered frames in {work / 'deb'}" if st.get("step") == "done"
          else f"group FAILED: {st}", flush=True)
    sys.exit(0 if st.get("step") == "done" else 1)
if a.stop_after_integration:
    print(f"integrated master only: {st.get('result')}", flush=True)
    sys.exit(0 if st.get("step") == "done" else 1)
if st.get("step") == "done" and a.common_crop:
    # (NGC 1023 / M 31: two nights with the camera turned 56 deg left straight lines where only one night
    # reached): the picture is cropped to the area every registered frame covers (common_area.py)
    try:
        import common_area, xisf_read  # noqa: E401,PLC0415
        rect, nf = common_area.from_registered(work / "reg", xisf_read.read)
        if rect:
            job["crop_rect"] = rect
            (HERE / "job.json").write_text(json.dumps(job, indent=1))
            print(f"common area of {nf} frames: crop to {rect['w'] * 100:.0f} % x {rect['h'] * 100:.0f} % "
                  f"(frames from differently turned or framed nights)", flush=True)
    except Exception as exc:  # noqa: BLE001 - the usual trim then
        print(f"common area not measured ({exc}): the usual edge trim", flush=True)
if st.get("step") == "done":   # then the processing (process.js): crop, ABE, plate solve + SPCC, noise reduction, stretch, finish
    t1 = time.time()
    # a solve that hangs (seen on M 81: 32 min at 99 % CPU, twice) is stopped
    # after PROCESS_LIMIT_S and process.js runs again with the solve skipped (job.no_solve): the picture is still
    # finished, its colour by background neutralization, and the report says why.
    PROCESS_LIMIT_S = int(os.environ.get("ACAVE_PROCESS_LIMIT_S", "1500"))
    try:
        subprocess.run([PI, "-n", "--automation-mode", "--no-startup-check-updates", "--no-splash",
                        f"-r={HERE / 'process.js'}", "--force-exit"], stdout=log, stderr=subprocess.STDOUT,
                       timeout=PROCESS_LIMIT_S)
    except subprocess.TimeoutExpired:
        subprocess.run(["pkill", "-f", f"-r={HERE / 'process.js'}"], capture_output=True)
        last = ""
        try:
            last = json.loads((work / "status.json").read_text()).get("step", "")
        except (OSError, ValueError):
            pass
        why = f"process.js still at '{last}' after {PROCESS_LIMIT_S // 60} min"
        print(f"{why}: stopped; again without the plate solve", flush=True)
        job["no_solve"], job["no_solve_why"] = True, why
        (HERE / "job.json").write_text(json.dumps(job, indent=1))
        subprocess.run([PI, "-n", "--automation-mode", "--no-startup-check-updates", "--no-splash",
                        f"-r={HERE / 'process.js'}", "--force-exit"], stdout=log, stderr=subprocess.STDOUT,
                       timeout=PROCESS_LIMIT_S)
        job.pop("no_solve", None); job.pop("no_solve_why", None)
        (HERE / "job.json").write_text(json.dumps(job, indent=1))
    st = json.loads((work / "status.json").read_text())
    print(f"processing: {(time.time() - t1) / 60:.1f} min: {st}", flush=True)
    if st.get("step") == "done":   # then the finish: v6 standard (galaxy) or the nebula preset
        t2 = time.time()
        # the v6 and nebula finishes need the third-party deconvolution, denoise and star-removal tools; without
        # them, the v6 finish with PixInsight's own tools (finish_standard_norc.js); the v6 finish itself is unchanged
        rc_installed = os.environ.get("ACAVE_RC_ASTRO", "1") == "1"
        # deconvolution is not run on every picture: it is gated on the master that feeds
        # the finish -- enough sharp (>=8x sky noise) round stars and real faint structure -- so a thin or trailed
        # picture takes the no-deconvolution finish (finish_*_norc) instead. --blurx on/off forces it; the verdict
        # and its numbers go to blurx.json. When the gate says no, the finish falls back exactly as a computer with
        # no third-party tools would (same steps, no deconvolution).
        import blurx_gate  # noqa: PLC0415
        gate_master = work / "process" / f"{a.name}_2_abe.xisf"   # the ABE'd linear master the finish works from
        if not gate_master.exists():
            _res = sorted((work / "result").glob(f"{a.name}*.xisf"))
            if _res:
                gate_master = _res[0]
        gate = blurx_gate.decide(gate_master, a.blurx, installed=rc_installed)
        (work / "blurx.json").write_text(json.dumps(gate, indent=1))
        print(f"deconvolution gate: {gate['say']}", flush=True)
        # the gate turns off deconvolution only (job.use_bxt, read by the finish); the finish itself is still chosen by
        # whether the third-party tools are here, so a gated picture keeps denoise, star removal and the v8 / nebula recipe
        job["use_bxt"] = bool(gate["use_bxt"])
        job["bxt_why"] = "; ".join(gate.get("reasons") or []) or gate.get("say", "")
        (HERE / "job.json").write_text(json.dumps(job, indent=1))
        rc = rc_installed
        # the nebula preset has its own no-RC finish (the galaxy one crushed a nebula's sky: bg 13 vs 38)
        neb = a.preset == "nebula"
        # galaxies get the v8 finish; v6 finish_standard.js stays for reruns
        fin = ("finish_nebula.js" if neb else "finish_v8.js") if rc else \
            ("finish_nebula_norc.js" if neb else "finish_standard_norc.js")
        if palette != "none" and rc:   # the palette finish needs the third-party tools (stars out of each line)
            fin = "finish_palette.js"
        elif palette != "none":
            print("the palette finish needs the third-party star tools: the nebula finish instead", flush=True)
        if not rc_installed:
            print(f"no third-party tools on this computer: the {'nebula' if neb else 'v6'} finish with PixInsight's own tools",
                  flush=True)
        subprocess.run([PI, "-n", "--automation-mode", "--no-startup-check-updates", "--no-splash",
                        f"-r={HERE / fin}", "--force-exit"], stdout=log, stderr=subprocess.STDOUT, timeout=3600)
        st = json.loads((work / "status.json").read_text())
        print(f"{fin}: {(time.time() - t2) / 60:.1f} min: {st}", flush=True)
        final = work / "process" / (f"{a.name}_{palette}.tif" if fin == "finish_palette.js" else
                                    f"{a.name}_{'nebula' if a.preset == 'nebula' else ('v8' if fin == 'finish_v8.js' else 'standard')}.tif")
        if st.get("step") == "done" and final.exists():
            # the provenance sidecar beside the final TIF (Gallery and NAS take it with the picture), so
            # Sign for release is filled in from what was actually stacked; nothing here signs anything
            try:
                import provenance  # noqa: PLC0415
                try:
                    from acave_processing import VERSION as companion  # noqa: PLC0415
                except Exception:  # noqa: BLE001 - a checkout without the package: the version is simply not named
                    companion = ""
                masters = sorted((work / "result").glob(f"{a.name}*.xisf"))
                nas = f"{_env.NAS_WORK.rstrip('/')}/{Path(a.stack).expanduser().name}" \
                    if _env.NAS_WORK and _env.DESTINATION in ("nas", "both") else ""
                side = provenance.write(final, provenance.build(
                    a.target, [str(x) for x in lights], a.ra_deg, a.dec_deg,
                    master_xisf=str(masters[0].relative_to(work)) if masters else "", final_tif=final.name,
                    nas_folder=nas, finish=fin, preset=a.preset, palette=palette if palette != "none" else "",
                    companion=companion))
                print(f"provenance: {side.name}", flush=True)
            except Exception as exc:  # noqa: BLE001 - provenance is a help for signing later, never a reason to fail
                print(f"provenance not written: {exc}", flush=True)
        if st.get("step") == "done" and final.exists() and not a.no_finalize:
            # the last step: the TIF into the Gallery, the working files to the NAS
            subprocess.run([sys.executable, str(Path(__file__).parent / "finalize.py"), "--work", str(Path(a.stack).expanduser()),
                            "--final", str(final), "--event", a.event or a.target], check=True)
