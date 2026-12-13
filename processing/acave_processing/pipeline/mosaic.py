#!/usr/bin/env python3
"""AstroCave mosaic, unattended, start to finish.

    mosaic.py --job <working folder>/mosaic_job.json

1. stack each panel (mosaic/stack_panels.js)  2. crop, gradient, plate solve each (mosaic/prep_panels.js)
3. reproject onto one sky grid (mosaic/reproject.js: PixInsight MosaicByCoordinates)
4. blend: matched in the overlaps and feathered (tools/mosaic_blend.py)
5. process.js (crop, gradient, plate solve, SPCC) and finish_mosaic.js (the v6 standard finish)
Every step is skipped when its result is already there, so a stopped run resumes.
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

import _env  # the companion: PixInsight and its rendered scripts
PI = _env.PI
HERE = _env.SCRIPTS
ap = argparse.ArgumentParser(); ap.add_argument("--job", default=str(HERE / "mosaic" / "job.json"))
ap.add_argument("--event", help="the Gallery event for the final TIF (default: '<name>')")
ap.add_argument("--no-finalize", action="store_true", help="leave the working files here (no Gallery, no NAS move)")
a = ap.parse_args()
job = json.loads(Path(a.job).read_text()); work = Path(job["work"])
t0 = time.time()
say = lambda s: print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def pi(script, status=None):
    sf = Path(status or work / "status.json")
    sf.unlink(missing_ok=True)   # never read the last step's "done" as this one's
    r = subprocess.run([PI, "-n", "--automation-mode", "--no-startup-check-updates", "--no-splash", f"-r={script}",
                        "--force-exit"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=6 * 3600)
    if not sf.exists():
        raise SystemExit(f"{Path(script).name}: PixInsight ended (code {r.returncode}) without a status: it did not run")
    st = json.loads(sf.read_text())
    if st.get("step") == "failed":
        raise SystemExit(f"{Path(script).name} failed: {st.get('error')}")
    return st


def filters_used():
    """The FILTER of each panel's first light (a test mosaic whose rows were shot through different
    filters, none and a tri-band filter, had a seam no matching can take out: the sky's colour differs)."""
    from astropy.io import fits
    out = {}
    for P in job["panels"]:
        try:
            out[P["name"]] = str(fits.getheader(P["lights"][0]).get("FILTER") or "none").strip() or "none"
        except Exception:
            out[P["name"]] = "?"
    return out


used = filters_used()
if len(set(used.values()) - {"?"}) > 1:
    say("WARNING: the panels were shot through different filters (" + ", ".join(f"{k} {v}" for k, v in used.items())
        + "): their sky colour differs, and a seam may show where they meet")
def one_angle_per_panel():
    """A panel stacks only frames shot at one camera angle (angle_groups.py)."""
    from astropy.io import fits
    from angle_groups import one_angle
    changed = False
    for P in job["panels"]:
        keep, note = one_angle(P["lights"], lambda f: fits.getheader(f).get("CAMANGLE"))
        if note:
            say(f"{P['name']}: {note}")
        if len(keep) != len(P["lights"]):
            P["lights"], changed = keep, True
    if changed:   # the job as stacked, so a resumed run stacks the same frames
        Path(a.job).write_text(json.dumps(job, indent=1))


one_angle_per_panel()


def even_depth():
    """Panels of very different depth show at the joins (coverage.py)."""
    from astropy.io import fits
    from coverage import depth_check, panel_depth
    depths = {P["name"]: panel_depth(P["lights"], lambda f: fits.getheader(f).get("EXPTIME")) for P in job["panels"]}
    say("depth: " + ", ".join(f"{k} {v / 60:.0f} min" for k, v in depths.items()))
    for w in depth_check(depths):
        say(f"WARNING: {w}")


even_depth()
if (HERE / "mosaic" / "job.json").resolve() != Path(a.job).resolve():
    shutil.copy(a.job, HERE / "mosaic" / "job.json")
for script, done in (("stack_panels.js", "master.xisf"), ("prep_panels.js", "{name}_solved.xisf")):
    if all((work / P["name"] / done.format(name=P["name"])).exists() for P in job["panels"]):
        say(f"{script}: done earlier")
    else:
        say(f"{script} ..."); say(f"{script}: {pi(HERE / 'mosaic' / script)['step']}")
ra = sorted((work / "reprojected").glob("*_ra.xisf"))
if len(ra) < len(job["panels"]):
    say("reproject.js ..."); st = pi(HERE / "mosaic" / "reproject.js"); say(st["log"][-1])
    ra = sorted((work / "reprojected").glob("*_ra.xisf"))
pix = work / "pixinsight"; (pix / "result").mkdir(parents=True, exist_ok=True); (pix / "process").mkdir(exist_ok=True)
blended = pix / "result" / f"{job['name']}.xisf"
if not blended.exists():
    say("blending ...")
    from astropy.io import fits
    h0 = fits.getheader(job["panels"][0]["lights"][0])
    kws = [f"DATE-OBS={h0['DATE-OBS']}", f"FOCALLEN={job['focal_mm']}", f"XPIXSZ={job['pixel_um']}", f"YPIXSZ={job['pixel_um']}",
           f"INSTRUME={h0.get('INSTRUME', 'ZWO ASI2600MC Pro')}", f"OBJECT={job['name']}"]
    subprocess.run([sys.executable, str(Path(__file__).parent / "mosaic_blend.py"), str(blended), *map(str, ra),
                    *[x for k in kws for x in ("--keyword", k)]], check=True)
# the per-image job for process.js and the finish (the mosaic centre as the plate-solve hint)
ras = [P["ra_deg"] for P in job["panels"]]; decs = [P["dec_deg"] for P in job["panels"]]
pjob = {"work": str(pix), "name": job["name"], "ra_deg": sum(ras) / len(ras), "dec_deg": sum(decs) / len(decs),
        "focal_mm": job["focal_mm"], "pixel_um": job["pixel_um"], "gaia_dir": job.get("gaia_dir"), "cfa": "RGGB",
        "lights": [], "darks": [], "bias": []}
(HERE / "job.json").write_text(json.dumps(pjob, indent=1))
if not (pix / "process" / f"{job['name']}_3_color.xisf").exists():
    say("process.js ..."); st = pi(HERE / "process.js", pix / "status.json"); say(f"process.js: {st['step']} {[l for l in st['log'] if 'solve' in l or 'gradient' in l]}")
# without the third-party AI tools (the companion on PixInsight 1.8) the same steps with PixInsight's own tools
fin = "finish_mosaic.js" if os.environ.get("ACAVE_RC_ASTRO", "1") == "1" else "finish_mosaic_norc.js"
say(f"{fin} ..."); st = pi(HERE / "mosaic" / fin, pix / "status.json"); say(f"finish: {st['step']} {st.get('error') or ''}")
if st.get("step") != "done":
    sys.exit(f"the mosaic finish failed: {st.get('error') or st.get('step')}")
final = pix / "process" / f"{job['name']}_mosaic.tif"
say(f"done in {(time.time() - t0) / 60:.0f} min: {final}")
# the provenance sidecar beside the mosaic (every panel's lights; the centre as the position), so Sign for
# release is filled in from what was stacked; nothing here signs anything
try:
    import provenance  # noqa: PLC0415
    try:
        from acave_processing import VERSION as companion  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        companion = ""
    side = provenance.write(final, provenance.build(
        job["name"].replace("_", " "), [f for P in job["panels"] for f in P["lights"]], pjob["ra_deg"], pjob["dec_deg"],
        master_xisf=str(blended.relative_to(work)), final_tif=final.name, finish=fin, preset="mosaic",
        companion=companion, extra={"panels": [{"name": P["name"], "frames": len(P["lights"])} for P in job["panels"]]}))
    say(f"provenance: {side.name}")
except Exception as exc:  # noqa: BLE001 - a help for signing later, never a reason to fail the mosaic
    say(f"provenance not written: {exc}")
if not a.no_finalize:   # the last step: the TIF into the Gallery, the working files to the NAS
    subprocess.run([sys.executable, str(Path(__file__).parent / "finalize.py"), "--work", str(work), "--final", str(final),
                    "--event", a.event or job["name"].replace("_", " ")], check=True)
