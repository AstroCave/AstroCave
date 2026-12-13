#!/usr/bin/env python3
"""Multi-session combine (first use: M 31, 36 h over 31 nights from two capture systems). One picture from lights
taken with different settings:

  1. the lights are grouped by what calibration has to match: gain, offset, exposure, filter, frame width;
  2. each group is calibrated with its own bias, darks and flats and debayered (pi_stack.py --stop-after-debayer,
     which also grades the group's frames and leaves the outliers out, named);
  3. every group's frames are aligned to one reference, matched night to night by LocalNormalization, and integrated
     together (pi_stack.py --combine), then processed, finished, and sent to the Gallery/NAS as any other picture.

<stack>/data/Autorun/ holds Light/<target>/ (all the lights) and Dark/, Bias/, Flat/, FlatDark/ (all the calibration;
each group picks what matches it). Groups smaller than --min-group are left out, named. --filters limits the picture
to some filters (e.g. the broadband ones for natural colour: "raw,uvir,lpro,none").
"""
import argparse, json, os, re, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

from astropy.io import fits

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--stack", required=True); ap.add_argument("--target", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--ra-deg", type=float, required=True); ap.add_argument("--dec-deg", type=float, required=True)
ap.add_argument("--preset", choices=("galaxy", "nebula"), default="galaxy"); ap.add_argument("--event")
ap.add_argument("--filters", default="", help="comma list of filters to use (case/spaces ignored; 'none' = no filter word)")
ap.add_argument("--min-group", type=int, default=5)
ap.add_argument("--no-local-normalization", action="store_true")
ap.add_argument("--no-finalize", action="store_true")
ap.add_argument("--palette", default="auto")
ap.add_argument("--edge-crop", type=int, default=0, help="trim this many px from every frame's edges before the combine")
ap.add_argument("--stop-after-integration", action="store_true")
a = ap.parse_args()


def fnorm(v):
    return "".join(ch for ch in str(v or "").lower() if ch.isalnum()) or "none"


stack = Path(a.stack).expanduser()
data = stack / "data" / "Autorun"
lights = sorted((data / "Light" / a.target).glob("*.fit"))
if not lights:
    raise SystemExit(f"no lights in {data / 'Light' / a.target}")
want = {fnorm(f) for f in a.filters.split(",") if f.strip()} if a.filters else None
groups, skipped = defaultdict(list), defaultdict(int)
for p in lights:
    h = fits.getheader(p)
    key = (float(h.get("GAIN", -1)), float(h.get("OFFSET", -1)), float(h.get("EXPTIME", 0)), fnorm(h.get("FILTER")),
           int(h.get("NAXIS1", 0)))
    if want is not None and key[3] not in want:
        skipped[key[3]] += 1
        continue
    groups[key].append(p)
for f, n in skipped.items():
    print(f"filter {f}: {n} lights not in this picture (--filters)", flush=True)
small = {k: v for k, v in groups.items() if len(v) < a.min_group}
for k, v in small.items():
    print(f"group gain {k[0]:g} offset {k[1]:g} {k[2]:g} s {k[3]}: only {len(v)} lights, left out", flush=True)
groups = {k: v for k, v in groups.items() if len(v) >= a.min_group}
if not groups:
    raise SystemExit("no group with enough lights")
order = sorted(groups, key=lambda k: -len(groups[k]) * k[2])   # the most integration first (its filter decides the finish)
print(f"{len(order)} groups, {sum(len(v) for v in groups.values())} lights, "
      f"{sum(len(groups[k]) * k[2] for k in order) / 3600:.1f} h:", flush=True)
for k in order:
    print(f"  gain {k[0]:g} offset {k[1]:g} {k[2]:g} s {k[3]} {k[4]} px: {len(groups[k])} lights", flush=True)

env = dict(os.environ)
py = sys.executable
deb, used_lights, reference, done_groups = [], [], "", 0
for i, k in enumerate(order, 1):
    sub = stack / "groups" / f"g{i}_{k[3]}_{k[2]:g}s_o{k[1]:g}"
    ld = sub / "data" / "Autorun" / "Light" / a.target
    ld.mkdir(parents=True, exist_ok=True)
    for p in groups[k]:
        if not (ld / p.name).exists():
            os.symlink(p.resolve(), ld / p.name)
    for kind in ("Dark", "Bias", "Flat", "FlatDark"):
        if (data / kind).is_dir() and not (sub / "data" / "Autorun" / kind).exists():
            os.symlink((data / kind).resolve(), sub / "data" / "Autorun" / kind)
    print(f"{time.strftime('%H:%M:%S')} group {i}/{len(order)} ({k[3]}, {k[2]:g} s, {len(groups[k])} lights): calibrating",
          flush=True)
    out = subprocess.run([py, str(HERE / "pi_stack.py"), "--stack", str(sub), "--target", a.target,
                          "--name", f"{a.name}_g{i}", "--ra-deg", str(a.ra_deg), "--dec-deg", str(a.dec_deg),
                          "--preset", a.preset, "--stop-after-debayer", "--no-finalize"],
                         env=env, capture_output=True, text=True, timeout=6 * 3600)
    (sub / "group_run.log").write_text(out.stdout + "\n--- stderr\n" + out.stderr)
    for line in out.stdout.splitlines():
        if re.search(r"^(flats|grading|DARKS|darks' level|no usable darks|alignment reference|  LEFT OUT|group )", line):
            print("   ", line, flush=True)
    got = sorted((sub / "pixinsight" / "deb").glob("*_d.xisf"))
    if out.returncode != 0 or not got:
        print(f"    group {i} FAILED (left out): {(out.stdout.splitlines() or [''])[-1][:200]} {out.stderr[-300:]}", flush=True)
        continue
    done_groups += 1
    deb += [str(p) for p in got]
    stems = {p.name[: -len("_c_d.xisf")] for p in got}
    used_lights += [str(p) for p in groups[k] if p.stem in stems]
    if not reference:   # the reference for all: the best frame of the biggest group
        m = re.search(r"alignment reference: (\S.*?) \(", out.stdout)
        reference = Path(m.group(1)).stem if m else ""
if not deb:
    raise SystemExit("no group could be calibrated")
combine = stack / "combine.json"
combine.write_text(json.dumps({"deb": deb, "lights": used_lights, "reference": reference, "groups": done_groups}, indent=1))
print(f"{time.strftime('%H:%M:%S')} combining {len(deb)} frames from {done_groups} groups "
      f"({'with' if not a.no_local_normalization else 'without'} LocalNormalization)", flush=True)
cmd = [py, str(HERE / "pi_stack.py"), "--stack", str(stack), "--target", a.target, "--name", a.name,
       "--ra-deg", str(a.ra_deg), "--dec-deg", str(a.dec_deg), "--preset", a.preset, "--combine", str(combine),
       "--palette", a.palette] + ([] if a.no_local_normalization else ["--local-normalization"]) + \
      (["--event", a.event] if a.event else []) + (["--no-finalize"] if a.no_finalize else []) + \
      (["--edge-crop", str(a.edge_crop)] if a.edge_crop else []) + (["--stop-after-integration"] if a.stop_after_integration else [])
sys.exit(subprocess.run(cmd, env=env).returncode)
