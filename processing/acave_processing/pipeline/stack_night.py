#!/usr/bin/env python3
"""Stack a night's Autorun lights with master darks and bias, on the processing computer, with AstroCave's own code.

Lights are always stacked with the darks and the bias. Frames are fetched from the rig's Gallery (which
brings them back from the NAS with the rig's own login), masters are built with calib.py, and the lights are calibrated,
aligned and averaged with livestack.py (kappa-sigma rejection removes satellite and aircraft trails). The result (a
32-bit float FITS and a JPEG) is kept under --out.

  stack_night.py --target "M 33" --exclude 20261101-192229 --exclude 20261101-192539 --out ~/stacks/m33
  [--limit-lights 3 --limit-cal 5   for a quick test]
"""
import argparse, json, shutil, sys, time, urllib.parse, urllib.request
import os
from pathlib import Path
from types import SimpleNamespace

import os  # noqa: E402
sys.path[:0] = [os.environ.get("ACAVE_PHASE4", ""), os.environ.get("ACAVE_PHASE2", "")]   # the companion: the installed release

import _env  # noqa: E402
from _env import RIG_URL as A  # noqa: E402 - the companion: the paired rig


NAS_LIST = False   # set once the arguments are read: list the NAS share's frames too


def listing(folder):
    """The rig's frames in ``folder`` and, when the NAS share is mounted here, the ones only on the NAS (the
    rig clears its frames after 14 days, so an older night's frames are on the NAS alone)."""
    out, off = [], 0
    while True:
        q = urllib.parse.urlencode({"folder": folder, "offset": off, "limit": 500})
        d = json.loads(_env.urlopen(f"{A}/api/gallery?{q}", timeout=120).read())
        out += d.get("files", [])
        off += 500
        if off >= d.get("total", 0):
            break
    if NAS_LIST:
        have = {f["name"] for f in out}
        d = Path(_env.NAS_DIR) / folder
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in (".fit", ".fits") and p.name not in have and not p.name.startswith("."):
                    out.append({"name": p.name, "path": f"{folder}/{p.name}", "size": p.stat().st_size, "kind": "fits",
                                "nas_only": True})
    return out


def nas_root():
    """The NAS folder the rig copies frames to, as mounted on this computer by SMB, or None (both ways are kept,
    in case a user has no NAS). Found from the rig's own network-drive settings (host and folder), so
    any NAS works; an AFP mount is never used (it returned wrong data for large files)."""
    if _env.NAS_DIR and (Path(_env.NAS_DIR) / "Autorun").is_dir():   # the companion found or was given it
        return Path(_env.NAS_DIR)
    import subprocess
    try:
        st = json.loads(_env.urlopen(f"{A}/api/remote", timeout=30).read()).get("settings") or {}
    except Exception:  # noqa: BLE001 - no answer: no NAS route
        return None
    if not st.get("enabled") or not st.get("host"):
        return None
    share = Path(str(st.get("path") or "").rstrip("/")).name
    for line in subprocess.run(["mount"], capture_output=True, text=True).stdout.splitlines():
        if "(smbfs" in line and (f"@{st['host']}/" in line or f"//{st['host']}/" in line):
            src, mp = line.split(" on ", 1)[0], line.split(" on ", 1)[1].rsplit(" (", 1)[0]
            if urllib.parse.unquote(src.rsplit("/", 1)[-1]) == share:
                return Path(mp)
    return None


NAS = None
COUNT = {"nas": 0, "rig": 0}
# auto: the first frame comes each way and the faster way takes the rest (on one NAS the rig's FTP route ran 5x
# faster than SMB while the NAS was busy; another NAS may be the other way round)
ROUTE = {"choice": None, "timed": {}}


# calibration cache: the raw darks, bias, flats and flat-darks this computer
# has fetched are kept and used again (same name and size), instead of ~1.5 GB fetched for every stack. Raw frames are
# never deleted by hand; the stacking itself is unchanged.
CAL_CACHE = Path(os.environ.get("ACAVE_CAL_CACHE") or (Path.home() / "ACave-dev" / "calib-cache"))
CAL_KINDS = ("Autorun/Dark", "Autorun/Bias", "Autorun/Flat", "Autorun/FlatDark")


def _cal_kind(path):
    return next((k for k in CAL_KINDS if str(path).startswith(k + "/")), None)


def fetch(path, dst, size=None, nas_only=False):
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    kind = _cal_kind(path)
    cached = CAL_CACHE / kind / dst.name if kind else None
    if cached is not None and cached.is_file() and (size is None or cached.stat().st_size == int(size)):
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(cached, dst)            # same disk: no copy
        except OSError:
            shutil.copy2(cached, dst)
        COUNT["cache"] = COUNT.get("cache", 0) + 1
        return dst
    got = _fetch_uncached(path, dst, size, nas_only)
    if cached is not None and got is not None and Path(got).is_file():
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_name(cached.name + ".part")
            shutil.copy2(got, tmp)
            tmp.replace(cached)
        except OSError:
            pass   # the cache is only a saving: the stack goes on
    return got


def _fetch_uncached(path, dst, size=None, nas_only=False):
    if nas_only:   # on the NAS alone (the rig cleared it): never timed against the rig, which does not have it
        got = _from_nas(path, dst, size)
        if got is None:
            raise SystemExit(f"could not read {path} from the NAS share")
        return got
    use_nas = NAS is not None and ROUTE["choice"] in (None, "nas") and not (ROUTE["choice"] is None and "nas" in ROUTE["timed"])
    t0 = time.time()
    got = _from_nas(path, dst, size) if use_nas else None
    if got is not None:
        _timed("nas", time.time() - t0)
        return got
    t0 = time.time()
    out = _from_rig(path, dst)
    _timed("rig", time.time() - t0)
    return out


def _timed(route, secs):
    if ROUTE["choice"] is None and NAS is not None and route not in ROUTE["timed"]:
        ROUTE["timed"][route] = secs
        if len(ROUTE["timed"]) == 2:
            ROUTE["choice"] = min(ROUTE["timed"], key=ROUTE["timed"].get)
            print(f"  route: {ROUTE['choice']} (first frame {ROUTE['timed']['nas']:.0f} s from the NAS, "
                  f"{ROUTE['timed']['rig']:.0f} s through the rig)", flush=True)


def _from_nas(path, dst, size):
    src = NAS / path   # straight from the NAS share, when the file is there whole
    if src:
        try:
            if src.is_file() and (size is None or src.stat().st_size == size):
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".part")
                shutil.copyfile(src, tmp)
                if size is None or tmp.stat().st_size == size:
                    tmp.rename(dst); COUNT["nas"] += 1
                    return dst
        except OSError as e:
            print(f"  NAS read {Path(path).name}: {e}; through the rig instead", flush=True)
    return None


def _from_rig(path, dst):
    COUNT["rig"] += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(4):
        try:
            q = urllib.parse.urlencode({"path": path})
            with _env.urlopen(f"{A}/api/gallery/file?{q}", timeout=600) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.rename(dst)
            return dst
        except Exception as e:  # noqa: BLE001 - the rig busy: try again
            print(f"  fetch {Path(path).name}: {e}; again in 20 s", flush=True)
            time.sleep(20)
    raise SystemExit(f"could not fetch {path}")


ap = argparse.ArgumentParser()
ap.add_argument("--target", required=True); ap.add_argument("--out", required=True)
# a mosaic's panels live in Autorun/Light/Mosaic <name>/<panel>: the folder can be given
ap.add_argument("--dir", default="", help="the lights' folder from the data folder (default Autorun/Light/<target>)")
ap.add_argument("--exclude", action="append", default=[]); ap.add_argument("--exposure", type=float, default=180.0)
ap.add_argument("--temp-c", type=float, default=-20.0); ap.add_argument("--gain", default="gain100")
ap.add_argument("--limit-lights", type=int, default=0); ap.add_argument("--limit-cal", type=int, default=0)
# the processing hand-off: --exposure 0 = the lights' most common exposure (darks to match);
# --since YYYYMMDD-HHMMSS (local, as in the frame names) = this session only; --fetch-only = for PixInsight
ap.add_argument("--since", default=""); ap.add_argument("--fetch-only", action="store_true")
ap.add_argument("--until", default="", help="frames before this local YYYYMMDD-HHMMSS (a transient-stack window)")
ap.add_argument("--no-flats", action="store_true", help="leave the flats out (default: the lights' filter's newest flats)")
ap.add_argument("--source", choices=("auto", "nas", "rig"), default="auto",
                help="auto: the NAS share when it is mounted by SMB, else through the rig; rig: always through the rig")
a = ap.parse_args()
NAS_LIST = a.source != "rig" and bool(_env.NAS_DIR) and (Path(_env.NAS_DIR) / "Autorun").is_dir()
LDIR = (a.dir or f"Autorun/Light/{a.target}").strip("/")
if ".." in LDIR.split("/") or not LDIR.startswith("Autorun/Light/"):
    raise SystemExit(f"--dir must be a folder under Autorun/Light: {LDIR}")
root = Path(a.out).expanduser()
data = root / "data"


def same_temp(name):   # ..._-19.7C_0001.fit: within 1.5 C of the target
    try:
        t = float(name.rsplit("_", 2)[-2].rstrip("C"))
    except ValueError:
        return False
    return abs(t - a.temp_c) <= 1.5


def lights_in(folder):
    try:
        return [f for f in listing(folder) if f["kind"] == "fits" and not any(x in f["name"] for x in a.exclude)]
    except Exception:  # noqa: BLE001 - no such folder on the rig
        return []


lights = lights_in(LDIR)
if not lights and not a.dir:
    # (else "no lights of NGC 281 Pacman found"): a plan group saves under
    # Autorun/Light/<group> <target>/<target> (e.g. "Narrowband NGC 281 Pacman/NGC 281 Pacman"): look one level down
    try:   # the rig's gallery lists folders under "dirs"
        q = urllib.parse.urlencode({"folder": "Autorun/Light", "offset": 0, "limit": 1})
        groups = [d["name"] for d in json.loads(_env.urlopen(f"{A}/api/gallery?{q}", timeout=120).read()).get("dirs", [])]
    except Exception:  # noqa: BLE001
        groups = []
    if NAS_LIST and (Path(_env.NAS_DIR) / "Autorun" / "Light").is_dir():
        groups += [p.name for p in (Path(_env.NAS_DIR) / "Autorun" / "Light").iterdir() if p.is_dir()]
    groups = sorted(set(groups))
    for g in groups:
        if g == a.target or not (g.endswith(" " + a.target) or g.endswith("_" + a.target)):
            continue
        found = lights_in(f"Autorun/Light/{g}/{a.target}") or lights_in(f"Autorun/Light/{g}")
        if found:
            LDIR = f"Autorun/Light/{g}/{a.target}" if lights_in(f"Autorun/Light/{g}/{a.target}") else f"Autorun/Light/{g}"
            lights = found
            print(f"{len(found)} lights of {a.target} in {LDIR} (a plan group's folder)", flush=True)
            break
if not a.dir:
    # (else only some frames get stacked): a transient block saves under Autorun/Light/Transients/
    # <target>; those frames are the same target and go into the same picture (fetched beside the others)
    seen = {f["name"] for f in lights}
    extra = [f for f in lights_in(f"Autorun/Light/Transients/{a.target}") if f["name"] not in seen]
    if extra:
        print(f"{len(extra)} more lights of {a.target} from Autorun/Light/Transients", flush=True)
    lights += extra
lights.sort(key=lambda f: f["name"])
import re, collections  # noqa: E401,E402
if a.since:
    lights = [f for f in lights if (re.search(r"_(\d{8}-\d{6})_", f["name"]) or [None, "0"])[1] >= a.since]
if a.until:
    lights = [f for f in lights if (re.search(r"_(\d{8}-\d{6})_", f["name"]) or [None, "99"])[1] < a.until]
if a.exposure <= 0:
    exps = collections.Counter(m.group(1) for f in lights for m in [re.search(r"_(\d+(?:\.\d+)?)s_", f["name"])] if m)
    if not exps:
        raise SystemExit(f"no lights of {a.target} found")
    a.exposure = float(exps.most_common(1)[0][0])
    lights = [f for f in lights if re.search(rf"_{a.exposure:g}(?:\.0)?s_", f["name"])]
    print(f"exposure {a.exposure:g} s (the lights' most common)", flush=True)
# one filter per picture (dual-band and broadband are never mixed in one panel). A few frames
# through another filter are left out and named; the file name carries the filter (..._Bin1_<filter>_...)
def ftok(name):
    m = re.search(r"_Bin\d+_([^_]+)_", name)
    return m.group(1) if m else ""


fc = collections.Counter(ftok(f["name"]) for f in lights)
if len(fc) > 1:
    keepf = fc.most_common(1)[0][0]
    mix = ", ".join(f"{k or '?'} {v}" for k, v in fc.most_common())   # (Python 3.10: no nested quotes)
    print(f"lights through {len(fc)} filters ({mix}): this picture "
          f"takes the {keepf} ones (one filter per picture)", flush=True)
    lights = [f for f in lights if ftok(f["name"]) == keepf]
lfilter = ftok(lights[0]["name"]) if lights else ""
darks = [f for f in listing("Autorun/Dark") if f"_{a.exposure:g}s_" in f["name"] and a.gain in f["name"] and same_temp(f["name"])
         and "FlatDark" not in f["name"]]
# the flats are used: the lights' filter's newest flats and the flat-darks
# of the same exposure; pi_stack.py keeps them only if they make the lights more even
flats, flatdarks = [], []
if lfilter and not a.no_flats:
    try:
        allf = [f for f in listing("Autorun/Flat") if f"_{lfilter}_" in f["name"] and a.gain in f["name"]]
    except Exception:  # noqa: BLE001 - no flats on the rig
        allf = []
    days = sorted({(re.search(r"_(\d{8})-\d{6}_", f["name"]) or [None, ""])[1] for f in allf})
    if days:
        flats = [f for f in allf if f"_{days[-1]}-" in f["name"]]
        fexp = collections.Counter(m.group(1) for f in flats for m in [re.search(r"_(\d+(?:\.\d+)?)s_", f["name"])] if m)
        fx = fexp.most_common(1)[0][0] if fexp else ""
        flats = [f for f in flats if f"_{fx}s_" in f["name"]]
        flatdarks = [f for f in listing("Autorun/Dark") if "FlatDark" in f["name"] and f"_{fx}s_" in f["name"]
                     and a.gain in f["name"]]
        print(f"flats: {len(flats)} through {lfilter} ({days[-1]}, {fx} s), {len(flatdarks)} flat-darks", flush=True)
    else:
        print(f"flats: none through {lfilter} on the rig", flush=True)
bias = [f for f in listing("Autorun/Bias") if a.gain in f["name"] and same_temp(f["name"])]
if a.limit_lights:
    lights = lights[:a.limit_lights]
if a.limit_cal:
    darks, bias = darks[:a.limit_cal], bias[:a.limit_cal]
print(f"{len(lights)} lights (left out: {', '.join(a.exclude) or 'none'}), {len(darks)} darks, {len(bias)} bias", flush=True)
if a.source != "rig":
    NAS = nas_root()
    if NAS is None and a.source == "nas":
        raise SystemExit("--source nas: the rig's NAS share is not mounted on this computer by SMB")
    if a.source == "nas":
        ROUTE["choice"] = "nas"   # asked for: no timing, the NAS for every frame (the rig only for one that is missing)
print(f"frames from: {'the NAS share ' + str(NAS) + ' (SMB), the rig for any missing' if NAS else 'the rig'}", flush=True)
for kind, files in (("Autorun/Dark", darks), ("Autorun/Bias", bias), ("Autorun/Flat", flats),
                    ("Autorun/FlatDark", flatdarks), (LDIR, lights)):
    for i, f in enumerate(files, 1):
        fetch(f["path"], data / kind / f["name"], f.get("size"), f.get("nas_only", False))
        if i % 10 == 0 or i == len(files):
            print(f"  {kind}: {i}/{len(files)} fetched", flush=True)

# lights can be 6240 px wide (a 2x2 frame's width rounded to 16 carried over into the full-resolution
# frames) and the darks and bias 6248: the masters would not fit and be skipped. The lights are the darks' first
# columns (x = 0: 81 % of the dark's hot pixels sit there in a light, 0-2 % at other offsets), so wider calibration
# frames are cut to the lights' width, after checking that again here, keeping the header fields calib.py groups by
import numpy as np  # noqa: E402
from acave_api import fits  # noqa: E402

light_files = sorted((data / LDIR).glob("*.fit"))
if not light_files:
    raise SystemExit(f"no lights of {a.target} (with these choices)")
# the lights themselves can come in two widths (6240, or 6248 after a driver restart). Masters cut to the first
# light's 6240 let PixInsight calibrate only the lights that fit, and the rest were lost without a word. Every frame
# is therefore cut to the narrowest light (the same top-left rule; every
# header field of a light is kept).
widths = {p: int(fits.header(p)["NAXIS1"]) for p in light_files}
lw = min(widths.values())
STRUCT = {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "BZERO", "BSCALE", "EXTEND", "END"}
wide_lights = [p for p, w in widths.items() if w > lw]
for p in wide_lights:
    h, img = fits.read_image(p)
    if img.dtype != np.uint16:
        raise SystemExit(f"{p.name}: a {img.dtype} light: not cutting it")
    tmp = p.with_suffix(".tmpcut")
    fits.write_image(tmp, img[:, :lw], {k: (v, "") for k, v in h.items() if k not in STRUCT and v is not None})
    tmp.replace(p)
if wide_lights:
    print(f"  {len(wide_lights)} of {len(light_files)} lights cut to {lw} px (the narrowest light)", flush=True)
KEEP = ("INSTRUME", "XBINNING", "YBINNING", "GAIN", "OFFSET", "BAYERPAT", "XBAYROFF", "YBAYROFF", "EXPTIME",
        "CCD-TEMP", "FILTER", "IMAGETYP", "FRAME", "DATE-OBS", "ROWORDER")


def hot_pixels_at_zero(dark_path, light_path):
    _, d = fits.read_image(dark_path); _, l = fits.read_image(light_path)
    d, l = d.astype(np.float32), l.astype(np.float32)
    c = d[20:-20, 20:-20]; ys, xs = np.nonzero(c > np.median(c) + 30 * np.std(c)); ys += 20; xs += 20
    ok = (xs >= 1) & (xs < l.shape[1] - 1)
    if ok.sum() < 10:
        return None
    lv = l[ys[ok], xs[ok]]; nb = (l[ys[ok], xs[ok] - 1] + l[ys[ok], xs[ok] + 1]) / 2
    return float(np.mean(lv > nb + 200))


for kind in ("Dark", "Bias", "FlatDark", "Flat"):
    wide = [p for p in sorted((data / "Autorun" / kind).glob("*.fit")) if int(fits.header(p)["NAXIS1"]) > lw]
    if not wide:
        continue
    if kind == "Dark":
        share = hot_pixels_at_zero(wide[0], light_files[0])
        print(f"{len(wide)} {kind.lower()} frames wider than the lights ({lw} px): hot pixels line up at x=0 in "
              f"{share * 100 if share is not None else float('nan'):.0f} % ", flush=True)
        if share is None or share < 0.5:
            raise SystemExit("the calibration frames do not line up with the lights at x=0: not cutting them")
    for p in wide:
        h, img = fits.read_image(p)
        extra = {k: (h[k], "") for k in KEEP if h.get(k) is not None}
        tmp = p.with_suffix(".tmpcut")
        fits.write_float(tmp, np.asarray(img, np.float32)[:, :lw], extra)
        tmp.replace(p)
    print(f"  {len(wide)} {kind.lower()} frames cut to {lw} px", flush=True)

print(f"fetched: {COUNT['nas']} from the NAS, {COUNT['rig']} through the rig, {COUNT.get('cache', 0)} calibration frames "
      f"from this computer's cache ({CAL_CACHE})", flush=True)
if a.fetch_only:
    print(f"fetched to {data}", flush=True)
    raise SystemExit(0)
# only for stacking here (not the companion's fetch): these need Python 3.11+ (tomllib)
from acave_api.calib import Calibration  # noqa: E402
from acave_api.livestack import LiveStack  # noqa: E402
cal = Calibration(data)
for src in cal.sources():
    if src.get("kind") in ("bias", "dark"):
        print(f"building master {src['kind']}: {src.get('label')} ({src.get('frames')} frames, {src.get('temp_c')} C)", flush=True)
        try:
            cal.build(src["kind"], src["key"], wait=True)
        except Exception as exc:  # noqa: BLE001 - a few odd old darks (e.g. offset 1) must not stop the whole stack
            print(f"  skipped: {exc} (the lights use the other masters)", flush=True)
            continue
        print(f"  {cal.job.state}: {cal.job.error or cal.job.master}", flush=True)
print("masters:", [m.name for m in cal.masters()], flush=True)

cfg = SimpleNamespace(state_dir=root / "state", data_dir=data)
(root / "state" / "preview").mkdir(parents=True, exist_ok=True)
cam = SimpleNamespace(after_frame=[], data_dir=data)
ls = LiveStack(cfg, cam, cal)
ls.settings.use_bias = ls.settings.use_dark = True
for p in sorted((data / LDIR).glob("*.fit")):
    r = ls.add(p, a.target, a.exposure)
    print(f"  {p.name[-40:]}: {'stacked' if r.get('accepted') else 'LEFT OUT: ' + str(r.get('reason') or r)}", flush=True)
st = ls.status()
print("calibration:", json.dumps((st.get("state") or st).get("calibration") or {})[:300], flush=True)
saved = ls.save()
out = data / saved["path"]
final = root / out.name
shutil.copy2(out, final)
shutil.copy2(ls.preview_file, final.with_suffix(".jpg"))
print(f"STACK: {final} ({ls.state.stacked} frames) and {final.with_suffix('.jpg')}", flush=True)
