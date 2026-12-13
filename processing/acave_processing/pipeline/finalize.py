#!/usr/bin/env python3
"""The last step of every AstroCave processing run: the working files move to the NAS and the final product
stays in the Gallery.

    finalize.py --work DIR --final FILE.tif --event "2026-11-01 M 33" [--nas /Volumes/Share/AstroCave]

1. the final 16-bit TIF into the Gallery event on the rig (in pieces: gallery_upload.py)
2. the whole working folder copied to the NAS (<nas>/<work folder name>), then checked file by file by checksum
3. only when every file matches: the local working folder removed
Nothing is removed if any step fails.
"""
import argparse, hashlib, os, shutil, subprocess, sys, time
import _env  # the companion: the NAS folder, working folder, destination and keep-work setting
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--final", required=True); ap.add_argument("--event", required=True)
ap.add_argument("--name", help="the file name in the Gallery (default: the final file name)")
ap.add_argument("--nas", default="", help="default: AstroFits/AstroCave on the NAS share mounted by SMB")
ap.add_argument("--keep-local", action="store_true", help="copy to the NAS but do not remove the local folder")
ap.add_argument("--skip-gallery", action="store_true", help="the TIF is in the Gallery already (a rerun)")
ap.add_argument("--keep", choices=("essential", "all"), default="essential",
                help="essential (default): only what cannot be re-made goes to the NAS; all: the whole working set")
a = ap.parse_args()
work, final = Path(a.work).expanduser().resolve(), Path(a.final).expanduser().resolve()
say = lambda s: print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)
if not final.is_file() or final.suffix.lower() not in (".tif", ".tiff"):
    raise SystemExit(f"the final product must be a TIF: {final}")
WANT_GALLERY = _env.DESTINATION in ("gallery", "both")
WANT_NAS = _env.DESTINATION in ("nas", "both")
NAS_AWAY = ""
if WANT_NAS and not a.nas:
    a.nas = _env.NAS_WORK
    if not a.nas:
        NAS_AWAY = "no NAS folder is set in AstroCave Processing (acave-processing setup)"
if WANT_NAS and not NAS_AWAY and not Path(a.nas).parent.is_dir():
    NAS_AWAY = f"the NAS is not mounted: {a.nas}"
if NAS_AWAY:
    # with the NAS away, "Gallery and NAS" would fail every job at this step, after the picture was finished,
    # so nothing would reach the Gallery. With the Gallery wanted too, the picture goes there and the
    # working files stay here (never removed) for the NAS later; NAS-only still stops.
    if not WANT_GALLERY:
        raise SystemExit(f"this computer is set to put the working files on the NAS, but {NAS_AWAY}")
    print(f"{time.strftime('%H:%M:%S')} NAS left out: {NAS_AWAY}; the working files stay on this computer", flush=True)
    WANT_NAS, a.keep_local = False, True
def mount_of(path):
    """The mount a path really lies on: the longest mount point that holds it (checking one fixed parent
    let an explicit --nas on an AFP mount through)."""
    best = None
    rp = os.path.realpath(path)
    for line in subprocess.run(["mount"], capture_output=True, text=True).stdout.splitlines():
        if " on " not in line or " (" not in line:
            continue
        mp = line.split(" on ", 1)[1].rsplit(" (", 1)[0]
        kind = line.rsplit(" (", 1)[1].split(",")[0]
        if (rp == mp or rp.startswith(mp.rstrip("/") + "/")) and (best is None or len(mp) > len(best[0])):
            best = (mp, kind)
    return best
if WANT_NAS:
    nas_mount = mount_of(Path(a.nas).parent if not Path(a.nas).exists() else a.nas)
    if not nas_mount or nas_mount[1] not in ("smbfs", "cifs", "smb3", "nfs", "nfs4"):
        raise SystemExit(f"{a.nas} is not on an SMB or NFS mount ({nas_mount}): refused (AFP returned wrong data for large files)")
stacks = _env.WORK.resolve()
if stacks not in work.parents:
    raise SystemExit(f"--work must be a folder under {stacks} (it is removed after the copy is checked): {work}")
if WANT_NAS:
    say(f"NAS: {a.nas}")

if not WANT_GALLERY:
    say("Gallery: not this time (this computer puts the result on the NAS only)")
elif a.skip_gallery:
    say("Gallery: already there (--skip-gallery)")
else:
  up = subprocess.run([sys.executable, str(Path(__file__).parent / "gallery_upload.py"), str(final), "--event", a.event]
                    + (["--name", a.name] if a.name else []), capture_output=True, text=True)
  if up.returncode != 0 or "saved:" not in up.stdout:
      raise SystemExit(f"Gallery upload failed: {up.stdout[-300:]} {up.stderr[-300:]}")
  say(up.stdout.strip().splitlines()[-1])

# the calibrated, debayered and aligned frames are re-made from the raw frames (already on the
# NAS), so they are not kept anywhere; only what cannot be re-made goes to the NAS
REMADE_DIRS = {"deb", "reg", "cc", "deb_cc", "reg_cc", "darks_c", "in", "data", "reprojected", "fetch", "debayered",
               "registered", "calibrated", "cosmetized"}
def remade(rel):
    parts = rel.parts
    if any(d in REMADE_DIRS for d in parts[:-1]):
        return True
    if "calib" in parts[:-1] and parts[-2] in ("darks", "bias"):   # mosaic: 16-bit copies of raw darks/bias
        return True
    return len(parts) >= 2 and parts[-2] == "cal" and parts[-1].startswith("Light") and parts[-1].endswith("_c.xisf")
def to_trash(folder):
    """To the Trash, not deleted outright: the owner empties it (macOS ~/.Trash, Linux the freedesktop Trash)."""
    stamp = f"{folder.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    if sys.platform == "darwin":
        dest = Path.home() / ".Trash" / stamp
    else:
        dest = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "Trash" / "files" / stamp
        dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(folder), str(dest))
    return dest
if not WANT_NAS and NAS_AWAY:
    # space matters: two kept stacks can take over 100 GB. Kept for the NAS later is
    # only what it would take (what cannot be re-made from the raw frames); the rest goes to the Trash.
    gone = [x for x in work.rglob("*") if x.is_file() and not x.is_symlink() and remade(x.relative_to(work))]
    if gone:
        stamp = f"{work.name}-remakeable-{time.strftime('%Y%m%d-%H%M%S')}"
        base = (Path.home() / ".Trash" if sys.platform == "darwin" else
                Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "Trash" / "files") / stamp
        size = sum(x.stat().st_size for x in gone)
        for x in gone:
            dest = base / x.relative_to(work)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(x), str(dest))
        say(f"working files kept for the NAS: what cannot be re-made ({work}); {len(gone)} re-makeable files "
            f"({size / 1e9:.1f} GB) moved to the Trash")
    say(f"final product: Gallery event {a.event!r}")
    sys.exit(0)
if not WANT_NAS:
    if a.keep_local or _env.KEEP_WORK:
        say(f"working files kept: {work}")
    else:
        say(f"local working folder moved to the Trash: {to_trash(work).name}")
    say(f"final product: Gallery event {a.event!r}")
    sys.exit(0)
files = [p for p in work.rglob("*") if p.is_file() and not p.is_symlink()
         and (a.keep == "all" or not remade(p.relative_to(work)))]
if final.is_relative_to(work) and final not in files:
    files.append(final)
# one NAS writer at a time (a NAS can give "Bad file descriptor" to concurrent writers, and two batch
# workers may run side by side). Held until this process ends.
import fcntl
_lockdir = Path.home() / ".astrocave-locks"
_lockdir.mkdir(exist_ok=True)
_nas_lock = open(_lockdir / "nas-writer.lock", "w")
try:
    fcntl.flock(_nas_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    say("waiting for the NAS: another save is running (one writer at a time)")
    fcntl.flock(_nas_lock, fcntl.LOCK_EX)
    say("the NAS is free: saving")
dest = Path(a.nas) / work.name
dest.mkdir(parents=True, exist_ok=True)
listing = dest.parent / f".{work.name}.files"
listing.write_text("\n".join(str(p.relative_to(work)) for p in files) + "\n")
size_all = sum(p.stat().st_size for p in work.rglob("*") if p.is_file() and not p.is_symlink())
say(f"copying {len(files)} files ({sum(p.stat().st_size for p in files) / 1e9:.1f} of {size_all / 1e9:.1f} GB: "
    f"{'everything' if a.keep == 'all' else 'what cannot be re-made'}) from {work} to {dest}")
r = subprocess.run(["rsync", "-a", f"--files-from={listing}", f"{work}/", f"{dest}/"], capture_output=True, text=True)
listing.unlink(missing_ok=True)
if r.returncode != 0:
    raise SystemExit(f"copy to the NAS failed: {r.stderr[-400:]}")

def digest(p, tries=4):
    """1 MB reads (an AFP mount can refuse 8 MB reads with EINVAL), retried on a network hiccup."""
    for t in range(tries):
        try:
            h = hashlib.blake2b(digest_size=16)
            with open(p, "rb", buffering=0) as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        return h.hexdigest()
                    h.update(b)
        except OSError:
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))

bad = []
for i, p in enumerate(files):
    q = dest / p.relative_to(work)
    if not q.is_file() or q.stat().st_size != p.stat().st_size or digest(q) != digest(p):
        bad.append(str(p.relative_to(work)))
    if (i + 1) % 200 == 0:
        say(f"  checked {i + 1}/{len(files)}")
size = sum(p.stat().st_size for p in files)
if bad:
    raise SystemExit(f"{len(bad)} files differ on the NAS (nothing removed): {bad[:5]}")
say(f"all {len(files)} files ({size / 1e9:.1f} GB) match on the NAS")
if a.keep_local or _env.KEEP_WORK:
    say("working files kept here too")
else:
    say(f"local working folder moved to the Trash: {to_trash(work).name}")
say(f"final product: {('Gallery event ' + repr(a.event) + '; ') if WANT_GALLERY else ''}full working set: {dest}")
