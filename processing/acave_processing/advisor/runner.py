"""Running what the user approved, and nothing else.

  run_proposal   a deeper multi-session picture: a stack folder of links to the proposal's own lights plus the
                 calibration library, then multi_stack.py (each group calibrated with its own darks/bias/flats,
                 aligned to one reference, LocalNormalization, one integration, the finish, the Gallery and the NAS)
  retry_save     a NAS save that failed or stuck, run again on its own (finalize.py: copy, check every file, and
                 only then the local folder to the Trash)

Both take PixInsight's lock (~/.astrocave-locks/pixinsight.lock: some third-party PixInsight tools load in one
PixInsight only) for the whole
run, and finalize.py takes the NAS-writer lock itself. Nothing here deletes: links and copies only.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1] / "pipeline"
LOCKS = Path.home() / ".astrocave-locks"


@contextmanager
def pixinsight_lock(say=print, env: dict | None = None):
    """Held for a whole run. Not taken when PixInsight is started through a wrapper that locks each run itself
    (a remote PixInsight wrapper, *_pi.py, takes this same lock per PixInsight start: holding it here too would wait forever)."""
    if str((env or {}).get("ACAVE_PI", "")).endswith("_pi.py"):
        yield
        return
    LOCKS.mkdir(exist_ok=True)
    with open(LOCKS / "pixinsight.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say("waiting for PixInsight on this computer (another run has it)")
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


def build_stack(proposal: dict, work_root: Path, calib_dirs: dict) -> Path:
    """<work>/<object>_deep-<date>/data/Autorun/{Light/<object>, Dark, Bias, Flat, FlatDark}: links only.
    calib_dirs: {"Dark": [dirs], "Bias": [...], "Flat": [...], "FlatDark": [...]} (the calibration library)."""
    stack = Path(work_root) / f"{slug(proposal['object'])}_deep-{time.strftime('%Y%m%d')}"
    data = stack / "data" / "Autorun"
    light = data / "Light" / proposal["object"]
    light.mkdir(parents=True, exist_ok=True)
    for p in proposal["lights"]:
        dst = light / Path(p).name
        if not dst.exists():
            os.symlink(p, dst)
    for kind, dirs in (calib_dirs or {}).items():
        (data / kind).mkdir(parents=True, exist_ok=True)
        for d in dirs:
            for f in sorted(Path(d).glob("*.fit*")):
                dst = data / kind / f.name
                if not dst.exists() and not f.name.startswith("._"):
                    os.symlink(f, dst)
    (stack / "proposal.json").write_text(json.dumps(proposal, indent=1))
    return stack


def run_proposal(proposal: dict, env: dict, work_root: Path, calib_dirs: dict, say=print, dry_run: bool = False) -> dict:
    if proposal.get("family") == "dualband" and "lpro" in proposal.get("filters", []):
        raise ValueError("dual-band and broadband filters are never mixed in one picture")   # a design rule, kept in code too
    stack = build_stack(proposal, work_root, calib_dirs)
    ra, dec = proposal.get("ra_deg"), proposal.get("dec_deg")
    if ra is None or dec is None:
        raise ValueError(f"{proposal['object']}: no position for the plate solve")
    name = f"{slug(proposal['object'])}_deep"
    cmd = [sys.executable, str(PIPELINE / "multi_stack.py"), "--stack", str(stack), "--target", proposal["object"],
           "--name", name, "--ra-deg", str(ra), "--dec-deg", str(dec),
           "--preset", proposal.get("preset") or ("nebula" if proposal["family"] == "dualband" else "galaxy"),
           "--filters", ",".join(proposal["filters"]), "--min-group", str(proposal.get("min_frames", 8)),
           "--event", proposal.get("event") or f"Objects/{proposal['object']}"]
    if dry_run:
        return {"stack": str(stack), "cmd": cmd}
    say(f"advisor: {proposal['object']}: multi-session stack of {proposal['hours_total']} h ({stack.name})")
    with pixinsight_lock(say, env):
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=12 * 3600)
    (stack / "advisor_run.log").write_text(r.stdout + "\n--- stderr\n" + r.stderr)
    saved = [l for l in r.stdout.splitlines() if "saved:" in l or "match on the NAS" in l]
    return {"ok": r.returncode == 0 and bool(saved), "rc": r.returncode, "stack": str(stack),
            "tail": [l for l in r.stdout.splitlines() if l.strip()][-4:], "saved": saved}


def retry_save(work: Path, event: str, env: dict, say=print) -> dict:
    """The NAS save of one work folder again, by itself (the picture is already in the Gallery)."""
    work = Path(work)
    prov = sorted(work.glob("pixinsight/process/*.provenance.json"))
    final = None
    if prov:
        try:
            final = work / "pixinsight" / "process" / json.loads(prov[-1].read_text())["final_tif"]
        except (OSError, ValueError, KeyError):
            final = None
    if final is None or not final.exists():
        tifs = sorted(work.glob("pixinsight/process/*.tif"), key=lambda p: p.stat().st_mtime)
        final = tifs[-1] if tifs else None
    if final is None:
        return {"ok": False, "error": f"{work.name}: no finished picture to save"}
    say(f"advisor: {work.name}: NAS save again, on its own")
    r = subprocess.run([sys.executable, str(PIPELINE / "finalize.py"), "--work", str(work), "--final", str(final),
                        "--event", event, "--skip-gallery"], env=env, capture_output=True, text=True, timeout=4 * 3600)
    ok = r.returncode == 0 and "match on the NAS" in r.stdout
    return {"ok": ok, "rc": r.returncode, "tail": [l for l in r.stdout.splitlines() if l.strip()][-3:]}
