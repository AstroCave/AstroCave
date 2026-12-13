"""Finding PixInsight on this computer, its version, and whether it runs a script unattended.

The last is the real test: PixInsight that has not been activated on a computer opens its
licence window and waits, unseen; a script never runs. So the companion runs a tiny probe script and waits for its
status file: no file in time means PixInsight needs a person at the screen once (activation, a first-start question).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CANDIDATES = {
    "darwin": ["/Applications/PixInsight/PixInsight.app/Contents/MacOS/PixInsight"],
    "linux": ["/opt/PixInsight/bin/PixInsight", "/opt/PixInsight/bin/PixInsight.sh", "/usr/local/PixInsight/bin/PixInsight"],
}
UNATTENDED = ["-n", "--automation-mode", "--no-startup-check-updates", "--no-splash", "--no-startup-gui-messages"]


def find(override: str = "") -> str:
    """The PixInsight program ("" when there is none)."""
    for p in ([override] if override else []) + CANDIDATES.get("darwin" if sys.platform == "darwin" else "linux", []):
        if p and os.access(p, os.X_OK):
            return p
    return shutil.which("PixInsight") or ""


def root(program: str) -> Path:
    """PixInsight's own folder (the one holding src/scripts): its scripts are included from there."""
    p = Path(program).resolve()
    for up in [p.parent] + list(p.parents):
        if (up / "src" / "scripts").is_dir():
            return up
    return p.parent.parent


def version(program: str) -> str:
    """"1.8.9-2", "1.9.6" ... from its --help banner ("" when it does not say)."""
    try:
        out = subprocess.run([program, "--help"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    m = re.search(r"PixInsight Core (\d+\.\d+\.\d+(?:-\d+)?)", out)
    return m.group(1) if m else ""


PROBE = """// AstroCave Processing probe: PixInsight ran a script unattended (and which AI tools it has). Writes a
// status file and quits.
function has(n) { try { return typeof eval(n) === "function"; } catch (e) { return false; } }
File.writeTextFile(%s, JSON.stringify({step: "done", version: CoreApplication.versionMajor + "." +
   CoreApplication.versionMinor + "." + CoreApplication.versionRelease + "-" + CoreApplication.versionRevision,
   rc_astro: has("BlurXTerminator") && has("NoiseXTerminator") && has("StarXTerminator")}));
"""
LAST: dict = {}   # what the last good probe found (rc_astro: the three AI sharpen, denoise and star tools are all there)


def run(program: str, script: Path, timeout: float, log=None) -> int:
    """PixInsight running one script unattended, then quitting (killed after ``timeout``: never left hanging)."""
    p = subprocess.Popen([program] + UNATTENDED + [f"-r={script}", "--force-exit"], stdout=log or subprocess.DEVNULL,
                         stderr=subprocess.STDOUT)
    try:
        return p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(10)
        raise


def probe(program: str, timeout: float = 240) -> tuple[bool, str]:
    """(True, "1.8.9-2") when PixInsight ran a script unattended; else (False, why)."""
    with tempfile.TemporaryDirectory(prefix="acave-probe-") as d:
        status, script = Path(d) / "status.json", Path(d) / "probe.js"
        script.write_text(PROBE % json.dumps(str(status)))
        t0 = time.time()
        try:
            run(program, script, timeout)
        except subprocess.TimeoutExpired:
            return False, (f"PixInsight did not run a script within {timeout:.0f} s: it is probably waiting at a window "
                           "nobody can see (activation, or a first-start question). Open PixInsight once at this "
                           "computer's screen, answer it, quit, and check again.")
        except OSError as e:
            return False, f"PixInsight would not start: {e}"
        try:
            st = json.loads(status.read_text())
        except (OSError, ValueError):
            return False, "PixInsight started and quit without running the script (see its log)"
        LAST.clear(); LAST.update(st)
        rc = "with" if st.get("rc_astro") else "without"
        return st.get("step") == "done", f"{st.get('version', '')} ({time.time() - t0:.0f} s), {rc} the AI sharpen, denoise and star tools"
