"""Running one job: AstroCave's original processing service (process_service.py), its steps
unchanged, made to run on any paired computer: the steps are the copies in pipeline/, and everything that was fixed
on one computer (the rig's address, PixInsight's place, the scripts, the working folder, the Gaia catalogue, the NAS) comes
from this computer's settings and the rig's settings for it.

  galaxy / nebula: fetch the target's frames from the rig (darks and bias to match) -> PixInsight: stack, process,
                   finish (v6 standard or the nebula preset) -> the 16-bit TIF to the Gallery and/or the NAS
  transients:      one survey target's transient frames in a window -> the galaxy finish -> Gallery event
                   "Transient stacks"
  mosaic:          each panel fetched from its own folder -> mosaic.py (panels stacked, plate solved, reprojected,
                   blended, finished) -> the same last step
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from .rig import Rig, RigError

PIPELINE = Path(__file__).resolve().parent / "pipeline"
BUNDLE = Path(__file__).resolve().parents[1]           # the companion folder (acave_api shipped beside us)
RELEASE = Path(__file__).resolve().parents[2]          # the installed AstroCave release (phase2, phase4 beside us)


def say(s: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def local_since(utc: str) -> str:
    """The rig's UTC time as the local YYYYMMDD-HHMMSS the frame names use."""
    if not utc:
        return ""
    return datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone().strftime("%Y%m%d-%H%M%S")


class Stop(Exception):
    """The rig says to stop this job: cancelled from the page, or given back to the queue and claimed again."""


class Reporter:
    """Progress to the rig (the step, a fraction, now and then a line) with the claim's token, and a report every
    5 minutes so a long silent PixInsight step is not taken for a lost computer. When the rig refuses a report,
    ``stopped`` is set and the running step is ended."""

    def __init__(self, rig: Rig, jid: str, token: str) -> None:
        self.rig, self.jid, self.token, self.last, self.stopped, self.proc = rig, jid, token, 0.0, "", None
        self._done = threading.Event()
        threading.Thread(target=self._beat, daemon=True).start()

    def _beat(self) -> None:
        while not self._done.wait(300):
            self("", None, "", force=True)

    def close(self) -> None:
        self._done.set()

    def __call__(self, step: str = "", progress: float | None = None, line: str = "", force: bool = False) -> None:
        now = time.time()
        if not force and not step and now - self.last < 20:
            return
        self.last = now
        try:
            self.rig.api(f"/api/processing/jobs/{self.jid}/progress",
                         {"step": step, "progress": progress, "line": line, "token": self.token})
        except RigError as e:
            if 400 <= e.code < 500:
                self.stopped = e.detail or str(e)
                say(f"the rig says stop: {self.stopped}")
                if self.proc is not None and self.proc.poll() is None:
                    self.proc.kill()
            else:
                say(f"progress not sent: {e}")
        except Exception as e:  # noqa: BLE001 - the work goes on; the rig may be busy
            say(f"progress not sent: {e}")


class Runner:
    def __init__(self, rig: Rig, env: dict, work: Path, gaia: str = "") -> None:
        self.rig, self.env, self.work, self.gaia = rig, env, work, gaia

    def run(self, cmd: list, report: Reporter, step: str, p0: float, p1: float, steps=()) -> list[str]:
        """A step, its output passed on; progress moves from p0 to p1 as known lines appear."""
        report(step, p0, " ".join(map(str, cmd[1:3])), force=True)
        proc = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env=self.env, cwd=str(PIPELINE))
        report.proc = proc
        out = []
        for line in proc.stdout:
            line = line.rstrip(); out.append(line); say("  " + line)
            frac = next((f for key, f in steps if key in line), None)
            m = re.search(r"(\d+)/(\d+) fetched", line)
            if m and frac is None:
                frac = 0.1 + 0.85 * int(m.group(1)) / max(1, int(m.group(2)))
            report("", p0 + (p1 - p0) * frac if frac is not None else None, line)
        rc = proc.wait()
        report.proc = None
        if report.stopped:
            raise Stop(report.stopped)
        if rc != 0:
            raise RuntimeError(f"{Path(cmd[1]).name} failed: {' | '.join(out[-3:])}")
        return out

    @staticmethod
    def result(out: list[str], what: str) -> str:
        saved = next((ln.split("saved:", 1)[1].strip() for ln in out if "saved:" in ln), "")
        if saved:
            return saved
        nas = next((ln.split("full working set:", 1)[1].strip() for ln in out if "full working set:" in ln), "")
        if nas:
            return "NAS: " + nas
        raise RuntimeError(f"the finished {what} reached neither the Gallery nor the NAS")

    def single(self, job: dict, report: Reporter) -> str:
        py = sys.executable
        work = self.work / f"{slug(job['target'])}-{time.strftime('%Y%m%d')}"
        fetch = [py, PIPELINE / "stack_night.py", "--target", job["target"], "--out", work, "--exposure", "0",
                 "--fetch-only", "--source", "auto"]
        if job.get("since_utc"):
            fetch += ["--since", local_since(job["since_utc"])]
        for x in job.get("exclude") or []:
            fetch += ["--exclude", x]
        out = self.run(fetch, report, "fetching frames from the rig", 0.0, 0.15, (("lights (left out", 0.1), ("fetched to", 1.0)))
        n = next((int(m.group(1)) for ln in out for m in [re.match(r"(\d+) lights", ln)] if m), 0)
        if n == 0:
            raise RuntimeError(f"no lights of {job['target']} to process")
        if job.get("ra_hours") is None:
            raise RuntimeError("the job has no position for the plate solve")
        # one folder per object, every stack of it dated: Objects/<target> in the Gallery
        event = f"Objects/{job['target']}"
        out = self.run([py, PIPELINE / "pi_stack.py", "--stack", work, "--target", job["target"],
                        "--name", f"{slug(job['target'])}_{n}x", "--ra-deg", job["ra_hours"] * 15.0,
                        "--dec-deg", job["dec_deg"], "--preset", job["preset"], "--event", event],
                       report, f"PixInsight ({job['preset']} preset)", 0.15, 1.0,
                       (("master bias", 0.05), ("master dark", 0.1), ("lights calibrated", 0.2), ("debayer", 0.3),
                        ("star alignment", 0.4), ("integration", 0.55), ("PixInsight finished", 0.7),
                        ("processing:", 0.8), ("finish", 0.88), ("saved:", 0.93), ("copying", 0.95),
                        ("match on the NAS", 0.99)))
        return self.result(out, "picture")

    def transients(self, job: dict, report: Reporter) -> str:
        """One survey target's transient
        frames (the survey's exposure, 60 s) between since_utc and until_utc, graded and stacked with the galaxy
        finish, to the Gallery event "Transient stacks". Frames at another gain (rows with no gain recorded keep gain
        0) are fetched with their own darks and bias and stacked as groups (multi_stack.py); frames with no matching
        calibration (e.g. another offset) are left out by the grouping and named in the log."""
        py = sys.executable
        params = dict(job.get("params") or {})
        label = str(params.get("label") or time.strftime("%d %b")).strip()
        exp = float(params.get("exposure_s") or 60)
        work = self.work / f"{slug(job['target'])}-transients-{slug(label)}"
        base = [py, PIPELINE / "stack_night.py", "--target", job["target"], "--out", work, "--exposure", f"{exp:g}",
                "--fetch-only", "--source", "auto"]
        if job.get("since_utc"):
            base += ["--since", local_since(job["since_utc"])]
        if job.get("until_utc"):
            base += ["--until", local_since(job["until_utc"])]
        for x in job.get("exclude") or []:
            base += ["--exclude", x]
        self.run(base, report, "fetching the transient frames", 0.0, 0.12, (("lights (left out", 0.1), ("fetched to", 1.0)))
        lights = sorted((work / "data" / "Autorun" / "Light").rglob("*.fit"))
        gains = sorted({m.group(1) for f in lights for m in [re.search(r"_(gain\d+)_", f.name)] if m})
        for g in gains:
            if g != "gain100":
                self.run(base + ["--gain", g], report, f"fetching darks and bias for {g}", 0.12, 0.15,
                         (("fetched to", 1.0),))
        minimum = int(params.get("min_frames") or 10)
        if len(lights) < minimum:
            raise RuntimeError(f"{len(lights)} transient frames of {job['target']} in the window: {minimum} needed")
        if job.get("ra_hours") is None:
            raise RuntimeError("the job has no position for the plate solve")
        tool = "multi_stack.py" if len(gains) > 1 else "pi_stack.py"
        # measured (NGC 1023, the same 20 frames): LocalNormalization of the two gain groups left a ring of dark
        # blotches round a saturated star; without it the glow is clean. A few nights through one filter have little
        # for it to even out, so a transient stack joins its groups without it.
        extra = ["--no-local-normalization"] if len(gains) > 1 else []
        if len(gains) > 1:
            report("", None, f"{len(lights)} frames at {', '.join(gains)}: stacked as groups, each with its own calibration",
                   force=True)
        out = self.run([py, PIPELINE / tool, "--stack", work, "--target", job["target"],
                        "--name", f"{slug(job['target'])}_transients_{slug(label)}_{len(lights)}x",
                        "--ra-deg", job["ra_hours"] * 15.0, "--dec-deg", job["dec_deg"], "--preset", "galaxy",
                        "--event", str(params.get("event") or "Transient stacks")] + extra,
                       report, "PixInsight (transient stack, galaxy finish)", 0.15, 1.0,
                       (("master bias", 0.05), ("master dark", 0.1), ("calibrating", 0.15), ("debayer", 0.3),
                        ("star alignment", 0.4), ("integration", 0.55), ("PixInsight finished", 0.7),
                        ("processing:", 0.8), ("finish", 0.88), ("saved:", 0.93), ("copying", 0.95),
                        ("match on the NAS", 0.99)))
        return self.result(out, "transient stack")

    def mosaic(self, job: dict, report: Reporter) -> str:
        from astropy.io import fits
        py = sys.executable
        work = self.work / f"{slug(job['target'])}-mosaic-{time.strftime('%Y%m%d')}"
        panels, k = [], len(job["panels"])
        dirs = job.get("panel_dirs") or [f"Autorun/Light/{n}" for n in job["panels"]]
        sys.path.insert(0, str(PIPELINE))
        from calib_match import matching, wanted  # noqa: PLC0415 - the pipeline's own
        for i, (name, ldir) in enumerate(zip(job["panels"], dirs)):
            pdir = work / "fetch" / slug(name)
            self.run([py, PIPELINE / "stack_night.py", "--target", name, "--dir", ldir, "--out", pdir, "--exposure", "0",
                      "--fetch-only", "--source", "auto"], report, f"fetching panel {name} ({i + 1}/{k})", 0.3 * i / k, 0.3 * (i + 1) / k)
            lights = sorted(str(p) for p in (pdir / "data" / ldir).glob("*.fit"))
            if not lights:
                raise RuntimeError(f"panel {name}: no frames")
            h = fits.getheader(lights[0])
            want, cal = wanted(Path(lights[0])), work / "calib"
            darks = matching(pdir / "data" / "Autorun", "Dark", want, cal / "darks")
            bias = matching(pdir / "data" / "Autorun", "Bias", want, cal / "bias")
            report("", None, f"panel {name}: {len(lights)} lights, {len(darks)} matching darks, {len(bias)} bias", force=True)
            panels.append({"name": f"panel_{name.rsplit(' ', 1)[-1]}", "lights": lights, "filter": str(h.get("FILTER") or ""),
                           "ra_deg": float(h["RA"]), "dec_deg": float(h["DEC"]),
                           "darks": darks if len(darks) >= 3 and len(bias) >= 3 else [],
                           "bias": bias if len(darks) >= 3 and len(bias) >= 3 else []})
        h = fits.getheader(panels[0]["lights"][0])
        if not h.get("FOCALLEN") or not h.get("XPIXSZ"):
            raise RuntimeError("the frames do not say the focal length or the pixel size: the plate solve needs them")
        mjob = {"work": str(work), "name": slug(job["target"]) + "_mosaic", "panels": panels,
                "focal_mm": float(h["FOCALLEN"]), "pixel_um": float(h["XPIXSZ"]), "gaia_dir": self.gaia}
        jpath = work / "mosaic_job.json"; jpath.write_text(json.dumps(mjob, indent=1))
        obj = re.sub(r"\s+mosaic$", "", job["target"], flags=re.I)   # Objects/<object> (Python 3.10: no \ in f-strings)
        out = self.run([py, PIPELINE / "mosaic.py", "--job", jpath, "--event", f"Objects/{obj}"],
                       report, "PixInsight mosaic", 0.3, 1.0,
                       (("stack_panels.js ...", 0.05), ("prep_panels.js ...", 0.45), ("reproject.js ...", 0.55),
                        ("blending", 0.62), ("process.js ...", 0.7), ("finish_mosaic", 0.8), ("saved:", 0.9),
                        ("match on the NAS", 0.99)))
        return self.result(out, "mosaic")

    def do(self, job: dict) -> None:
        say(f"job {job['id']}: {job['target']} ({job['preset']})")
        report = Reporter(self.rig, job["id"], job.get("token", ""))
        try:
            if job["preset"] == "edit":   # in this computer's registered editor
                from . import editjob  # noqa: PLC0415
                result = editjob.run(job, self.rig, lambda step, p=None: report(step, p), lambda: report.stopped,
                                     self.env.get("ACAVE_EDITOR", ""))
            elif job["preset"] == "touchup":   # a Gallery touch-up with the AI tools
                from . import touchjob  # noqa: PLC0415
                result = touchjob.run(job, self.rig, self.work, lambda step, p=None: report(step, p),
                                      self.env.get("ACAVE_PI", ""))
            elif job["preset"] in ("sun", "halpha", "moon"):   # the rig's own stacks (rigstack.py)
                from . import rigstack  # noqa: PLC0415
                result = rigstack.run(job, self.rig, self.work, lambda step, p=None: report(step, p))
            else:
                result = {"mosaic": self.mosaic, "transients": self.transients}.get(job["preset"], self.single)(job, report)
            self.rig.api(f"/api/processing/jobs/{job['id']}/finish", {"result": result, "token": job.get("token", "")})
            say(f"done: {result}")
        except Stop as e:
            say(f"stopped: {e}")
        except Exception as e:  # noqa: BLE001 - reported to the page
            say(f"failed: {e}")
            try:
                self.rig.api(f"/api/processing/jobs/{job['id']}/finish", {"error": str(e), "token": job.get("token", "")})
            except Exception:  # noqa: BLE001
                pass
        finally:
            report.close()


def step_env(base: dict, rig_url: str, key: str, pi: str, scripts: Path, work: Path, gaia: str, nas: str,
             settings: dict, nas_work: str = "") -> dict:
    """What every pipeline step is told (pipeline/_env.py)."""
    env = dict(base)
    # the steps run mount and rsync: a login item's PATH lacks /sbin and /usr/sbin
    path = env.get("PATH", "/usr/bin:/bin")
    env["PATH"] = os.pathsep.join([path] + [p for p in ("/usr/sbin", "/sbin") if p not in path.split(os.pathsep)])
    env.update({"ACAVE_URL": rig_url, "ACAVE_TOKEN": key, "ACAVE_PI": pi, "ACAVE_PI_SCRIPTS": str(scripts),
                "ACAVE_WORK": str(work), "ACAVE_GAIA": gaia or "", "ACAVE_NAS_DIR": nas or "", "ACAVE_NAS_WORK": nas_work or "",
                "ACAVE_DESTINATION": settings.get("destination", "gallery"),
                "ACAVE_KEEP_WORK": "1" if settings.get("keep_work") else "",
                "ACAVE_PHASE4": str(RELEASE / "phase4"), "ACAVE_PHASE2": str(RELEASE / "phase2"),
                # the third-party AI sharpen, denoise and star tools here or not (the v6 finish needs them)
                "ACAVE_RC_ASTRO": "1" if settings.get("rc_astro") else "0"})
    # an installed companion carries the rig's acave_api beside acave_processing (BUNDLE); a checkout
    # finds it in the repository's phase4. Without BUNDLE every fetch failed at "from acave_api import fits".
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PIPELINE), str(BUNDLE), str(RELEASE / "phase4"), str(RELEASE / "phase2"),
                                                    base.get("PYTHONPATH", "")) if p)
    return env
