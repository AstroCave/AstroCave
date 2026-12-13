"""The companion at work: it reports to the rig every minute (what it has, what it is doing) and gets
its settings back; when it is free and set to take jobs, it asks for the next one of the kinds it takes and runs it.
It never takes a job while PixInsight cannot run a script unattended: it says so on the rig's page instead."""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from . import VERSION, config, nas, pixinsight
from .jobs import Runner, say, step_env
from .rig import Rig, RigError

TEMPLATES = Path(__file__).resolve().parent / "pipeline" / "pi"
HEARTBEAT_S = 60
IDLE_S = 60
STACK_IDLE_S = 15   # a computer that runs the rig's stacks asks this often
ADVISOR_S = 600     # the processing advisor looks and reports every ten minutes


def render_scripts(dest: Path, pi_root: Path, version: str = "") -> Path:
    """AstroCave's PixInsight scripts for this computer: PixInsight's own folder and the scripts folder filled in.
    PixInsight 1.8.x: the scripts in pi-1.8/ replace those that need 1.9 (the mosaic reprojection),
    and the 1.8 mosaic engine is built from this computer's own MosaicByCoordinates script (never shipped)."""
    sets = [TEMPLATES] + ([TEMPLATES.parent / "pi-1.8"] if version.startswith("1.8") else [])
    for base in sets:
        for src in base.rglob("*"):
            if src.is_file():
                out = dest / src.relative_to(base)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(src.read_text().replace("@PI_ROOT@", str(pi_root)).replace("@SCRIPTS@", str(dest)))
    if version.startswith("1.8"):
        mbc = pi_root / "src" / "scripts" / "AdP" / "MosaicByCoordinates.js"
        if mbc.is_file():
            (dest / "mosaic" / "mbc_engine_18.js").write_text(engine_18(mbc.read_text(), mbc.parent))
    return dest


def engine_18(text: str, adp: Path) -> str:
    """PixInsight 1.8's MosaicByCoordinates script as an engine to include: its closing main() call left out, and its
    own includes (relative to its folder) pointed at that folder."""
    import re
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip() == "main();":
        lines.pop()
    out = "\n".join(lines) + "\n"
    return re.sub(r'#include "([^"/][^"]*)"', lambda m: f'#include "{adp / m.group(1)}"', out)


def pi_wrapper(cfgdir: Path, program: str) -> str:
    """On Linux with no screen, PixInsight is run inside a virtual one (xvfb-run); elsewhere, as it is."""
    if sys.platform == "darwin" or os.environ.get("DISPLAY") or not shutil.which("xvfb-run"):
        return program
    w = cfgdir / "pixinsight-headless"
    w.write_text(f'#!/bin/sh\nexec xvfb-run -a -s "-screen 0 1920x1080x24" "{program}" "$@"\n')
    w.chmod(0o755)
    return str(w)


class Service:
    def __init__(self, cfg: config.Config) -> None:
        self.cfg = cfg
        self.rig = Rig(cfg.get("rig_url"), cfg.get("key"))
        self.settings = {"enabled": True, "presets": ["galaxy", "nebula", "mosaic", "transients"], "destination": "gallery", "keep_work": False}
        self.state, self.note, self.job = "idle", "", ""
        self.pi, self.pi_version, self.pi_ok, self.rc_astro = "", "", False, False
        self._stop = threading.Event()
        self.sign_url = ""   # this computer's always-on Sign for release page (reported to the rig)
        # the rig's own Sun / H-alpha / Moon stacks (rigstack.py): which this computer can run
        from . import rigstack  # noqa: PLC0415
        self.can, self.has_cv2, why = rigstack.capabilities()
        from . import editjob  # noqa: PLC0415 - Gallery pictures in this computer's editor
        if editjob.can_open():
            self.can.append("edit")
        if why:
            say(why)

    def facts(self) -> dict:
        return {"can": self.can, "has_cv2": self.has_cv2, "platform": config.platform_name(),
                "pixinsight": (self.pi_version + ("" if self.rc_astro else " (no AI tools)")) if self.pi else "",
                "threads": os.cpu_count() or 0, "memory_gb": config.memory_gb(), "companion": VERSION,
                "state": self.state, "note": self.note, "job": self.job, "sign_url": self.sign_url}

    def start_sign_page(self) -> None:
        """The Sign for release page runs with the service, on this computer only (127.0.0.1, the same address and key each
        start), and its address goes to the rig, which shows "Sign it now" in the Gallery when a picture is ready."""
        try:
            from http.server import ThreadingHTTPServer  # noqa: PLC0415
            from . import signing  # noqa: PLC0415
            from .sign_page import SignApp, make_handler  # noqa: PLC0415
            # the same address and key every start (a reloaded page must still work after a restart),
            # kept beside this service's settings (this computer only, owner-readable), so an open tab keeps working
            keep = Path(self.cfg.path).with_name("sign-page.json")
            try:
                was = json.loads(keep.read_text())
            except (OSError, ValueError):
                was = {}
            token = str(was.get("token") or "") or None
            signer = signing.Signer(signing.SignSettings.from_config(self.cfg))
            app = SignApp(signer, signer.s, token=token)
            port_ref = [0]
            try:
                srv = ThreadingHTTPServer(("127.0.0.1", int(was.get("port") or 0)), make_handler(app, port_ref))
            except OSError:                       # that port is taken now: a new one (the rig is told the new address)
                srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, port_ref))
            port_ref[0] = srv.server_address[1]
            if was.get("port") != port_ref[0] or was.get("token") != app.token:
                keep.write_text(json.dumps({"port": port_ref[0], "token": app.token}))
                os.chmod(keep, 0o600)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.sign_url = f"http://127.0.0.1:{port_ref[0]}/?t={app.token}"
            say(f"Sign for release page: running on this computer (port {port_ref[0]})")
        except Exception as e:  # noqa: BLE001 - processing goes on without it
            say(f"Sign for release page not started: {e}")

    def heartbeat(self) -> None:
        try:
            r = self.rig.api("/api/processing/heartbeat", self.facts(), timeout=30)
            self.settings.update(r.get("settings") or {})
        except RigError as e:
            if e.code in (401, 403):
                say("the rig no longer knows this computer (removed on its page?): pair it again with acave-processing setup")
                self._stop.set()
            else:
                say(f"heartbeat: {e}")
        except Exception as e:  # noqa: BLE001 - the rig may be off: keep trying
            say(f"heartbeat: the rig does not answer ({e})")

    def _beats(self) -> None:
        while not self._stop.wait(HEARTBEAT_S):
            self.heartbeat()

    def check_pixinsight(self) -> None:
        self.pi = pixinsight.find(self.cfg.get("pixinsight") or "")
        if not self.pi:
            self.pi_ok, self.state, self.note = False, "problem", "PixInsight not found on this computer"
            return
        self.pi_version = pixinsight.version(self.pi)
        ok, why = pixinsight.probe(pi_wrapper(config.config_dir(), self.pi))
        self.pi_ok = ok
        self.rc_astro = bool(pixinsight.LAST.get("rc_astro"))
        self.state, self.note = ("idle", "") if ok else ("problem", why)
        # Gallery touch-ups with the AI tools need PixInsight running unattended + the third-party AI tools
        from . import touchjob  # noqa: PLC0415
        self.can = [k for k in self.can if k != "touchup"]
        if ok and self.rc_astro and touchjob.available():
            self.can.append("touchup")
        say(f"PixInsight {self.pi_version}: {'runs scripts unattended' if ok else why}"
            + (f" ({'with' if self.rc_astro else 'without'} the AI sharpen, denoise and star tools)" if ok else ""))

    def prepare_and_run(self, job: dict) -> None:
        # two companions on one computer can reload together; their PixInsight checks overlap and one may see no
        # AI tools, so a galaxy gets the plain finish instead of v8. Without the AI tools, look again before a stack.
        if job.get("preset") in ("galaxy", "nebula", "mosaic") and self.pi and not self.rc_astro:
            self.check_pixinsight()
        if job.get("preset") == "edit":   # waits for the user's save: never holds up the queue
            env = dict(os.environ, ACAVE_EDITOR=str(self.cfg.get("editor") or ""))
            threading.Thread(target=Runner(self.rig, env, self.cfg.work, "").do, args=(job,), daemon=True,
                             name=f"edit-{job['id']}").start()
            return
        if job.get("preset") == "touchup":   # PixInsight, no NAS
            work = self.cfg.work
            work.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, ACAVE_PI=pi_wrapper(config.config_dir(), self.pi))
            Runner(self.rig, env, work, "").do(job)
            return
        if job.get("preset") in ("sun", "halpha", "moon"):   # the rig's own stacks: no PixInsight, no NAS
            work = self.cfg.work
            work.mkdir(parents=True, exist_ok=True)
            Runner(self.rig, dict(os.environ), work, "").do(job)
            return
        env, work, _ = self.pipeline_env()
        Runner(self.rig, env, work, self.cfg.get("gaia_dir") or "").do(job)

    def pipeline_env(self, scripts_name: str = "pi-scripts") -> tuple:
        """The pipeline's environment, its working folder and the NAS working folder (or None)."""
        scripts = render_scripts(config.config_dir() / scripts_name, pixinsight.root(self.pi), self.pi_version)
        work = self.cfg.work
        work.mkdir(parents=True, exist_ok=True)
        try:   # the NAS this computer has mounted (frames of older nights; working files if set to NAS)
            remote = self.rig.api("/api/remote", timeout=30).get("settings") or {}
        except Exception:  # noqa: BLE001 - no NAS route: the rig only
            remote = {}
        root = nas.share_root(remote, self.cfg.get("nas_dir") or "")
        say(f"NAS: {root or 'not mounted here (frames from the rig only)'}")
        nas_work = nas.work_dest(root, self.cfg.get("nas_work") or "")
        env = step_env(os.environ, self.cfg.get("rig_url"), self.cfg.get("key"), pi_wrapper(config.config_dir(), self.pi),
                       scripts, work, self.cfg.get("gaia_dir") or "", str(root or ""), {**self.settings, "rc_astro": self.rc_astro},
                       nas_work)
        return env, work, nas_work

    def advisor_tick(self) -> dict | None:
        """The processing advisor: look at the work and the NAS, send the report to the rig, and run
        at most one request the user approved there. Off unless "advisor": {"enabled": true} is in this computer's
        config. Never deletes anything; a proposal runs only with the user's yes (the rig refuses anything else)."""
        acfg = self.cfg.get("advisor") or {}
        if not acfg.get("enabled"):
            return None
        from .advisor import report as adv_report, runner as adv_runner  # noqa: PLC0415
        try:
            env, work, nas_work = self.pipeline_env("pi-scripts-advisor")
        except Exception as e:  # noqa: BLE001
            say(f"advisor: no pipeline environment ({e})")
            return None
        state = config.config_dir() / "advisor-state.json"
        full = adv_report.build({**acfg, "nas_work": nas_work, "work_root": acfg.get("work_root") or work},
                                state, check_pictures=acfg.get("check_pictures", True))
        (config.config_dir() / "advisor-report.json").write_text(json.dumps(full))   # with the file lists
        try:
            waiting = self.rig.api("/api/advisor/report", full, timeout=60).get("waiting") or []
        except Exception as e:  # noqa: BLE001 - an older rig without the advisor, or no answer
            say(f"advisor: the rig did not take the report ({e})")
            return full
        for req in waiting[:1]:   # one at a time
            try:
                self.rig.api(f"/api/advisor/requests/{req['id']}/take", {}, timeout=30)
            except Exception as e:  # noqa: BLE001
                say(f"advisor: could not take {req['id']}: {e}")
                break
            try:
                if req["kind"] == "run_proposal":
                    prop = next(p for p in full["proposals"] if p["id"] == req["ref"])
                    res = adv_runner.run_proposal(prop, env, Path(work), acfg.get("calib_dirs") or {}, say=say)
                else:
                    res = adv_runner.retry_save(Path(acfg.get("work_root") or work) / req["ref"],
                                                f"Objects/{req['ref'].rsplit('-', 1)[0].replace('_', ' ')}", env, say=say)
            except StopIteration:
                res = {"ok": False, "error": "the proposal is no longer in this computer's report (look again)"}
            except Exception as e:  # noqa: BLE001
                res = {"ok": False, "error": str(e)[:300]}
            try:
                self.rig.api(f"/api/advisor/requests/{req['id']}/done", {"ok": bool(res.get("ok")), "result": res},
                             timeout=30)
            except Exception as e:  # noqa: BLE001
                say(f"advisor: could not report {req['id']}: {e}")
        return full

    def _advisor_loop(self) -> None:
        while not self._stop.wait(ADVISOR_S):
            try:
                self.advisor_tick()
            except Exception as e:  # noqa: BLE001 - the advisor never stops the service
                say(f"advisor: {e}")

    def _sign_poll(self) -> None:
        """A picture the user approved on the Gallery ("Approve & sign for release") is staged on this
        computer's Sign for release page, prefilled from its provenance. Only where the signing engine is set up, at
        most once a minute; nothing is signed here (the user confirms on the page)."""
        if not self.cfg.get("sign_engine") or time.time() - getattr(self, "_sign_asked", 0) < 60:
            return
        self._sign_asked = time.time()
        try:
            req = self.rig.api("/api/sign/claim", {"worker": "mac"}, timeout=30).get("request")
        except Exception:  # noqa: BLE001 - an older rig without Sign for release, or no answer: ask again later
            return
        if not req:
            return
        from . import signstage  # noqa: PLC0415
        try:
            e = signstage.stage(self.rig, req, str(config.config_dir()))
            say(f"Sign for release: {req['path']} is ready on the Sign for release page "
                f"({'prefilled' if e.get('date_obs') else 'position and date to be typed'})")
        except Exception as exc:  # noqa: BLE001
            say(f"Sign for release: could not stage {req.get('path')}: {exc}")
            try:
                self.rig.api(f"/api/sign/requests/{req['id']}/finish",
                             {"ok": False, "message": f"the processing computer could not fetch it: {exc}"})
            except Exception:  # noqa: BLE001
                pass

    def run(self) -> None:
        say(f"AstroCave Processing {VERSION} for {self.cfg.get('rig_url')}")
        self.check_pixinsight()
        self.start_sign_page()
        self.heartbeat()
        threading.Thread(target=self._beats, daemon=True).start()
        threading.Thread(target=self._advisor_loop, daemon=True).start()
        last_probe = time.time()
        while not self._stop.is_set():
            if not self.pi_ok and not self.can:          # the rig's stacks need no PixInsight
                if time.time() - last_probe > 1800:      # look again every half hour (someone may have activated it)
                    self.check_pixinsight(); self.heartbeat(); last_probe = time.time()
                self._stop.wait(IDLE_S)
                continue
            idle = STACK_IDLE_S if self.can else IDLE_S   # a stack waits for no one: ask more often
            if not self.settings.get("enabled", True) or not self.settings.get("presets"):
                self._stop.wait(idle)
                continue
            try:
                ask = {"can": self.can}
                if not self.pi_ok:
                    ask["only"] = list(self.can)   # no PixInsight here: the rig's stacks only, never a deep-sky job
                job = self.rig.api("/api/processing/claim", ask, timeout=60).get("job")
            except Exception as e:  # noqa: BLE001
                say(f"the rig does not answer: {e}")
                job = None
            if not job:
                self._sign_poll()
                self._stop.wait(idle)
                continue
            self.settings.update(job.get("settings") or {})
            self.state, self.job, self.note = "working", job["id"], f"processing {job['target']} ({job['preset']})"
            self.heartbeat()
            try:
                self.prepare_and_run(job)
            except Exception as e:  # noqa: BLE001 - a crash here would leave the job "claimed" for hours
                say(f"job {job['id']} could not start: {e}")
                try:
                    self.rig.api(f"/api/processing/jobs/{job['id']}/finish",
                                 {"error": f"the processing computer could not start it: {e}", "token": job.get("token", "")})
                except Exception:  # noqa: BLE001
                    pass
            self.state, self.job, self.note = "idle", "", ""
            self.heartbeat()
