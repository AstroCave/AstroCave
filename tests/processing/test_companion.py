"""AstroCave Processing: the companion against a real rig server over HTTP: pairing with the code, the
heartbeat and its settings, taking only the kinds of job it is set to, and its PixInsight scripts filled in."""
from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2] / "processing"), str(HERE.parents[1] / "phase4")]
import _path  # noqa: E402,F401 - phase4's test helpers

try:
    import uvicorn
except ImportError:  # the Pi runs uvicorn from Debian; off-device it is optional
    uvicorn = None


@unittest.skipIf(uvicorn is None, "uvicorn not installed")
class CompanionTests(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.server.token = "s3cret"
        app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        threading.Thread(target=self.server.run, daemon=True).start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.05)
        self.url = f"http://127.0.0.1:{self.port}"
        self.home = tempfile.mkdtemp()
        os.environ["ACAVE_PROCESSING_HOME"] = self.home

    def tearDown(self):
        self.server.should_exit = True
        time.sleep(0.3)
        self.f.close()
        os.environ.pop("ACAVE_PROCESSING_HOME", None)

    def test_pair_heartbeat_and_take_only_its_kinds(self):
        from acave_processing import config
        from acave_processing.rig import Rig, RigError
        from acave_processing.service import Service
        rig = Rig(self.url, "s3cret")                                         # the page, with the rig's password
        code = rig.api("/api/processing/computers/pairing", {})["code"]
        with self.assertRaises(RigError):
            Rig(self.url).api("/api/processing/pair", {"code": "999999" if code != "999999" else "111111"})
        r = Rig(self.url).api("/api/processing/pair", {"code": code, "name": "Test box", "pixinsight": "1.8.9-2"})
        cfg = config.Config()
        cfg.set(rig_url=self.url, key=r["key"], computer_id=r["id"], name=r["name"])
        self.assertEqual(oct(cfg.path.stat().st_mode & 0o777), "0o600")      # the key: this user only
        svc = Service(cfg)
        svc.pi_version, svc.pi = "1.8.9-2", "/x/PixInsight"
        svc.heartbeat()
        listed = rig.api("/api/processing/computers")["computers"][0]
        self.assertEqual((listed["name"], listed["pixinsight"], listed["online"], listed["companion"]),
                         ("Test box", "1.8.9-2 (no AI tools)", True, __import__("acave_processing").VERSION))
        rig.api(f"/api/processing/computers/{r['id']}", {"presets": ["mosaic"], "destination": "both"})
        svc.heartbeat()
        self.assertEqual((svc.settings["presets"], svc.settings["destination"]), (["mosaic"], "both"))
        rig.api("/api/processing/jobs", {"target": "M 33", "preset": "galaxy"})
        key = Rig(self.url, r["key"])
        self.assertIsNone(key.api("/api/processing/claim", {})["job"])       # galaxies: not its kind
        with self.assertRaises(RigError) as cm:
            key.api("/api/mount/park", {})                                    # nothing outside processing
        self.assertEqual(cm.exception.code, 403)

    def test_scripts_are_filled_in_for_this_computer(self):
        from acave_processing.service import render_scripts
        out = render_scripts(Path(self.home) / "pi-scripts", Path("/opt/PixInsight"))
        texts = {p.name: p.read_text() for p in out.rglob("*") if p.is_file()}
        self.assertIn("stack.js", texts)
        for name, t in texts.items():
            self.assertNotIn("@PI_ROOT@", t, name)
            self.assertNotIn("@SCRIPTS@", t, name)
            self.assertNotIn("ACave-dev", t, name)
            self.assertNotIn("/Applications/PixInsight", t, name)
        self.assertIn('#include "/opt/PixInsight/src/scripts/AdP/ImageSolver.js"', texts["process.js"])
        self.assertIn(str(out / "job.json"), texts["stack.js"])

    def test_the_nas_this_computer_has_mounted(self):
        """The rig clears its frames after 14 days; older nights are read from the NAS. Found from the
        rig's NAS settings among this computer's mounts (macOS SMB, Linux cifs); AFP is never used."""
        from unittest import mock
        from acave_processing import nas
        root = Path(tempfile.mkdtemp()); (root / "Autorun").mkdir()
        afp = Path(tempfile.mkdtemp()); (afp / "Autorun").mkdir()
        mac = f"//user@192.168.1.10/Astronomy on {root} (smbfs, nodev, nosuid, mounted by user)"
        linux = f"//192.168.1.10/Astronomy on {root} type cifs (rw,relatime)"
        bad = f"afp_x@192.168.1.10/Astronomy on {afp} (afpfs, nodev)"
        remote = {"enabled": True, "host": "192.168.1.10", "path": "/Astronomy"}
        for line in (mac, linux):
            with mock.patch("subprocess.run") as run:
                run.return_value.stdout = line + "\n/dev/disk1 on / (apfs, local)\n"
                self.assertEqual(nas.share_root(remote), root, line)
        with mock.patch("subprocess.run") as run:
            run.return_value.stdout = bad + "\n"
            self.assertIsNone(nas.share_root(remote))                         # AFP: never
        self.assertEqual(nas.share_root({}, str(root)), root)                 # set in the settings
        self.assertIsNone(nas.share_root({"enabled": False}))
        self.assertEqual(nas.work_dest(root), str(root / "AstroCave Processing"))
        (root / "AstroFits" / "AstroCave").mkdir(parents=True)
        self.assertEqual(nas.work_dest(root), str(root / "AstroFits" / "AstroCave"))

    def test_an_address_is_an_address(self):
        """Setup once took a "1" (meant as a menu choice) for the rig's address."""
        from acave_processing.__main__ import rig_url
        self.assertEqual(rig_url("192.168.1.50"), "http://192.168.1.50:8080")
        self.assertEqual(rig_url("astrocave.local"), "http://astrocave.local:8080")
        self.assertEqual(rig_url("rig:9090"), "http://rig:9090")
        for bad in ("1", "12", "", "a b"):
            with self.assertRaises(ValueError):
                rig_url(bad)

    def test_pixinsight_18_gets_its_own_mosaic_step(self):
        """1.8 has no MosaicByCoordinates engine file; the engine is built from the computer's own
        script (its dialog call left out, its includes made absolute) and a 1.8 reproject step uses it. The 1.9
        scripts are left as they are."""
        from acave_processing.service import engine_18, render_scripts
        adp = Path(tempfile.mkdtemp()) / "src" / "scripts" / "AdP"; adp.mkdir(parents=True)
        (adp / "MosaicByCoordinates.js").write_text('#include <pjsr/DataType.jsh>\n#include "WarpImage.js"\n'
                                                    'function MosaicByCoordinatesEngine() {}\nfunction main() {}\n\nmain();\n\n')
        e = engine_18((adp / "MosaicByCoordinates.js").read_text(), adp)
        self.assertFalse(e.rstrip().endswith("main();"))
        self.assertIn(f'#include "{adp}/WarpImage.js"', e)
        self.assertIn("#include <pjsr/DataType.jsh>", e)                      # PixInsight's own includes kept
        root = adp.parents[2]
        d18 = render_scripts(Path(self.home) / "s18", root, "1.8.9-2")
        self.assertIn("mbc_engine_18.js", (d18 / "mosaic" / "reproject.js").read_text())
        self.assertTrue((d18 / "mosaic" / "mbc_engine_18.js").is_file())
        d19 = render_scripts(Path(self.home) / "s19", root, "1.9.6")
        self.assertIn("MosaicByCoordinatesEngine.js", (d19 / "mosaic" / "reproject.js").read_text())
        self.assertFalse((d19 / "mosaic" / "mbc_engine_18.js").exists())

    def test_a_job_that_cannot_start_is_reported_not_left_claimed(self):
        """The companion once stopped while preparing a job (no /sbin in a login item's PATH) and the job
        stayed "claimed" for three hours. Now the job is finished with the reason, and the companion carries on."""
        from acave_processing import config
        from acave_processing.rig import Rig
        from acave_processing.service import Service
        rig = Rig(self.url, "s3cret")
        code = rig.api("/api/processing/computers/pairing", {})["code"]
        r = Rig(self.url).api("/api/processing/pair", {"code": code, "name": "Box"})
        cfg = config.Config(); cfg.set(rig_url=self.url, key=r["key"], computer_id=r["id"])
        jid = rig.api("/api/processing/jobs", {"target": "M 33", "preset": "galaxy"})["id"]
        svc = Service(cfg)
        svc.pi_ok, svc.pi, svc.pi_version = True, "/x/PixInsight", "1.9.6"

        def boom(job):
            svc._stop.set()                                                    # one round of the loop
            raise FileNotFoundError("No such file or directory: 'mount'")
        svc.prepare_and_run = boom
        svc.check_pixinsight = lambda: None
        svc.run()
        job = next(j for j in rig.api("/api/processing")["jobs"] if j["id"] == jid)
        self.assertEqual(job["state"], "failed")
        self.assertIn("could not start it", job["error"])
        self.assertEqual(svc.state, "idle")

    def test_the_steps_can_find_mount_and_rsync(self):
        from acave_processing.jobs import step_env
        env = step_env({"PATH": "/usr/bin:/bin"}, "u", "k", "pi", Path("/s"), Path("/w"), "", "", {})
        self.assertIn("/sbin", env["PATH"].split(":"))
        self.assertIn("/usr/sbin", env["PATH"].split(":"))

    def test_an_installed_companion_finds_the_rig_code_it_carries(self):
        """Jobs once failed at "from acave_api import fits": an installed companion
        carries acave_api beside acave_processing, but the steps were only told about the repository's phase4. Packed
        as the rig serves it, unpacked, and a step run from elsewhere imports fits from the bundle."""
        import io
        import subprocess
        import tarfile
        from acave_api.app import pack_companion
        dest = Path(tempfile.mkdtemp())
        tarfile.open(fileobj=io.BytesIO(pack_companion(HERE.parents[2] / "processing", "9.9.9"))).extractall(dest)
        bundle = dest / "astrocave-processing-9.9.9"
        probe = ("import sys; sys.path.insert(0, sys.argv[1]); from acave_processing.jobs import step_env; "
                 "from pathlib import Path; import json; "
                 "print(json.dumps(step_env({}, 'u', 'k', 'p', Path('/s'), Path('/w'), '', '', {})['PYTHONPATH']))")
        pp = subprocess.run([sys.executable, "-I", "-c", probe, str(bundle)], capture_output=True, text=True, check=True)
        import json
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": json.loads(pp.stdout)}
        r = subprocess.run([sys.executable, "-c", "import acave_api.fits as f; print(f.__file__)"], env=env, cwd="/",
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        # fits.py reads through squeeze, which was once missing from the bundle: importing fits passed, the
        # first header read failed every galaxy job. Every bundled module imported, and a frame really read.
        from acave_api.app import STACK_MODULES
        mods = ", ".join("acave_api." + m[:-3] for m in STACK_MODULES)
        code = (f"import {mods}; import numpy as np, tempfile, pathlib; from acave_api import fits; "
                "p = pathlib.Path(tempfile.mkdtemp()) / 'x.fit'; fits.write_image(p, np.zeros((4, 6), np.uint16), "
                "{'EXPTIME': (60.0, '')}); h = fits.header(p); fits.read_image(p); print(h['NAXIS1'])")
        r2 = subprocess.run([sys.executable, "-c", code], env=env, cwd="/", capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertEqual(r2.stdout.strip(), "6")
        self.assertTrue(r.stdout.strip().startswith(str(bundle.resolve())) or r.stdout.strip().startswith(str(bundle)),
                        r.stdout)

    def test_without_rc_astro_and_on_pixinsight_18(self):
        """PixInsight 1.8.9 without the third-party deconvolution, noise and star tools: 1.8 has no GradientCorrection
        (its scripts use AutomaticBackgroundExtractor), and the v6 finish needs those tools: without them, its copy
        with PixInsight's own tools. The 1.9 scripts and the v6 finish are unchanged."""
        from acave_processing.jobs import step_env
        from acave_processing.service import render_scripts
        root = Path(tempfile.mkdtemp())
        d18 = render_scripts(Path(self.home) / "r18", root, "1.8.9-2")
        d19 = render_scripts(Path(self.home) / "r19", root, "1.9.6")
        for f in ("process.js", "mosaic/prep_panels.js"):
            self.assertNotIn("new GradientCorrection", (d18 / f).read_text(), f)
            self.assertIn("new AutomaticBackgroundExtractor", (d18 / f).read_text(), f)
            self.assertIn("new GradientCorrection", (d19 / f).read_text(), f)
        norc = (d19 / "finish_standard_norc.js").read_text()
        for tool in ("BlurXTerminator", "NoiseXTerminator", "StarXTerminator"):
            self.assertNotIn("new " + tool, norc)
            self.assertIn("new " + tool, (d19 / "finish_standard.js").read_text())
        self.assertIn('"_standard.tif"', norc)                                  # the same final file: the rest unchanged
        src = (HERE.parents[2] / "processing/acave_processing/pipeline/pi_stack.py").read_text()
        self.assertIn('"finish_standard_norc.js"', src)
        self.assertEqual(step_env({}, "u", "k", "p", Path("/s"), Path("/w"), "", "", {"rc_astro": False})["ACAVE_RC_ASTRO"], "0")
        self.assertEqual(step_env({}, "u", "k", "p", Path("/s"), Path("/w"), "", "", {"rc_astro": True})["ACAVE_RC_ASTRO"], "1")

    def test_nebula_and_mosaic_without_rc_astro(self):
        """The nebula preset and the mosaic need a finish without the third-party tools (a nebula once got the galaxy finish,
        which crushes its sky; a mosaic failed at the end). Their copies with PixInsight's own tools, the originals
        unchanged, the same final files."""
        from acave_processing.service import render_scripts
        d = render_scripts(Path(self.home) / "r", Path(tempfile.mkdtemp()), "1.8.9-2")
        for f, orig, final in (("finish_nebula_norc.js", "finish_nebula.js", '"_nebula.tif"'),
                               ("mosaic/finish_mosaic_norc.js", "mosaic/finish_mosaic.js", '"_mosaic.tif"')):
            norc = (d / f).read_text()
            for tool in ("BlurXTerminator", "NoiseXTerminator", "StarXTerminator"):
                self.assertNotIn("new " + tool, norc, f)
                self.assertIn("new " + tool, (d / orig).read_text(), orig)
            self.assertIn("MultiscaleLinearTransform", norc)
            self.assertIn(final, norc, f)
        neb = (d / "finish_nebula_norc.js").read_text()
        self.assertIn("htTo(v, 0.12); htTo(v, 0.20)", neb)                         # the nebula stretch, not the galaxy's
        self.assertIn("house colour", neb)
        pipe = HERE.parents[2] / "processing/acave_processing/pipeline"
        self.assertIn('"finish_nebula_norc.js"', (pipe / "pi_stack.py").read_text())
        self.assertIn('"finish_mosaic_norc.js"', (pipe / "mosaic.py").read_text())

    def test_pixinsight_18_mosaic_runs(self):
        """PixInsight 1.8.9: 1.8 silently refuses a script with "#engine v8" (reproject never ran), and
        its solver has no Gaia DR3/SP catalogue although its Gaia process reads the files (plate solve failed, no SPCC):
        the 1.8 copies register one. The 1.9 scripts unchanged."""
        from acave_processing.service import render_scripts
        root = Path(tempfile.mkdtemp())
        d18 = render_scripts(Path(self.home) / "m18", root, "1.8.9-2")
        d19 = render_scripts(Path(self.home) / "m19", root, "1.9.6")
        self.assertFalse(any(l.startswith("#engine") for l in (d18 / "mosaic/reproject.js").read_text().splitlines()))
        self.assertTrue((d19 / "mosaic/reproject.js").read_text().startswith("#engine v8"))
        for f in ("process.js", "mosaic/prep_panels.js"):
            self.assertIn('"GaiaDR3SP_XPSD", "Gaia DR3/SP (XPSD)", Gaia.prototype.DataRelease_3_SP', (d18 / f).read_text(), f)
            self.assertNotIn("AcaveGaiaDR3SPCatalog", (d19 / f).read_text(), f)

    def test_every_step_is_told_where_things_are(self):
        from acave_processing.jobs import step_env
        env = step_env({"PATH": "/bin"}, "http://rig:8080", "KEY", "/opt/PixInsight/bin/PixInsight", Path("/s"),
                       Path("/w"), "/gaia", "", {"destination": "nas", "keep_work": True})
        self.assertEqual((env["ACAVE_URL"], env["ACAVE_TOKEN"], env["ACAVE_DESTINATION"], env["ACAVE_KEEP_WORK"]),
                         ("http://rig:8080", "KEY", "nas", "1"))
        self.assertTrue(env["ACAVE_PHASE4"].endswith("phase4"))


if __name__ == "__main__":
    unittest.main()


class GaiaSearch(unittest.TestCase):
    """A catalogue in a folder of its own under the home folder must be found by setup."""

    def test_found_in_the_home_folder(self):
        import os, tempfile
        from pathlib import Path
        from unittest import mock
        from acave_processing import __main__ as cli
        home = Path(tempfile.mkdtemp())
        (home / "Astro" / "catalogs").mkdir(parents=True)
        (home / "Astro" / "catalogs" / "gdr3sp-1.0.0-01.xpsd").write_bytes(b"x")
        with mock.patch.dict(os.environ, {"HOME": str(home)}), mock.patch.object(Path, "home", return_value=home):
            self.assertEqual(cli.find_gaia(), str(home / "Astro" / "catalogs"))


class OneLoginItemPerRig(unittest.TestCase):
    """A second rig's setup must not replace the first rig's login item (one fixed label)."""

    def test_names_differ_per_settings_folder(self):
        import os
        from unittest import mock
        from acave_processing import __main__ as cli
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ACAVE_PROCESSING_HOME", None)
            first = cli.service_names()
        with mock.patch.dict(os.environ, {"ACAVE_PROCESSING_HOME": "/x/AstroCave Processing pier2"}):
            second = cli.service_names()
        self.assertEqual(first[0], "org.astrocave.processing")
        self.assertNotEqual(first[0], second[0])
        self.assertNotEqual(first[1], second[1])
        self.assertEqual(second[2]["ACAVE_PROCESSING_HOME"], "/x/AstroCave Processing pier2")
