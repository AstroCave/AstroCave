"""With the NAS away, "Gallery and NAS" delivers to the Gallery and keeps the work; NAS-only stops."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PIPE = Path(__file__).resolve().parents[2] / "processing" / "acave_processing" / "pipeline"


class NasAway(unittest.TestCase):
    def run_fin(self, destination):
        t = tempfile.mkdtemp()
        stacks = Path(t) / "stacks"
        work = stacks / "M_31-20261207"
        (work / "process").mkdir(parents=True)
        final = work / "process" / "M_31_90x_standard.tif"
        final.write_bytes(b"II*\x00" + b"\x00" * 64)
        (work / "deb").mkdir()
        (work / "deb" / "Light_1_d.xisf").write_bytes(b"x" * 100)         # re-makeable
        (work / "result").mkdir()
        (work / "result" / "M_31_90x.xisf").write_bytes(b"y" * 100)       # the stack: kept
        home = Path(t) / "home"
        (home / ".Trash").mkdir(parents=True)
        (home / ".local" / "share" / "Trash" / "files").mkdir(parents=True)
        self.home = home
        env = dict(os.environ, ACAVE_WORK=str(stacks), ACAVE_DESTINATION=destination, ACAVE_NAS_WORK="",
                   ACAVE_KEEP_WORK="", ACAVE_URL="http://127.0.0.1:9", PYTHONPATH=str(PIPE), HOME=str(home))
        r = subprocess.run([sys.executable, str(PIPE / "finalize.py"), "--work", str(work), "--final", str(final),
                            "--event", "Objects/M 31", "--skip-gallery"], capture_output=True, text=True, env=env,
                           timeout=60)
        return r, work

    def test_both_goes_on_without_the_nas(self):
        r, work = self.run_fin("both")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("NAS left out", r.stdout)
        self.assertTrue(work.is_dir())          # the working files stay for the NAS later ...
        self.assertTrue((work / "result" / "M_31_90x.xisf").exists())     # ... what cannot be re-made
        self.assertFalse((work / "deb" / "Light_1_d.xisf").exists())      # the re-makeable: in the Trash
        self.assertTrue(list(self.home.rglob("Light_1_d.xisf")))

    def test_nas_only_still_stops(self):
        r, work = self.run_fin("nas")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no NAS folder is set", r.stdout + r.stderr)
        self.assertTrue(work.is_dir())


if __name__ == "__main__":
    unittest.main()
