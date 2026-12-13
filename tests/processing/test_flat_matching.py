"""A galaxy stack once went without flats: the UV/IR flats were taken at offset 50 and the
lights at offset 10; pi_stack.py asked a flat for the lights' offset. A flat is calibrated with its own flat-darks
(stack.js), so its offset only has to match theirs. pi_stack.py runs for real on small frames; a stand-in PixInsight
does nothing, and the job it was handed says which frames went in."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1] / "processing" / "acave_processing" / "pipeline"


def frame(path: Path, kind: str, offset: int, exptime: float, filt: str, temp: float = -20.0, value: int = 1000):
    path.parent.mkdir(parents=True, exist_ok=True)
    h = fits.Header()
    for k, v in {"IMAGETYP": kind, "GAIN": 100, "OFFSET": offset, "EXPTIME": exptime, "CCD-TEMP": temp, "FILTER": filt,
                 "BAYERPAT": "RGGB", "XBINNING": 1, "YBINNING": 1, "FOCALLEN": 250.0, "XPIXSZ": 3.76}.items():
        h[k] = v
    fits.PrimaryHDU(np.full((48, 64), value, np.uint16), h).writeto(path)


class FlatOffsets(unittest.TestCase):
    def run_stack(self, flat_offset: int, flatdark_offset: int, flatdarks: int = 5, other_lights: int = 0) -> tuple[dict, str]:
        root = Path(tempfile.mkdtemp())
        a = root / "stack" / "data" / "Autorun"
        for i in range(other_lights):   # a few lights from another block at another offset
            frame(a / "Light" / "M 33" / f"Light_M 33_180s_UVIR_a{i:04d}.fit", "Light", 50, 180, "UV/IR", value=4000)
        for i in range(6):
            frame(a / "Light" / "M 33" / f"Light_M 33_180s_UVIR_{i:04d}.fit", "Light", 10, 180, "UV/IR")
            frame(a / "Bias" / f"Bias_{i:04d}.fit", "Bias", 10, 0.0001, "Dark", value=100)
            frame(a / "Dark" / f"Dark_180s_{i:04d}.fit", "Dark", 10, 180, "Dark", value=110)
            frame(a / "Flat" / f"Flat_UVIR_{i:04d}.fit", "Flat", flat_offset, 0.623, "UV-IR", value=20000)
        for i in range(flatdarks):
            frame(a / "FlatDark" / f"FlatDark_{i:04d}.fit", "FlatDark", flatdark_offset, 0.623, "Dark", value=500)
        scripts = root / "scripts"; scripts.mkdir()
        fake = root / "pi"; fake.write_text("#!/bin/sh\nexit 0\n"); fake.chmod(0o755)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(PIPE), "ACAVE_PI": str(fake),
               "ACAVE_PI_SCRIPTS": str(scripts), "ACAVE_WORK": str(root)}
        r = subprocess.run([sys.executable, str(PIPE / "pi_stack.py"), "--stack", str(root / "stack"), "--target", "M 33",
                            "--name", "M_33", "--ra-deg", "23.46", "--dec-deg", "30.66", "--no-finalize", "--no-grade"],
                           env=env, capture_output=True, text=True, timeout=300)
        job = json.loads((scripts / "job.json").read_text())
        return job, r.stdout + r.stderr

    def test_flats_at_their_own_offset_go_in_with_their_flat_darks(self):
        job, out = self.run_stack(50, 50)
        self.assertEqual(len(job["flats"]), 6, out)
        self.assertEqual(len(job["flatdarks"]), 5, out)
        self.assertEqual(len(job["darks"]), 6, out)          # the lights' own darks and bias unchanged
        self.assertIn("calibrated with their own 5 flat-darks", out)

    def test_flats_at_another_offset_without_flat_darks_stay_out(self):
        job, out = self.run_stack(50, 10)                      # flat-darks only at the lights' offset: no fit
        self.assertEqual(job["flats"], [], out)
        self.assertIn("left out (the lights' bias does not fit them)", out)

    def test_flats_at_the_lights_offset_as_before(self):
        job, out = self.run_stack(10, 10)
        self.assertEqual(len(job["flats"]), 6, out)
        self.assertEqual(len(job["flatdarks"]), 5, out)


class LightOffsets(unittest.TestCase):
    run_stack = FlatOffsets.run_stack

    def test_one_gain_and_offset_per_picture(self):
        """M 81: 4 lights at offset 10 among 47 at offset 50 got the wrong bias, came out near black, one
        was the alignment reference and nothing aligned. The setting most lights have is kept, the others named."""
        job, out = self.run_stack(10, 10, other_lights=3)
        self.assertEqual(len(job["lights"]), 6, out)
        self.assertTrue(all("_a0" not in p for p in job["lights"]), out)
        self.assertIn("lights at another gain/offset left out: 3 at gain 100 offset 50", out)
        self.assertEqual(len(job["darks"]), 6, out)   # the darks and bias of the kept lights' offset


if __name__ == "__main__":
    unittest.main()
