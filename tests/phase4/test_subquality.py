"""How well each light frame was guided: FITS cards and the list."""

from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import fits
from acave_api.camera import CameraService
from acave_api.subquality import SubQuality, grade
from fake_rig import FakeRigServer
from helpers import MountFixture, wait


def steps(t0, n, err_px, every=2.0, settling=False):
    return [[t0 + i * every, err_px, err_px / 2, 100, 0, 50.0, 1 if settling else 0, 0] for i in range(n)]


class GradeTests(unittest.TestCase):
    def test_grades_against_the_imaging_scale(self):
        self.assertEqual(grade(0.8, 2.23, 0, False, 50)[0], "good")       # 0.36 px
        q, why = grade(1.5, 2.23, 0, False, 50)
        self.assertEqual(q, "check")                                       # 0.67 px
        self.assertIn("slightly soft", why[0])
        self.assertEqual(grade(3.0, 2.23, 0, False, 50)[0], "bad")
        self.assertEqual(grade(0.8, 2.23, 1, False, 50)[0], "bad")        # star lost
        self.assertEqual(grade(0.8, 2.23, 0, True, 50)[0], "bad")         # slewed / not tracking
        self.assertEqual(grade(None, 2.23, 0, False, 0)[0], "unguided")
        self.assertEqual(grade(5.0, None, 0, False, 50)[0], "good")       # no imaging scale: cannot judge


class SubQualityTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        self.t0 = time.time() - 600
        self.hist = {"steps": steps(self.t0 - 20, 10, 0.1, settling=True) + steps(self.t0, 100, 0.1)
                     + steps(self.t0 + 200, 50, 1.0), "marks": [[self.t0 + 250, "star lost", ""]], "pixel_scale": 3.87}
        self.rec = {"tags": {"pier": ["West"], "alt": [50.0, 52.0]}, "untracked": [], "marks": []}
        self.q = SubQuality(self.d, lambda: self.hist, lambda a, b: self.rec, lambda: 2.23,
                            lambda: {"GUIDECAM": ("ASI120MM-S", "guide camera")})

    def test_a_good_frame_and_a_bad_one(self):
        cards, m = self.q.cards(self.t0, self.t0 + 180)
        self.assertEqual(m["quality"], "good")
        self.assertEqual(m["n"], 91)                                         # settling left out
        self.assertEqual(cards["GUIDERMS"][0], round((0.387 ** 2 + 0.1935 ** 2) ** 0.5, 2))
        self.assertEqual((cards["PIERSIDE"][0], cards["OBJCTALT"][0], cards["GUIDECAM"][0]), ("WEST", 51.0, "ASI120MM-S"))
        cards, m = self.q.cards(self.t0 + 200, self.t0 + 300)
        self.assertEqual((m["quality"], cards["GUIDELOS"][0]), ("bad", 1))
        self.rec["untracked"] = [(self.t0 + 400, float("inf"))]
        self.assertEqual(self.q.measure(self.t0 + 390, self.t0 + 500)["quality"], "bad")
        self.assertEqual(self.q.measure(self.t0 - 9000, self.t0 - 8000)["quality"], "unguided")

    def test_the_list(self):
        _, m = self.q.cards(self.t0, self.t0 + 180)
        self.q.saved("Autorun/Light/M 31/a.fit", "M 31", "Red", 180, m)
        _, m = self.q.cards(self.t0 + 200, self.t0 + 300)
        self.q.saved("Autorun/Light/M 33/b.fit", "M 33", "Red", 100, m)
        r = self.q.recent(24)
        self.assertEqual([f["path"] for f in r["frames"]], ["Autorun/Light/M 33/b.fit", "Autorun/Light/M 31/a.fit"])
        self.assertEqual(r["counts"], {"good": 1, "bad": 1})
        self.assertEqual(len(self.q.recent(24, "M 31")["frames"]), 1)


class CameraCardsTests(unittest.TestCase):
    def test_saved_light_frames_carry_their_guiding(self):
        f = MountFixture(server_cls=FakeRigServer)
        self.addCleanup(f.close)
        f.cfg.data_dir, f.cfg.camera.min_free_mb = f.tmp / "data", 0
        cam = CameraService(f.hub, f.cfg)
        wait(lambda: f.hub.values("ZWO CCD ASI585MC Pro", "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="upload local")
        now = time.time()
        hist = {"steps": steps(now - 5, 30, 0.1, every=0.2), "marks": [], "pixel_scale": 3.87}
        cam.quality = SubQuality(f.tmp, lambda: hist, lambda a, b: {}, lambda: 2.23)
        cap = cam.expose(0.5, save="autorun", target="M 31", wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        h = fits.header(f.cfg.data_dir / cap.path)
        self.assertEqual(h["GUIDEQ"], "good")
        self.assertGreater(h["GUIDEN"], 0)
        row = cam.quality.recent(1)["frames"][0]
        self.assertEqual(row["path"], cap.path)
        self.assertIsNotNone(row["download_s"])                                       # USB health per frame
        cap = cam.expose(0.2, kind="dark", save="autorun", wait=True)                 # not a light: no cards
        self.assertNotIn("GUIDEQ", fits.header(f.cfg.data_dir / cap.path))

        # what the guide camera saw fly through during a light frame goes in its header
        asked = []
        cam.sky_events = lambda t0, t1: asked.append((t0, t1)) or ["09:31:00Z meteor ORI Orion 12.4d/s entry 34d"]
        cap = cam.expose(0.5, save="autorun", target="M 31", wait=True)
        h = fits.header(f.cfg.data_dir / cap.path)
        self.assertEqual(h["GVEVENTS"], 1)
        self.assertEqual(h["GVEVENT1"], "09:31:00Z meteor ORI Orion 12.4d/s entry 34d")
        self.assertAlmostEqual(asked[0][1] - asked[0][0], 0.5)
        cam.sky_events = lambda t0, t1: []
        cap = cam.expose(0.5, save="autorun", target="M 31", wait=True)
        self.assertNotIn("GVEVENTS", fits.header(f.cfg.data_dir / cap.path))
        # and whether that streak is in the frame too: two like frames, nothing in them, so no trail
        from acave_api.maintrail import MainTrails
        cam.trails = MainTrails()
        cam.sky_events = lambda t0, t1: ["09:31:00Z meteor ORI Orion 12.4d/s entry 34d"]
        for _ in range(2):
            cap = cam.expose(0.5, save="autorun", target="M 31", wait=True)
            self.assertEqual(cap.state, "done", cap.error)
        self.assertNotIn("MNTRAIL", fits.header(f.cfg.data_dir / cap.path))
        self.assertIsNotNone(cam.trails._last)   # noqa: SLF001 - the frame before is kept for the next one


if __name__ == "__main__":
    unittest.main()
