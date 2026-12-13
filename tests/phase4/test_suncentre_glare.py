"""Centre once missed a Sun that was in, or glaring into, the frame, and the morning offset did not survive the
park. The fix: find the Sun by its shape, not just by its brightness, and follow the glare when it is outside.

The acceptance frames are a real solar rig's own (800x552 whole field, binned 2; the Sun's radius ~105 px), kept in
data/centre_frames."""

import json
import math
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import _path  # noqa: F401
import numpy as np
from acave_api import suncentre
from acave_api.suncentre import SunCentre, judge_look
from test_suncentre import Sky, disk_image, sky_image

FRAMES = Path(__file__).resolve().parent / "data" / "centre_frames"
AC2_R = 105.0                                  # the Sun's radius in the solar rig's centring frames (px)
AC2_SCALE = suncentre.DISK_RADIUS_ARCMIN * 60.0 / (AC2_R * suncentre.BINNING)   # arcsec per unbinned px


def jpg(name: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(FRAMES / name).convert("L"), float) / 255.0


class AcceptanceFrames(unittest.TestCase):
    """The frames Centre said "no Sun" on (or should have stepped from), judged by brightness AND shape."""

    def test_1218_whole_disk_through_cloud_at_1p6_ms(self):
        j = judge_look(jpg("1218_cloud_1p6ms.jpg"), AC2_R)   # peak only 49/255
        self.assertEqual(j["kind"], "disk")
        self.assertIn("shape", j["how"])
        self.assertAlmostEqual(j["x"], 637, delta=8)
        self.assertAlmostEqual(j["y"], 382, delta=8)
        self.assertAlmostEqual(j["r"], 104, delta=10)

    def test_1104_part_disk_steps_towards_the_bottom(self):
        j = judge_look(jpg("1104_partdisk.jpg"), AC2_R)   # peak 19/255, clipped at the bottom
        self.assertIn(j["kind"], ("part", "disk"))
        self.assertGreater(j["off"][1], 150)                  # well down: the move brings it up into the frame
        self.assertGreater(j["off"][1], abs(j["off"][0]))     # mostly down

    def test_1218_saturated_disk_in_its_glare_at_50_ms(self):
        j = judge_look(jpg("1218_glare_50ms.jpg"), AC2_R)
        self.assertEqual(j["kind"], "disk")
        self.assertLess(math.hypot(j["x"] - 637, j["y"] - 382), 25)
        self.assertGreater(j["ratio"], suncentre.GLARE_RATIO)   # quadrants ~15 / 59 / 23 / 186

    def test_1106_centred(self):
        sc = SunCentre(SimpleNamespace(), SimpleNamespace(), lambda: AC2_SCALE)
        j = judge_look(jpg("1106_centred.jpg"), AC2_R)
        self.assertEqual(j["kind"], "disk")
        self.assertTrue(sc._look_inside(j))
        self.assertLess(math.hypot(*j["off"]), 20)


class NeverInventsADisk(unittest.TestCase):
    """No Sun, or only thin glare: never a disk (and nothing at all from noise or an even sky)."""

    def test_noise_and_black_frames(self):
        rng = np.random.default_rng(3)
        self.assertEqual(judge_look(np.clip(rng.normal(0.01, 0.002, (552, 800)), 0, 1), AC2_R)["kind"], "none")
        self.assertEqual(judge_look(np.zeros((552, 800)), AC2_R)["kind"], "none")

    def test_an_even_vignetted_sky_is_not_the_sun(self):
        yy, xx = np.mgrid[0:552, 0:800]
        sky = 0.2 - 0.05 * (np.hypot(xx - 400, yy - 276) / 480.0) ** 2
        sky += np.random.default_rng(4).normal(0, 0.002, sky.shape)
        self.assertNotIn(judge_look(sky, AC2_R)["kind"], ("disk", "part"))

    def test_thin_glare_from_one_side_points_but_is_no_disk(self):
        yy, xx = np.mgrid[0:552, 0:800]
        glare = 0.01 + 0.06 * (xx / 800.0) ** 2 + np.random.default_rng(5).normal(0, 0.002, xx.shape)
        j = judge_look(glare, AC2_R)
        self.assertNotIn(j["kind"], ("disk", "part"))
        if j["kind"] == "glow":
            self.assertGreater(j["dir"][0], 0.5)   # towards the bright (right) side

    def test_a_small_glint_is_not_the_sun(self):
        a = np.full((552, 800), 0.01)
        a[100:110, 100:110] = 0.9
        self.assertNotIn(judge_look(a, AC2_R)["kind"], ("disk", "part"))


class SeveralExposures(unittest.TestCase):
    def test_a_disk_too_dim_at_the_set_exposure_is_seen_at_x4(self):
        """8 ms through thin cloud missed a disk that 50 ms showed plainly: each look tries x4 and x16 too."""
        sc = SunCentre(SimpleNamespace(), SimpleNamespace(), lambda: AC2_SCALE)
        rng = np.random.default_rng(6)
        yy, xx = np.mgrid[0:552, 0:800]
        disk = (np.hypot(xx - 300, yy - 250) <= AC2_R).astype(float)
        used = []

        def raw(e):
            used.append(e)
            return np.clip(0.002 + disk * 0.003 * e / suncentre.LOOK_BASE_S + rng.normal(0, 0.002, disk.shape), 0, 1)
        sc._raw = raw
        look = sc._look("test")
        self.assertEqual(look["kind"], "disk")
        self.assertEqual(len(used), 2)                                   # 1.6 ms said nothing; 6.4 ms the disk
        self.assertAlmostEqual(used[1], 4 * suncentre.LOOK_BASE_S)
        self.assertAlmostEqual(look["x"], 300, delta=5)
        self.assertEqual(sc._looks[0][3]["kind"], "none")               # both kept for a replay

    def test_never_longer_than_the_cap(self):
        sc = SunCentre(SimpleNamespace(), SimpleNamespace(), lambda: AC2_SCALE)
        sc.good_exposure = 0.2
        used = []
        sc._raw = lambda e: (used.append(e), np.zeros((552, 800)))[1]
        self.assertEqual(sc._look("x")["kind"], "none")
        self.assertLessEqual(max(used), suncentre.LOOK_MAX_S)


class PierSideDirections(unittest.TestCase):
    def test_after_a_flip_the_other_sides_turned_180_and_said(self):
        sc = SunCentre(SimpleNamespace(), SimpleNamespace(), lambda: None)
        m = np.array([[10.0, 2.0], [1.0, -11.0]])
        sc.m, sc._m_pier, sc._m_at = m, "PIER_WEST", time.time()
        sc._keep_dirs()
        got, which = sc.search_directions("PIER_WEST")
        self.assertTrue(np.allclose(got, m))
        self.assertIn("measured on PIER_WEST", which)
        got, which = sc.search_directions("PIER_EAST")
        self.assertTrue(np.allclose(got, -m))
        self.assertIn("turned 180", which)
        sc._pier = lambda: "PIER_EAST"
        pic = sc.picture()
        self.assertEqual(pic["pier"], "PIER_WEST")
        self.assertEqual(pic["pier_now"], "PIER_EAST")
        self.assertIn("not this side's", pic["note"])
        self.assertIn("turned 180", sc.nudge_moves()["source"])
        sc._dirs["PIER_EAST"] = (m * 2, time.time())                     # measured there since: its own
        self.assertTrue(np.allclose(sc.search_directions("PIER_EAST")[0], m * 2))


class GlareSearch(unittest.TestCase):
    """The search with directions known: one look, then straight to the Sun (no test moves, no raster)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.images = {}
        p = mock.patch.object(suncentre, "DISK_RADIUS_ARCMIN", 40 * 2.23 * suncentre.BINNING / 60.0)
        p.start()
        self.addCleanup(p.stop)
        old = suncentre.fitsio.read_image
        suncentre.fitsio.read_image = lambda path: ({}, self.images.pop(str(path)))
        self.addCleanup(setattr, suncentre.fitsio, "read_image", old)

    def run_search(self, sky, m_known, pier_known="PIER_WEST", pier_now="PIER_WEST", dim=1.0, cloud_until=0):
        shots = {"n": 0}

        @contextmanager
        def exclusive(timeout=0):
            yield "Cam"

        def frame(dev, cap, index, keep=False):
            path = self.tmp / f"f{time.monotonic_ns()}.fit"
            path.write_bytes(b"x")
            cap.path = str(path)
            shots["n"] += 1
            img = sky_image(*sky.pos).astype(float)
            k = dim * cap.seconds / 0.0016   # brightness with exposure (a dim, cloudy Sun)
            self.images[str(path)] = np.clip((img - 300) * k * 0.05 + 300, 0, 65535).astype(np.uint16)
            return {}
        cam = SimpleNamespace(exclusive=exclusive, configure=lambda *a: None, frame=frame, capture=None)
        mount = SimpleNamespace(device=lambda: "Mount", nudge=sky.nudge, mcfg=SimpleNamespace(max_nudge_s=10.0),
                                sync=lambda ra, dec: None)
        sc = SunCentre(cam, mount, lambda: 2.23)
        sc.sun_radec = lambda: (14.2, -13.3)
        sc.search_dir = self.tmp / "searches"
        sc.m, sc._m_pier, sc._m_at = m_known, pier_known, time.time()
        sc._keep_dirs()
        sc._pier = lambda: pier_now
        with mock.patch.object(suncentre, "SEARCH_MAX_DEG", 12.0):
            sc.start(confirm=True)
            end = time.time() + 60
            while sc.run.state == "running" and time.time() < end:
                time.sleep(0.02)
        return sc

    def test_glare_from_beyond_the_corner_is_followed_with_the_known_directions(self):
        sky = Sky(-150, 330)
        m = np.column_stack([sky.west, sky.north])
        sc = self.run_search(sky, m)
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertLess(np.hypot(*(sky.pos - [160, 120])) * 2.23 * suncentre.BINNING / 60, suncentre.DONE_ARCMIN)
        self.assertIn("measured on PIER_WEST", sc.run.step)

    def test_after_a_flip_the_turned_directions_find_it(self):
        sky = Sky(500, -200)
        true = np.column_stack([sky.west, sky.north])
        sc = self.run_search(sky, -true, pier_known="PIER_WEST", pier_now="PIER_EAST")   # measured on the other side
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertIn("turned 180", sc.run.step)

    def test_a_reversed_north_nudge_is_caught_by_the_next_look_and_undone(self):
        sky = Sky(160, 420)   # straight below: a wrong north goes the wrong way at once
        true = np.column_stack([sky.west, sky.north])
        wrong = true * np.array([1.0, -1.0])
        sc = self.run_search(sky, wrong)
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertIn("north reversed (worked)", sc.run.step)

    def test_a_failed_search_keeps_its_frames_and_says_which_directions(self):
        sky = Sky(5000, 5000)   # nothing anywhere
        m = np.column_stack([sky.west, sky.north])
        with mock.patch.object(suncentre, "RASTER_MAX_DEG", 0.5), \
                mock.patch.object(SunCentre, "sky", lambda self: {"state": "unknown", "why": ""}):
            sc = self.run_search(sky, m)
        self.assertEqual(sc.run.state, "failed")
        self.assertIn("Sun not in the field", sc.run.error)
        self.assertIn("picture directions measured on PIER_WEST", sc.run.error)
        kept = sorted((self.tmp / "searches").iterdir())
        self.assertEqual(len(kept), 1)
        looks = json.loads((kept[0] / "looks.json").read_text())
        self.assertGreater(len(looks["looks"]), 3)
        with np.load(kept[0] / "frames.npz") as z:
            self.assertEqual(len(z.files), len(looks["looks"]))


class OffsetThroughParkAndHome(unittest.TestCase):
    """A morning offset of 0.93 deg (PIER_WEST) must reach the next morning's first Go To."""

    def make(self):
        sc = SunCentre(SimpleNamespace(), SimpleNamespace(device=lambda: "Mount"), lambda: None)
        sc.offset_file = Path(tempfile.mkdtemp()) / "off.json"
        sc.sun_radec = lambda: (16.66, -22.1)
        self.lost = "2026-12-03T13:00:22Z"                       # 8:00 am EST: Home + Park
        sc.sync_lost = lambda: self.lost
        sc._pier = lambda: "PIER_WEST"
        return sc

    def test_a_resync_of_0_does_not_wipe_the_offset_and_park_brings_it_back(self):
        sc = self.make()
        with mock.patch.object(suncentre, "_utc", lambda: "2026-12-03T16:06:02Z"):
            sc._keep_offset((16.5933, -22.03), (16.66, -22.10))   # 0.93 deg: Sun E and S of where it pointed
        with mock.patch.object(suncentre, "_utc", lambda: "2026-12-03T16:19:34Z"):
            note = sc._keep_offset((16.66, -22.10), (16.66, -22.10))   # synced: 0.0 off
        self.assertEqual(note, "")
        off = sc.last_offset()
        self.assertAlmostEqual(off["d_ra_hours"], 16.5933 - 16.66, places=4)   # still the raw 0.93 deg
        self.assertAlmostEqual(off["by_pier"]["PIER_WEST"]["d_dec_deg"], 0.07, places=3)
        self.assertIsNone(sc.goto_correction("PIER_WEST"))   # the mount holds the sync: nothing added
        self.lost = "2026-12-03T17:05:54Z"                     # Park (or Home) after the session
        c = sc.goto_correction("PIER_WEST")
        self.assertAlmostEqual(c["d_ra_hours"], 16.5933 - 16.66, places=4)
        self.assertAlmostEqual(c["d_dec_deg"], 0.07, places=3)
        self.assertGreater(c["deg"], 0.8)
        self.assertIn("lost since the Home/Park", c["note"])
        # the other side never measured: the last side's raw offset is the best known
        self.assertIsNotNone(sc.goto_correction("PIER_EAST"))

    def test_after_a_flip_the_other_sides_own_offset_less_the_sync(self):
        sc = self.make()
        with mock.patch.object(suncentre, "_utc", lambda: "2026-12-03T16:06:02Z"):
            sc._keep_offset((16.5933, -22.03), (16.66, -22.10))    # PIER_WEST raw
        sc._pier = lambda: "PIER_EAST"
        with mock.patch.object(suncentre, "_utc", lambda: "2026-12-03T17:20:00Z"):
            sc._keep_offset((16.60, -24.56), (16.66, -22.10))      # found 2.5 deg off on PIER_EAST after the flip
        raw_e = sc.last_offset()["by_pier"]["PIER_EAST"]
        self.assertAlmostEqual(raw_e["d_dec_deg"], (-24.56 + 22.10) + 0.07, places=3)
        sc._pier = lambda: "PIER_WEST"
        self.lost = "2026-12-04T13:00:00Z"                         # parked overnight; next morning the aimed Go To
        with mock.patch.object(suncentre, "_utc", lambda: "2026-12-04T16:00:00Z"):
            sc._keep_offset((16.6333, -22.03), (16.70, -22.10))    # ... centred and synced on WEST: model = WEST raw
        self.assertAlmostEqual(sc.last_offset()["by_pier"]["PIER_EAST"]["d_dec_deg"], raw_e["d_dec_deg"], places=4)
        c = sc.goto_correction("PIER_EAST")                       # the flip Go To: EAST's raw less WEST's
        self.assertAlmostEqual(c["d_dec_deg"], raw_e["d_dec_deg"] - 0.07, places=3)
        self.assertIn("synced on PIER_WEST, Go To on PIER_EAST", c["note"])


class SolarGoToAppliesIt(unittest.TestCase):
    """Home -> Sun Go To, and Park -> Unpark -> Sun Go To: solar.goto and the flip aim with the kept offset."""

    def test_sun_aim_uses_the_expected_pier_side(self):
        from acave_api.solar import SolarService
        sv = SolarService.__new__(SolarService)
        seen = []
        sv.sun_correction = lambda pier=None: (seen.append(pier), {"d_ra_hours": -0.0667, "d_dec_deg": 0.072,
                                                                   "note": "aimed"})[1]
        sv.expected_pier = lambda ra: "PIER_WEST"
        ra, dec, note = sv.sun_aim(16.66, -22.1)
        self.assertEqual(seen, ["PIER_WEST"])
        self.assertAlmostEqual(ra, 16.5933, places=4)
        self.assertAlmostEqual(dec, -22.028, places=3)
        self.assertEqual(note, "aimed")

    def test_home_then_go_to_and_park_unpark_then_go_to(self):
        """The whole path on the simulated mount: a sync, then Home (or Park, Unpark), then the Sun's Go To lands
        where the offset says."""
        from helpers import MountFixture
        f = MountFixture({"patched": True})
        self.addCleanup(f.close)
        m = f.mount
        sc = SunCentre(SimpleNamespace(), m, lambda: None)
        sc.offset_file = f.tmp / "sun-pointing-offset.json"
        sc.sync_lost = lambda: m.sync_lost_utc
        sc._pier = lambda: "PIER_WEST"
        sc.sun_radec = lambda: (16.66, -22.1)
        with mock.patch.object(suncentre, "_utc", lambda: "2000-01-01T00:00:00Z"):
            sc._keep_offset((16.5933, -22.03), (16.66, -22.10))    # synced before any Home
        self.assertIsNone(sc.goto_correction("PIER_WEST"))
        self.assertEqual(m.home(confirm=True, wait=True).state, "done")
        c = sc.goto_correction("PIER_WEST")
        self.assertIsNotNone(c, "Home -> Sun Go To: the offset applies")
        self.assertAlmostEqual(c["d_dec_deg"], 0.07, places=3)
        with mock.patch.object(suncentre, "_utc", lambda: "2099-01-01T00:00:00Z"):
            sc._keep_offset((16.5933, -22.03), (16.66, -22.10))    # the aimed Go To centred and synced
        self.assertIsNone(sc.goto_correction("PIER_WEST"))
        m.sync_lost_utc = ""
        m.save_park()
        m.unpark()
        for _ in range(3):
            m.nudge("south", 2.0, "720x")
        with mock.patch.object(m, "_utc", lambda: "2099-06-01T00:00:00Z"):
            self.assertEqual(m.park(wait=True, roof_open=True).state, "done")
        m.unpark()
        c = sc.goto_correction("PIER_WEST")
        self.assertIsNotNone(c, "Park -> Unpark -> Sun Go To: the offset applies")
        self.assertAlmostEqual(c["d_ra_hours"], 16.5933 - 16.66, places=4)


if __name__ == "__main__":
    unittest.main()
