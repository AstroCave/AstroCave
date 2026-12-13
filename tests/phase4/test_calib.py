"""Calibration masters and their use: dark current, hot pixels, vignetting and dust, matching rules."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from acave_api import fits
from acave_api.calib import Calibration, describe, repair
from acave_devices.errors import ConfigError

W, H = 120, 80
YY, XX = np.mgrid[0:H, 0:W]
VIGNETTE = 1.0 - 0.35 * (((XX - W / 2) / (W / 2)) ** 2 + ((YY - H / 2) / (H / 2)) ** 2) / 2
DUST = 1.0 - 0.3 * (np.hypot(XX - 30, YY - 50) < 6)
OPTICS = VIGNETTE * DUST
HOT = [(10, 10), (40, 77), (H - 1, 0), (0, W - 1)]       # corners included
OFFSET, CURRENT = 500.0, 2.0                              # ADU, ADU per second


def sensor(signal, exposure, seed, cosmic=False):
    rng = np.random.default_rng(seed)
    img = OFFSET + CURRENT * exposure + signal + rng.normal(0, 5, (H, W))
    for y, x in HOT:
        img[y, x] += 3000 * exposure / 30
    if cosmic:
        img[20:23, 60:63] += 20000
    return np.clip(img, 0, 65535).astype(np.uint16)


def header(kind, exposure, gain=252, filt="", bayer=""):
    h = {"INSTRUME": ("ZWO CCD ASI585MC Pro", ""), "EXPTIME": (float(exposure), ""), "XBINNING": (1, ""),
         "GAIN": (float(gain), ""), "OFFSET": (3.0, ""), "CCD-TEMP": (-20.0, ""), "IMAGETYP": (kind, "")}
    if filt:
        h["FILTER"] = (filt, "")
    if bayer:
        h["BAYERPAT"] = (bayer, "")
    return h


class CalibTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.c = Calibration(self.d)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def take(self, kind, n, exposure, signal=0.0, gain=252, filt="", cosmic_in=None):
        folder = self.d / "Autorun" / kind.capitalize()
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = sensor(signal, exposure, seed=hash((kind, i, exposure)) % 10_000, cosmic=(i == cosmic_in))
            fits.write_image(folder / f"{kind}_{exposure}_{gain}_{filt.replace('/', '')}_{i:03d}.fit", img,
                             header(kind, exposure, gain, filt))

    def build(self, kind, label=""):
        [g] = [g for g in self.c.sources() if g["kind"] == kind and label in g["label"]]
        job = self.c.build(kind, g["key"], wait=True)
        self.assertEqual(self.c.job.state, "done", self.c.job.error)
        return job

    def test_a_filter_name_with_a_slash_builds_and_is_used(self):
        # A "UV/IR" master flat once failed: the "/" became a folder in the file name.
        self.take("bias", 8, 0.001)
        self.take("flat", 8, 2, signal=30000 * OPTICS, filt="UV/IR")
        self.build("bias")
        self.build("flat", "UV/IR")
        [m] = [m for m in self.c.masters() if m.kind == "flat"]
        self.assertNotIn("/", m.name)
        self.assertTrue((self.c.dir / m.name).is_file())
        light = sensor(1000.0 * OPTICS, 30, seed=7)
        _, info = self.c.apply(light, {k: v for k, (v, _) in header("light", 30, filt="UV/IR").items()} | {
            "NAXIS1": W, "NAXIS2": H})
        self.assertTrue(any("flat" in str(u).lower() for u in info["used"]), info)

    def test_renamed_filter_still_gets_its_master_flat(self):
        # The master is "UV-IR", older lights say "UV/IR": the same filter.
        self.take("bias", 8, 0.001)
        self.take("flat", 8, 2, signal=30000 * OPTICS, filt="UV-IR")
        self.build("bias")
        self.build("flat", "UV-IR")
        for name in ("UV/IR", "UVIR", "uv-ir"):
            light = sensor(1000.0 * OPTICS, 30, seed=5)
            _, info = self.c.apply(light, {k: v for k, (v, _) in header("light", 30, filt=name).items()} | {
                "NAXIS1": W, "NAXIS2": H})
            self.assertTrue(any("flat" in str(u).lower() for u in info["used"]), (name, info))
        light = sensor(1000.0 * OPTICS, 30, seed=6)
        _, info = self.c.apply(light, {k: v for k, (v, _) in header("light", 30, filt="LPro").items()} | {
            "NAXIS1": W, "NAXIS2": H})
        self.assertFalse(any("flat" in str(u).lower() for u in info["used"]), info)

    def test_a_brighter_bayer_place_in_the_dark_is_not_hot(self):
        """The ASI2600MC's darks read ~192 at the blue place and ~102 at the others; judged against one
        level, the whole blue channel would be marked hot."""
        rng = np.random.default_rng(3)
        dark = rng.normal(102.0, 4.0, (200, 300)).astype(np.float32)
        dark[1::2, 1::2] += 90.0                       # the blue place reads higher
        dark[50, 60] = dark[51, 61] = 3000.0           # two real hot pixels (one of them at the blue place)
        hot = Calibration.hot_pixels(dark)
        self.assertEqual(int(hot.sum()), 2)
        self.assertTrue(hot[50, 60] and hot[51, 61])

    def test_dark_flat_and_hot_pixels_make_a_clean_frame(self):
        self.take("dark", 8, 30, cosmic_in=3)                # a cosmic ray in one dark
        self.take("bias", 8, 0.001)
        self.take("flat", 8, 2, signal=30000 * OPTICS, filt="L")
        for kind in ("dark", "bias", "flat"):
            self.build(kind)
        dark = [m for m in self.c.masters() if m.kind == "dark"][0]
        self.assertEqual(dark.bad_pixels, len(HOT))
        self.assertFalse(any("covered" in n for n in dark.notes))
        dimg = fits.read_image(self.c.dir / dark.name)[1]
        self.assertLess(float(dimg[20:23, 60:63].mean()), OFFSET + CURRENT * 30 + 20)   # cosmic ray left out
        light = sensor(1000.0 * OPTICS, 30, seed=99)
        before = light.copy()
        out, info = self.c.apply(light, {k: v for k, (v, _) in header("light", 30, filt="L").items()} | {
            "NAXIS1": W, "NAXIS2": H})
        np.testing.assert_array_equal(light, before)        # the input is not changed
        self.assertEqual(len(info["used"]), 3)
        inner = out[5:-5, 5:-5]
        level = 1000.0 * float(np.median(OPTICS))           # the flat is normalised to its median
        self.assertAlmostEqual(float(np.median(inner)), level, delta=15)               # dark and offset gone
        self.assertLess(float(np.percentile(inner, 99.5) - np.percentile(inner, 0.5)), 80)  # flat: no vignette/dust
        for y, x in HOT:
            self.assertLess(abs(float(out[y, x]) - level), 150, (y, x))               # hot pixels repaired

    def test_bright_flats_do_not_overflow(self):
        # 40000-ADU flats: a 16-bit running sum would clip at 65535 and spoil the ratios; float does not
        self.take("flat", 4, 1, signal=np.where(XX < W // 2, 20000.0, 40000.0) - OFFSET - CURRENT, filt="L")
        self.build("flat")
        m = self.c.masters()[0]
        f = fits.read_image(self.c.dir / m.name)[1]
        ratio = float(np.median(f[:, W // 2 + 5:]) / np.median(f[:, : W // 2 - 5]))
        self.assertAlmostEqual(ratio, (40000 - 0) / (20000 - 0), delta=0.05)  # no bias master: offset kept in

    def test_bad_flat_pixels_are_repaired_not_divided_by(self):
        sig = 30000 * OPTICS
        sig[60:62, 100:102] = -OFFSET                       # a dead patch: the flat reads ~0 there
        self.take("flat", 4, 2, signal=sig, filt="L")
        self.build("flat")
        out, info = self.c.apply(sensor(1000.0 * OPTICS, 2, 5), {k: v for k, (v, _) in header(
            "light", 2, filt="L").items()} | {"NAXIS1": W, "NAXIS2": H})
        self.assertTrue(np.isfinite(out).all())
        self.assertGreaterEqual(info["bad_pixels"], 4)
        self.assertLess(float(out[60:62, 100:102].max()), 3000)

    def test_mismatched_masters_are_skipped_with_a_reason(self):
        self.take("dark", 4, 30, gain=100)
        self.build("dark")
        frame = {k: v for k, (v, _) in header("light", 30, gain=252).items()} | {"NAXIS1": W, "NAXIS2": H}
        out, info = self.c.apply(sensor(0, 30, 1), frame)
        self.assertEqual(info["used"], [])
        self.assertIn("gain", info["notes"][0])
        # a dark of another exposure is only used scaled, with a bias
        self.take("dark", 4, 60)
        self.build("dark", "60 s")
        frame30 = {k: v for k, (v, _) in header("light", 30).items()} | {"NAXIS1": W, "NAXIS2": H}
        _, info = self.c.apply(sensor(0, 30, 2), frame30)
        self.assertEqual(info["used"], [])
        self.assertIn("no bias to scale", " ".join(info["notes"]))
        self.take("bias", 4, 0.001)
        self.build("bias")
        out, info = self.c.apply(sensor(0, 30, 3), frame30)
        self.assertEqual(len(info["used"]), 2)
        self.assertAlmostEqual(float(np.median(out)), 0.0, delta=5)                    # scaled 60 s -> 30 s

    def test_light_in_the_darks_is_pointed_out(self):
        stars = np.zeros((H, W))
        stars[::6, ::6] = 5000                                # a star field: the cap was off
        self.take("dark", 3, 30, signal=stars)
        self.build("dark")
        self.assertTrue(any("covered" in n for n in self.c.masters()[0].notes))

    def test_needs_three_frames_and_a_known_kind(self):
        self.take("dark", 2, 30)
        [g] = self.c.sources()
        with self.assertRaises(ConfigError):
            self.c.build("dark", g["key"])
        with self.assertRaises(ConfigError):
            self.c.build("light", g["key"])
        with self.assertRaises(ConfigError):
            self.c.delete("../x.fit")

    def test_repair_at_every_edge_and_bad_neighbours(self):
        img = np.full((6, 6), 100.0, np.float32)
        bad = np.zeros((6, 6), bool)
        for y, x in ((0, 0), (5, 5), (5, 0), (0, 5), (2, 2), (2, 4)):  # (2,2) and (2,4) are same-colour neighbours
            img[y, x], bad[y, x] = 9000.0, True
        out = repair(img.copy(), bad, 2)
        self.assertTrue(np.allclose(out, 100.0))

    def test_describe(self):
        d = describe({"NAXIS1": 10, "NAXIS2": 8, "BAYERPAT": "rggb", "GAIN": 252.0, "EXPTIME": 20.0})
        self.assertEqual((d["bayer"], d["width"], d["exposure_s"]), ("RGGB", 10, 20.0))


class LiveStackCalibTests(unittest.TestCase):
    def test_masters_are_used_and_start_their_own_stack(self):
        from acave_api.livestack import LiveStack
        from helpers import MountFixture
        from test_livestack import sky
        f = MountFixture()
        try:
            f.cfg.data_dir = f.tmp / "data"
            f.cfg.data_dir.mkdir()

            class Cam:
                after_frame = []
            ls = LiveStack(f.cfg, Cam())
            ls.update_settings({"enabled": True})
            folder = f.cfg.data_dir / "Autorun" / "Dark"
            folder.mkdir(parents=True)
            h = {"EXPTIME": (60.0, ""), "GAIN": (252.0, ""), "INSTRUME": ("cam", "")}
            for i in range(3):
                fits.write_image(folder / f"d{i}.fit", np.full((240, 320), 1000 + i, np.uint16), h)
            p = f.cfg.data_dir / "l0.fit"
            fits.write_image(p, sky(seed=1), h)
            ls.add(p, "M 13", 60.0)
            self.assertEqual(ls.state.calibration["used"], [])
            [g] = ls.calib.sources()
            ls.calib.build("dark", g["key"], wait=True)
            fits.write_image(p, sky((1, 1), seed=2), h)
            r = ls.add(p, "M 13", 60.0)
            self.assertTrue(r["accepted"])
            self.assertEqual(ls.state.stacked, 1)                 # calibrated frames start a fresh stack
            self.assertEqual(len(ls.state.calibration["used"]), 1)
            self.assertLess(float(np.median(ls.mean)), 100)       # the 1000-ADU pedestal is gone
        finally:
            f.close()



class NeedsTests(unittest.TestCase):
    """Which masters the recent lights are missing."""
    setUp, tearDown, take, build = CalibTests.setUp, CalibTests.tearDown, CalibTests.take, CalibTests.build

    def lights(self, folder, n, exposure, filt="UV/IR"):
        d = self.d / "Autorun" / "Light" / folder
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            fits.write_image(d / f"Light_{folder}_{exposure}_{i:03d}.fit", sensor(100.0, exposure, seed=i),
                             header("light", exposure, filt=filt))

    def test_missing_dark_bias_and_flat_are_listed_then_covered(self):
        self.lights("M 31", 3, 60)
        need = self.c.needs(30)
        self.assertEqual(len(need["setups"]), 1)
        self.assertEqual(sorted(m["kind"] for m in need["missing"]), ["bias", "dark", "flat"])
        dark = next(m for m in need["missing"] if m["kind"] == "dark")
        self.assertEqual((dark["exposure_s"], dark["on_disk"], dark["temp_c"]), (60.0, 0, -20.0))
        self.take("dark", 5, 60)
        self.assertEqual(next(m for m in self.c.needs(30)["missing"] if m["kind"] == "dark")["on_disk"], 5)
        self.build("dark", "60 s")
        self.take("bias", 5, 0.001)
        self.build("bias")
        need = self.c.needs(30)
        self.assertEqual([m["kind"] for m in need["missing"]], ["flat"])   # flats still to take (they need light)
        self.assertTrue(need["setups"][0]["dark"])

    def test_another_exposure_is_covered_by_scaling_with_a_bias(self):
        self.lights("M 33", 3, 120)
        self.take("dark", 5, 60)
        self.build("dark", "60 s")
        self.assertIn("dark", [m["kind"] for m in self.c.needs(30)["missing"]])   # no bias: a 60 s dark cannot do 120 s
        self.take("bias", 5, 0.001)
        self.build("bias")
        row = self.c.needs(30)["setups"][0]
        self.assertTrue(row["dark"].startswith("scaled from"))

    def test_old_lights_are_not_counted(self):
        import os
        import time as t
        self.lights("Old", 2, 60)
        for p in (self.d / "Autorun" / "Light" / "Old").glob("*.fit"):
            os.utime(p, (t.time() - 90 * 86400,) * 2)
        self.assertEqual(self.c.needs(30)["setups"], [])


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class NeedsApi(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)
        d = self.f.cfg.data_dir / "Autorun" / "Light" / "M 31"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            fits.write_image(d / f"l{i}.fit", sensor(100.0, 60, seed=i), header("light", 60, filt="UV/IR"))

    def tearDown(self):
        self.f.close()

    def test_the_plan_takes_the_missing_darks_and_bias_and_lists_the_flats(self):
        j = self.c.get("/api/calibration/needs").json()
        self.assertEqual(sorted(m["kind"] for m in j["missing"]), ["bias", "dark", "flat"])
        p = self.c.post("/api/calibration/plan", json={"load": True, "frames": 10}).json()
        rows = p["plan"]["targets"][0]["rows"]
        self.assertEqual(sorted((r["kind"], r["exposure_s"], r["count"]) for r in rows),
                         [("bias", 0.001, 10), ("dark", 60.0, 10)])
        t = p["plan"]["targets"][0]
        self.assertIsNone(t["ra_hours"])                       # no Go To: the mount stays parked
        self.assertFalse(p["plan"]["options"]["cooler_off_at_end"])
        self.assertEqual(p["cooler_c"], -20)
        self.assertEqual(len(p["flats_to_take"]), 1)
        self.assertTrue(p["loaded"])
        self.assertIn("cap", p["dark_way"])          # says how the darks are kept dark (a Dark slot, or the cap)

    def test_the_calibration_start_takes_only_a_darks_and_bias_plan(self):
        """The assistant starts the missing darks and bias without the roof's words; never anything else."""
        self.assertEqual(self.c.post("/api/calibration/start").status_code, 409)          # nothing loaded
        self.c.post("/api/sequence/plan", json={"name": "M 31", "targets": [
            {"name": "M 31", "ra_hours": 0.71, "dec_deg": 41.3,
             "rows": [{"kind": "light", "exposure_s": 60, "count": 2}]}]})
        r = self.c.post("/api/calibration/start")
        self.assertEqual(r.status_code, 409)
        self.assertIn("in the sky", r.json()["detail"])
        self.c.post("/api/calibration/plan", json={"load": True, "frames": 5})
        r = self.c.post("/api/calibration/start")
        self.assertEqual(r.status_code, 409)              # darks and bias are taken parked
        self.assertIn("not parked", r.text)
        real = self.f.mount.status
        self.f.mount.status = lambda: {**real(), "park": {**real()["park"], "parked": True}}   # parked
        r = self.c.post("/api/calibration/start")
        # past the guard: the start itself runs (here it stops at the test rig having no camera)
        self.assertNotIn("darks-and-bias plan", r.text)
        self.assertNotIn("only darks", r.text)
        self.assertTrue(r.status_code == 200 or "camera" in r.json()["detail"], r.text)
        self.c.post("/api/sequence/stop")

    def test_a_loaded_plan_can_be_unloaded(self):
        """The assistant can cancel a loaded darks plan."""
        self.c.post("/api/calibration/plan", json={"load": True})
        self.assertTrue(self.c.get("/api/sequence").json()["plan"]["targets"])
        self.assertEqual(self.c.post("/api/sequence/clear").status_code, 200)
        self.assertEqual(self.c.get("/api/sequence").json()["plan"]["targets"], [])

    def test_notes_are_appended_never_rewritten(self):
        self.c.post("/api/journal/notes", json={"text": "Rotator 85.8 for the mosaics.\n", "author": "you"})
        self.c.post("/api/journal/notes/append", json={"text": "Offset 50 since 17 Nov: darks must match."})
        text = self.c.get("/api/journal/notes").json()["text"]
        self.assertTrue(text.startswith("Rotator 85.8 for the mosaics."))
        self.assertIn(": Offset 50 since 17 Nov: darks must match.", text)
        self.assertEqual(self.c.post("/api/journal/notes/append", json={"text": " "}).status_code, 400)

if __name__ == "__main__":
    unittest.main()
