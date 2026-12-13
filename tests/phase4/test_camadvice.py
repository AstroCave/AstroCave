"""Best camera settings: the gain against the sensor's modes, read noise and black clipping measured from two
shortest frames, an offset suggested when the black level clips, and exposure judged against the read noise."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_api import camadvice, fits
from acave_api.camadvice import CameraAdvisor, CameraSettings, exposure_check, gain_advice, suggest_offset, with_margin
from acave_api.camera import Capture
from acave_devices.errors import ConfigError

DEV = "ZWO CCD ASI2600MC Pro"


class FakeCamera:
    """A sensor whose black level is 8 ADU per offset step, with 12 ADU of read noise, clipped at 0."""

    def __init__(self, folder: Path, offset: int = 1):
        self.data_dir, self.gain, self.offset, self.kind = folder, 100, offset, "light"
        self.capture = Capture()
        self.rng = np.random.default_rng(1)
        self.shots = 0

    def status(self):
        return {"device": DEV, "connected": True, "gain": float(self.gain), "offset": float(self.offset),
                "binning": 2.0, "temperature_c": -10.0, "sensor": {"bayer": None}}

    @contextmanager
    def exclusive(self, timeout=0.0):
        yield DEV

    def set_controls(self, dev, gain, offset):
        self.controls_only = getattr(self, "controls_only", 0) + 1
        if gain is not None:
            self.gain = gain
        if offset is not None:
            self.offset = offset

    def configure(self, dev, kind, gain, offset, binning):
        self.kind = kind
        if gain is not None:
            self.gain = gain
        if offset is not None:
            self.offset = offset

    def frame(self, dev, cap, index, keep=False):
        self.shots += 1
        img = np.clip(np.rint(8.0 * self.offset + self.rng.normal(0, 12.0, (256, 256))), 0, 65535)
        p = self.data_dir / f"shot{self.shots}.fit"
        fits.write_image(p, img.astype(np.uint16), {"GAIN": (self.gain, ""), "OFFSET": (self.offset, "")})
        cap.path = str(p)


class GainTests(unittest.TestCase):
    def test_the_2600_switch_at_100(self):
        self.assertEqual(gain_advice(DEV, 100)["level"], "ok")
        self.assertEqual(gain_advice(DEV, 0)["level"], "ok")
        a = gain_advice(DEV, 90)                       # the low mode's read noise, part of its range gone
        self.assertEqual(a["level"], "warn")
        self.assertIn("100", a["verdict"])
        self.assertEqual([s["gain"] for s in a["suggest"]], [100, 0])
        self.assertEqual(gain_advice(DEV, 450)["level"], "warn")

    def test_other_cameras(self):
        self.assertEqual(gain_advice("ZWO CCD ASI2400MC Pro", 139)["level"], "warn")
        self.assertEqual(gain_advice("ZWO CCD ASI585MC Pro", 200)["hcg"], 200)
        self.assertEqual(gain_advice("ZWO CCD ASI183MM Pro", 111)["unity"], 111)
        u = gain_advice("ZWO CCD ASI120MM-S", 50)       # not in the table: no guessed number
        self.assertFalse(u["known"])
        self.assertEqual((u["hcg"], u["suggest"]), (None, []))


class NoiseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_clipping_black_level_gets_an_offset(self):
        """An ASI2600MC Pro at offset 1: 0.014 % of a frame's pixels at 0."""
        cam = FakeCamera(self.folder, offset=1)
        adv = CameraAdvisor(cam, self.folder)
        adv.measure(wait=True)
        st = adv.status()
        self.assertEqual(st["run"]["state"], "done", st["run"])
        n = st["noise"]
        self.assertEqual(n["level"], "bad")
        self.assertGreater(n["black_clipped_pct"], 10)
        self.assertAlmostEqual(n["read_noise_adu"], 12.0, delta=1.0)     # measured above the clipping
        self.assertEqual(n["suggest_offset"], 12)                          # 8 x 12 ADU clear of 0, 8 ADU a step
        self.assertEqual(cam.offset, 1)                                    # put back: changing it is a person's call
        self.assertEqual(cam.kind, "light")
        self.assertEqual(list(self.folder.glob("shot*.fit")), [])         # nothing kept
        again = CameraAdvisor(cam, self.folder)                            # kept across restarts
        self.assertEqual(again.status()["noise"]["suggest_offset"], 12)

    def test_a_clear_black_level(self):
        cam = FakeCamera(self.folder, offset=20)
        adv = CameraAdvisor(cam, self.folder)
        adv.measure(wait=True)
        n = adv.status()["noise"]
        self.assertEqual((n["level"], n["suggest_offset"], n["black_clipped_pct"]), ("ok", None, 0.0))
        self.assertAlmostEqual(n["black_level_adu"], 160, delta=2)
        self.assertEqual(cam.shots, 2)

    def test_suggest_offset_line(self):
        self.assertEqual(suggest_offset([(16, 128.0), (31, 248.0)], 12.0), 12)
        self.assertIsNone(suggest_offset([(16, 128.0)], 12.0))
        self.assertIsNone(suggest_offset([(16, 128.0), (31, 120.0)], 12.0))

    def test_apply(self):
        cam = FakeCamera(self.folder)
        adv = CameraAdvisor(cam, self.folder)
        adv.apply(offset=12)
        self.assertEqual((cam.offset, cam.gain), (12, 100))
        with self.assertRaises(ConfigError):
            adv.apply()


class ExposureTests(unittest.TestCase):
    def frame(self, sky_sigma, rn=10.0, level=500.0):
        rng = np.random.default_rng(2)
        sd = np.sqrt(sky_sigma ** 2 + rn ** 2)
        return np.clip(np.rint(rng.normal(level, sd, (512, 512))), 0, 65535).astype(np.uint16)

    def test_read_noise_limited_gives_the_exposure_that_is_not(self):
        out = exposure_check(self.frame(20.0), None, 60.0, 10.0, 450.0)  # sky variance 4x the read noise's
        self.assertEqual(out["level"], "warn")
        self.assertAlmostEqual(out["sky_ratio"], 4.0, delta=0.4)
        self.assertAlmostEqual(out["sky_limited_s"], 150.0, delta=15.0)  # 60 s x 10 / 4
        self.assertAlmostEqual(out["sky_adu"], 50.0, delta=1.0)

    def test_sky_limited(self):
        out = exposure_check(self.frame(40.0), None, 180.0, 10.0, None)   # 16x
        self.assertEqual(out["level"], "ok")
        self.assertLess(out["sky_limited_s"], 180.0)

    def test_black_clipping_and_no_read_noise_yet(self):
        img = self.frame(20.0, level=20.0)
        self.assertEqual(exposure_check(img, None, 60.0, 10.0, None)["level"], "bad")
        self.assertIn("measure", exposure_check(self.frame(20.0), None, 60.0, None, None)["verdict"])

    def test_colour_frames_use_one_green_plane(self):
        img = np.zeros((4, 4), np.uint16)
        img[0::2, 1::2] = 7
        self.assertTrue((camadvice.green_plane(img, "RGGB") == 7).all())
        self.assertTrue((camadvice.green_plane(img, "GRBG") == 0).all())
        self.assertIs(camadvice.green_plane(img, None), img)

    def test_check_a_saved_frame_with_its_measured_noise(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            cam = FakeCamera(folder)
            adv = CameraAdvisor(cam, folder)
            adv.noise[adv.key(DEV, 100, 50, 2)] = {"read_noise_adu": 10.0, "black_level_adu": 450.0}
            (folder / "Autorun").mkdir()
            fits.write_image(folder / "Autorun" / "Light_x.fit", self.frame(20.0),
                             {"INSTRUME": (DEV, ""), "GAIN": (100, ""), "OFFSET": (50, ""), "XBINNING": (2, ""),
                              "EXPTIME": (60.0, "")})
            cam.capture = Capture("a", "done", "light", 60.0, "autorun", "x", path="Autorun/Light_x.fit", saved=1)
            out = adv.check_last()
            self.assertEqual((out["level"], out["file"]), ("warn", "Light_x.fit"))
            self.assertEqual(adv.status()["last_check"]["sky_limited_s"], out["sky_limited_s"])


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.cam = FakeCamera(self.folder, offset=1)
        self.adv = CameraAdvisor(self.cam, self.folder)
        self.masters = [{"kind": "dark", "camera": DEV, "gain": 100.0, "offset": 1.0}]
        self.cs = CameraSettings({"main_camera": self.cam}, self.adv, self.folder, lambda: self.masters)

    def tearDown(self):
        self.tmp.cleanup()

    def test_recommended_values_from_the_table_and_the_measurement(self):
        rec = self.cs.status()["main_camera"]["recommended"]
        self.assertEqual((rec["gain"], rec["offset"]), (100, None))      # not measured yet: no offset guessed
        self.adv.measure(wait=True)                                        # clips at 1: minimum 12
        rec = self.cs.status()["main_camera"]["recommended"]
        self.assertEqual((rec["gain"], rec["offset"]), (100, 20))         # 12 + margin, rounded up to 5
        self.assertEqual(with_margin(4), 10)

    def test_the_guide_camera_is_set_while_phd2_has_it_and_kept(self):
        """AstroCave must not say "set it in PHD2": PHD2 has no window anyone can reach."""
        guide = FakeCamera(self.folder, offset=0)
        guide.gain = 0
        guide.blocked_by = lambda: "PHD2 is running"
        guide.exclusive = lambda timeout=0.0: self.fail("PHD2's exposures are not to be interrupted")
        cs = CameraSettings({"main_camera": self.cam, "guide_camera": guide}, self.adv, self.folder, list)
        out = cs.set("guide_camera", 50, 10, confirm=True)
        self.assertTrue(out["applied"])
        self.assertEqual((guide.gain, guide.offset, guide.controls_only), (50, 10, 1))
        guide.gain, guide.offset = 0, 0          # PHD2 connects the camera again and sets its profile's gain
        cs.guide_step()
        self.assertEqual((guide.gain, guide.offset), (50, 10))
        guide.blocked_by = lambda: ""            # PHD2 gone: a Skyline Scan may set its own
        guide.gain = 20
        cs.guide_step()
        self.assertEqual(guide.gain, 20)

    def test_warnings_need_a_confirm_then_the_default_is_kept_and_put_back(self):
        self.adv.measure(wait=True)
        out = self.cs.set("main_camera", 90, 5)
        self.assertFalse(out["applied"])
        text = " ".join(out["warnings"])
        self.assertIn("just below the switch", text)                       # gain 90 on a 2600
        self.assertIn("below the measured minimum", text)                  # offset 5 < 12
        self.assertEqual((self.cam.gain, self.cam.offset), (100, 1))       # nothing changed yet
        out = self.cs.set("main_camera", 100, 20)
        self.assertFalse(out["applied"])
        self.assertIn("darks/bias are at gain 100 offset 1", " ".join(out["warnings"]))
        out = self.cs.set("main_camera", 100, 20, confirm=True)
        self.assertTrue(out["applied"])
        self.assertEqual((self.cam.gain, self.cam.offset), (100, 20))
        self.cs.step()                                                      # connected: matches the default
        self.cam.offset = 1                                                 # the camera reconnects with its own
        self.cs._was_connected["main_camera"] = ""                          # noqa: SLF001
        CameraSettings({"main_camera": self.cam}, self.adv, self.folder).step()   # kept across restarts
        self.assertEqual(self.cam.offset, 20)


if __name__ == "__main__":
    unittest.main()
