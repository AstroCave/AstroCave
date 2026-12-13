"""The Sun's sharpening measured from the stack (solarsharp.py).

3: sigma from the limb's edge; 4: guards at the limb (dark rings, the sky lifted); 8: rounds from the stack's noise.
"""
import unittest

import numpy as np
from scipy import ndimage as nd

import _path  # noqa: F401
from acave_api import mpstack, solarsharp


def disc(blur=2.0, noise=0.0, size=256, r=90, seed=0, sky=0.02):
    """A limb-darkened disc on a faint sky, blurred by a Gaussian of ``blur`` px, with pixel noise (share of the disc)."""
    yy, xx = np.indices((size, size)).astype(np.float64)
    rr = np.hypot(xx - size / 2 + 3.3, yy - size / 2 - 1.7)
    mu = np.sqrt(np.clip(1 - (rr / r) ** 2, 0, 1))
    img = np.where(rr < r, 1 - 0.6 * (1 - mu), 0.0) + sky
    img = nd.gaussian_filter(img, blur) if blur > 0 else img
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return img.astype(np.float32)


class LimbSigma(unittest.TestCase):
    def test_the_blur_is_measured_from_the_limb(self):
        for blur in (1.2, 2.0, 3.0):
            m = solarsharp.measure_limb(disc(blur, noise=0.002))
            self.assertIsNotNone(m)
            # limb darkening steepens the very edge: the measurement sits a little above the true blur, never far
            self.assertAlmostEqual(m["sigma"], blur, delta=0.25 + 0.1 * blur, msg=f"blur {blur}")
            self.assertGreater(m["angles"], 100)
            self.assertAlmostEqual(m["r"], 90, delta=1.5)

    def test_no_limb_no_measurement(self):
        rng = np.random.default_rng(1)
        self.assertIsNone(solarsharp.measure_limb(1000 + rng.normal(0, 5, (200, 200)).astype(np.float32)))
        spot = np.full((200, 200), 1000.0, np.float32)
        spot[90:110, 90:110] = 300   # a spot box: a dark spot, no limb
        self.assertIsNone(solarsharp.measure_limb(nd.gaussian_filter(spot, 1.5)))

    def test_a_disc_cut_by_the_frame_still_fits(self):
        whole = disc(2.0, noise=0.002, size=256)
        cut = whole[:, 60:]   # the left part of the disc outside the frame
        g, gc = solarsharp.disk_geometry(whole), solarsharp.disk_geometry(cut)
        self.assertIsNotNone(gc)
        self.assertAlmostEqual(gc[2], g[2], delta=1.5)
        self.assertAlmostEqual(gc[0] + 60, g[0], delta=1.5)
        m = solarsharp.measure_limb(cut)
        self.assertAlmostEqual(m["sigma"], 2.0, delta=0.45)


class Guards(unittest.TestCase):
    def test_over_sharpening_is_stopped_and_the_last_good_round_kept(self):
        img = disc(1.0, noise=0.003)
        limb = solarsharp.measure_limb(img)
        guard = solarsharp.LimbGuard(img, limb)
        out, kept, why = solarsharp.deconvolve(img, 3.0, 60, check=guard)   # far too wide a blur: rings
        self.assertLess(kept, 60)
        self.assertTrue(why)
        self.assertEqual(guard.reason(guard.measure(out)), "")   # what is kept passes

    def test_a_gentle_sharpening_passes(self):
        img = disc(2.0, noise=0.002)
        guard = solarsharp.LimbGuard(img, solarsharp.measure_limb(img))
        _out, kept, why = solarsharp.deconvolve(img, 1.0, 10, check=guard)
        self.assertEqual((kept, why), (10, ""))

    def test_an_8_bit_sky_with_no_noise_still_has_a_noise_floor(self):
        img = disc(1.6)   # noise-free: the sky one flat number, as an 8-bit stack's can be
        guard = solarsharp.LimbGuard(img, solarsharp.measure_limb(img))
        self.assertGreater(guard.noise, 0)
        self.assertAlmostEqual(guard.noise, 0.0005 * guard.amp, delta=1e-6)

    def test_without_a_check_the_old_result(self):
        img = disc(1.6)
        a = solarsharp.deconvolve(img, 1.6, 10)
        b, kept, why = solarsharp.deconvolve(img, 1.6, 10, check=lambda est, k: "")
        np.testing.assert_array_equal(a, b)
        self.assertEqual((kept, why), (10, ""))


class RoundsFromData(unittest.TestCase):
    def test_a_noisier_stack_gets_fewer_rounds(self):
        mask = np.ones((128, 128), bool)
        rng = np.random.default_rng(2)
        quiet = rng.normal(0, 0.0005, (128, 128))
        noisy = rng.normal(0, 0.002, (128, 128))
        nq, _ = solarsharp.rounds_from_data(1.6, 40, 1.0, 0.0005, quiet, mask)
        nn, _ = solarsharp.rounds_from_data(1.6, 40, 1.0, 0.002, noisy, mask)
        self.assertGreater(nq, nn)
        self.assertGreaterEqual(nn, solarsharp.ROUNDS_MIN)
        self.assertLessEqual(nq, 40)

    def test_a_wider_blur_lifts_the_grain_more_slowly_so_more_rounds(self):
        # per round, RL with a wide Gaussian reaches the finest scales more slowly (measured on real solar stacks)
        mask = np.ones((128, 128), bool)
        noise = np.random.default_rng(3).normal(0, 0.0008, (128, 128))
        n_narrow, t_narrow = solarsharp.rounds_from_data(1.2, 60, 1.0, 0.0008, noise, mask)
        n_wide, t_wide = solarsharp.rounds_from_data(2.5, 60, 1.0, 0.0008, noise, mask)
        self.assertGreaterEqual(n_wide, n_narrow)
        self.assertLess(t_wide[4][1], t_narrow[4][1])

    def test_the_noise_image_has_the_stacks_spread(self):
        rng = np.random.default_rng(4)
        frames = rng.normal(100, 8, (16, 64, 64)).astype(np.float32)
        d = mpstack._half_diff(list(frames))
        self.assertAlmostEqual(float(d.std()), 8 / 4, delta=0.15)       # sigma / sqrt(16)
        self.assertAlmostEqual(float(frames.mean(axis=0).std()), 2.0, delta=0.15)


class NoiseImages(unittest.TestCase):
    def test_both_stacks_give_their_noise_image(self):
        import tempfile
        from datetime import datetime, timezone
        from pathlib import Path
        from acave_api import sunreport
        from test_sunreport import sun, write_ser
        d = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(6)
        frames = [np.clip(sun().astype(np.float32) + rng.normal(0, 40, sun().shape), 0, 65535).astype(np.uint16)
                  for _ in range(12)]
        t0 = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)
        spot = d / "spot_a.ser"
        write_ser(spot, frames, t0)
        img, _t, used, n, noise = sunreport.stack(spot, with_noise=True)
        self.assertEqual(noise.shape, img.shape)
        self.assertEqual(len(sunreport.stack(spot)), 4)   # without: as before
        # the noise image's spread is the frames' noise over the frames used (not the Sun's detail)
        self.assertAlmostEqual(float(np.std(noise[20:-20, 20:-20])), 40 / np.sqrt(used), delta=0.35 * 40 / np.sqrt(used))
        whole = d / "sun_a.ser"
        write_ser(whole, frames, t0)
        r = mpstack.stack(whole, with_noise=True)
        self.assertEqual(len(r), 4)
        self.assertEqual(r[3].shape, r[0].shape)
        self.assertEqual(len(mpstack.stack(whole)), 3)


class Sharpen(unittest.TestCase):
    def test_the_defaults_after_the_3_dec_lab(self):
        # side-by-side TIFs favoured the older look: gentler rounds off by default
        self.assertEqual(solarsharp.AUTO, {"limb_sigma": False, "guards": True, "data_rounds": False})

    def test_all_off_is_the_old_fixed_sharpening(self):
        img = disc(1.6, noise=0.002)
        out, info = solarsharp.sharpen(img, "strong", auto={"limb_sigma": False, "guards": False,
                                                            "data_rounds": False})
        np.testing.assert_array_equal(out, solarsharp.deconvolve(img, 1.6, 25))
        self.assertEqual((info["sigma"], info["rounds"], info["sigma_from"]), (1.6, 25, "fixed"))

    def test_the_limb_sets_sigma_and_the_reason_is_recorded(self):
        img = disc(2.2, noise=0.002)
        _out, info = solarsharp.sharpen(img, "strong", auto={"limb_sigma": True, "guards": True,
                                                             "data_rounds": False})
        self.assertAlmostEqual(info["sigma"], 2.2, delta=0.5)
        self.assertIn("the limb", info["sigma_from"])
        self.assertTrue(info["guard"])
        self.assertIn("sigma", solarsharp.describe(info))

    def test_data_rounds_when_switched_on_are_only_ever_gentler(self):
        img = disc(1.6, noise=0.0002)    # a deep, quiet stack: the budget would allow far more rounds
        quiet = np.random.default_rng(7).normal(0, 0.00005, img.shape).astype(np.float32)
        no_guard = {"guards": False, "data_rounds": True}   # on for this test (off by default); the
        # synthetic disc's perfect edge rings at once (the guards have their own tests)
        _o, info = solarsharp.sharpen(img, "strong", noise=quiet, frames=150, auto=no_guard)
        self.assertEqual(info["rounds"], 25)
        _o, info = solarsharp.sharpen(img, "strong", noise=quiet, frames=150, auto={**no_guard, "rounds_max_x": 1.6})
        self.assertEqual(info["rounds"], 40)
        noisy = np.random.default_rng(8).normal(0, 0.003, img.shape).astype(np.float32)
        _o, info = solarsharp.sharpen(img, "strong", noise=noisy, frames=3, auto=no_guard)
        self.assertLess(info["rounds"], 25)
        self.assertIn("3 frames", info["rounds_from"])

    def test_a_spot_box_falls_back_to_the_fixed_sigma(self):
        spot = np.full((160, 160), 1000.0, np.float32)
        spot[70:90, 70:90] = 300
        img = nd.gaussian_filter(spot, 1.5) + np.random.default_rng(5).normal(0, 2, spot.shape).astype(np.float32)
        _out, info = solarsharp.sharpen(img, "gentle", auto={"limb_sigma": True, "guards": True, "data_rounds": True})
        self.assertEqual(info["sigma"], 1.2)
        self.assertIn("no limb", info["sigma_from"])
        self.assertIn("no limb", info["guard"])
        self.assertIn("estimated", info["rounds_from"])


if __name__ == "__main__":
    unittest.main()


class Companion(unittest.TestCase):
    """The processing companion runs the rig's own code (processing/acave_processing/rigstack.py): the new sharpening
    when the rig's code has it, the fixed strength with an older rig's code."""

    def setUp(self):
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[2] / "processing"
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from acave_processing import rigstack
        self.rs = rigstack

    def test_the_noise_image_when_the_stack_gives_one(self):
        img = np.ones((4, 4), np.float32)
        new_mp = lambda ser, with_noise=False, **kw: (img, 7, 300, img * 0) if with_noise else (img, 7, 300)  # noqa: E731
        old_mp = lambda ser, **kw: (img, 7, 300)  # noqa: E731
        new_sr = lambda ser, with_noise=False: (img, None, 9, 3000, img * 0) if with_noise else (img, None, 9, 3000)  # noqa: E731
        old_sr = lambda ser: (img, None, 9, 3000)  # noqa: E731
        self.assertEqual(self.rs._stack_with_noise(new_mp, "x", True)[1:3], (7, 300))
        self.assertIsNotNone(self.rs._stack_with_noise(new_mp, "x", True)[3])
        self.assertIsNone(self.rs._stack_with_noise(old_mp, "x", True)[3])
        self.assertEqual(self.rs._stack_with_noise(new_sr, "x", False)[1:3], (9, 3000))
        self.assertIsNotNone(self.rs._stack_with_noise(new_sr, "x", False)[3])
        self.assertIsNone(self.rs._stack_with_noise(old_sr, "x", False)[3])

    def test_the_rigs_sharpening_is_used(self):
        img = disc(1.6, noise=0.002)
        sharp, how = self.rs._sharpen(solarsharp, img, "strong", None, 15, None)
        self.assertIn("sharpened: sigma", how)
        old = type("OldRig", (), {"STRENGTHS": solarsharp.STRENGTHS, "deconvolve": staticmethod(solarsharp.deconvolve)})
        sharp, how = self.rs._sharpen(old, img, "strong", None, 15, None)
        self.assertEqual(how, "")
        np.testing.assert_array_equal(sharp, solarsharp.deconvolve(img, 1.6, 25))
