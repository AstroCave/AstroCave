"""Live stacking: alignment (shift, rotation, flip), per-pixel mean with kappa-sigma rejection, quality gates."""

from __future__ import annotations

import math
import unittest

import _path  # noqa: F401
import numpy as np
from acave_api import fits
from acave_api.livestack import LiveStack, find_stars, match_transform
from helpers import MountFixture

W, H = 320, 240
RNG = np.random.default_rng(42)
STARS = np.column_stack([RNG.uniform(15, W - 15, 60), RNG.uniform(15, H - 15, 60), RNG.uniform(800, 9000, 60)])


def sky(shift=(0.0, 0.0), rot_deg=0.0, noise=40.0, seed=0, trail=False, flux_scale=1.0, sigma=1.4):
    """A frame of the same star field, moved by `shift` and rotated about the centre."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.full((H, W), 1000.0)
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    for x, y, f in STARS:
        dx, dy = x - W / 2, y - H / 2
        x2, y2 = W / 2 + c * dx - s * dy + shift[0], H / 2 + s * dx + c * dy + shift[1]
        img += f * flux_scale * np.exp(-((xx - x2) ** 2 + (yy - y2) ** 2) / (2 * sigma ** 2))
    if trail:  # a satellite streak across the frame
        img[(np.abs(yy - (0.5 * xx + 20)) < 1.0)] += 20000
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 65535).astype(np.uint16)


class AlignTests(unittest.TestCase):
    def test_finds_the_transform_for_shift_rotation_and_flip(self):
        ref = find_stars(sky().astype(np.float32), 40)
        self.assertGreaterEqual(len(ref), 30)
        for shift, rot in (((7.3, -4.1), 0.0), ((-3.0, 2.0), 1.5), ((0.0, 0.0), 180.0)):
            new = find_stars(sky(shift, rot, seed=1).astype(np.float32), 40)
            m, n, rms = match_transform(ref, new)
            self.assertGreaterEqual(n, 10)
            self.assertLess(rms, 0.5)
            got = math.degrees(math.atan2(m[1, 0], m[0, 0]))
            self.assertAlmostEqual(((got + rot + 180) % 360) - 180, 0.0, delta=0.3)   # undoes the rotation

    def test_star_lists_sharing_a_third_still_match(self):
        """Moonlight reordered the 40 brightest stars; frames 1 and 4 shared only 15 of them."""
        rng = np.random.default_rng(7)
        common = rng.uniform(100, 3000, (15, 2))
        ref = np.vstack([common, rng.uniform(100, 3000, (25, 2))])
        new = np.vstack([common + [0.22, -0.29] + rng.normal(0, 0.05, (15, 2)), rng.uniform(100, 3000, (25, 2))])
        pad = lambda xy: np.column_stack([xy, np.ones(len(xy)), np.full(len(xy), 1.2)])  # noqa: E731
        fit = match_transform(pad(ref), pad(new))
        self.assertIsNotNone(fit)
        m, n, rms = fit
        self.assertGreaterEqual(n, 14)
        self.assertAlmostEqual(m[0, 2], -0.22, delta=0.05)
        self.assertAlmostEqual(m[1, 2], 0.29, delta=0.05)
        self.assertLess(rms, 0.2)
        self.assertIsNone(match_transform(pad(ref), pad(rng.uniform(100, 3000, (40, 2)))))   # unrelated: no match

    def test_undersampled_stars_among_noise_spikes_still_match(self):
        """IC 1831 at 348 mm, binned 2, colour superpixels (9"/px): stars 1-2 px wide and single
        noise spikes looked alike; ranking by the brightest pixel gave each frame different "stars"."""
        def frame(seed, shift):
            img = sky(shift, seed=seed, sigma=0.6, noise=25.0).astype(np.float32)
            rng = np.random.default_rng(seed + 100)
            ys, xs = rng.integers(5, H - 5, 300), rng.integers(5, W - 5, 300)
            img[ys, xs] += rng.uniform(300, 900, 300)                 # lone hot/noise pixels, new ones each frame
            return img
        a, b = find_stars(frame(1, (0, 0)), 40), find_stars(frame(2, (1.5, -0.8)), 40)
        fit = match_transform(a, b)
        self.assertIsNotNone(fit)
        self.assertGreaterEqual(fit[1], 20)
        self.assertLess(fit[2], 0.5)
        self.assertAlmostEqual(fit[0][0, 2], -1.5, delta=0.3)          # undoes the shift


class StackTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.f.cfg.data_dir.mkdir()

        class Cam:
            after_frame = []
        self.ls = LiveStack(self.f.cfg, Cam())
        self.ls.update_settings({"enabled": True})
        self.n = 0

    def tearDown(self):
        self.f.close()

    def add(self, img, target="M 13", seconds=60.0, extra=None):
        self.n += 1
        p = self.f.cfg.data_dir / f"f{self.n}.fit"
        fits.write_image(p, img, extra)
        return self.ls.add(p, target, seconds)

    def test_stacks_dithered_frames_rejects_trails_clouds_and_saves(self):
        shifts = [(0, 0), (3.2, -1.7), (-2.5, 2.2), (1.1, 3.4), (-3.3, -2.8), (2.4, 0.9), (0.6, -3.1), (-1.8, 1.4)]
        for k, sh in enumerate(shifts):
            r = self.add(sky(sh, rot_deg=0.3 * k, seed=k))
            self.assertTrue(r["accepted"], r)
        self.assertEqual(self.ls.state.stacked, 8)
        # noise: a star-free corner of the stack is much smoother than one frame
        one = sky(seed=99).astype(np.float32)[5:35, 5:35].std()
        stack = self.ls.mean[5:35, 5:35, 0].std()
        self.assertLess(stack, one / 2.2)                               # ~sqrt(8) better
        before = self.ls.mean.copy()
        r = self.add(sky((1.0, 1.0), seed=50, trail=True))              # a satellite streak in this frame
        self.assertTrue(r["accepted"])
        marked = int((np.abs(self.ls.mean[..., 0] - before[..., 0]) > 500).sum())
        self.assertEqual(marked, 0)                                     # rejected: the streak left no mark
        r = self.add(sky(seed=60, flux_scale=0.02))                     # clouds: stars almost gone
        self.assertFalse(r["accepted"])
        self.assertEqual(sum(self.ls.state.rejected.values()), 1)
        self.assertTrue(next(iter(self.ls.state.rejected)).startswith("clouds?"))
        out = self.ls.save()
        hdr, data = fits.read_image(self.f.cfg.data_dir / out["path"])
        self.assertEqual(hdr["STACKCNT"], 9)
        self.assertEqual(data.shape, (H, W))
        self.assertTrue(self.ls.status()["state"]["has_preview"])

    def test_strips_give_the_same_stack(self):
        """Frames are aligned and added a strip of rows at a time (memory): the result must not change."""
        from acave_api import livestack
        frames = [sky(sh, rot_deg=0.3 * k, seed=k) for k, sh in enumerate([(0, 0), (3.2, -1.7), (-2.5, 2.2),
                                                                            (1.1, 3.4), (-3.3, -2.8), (2.4, 0.9)])]
        frames.append(sky((1.0, 1.0), seed=50, trail=True))
        results = []
        for rows in (10_000, 7):
            old = livestack.STRIP_ROWS
            livestack.STRIP_ROWS = rows
            try:
                self.ls.reset()
                for f in frames:
                    self.assertTrue(self.add(f)["accepted"])
                results.append(self.ls.mean.copy())
            finally:
                livestack.STRIP_ROWS = old
        np.testing.assert_allclose(results[0], results[1], rtol=1e-6, atol=1e-3)

    def test_low_memory_leaves_the_frame_out(self):
        from unittest import mock
        self.assertTrue(self.add(sky(seed=1))["accepted"])
        with mock.patch("acave_api.livestack.mem_available_mb", return_value=120.0):
            r = self.add(sky((1.0, 0.5), seed=2))
        self.assertFalse(r["accepted"])
        self.assertIn("memory", r["why"])
        self.assertEqual(self.ls.state.stacked, 1)
        self.assertTrue(self.add(sky((0.5, 1.0), seed=3))["accepted"])   # and stacking goes on afterwards

    def test_without_rejection_the_trail_shows(self):
        """The control for the test above: a plain mean keeps the streak."""
        self.ls.update_settings({"kappa": 0})
        for k in range(6):
            self.add(sky((k * 0.7, -k * 0.5), seed=k))
        before = self.ls.mean.copy()
        self.add(sky((1.0, 1.0), seed=50, trail=True))
        self.assertGreater(int((np.abs(self.ls.mean[..., 0] - before[..., 0]) > 500).sum()), 100)

    def test_meridian_flip_frames_join_the_same_stack(self):
        self.add(sky(seed=1))
        r = self.add(sky((2.0, -1.0), rot_deg=180.0, seed=2))
        self.assertTrue(r["accepted"], r)
        self.assertAlmostEqual(abs(r["rotation_deg"]), 180.0, delta=0.5)
        # edges a rotated frame did not cover keep their own count: never darkened
        self.assertEqual(int(self.ls.count.min()), 1)
        self.assertEqual(int(self.ls.count.max()), 2)

    def test_new_target_restarts_and_soft_frames_are_rejected(self):
        self.add(sky(seed=1))
        self.add(sky((1, 1), seed=2))
        r = self.add(sky(seed=3, sigma=3.5))                            # bloated stars: wind or focus
        self.assertFalse(r["accepted"])
        self.assertIn("soft stars", r["why"])
        self.add(sky(seed=4), target="M 92")                            # another target: a fresh stack
        self.assertEqual((self.ls.state.target, self.ls.state.stacked), ("M 92", 1))
        self.ls.reset()
        self.assertEqual(self.ls.state.stacked, 0)

    def test_colour_frames(self):
        raw = sky(seed=1)
        r = self.add(raw, extra={"BAYERPAT": ("RGGB", "")})
        self.assertTrue(r["accepted"])
        self.assertEqual(self.ls.mean.shape, (H // 2, W // 2, 3))       # superpixels: R, G, B


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"

    def tearDown(self):
        self.f.close()

    def test_api_and_autorun_frames_feed_the_stack(self):
        from acave_api.app import create_app
        from acave_api.camera import Capture
        from fastapi.testclient import TestClient
        from helpers import wait
        app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        c = TestClient(app)
        h = {"Authorization": "Bearer " + self.f.cfg.token} if getattr(self.f.cfg, "token", None) else {}
        self.assertEqual(c.post("/api/livestack/save", headers=h).status_code, 400)     # nothing yet
        self.assertEqual(c.get("/api/livestack/preview.jpg", headers=h).status_code, 404)
        self.assertEqual(c.post("/api/livestack/settings", json={"kappa": 99}, headers=h).status_code, 400)
        self.assertTrue(c.post("/api/livestack/settings", json={"enabled": True}, headers=h).json()["enabled"])
        cam, live = app.state.services["camera"], app.state.services["livestack"]
        for k in range(2):                                  # what the camera does after each Autorun light
            rel = f"Autorun/Light/M 13/f{k}.fit"
            (live.data_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            fits.write_image(live.data_dir / rel, sky((k * 2.0, 1.0), seed=k))
            for hook in cam.after_frame:
                hook("cam", Capture(path=rel, target="M 13", seconds=30.0, save="autorun"))
            wait(lambda k=k: live.state.stacked == k + 1, timeout=20, what="frame stacked")
        st = c.get("/api/status", headers=h).json()["livestack"]
        self.assertEqual((st["stacked"], st["enabled"], st["total_exposure_s"]), (2, True, 60.0))
        self.assertEqual(c.get("/api/livestack/preview.jpg", headers=h).status_code, 200)
        self.assertIn("Live/M 13/", c.post("/api/livestack/save", headers=h).json()["path"])
        self.assertEqual(c.post("/api/livestack/reset", headers=h).json()["state"]["stacked"], 0)


if __name__ == "__main__":
    unittest.main()
