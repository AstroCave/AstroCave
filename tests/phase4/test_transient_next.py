"""Tests for the next transient changes (tiled ZOGY, weighted stacks, gone spots looked up on the reference
night and worded right, the sorter's readiness, a one-night object still blinked). In AstroCave since 0.13.332.

They go into tests/phase4/test_transient_upgrades.py when the changes go into AstroCave."""
import json, sys, tempfile, unittest
from pathlib import Path

import _path  # noqa: F401,E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from acave_transients import advisor, align, motion, realbogus, search, zogy  # noqa: E402


def _field(seed=1, n=250, shape=(400, 600), fwhm=3.0, sky_noise=3.0, extra=None):
    rng = np.random.default_rng(seed)
    r2 = np.random.default_rng(99)
    img = np.zeros(shape)
    xs, ys, fl = r2.uniform(25, shape[1] - 25, n), r2.uniform(25, shape[0] - 25, n), 10 ** r2.uniform(2.3, 4.3, n)
    for x, y, f in zip(xs, ys, fl):
        img[int(y), int(x)] += f
    for x, y, f in extra or []:
        img[y, x] += f
    img = cv2.GaussianBlur(img, (0, 0), fwhm / 2.3548)
    return (img + rng.normal(0, sky_noise, shape)).astype(np.float32), np.stack([xs, ys, fl], 1)


class TiledZogy(unittest.TestCase):
    def test_same_as_one_size_on_a_uniform_field_and_finds_the_new_star(self):
        R, st = _field(1, shape=(700, 900), fwhm=2.8)
        N, _ = _field(2, shape=(700, 900), fwhm=3.6, extra=[(450, 350, 400.0)])
        mask = np.zeros(R.shape, bool); mask[30:-30, 30:-30] = True
        st = st[np.argsort(-st[:, 2])]
        t = zogy.scorr_tiled(N, R, 3.6, 2.8, mask, st, tile=300, guard=40)
        z = t["scorr"]
        self.assertAlmostEqual(float(np.std(z[mask])), 1.0, delta=0.2)
        self.assertGreater(float(z[345:356, 445:456].max()), 8.0)
        rest = z.copy(); rest[335:366, 435:466] = 0
        self.assertLess(float(rest[mask].max()), 7.0)
        self.assertTrue(any(x["measured"] for x in t["tiles"]), "star shapes measured in the tiles")

    def test_moments_of_a_round_star(self):
        img, st = _field(3, fwhm=3.0, sky_noise=1.0)
        m = zogy.moments(img - align.background(img), st[np.argsort(-st[:, 2])][:40, :2])
        sig2 = (3.0 / 2.3548) ** 2
        self.assertAlmostEqual(m[0], sig2, delta=0.6)
        self.assertAlmostEqual(m[1], sig2, delta=0.6)
        self.assertLess(abs(m[2]), 0.3)


class WeightedStack(unittest.TestCase):
    def test_a_hazy_frame_counts_less(self):
        a, _ = _field(4, sky_noise=3.0)
        b = a * 0.3 + np.random.default_rng(5).normal(0, 3.0, a.shape).astype(np.float32)   # haze: 30 % of the light
        stack = np.stack([a, a + 0.1, a - 0.1, b / 0.3])
        w = np.array([1.0, 1.0, 1.0, 0.09])
        out = align.weighted_clipped_mean(stack, w)
        plain = align.clipped_mean(stack)
        self.assertLess(float(np.std(out - a)), float(np.std(plain - a)))


class GoneSpots(unittest.TestCase):
    def test_a_gone_spot_is_looked_up_among_the_reference_nights_asteroids(self):
        srcs = [{"ra": 10.0, "dec": 1.0, "spots": [{"night": "n2", "kind": "fainter / gone"}]}]
        asked = []

        def skybot(ra, dec, jd, r):
            asked.append(jd)
            return [{"name": "Triberga", "ra": 10.0, "dec": 1.0002, "vmag": 15.1, "class": "MB"}] if jd == 1.0 else []
        L = {"vsx": lambda ra, dec, r: [], "mpe": lambda: [], "skybot": skybot}
        search.identify(srcs, {"n1": 1.0, "n2": 2.0}, "M 77", Path("/nonexistent"), lambda *a: None, L, ref_night="n1")
        self.assertIn(1.0, asked)
        self.assertIs(srcs[0]["identified"], True)
        self.assertEqual(srcs[0]["known"][0]["name"], "Triberga")

    def test_advisor_explains_a_gone_light_with_no_star(self):
        r = {"reference": "2026-11-20", "summary": {}, "nights": {"2026-11-20": {"reference": True}, "2026-11-21": {"searched": True}},
             "sources": [{"rank": 1, "nights": ["2026-11-21"], "identified": False, "gaia": None, "flags": [],
                          "spots": [{"kind": "fainter / gone"}]}]}
        text = " ".join(n["text"] for n in advisor.notes(r)["sources"]["S1"])
        self.assertIn("reference night (2026-11-20)", text)

    def test_one_usable_night_says_nothing_could_be_compared(self):
        r = {"reference": "2026-11-17", "summary": {}, "sources": [],
             "nights": {"2026-11-17": {"reference": True}, "2026-11-21": {"searched": False, "why": "washed out: sky 41x"}}}
        self.assertIn("nothing could be compared", " ".join(n["text"] for n in advisor.notes(r)["next"]))


class SorterReadiness(unittest.TestCase):
    def test_no_score_until_enough_real_labelled_finds(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        root = Path(d.name)
        rng = np.random.default_rng(0)
        for k in range(4):
            ex = realbogus.Examples()
            for i in range(60):
                img = rng.normal(0, 3, (40, 40)).astype(np.float32)
                img[20, 20] += 300.0 if i % 2 == 0 else 60.0
                if i % 2 == 0:
                    img = cv2.GaussianBlur(img, (0, 0), 1.3)
                ex.add(realbogus.features({"x": 20.0, "y": 20.0, "sigma": 7.0}, img, 20.0, 3.0), int(i % 2 == 0), 1.0,
                       why="fake star" if i % 2 == 0 else "pair")
            (root / f"j{k}").mkdir()
            ex.save(root / f"j{k}" / "training.npz", f"T{k}")
        old = realbogus.MODEL_DIR
        realbogus.MODEL_DIR, realbogus._model = root / "m", None
        try:
            rep = realbogus.train(root)
            self.assertFalse(rep["ready"])
            self.assertIsNone(realbogus.score(np.zeros(len(realbogus.SCALARS) + 121, np.float32)))
        finally:
            realbogus.MODEL_DIR, realbogus._model = old, None


class VsxEmptyAnswers(unittest.TestCase):
    """VizieR can answer VSX with an empty table for a while (M 33: 0, where it holds 793)."""

    def test_asked_again_and_not_believed_for_a_wide_field(self):
        from unittest import mock
        calls = []

        def once(ra, dec, r):
            calls.append(1)
            return [] if len(calls) < 3 else [{"name": "V Tri"}]
        with mock.patch.object(search, "_vsx_cone_once", once), mock.patch.object(search.time, "sleep", lambda s: None), \
                mock.patch.object(search, "VSX_LOCAL", False):
            self.assertEqual(search.vsx_cone(23.5, 31.3, 1.7), [{"name": "V Tri"}])
        with mock.patch.object(search, "_vsx_cone_once", lambda *a: []), mock.patch.object(search.time, "sleep", lambda s: None), \
                mock.patch.object(search, "VSX_LOCAL", False):
            with self.assertRaises(RuntimeError):
                search.vsx_cone(23.5, 31.3, 1.7)
            self.assertEqual(search.vsx_cone(23.5, 31.3, 0.1), [])


class Motion(unittest.TestCase):
    """A light moving within its night is followed frame by frame (M 77's Megaira and Triberga)."""

    def test_a_steady_mover_is_fitted_and_a_still_spot_is_not(self):
        from unittest import mock
        R, st = _field(1, sky_noise=2.0)
        tmpl = R - align.background(R)
        frames = {f"f{i}": (2461365.5 + i * 0.001, (300 + 0.8 * i, 200 - 0.3 * i)) for i in range(9)}

        def lum(p):
            t, (x, y) = frames[str(p)]
            img, _ = _field(30 + int(str(p)[1:]), sky_noise=2.0)
            return search_add(img, x, y, 900.0)

        def search_add(img, x, y, f):
            from acave_transients.inject import add
            return add(img, np.array([[x, y]]), np.array([f]), 3.0)
        with mock.patch.object(motion, "_mid_jd", lambda p: frames[str(p)][0]), \
                mock.patch.object(motion.align, "luminance", lum), \
                mock.patch.object(motion.align, "match", lambda a, b: np.array([[1.0, 0, 0], [0, 1.0, 0]])):
            tr = motion.track(list(frames), tmpl, st, 300, 200, lambda x, y: (10.0 + x / 3600, 1.0 - y / 3600), R.shape)
        self.assertTrue(tr["ok"], tr)
        self.assertEqual(tr["points"], 9)
        self.assertGreater(tr["travel_px"], 5)

        still = {f"f{i}": (2461365.5 + i * 0.001, (300, 200)) for i in range(9)}
        frames.clear(); frames.update(still)
        with mock.patch.object(motion, "_mid_jd", lambda p: frames[str(p)][0]), \
                mock.patch.object(motion.align, "luminance", lum), \
                mock.patch.object(motion.align, "match", lambda a, b: np.array([[1.0, 0, 0], [0, 1.0, 0]])):
            tr = motion.track(list(frames), tmpl, st, 300, 200, lambda x, y: (10.0 + x / 3600, 1.0 - y / 3600), R.shape)
        self.assertFalse(tr["ok"], "a spot that does not move is not a track")

class ShiftAndStack(unittest.TestCase):
    """A light marked "possibly moving" (M 106, too faint for a clean path): the frames added up along
    every path a body could take show a faint mover; noise and a steady light are not movers."""

    def cuts(self, flux, vx, vy, n=16, seed=5, still=None):
        from acave_transients.inject import add
        rng = np.random.default_rng(seed)
        C = motion.CUT
        out = []
        for i in range(n):
            img = rng.normal(0.0, 2.0, (2 * C + 1, 2 * C + 1)).astype(np.float32)
            dt = (i - (n - 1) / 2) * 1.5                      # a frame every 1.5 minutes
            if flux:
                img = add(img, np.array([[C + 2 + vx * dt, C - 1 + vy * dt]]), np.array([flux]), 3.0)
            if still:
                img = add(img, np.array([[C + still[0], C + still[1]]]), np.array([still[2]]), 3.0)
            out.append((2461360.5 + i * 1.5 / 1440.0, img))
        return out

    sky = staticmethod(lambda x, y: (182.0 + x * 4.5 / 3600 / np.cos(np.radians(47.0)), 47.0 - y * 4.5 / 3600))

    def test_a_mover_too_faint_for_any_one_frame_is_found_with_its_rate(self):
        r = motion.synthetic(self.cuts(48.0, 0.36, -0.12), 300.0, 200.0, self.sky)   # ~2 sigma a frame
        self.assertTrue(r["moving"], r)
        self.assertGreater(r["sigma"], r["sigma_still"] + 1)
        self.assertAlmostEqual(r["rate_arcsec_min"], np.hypot(0.36, 0.12) * 4.5, delta=0.35)
        self.assertEqual(len(r["positions"]), 3)

    def test_noise_alone_is_not_a_mover(self):
        for seed in (1, 2, 3):
            r = motion.synthetic(self.cuts(0.0, 0, 0, seed=seed), 300.0, 200.0, self.sky)
            self.assertFalse(r["moving"], r)

    def test_a_steady_light_is_not_a_mover(self):
        r = motion.synthetic(self.cuts(0.0, 0, 0, still=(3, -2, 120.0)), 300.0, 200.0, self.sky)
        self.assertFalse(r["moving"], r)
        self.assertIn("steady", r["why"])

    def test_too_few_frames_is_no_answer(self):
        self.assertIsNone(motion.synthetic(self.cuts(48.0, 0.3, 0, n=4), 300.0, 200.0, self.sky))

class CameraFixed(unittest.TestCase):
    """A light that looks like a mover (M 106: 13 sigma "moving 3 arcsec/min" on a night without a matching dark; the light fell
    on one camera pixel in all 8 frames while the picture wandered 5 px, not in a straight line): a warm pixel
    crosses the sky-aligned frames like a mover. Each frame's own alignment tells them apart."""

    DRIFT = [(3.8, 2.2), (4.0, 3.7), (4.1, 4.4), (4.2, 5.4), (4.15, 6.5), (4.4, 7.1), (4.4, 6.3), (4.35, 4.8)]  # as measured

    def Ms(self, drift=None):
        return [(2461360.93 + i * 1.3 / 1440.0, np.array([[1.0, 0, dx], [0, 1.0, dy]])) for i, (dx, dy) in enumerate(drift or self.DRIFT)]

    def test_frames_that_all_fall_on_one_camera_pixel_are_the_cameras(self):
        Ms = self.Ms()
        warm = [(t, 2169.0 + M[0, 2], 944.0 + M[1, 2], 12.0) for t, M in Ms]          # camera pixel (2169, 944)
        rms, travel = motion.on_camera(warm, Ms)
        self.assertLess(rms, 0.05)
        self.assertGreater(travel, 4.0)
        mover = [(t, 2175.0 + 0.6 * i, 946.0 - 0.2 * i, 12.0) for i, (t, M) in enumerate(Ms)]   # a path of its own
        rms, _ = motion.on_camera(mover, Ms)
        self.assertGreater(rms, motion.CAMERA_RMS_PX)

    def cuts(self, Ms, flux, path, seed=4):
        from acave_transients.inject import add
        rng = np.random.default_rng(seed)
        C = motion.CUT
        out = []
        for i, (t, M) in enumerate(Ms):
            img = rng.normal(0.0, 2.0, (2 * C + 1, 2 * C + 1)).astype(np.float32)
            x, y = path(i, M)
            out.append((t, add(img, np.array([[C + x, C + y]]), np.array([flux]), 3.0)))
        return out

    sky = staticmethod(lambda x, y: (184.0 + x / 800.0, 47.0 - y / 800.0))

    def test_a_warm_pixel_riding_a_crooked_drift_is_not_a_mover_however_well_it_adds_up(self):
        Ms = self.Ms()
        mid = Ms[len(Ms) // 2][1]
        cuts = self.cuts(Ms, 110.0, lambda i, M: (M[0, 2] - mid[0, 2], M[1, 2] - mid[1, 2]))
        r = motion.synthetic(cuts, 300.0, 200.0, self.sky, motion.camera_offsets(Ms, 300.0, 200.0))
        self.assertTrue(r["camera_fixed"], r)
        self.assertFalse(r["moving"])
        self.assertIn("warm pixel", r["why"])

    def test_a_real_faint_mover_is_still_found_while_the_picture_drifts(self):
        Ms = self.Ms()
        cuts = self.cuts(Ms, 75.0, lambda i, M: (-4.0 + 1.1 * i, 2.0 - 0.5 * i))
        r = motion.synthetic(cuts, 300.0, 200.0, self.sky, motion.camera_offsets(Ms, 300.0, 200.0))
        self.assertFalse(r["camera_fixed"], r)
        self.assertTrue(r["moving"], r)

    def test_with_no_drift_nothing_is_called_the_cameras(self):
        Ms = self.Ms(drift=[(1.0, 1.0)] * 8)
        still = [(t, 2169.0, 944.0, 12.0) for t, _ in Ms]
        rms, travel = motion.on_camera(still, Ms)
        self.assertLess(travel, motion.CAMERA_MIN_PX)     # nothing moved: the test cannot tell, and says nothing


if __name__ == "__main__":
    unittest.main(verbosity=2)
