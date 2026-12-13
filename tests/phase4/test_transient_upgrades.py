"""Five search upgrades: the Moon check and dithering on survey nights, night quality (a washed-out
night is never the reference), ZOGY proper subtraction, fake-star injection, the single-frame check, the advisor's
notes and the real-or-false sorter. Synthetic fields only (the real nights are checked by hand on the processing computer)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import _path  # noqa: F401
import numpy as np

from acave_api.trsurvey import Survey

try:
    import cv2
    from acave_transients import advisor, inject, quality, realbogus, search, zogy
    HAVE = True
except ImportError:   # the Pi's test run: the engine's libraries live on the processing computer only
    HAVE = False

SITE = (40.0, -86.0)


class MoonAndDither(unittest.TestCase):
    """M 74 with the Moon 3.6 deg away and 90 % lit."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.s = Survey(Path(self.d.name), lambda: SITE, None, None, clock=lambda: datetime(2026, 11, 22, tzinfo=timezone.utc).timestamp())
        self.s.put({"name": "M 74", "ra_hours": 1.6116, "dec_deg": 15.7836, "enabled": True, "frames": 10, "exposure_s": 60})
        self.a, self.b = datetime(2026, 11, 22, 0, 0, tzinfo=timezone.utc), datetime(2026, 11, 22, 6, 0, tzinfo=timezone.utc)

    def test_kept_away_from_a_bright_moon(self):
        got = self.s.tonight(self.a, self.b)
        self.assertNotIn("M 74", [x["name"] for x in got["schedule"]])
        why = next(x["why"] for x in got["skipped"] if x["name"] == "M 74")
        self.assertIn("Moon", why)

    def test_the_check_can_be_turned_off_and_dithering_goes_in_the_plan(self):
        self.s.update_settings({"moon_check": False, "dither_every": 2, "dither_px": 12})
        got = self.s.tonight(self.a, self.b)
        self.assertIn("M 74", [x["name"] for x in got["schedule"]])
        o = got["plan"]["options"]
        self.assertEqual((o["dither_every"], o["dither_px"]), (2, 12.0))

    def test_moon_near_is_quiet_when_the_moon_is_far_or_down(self):
        t = self.s.targets[0]
        far = datetime(2026, 12, 9, 2, 0, tzinfo=timezone.utc)   # a thin old Moon, far from M 74
        self.assertEqual(Survey.moon_near(t, far, *SITE), "")


def _field(seed=1, n=250, shape=(400, 600), fwhm=3.0, sky_noise=3.0, extra=None):
    rng = np.random.default_rng(seed)
    r2 = np.random.default_rng(99)
    img = np.zeros(shape)
    xs, ys, fl = r2.uniform(25, shape[1] - 25, n), r2.uniform(25, shape[0] - 25, n), 10 ** r2.uniform(2.3, 4.3, n)
    for x, y, f in zip(xs, ys, fl):
        img[int(y), int(x)] += f
    if extra:
        for x, y, f in extra:
            img[y, x] += f
    img = cv2.GaussianBlur(img, (0, 0), fwhm / 2.3548)
    return (img + rng.normal(0, sky_noise, shape)).astype(np.float32), np.stack([xs, ys, fl], 1)


@unittest.skipUnless(HAVE, "the transient engine's libraries are on the processing computer")
class Zogy(unittest.TestCase):
    def test_a_new_star_stands_out_and_the_noise_scatters_by_one(self):
        R, st = _field(1, fwhm=2.8)
        N, _ = _field(2, fwhm=4.0, extra=[(300, 200, 400.0)])
        mask = np.zeros(R.shape, bool); mask[25:-25, 25:-25] = True
        z = zogy.scorr(N, R, 4.0, 2.8, mask, st)["scorr"]
        self.assertAlmostEqual(float(np.std(z[mask])), 1.0, delta=0.15)
        self.assertGreater(float(z[195:206, 295:306].max()), 8.0)
        rest = z.copy(); rest[185:216, 285:316] = 0
        self.assertLess(float(rest[mask].max()), 6.0, "steady stars under different seeing leave no find")


@unittest.skipUnless(HAVE, "the transient engine's libraries are on the processing computer")
class Injection(unittest.TestCase):
    def test_bright_fakes_found_faint_ones_not_and_a_limit_between(self):
        R, _ = _field(1)
        N, _ = _field(2)
        H1, _ = _field(3, sky_noise=3.0 * 2 ** 0.5)
        H2, _ = _field(4, sky_noise=3.0 * 2 ** 0.5)
        mask = np.zeros(R.shape, bool); mask[30:-30, 30:-30] = True
        C = {"im": N, "ref": R, "h1": H1, "h2": H2, "mask": mask, "trend": (0.0, 0.0), "fwhm": 3.0, "fwhm_ref": 3.0,
             "im0": N, "ref0": R}
        old = (inject.LEVELS, inject.PER_LEVEL, inject.SPACING)
        inject.LEVELS, inject.PER_LEVEL, inject.SPACING = (3.0, 6.0, 12.0, 25.0), 12, 30
        try:
            r = inject.run(C, search.find, zp=25.0)
        finally:
            inject.LEVELS, inject.PER_LEVEL, inject.SPACING = old
        lv = {l["sigma"]: l["found"] / max(l["of"], 1) for l in r["levels"]}
        self.assertGreaterEqual(lv[25.0], 0.8)
        self.assertLessEqual(lv[3.0], 0.3)
        self.assertIsNotNone(r["limit_sigma"])
        self.assertTrue(3.0 < r["limit_sigma"] < 25.0)
        self.assertIsNotNone(r["limit_mag"])
        self.assertTrue(r["matched"], "found fakes are kept as real examples")


@unittest.skipUnless(HAVE, "the transient engine's libraries are on the processing computer")
class NightQuality(unittest.TestCase):
    def test_a_moonlit_night_is_washed_out(self):
        class F:
            def __init__(self, p): self.path, self.exptime_s = p, 60.0

        class Nt:
            def __init__(self, n, jd): self.frames, self.mid_jd = [F(Path("/nonexistent.fit"))] * n, jd
        good, _ = _field(1, sky_noise=3.0)
        washed = good * 0.2 + 9000.0 + np.random.default_rng(5).normal(0, 60, good.shape).astype(np.float32)
        q = quality.measure({"a": {"full": good + 700}, "b": {"full": washed}},
                            {"a": Nt(10, 2461362.5), "b": Nt(4, 2461366.57)}, 24.17, 15.78)
        self.assertFalse(q["a"]["washed"])
        self.assertTrue(q["b"]["washed"])
        self.assertIn("brighter", q["b"]["why"])
        self.assertTrue(q["b"]["thin"])
        self.assertLess(q["b"]["moon"]["sep_deg"], 10, "the Moon was 3.6 deg from M 74")


@unittest.skipUnless(HAVE, "the transient engine's libraries are on the processing computer")
class Advisor(unittest.TestCase):
    def test_notes_name_the_washed_night_the_stack_only_find_and_what_to_do(self):
        r = {"reference": "2026-11-17", "summary": {"known": 0, "unidentified": 1},
             "nights": {"2026-11-17": {"reference": True, "frames": "7x60s"},
                        "2026-11-21": {"searched": False, "why": "washed out: sky 14x brighter than the darkest night"},
                        "2026-11-19": {"searched": True, "frames": "10x60s", "limit": {"limit_mag": 17.2}}},
             "sources": [{"rank": 1, "nights": ["2026-11-19"], "identified": False, "gaia": None, "flags": [],
                          "frames_check": {"verdict": "not in any single frame", "seen": 0, "of": 10}, "real_score": 0.1}]}
        a = advisor.notes(r)
        text = " ".join(n["text"] for n in a["nights"] + a["next"] + a["sources"]["S1"])
        self.assertIn("washed out", text)
        self.assertIn("Single frames: not in any", text)
        self.assertIn("looks false", text)
        self.assertIn("one night only", text)
        self.assertIn("Nothing to report", text)
        self.assertIn("Advisor notes", advisor.html_box(a, str))


@unittest.skipUnless(HAVE, "the transient engine's libraries are on the processing computer")
class Sorter(unittest.TestCase):
    def test_learns_star_shapes_from_noise_peaks_and_scores(self):
        rng = np.random.default_rng(0)
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        root = Path(d.name)
        for k, t in enumerate(("A", "B", "C", "D")):
            ex = realbogus.Examples()
            for i in range(80):
                img = rng.normal(0, 3, (60, 60)).astype(np.float32)
                real = i % 2 == 0
                if real:
                    img[30, 30] += 300.0
                    img = cv2.GaussianBlur(img, (0, 0), 1.3) * 1.0
                else:
                    img[30, 30] += 60.0   # a sharp lone pixel: a hot pixel, not a star
                spot = {"x": 30.0, "y": 30.0, "sigma": 7.0, "half_sigma": [4.0, 4.0] if real else [7.0, 0.5]}
                ex.add(realbogus.features(spot, img, 20.0, 3.0), int(real), 1.0, why="known" if real else "set aside")
            (root / f"job{k}").mkdir()
            ex.save(root / f"job{k}" / "training.npz", t)
        old = realbogus.MODEL_DIR
        realbogus.MODEL_DIR = root / "model"
        realbogus._model = None
        try:
            rep = realbogus.train(root)
            self.assertTrue(rep["ok"])
            self.assertGreaterEqual(rep["held_out"]["auc"], 0.9)
            img = rng.normal(0, 3, (60, 60)).astype(np.float32)   # a new star, made like the real examples
            img[30, 30] += 300.0
            img = cv2.GaussianBlur(img, (0, 0), 1.3)
            v = realbogus.score(realbogus.features({"x": 30.0, "y": 30.0, "sigma": 7.0, "half_sigma": [4.0, 4.0]}, img, 20.0, 3.0))
            self.assertGreater(v, 0.5)
        finally:
            realbogus.MODEL_DIR = old
            realbogus._model = None


if __name__ == "__main__":
    unittest.main()
