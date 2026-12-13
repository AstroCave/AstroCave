"""Same-night movers v3: the frame gate (trailed or swollen frames left out of a
night's looks, each with its reason), the night's plan of looks, the report's list of frames left out."""

from __future__ import annotations

import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401
import numpy as np

try:
    from acave_transients import samenight, search_report
    HAVE = True
except ImportError:   # the Pi's test run: the engine's libraries live on the processing computer only
    HAVE = False

H, W = 300, 400


def star_field(seed=3, n=120):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(20, W - 20, n), rng.uniform(20, H - 20, n), 10 ** rng.uniform(3.3, 4.6, n)], axis=1)


def frame(st, seed, fwhm=2.4, trail=0.0, angle=30.0):
    """Stars as Gaussians, drawn out along ``angle`` by ``trail`` px (wind, a mount slip)."""
    rng = np.random.default_rng(seed)
    img = 200.0 + rng.normal(0, 6.0, (H, W))
    s = fwhm / 2.3548
    yy, xx = np.mgrid[0:H, 0:W]
    ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    steps = np.linspace(-trail / 2, trail / 2, max(1, int(trail * 2) + 1))
    for x, y, f in st:
        x0, x1, y0, y1 = int(max(0, x - 15)), int(min(W, x + 16)), int(max(0, y - 15)), int(min(H, y + 16))
        sub = np.zeros((y1 - y0, x1 - x0))
        for d in steps:
            sub += np.exp(-((xx[y0:y1, x0:x1] - x - d * ca) ** 2 + (yy[y0:y1, x0:x1] - y - d * sa) ** 2) / (2 * s * s))
        img[y0:y1, x0:x1] += f * sub / sub.sum()
    return img.astype(np.float32)


def fr(name, minute):
    return SimpleNamespace(path=Path(f"/x/{name}.fit"), mid_jd=2461383.5 + minute / 1440)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class FrameShape(unittest.TestCase):
    def test_round_and_trailed_stars(self):
        st = star_field()
        good = samenight.frame_shape(frame(st, 1))
        trailed = samenight.frame_shape(frame(st, 2, trail=8.0))
        self.assertTrue(2.0 < good["fwhm"] < 3.6, good)        # second moments in a 13 px box read a little wide
        self.assertGreater(trailed["fwhm"], good["fwhm"])
        self.assertLess(good["elong"], 1.2)
        self.assertGreater(trailed["elong"], 2.0)
        self.assertAlmostEqual(trailed["angle"], 30.0, delta=10.0)
        self.assertIsNone(samenight.frame_shape(np.zeros((H, W), np.float32))["fwhm"])


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Gate(unittest.TestCase):
    """Frames 7-10 of an asteroid field (wind-shaken) once had to be left out by hand."""

    def night(self):
        # 30 frames as that night: 1-6, the trailed 7-10 filling the break before 11-15, a break, 16-30
        mins = list(range(0, 6)) + [10, 13, 16, 19] + list(range(22, 27)) + list(range(44, 59))
        frames = [fr(f"f{k + 1:02d}", m) for k, m in enumerate(mins)]
        shapes = {}
        for k, f in enumerate(frames, 1):
            bad = 7 <= k <= 10
            shapes[f.path.name] = {"fwhm": (5.1 if k in (7, 10) else 3.6) if bad else 2.3 + 0.01 * (k % 3),
                                   "elong": (3.2 if k in (7, 10) else 1.9) if bad else 1.12, "stars": 150}
        return frames, shapes

    def test_trailed_frames_left_out_with_reasons(self):
        frames, shapes = self.night()
        kept, out, note = samenight.gate_frames(frames, shapes)
        self.assertEqual([d["name"] for d in out], [f"f{k:02d}.fit" for k in (7, 8, 9, 10)])
        self.assertTrue(all(d["why"].startswith("trailed") for d in out))
        self.assertEqual(len(kept), 26)
        self.assertIn("4 frames left out", note)

    def test_a_star_size_jump_alone_is_left_out(self):
        frames, shapes = self.night()
        shapes = {k: dict(v, elong=1.12) for k, v in shapes.items()}       # swollen, not elongated (focus, cloud)
        _, out, _ = samenight.gate_frames(frames, shapes)
        self.assertEqual(len(out), 4)
        self.assertTrue(all("star size jumped" in d["why"] for d in out))

    def test_judged_against_the_night_itself(self):
        frames, shapes = self.night()
        # two frames in three a little long (1.7: over the 1.6 floor): the night's median is 1.7, so none is "trailed"
        shapes = {k: (dict(v, elong=1.7) if i % 3 else v) for i, (k, v) in enumerate(shapes.items())}
        kept, out, note = samenight.gate_frames(frames, shapes)
        long_ = {k for k, v in shapes.items() if v["elong"] == 1.7}
        self.assertFalse(any(d["why"].startswith("trailed") for d in out if d["name"] in long_))
        self.assertTrue(any(d["why"].startswith("trailed") for d in out), "the 3.2-long frames still are")

    def test_an_elongated_optics_night_keeps_its_frames(self):
        frames, shapes = self.night()
        shapes = {k: dict(v, elong=1.5) for k, v in shapes.items()}          # every frame a little long (tilt)
        shapes["f03.fit"] = dict(shapes["f03.fit"], elong=1.75)               # under 1.3 x 1.5
        _, out, _ = samenight.gate_frames(frames, shapes)
        self.assertNotIn("f03.fit", [d["name"] for d in out])
        self.assertFalse(any(d["why"].startswith("trailed") for d in out))

    def test_unmeasured_frames_are_kept(self):
        frames, shapes = self.night()
        shapes["f02.fit"] = {"fwhm": None, "elong": None, "stars": 2}
        kept, out, _ = samenight.gate_frames(frames, shapes)
        self.assertIn("f02.fit", [f.path.name for f in kept])
        self.assertEqual(len(out), 4)

    def test_plan_after_the_gate_has_three_looks(self):
        """With the trailed frames gone their minutes are a break: 1-6 | 11-15 | 16-30 (as the hand-cleaned run)."""
        frames, shapes = self.night()
        p = samenight.night_plan(frames, only=True, min_frames=3, shapes=shapes)
        self.assertEqual(len(p["left_out"]), 4)
        looks, how, mode = p["tracks"][0]
        self.assertEqual(mode, "breaks")
        self.assertEqual([len(lk) for lk in looks], [6, 5, 15])
        self.assertEqual(len(p["frames"]), 26)
        # without shapes (no gate) the trailed frames fill the first break: two looks only
        p0 = samenight.night_plan(frames, only=True, min_frames=3)
        self.assertNotIn("breaks", [m for _, _, m in p0["tracks"]])
        self.assertEqual(p0["left_out"], [])


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Report(unittest.TestCase):
    def test_left_out_frames_listed_with_reasons(self):
        r = {"nights": {"2026-12-08": {"frames": "30", "same_night": {"searched": True, "left_out": [
            {"name": "f07.fit", "why": "trailed: stars 3.17x as long as wide"}], "gate": "1 frame left out"}}}}
        h = search_report.nights_table(r)
        self.assertIn("1 frame left out of the looks", h)
        self.assertIn("f07.fit", h)
        self.assertIn("trailed: stars 3.17x", h)


if __name__ == "__main__":
    unittest.main()


def det(x, y, sn, noise=10.0):
    return {"x": x, "y": y, "sn": sn, "light": sn * noise, "fwhm_px": 2.6, "elong": 1.2, "angle": 0.0, "why": ""}


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Modes(unittest.TestCase):
    """Sub-looks for slow movers, short looks for fast ones; each plan linked with its own rules."""
    FW, SC = 2.4, 4.47

    def plan_frames(self, n, cadence_min):
        return [fr(f"f{k:03d}", k * cadence_min) for k in range(n)]

    def test_sub_looks_cover_the_night(self):
        looks, how = samenight.sub_looks(self.plan_frames(40, 3.0), 3)     # 117 min of 3-min frames
        self.assertEqual(len(looks), 6)
        self.assertEqual(sum(len(lk) for lk in looks), 40)
        self.assertIsNone(samenight.sub_looks(self.plan_frames(10, 3.0), 3), "27 min: too short")

    def test_fast_looks_are_short_and_spread(self):
        looks, how = samenight.fast_looks(self.plan_frames(60, 1.0))       # 59 min of 1-min frames
        self.assertEqual(len(looks), samenight.FAST_N)
        for lk in looks:
            self.assertLessEqual((lk[-1].mid_jd - lk[0].mid_jd) * 1440, samenight.FAST_LOOK_MIN + 1e-6)
        self.assertGreater((looks[-1][0].mid_jd - looks[0][0].mid_jd) * 1440, 50)
        self.assertIsNone(samenight.fast_looks(self.plan_frames(4, 1.0)))

    def test_one_night_search_only(self):
        p = samenight.night_plan(self.plan_frames(40, 3.0), only=False, min_frames=3, shapes=None)
        self.assertEqual([m for _, _, m in p["tracks"]], [])
        p = samenight.night_plan(self.plan_frames(40, 3.0), only=True, min_frames=3, shapes=None)
        self.assertEqual([m for _, _, m in p["tracks"]], ["sub", "fast"])

    def test_a_slow_mover_through_six_sub_looks(self):
        times = [k * 25 / 1440 for k in range(6)]
        v = 0.08 * 3600 / self.SC                       # 0.08 deg/day: 5.6 px over 125 min
        trk = [[det(500 + v * t, 400 + 0.3 * v * t, 4.5)] for t in times]
        out = samenight.link_tracks(trk, times, self.FW, self.SC, rules=samenight.mode_rules("sub"))
        self.assertEqual(len(out), 1)
        self.assertEqual(samenight.link_tracks(trk, times, self.FW, self.SC), [], "v2's rules: under 0.1 deg/day")
        # a star's leftover wandering 1 px: under two star widths over the night
        still = [[det(500 + 0.8 * math.sin(k), 400, 6.0)] for k in range(6)]
        self.assertEqual(samenight.link_tracks(still, times, self.FW, self.SC, rules=samenight.mode_rules("sub")), [])

    def test_a_fast_mover_through_eight_short_looks(self):
        times = [k * 8 / 1440 for k in range(8)]
        v = 1.5 * 3600 / self.SC
        trk = [[det(300 + v * t, 300 - 0.5 * v * t, sn)] for t, sn in zip(times, (3.6, 4.2, 3.4, 3.9, 4.4, 3.2, 3.7, 3.5))]
        out = samenight.link_tracks(trk, times, self.FW, self.SC, rules=samenight.mode_rules("fast"))
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(out[0]["n_looks"], 4)

    def test_noise_is_not_linked(self):
        from scipy.stats import truncnorm
        rng = np.random.default_rng(21)
        for mode, n, step in (("sub", 6, 20), ("fast", 8, 8)):
            times = [k * step / 1440 for k in range(n)]
            links = 0
            for trial in range(60):
                dets = []
                for k in range(n):
                    sn = truncnorm.rvs(3.0, np.inf, size=300, random_state=rng)
                    dets.append([det(x, y, s) for x, y, s in zip(rng.uniform(0, 3000, 300), rng.uniform(0, 2000, 300), sn)])
                links += len(samenight.link_tracks(dets, times, self.FW, self.SC, rules=samenight.mode_rules(mode)))
            self.assertEqual(links, 0, f"{mode}: {links} false tracks in 60 nights of noise")
