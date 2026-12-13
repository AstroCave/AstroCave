"""Same-night mover mode (samenight.py): two looks of one night, a slow asteroid linked as its own bright
spot (look 2) and dark spot (look 1); a misaligned star, a hot pixel and a satellite streak are not."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import _path  # noqa: F401
import numpy as np

try:
    from acave_transients import samenight
    from test_transient_engine import SCALE, field, offset_star, render
    HAVE = True
except ImportError:   # the Pi's test run: the engine's libraries live on the processing computer only
    HAVE = False

SKY = 500.0
FWHM = 2.2                              # rendered; the search's second-moment width reads ~3.2 (Moffat wings)
DT = 0.03                               # days between the looks' mid times (43 min)
T1 = {"mid": 0.0, "h1": -0.004, "h2": 0.004, "first": -0.008, "last": 0.008, "n": 8}
T2 = {"mid": DT, "h1": DT - 0.004, "h2": DT + 0.004, "first": DT - 0.008, "last": DT + 0.008, "n": 8}
ROCK = (250.0, 300.0)                   # the asteroid at look 1's mid time
V = (8.0 / DT, 0.0)                     # px/day: 8 px between the looks (~0.33 deg/day at 4.46"/px)


def look(sm, base, t: dict, seed: int, extra=(), extra_h1=(), extra_h2=(), hot=(), streak=None, mover=True):
    """A look's stack parts: two halves (each with its own noise) and their mean."""
    parts = []
    for k, (tt, more) in enumerate(((t["h1"], extra_h1), (t["h2"], extra_h2))):
        rock = [offset_star(sm, ROCK[0] + V[0] * tt, ROCK[1] + V[1] * tt, "rock", 13.6)] if mover else []
        img = render(sm, base, fwhm=FWHM, noise=6.0 * np.sqrt(2), seed=seed + k, extra=list(extra) + list(more) + rock) - SKY
        for x, y in hot:                 # a hot pixel: one pixel, in every frame
            img[y, x] += 1500.0
        if streak is not None and k == 0:   # a satellite: a long thin line in one frame, so one half
            (x0, y0), (x1, y1) = streak
            for s in np.linspace(0, 1, 400):
                img[int(round(y0 + s * (y1 - y0))), int(round(x0 + s * (x1 - x0)))] += 400.0
        parts.append(img.astype(np.float32))
    full = (parts[0] + parts[1]) / 2
    return {"full": full + SKY, "h1": parts[0] + SKY, "h2": parts[1] + SKY, "cover": np.ones(full.shape, np.float32)}


def run(**kw):
    sm, comps, check, others = field(seed=3)
    base = comps + [check] + others
    L1 = look(sm, base, T1, 20, **kw.get("l1", {}))
    L2 = look(sm, base, T2, 40, **kw.get("l2", {}))
    tr: list = []
    out = samenight.search_looks(L1, L2, T1, T2, SCALE * 3600, sky=sm.to_sky, trace=tr)
    return out, tr, sm


def near(m, x, y, r=3.0):
    return min(np.hypot(m["x1"] - x, m["y1"] - y), np.hypot(m["x2"] - x, m["y2"] - y)) < r


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Looks(unittest.TestCase):
    def test_split_at_the_break_or_in_halves(self):
        f = lambda m: SimpleNamespace(mid_jd=2461383.5 + m / 1440)   # noqa: E731
        night = [f(m) for m in (0, 2, 4, 6, 8, 10, 30, 32, 34, 36)]
        a, b, how = samenight.split_looks(night)
        self.assertEqual((len(a), len(b)), (6, 4))
        self.assertIn("20 min break", how)
        steady = [f(m) for m in range(0, 40, 2)]
        self.assertIsNone(samenight.split_looks(steady), "no break: no looks unless asked for halves")
        a, b, how = samenight.split_looks(steady, halves=True)
        self.assertEqual((len(a), len(b)), (10, 10))
        self.assertIsNone(samenight.split_looks([f(m) for m in (0, 2, 30, 32)]), "too few frames a look")
        t = samenight.look_times([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual((t["mid"], t["h1"], t["h2"]), (3.0, 1.5, 4.0))


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class SameNight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sm = field(seed=3)[0]
        # a star whose look-2 image sits 1.5 px off (a misaligned star / PSF residual)
        x, y = 420.0, 180.0
        cls.star = (x, y)
        star1, star2 = offset_star(sm, x, y, "s", 13.0), offset_star(sm, x + 1.5, y, "s", 13.0)
        cls.hot = [(150, 410), (158, 410)]            # a warm pixel "pair" 8 px apart, as a slow mover would be
        cls.streak = ((80, 520), (520, 470))
        cls.out, cls.trace, cls.sm = run(l1={"extra": [star1], "hot": [cls.hot[0]]},
                                         l2={"extra": [star2], "hot": [cls.hot[1]], "streak": cls.streak})

    def test_the_slow_mover_is_linked(self):
        mv = [m for m in self.out["movers"] if near(m, *ROCK) or near(m, ROCK[0] + V[0] * DT, ROCK[1])]
        self.assertEqual(len(mv), 1, self.out["movers"])
        m = mv[0]
        self.assertEqual(m["kind"], "moving (same night)")
        self.assertAlmostEqual(m["x1"], ROCK[0], delta=1.0)
        self.assertAlmostEqual(m["x2"], ROCK[0] + V[0] * DT, delta=1.0)
        self.assertAlmostEqual(m["rate_deg_day"], 8.0 * SCALE / DT, delta=0.04)
        self.assertAlmostEqual(m["pa_deg"], 270.0, delta=15, msg="+x is west here (cdelt RA < 0)")
        self.assertEqual((m["jd1"], m["jd2"]), (T1["mid"], T2["mid"]))
        self.assertEqual(len(m["halves"]), 2)
        for h in m["halves"]:
            self.assertLessEqual(h["err_px"], h["tol_px"])
        self.assertTrue(all(k in m for k in ("ra1", "dec1", "ra2", "dec2")))

    def test_the_misaligned_star_hot_pixel_and_streak_are_not(self):
        x, y = self.star
        others = [m for m in self.out["movers"] if not (near(m, *ROCK) or near(m, ROCK[0] + V[0] * DT, ROCK[1]))]
        self.assertEqual(others, [], "only the asteroid moves")
        rules = [t["rule"] for t in self.trace if near(t, x, y, 4)]
        self.assertTrue(rules and all("misaligned" in r for r in rules), rules)
        # the warm pixel stays put within each look (and may read as sharper than the stars): never linked
        hot = [t["rule"] for t in self.trace if near(t, *self.hot[0], 2) and near(t, *self.hot[1], 2)]
        self.assertTrue(all(r != "linked" for r in hot), hot)
        self.assertFalse([m for m in self.out["movers"] if near(m, *self.hot[0], 3) or near(m, *self.hot[1], 3)])
        (x0, y0), (x1, y1) = self.streak
        on_streak = lambda t: any(abs((y1 - y0) * (t[f"x{k}"] - x0) - (x1 - x0) * (t[f"y{k}"] - y0)) / np.hypot(x1 - x0, y1 - y0) < 3  # noqa: E731
                                  for k in (1, 2))
        self.assertTrue(all(t["rule"] != "linked" for t in self.trace if on_streak(t)))

    def test_no_mover_no_link(self):
        out, _, _ = run(l1={"mover": False}, l2={"mover": False})
        self.assertEqual(out["movers"], [])

    def test_a_still_object_in_one_look_only_is_not_a_mover(self):
        # a star that brightens between the looks (a flare, a variable) beside a noise dip: no motion in its halves
        sm = field(seed=3)[0]
        flare = offset_star(sm, 330.0, 222.0, "flare", 13.6)
        dip = offset_star(sm, 322.0, 222.0, "dip", 13.6)    # a star 8 px away, in look 1 only (gone in look 2)
        out, tr, _ = run(l1={"mover": False, "extra": [dip]}, l2={"mover": False, "extra": [flare]})
        self.assertEqual(out["movers"], [], "a brightening beside a fading star does not shift within its looks")
        self.assertTrue(any("halves" in t["rule"] for t in tr if near(t, 330, 222, 3)), [t["rule"] for t in tr])


if __name__ == "__main__":
    unittest.main()
