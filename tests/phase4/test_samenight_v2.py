"""Same-night movers v2: three or more looks linked as tracks (samenight.link_tracks / search_n_looks),
fake movers planted frame by frame (samenight_inject.py) and the movers scored against known asteroids
(samenight_score.py). v1's two-look rules are test_samenight.py's and stay unchanged."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import _path  # noqa: F401
import numpy as np

try:
    from acave_transients import samenight, samenight_inject as SI, samenight_score as SS
    HAVE = True
except ImportError:   # the Pi's test run: the engine's libraries live on the processing computer only
    HAVE = False

H, W = 360, 480
FWHM = 2.6
SCALE = 4.5            # arcsec/px
SKY, NOISE = 200.0, 8.0
TIMES = [0.0, 0.015, 0.035]           # three looks' mid times (days: 0, 22, 50 min)


def stars(seed=1, n=90):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(20, W - 20, n), rng.uniform(20, H - 20, n), 10 ** rng.uniform(3.0, 4.6, n)], axis=1)


def gauss(img, x, y, flux, fwhm=FWHM, r=8):
    s = fwhm / 2.3548
    xi, yi = int(round(x)), int(round(y))
    yy, xx = np.mgrid[yi - r:yi + r + 1, xi - r:xi + r + 1]
    p = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    img[yi - r:yi + r + 1, xi - r:xi + r + 1] += flux * p / p.sum()


def frame(st, seed, shift=(0.0, 0.0), movers=()):
    rng = np.random.default_rng(seed)
    img = SKY + rng.normal(0, NOISE, (H, W))
    for x, y, f in st:
        gauss(img, x + shift[0], y + shift[1], f)
    for x, y, f in movers:
        gauss(img, x + shift[0], y + shift[1], f)
    return img.astype(np.float32)


def look(st, seed, movers=(), shift=(0.0, 0.0), nf=4):
    """A look's stack parts from ``nf`` frames (their noise averaged: a stack)."""
    fr = [frame(st, seed * 10 + i, shift, movers) for i in range(nf)]
    full = np.mean(fr, axis=0)
    return {"full": full, "h1": np.mean(fr[:nf // 2], axis=0), "h2": np.mean(fr[nf // 2:], axis=0),
            "cover": np.ones((H, W), np.float32)}


def T(t):
    return {"mid": t, "h1": t - 0.002, "h2": t + 0.002, "first": t - 0.004, "last": t + 0.004, "n": 4}


def det(x, y, sn, noise=10.0):
    return {"x": x, "y": y, "sn": sn, "light": sn * noise, "fwhm_px": 3.0, "elong": 1.2, "angle": 0.0, "why": ""}


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Split(unittest.TestCase):
    def test_every_break_makes_a_look(self):
        f = lambda m: SimpleNamespace(mid_jd=2461383.5 + m / 1440)   # noqa: E731
        night = [f(m) for m in (0, 1, 2, 3, 4, 5, 21, 22, 23, 24, 25, 43, 44, 45, 46, 47, 48)]
        looks, how = samenight.split_looks_n(night)
        self.assertEqual([len(lk) for lk in looks], [6, 5, 6])
        self.assertIn("3 looks", how)
        # a look of too few frames joins its nearer neighbour
        looks, _ = samenight.split_looks_n([f(m) for m in (0, 1, 2, 3, 20, 21, 50, 51, 52, 53)])
        self.assertEqual([len(lk) for lk in looks], [6, 4])
        self.assertIsNone(samenight.split_looks_n([f(m) for m in range(0, 20, 2)]), "no break: one look")


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Linker(unittest.TestCase):
    def test_a_three_look_track_with_a_3_5_sigma_detection_is_linked(self):
        # 6 px over 50 min (0.27 deg/day at 4.5"/px): under v1's 4-sigma ends, carried by three positions on a line
        v = np.array([120.0, 50.0])                # px/day
        p0 = np.array([200.0, 150.0])
        trk = [det(*(p0 + v * t + d), sn) for t, d, sn in zip(TIMES, ([0.2, -0.1], [-0.3, 0.2], [0.1, 0.25]), (3.5, 5.0, 5.4))]
        rng = np.random.default_rng(5)
        dets = [[t] + [det(rng.uniform(0, W), rng.uniform(0, H), 3.2) for _ in range(30)] for t in trk]
        out = samenight.link_tracks(dets, TIMES, FWHM, SCALE)
        self.assertEqual(len(out), 1, out)
        m = out[0]
        self.assertEqual(m["n_looks"], 3)
        self.assertEqual([p["sn"] for p in m["positions"]], [3.5, 5.0, 5.4])
        self.assertAlmostEqual(m["rate_px_day"], float(np.hypot(*v)), delta=15)
        self.assertLessEqual(m["residual_px"], samenight.TRACK_RES_FWHM * FWHM)
        # the same three at 3.5 sigma each are under the track's total (8): not linked
        weak = [[dict(t, sn=3.5, light=35.0)] for t in trk]
        self.assertEqual(samenight.link_tracks(weak, TIMES, FWHM, SCALE), [])
        # one strong spot and two 3-sigma ones (8 Dec injections' noise tracks): over 8 together, but only one of 4 sigma
        lone = [[dict(t, sn=sn, light=10.0 * sn)] for t, sn in zip(trk, (3.2, 7.7, 3.3))]
        self.assertEqual(samenight.link_tracks(lone, TIMES, FWHM, SCALE), [])
        # off the line (the middle one 4 px aside): not linked
        bent = [[trk[0]], [dict(trk[1], x=trk[1]["x"] + 2.8, y=trk[1]["y"] - 2.8)], [trk[2]]]
        self.assertEqual(samenight.link_tracks(bent, TIMES, FWHM, SCALE), [])
        # too slow (a misaligned star's residual: 0.5 px over the night)
        still = [[det(300 + 10 * t, 100, 6.0)] for t in TIMES]
        self.assertEqual(samenight.link_tracks(still, TIMES, FWHM, SCALE), [])

    def test_random_3_sigma_noise_points_are_not_linked(self):
        # 300 noise peaks a look, their S/N from the tail of a normal distribution above 3, over 200 nights
        from scipy.stats import truncnorm
        rng = np.random.default_rng(11)
        links = 0
        for trial in range(200):
            dets = []
            for k in range(3):
                sn = truncnorm.rvs(3.0, np.inf, size=300, random_state=rng)
                dets.append([det(x, y, s) for x, y, s in zip(rng.uniform(0, 3000, 300), rng.uniform(0, 2000, 300), sn)])
            links += len(samenight.link_tracks(dets, TIMES, FWHM, SCALE))
        self.assertEqual(links, 0, f"{links} false tracks in 200 nights of noise")

    def test_merge_folds_a_pair_into_its_track(self):
        trk = {"positions": [{"x": 100.0 + 5 * i, "y": 50.0, "jd": t} for i, t in enumerate((0.0, 0.01, 0.02))]}
        pair_same = {"x1": 102.5, "y1": 50.0, "x2": 110.0, "y2": 50.0, "jd1": 0.005, "jd2": 0.02}
        pair_other = {"x1": 300.0, "y1": 80.0, "x2": 306.0, "y2": 80.0, "jd1": 0.005, "jd2": 0.02}
        out = samenight.merge_movers([pair_same, pair_other], [trk])
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0]["also_pair"])
        self.assertEqual(out[1]["n_looks"], 2)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Images(unittest.TestCase):
    """Three looks rendered: a mover through all three, a still star, a star that brightens in one look only."""

    @classmethod
    def setUpClass(cls):
        st = stars()
        cls.v = np.array([150.0, -60.0])            # px/day: 8 px over the night
        cls.p0 = np.array([240.0, 200.0])
        shifts = [(0.0, 0.0), (0.6, -0.4), (1.1, 0.3)]
        # a blank night first: each look's difference noise, to set the mover's S/N
        blank = [look(st, 30 + k, shift=s) for k, s in enumerate(shifts)]
        Ts = [T(t) for t in TIMES]
        cls.blank = samenight.search_n_looks(blank, Ts, SCALE)
        n_ap = cls.blank["noise"]
        flux = 8.0 * float(np.max(n_ap))          # ~6 sigma a look in the search's smaller aperture: ~10 together
        Ls = []
        for k, (t, s) in enumerate(zip(TIMES, shifts)):
            p = cls.p0 + cls.v * t
            extra = [(p[0], p[1], flux)]
            if k == 1:
                extra.append((100.0, 300.0, 3000.0))       # a star that flares in the middle look only
            Ls.append(look(st, 30 + k, movers=extra, shift=s))
        cls.trace = []
        cls.got = samenight.search_n_looks(Ls, Ts, SCALE, trace=cls.trace)

    def test_blank_night_has_no_tracks(self):
        self.assertEqual(self.blank["movers"], [])

    def test_the_mover_is_one_track_and_nothing_else(self):
        mv = self.got["movers"]
        self.assertEqual(len(mv), 1, mv)
        m = mv[0]
        self.assertEqual(m["n_looks"], 3)
        self.assertEqual(m["kind"], samenight.KIND)
        for p, t in zip(m["positions"], TIMES):
            q = self.p0 + self.v * t
            self.assertLess(math.hypot(p["x"] - q[0], p["y"] - q[1]), 1.0)
        self.assertAlmostEqual(m["rate_px_day"], float(np.hypot(*self.v)), delta=20)
        self.assertTrue(all(k in m for k in ("x1", "y1", "x2", "y2", "residual_px", "sn_total")))


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Inject(unittest.TestCase):
    def test_a_bright_fake_planted_frame_by_frame_is_recovered(self):
        st = stars(seed=4)
        jds = [t + d for t in TIMES for d in (-0.002, 0.0, 0.002)]
        lums = [frame(st, 100 + i, shift=(0.3 * i, -0.2 * i)) for i in range(len(jds))]
        M0 = SI.frame_matrices(lums)
        self.assertTrue(all(m is not None for m in M0))
        psf = SI.empirical_psf(lums[0], FWHM)
        from acave_transients.search import aperture
        pad = np.zeros((41, 41)); SI.add_psf(pad, 20.0, 20.0, 1.0, psf)
        self.assertAlmostEqual(float(aperture(pad, np.array([[20.0, 20.0]]), 5)[0]), 1.0, delta=0.05)
        stack0 = SI.stack_cached(lums, M0, list(range(len(jds))))["full"]
        mask = np.zeros((H, W), bool); mask[40:-40, 40:-40] = True
        fakes = SI.plan(1, (H, W), stack0, mask, jds[0], jds[-1], SCALE, mags=(17.0, 17.0), rates=(0.3, 0.3), seed=3)
        self.assertEqual(len(fakes), 1)
        zp = 17.0 + 2.5 * math.log10(1500.0)      # the fake: 1500 units of aperture light a frame
        planted = SI.plant(lums, jds, M0, fakes, psf, zp)
        looks = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        Ls = [SI.stack_cached(planted, M0, lk) for lk in looks]
        Ts = [samenight.look_times([jds[i] for i in lk]) for lk in looks]
        got = samenight.search_n_looks(Ls, Ts, SCALE)
        hit = SI.found(fakes, got["movers"])
        self.assertIsNotNone(hit[0], got["movers"])
        rows = [{"mag": 17.0, "rate": 0.3, "found": hit[0] is not None}]
        b = SI.recall(rows, "mag", [16.75, 17.0, 17.25])
        self.assertEqual((b[1]["n"], b[1]["found"]), (1, 1))

    def test_limits_from_bins(self):
        bins = [{"lo": 15 + 0.25 * i, "hi": 15.25 + 0.25 * i, "n": 10, "found": f, "frac": f / 10}
                for i, f in enumerate((10, 10, 9, 8, 5, 2, 0))]
        lim = SI.limits(bins)
        self.assertAlmostEqual(lim["90"], 15.625, delta=0.01)
        self.assertAlmostEqual(lim["50"], 16.125, delta=0.01)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Score(unittest.TestCase):
    def test_scoring_matches_a_planted_known_list(self):
        jds = [0.0, 0.02, 0.04]
        known_rows = {  # name: (V, ra at 0, dec at 0, deg/day in ra, in dec)
            "(1) Bright": (15.2, 70.0, 21.0, 0.25, 0.0), "(2) Mid": (16.4, 70.5, 21.2, 0.0, -0.2),
            "(3) Faint": (17.2, 70.8, 21.4, 0.1, 0.1), "(4) Missed": (16.9, 71.1, 21.1, -0.2, 0.0),
            "(5) Outside": (15.0, 75.0, 25.0, 0.0, 0.0), "(6) TooFaint": (19.0, 70.2, 21.6, 0.2, 0.0)}

        def lookup(ra, dec, jd, r):
            return [{"name": n, "vmag": v, "ra": a + dra * jd, "dec": d + ddec * jd} for n, (v, a, d, dra, ddec) in known_rows.items()]
        to_pixel = lambda ra, dec: ((ra - 69.5) * 1000, (dec - 20.5) * 1000)   # noqa: E731
        known = SS.truth(jds, (70.5, 21.2), 1.0, to_pixel, (2000, 3000), lookup=lookup)
        self.assertEqual(sorted(e["name"] for e in known), sorted(n for n in known_rows if n != "(5) Outside"))

        def mover(name, off=0.0):
            v, a, d, dra, ddec = known_rows[name]
            return {"positions": [{"ra": a + dra * t + off, "dec": d + ddec * t, "jd": t} for t in jds]}
        movers = [mover("(1) Bright"), mover("(2) Mid", off=1.5 / 3600), mover("(3) Faint"),
                  {"ra1": 72.0, "dec1": 22.0, "jd1": 0.0, "ra2": 72.01, "dec2": 22.0, "jd2": 0.04}]   # a pair no list knows
        s = SS.score(movers, known)
        rec = {r["bin"]: (r["caught"], r["known"]) for r in s["recall"]}
        self.assertEqual(rec["15-16"], (1, 1))
        self.assertEqual(rec["16-17"], (1, 2))
        self.assertEqual(rec["17-17.5"], (1, 1))
        self.assertEqual(rec[">18"], (0, 1))
        self.assertEqual((s["caught_to_limit"], s["known_to_limit"]), (3, 4))
        self.assertEqual(s["faintest_caught"]["name"], "(3) Faint")
        self.assertEqual(s["false_movers"], 1)
        self.assertEqual(s["false"], [3])
        self.assertEqual([e["name"] for e in s["missed"]], ["(4) Missed"])
        self.assertIn("known asteroids caught: 3 of 4 to V 17.5", s["line"])
        self.assertIn("1 mover no asteroid list knows", s["line"])
        # a mover 20" off is not a catch
        s2 = SS.score([mover("(1) Bright", off=20 / 3600)], known)
        self.assertEqual((s2["caught_to_limit"], s2["false_movers"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
