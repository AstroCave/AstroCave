"""Same-night movers v2 through the whole search (search.main): one night of small synthetic raw frames in three looks
(breaks of 20 min) with an asteroid crossing them. The search must stack the three looks, link the asteroid as a
three-look track, name it with its own asteroid lookup, score the night against the known asteroids and put the
looks in the blink. Plate solving, Gaia and every online lookup are stood in for; nothing reaches the network."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import _path  # noqa: F401
import numpy as np

try:
    from astropy.io import fits
    from astropy.time import Time
    from astropy.wcs import WCS
    from acave_transients import align, run as run_mod, samenight, search
    HAVE = True
except ImportError:   # the Pi's test run: the engine's libraries live on the processing computer only
    HAVE = False

H, W = 300, 400                 # superpixels (the raw frames are twice this)
SCALE = 4.5                     # arcsec a superpixel
RA0, DEC0 = 71.0, 21.5
SKY, NOISE = 800.0, 10.0        # per superpixel, per frame
FWHM = 2.6
RATE = 0.3                      # deg/day
V_PX = np.array([-RATE * 3600 / SCALE * 0.8, RATE * 3600 / SCALE * 0.6])   # px/day on the array
P0 = np.array([210.0, 140.0])   # the asteroid on the array at the first frame's mid time
# three looks of 4 x 60 s, starting 02:00, 02:25, 02:50 UT (evening of 8 Dec, local = UT - 5 h)
STARTS = [f"2026-12-09T{h:02d}:{m:02d}:00" for h, m0 in ((2, 0), (2, 25), (2, 50)) for m in range(m0, m0 + 8, 2)]
TARGET = "Synth field"
ROCK = "(99999) Testrock"


def wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA0, DEC0]
    w.wcs.crpix = [W / 2 + 0.5, H / 2 + 0.5]
    w.wcs.cdelt = [-SCALE / 3600, SCALE / 3600]
    return w


def stars(n=160, seed=2):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(12, W - 12, n), rng.uniform(12, H - 12, n), 10 ** rng.uniform(3.3, 5.0, n)], axis=1)


def gauss(img, x, y, flux, r=8):
    s = FWHM / 2.3548
    xi, yi = int(round(x)), int(round(y))
    if not (r <= xi < img.shape[1] - r and r <= yi < img.shape[0] - r):
        return
    yy, xx = np.mgrid[yi - r:yi + r + 1, xi - r:xi + r + 1]
    p = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    img[yi - r:yi + r + 1, xi - r:xi + r + 1] += flux * p / p.sum()


def mid_jd(start):
    return float(Time(start, scale="utc").jd) + 30.0 / 86400


def write_night(folder: Path):
    st = stars()
    jd0 = mid_jd(STARTS[0])
    rng = np.random.default_rng(9)
    for i, start in enumerate(STARTS):
        img = np.full((H, W), SKY)
        for x, y, f in st:
            gauss(img, x, y, f)
        p = P0 + V_PX * (mid_jd(start) - jd0)
        gauss(img, p[0], p[1], 9000.0)
        img = img + rng.normal(0, NOISE, img.shape)
        raw = np.kron(img / 4.0, np.ones((2, 2)))         # each superpixel's light over its 2x2 raw pixels
        t = Time(start, scale="utc").datetime
        local = f"{t.year:04d}{t.month:02d}{t.day:02d}-{(t.hour - 5) % 24:02d}{t.minute:02d}{t.second:02d}"
        local = local if t.hour >= 5 else f"{t.year:04d}{t.month:02d}{t.day - 1:02d}-{(t.hour + 19):02d}{t.minute:02d}{t.second:02d}"
        h = fits.Header()
        h["DATE-OBS"], h["EXPTIME"], h["RA"], h["DEC"] = start, 60.0, RA0, DEC0
        h["FOCALLEN"], h["XPIXSZ"], h["BAYERPAT"], h["GAIN"] = 250.0, 3.76, "RGGB", 100
        name = f"Light_{TARGET}_60s_Bin1_UV-IR_2600MC_gain100_{local}_-20.0C_{i + 1:04d}.fit"
        fits.PrimaryHDU(np.clip(raw, 0, 65535).astype(np.uint16), h).writeto(folder / name)
    return st


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class ThreeLooksThroughTheSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        (d / "frames").mkdir()
        st = write_night(d / "frames")
        sm = align.SkyMap(wcs(), H)
        jd0 = mid_jd(STARTS[0])

        def fake_solve(img, work, ra, dec, focal, pix):
            work.mkdir(parents=True, exist_ok=True)
            rows = ["ra,dec,pmra,pmdec,mag,teff,source_id"]
            for i, (x, y, f) in enumerate(st):
                ra, de = sm.to_sky(x, y)
                rows.append(f"{ra:.6f},{de:.6f},0,0,{22.0 - 2.5 * np.log10(f):.3f},,{i}")
            (work / "gaia_field.csv").write_text("\n".join(rows) + "\n")
            return wcs()

        def rock_at(ra, dec, jd, radius):
            x, y = P0 + V_PX * (jd - jd0)
            r_, d_ = sm.to_sky(x, y)
            return [{"name": ROCK, "number": 99999, "class": "MB>Inner", "vmag": 15.0, "ra": r_, "dec": d_}]

        def no_net(*a, **k):
            raise OSError("no network in the tests")
        cls.out = d / "out"
        patches = [mock.patch.object(run_mod, "solve", fake_solve),
                   mock.patch.object(search.checks, "solve_ok", lambda *a, **k: (True, "stood in for (test)")),
                   mock.patch.object(search, "asteroids_at", rock_at), mock.patch.object(search, "skybot", rock_at),
                   mock.patch.object(search, "vsx_cone", lambda *a, **k: []), mock.patch.object(search, "VSX_LOCAL", False),
                   mock.patch.object(search, "mpe_novae", lambda *a, **k: []),
                   mock.patch("urllib.request.urlopen", no_net),
                   mock.patch("acave_api.netguard.install", lambda *a, **k: None)]
        for p in patches:
            p.start()
        try:
            cls.rc = search.main([str(d / "frames"), "--frames", TARGET, "--out", str(cls.out), "--cache", str(d / "cache"),
                                  "--no-inject", "--workers", "2"])
        finally:
            for p in patches:
                p.stop()
        cls.r = json.loads((cls.out / "result.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_three_looks_and_one_track(self):
        sn = self.r["nights"]["2026-12-08"]["same_night"]
        self.assertTrue(sn["searched"], sn)
        self.assertEqual(sn["tracks"]["looks"], 3, sn)
        self.assertTrue(sn["tracks"]["searched"], sn)
        movers = [s for s in self.r["sources"] if s.get("kind") == samenight.KIND]
        tracks = [s for s in movers if (s.get("same_night") or {}).get("n_looks") == 3]
        self.assertEqual(len(tracks), 1, [(s.get("same_night") or {}).get("n_looks") for s in movers])
        self.assertEqual(len(movers), 1, "the two-look pair of the same asteroid is folded into its track")
        t = tracks[0]
        self.assertAlmostEqual(t["same_night"]["rate_deg_day"], RATE, delta=0.05)
        self.assertEqual([q["night"] for q in t["spots"]], [samenight.look_name_n("2026-12-08", k, 3) for k in (1, 2, 3)])

    def test_named_by_the_search_and_scored(self):
        t = next(s for s in self.r["sources"] if s.get("kind") == samenight.KIND)
        self.assertIn(ROCK, [k["name"] for k in t.get("known") or []])
        ka = self.r["nights"]["2026-12-08"]["same_night"]["known_asteroids"]
        self.assertEqual((ka["caught_to_limit"], ka["known_to_limit"], ka["false_movers"]), (1, 1, 0), ka)
        self.assertTrue(any(s["step"].startswith("known asteroids") and "1 of 1" in s["why"] for s in self.r["steps"]))
        self.assertIn("3 looks", " ".join(s["why"] for s in self.r["steps"] if s["step"].startswith("same-night movers")))

    def test_looks_in_the_blink_and_report(self):
        blink = (self.out / "blink.html").read_text()
        for k in (1, 2, 3):
            self.assertIn(samenight.look_name_n("2026-12-08", k, 3), blink)
        self.assertTrue((self.out / "report.html").exists())
        self.assertIn(ROCK, (self.out / "report.html").read_text())


if __name__ == "__main__":
    unittest.main()
