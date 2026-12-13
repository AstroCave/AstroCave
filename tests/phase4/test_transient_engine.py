"""The Transients engine (processing-computer side): every safeguard from the Nova M31 2025-10a work, on synthetic star fields,
plus the golden M 31 test on the real nights when the NAS data is there."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np

try:
    from astropy.io import fits
    from astropy.wcs import WCS
    from acave_transients import aavso, align, checks, frames, photometry, target
    from acave_transients.photometry import Psf, Star
    HAVE = True
except ImportError:   # the Pi's test run: the engine's libraries live on the processing computer only
    HAVE = False

ZP = 24.0
SCALE = 4.46 / 3600   # deg per pixel, as 2x2 stacks from a 250 mm refractor
RA0, DEC0 = 10.0, 40.0


def wcs(n=600):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA0, DEC0]
    w.wcs.crpix = [n / 2, n / 2]
    w.wcs.cdelt = [-SCALE, SCALE]
    return w


def field(seed=1, n=600, n_comps=40):
    """Comparison stars (V known), a check star, a field of others; sky positions from the WCS."""
    rng = np.random.default_rng(seed)
    sm = align.SkyMap(wcs(n), n)
    comps, others = [], []
    taken = [(300.0, 300.0)]
    def place():
        while True:
            x, y = rng.uniform(40, n - 40, 2)
            if all(np.hypot(x - a, y - b) > 14 for a, b in taken):
                taken.append((x, y)); return x, y
    for i in range(n_comps):
        x, y = place(); ra, dec = sm.to_sky(x, y)
        comps.append(Star(ra, dec, float(rng.uniform(12.5, 15.0)), f"C{i}"))
    x, y = place(); ra, dec = sm.to_sky(x, y)
    check = Star(ra, dec, 14.5, "K")
    for i in range(60):
        x, y = place(); ra, dec = sm.to_sky(x, y)
        others.append(Star(ra, dec, float(rng.uniform(13, 16.5)), f"F{i}"))
    return sm, comps, check, others


def render(sm, stars_, n=600, fwhm=3.0, beta=3.0, sky=500.0, noise=6.0, seed=0, zp=ZP, extra=()):
    rng = np.random.default_rng(seed)
    img = np.full((n, n), sky) + rng.normal(0, noise, (n, n))
    p = Psf(fwhm, beta, 12)
    for s in list(stars_) + list(extra):
        if s.mag is None:
            continue
        x, y = sm.to_pixel(s.ra, s.dec)
        x0, y0 = int(round(x)), int(round(y))
        if 13 < x0 < n - 13 and 13 < y0 < n - 13:
            img[y0 - 12:y0 + 13, x0 - 12:x0 + 13] += 10 ** (-0.4 * (s.mag - zp)) * p.model(x - x0, y - y0)
    return img.astype(np.float32)


def offset_star(sm, x, y, name, m):
    ra, dec = sm.to_sky(x, y)
    return Star(ra, dec, m, name)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Timing(unittest.TestCase):
    def test_exposure_weighted_mid_time(self):
        f = [frames.Frame(Path("a"), 2460000.0, 300, "", "Light"), frames.Frame(Path("b"), 2460000.1, 300, "", "Light"),
             frames.Frame(Path("c"), 2460000.5, 180, "", "Preview")]
        n = frames.Night("2023-02-24", f)
        mids = [2460000.0 + 150 / 86400, 2460000.1 + 150 / 86400, 2460000.5 + 90 / 86400]
        self.assertAlmostEqual(n.mid_jd, np.average(mids, weights=[300, 300, 180]), places=7)
        self.assertEqual(n.frames_text, "2x300s + 1x180s")

    def test_times_come_from_headers(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Light_M 31_300.0s_Bin1_2600MC_gain100_20251119-191251_-3.6F_0001.fit"
            h = fits.Header(); h["DATE-OBS"] = "2025-11-20T00:12:51"; h["EXPTIME"] = 300.0
            fits.writeto(p, np.zeros((4, 4), np.uint16), h)
            fr = frames.read_frame(p)
            self.assertAlmostEqual(fr.mid_jd, 2460999.5 + (12 * 60 + 51 + 150) / 86400, places=6)
            self.assertEqual(frames.night_of(p.name), "2025-11-19")

    def test_an_exposure_saved_twice_is_used_once(self):
        with tempfile.TemporaryDirectory() as d:
            def save(name, when, exp=300.0):
                h = fits.Header(); h["DATE-OBS"] = when; h["EXPTIME"] = exp
                fits.writeto(Path(d) / name, np.zeros((4, 4), np.uint16), h)
                return Path(d) / name
            a = save("Light_M 31_300.0s_Bin1_2600MC_gain100_20251119-213135_-3.5F_0001.fit", "2025-11-20T02:26:34.839094")
            b = save("Light_M 31_300.0s_Bin1_2600MC_gain100_20251119-213404_-3.5F_0001.fit", "2025-11-20T02:26:34.839094")
            c = save("Light_M 31_300.0s_Bin1_2600MC_gain100_20251119-213635_-3.5F_0001.fit", "2025-11-20T02:31:35.0")
            kept, repeats = frames.drop_repeats([c, b, a])
            self.assertEqual(kept, [a, c])
            self.assertEqual(repeats, [b])

    def test_one_object_under_both_spellings(self):
        """One night's frames named Light_M106_..., the next night's Light_M 106_...: both nights are seen."""
        from acave_transients import service
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            names = ["Light_M106_60s_Bin1_UVIR_2600MC_gain100_20261116-050000_-4F_0001.fit",
                     "Light_M 106_60s_Bin1_UVIR_2600MC_gain100_20261117-050000_-4F_0001.fit",
                     "Light_M 10_60s_Bin1_UVIR_2600MC_gain100_20261117-050000_-4F_0001.fit",   # another object
                     "Light_M1060_60s_Bin1_UVIR_2600MC_gain100_20261117-050000_-4F_0001.fit"]  # no such, but not M 106
            for n in names:
                (d / n).write_bytes(b"")
            got = [p.name for p in frames.target_frames("M 106", [d])]
            self.assertEqual(sorted(got), sorted(names[:2]))
            self.assertEqual(sorted(p.name for p in frames.target_frames("M106", [d])), sorted(names[:2]))
            self.assertEqual(service.folders_for("M 106", [d]), [d])
        self.assertEqual(frames.name_variants("Cygnus Sadr to Deneb R3C1"), {"Cygnus Sadr to Deneb R3C1"})
        self.assertEqual(service.name_variants("NGC 2403"), frames.name_variants("NGC 2403"))
        self.assertTrue(frames.same_filter("AntT", " antt "))

    def test_cv_filters(self):
        for ok in ("", "UVIR", "UV/IR", "none"):
            self.assertTrue(frames.filter_is_cv(ok), ok)
        for bad in ("LPro", "AntT", "Ha", "OIII"):
            self.assertFalse(frames.filter_is_cv(bad), bad)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class PlateSolveCheck(unittest.TestCase):
    def test_right_solution_passes_flipped_is_named(self):
        sm, comps, check, others = field()
        img = render(sm, comps + others)
        cat = [(s.ra, s.dec, s.mag) for s in comps + others]
        ok, why = checks.solve_ok(img, sm, cat)
        self.assertTrue(ok, why)
        bad = align.SkyMap(sm.w, sm.h, flip=not sm.flip)
        ok, why = checks.solve_ok(img, bad, cat)
        self.assertFalse(ok)
        self.assertIn("upside down", why)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Photometry(unittest.TestCase):
    """The nova case in miniature: a target 3.1 px from a steady star 0.8 mag fainter than the target at peak."""

    def setUp(self):
        self.sm, self.comps, self.check, self.others = field()
        self.t = offset_star(self.sm, 300.0, 300.0, "T", 14.9)
        self.nb = offset_star(self.sm, 303.1, 300.0, "N", 15.7)

    def night(self, target_mag, seed, shift=(0.0, 0.0), check_bias=0.0):
        """One night: the target at target_mag (None = absent), the field shifted by ``shift`` pixels."""
        extra = [self.nb]
        if target_mag is not None:
            extra.append(Star(self.t.ra, self.t.dec, target_mag, "T"))
        chk = Star(self.check.ra, self.check.dec, self.check.mag + check_bias, "K")
        img = render(self.sm, self.comps + self.others + [chk], seed=seed, extra=extra)
        M = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], float)
        if shift != (0.0, 0.0):
            img = align.warp(img, M, img.shape)
            img = np.where(np.isfinite(img), img, 500.0).astype(np.float32)
        return img, M

    def follow(self, mags, check_bias=None):
        nds = []
        for i, m in enumerate(mags):
            img, M = self.night(m, seed=10 + i, shift=(0.4 * i, -0.3 * i),
                                check_bias=(check_bias or {}).get(i, 0.0))
            n = frames.Night(f"2025-10-{10 + i:02d}", [frames.Frame(Path("x"), 2460958.5 + i, 300, "", "Light")])
            nds.append(target.NightData(n, img, M))
        return target.follow(self.t, nds, self.sm, self.comps, self.check, self.others + [self.nb])

    def test_neighbour_subtracted_and_target_recovered(self):
        lc = self.follow([None, None, None, 14.9, 15.0, 15.2])
        self.assertEqual(len(lc.neighbours), 1)
        self.assertAlmostEqual(lc.neighbours[0]["held_mag"], 15.7, delta=0.1)
        self.assertEqual(len(lc.cutouts), 6, lc.notes)          # no picture may be silently lost
        self.assertFalse([n for n in lc.notes if "picture" in n])
        rows = lc.rows
        for r in rows[:3]:
            self.assertFalse(r["detected"], r)
        for r, want in zip(rows[3:], (14.9, 15.0, 15.2)):
            self.assertTrue(r["detected"], r)
            self.assertAlmostEqual(r["mag"], want, delta=0.08)
            self.assertLess(r["offset_arcsec"], 2.0)
            self.assertTrue(r["reportable"])

    def test_limits_are_never_too_deep(self):
        """Targets injected around a night's limit: each is either measured close to its true brightness, or reported
        "fainter than" a value it really is fainter than. Never a limit deeper than the truth."""
        lc = self.follow([None, None, None, 15.0])
        lim = lc.rows[0]["limit"]
        self.assertGreater(lim, 16.0)
        for true in (lim - 1.0, lim - 0.6, lim - 0.3, lim, lim + 0.3):
            r = self.follow([None, None, None, true]).rows[3]
            if r["detected"]:
                self.assertLess(abs(r["mag"] - true), 0.25, (true, r))
            else:
                self.assertLess(r["limit"], true, (true, r))
        self.assertTrue(self.follow([None, None, None, lim - 1.0]).rows[3]["detected"])

    def test_a_star_at_the_limit_shows_at_three_sigma(self):
        """On real M 31 nights a star injected at the reported limit came out at 2.6 sigma. A limit
        means a star that bright would have been seen at LIMIT_SIGMA or more by both estimators."""
        lim = self.follow([None, None, None, None]).rows[3]["limit"]
        r = self.follow([None, None, None, lim]).rows[3]
        self.assertGreaterEqual(r["snr_psf"], photometry.LIMIT_SIGMA, (lim, r))
        self.assertGreaterEqual(r["snr_ap"], photometry.LIMIT_SIGMA, (lim, r))

    def test_a_star_off_the_catalogue_position_is_flagged(self):
        """A known mistake: the light comes from a star 4 px away, not the catalogue position."""
        sm = self.sm
        moved = offset_star(sm, 298.0, 303.0, "T-elsewhere", 14.5)
        img = render(sm, self.comps + self.others + [self.check], seed=5, extra=[self.nb, moved])
        nd = target.NightData(frames.Night("2025-10-12", [frames.Frame(Path("x"), 2460960.5, 300, "", "Light")]),
                              img, np.array([[1, 0, 0], [0, 1, 0]], float))
        lc = target.follow(self.t, [nd], sm, self.comps, self.check, self.others + [self.nb])
        r = lc.rows[0]
        self.assertFalse(r["reportable"] and r["detected"] and (r["offset_arcsec"] or 0) < 2, r)

    def test_a_failed_check_star_drops_the_night(self):
        lc = self.follow([None, None, 15.0, 15.0], check_bias={3: 0.6})
        self.assertTrue(lc.rows[2]["reportable"])
        self.assertFalse(lc.rows[3]["reportable"])
        self.assertTrue(any("check star" in f for f in lc.rows[3]["flags"]))


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class FilterFingerprint(unittest.TestCase):
    def frame(self, d, name, trans, seed, filt=""):
        rng = np.random.default_rng(seed)
        srng = np.random.default_rng(3)
        h, w = 400, 600
        raw = np.full((h, w), 300.0) + rng.normal(0, 3, (h, w))
        yy, xx = np.mgrid[0:h // 2, 0:w // 2]
        rgb = np.zeros((h // 2, w // 2, 3))
        for _ in range(60):
            x, y, f = srng.uniform(15, w // 2 - 15), srng.uniform(15, h // 2 - 15), srng.uniform(2e3, 2e4)
            col = srng.uniform(0.7, 1.3, 3)
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.3 ** 2))
            for c in range(3):
                rgb[..., c] += f * col[c] * trans[c] * g / (2 * np.pi * 1.3 ** 2)
        raw[0::2, 0::2] += rgb[..., 0]; raw[0::2, 1::2] += rgb[..., 1]
        raw[1::2, 0::2] += rgb[..., 1]; raw[1::2, 1::2] += rgb[..., 2]
        p = Path(d) / name
        hd = fits.Header(); hd["BAYERPAT"] = "RGGB"; hd["FILTER"] = filt
        fits.writeto(p, raw.astype(np.float32), hd)
        return p

    def test_triband_with_blank_header_is_caught(self):
        with tempfile.TemporaryDirectory() as d:
            ref = self.frame(d, "ref.fit", (1, 1, 1), 1)
            same = self.frame(d, "same.fit", (1.05, 1.0, 0.95), 2)
            tri = self.frame(d, "tri.fit", (0.09, 0.05, 0.06), 3)
            lpro = self.frame(d, "lpro.fit", (0.8, 0.62, 0.75), 4, "LPro")
            self.assertTrue(checks.fingerprint(same, 300, ref, 300).cv_ok)
            fp = checks.fingerprint(tri, 300, ref, 300)
            self.assertFalse(fp.cv_ok)
            self.assertLess(fp.throughput, 0.15)
            self.assertFalse(checks.fingerprint(lpro, 300, ref, 300, "LPro").cv_ok)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class AavsoFile(unittest.TestCase):
    ROW = {"night": "2025-11-08", "reportable": True, "detected": True, "mag": 14.864, "err": 0.26,
           "mid_jd": 2460988.73979, "frames": "9x600s", "check_mag": 15.058, "n_comps": 57}

    def test_good_file(self):
        txt = aavso.write(None, "Nova M31 2025-10a", [self.ROW, {**self.ROW, "detected": False, "limit": 17.28,
                                                                   "mid_jd": 2460960.7}], "XXXX", "000-BQH-806",
                          "X43364UFS", "ZWO ASI2600MC Pro", [{"name": "Gaia, 1", "sep_arcsec": 13.5, "held_mag": 15.72}], "t")
        self.assertEqual(aavso.validate(txt, "XXXX"), [])
        lines = [l for l in txt.splitlines() if not l.startswith("#")]
        self.assertEqual(len(lines[0].split(",")), 15)
        self.assertTrue(lines[1].split(",")[2].startswith("<"))

    def test_colour_camera_files_say_dslr_and_six_decimal_jds(self):
        # AAVSO's rules: colour CMOS uses DSLR; Julian Dates take six digits after the decimal
        txt = aavso.write(None, "X", [self.ROW], "XXXX", "K", "C", "ZWO ASI2600MC Pro", [], "t")
        self.assertIn("#OBSTYPE=DSLR\n", txt)
        self.assertEqual(txt.splitlines()[-1].split(",")[1], "2460988.739790")
        old = txt.replace("#OBSTYPE=DSLR", "#OBSTYPE=CCD").replace("2460988.739790", "2460988.73979")
        probs = aavso.validate(old, "XXXX")
        self.assertTrue(any("#OBSTYPE" in p for p in probs), probs)
        self.assertTrue(any("six digits" in p for p in probs), probs)

    def test_unreportable_rows_never_written(self):
        txt = aavso.write(None, "X", [self.ROW, {**self.ROW, "reportable": False}], "XXXX", "K", "C", "cam", [], "t")
        self.assertEqual(len([l for l in txt.splitlines() if not l.startswith("#")]), 1)
        with self.assertRaises(aavso.FileError):
            aavso.line("X", {**self.ROW, "reportable": False, "flags": ["filter"]}, "K", "C", "cam", 5, [])

    def test_validator_catches_commas_and_bad_limits(self):
        bad = aavso.header("XXXX", "t") + "X,2460000.5,14.1,na,CV,NO,STD,ENSEMBLE,na,K,14,na,na,C,a, b\n"
        probs = aavso.validate(bad, "XXXX")
        self.assertTrue(any("16 fields" in p for p in probs))
        bad2 = aavso.header("XXXX", "t") + "X,2460000.5,14.1,na,CV,NO,STD,ENSEMBLE,na,K,14,na,na,C,ok\n"
        self.assertTrue(any("must have one" in p for p in aavso.validate(bad2, "XXXX")))


@unittest.skipUnless(HAVE, "engine libraries not installed here")
@unittest.skipUnless(HAVE, "engine libraries not installed here")
class GreenChannel(unittest.TestCase):
    """TW Tri: colour-camera measurements for AAVSO are the green channel, filter TG."""

    def test_green_cells_follow_the_bayer_order(self):
        from acave_transients import align
        a = np.zeros((4, 4), np.float32)
        a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2] = 1, 10, 100, 1000
        self.assertTrue(np.all(align.green_cells(a, "RGGB") == 110))    # G at cells 1 and 2
        self.assertTrue(np.all(align.green_cells(a, "GRBG") == 1001))   # G at cells 0 and 3

    def test_luminance_in_green_band_and_cache_keys_differ(self):
        import os
        from astropy.io import fits as afits
        from acave_transients import align
        with tempfile.TemporaryDirectory() as d:
            raw = np.zeros((8, 8), np.uint16)
            raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 0::2], raw[1::2, 1::2] = 100, 200, 300, 400
            h = afits.Header(); h["BAYERPAT"] = "RGGB"
            f = Path(d) / "Light_X_60s.fit"
            afits.PrimaryHDU(raw, h).writeto(f)
            old = os.environ.get(align.BAND_ENV)
            try:
                os.environ[align.BAND_ENV] = "L"
                lum, kl = align.luminance(f, calibrate=False), align.band_key()
                os.environ[align.BAND_ENV] = "G"
                grn, kg = align.luminance(f, calibrate=False), align.band_key()
            finally:
                os.environ.pop(align.BAND_ENV, None) if old is None else os.environ.__setitem__(align.BAND_ENV, old)
            self.assertTrue(np.all(lum == 1000))
            self.assertTrue(np.all(grn == 500))
            self.assertNotEqual(kl, kg)

    def test_aavso_file_says_tg_and_green(self):
        row = {**AavsoFile.ROW}
        txt = aavso.write(None, "TW Tri", [row], "XXXX", "000-BBD-106", "X43478COT", "ZWO ASI2600MC Pro", [], "t",
                          band="G")
        self.assertEqual(aavso.validate(txt, "XXXX"), [])
        line = [l for l in txt.splitlines() if not l.startswith("#")][0].split(",")
        self.assertEqual((line[0], line[4]), ("TW Tri", "TG"))
        self.assertIn("green channel", line[14])


class CloudGate(unittest.TestCase):
    def test_clouded_frames_are_measured_and_left_out(self):
        """A night whose first hour was clouded (frames down to 1 % of the light)."""
        sm, comps, check, others = field()
        clear = [render(sm, comps + others, seed=s) for s in range(4)]
        cloud = [500.0 + (render(sm, comps + others, seed=9) - 500.0) * t for t in (0.3, 0.05)]
        tr = align.transparency(clear + cloud, [300.0] * 6)
        self.assertTrue(all(abs(t - 1) < 0.1 for t in tr[:4]), tr)
        self.assertAlmostEqual(tr[4], 0.3, delta=0.05)
        self.assertLess(tr[5], 0.1)
        self.assertEqual(sum(t >= align.CLOUD_KEEP for t in tr), 4)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class CheckStarChoice(unittest.TestCase):
    def test_crowded_chart_star_is_passed_over(self):
        """The chart star nearest the nova sat in M 31's crowded disk and read 0.8 mag off."""
        from acave_transients.run import pick_checks
        scale = 4.46
        near = Star(10.0, 40.0, 15.2, "near-but-crowded")
        far = Star(10.05, 40.02, 14.9, "isolated")
        wrong_mag = Star(10.001, 40.001, 12.0, "too bright")
        field = [near, far, wrong_mag, Star(10.0 + 3 * scale / 3600 / np.cos(np.radians(40)), 40.0, 15.5, "crowder")]
        got = pick_checks([near, far, wrong_mag], field, 10.0, 40.0, 15.0, scale)
        self.assertEqual([s.name for s in got], ["isolated"])


GOLDEN = Path.home() / "ACave-dev" / "blink" / "m31"


@unittest.skipUnless(HAVE and (GOLDEN / "nights" / "2025-11-19_reference.fits").exists(), "M 31 golden data not here")
class GoldenM31(unittest.TestCase):
    """Nova M31 2025-10a on real nights: not seen 10-12 Oct 2025 UTC, about 14.8-15.0 in November.
    Expected values: the triple-checked results (the final AAVSO report files in the golden folder)."""

    @classmethod
    def setUpClass(cls):
        vsp = json.loads((GOLDEN / "nova" / "vsp.json").read_text())
        lcj = json.loads((GOLDEN / "nova" / "lightcurve.json").read_text())
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        vm = {}
        for s in vsp["photometry"]:
            v = [b["mag"] for b in s["bands"] if b["band"] == "V"]
            if v:
                c = SkyCoord(s["ra"], s["dec"], unit=(u.hourangle, u.deg))
                vm[s["auid"]] = Star(c.ra.deg, c.dec.deg, v[0], s["auid"])
        comps = [vm[a] for a in lcj["aavso"]["ensemble"] if a in vm]
        check = vm[lcj["aavso"]["check"]["auid"]]
        gaia = []
        for line in (GOLDEN / "solve" / "gaia_field.csv").read_text().splitlines()[1:]:
            f = line.split(",")
            try:
                gaia.append(Star(float(f[0]), float(f[1]), float(f[4]), "Gaia " + (f[6] or f"{f[0]} {f[1]}")))
            except (ValueError, IndexError):
                continue
        ref = np.nan_to_num(fits.getdata(GOLDEN / "nights" / "2025-11-19_reference.fits").astype(np.float32))
        sm = align.SkyMap(WCS(fits.getheader(GOLDEN / "solve" / "ref_solved.fit")), ref.shape[0])
        cls.solve = checks.solve_ok(ref, sm, [(s.ra, s.dec, s.mag) for s in gaia if s.mag < 13.5])
        rs = align.stars(ref, 4000)
        timing = json.loads((GOLDEN / "nova" / "timing.json").read_text())
        nds = []
        for n in ("2025-10-09", "2025-10-10", "2025-10-11", "2025-10-28", "2025-11-08", "2025-11-19", "2025-11-20",
                  "2025-11-22", "2025-12-01"):
            f = GOLDEN / "nights" / (n + ("_reference" if n == "2025-11-19" else "") + ".fits")
            img = np.nan_to_num(fits.getdata(f).astype(np.float32))
            M = np.array([[1, 0, 0], [0, 1, 0]], float) if "reference" in f.name else align.match(rs, align.stars(img, 4000))
            night = frames.Night(n, [frames.Frame(Path(n), timing[n]["jd"] - 0.0, 0.0001, "", "Light")])
            nds.append(target.NightData(night, img, M))
        nova = Star(9.70235, 40.768861, 15.0, "Nova M31 2025-10a")
        cls.lc = target.follow(nova, nds, sm, comps, check, gaia)
        cls.rows = {r["night"]: r for r in cls.lc.rows}

    def test_plate_solution_confirmed(self):
        self.assertTrue(self.solve[0], self.solve[1])

    def test_the_neighbour_is_found_and_held(self):
        nb = [n for n in self.lc.neighbours if abs(n["sep_arcsec"] - 13.5) < 1.0]
        self.assertEqual(len(nb), 1, self.lc.neighbours)
        self.assertAlmostEqual(nb[0]["held_mag"], 15.75, delta=0.2)

    def test_not_seen_before_the_eruption(self):
        for n, final in (("2025-10-09", 15.75), ("2025-10-10", 16.65), ("2025-10-11", 17.28)):
            r = self.rows[n]
            self.assertFalse(r["detected"], r)
            self.assertLess(abs(r["limit"] - final), 0.5, r)

    def test_november_magnitudes(self):
        for n, final in (("2025-10-28", 14.881), ("2025-11-08", 14.864), ("2025-11-19", 14.811),
                         ("2025-11-20", 14.949), ("2025-11-22", 14.859), ("2025-12-01", 14.940)):
            r = self.rows[n]
            self.assertTrue(r["detected"], r)
            self.assertLess(abs(r["mag"] - final), 0.1, (n, r["mag"], final))
            self.assertLess(r["offset_arcsec"], 3.0, r)


if __name__ == "__main__":
    unittest.main()


class CheckStarWidening(unittest.TestCase):
    """M 106 S1 and F1 at mag 15.4-15.9: no chart star within 1 mag failed the follow-up outright."""
    def setUp(self):
        from acave_transients import run
        self.run = run
        S = run.Star
        self.chart = [S(186.30, 48.80, 13.6, "A"), S(186.40, 48.90, 12.1, "B")]
        self.gaia = [S(186.30, 48.80, 13.6, "g1"), S(186.40, 48.90, 12.1, "g2"), S(186.32, 48.86, 15.2, "g3")]

    def test_one_mag_as_before(self):
        got, how = self.run.pick_checks_widening(self.chart, self.gaia, 186.34, 48.86, 13.2, 2.0)
        self.assertEqual((got[0].name, how), ("A", ""))

    def test_two_mags_then_any_said_so(self):
        got, how = self.run.pick_checks_widening(self.chart, self.gaia, 186.34, 48.86, 15.4, 2.0)
        self.assertEqual(got[0].name, "A")
        self.assertIn("within 2 mag", how)
        got, how = self.run.pick_checks_widening(self.chart, self.gaia, 186.34, 48.86, 17.0, 2.0)
        self.assertEqual(got[0].name, "A")
        self.assertIn("nearest in brightness", how)

    def test_no_chart_star_a_gaia_star_not_for_aavso(self):
        got, how = self.run.pick_checks_widening([], self.gaia, 186.34, 48.86, 15.4, 2.0)
        self.assertTrue(got[0].name.startswith("Gaia"))
        self.assertIn("not for AAVSO", how)
