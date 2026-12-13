"""The Transients search (Mac side): what a spot must pass before it is shown, on synthetic star fields; and the
golden M 31 search on the real nights (opt-in: ACAVE_GOLDEN_SEARCH=1, needs the archive share, Siril and the internet)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np

try:
    from acave_transients import search, search_report
    from acave_transients.photometry import Star
    from test_transient_engine import field, render, offset_star
    HAVE = True
except ImportError:   # the Pi's test run: the engine's libraries live on the processing computer only
    HAVE = False

SKY = 500.0


def scene(extra_ref=(), extra_h1=(), extra_h2=(), seed=3, hot_h1=None):
    """(night, ref, h1, h2, mask, sm): a deep reference, a night made of two halves (each twice the noise)."""
    sm, comps, check, others = field(seed=seed)
    base = comps + [check] + others
    ref = render(sm, base, noise=3.0, seed=10, extra=extra_ref) - SKY
    h1 = render(sm, base, noise=6.0 * np.sqrt(2), seed=11, extra=extra_h1) - SKY
    h2 = render(sm, base, noise=6.0 * np.sqrt(2), seed=12, extra=extra_h2) - SKY
    if hot_h1 is not None:   # a cosmic ray: sharp, bright, in one frame (so one half) only
        x, y = hot_h1
        yy, xx = np.mgrid[-4:5, -4:5]
        h1[y - 4:y + 5, x - 4:x + 5] += 4000 * np.exp(-(xx ** 2 + yy ** 2) / (2 * 0.7 ** 2))
    night = (h1 + h2) / 2
    mask = np.zeros(ref.shape, bool)
    mask[30:-30, 30:-30] = True
    return night, ref, h1, h2, mask, sm


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Mismatch(unittest.TestCase):
    """M 81: 22 false "new" sources, 13 of them catalogued stars all 1.47-1.64x brighter."""

    def spots(self, ratios, ref=50000.0):
        return [{"kind": "brighter / new", "night_light": ref * r, "ref_light": ref} for r in ratios]

    def test_many_stars_changing_together_is_a_mismatch(self):
        sp = self.spots([1.47, 1.54, 1.57, 1.53, 1.50, 1.51, 1.64, 0.35, 2.3])
        got = search.common_ratio(sp, 100.0)
        self.assertIsNotNone(got)
        self.assertEqual(got[0], 7)
        self.assertAlmostEqual(got[1], 1.53, delta=0.05)
        # only those spots are set aside, never the others (a nova among them stays a change)
        self.assertEqual([("common" in c) for c in sp], [True] * 7 + [False, False])

    def test_a_few_real_changes_are_not(self):
        self.assertIsNone(search.common_ratio(self.spots([1.5, 1.55, 3.0, 0.4]), 100.0))   # under COMMON_MIN
        self.assertIsNone(search.common_ratio(self.spots([1.2, 1.9, 2.8, 4.0, 6.5, 0.3]), 100.0))  # all different
        new = [{"kind": "brighter / new", "night_light": 5000.0, "ref_light": 10.0} for _ in range(6)]
        self.assertIsNone(search.common_ratio(new, 100.0))   # new stars (nothing there before) never count

    def test_three_stars_agreeing_closely_are_a_mismatch(self):
        # M 106: three Gaia stars x1.49, 1.51, 1.51 on one night; a mover on that night never counts
        sp = self.spots([1.49, 1.51, 1.51]) + [{"kind": "moving", "night_light": 9e9, "ref_light": -272.0}]
        got = search.common_ratio(sp, 100.0)
        self.assertIsNotNone(got)
        self.assertEqual(got[0], 3)
        self.assertEqual([("common" in c) for c in sp], [True, True, True, False])
        # three real changes that only roughly agree are kept
        self.assertIsNone(search.common_ratio(self.spots([1.4, 1.5, 1.6]), 100.0))
        # a close pair among many different changes is not a group
        self.assertIsNone(search.common_ratio(self.spots([1.50, 1.51, 1.52, 2.5, 3.3, 0.4, 0.7]), 100.0))

    def test_faint_catalogue_stars_count_as_on_a_star(self):
        # M 101: G 14-15 stars with ~5000-7500 of light against noise ~300, all ~0.5x
        sp = [{"kind": "fainter / gone", "night_light": r * f, "ref_light": f}
              for r, f in [(0.44, 6494), (0.5, 6173), (0.5, 5211), (0.51, 7522), (0.46, 5623), (0.51, 5111)]]
        got = search.common_ratio(sp, 302.0)
        self.assertIsNotNone(got)
        self.assertEqual(got[0], 6)

    def test_reference_prefers_the_newest_setup_when_deep_enough(self):
        old, new = ("ZWO ASI2600MM", 300, 1, 360), ("ZWO ASI2600MM", 60, 1, 360)
        # M 81: 2025 5x300 s against 2026 10x60 s nights
        expo = {"2025-11-08": 1500, "2026-11-15": 240, "2026-11-16": 600, "2026-11-19": 600}
        setups = {"2025-11-08": old, "2026-11-15": new, "2026-11-16": new, "2026-11-19": new}
        self.assertEqual(search.pick_reference(list(expo), expo, setups, "2026-11-19"), "2026-11-19")
        # M 31: 20x300 s stays (600 s is a tenth of it)
        expo["2025-11-08"] = 6180
        self.assertEqual(search.pick_reference(list(expo), expo, setups, "2026-11-19"), "2025-11-08")
        # all one setup: the deepest, as before
        self.assertEqual(search.pick_reference(["a", "b"], {"a": 600, "b": 1800}, {"a": new, "b": new}, "a"), "b")

    def test_flat_topped_stars_are_masked(self):
        rng = np.random.default_rng(1)
        img = rng.normal(0, 3, (400, 400))
        yy, xx = np.mgrid[:400, :400]
        stars = []
        for i in range(60):
            x, y = 20 + (i % 10) * 36, 20 + (i // 10) * 60
            amp = 200 + 40 * i
            g = amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.3 ** 2))
            if i >= 55:   # the five brightest clipped in their frames: a flat top
                g = np.minimum(g * 3, amp * 0.9)
            img += g
            stars.append([x, y, amp])
        mask, n = search.flat_topped(img, np.array(stars, float))
        self.assertGreaterEqual(n, 4)
        self.assertTrue(mask[20 + 5 * 60, 20 + 5 * 36])        # star 55: masked
        self.assertFalse(mask[20 + 1 * 60, 20 + 0 * 36])       # a faint unclipped star: not


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Find(unittest.TestCase):
    def test_a_new_star_in_both_halves_is_found(self):
        sm = field(seed=3)[0]
        new = offset_star(sm, 333.0, 222.0, "new", 14.0)
        night, ref, h1, h2, mask, _ = scene(extra_h1=[new], extra_h2=[new])
        spots, _ = search.find(night, ref, h1, h2, mask)
        hit = [c for c in spots if np.hypot(c["x"] - 333, c["y"] - 222) < 2]
        self.assertEqual(len(hit), 1, spots)
        self.assertEqual(hit[0]["kind"], "brighter / new")
        self.assertTrue(all(v >= search.HALF_SIGMA for v in hit[0]["half_sigma"]))
        self.assertEqual(len(spots), 1, "the steady stars must subtract away")

    def test_a_star_that_is_gone_is_found(self):
        sm = field(seed=3)[0]
        old = offset_star(sm, 150.0, 410.0, "old", 13.5)
        night, ref, h1, h2, mask, _ = scene(extra_ref=[old])
        spots, _ = search.find(night, ref, h1, h2, mask)
        hit = [c for c in spots if np.hypot(c["x"] - 150, c["y"] - 410) < 2]
        self.assertEqual([c["kind"] for c in hit], ["fainter / gone"])

    def test_a_cosmic_ray_in_one_half_is_left_out(self):
        night, ref, h1, h2, mask, _ = scene(hot_h1=(420, 180))
        spots, why = search.find(night, ref, h1, h2, mask)
        self.assertFalse([c for c in spots if np.hypot(c["x"] - 420, c["y"] - 180) < 3], spots)
        self.assertTrue(any("one half" in k for k in why), why)

    def test_a_mover_is_one_moving_spot(self):
        sm = field(seed=3)[0]
        a, b = offset_star(sm, 250.0, 300.0, "rock", 13.0), offset_star(sm, 256.0, 300.0, "rock", 13.0)
        night, ref, h1, h2, mask, _ = scene(extra_h1=[a], extra_h2=[b])
        spots, _ = search.find(night, ref, h1, h2, mask)
        mv = [c for c in spots if c["kind"] == "moving"]
        self.assertEqual(len(mv), 1, spots)
        self.assertGreater(mv[0]["shift_px"], 4)


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Sources(unittest.TestCase):
    def spot(self, night, x, y, kind="brighter / new", sigma=10.0, **kw):
        return {"night": night, "x": x, "y": y, "kind": kind, "sigma": sigma, "change": 1000.0, "id": f"{night}_{x}", **kw}

    def test_grouped_by_place_across_nights_movers_apart(self):
        g = search.group([self.spot("a", 100, 100), self.spot("b", 101.2, 100.5), self.spot("c", 100.4, 99.6),
                          self.spot("b", 300, 300), self.spot("a", 100.5, 100.2, "moving", half_xy=[(99, 100), (102, 100)])])
        sizes = sorted(len(s) for s in g)
        self.assertEqual(sizes, [1, 1, 3])

    def test_same_night_twice_is_not_one_source(self):
        g = search.group([self.spot("a", 100, 100), self.spot("a", 101, 100)])
        self.assertEqual(len(g), 2)

    def test_beside_a_much_brighter_star_is_flagged(self):
        stars = np.array([[105.0, 100.0, 1.0], [300.0, 300.0, 1.0]])
        light = np.array([50000.0, 50000.0])
        c = self.spot("a", 100, 100)
        self.assertGreater(search.beside_bright(c, stars, light, 3.0), search.BRIGHT_RATIO)
        self.assertIsNone(search.beside_bright(self.spot("a", 200, 200), stars, light, 3.0))

    def test_identify_names_known_and_admits_unknown(self):
        srcs = [{"ra": 10.0, "dec": 40.0, "spots": [{"night": "n1"}]},
                {"ra": 10.1, "dec": 40.1, "spots": [{"night": "n1"}]},
                {"ra": 10.2, "dec": 40.2, "spots": [{"night": "n2"}]}]
        def skybot(ra, dec, jd, r):
            if jd == 2.0:
                raise OSError("down")
            return []
        L = {"vsx": lambda ra, dec, r: [{"name": "V1", "ra": 10.0, "dec": 40.0005, "type": "M", "max": "", "min": ""}],
             "mpe": lambda: [], "skybot": skybot}
        steps = []
        search.identify(srcs, {"n1": 1.0, "n2": 2.0}, "M 33", Path("/nonexistent"), lambda *a: steps.append(a), L)
        self.assertIs(srcs[0]["identified"], True)
        self.assertEqual(srcs[0]["known"][0]["name"], "V1")
        self.assertIs(srcs[1]["identified"], False)
        self.assertIsNone(srcs[2]["identified"], "SkyBoT did not answer for that night: unknown, not unidentified")
        self.assertTrue(any(s[0].startswith("lookup asteroids n2") and not s[1] for s in steps))

    def test_identify_cone_reaches_a_source_in_the_corner(self):
        """M 33: TW Tri (a dwarf nova in outburst) sat 1.22 deg from the sources' centre, diagonally;
        a cone of the largest RA or Dec offset (1.17 deg) missed it, so it read "unidentified"."""
        S = [(22.71606, 31.647551), (22.772183, 31.272817), (22.919751, 31.354753), (24.154051, 32.011015)]
        srcs = [{"ra": r, "dec": d, "spots": [{"night": "n1"}]} for r, d in S]
        tw = {"name": "TW Tri", "ra": 24.15419, "dec": 32.01112, "type": "UGZ", "max": "13.0", "min": "17.2"}

        def vsx(ra, dec, r):   # a real cone: only what lies within r
            return [tw] if search._sep(ra, dec, tw["ra"], tw["dec"]) / 3600 <= r else []
        L = {"vsx": vsx, "mpe": lambda: [], "skybot": lambda *a: []}
        search.identify(srcs, {"n1": 1.0}, "M 33", Path("/nonexistent"), lambda *a: None, L)
        self.assertIs(srcs[3]["identified"], True)
        self.assertEqual(srcs[3]["known"][0]["name"], "TW Tri")

    def test_known_names_link_to_their_record_and_say_the_reference_night(self):
        """M 74: an S1 "gone" on two nights was (726) Joella on the reference night."""
        from acave_transients.search_report import known_html
        html = known_html([
            {"catalogue": "SkyBoT (MPC orbits)", "name": "(726) Joella", "number": 726, "sep_arcsec": 11.0,
             "night": "2026-12-04", "matched_night": "2026-12-01", "in_reference": True},
            {"catalogue": "SkyBoT (MPC orbits)", "name": "(726) Joella", "number": 726, "sep_arcsec": 10.5,
             "night": "2026-11-17", "matched_night": "2026-12-01", "in_reference": True}])
        self.assertEqual(html.count("<b>(726) Joella</b>"), 1, "one line per object")
        self.assertEqual(html.count("Follow its path"), 1, "one path follow-up link per minor planet")
        self.assertIn("reference night 2026-12-01", html)
        self.assertIn("minorplanetcenter.net/db_search/show_object?object_id=726", html)
        self.assertIn("ssd.jpl.nasa.gov", html)
        v = known_html([{"catalogue": "VSX", "name": "TW Tri", "type": "UGZ", "sep_arcsec": 0.6}])
        self.assertNotIn("Follow its path", v, "a variable star has no path to follow")
        self.assertIn("vsx.aavso.org/index.php?view=results.get&amp;ident=TW+Tri", v)

    def test_report_puts_repeated_unidentified_first_and_draws_nothing(self):
        r = {"engine": "t", "target": "M 31", "reference": "2025-11-19", "steps": [{"step": "frames", "ok": True, "why": "x"}],
             "nights": {"2025-11-08": {"mid_utc": "2025-11-09T05:48:00", "frames": "9x600s", "searched": True, "spots": 1,
                                       "depth_mag": 18.1, "fwhm_px": 2.1}},
             "summary": {"searched": 1, "sources": 1, "unidentified": 1, "unknown": 0, "known": 0, "repeated_unidentified": 1},
             "sources": [{"ra": 9.7, "dec": 40.7, "rank": 0, "moving": False, "flags": [], "nights": ["2025-11-08", "2025-11-20"],
                          "known": [], "identified": False, "gaia": None, "max_sigma": 9,
                          "spots": [{"night": "2025-11-08", "kind": "brighter / new", "sigma": 9.0, "half_sigma": [5.0, 6.0],
                                     "change_mag": 15.2, "id": "s1"}]}]}
        tile = np.full((60, 60), 7, np.uint8)
        page = search_report.build(r, {"s1": [tile, tile, tile]})
        self.assertIn("Look at this", page)
        self.assertIn("1 unidentified source on more than one night", page)
        self.assertEqual(page.count("<img"), 3)
        self.assertNotIn("<script", page)


GOLDEN_FOLDERS = Path.home() / "ACave-dev" / "transients" / "m31_folders.txt"


@unittest.skipUnless(HAVE and os.environ.get("ACAVE_GOLDEN_SEARCH") == "1" and GOLDEN_FOLDERS.exists(),
                     "golden search: set ACAVE_GOLDEN_SEARCH=1 (needs the archive share, Siril and the internet)")
class GoldenM31Search(unittest.TestCase):
    """Real M 31 nights: the search must find Nova M31 2025-10a, name it from VSX, and not drown it."""

    @classmethod
    def setUpClass(cls):
        out = Path.home() / "ACave-dev" / "transients" / "search-m31"
        # the archive share can mount with or without a "-1" suffix
        folders = [next((v for v in (x, x.replace("AstronomyProjects-1/", "AstronomyProjects/"),
                                     x.replace("AstronomyProjects/", "AstronomyProjects-1/")) if Path(v).exists()), x)
                   for x in GOLDEN_FOLDERS.read_text().splitlines() if x]
        assert search.main(["--frames", "M 31", "--out", str(out), *folders]) == 0
        cls.r = json.loads((out / "result.json").read_text())

    def test_the_nova_is_found_and_named(self):
        nova = [s for s in self.r["sources"] if search._sep(s["ra"], s["dec"], 9.70250, 40.76894) < 5]
        self.assertEqual(len(nova), 1, [(s["ra"], s["dec"]) for s in self.r["sources"]][:20])
        self.assertIn("Nova M31 2025-10a", [k["name"] for k in nova[0]["known"]])
        # in these three folders only 2025-10-11 shows it. Its other night, 2025-10-10, has 2 frames
        # and is not searched (below MIN_FRAMES)
        self.assertIn("2025-10-11", nova[0]["nights"])

    def test_not_drowned(self):
        self.assertLessEqual(self.r["summary"]["unidentified"], 25, self.r["summary"])


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class AsteroidTracks(unittest.TestCase):
    """M 33's S7 and S2 and other marks were one asteroid (1991 PN13): its path on the blink."""

    def test_tracks_in_the_field_brighter_than_the_limit_cached_per_night(self):
        import tempfile
        from acave_transients import search

        class Sky:   # 1 arcsec a pixel round RA 180, Dec 0
            def to_sky(self, x, y):
                return 180.0 + (x - 300) / 3600, 0.0 - (y - 200) / 3600

            def to_pixel(self, ra, dec):
                return 300 + (ra - 180.0) * 3600, 200 - dec * 3600

        asked = []
        def ask(ra, dec, jd, radius):
            asked.append(jd)
            d = (jd - 100) * 0.01   # 36 arcsec a day
            return [{"name": "1991 PN13", "class": "MB", "vmag": 15.8, "ra": 180.0 + d, "dec": 0.0},
                    {"name": "faint", "class": "MB", "vmag": 19.5, "ra": 180.0, "dec": 0.0},
                    {"name": "outside", "class": "MB", "vmag": 12.0, "ra": 181.0, "dec": 0.0},
                    {"name": "no mag", "class": "MB", "vmag": None, "ra": 180.0, "dec": 0.0}]
        with tempfile.TemporaryDirectory() as d:
            steps = []
            nights = {"2026-11-16": 100.0, "2026-11-17": 101.0, "2026-11-19": 103.0}
            t = search.asteroid_tracks(Sky(), (400, 600), nights, 17.5, Path(d), lambda *a: steps.append(a), ask)
            self.assertEqual([x["name"] for x in t], ["1991 PN13"])
            self.assertEqual([p["night"] for p in t[0]["points"]], sorted(nights))
            self.assertAlmostEqual(t[0]["points"][2]["x"] - t[0]["points"][0]["x"], 108.0, places=0)
            self.assertTrue(steps[-1][1])
            search.asteroid_tracks(Sky(), (400, 600), nights, 17.5, Path(d), lambda *a: None, ask)
            self.assertEqual(len(asked), 3)                     # the second run asked nothing: cached


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class LinkMovers(unittest.TestCase):
    """M 33: S7, S2 and other marks over 3 nights were the same object. 1991 PN13's path
    (JPL): two nights over the search's limit, three under it; its speed changed from 21 to 16 arcsec an hour."""

    PN13 = {"2026-11-16": (2461361.583, 22.91943, 31.35516), "2026-11-17": (2461362.498, 22.77109, 31.27324),
            "2026-11-19": (2461364.438, 22.48039, 31.09636), "2026-11-20": (2461365.564, 22.32683, 30.99214),
            "2026-11-21": (2461366.526, 22.20463, 30.90245)}

    def _points(self, strong=("2026-11-16", "2026-11-17"), noise=60, seed=3):
        from acave_transients import search  # noqa: F401
        rng = np.random.default_rng(seed)
        pts = {}
        for n, (jd, ra, dec) in self.PN13.items():
            q = [{"id": f"{n}_x{i}", "night": n, "ra": 23.4 + rng.uniform(-1.5, 1.5), "dec": 30.7 + rng.uniform(-1, 1),
                  "sigma": 4.0, "faint": True, "x": 0.0, "y": 0.0} for i in range(noise)]
            q.append({"id": f"{n}_pn13", "night": n, "ra": ra + rng.normal(0, 0.4 / 3600), "dec": dec + rng.normal(0, 0.4 / 3600),
                      "sigma": 12.0 if n in strong else 4.2, "faint": n not in strong, "x": 0.0, "y": 0.0})
            pts[n] = q
        return pts, {n: v[0] for n, v in self.PN13.items()}

    def test_the_asteroid_is_linked_over_five_nights_among_chance_spots(self):
        from acave_transients import search
        pts, jd = self._points()
        chains = search.link_movers(pts, jd)
        pn = [c for c in chains if any(q["id"].endswith("_pn13") for q in c)]
        self.assertEqual(len(pn), 1)
        self.assertEqual([q["id"] for q in pn[0]], [f"{n}_pn13" for n in sorted(self.PN13)])   # all five, nothing else
        self.assertFalse([c for c in chains if not any(q["id"].endswith("_pn13") for q in c)])  # no chance chains

    def test_faint_spots_alone_need_a_fourth_night(self):
        from acave_transients import search
        pts, jd = self._points(strong=(), noise=0)
        three = {n: pts[n] for n in list(sorted(pts))[:3]}
        self.assertEqual(search.link_movers(three, {n: jd[n] for n in three}), [])
        self.assertEqual(len(search.link_movers(pts, jd)), 1)

    def test_a_star_that_stays_put_is_not_a_mover(self):
        from acave_transients import search
        pts = {n: [{"id": n, "night": n, "ra": 23.0, "dec": 31.0, "sigma": 9.0, "x": 0.0, "y": 0.0}] for n in self.PN13}
        self.assertEqual(search.link_movers(pts, {n: v[0] for n, v in self.PN13.items()}), [])


class SurveyHistory(unittest.TestCase):
    """History and survey pictures (M 33 S1: steady in Pan-STARRS and ZTF for years)."""

    def test_record_picture_and_link_cached_and_a_failure_said(self):
        import tempfile
        from acave_transients import history
        calls = []
        asks = {"ps1": lambda ra, dec: calls.append("ps1") or {"n": 83, "g": 14.2, "r": 13.47, "i": 13.2, "g_std": 0.013, "r_std": None},
                "ztf": lambda ra, dec: calls.append("ztf") or {"g": {"n": 84, "first": "2018-08-08", "last": "2023-09-25",
                                                                      "median": 14.234, "std": 0.016, "min": 14.2, "max": 14.28}},
                "picture": lambda ra, dec: (_ for _ in ()).throw(OSError("down"))}
        with tempfile.TemporaryDirectory() as d:
            h = history.lookup(23.950039, 30.38735, Path(d), asks)
            self.assertEqual(h["failed"], ["Pan-STARRS picture"])           # said, not taken for "nothing there"
            self.assertIn("aladin.cds.unistra.fr", h["aladin"])
            line = history.summary(h)
            self.assertIn("Pan-STARRS 2010-14: g 14.20 ±0.01", line)
            self.assertIn("ZTF g: 84 nights 2018-2023", line)
            self.assertIn("not reachable: Pan-STARRS picture", line)
            asks["picture"] = lambda ra, dec: calls.append("pic") or b"\xff\xd8jpeg"
            h2 = history.lookup(23.950039, 30.38735, Path(d), asks)
            self.assertEqual(calls, ["ps1", "ztf", "pic"])                  # answers kept; only the failed one asked again
            self.assertTrue(h2["picture"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(history.summary({"ps1": {}, "ztf": {}}), "Pan-STARRS 2010-14: no star listed here · ZTF: no light curve here")


class TessEventRecord(unittest.TestCase):
    """The TESS check: did ZTF see the spot brighten round the TESS peak?"""

    def _rows(self, jump):
        rows = []
        for k in range(40):   # a steady star, 2" away, baseline long before and after
            mjd = 59000 + k * 10 if k < 20 else 60500 + k
            rows.append({"oid": "1", "mjd": str(mjd), "mag": str(15.0 + (0.01 if k % 2 else -0.01)), "filtercode": "zr",
                         "catflags": "0", "ra": "10.0005", "dec": "20.0"})
        for d in (-3, 2, 9):
            rows.append({"oid": "1", "mjd": str(60000 + d), "mag": str(15.0 - (jump if d == 2 else 0)), "filtercode": "zr",
                         "catflags": "0", "ra": "10.0005", "dec": "20.0"})
        return rows

    def test_confirmed_when_zr_brighter_in_the_window(self):
        from acave_transients import history
        e = history.ztf_event(10.0, 20.0, 60000.0, rows=self._rows(0.8), event_mag=15.0)
        self.assertTrue(e["confirmed"])
        self.assertIn("0.80 mag brighter", e["verdict"])
        self.assertEqual(e["nights_in_window"], 3)

    def test_one_point_or_too_little_light_is_not_a_confirmation(self):
        """NGC 1068 S31_002: a 20th-mag star 0.8 mag up on one night is not a mag 16 TESS event."""
        from acave_transients import history
        rows = self._rows(0.8)
        for q in rows:
            q["mag"] = str(float(q["mag"]) + 5.0)          # the same star at 20th magnitude
        e = history.ztf_event(10.0, 20.0, 60000.0, rows=rows, event_mag=16.0)
        self.assertFalse(e["confirmed"])
        self.assertIn("far too little light", e["verdict"])
        rows = self._rows(0.6)                               # one night 0.6 up, 60x the scatter: held
        e = history.ztf_event(10.0, 20.0, 60000.0, rows=rows, event_mag=15.5)
        self.assertTrue(e["confirmed"])

    def test_steady_is_said_but_never_rules_it_out(self):
        from acave_transients import history
        e = history.ztf_event(10.0, 20.0, 60000.0, rows=self._rows(0.05))
        self.assertFalse(e["confirmed"])
        self.assertIn("would not show here", e["verdict"])
        e = history.ztf_event(10.0, 20.0, 50000.0, rows=self._rows(0.8))
        self.assertEqual(e["verdict"], "ZTF did not look here round the event")


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class BlinkViewer(unittest.TestCase):
    """The search's nights stacked up to blink by eye, with the coordinates under the pointer."""

    def test_the_page_has_every_night_one_stretch_and_a_solved_grid(self):
        from acave_transients import blink

        class Sky:   # a plain tangent-free sky: 1 arcsec a pixel round RA 180, Dec 45
            def to_sky(self, x, y):
                return 180.0 + (x - 300) / 3600 / 0.7071, 45.0 - (y - 200) / 3600

            def to_pixel(self, ra, dec):
                return 300 + (ra - 180.0) * 3600 * 0.7071, 200 - (dec - 45.0) * 3600

        rng = np.random.default_rng(1)
        ref = rng.normal(0, 1, (400, 600)).astype(np.float32)
        ref[200, 300] = 500.0
        bk = blink.Blink(ref, Sky(), "Test", "2026-11-19")
        night = ref.copy(); night[100, 100] = 400.0
        bk.add("2026-11-16", night, "aligned and matched to the reference")
        page = bk.build([{"x": 100.0, "y": 100.0, "ra": 180.0, "dec": 45.0, "nights": ["2026-11-16"], "rank": 1}],
                        {"2026-11-16": {"frames": "6x60s"}})
        self.assertEqual(page.count("data:image/jpeg;base64,"), 2)
        self.assertIn('"reference": "2026-11-19"', page)
        # a timeline: the nights in date order, the reference where it falls (how the M 31 nova was found by eye)
        self.assertLess(page.index('alt="2026-11-16"'), page.index('alt="2026-11-19"'))
        self.assertIn('"ref": 1', page)
        self.assertIn("[hidden] { display:none !important; }", page)   # only the chosen night shows
        self.assertIn("RA ", page)
        g = bk.grid()
        self.assertAlmostEqual(g["ra"][0][0], Sky().to_sky(0, 0)[0], places=5)
        self.assertTrue(bk.lines(g))   # RA and Dec lines to switch on
        # one stretch: the same pixel value is the same grey in every night's picture
        self.assertEqual(bk.frames[0]["img8"][50, 50], bk.frames[1]["img8"][50, 50])


class KnownAsteroidSeen(unittest.TestCase):
    """(7419) 1991 PN13 on M 33: each night of a known asteroid's path says whether the
    search saw it: a source S<n>, the faint list, or not seen."""

    def test_sources_faint_and_not_seen(self):
        from acave_transients.search import mark_seen
        tracks = [{"name": "(7419) 1991 PN13", "points": [
            {"night": "2026-11-16", "ra": 22.9195, "dec": 31.3552, "vmag": 15.8, "x": 1, "y": 1},
            {"night": "2026-11-21", "ra": 22.20466, "dec": 30.90248, "vmag": 15.9, "x": 2, "y": 2},
            {"night": "2026-11-22", "ra": 22.1, "dec": 30.8, "vmag": 15.9, "x": 3, "y": 3}]},
            {"name": "far away", "points": [{"night": "2026-11-16", "ra": 10.0, "dec": 10.0, "vmag": 18, "x": 0, "y": 0}]}]
        sources = [{"ra": 24.15, "dec": 32.01, "spots": [{"night": "2026-11-16", "sigma": 22}]},
                   {"ra": 22.9198, "dec": 31.3547, "spots": [{"night": "2026-11-16", "sigma": 8.0}]}]
        faint = {"2026-11-21": [{"ra": 22.20432, "dec": 30.90208, "sigma": 3.4}]}
        caught = mark_seen(tracks, sources, faint)
        self.assertEqual([c["name"] for c in caught], ["(7419) 1991 PN13"])
        self.assertEqual([n["seen"] for n in caught[0]["nights"]], ["S2", "faint", ""])
        self.assertEqual(caught[0]["nights"][1]["sigma"], 3.4)
        self.assertEqual(tracks[1]["points"][0]["seen"], "")
