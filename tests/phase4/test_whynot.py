"""Why not caught? The verdict from the measurements, and two local models agreeing on the words."""

from __future__ import annotations

import unittest

import _path  # noqa: F401

try:
    from acave_transients import explain, whynot
    HAVE = True
except ImportError:
    HAVE = False

F1 = {"target": "M 74", "night": "2026-11-17", "reference": "2026-12-01", "inside_frame": True, "night_searched": True,
      "sn_at_point": 0.1, "night_depth_G": 15.36, "in_sources": [], "in_faint_list": [],
      "asteroids": [{"name": "(5222) Ioffe", "number": 5222, "V": 16.3, "arcsec": 5.4}]}


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Verdict(unittest.TestCase):
    def test_f1_on_17_nov(self):
        v = whynot.verdict(F1)
        self.assertIn("no light above the noise", v)
        self.assertIn("(5222) Ioffe", v)
        self.assertIn("G 15.36", v)

    def test_each_reason(self):
        self.assertIn("outside", whynot.verdict({**F1, "inside_frame": False}))
        self.assertIn("reference night", whynot.verdict({**F1, "night": "2026-12-01"}))
        self.assertIn("did list it: source S2", whynot.verdict({**F1, "in_sources": [{"n": 2, "known": []}]}))
        self.assertIn("only faintly", whynot.verdict({**F1, "in_faint_list": [{"sigma": 4.1}]}))
        self.assertIn("some light", whynot.verdict({**F1, "sn_at_point": 4.5}))


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class TwoModels(unittest.TestCase):
    def test_agreement_after_a_correction(self):
        said = []

        def ask(model, system, user):
            said.append(model)
            if "check" in system:   # the reviewer
                return "AGREE" if "15.36" in user.split("Explanation:")[-1] else "DISAGREE: say how deep the night reached"
            return ("Nothing showed there: Ioffe at 16.3 was fainter than the night's 15.36." if "reviewer says" in user
                    else "Nothing showed there: Ioffe was too faint.")
        e = explain.negotiate(F1, ask=ask)
        self.assertTrue(e["agreed"], e)
        self.assertEqual(e["rounds"], 2)
        self.assertIn("15.36", e["text"])

    def test_an_invented_number_is_caught_by_code(self):
        def ask(model, system, user):
            return "AGREE" if "check" in system else "Ioffe was at magnitude 17.9."
        e = explain.negotiate(F1, ask=ask)
        self.assertFalse(e["agreed"])
        self.assertIn("17.9", e["disagreement"])

    def test_no_models_leaves_the_verdict(self):
        def ask(*a):
            raise OSError("connection refused")
        e = explain.negotiate(F1, ask=ask)
        self.assertEqual(e["text"], "")
        self.assertIn("no explanation in words", e["how"])



class NoRawWcs(unittest.TestCase):
    """trackstack, whynot and blindmove once called the FITS WCS directly and every position came out mirrored
    top-to-bottom (FITS rows count from the bottom, our arrays from the top). align.SkyMap does the flip; nothing in
    the engine may go around it."""

    def test_engine_uses_skymap(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[2] / "phase4" / "acave_transients"
        raw = ("all_world2pix", "all_pix2world", "wcs_world2pix")
        bad = [f"{p.name}: {r}" for p in sorted(root.glob("*.py")) if p.name not in ("align.py", "coverage.py")
               for r in raw if r in p.read_text()]
        self.assertEqual(bad, [])


class ExactRule(unittest.TestCase):
    """The "why not caught?" answer names the exact rule: M 74 F1 = (5222) Ioffe on 17 Nov."""

    F = {"night": "2026-11-17", "reference": "2026-12-01", "inside_frame": True, "night_searched": True,
         "sn_at_point": 10.0, "asteroids": [{"name": "(5222) Ioffe", "number": 5222, "V": 16.3, "arcsec": 0.2}],
         "detector_replay": {"in_mask": True, "detector_max_near": 6.2,
                             "as_searched": {"rule": "too small a change", "sigma": 6.2, "aperture_r": 5,
                                             "change_sigma": 1.66, "needed_sigma": 6.0, "sign": 1},
                             "today": {"rule": "found", "sigma": 6.2, "aperture_r": 2, "change_sigma": 10.27,
                                       "half_sigma": [6.8, 9.7], "sign": 1}}}

    def test_verdict_names_rule_numbers_object_and_today(self):
        v = whynot.verdict(dict(self.F))
        for part in ("brightness test failed", "1.66 sigma", "5-px aperture", "needs 6.0", "Today's search",
                     "finds it", "6.8 and 9.7 sigma in each half", "(5222) Ioffe", "V 16.3"):
            self.assertIn(part, v)

    def test_no_spot_considered(self):
        f = dict(self.F, detector_replay={"detector_max_near": 1.4, "as_searched": None, "today": None})
        self.assertIn("no spot there was even considered", whynot.verdict(f))

    def test_wording_checks(self):
        f = explain.brief(dict(self.F, verdict=whynot.verdict(dict(self.F)), night_left_out_counts={"x": 1}))
        self.assertNotIn("night_left_out_counts", f)
        bad = explain.problems("Some light was seen; similar results are routinely processed this way.", f)
        self.assertTrue(any("Ioffe" in b for b in bad))
        self.assertTrue(any("routinely" in b for b in bad))
        good = ("On 2026-11-17 the light at F1 was (5222) Ioffe. The search's brightness test, in a 5-px aperture, "
                "gave 1.66 sigma where 6.0 was needed; today's search finds it.")
        self.assertEqual(explain.problems(good, f), [])


if __name__ == "__main__":
    unittest.main()
