"""Colour calibration through the light's own filter."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "processing" / "acave_processing" / "pipeline"))
import spcc_filters as sf  # noqa: E402


def pairs(s):
    v = [float(x) for x in s.split(",")]
    return list(zip(v[0::2], v[1::2]))


class FilterCurves(unittest.TestCase):
    def setUp(self):
        # only the bundled modelled curves: whatever the owner keeps on this computer must not change the tests
        self._old = os.environ.get("ACAVE_FILTER_CURVES")
        os.environ["ACAVE_FILTER_CURVES"] = ""

    def tearDown(self):
        if self._old is None:
            os.environ.pop("ACAVE_FILTER_CURVES", None)
        else:
            os.environ["ACAVE_FILTER_CURVES"] = self._old

    def test_header_names_map_to_one_curve(self):
        for name in ("AntT", "antt", "Triband RGB Ultra II", "Triband"):
            self.assertEqual(sf.key_for(name), "Triband", name)
        for name in ("L-Pro", "LPro", "UV/IR", "UV-IR", "UVIR"):
            self.assertEqual(sf.key_for(name), "", f"{name}: off until shown to help")
            self.assertNotEqual(sf.key_for(name, force=True), "", name)
        for name in ("Raw", "", None, "Dark", "Ha 7nm"):
            self.assertEqual(sf.key_for(name, force=True), "", name)

    def test_unknown_filter_changes_nothing(self):
        self.assertEqual(sf.curves_for("Raw"), {})
        self.assertEqual(sf.curves_for("UV/IR"), {})

    def test_bundled_curves_are_models_only(self):
        about = json.loads((sf.HERE / "filter_curves.json").read_text())
        self.assertEqual(sorted(k for k in about if not k.startswith("_")), ["Triband", "UVIR"])
        self.assertIn("(modelled)", about["Triband"]["name"])

    def test_triband_channels_see_only_the_passbands(self):
        c = sf.curves_for("AntT")
        self.assertEqual(c["filter"], "Triband")
        for ch in ("red", "green", "blue"):
            for w, t in pairs(c[f"{ch}FilterTrCurve"]):   # between the bands and beyond 690 nm a triband blocks
                if 515 <= w <= 640 or w >= 690:
                    self.assertEqual(t, 0.0, f"{ch} {w} nm")
            self.assertIn(" x Triband RGB (modelled)", c[f"{ch}FilterName"])
        red = pairs(c["redFilterTrCurve"])
        self.assertTrue(648 <= max(red, key=lambda x: x[1])[0] <= 679, "red peaks in the Ha/SII band")

    def test_product_never_exceeds_the_sensor_curve(self):
        user = json.loads((sf.HERE / "pi" / "spcc_user_all.json").read_text())
        c = sf.curves_for("UV/IR", force=True)
        for ch in ("red", "green", "blue"):
            s = dict(pairs(user[f"{ch}FilterTrCurve"]))
            for w, t in pairs(c[f"{ch}FilterTrCurve"]):
                self.assertLessEqual(t, s[w] + 1e-9)

    def test_owner_curves_replace_the_models_and_add_new_ones(self):
        grid = [352.0 + 2 * i for i in range(199)]
        lps = [[w, 0.05 if (430 <= w <= 440 or 584 <= w <= 594) else 0.95] for w in grid]
        tri = [[w, 0.5 if 650 <= w <= 670 else 0.0] for w in grid]
        with tempfile.TemporaryDirectory() as d:
            own = Path(d) / "filter_curves.json"
            own.write_text(json.dumps({"LPS": {"name": "My LPS", "curve": lps}, "Triband": tri}))
            os.environ["ACAVE_FILTER_CURVES"] = str(own)
            c = sf.curves_for("L-Pro", force=True)
            self.assertEqual(c["filter"], "LPS")
            self.assertIn(" x My LPS", c["greenFilterName"])
            t = sf.curves_for("AntT")
            self.assertIn(" x Triband", t["redFilterName"])
            self.assertNotIn("(modelled)", t["redFilterName"])
            for w, v in pairs(t["blueFilterTrCurve"]):
                if w < 640:
                    self.assertEqual(v, 0.0)

    def test_a_named_table_is_used_alone(self):
        self.assertEqual(sorted(sf.load_curves(sf.HERE / "filter_curves.json")), ["Triband", "UVIR"])


if __name__ == "__main__":
    unittest.main()
