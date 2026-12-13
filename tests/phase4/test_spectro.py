"""Slitless grating spectra (acave_api/spectro.py), ported from an earlier spectroscopy workbench's tests, with
the trace finder and preview handling AstroCave added. On 92 real Aldebaran frames the port gives the earlier
workbench's spectrum exactly."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_api import spectro


def fits(path, a, extra=None):
    h = {"SIMPLE": "T", "BITPIX": "16", "NAXIS": "2", "NAXIS1": str(a.shape[1]), "NAXIS2": str(a.shape[0]),
         "BZERO": "32768", "BSCALE": "1", **(extra or {})}
    cards = "".join(f"{k:<8}= {v}".ljust(80) for k, v in h.items()) + "END".ljust(80)
    cards = cards.ljust((len(cards) + 2879) // 2880 * 2880)
    path.write_bytes(cards.encode() + (np.round(a).astype(np.int32) - 32768).astype(">i2").tobytes())


def frame(sx=1100, sy=400, peak=10000.0, slope=-0.08, direction=-1, shape=(700, 1400)):
    """A star's zero order at (sx, sy) and its spectrum 100-500 px to one side, on a 1200 sky."""
    yy, xx = np.indices(shape)
    dist = (xx - sx) * direction   # distance from the zero order along the spectrum's side
    trace = sy + slope * dist
    a = np.ones(shape) * 1200
    a += peak * np.exp(-0.5 * ((yy - trace) / 2) ** 2) * ((dist >= 100) & (dist <= 500))
    a += 60000 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / 8)
    return np.minimum(a, 65520)


ASI585 = {"INSTRUME": "'ZWO ASI585MC Pro'", "EXPTIME": "1.", "IMAGETYP": "'Light'"}


class Frames(unittest.TestCase):
    def test_reads_unsigned_and_knows_the_585_ceiling(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.fit"
            a = np.arange(100, dtype=np.uint16).reshape(10, 10) + 32000
            fits(p, a, {"INSTRUME": "'ZWO ASI585MC Pro'"})
            b, h, c = spectro.read(p)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(c, 65520.0)
            fits(p, a, {"INSTRUME": "'ZWO ASI2600MC Pro'"})
            self.assertEqual(spectro.read(p)[2], 65535.0)

    def test_colour_cells_are_averaged(self):
        a = np.arange(48, dtype=float).reshape(6, 8)
        v, f = spectro.intensity(a, {"BAYERPAT": "RGGB"})
        self.assertEqual((f, v.shape), (2, (3, 4)))
        self.assertAlmostEqual(v[0, 1] - v[0, 0], 2)

    def test_frames_are_grouped_by_their_settings(self):
        # a real M 45 folder held the Menkalinan reference (0.2 s) and M 45 at 1, 30 and 300 s
        with tempfile.TemporaryDirectory() as d:
            for i, (obj, exp) in enumerate([("Menkalinan", "0.2"), ("Menkalinan", "0.2"), ("M 45", "1."),
                                            ("M 45", "30."), ("M 45", "30.")]):
                fits(Path(d) / f"Light_{i}.fit", np.zeros((8, 8)) + 1000,
                     {"OBJECT": f"'{obj}'", "EXPTIME": exp, "IMAGETYP": "'Light'"})
            fits(Path(d) / "Preview_x.fit", np.zeros((8, 8)) + 1000, {"OBJECT": "'M 45'", "EXPTIME": "1."})
            gs = spectro.groups(sorted(str(p) for p in Path(d).glob("*.fit")))
        self.assertEqual([len(g["files"]) for g in gs], [2, 2, 1])
        self.assertEqual(sum(len(g["files"]) for g in gs), 5)   # the preview in none

    def test_previews_are_not_lights(self):
        self.assertFalse(spectro.is_light("Preview_Aldebaran_50.0ms.fit"))
        self.assertTrue(spectro.is_light("Light_Aldebaran_100.0ms.fit"))
        self.assertTrue(spectro.is_light("x.fit", {"IMAGETYP": "Light"}))


class Finding(unittest.TestCase):
    def test_the_zero_order_is_found(self):
        v, _ = spectro.intensity(frame(), {})
        z = spectro.zero_orders(v)[0]
        self.assertLessEqual(abs(z["x"] - 1100) + abs(z["y"] - 400), 4)

    def test_the_trace_direction_and_slope_are_found(self):
        t = spectro.find_trace(frame(), {}, [1100, 400], window=(100, 500))
        self.assertEqual(t["direction"], -1)
        self.assertAlmostEqual(t["slope"], -0.08, delta=0.01)
        t = spectro.find_trace(frame(sx=300, slope=0.05, direction=1), {}, [300, 400], window=(100, 500))
        self.assertEqual(t["direction"], 1)
        self.assertAlmostEqual(t["slope"], 0.05, delta=0.01)


class AutoSettings(unittest.TestCase):
    def test_one_star_gives_its_trace_and_reach(self):
        s = spectro.auto_settings(frame(), {})
        self.assertLessEqual(abs(s["seed"][0] - 1100) + abs(s["seed"][1] - 400), 4)
        self.assertEqual(s["direction"], -1)
        self.assertLess(abs(s["reach"][0] - 100), 15)
        self.assertLess(abs(s["reach"][1] - 500), 15)
        self.assertLessEqual(s["min_distance"], s["reach"][0])
        self.assertGreaterEqual(s["max_distance"], s["reach"][1])

    def test_the_star_with_room_for_its_spectrum_is_taken(self):
        # M 45: the brightest star's spectrum ran off the edge; a nearly as bright one had room
        a = frame(sx=1100, sy=400) + frame(sx=300, sy=200, peak=10000) - 1200
        a[195:206, 295:306] *= 1.2   # the edge star a little brighter
        s = spectro.auto_settings(np.minimum(a, 65520), {})
        self.assertLessEqual(abs(s["seed"][0] - 1100), 4)


class Extracting(unittest.TestCase):
    def test_a_shifted_star_gives_the_same_spectrum_and_clipping_is_counted(self):
        p, c = spectro.extract(frame(), {}, 65520, [1100, 400], window=(100, 500))
        q, _ = spectro.extract(frame(1110, 405), {}, 65520, [1100, 400], window=(100, 500))
        np.testing.assert_allclose(p[:, 1], q[:, 1], rtol=0.02)
        self.assertEqual(c["clipped_pixels"], 0)
        _, c = spectro.extract(frame(peak=90000), {}, 65520, [1100, 400], window=(100, 500))
        self.assertGreater(c["clipped_pixels"], 0)

    def test_a_stack_uses_lights_only_and_saves(self):
        with tempfile.TemporaryDirectory() as d:
            files = []
            for i in range(4):
                p = Path(d) / f"Light_star_{i}.fit"
                fits(p, frame(1100 + i, 400), ASI585)
                files.append(str(p))
            prev = Path(d) / "Preview_star.fit"
            fits(prev, frame(), ASI585)
            res, chart = spectro.stack(files + [str(prev)], [1100, 400], {"min_distance": 100, "max_distance": 500})
            self.assertEqual((res["used_frames"], res["input_frames"]), (4, 5))
            self.assertIn("preview", res["rejected"][0]["reason"])
            self.assertGreater(res["repeatability_correlation"], 0.99)
            self.assertEqual(res["chemical_identifications"], [])
            spectro.save(Path(d) / "out", res, chart)
            self.assertTrue((Path(d) / "out" / "evidence.json").exists())

    def test_a_clipped_stack_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Light_a.fit"
            fits(p, frame(peak=90000), ASI585)
            with self.assertRaisesRegex(ValueError, "no usable"):
                spectro.stack([str(p)], [1100, 400], {"min_distance": 100, "max_distance": 500})


class Calibration(unittest.TestCase):
    def rows(self):
        return [{"id": str(i), "distance": d, "wavelength": d * 0.5, "role": "fit"} for i, d in enumerate([800, 1000, 1200])]

    def source(self):
        x = np.arange(700, 1401, 2, dtype=float)
        y = 100 + np.sin(x / 100)
        return {"id": "parent",
                "result": {"settings": {"scale": 0.4, "offset_nm": 5}, "response_corrected": False,
                           "limitations": list(spectro.LIMITATIONS), "checks": [], "rejected": []},
                "chart": {"axis": (x * 0.4 + 5).tolist(), "full": y.tolist(), "odd": y.tolist(),
                          "even": (y * 1.01).tolist()}}

    def test_origin_fit_with_held_out_and_excluded_lines(self):
        rows = self.rows() + [{"distance": 1400, "wavelength": 703, "role": "check"},
                              {"distance": 1400, "wavelength": 999, "role": "exclude"}]
        f = spectro.fit_calibration(rows)
        self.assertAlmostEqual(f["scale_nm_per_pixel"], 0.5)
        self.assertAlmostEqual(f["max_check_error_nm"], 3)
        self.assertEqual((f["fit_count"], len(f["leave_one_out"]), f["degrees_of_freedom"]), (3, 3, 2))

    def test_affine_fit_is_never_marked_validated(self):
        rows = self.rows()
        for r in rows:
            r["wavelength"] += 12
        f = spectro.fit_calibration(rows, "affine")
        self.assertAlmostEqual(f["offset_nm"], 12)
        self.assertIn("provisional", f["status"])
        self.assertFalse(any(r["identity_verified"] for r in f["lines"]))

    def test_bad_assignments(self):
        for rows in (self.rows()[:2], self.rows() + [{"distance": float("nan"), "wavelength": 500}],
                     self.rows() + [self.rows()[0]]):
            with self.assertRaises(ValueError):
                spectro.fit_calibration(rows)
        rows = self.rows()
        for r in rows:
            r["wavelength"] = 1000 - r["distance"] * 0.5
        with self.assertRaises(ValueError):
            spectro.fit_calibration(rows)

    def test_applying_leaves_the_parent_as_it_was(self):
        src = self.source()
        before = copy.deepcopy(src)
        f = spectro.fit_calibration(self.rows())
        f["id"] = "record"
        r, c = spectro.apply_calibration(src, f)
        self.assertEqual(src, before)
        self.assertAlmostEqual(c["axis"][0], 350)
        self.assertEqual(r["chemical_identifications"], [])
        self.assertGreater(r["calibration_diagnostics"]["extrapolated_samples"], 0)
        json.dumps(r, allow_nan=False)

    def test_response_is_cropped_not_extrapolated_and_not_applied_twice(self):
        f = spectro.fit_calibration(self.rows())
        response = {"points": [[400, 2], [500, 2], [600, 2]], "source": "synthetic constant response"}
        r, c = spectro.apply_calibration(self.source(), f, response)
        self.assertTrue(r["response_corrected"])
        self.assertAlmostEqual(c["axis"][0], 400)
        self.assertAlmostEqual(c["axis"][-1], 600)
        self.assertEqual(len(c["full"]), 201)
        with self.assertRaises(ValueError):
            spectro.apply_calibration({"id": "corrected", "result": r, "chart": c}, f, response)

    def test_bad_response_curves(self):
        f = spectro.fit_calibration(self.rows())
        for points in ([[400, 1], [400, 2], [500, 1]], [[400, 0], [500, 1], [600, 1]], [[2000, 1], [2100, 1], [2200, 1]]):
            with self.assertRaises(ValueError):
                spectro.apply_calibration(self.source(), f, {"points": points, "source": "test"})
        with self.assertRaises(ValueError):
            spectro.apply_calibration(self.source(), f, {"points": [[400, 1], [500, 1], [600, 1]], "source": ""})


if __name__ == "__main__":
    unittest.main()


class Service(unittest.TestCase):
    """The rig's side (spectra.py): grating frames found, stacked into a report, calibrated, applied."""

    def setUp(self):
        from acave_api.spectra import SpectraService
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data, state = root / "data", root / "state"
        star = self.data / "Autorun" / "Light" / "Vega"
        star.mkdir(parents=True)
        # a spectrum with three dips 200, 300 and 400 px out (lines at 0.5 nm/px: 100, 150, 200 nm)
        for i in range(4):
            a = frame(1100 + i, 400)
            for dpx in (200, 300, 400):
                col = 1100 + i - dpx
                a[:, col - 2:col + 3] = 1200 + (a[:, col - 2:col + 3] - 1200) * 0.4
            fits(star / f"Light_Vega_{i}.fit", a, {**ASI585, "OBJECT": "'Vega'", "FILTER": "'SA200'",
                                                     "DATE-OBS": "'2026-11-13T02:00:00'"})
        fits(star / "Light_Vega_L.fit", frame(), {**ASI585, "OBJECT": "'Vega'", "FILTER": "'L'"})
        self.s = SpectraService(self.data, state)

    def tearDown(self):
        self.tmp.cleanup()

    def wait(self):
        import time
        for _ in range(200):
            if self.s.job.state != "working":
                return
            time.sleep(0.05)
        self.fail("the stack did not finish")

    def test_found_stacked_reported_calibrated_applied(self):
        found = self.s.scan()
        self.assertEqual(len(found), 1)
        self.assertEqual([g["frames"] for g in found[0]["groups"]], [4])   # the L frame is not a grating's
        self.assertEqual(len(self.s.scan(all_filters=True)[0]["groups"]), 2)
        self.s.start(found[0]["folder"], found[0]["groups"][0]["id"])
        self.wait()
        self.assertEqual(self.s.job.state, "done", self.s.job.error)
        rid = self.s.job.result
        self.assertTrue(rid.startswith("2026-11-13_Vega_1s"))
        page = (self.data / "Reports" / "Spectra" / f"{rid}.html").read_text()
        self.assertIn("<svg", page)
        self.assertIn("No element or molecule is named as found", page)
        res = self.s.results()[0]
        self.assertEqual((res["used"], res["of"]), (4, 4))
        # the dips are where the frames put them
        ch = self.s.result(rid)["chart"]
        x, y = np.array(ch["axis"]), np.array(ch["full"])
        for dpx in (200, 300, 400):
            near = np.abs(x - dpx) <= 10
            self.assertLessEqual(abs(x[near][np.argmin(y[near])] - dpx), 4)
        rec = self.s.calibrate(rid, [{"name": f"line {d}", "distance": d, "wavelength": d * 0.5}
                                     for d in (200, 300, 400)], name="test")
        self.assertAlmostEqual(rec["scale_nm_per_pixel"], 0.5, places=6)
        self.assertEqual(self.s.calibrations()[0]["name"], "test")
        out = self.s.apply(rid, rec["id"])
        cal = self.s.result(out["id"])
        self.assertEqual(cal["result"]["axis"], "approximate wavelength (nm)")
        self.assertAlmostEqual(cal["chart"]["axis"][0], ch["axis"][0] * 0.5)
        self.assertEqual(self.s.result(rid)["chart"], ch)   # the pixel result is left as it was
        with self.assertRaises(ValueError):
            self.s.calibrate(out["id"], [], name="")         # only on pixels
        with self.assertRaises(ValueError):
            self.s.result("../../etc")

    def test_a_stack_with_a_calibration_writes_both(self):
        found = self.s.scan()
        self.s.start(found[0]["folder"], found[0]["groups"][0]["id"])
        self.wait()
        rid0 = self.s.job.result
        rec = self.s.calibrate(rid0, [{"distance": d, "wavelength": d * 0.5} for d in (200, 300, 400)])
        self.s.start(found[0]["folder"], found[0]["groups"][0]["id"], rec["id"])
        self.wait()
        self.assertEqual(self.s.job.state, "done", self.s.job.error)
        ids = [r["id"] for r in self.s.results()]
        self.assertEqual(len(ids), 3)
        self.assertTrue(any(i.endswith("_cal") for i in ids))

    def test_a_plans_spectrum_target_is_stacked_with_the_newest_calibration_one_after_another(self):
        """Spectrakit in plans: a finished spectrum target's frames are stacked on their own; a second
        target done while the first stacks waits its turn."""
        found = self.s.scan()
        self.s.start(found[0]["folder"], found[0]["groups"][0]["id"])
        self.wait()
        rec = self.s.calibrate(self.s.job.result, [{"distance": d, "wavelength": d * 0.5} for d in (200, 300, 400)])
        self.s.after_target("Vega")
        self.s.after_target("Vega")   # while the first runs: queued
        import time
        for _ in range(400):
            if len(self.s.results()) >= 5 and self.s.job.state != "working":
                break
            time.sleep(0.05)
        self.assertEqual(self.s.job.state, "done", self.s.job.error)
        ids = [r["id"] for r in self.s.results()]
        self.assertEqual(sum(i.endswith("_cal") for i in ids), 2, ids)   # both with the calibration
        self.assertTrue(rec["id"])
        with self.assertRaises(ValueError):
            self.s.after_target("Nothing here")

    def test_frames_outside_the_data_folder_are_refused(self):
        for bad in ("../../", "/etc", "Autorun/Light/../../..", "Sun"):
            with self.assertRaises(ValueError):
                self.s.start(bad, "x")

    def test_a_target_folder_linked_onto_the_stick_is_found_and_stacked(self):
        # the rigs keep their data folders on the USB stick through links (storage.py)
        import shutil
        light = self.data / "Autorun" / "Light"
        stick = Path(self.tmp.name) / "stick" / "Vega"
        shutil.move(str(light / "Vega"), str(stick))
        (light / "Vega").symlink_to(stick)
        found = self.s.scan()
        self.assertEqual(found[0]["folder"], "Autorun/Light/Vega")
        self.s.start(found[0]["folder"], found[0]["groups"][0]["id"])
        self.wait()
        self.assertEqual(self.s.job.state, "done", self.s.job.error)
