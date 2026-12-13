"""Telescope optics from the page: checks, persistence, measured focal length, use by the solver and camera."""

from __future__ import annotations

import unittest

import _path  # noqa: F401
from acave_api.optics import Optics, OpticsService, focal_from_scale
from acave_devices.errors import ConfigError
from helpers import MountFixture


class OpticsTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture()

    def tearDown(self):
        self.f.close()

    def test_measured_focal_length(self):
        # tonight's solve: 1.0905"/px at bin 2 = 0.545"/px unbinned, ASI585MC 2.9 um pixels
        self.assertAlmostEqual(focal_from_scale(1.0905 / 2, 2.9), 1097, delta=1)

    def test_saved_applied_and_checked(self):
        seen = []
        o = OpticsService(self.f.cfg, Optics(main_focal_mm=1092.8, guide_focal_mm=120), seen.append)
        self.assertEqual(seen[-1].main_focal_mm, 1092.8)            # defaults applied at start
        self.assertFalse(o.status()["saved"])
        out = o.update({"main_focal_mm": 1097, "main_aperture_mm": 203})
        self.assertNotIn("note", out)                                  # guide unchanged: no PHD2 note
        self.assertEqual(seen[-1].main_aperture_mm, 203)
        st = o.status(1.0905 / 2, 2.9)
        self.assertEqual(st["main_f_ratio"], 5.4)
        self.assertAlmostEqual(st["measured_main_focal_mm"], 1097, delta=1)
        self.assertIn("calibration is kept", o.update({"guide_focal_mm": 162})["note"])
        again = OpticsService(self.f.cfg, Optics())                    # kept across restarts
        self.assertEqual((again.optics.main_focal_mm, again.optics.guide_focal_mm), (1097, 162))
        for bad in ({"main_focal_mm": 5}, {"guide_aperture_mm": 9999}, {"lens": 1}, {"main_focal_mm": "long"}):
            with self.assertRaises(ConfigError):
                o.update(bad)

    def test_plate_solves_keep_it_up_to_date(self):
        o = OpticsService(self.f.cfg, Optics(main_focal_mm=1092.8))
        self.assertFalse(o.measured(1.0905 / 2, 2.9))                   # 1097 mm is only 0.4% off: kept
        o.update({"main_focal_mm": 1000})                               # a wrong value (e.g. reducer forgotten)
        self.assertTrue(o.measured(1.0905 / 2, 2.9))
        self.assertAlmostEqual(o.optics.main_focal_mm, 1096.9, delta=0.5)
        self.assertFalse(o.measured(1.0906 / 2, 2.9))                   # within 0.5%: left alone
        o.update({"auto_main_focal": 0})
        self.assertFalse(o.measured(0.6, 2.9))                          # by hand only now
        self.assertAlmostEqual(o.optics.main_focal_mm, 1096.9, delta=0.5)

    def test_measured_scale_survives_a_restart(self):
        from acave_api.camera import CameraService
        from acave_api.center import CenterService
        cam = CameraService(self.f.hub, self.f.cfg)
        got = []
        c = CenterService(self.f.cfg, self.f.mount, cam, solver=lambda *a: {})
        c.on_scale = got.append
        c._record_scale(0.5453)  # noqa: SLF001
        self.assertEqual(got, [0.5453])
        again = CenterService(self.f.cfg, self.f.mount, cam, solver=lambda *a: {})
        self.assertEqual(again.last_scale, 0.5453)
        self.assertTrue(again.last_scale_utc)

    def test_api_and_solver_and_camera(self):
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        c = TestClient(app)
        r = c.post("/api/optics", json={"main_focal_mm": 1097, "main_aperture_mm": 203, "guide_focal_mm": 120})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.f.cfg.camera.focal_length_mm, 1097)     # FITS headers and SCOPE_INFO use it
        self.assertEqual(c.get("/api/optics").json()["main_f_ratio"], 5.4)
        self.assertEqual(c.post("/api/optics", json={"main_focal_mm": 1}).status_code, 400)
        solver = app.state.services["center"].solver
        self.assertTrue(getattr(solver, "acave_astap", False))         # ASTAP gets the focal length
        self.assertEqual(solver.__defaults__, (1097.0,))


if __name__ == "__main__":
    unittest.main()
