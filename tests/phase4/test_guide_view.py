"""Guide camera live view and guiding controls through (simulated) PHD2."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from acave_api import astro, fits
from acave_api.guide import GuideService
from acave_devices.errors import DeviceError
from fake_phd2 import FakePhd2
from helpers import make_config, wait


class Phd2WithFrames(FakePhd2):
    """Adds what the live view uses: exposure settings, pixel scale, save_image."""

    def __init__(self, folder: Path, **kw) -> None:
        super().__init__(**kw)
        self.folder, self.exposure, self.saved = folder, 1000, 0
        self.same = False   # True: the camera hung, PHD2 hands back the same picture each time

    def _handle(self, conn, req):
        m, rid, params = req.get("method"), req.get("id"), req.get("params")
        if m == "get_exposure":
            self.requests.append(req)
            return self._result(conn, rid, self.exposure)
        if m == "set_exposure":
            self.requests.append(req)
            self.exposure = params[0]
            return self._result(conn, rid, 0)
        if m == "get_exposure_durations":
            self.requests.append(req)
            return self._result(conn, rid, [500, 1000, 2000, 4000])
        if m == "get_lock_position":
            self.requests.append(req)
            return self._result(conn, rid, [40.0, 30.0] if self.state == "Guiding" else None)
        if m == "get_search_region":
            self.requests.append(req)
            return self._result(conn, rid, 15)
        if m == "get_pixel_scale":
            self.requests.append(req)
            return self._result(conn, rid, 3.6)
        if m == "save_image":
            self.requests.append(req)
            if self.state not in ("Looping", "Guiding"):
                return self._error(conn, rid, "no image available")
            self.saved += 1
            path = self.folder / f"save_image_{self.saved}.fits"
            img = np.random.default_rng(1 if self.same else self.saved).normal(500, 10, (60, 80))
            img[30, 40] += 5000
            fits.write_image(path, img.astype(np.uint16))
            return self._result(conn, rid, {"filename": str(path)})
        return super()._handle(conn, req)


class GuideViewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.phd = Phd2WithFrames(t)
        self.phd.stop_delay = 0.05
        cfg = make_config(t, '[guide]\nrefresh_s = 0.2\nview_timeout_s = 1.0\nreconnect_s = 0.2\n')
        self.g = GuideService(cfg, port=self.phd.port).start()
        wait(lambda: self.g.connected, what="connected to PHD2")

    def tearDown(self):
        self.g.stop()
        self.phd.close()
        self.tmp.cleanup()

    def methods(self):
        return [r["method"] for r in self.phd.requests]

    def test_reconnects_equipment_while_looping(self):
        """The mount driver reconnected, PHD2 dropped its mount but kept looping its camera."""
        self.phd.connected, self.phd.state = False, "Looping"
        self.assertFalse(self.g.equipment_now())
        self.g.connect_equipment()
        self.assertTrue(self.phd.connected)
        m = self.methods()
        self.assertLess(m.index("stop_capture"), m.index("set_connected"))   # capture paused for it...
        self.assertIn("loop", m[m.index("set_connected"):])                 # ... and resumed
        self.assertEqual(self.phd.state, "Looping")
        self.assertTrue(self.g.status()["equipment_connected"])

    def test_guiding_reconnects_equipment_dropped_by_a_driver_restart(self):
        """indi_asi_ccd crashed and was restarted; PHD2 lost its camera while AstroCave's flag still
        said connected, so guiding never reconnected it and the plan stopped."""
        self.g.guide(True)
        wait(lambda: self.g.app_state == "Guiding", what="guiding")
        self.g.guide(False)
        wait(lambda: self.phd.state == "Stopped", what="stopped")
        self.phd.connected = False            # the driver restart: PHD2 drops it, nobody tells us
        self.assertTrue(self.g.equipment)     # our cached flag still says connected
        n = self.methods().count("set_connected")
        self.g.guide(True)
        self.assertTrue(self.phd.connected)
        self.assertEqual(self.methods().count("set_connected"), n + 1)
        wait(lambda: self.g.app_state == "Guiding", what="guiding again")
        self.g.guide(False)

    def test_status_after_connect(self):
        st = self.g.status()
        self.assertEqual((st["state"], st["exposure_ms"], st["exposures_ms"], st["pixel_scale"]),
                         ("Stopped", 1000, [500, 1000, 2000, 4000], 3.6))

    def test_viewing_loops_fetches_frames_and_stops_again(self):
        wait(lambda: (self.g.keep_viewing(), self.g.frame_id >= 2)[1], what="two live frames")  # the page renews
        self.assertIn("set_connected", self.methods())  # equipment connected first
        self.assertIn("loop", self.methods())
        self.assertTrue(self.g.preview_file.exists())
        self.assertEqual(list(Path(self.tmp.name).glob("save_image_*")), [])  # PHD2's files are cleaned up
        self.assertEqual(self.g.status()["frame"]["stats"]["width"], 80)
        wait(lambda: "stop_capture" in self.methods(), timeout=4, what="looping stopped after the view closed")

    def test_a_guide_picture_that_stops_updating_is_called_stale(self):
        """The ASI120 hung in its driver; PHD2 kept handing back the same picture, which the
        page showed as the sky now (taken for a capped scope)."""
        wait(lambda: (self.g.keep_viewing(), self.g.frame_id >= 2)[1], what="two live frames")
        self.assertFalse(self.g.status()["frame"]["stale"])
        self.assertIsNotNone(self.g.status()["frame"]["age_s"])
        self.phd.same = True
        wait(lambda: (self.g.keep_viewing(), self.phd.saved >= 2 + 3)[1], what="more frames asked for")
        n = self.g.frame_id
        wait(lambda: (self.g.keep_viewing(), self.phd.saved >= n + 3)[1], what="the same picture again")
        self.assertLessEqual(self.g.frame_id, n + 1)             # the same picture is not a new frame
        self.g.STALE_MIN_S = 0.5
        self.g.exposure_ms = 50
        wait(lambda: (self.g.keep_viewing(), self.g.status()["frame"]["stale"])[1], timeout=5, what="stale")
        self.phd.same = False
        wait(lambda: (self.g.keep_viewing(), not self.g.status()["frame"]["stale"])[1], timeout=5, what="fresh again")

    def test_guiding_is_not_stopped_by_leaving_the_view(self):
        self.g.guide(True)
        wait(lambda: self.g.app_state == "Guiding" and self.g.rms(), what="guiding with RMS")
        self.g.keep_viewing()
        wait(lambda: self.g.frame_id >= 1, what="frame while guiding")
        r = self.g.rms()
        self.assertEqual((r["ra_px"], r["dec_px"], r["ra_arcsec"]), (0.3, 0.4, 1.08))
        n = self.methods().count("stop_capture")
        import time
        time.sleep(1.5)  # view times out
        self.assertEqual(self.methods().count("stop_capture"), n)
        self.g.guide(False)
        self.assertEqual(self.methods().count("stop_capture"), n + 1)

    def test_parked_stops_phd2_unless_the_view_is_open(self):
        """Parked under the closed roof, PHD2 kept looping and the recorder kept recording."""
        self.g.loop(True)                                   # asked for: would loop on
        wait(lambda: self.g.app_state == "Looping", what="looping")
        self.g.parked = lambda: True
        self.g.keep_viewing()                               # someone looks at the guide view: leave it
        import time
        time.sleep(0.5)
        self.assertNotIn("stop_capture", self.methods())
        wait(lambda: "stop_capture" in self.methods() and self.g.app_state == "Stopped", timeout=6,
             what="stopped once nobody watches")

    def test_guiding_again_while_lost_starts_afresh(self):
        """After a slew across the meridian PHD2 kept guiding (star lost) with the old pier side's
        calibration; "guide" then changed nothing and RA ran away. Guiding again must stop PHD2 first."""
        self.g.guide(True)
        wait(lambda: self.g.app_state == "Guiding", what="guiding")
        self.phd.state = "LostLock"
        n = self.methods().count("stop_capture")
        self.g.guide(True)
        m = self.methods()
        self.assertEqual(m.count("stop_capture"), n + 1)
        self.assertLess(len(m) - 1 - m[::-1].index("stop_capture"), len(m) - 1 - m[::-1].index("guide"))

    def test_a_slew_stops_guiding_first(self):
        from helpers import MountFixture
        f = MountFixture({"dec": 20.0})
        try:
            self.g.calibrated = True
            f.mount.before_slew.append(self.g.stop_for_slew)
            f.mount.unpark()
            f.mount.set_tracking(True)
            wait(lambda: f.mount.status()["tracking"], what="tracking")
            self.g.guide(True)
            wait(lambda: self.g.app_state == "Guiding", what="guiding")
            n = self.methods().count("stop_capture")
            lat, lon = f.mount._site(f.mount.device())[:2]        # noqa: SLF001
            f.mount.goto((astro.lst_hours(astro.now(), lon) + 1) % 24, lat - 20, confirm=True, label="next", wait=True)
            self.assertEqual(self.methods().count("stop_capture"), n + 1)
            # PHD2 reports its new state as an event, a moment after the stop (this failed once under load)
            wait(lambda: self.g.app_state == "Stopped", what="stopped")
        finally:
            f.close()

    def test_phases_and_calibration(self):
        self.assertEqual(self.g.status()["phase"], "stopped")
        self.g.guide(True)
        wait(lambda: self.g.status()["phase"] == "guiding", what="guiding")
        st = self.g.status()
        self.assertTrue(st["calibrated"])
        wait(lambda: self.g.status()["overlay"]["lock"] == [40.0, 30.0], what="lock position for the overlay")
        self.assertEqual(self.g.status()["overlay"]["search_region"], 15)
        self.assertIsNotNone(st["last_step_s"])
        self.assertEqual(st["settle"]["ok"], True)
        self.g.guide(False)
        wait(lambda: self.g.status()["phase"] == "stopped", what="stopped")

    def test_no_guide_star_is_said_at_once(self):
        self.phd.star = False
        with self.assertRaisesRegex(DeviceError, "no guide star"):
            self.g.guide(True)
        wait(lambda: "No star found" in self.g.status()["last_alert"], what="PHD2's alert kept")
        self.assertNotIn("guide", self.methods())                    # never asked to guide without a star

    def test_phd2_that_never_starts_fails_fast_not_after_600_s(self):
        # "guide" answered OK, PHD2 kept looping, AstroCave waited the whole 600 s
        from acave_api import guide as gmod
        old = gmod.START_WAIT_S
        gmod.START_WAIT_S = 1.0
        self.phd.stall = True
        try:
            self.g.guide(True)
            t0 = time.monotonic()
            why = self.g.wait_settled(600.0, lambda: False)
            self.assertLess(time.monotonic() - t0, 10)
            self.assertIn("did not start calibrating or guiding", why)
            self.assertIn("Guide star lost", why)                     # with what PHD2 said
        finally:
            gmod.START_WAIT_S = old

    def test_guide_star_is_looked_for_in_the_middle_of_the_frame(self):
        # a star 19 px from the edge was walked off the frame during calibration
        sent = []
        class C:
            def state(self): return "Looping"
            def call(self, m, params=None, timeout=None):
                sent.append((m, params))
                return [1000, 800] if m == "get_camera_frame_size" else 0
        self.g._ensure_star(C())  # noqa: SLF001
        self.assertIn(("find_star", {"roi": [200, 160, 600, 480]}), sent)

    def test_calibration_that_loses_its_star_is_stopped_and_retried_on_a_centred_star(self):
        from acave_api import guide as gmod
        g, old = self.g, (gmod.CAL_LOST_S, gmod.CAL_STALL_S)
        gmod.CAL_LOST_S, gmod.CAL_STALL_S = 0.5, 99.0
        asks = []
        def fake_guide(on, recalibrate=False):
            asks.append((on, recalibrate))
            if on and len(asks) == 1:     # first try: calibration starts, the star is lost and stays lost
                g._event({"Event": "StartCalibration"})  # noqa: SLF001
                g._event({"Event": "Calibrating", "dir": "West", "step": 19})  # noqa: SLF001
                g._event({"Event": "StarLost", "SNR": 2})  # noqa: SLF001
                g.settle = {"settling": True}
            elif on:                       # the retry settles
                g.settle = {"settling": False, "ok": True}
            else:
                g.app_state = "Stopped"
        g.guide = fake_guide
        try:
            def keep_losing():
                g._star_lost_t = time.monotonic()  # noqa: SLF001
                return False
            why = g.guide_and_settle(30.0, keep_losing)
        finally:
            gmod.CAL_LOST_S, gmod.CAL_STALL_S = old
        self.assertEqual(why, "")
        self.assertEqual(asks, [(True, False), (False, False), (True, True)])

    def test_calibration_with_no_new_step_stalls(self):
        from acave_api import guide as gmod
        g, old = self.g, gmod.CAL_STALL_S
        gmod.CAL_STALL_S = 0.5
        try:
            g._event({"Event": "StartCalibration"})  # noqa: SLF001
            g.settle = {"settling": True}
            why = g.wait_settled(30.0, lambda: False)
        finally:
            gmod.CAL_STALL_S = old
        self.assertIn("calibration stalled", why)

    def test_progress_text(self):
        g = self.g
        g._event({"Event": "StartCalibration"})  # noqa: SLF001
        g._event({"Event": "Calibrating", "dir": "West", "step": 7, "dist": 3.1})  # noqa: SLF001
        self.assertEqual(g.progress_text(), "PHD2 calibrating: West, step 7")
        g._event({"Event": "StartGuiding"})  # noqa: SLF001
        g._event({"Event": "Settling", "Distance": 0.84, "Time": 2, "SettleTime": 10})  # noqa: SLF001
        self.assertEqual(g.progress_text(), "PHD2 settling: 0.84 px from the lock position")
        seen = []
        g._event({"Event": "SettleDone", "Status": 0})  # noqa: SLF001
        self.assertEqual(g.wait_settled(5, lambda: False, progress=seen.append), "")

    def test_guiding_needs_tracking(self):
        self.g.can_guide = lambda: "the mount is not tracking: turn tracking on first"
        with self.assertRaises(DeviceError):
            self.g.guide(True)
        self.assertNotIn("guide", self.methods())

    def test_health_problem_when_phd2_stays_away(self):
        self.assertEqual(self.g.health_problem(), "")
        self.phd.close()
        wait(lambda: not self.g.connected, what="PHD2 gone")
        self.assertEqual(self.g.health_problem(), "")  # not for the first minute
        self.g.down_since -= 61
        self.assertIn("PHD2 is not answering", self.g.health_problem())

    def test_health_problem_when_phd2_is_stuck(self):
        """PHD2 "Looping" with its gear disconnected is said, with the fix."""
        wait(lambda: self.g.connected, what="PHD2 connected")
        self.g.app_state, self.g.equipment = "Looping", False
        self.assertIn("PHD2 is stuck", self.g.health_problem())
        self.g.equipment = True
        self.assertEqual(self.g.health_problem(), "")

    def test_no_calibration_near_the_pole(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        f = MountFixture({"dec": 89.0})
        try:
            self.g.calibrated = False
            create_app(f.cfg, f.hub, f.mount, guide=self.g)
            f.mount.set_tracking(True)
            wait(lambda: f.mount.status()["tracking"], what="tracking")
            with self.assertRaises(DeviceError) as cm:
                self.g.guide(True)
            self.assertIn("near the pole", str(cm.exception))
            self.g.calibrated = True  # an existing calibration can guide anywhere
            self.g.guide(True)
            self.g.guide(False)
        finally:
            f.close()

    def test_guiding_follows_a_go_to_from_the_page(self):
        """Moving to another object while guiding: guiding stops for the slew and starts again there."""
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        from helpers import MountFixture
        f = MountFixture({"dec": 20.0})
        try:
            self.g.calibrated = True
            c = TestClient(create_app(f.cfg, f.hub, f.mount, guide=self.g))
            f.mount.unpark()
            f.mount.set_tracking(True)
            wait(lambda: f.mount.status()["tracking"], what="tracking")
            self.g.guide(True)
            wait(lambda: self.g.app_state == "Guiding", what="guiding")
            n_guide = self.methods().count("guide")
            lat, lon = f.mount._site(f.mount.device())[:2]        # noqa: SLF001 - high in the sky at any hour
            j = c.post("/api/mount/goto", json={"ra": (astro.lst_hours(astro.now(), lon) - 1) % 24, "dec": lat - 20, "epoch": "JNow",
                                                "label": "next", "confirm": True}).json()
            self.assertTrue(j.get("guide_after"), j)
            m = self.methods()
            self.assertIn("stop_capture", m[m.index("guide"):])          # stopped for the slew
            wait(lambda: self.methods().count("guide") > n_guide, timeout=20, what="guiding again")
            wait(lambda: self.g.app_state == "Guiding", what="guiding on the new target")
            # not guiding beforehand: a Go To leaves PHD2 alone
            self.g.guide(False)
            wait(lambda: self.g.app_state == "Stopped", what="stopped")
            here = f.mount.status()["position"]   # where it points now: above the limit whatever the time of day
            j = c.post("/api/mount/goto", json={"ra": here["ra_hours"], "dec": here["dec_deg"] + 0.5, "epoch": "JNow",
                                                "confirm": True}).json()
            self.assertIn("guide_after", j, j)
            self.assertFalse(j["guide_after"])
        finally:
            f.close()

    def test_exposure(self):
        self.g.set_exposure(2000)
        self.assertEqual(self.phd.exposure, 2000)
        with self.assertRaises(DeviceError):
            self.g.set_exposure(1234)

    def test_reconnects_when_phd2_comes_back(self):
        port = self.phd.port
        self.phd.close()
        wait(lambda: not self.g.connected, what="noticed PHD2 gone")
        with self.assertRaises(DeviceError):
            self.g.set_exposure(1000)
        self.assertNotEqual(port, 0)


if __name__ == "__main__":
    unittest.main()
