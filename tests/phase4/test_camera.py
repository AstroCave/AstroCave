"""Camera, focuser and filter wheel: FITS handling, previews, ASIAIR-format naming, live exposures."""

from __future__ import annotations

import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from acave_api import fits
from acave_api.accessories import FocuserService, WheelService
from acave_api.camera import CameraService, asiair_name, camera_label, safe_name
from acave_api.filterid import dark_slot_hook, dark_slot_of
from acave_api.preview import make_preview
from acave_devices.errors import ConfigError, DeviceError
from fake_rig import CAM, EAF, EFW, FakeRigServer
from helpers import MountFixture, wait
from PIL import Image


class FitsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = Path(self.tmp.name) / "f.fits"
        self.img = (np.arange(48 * 64).reshape(48, 64) * 20).astype(np.uint16)
        fits.write_image(self.p, self.img, {"GAIN": (200, ""), "FILTER": ("Red", "")})

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_and_cards(self):
        h, data = fits.read_image(self.p)
        self.assertEqual((h["GAIN"], h["FILTER"]), (200, "Red"))
        np.testing.assert_array_equal(data, self.img)
        fits.set_cards(self.p, {"OBJECT": ("M 31", "target"), "GAIN": (100, "")})
        h = fits.header(self.p)
        self.assertEqual((h["OBJECT"], h["GAIN"]), ("M 31", 100))
        np.testing.assert_array_equal(fits.read_image(self.p)[1], self.img)

    def test_header_grows_by_a_block(self):
        fits.set_cards(self.p, {f"KEY{i}": (f"value {i}", "") for i in range(60)})  # > one 2880-byte block
        h, data = fits.read_image(self.p)
        self.assertEqual(h["KEY59"], "value 59")
        np.testing.assert_array_equal(data, self.img)
        self.assertEqual(fits.parse_value(fits.card("OBJECT", "it's", "a quote")), "it's")

    def test_preview_debayers_and_stretches(self):
        out = Path(self.tmp.name) / "p.jpg"
        st = make_preview(self.p, out, max_width=1600, bayer="RGGB")
        with Image.open(out) as im:
            self.assertEqual((im.size, im.mode), ((32, 24), "RGB"))  # superpixel: half size
        self.assertEqual((st["width"], st["height"], st["bayer"]), (64, 48, "RGGB"))
        st = make_preview(self.p, out, max_width=16)  # mono, shrunk
        with Image.open(out) as im:
            self.assertEqual((im.size, im.mode), ((16, 12), "L"))


class NamingTests(unittest.TestCase):
    def test_asiair_example(self):  # the ASIAIR format's own example name
        when = datetime(2011, 11, 28, 8, 8, 8)
        self.assertEqual(asiair_name("light", "M31", 180, 1, "R", "6200MC", 100, when, -20.0, 1),
                         "Light_M31_180s_Bin1_R_6200MC_gain100_20111128-080808_-20C_0001.fit")
        self.assertEqual(asiair_name("dark", "", 0.5, 2, "", "585MC", None, when, -9.8, 12),
                         "Dark_0.5s_Bin2_585MC_20111128-080808_-9.8C_0012.fit")

    def test_labels_and_safe_names(self):
        self.assertEqual(camera_label("ZWO CCD ASI585MC Pro"), "585MC")
        self.assertEqual(camera_label("ZWO CCD ASI120MM-S"), "120MM")
        self.assertEqual(safe_name("../M 31 / NGC<224>"), "M 31 NGC224")


class LiveCameraTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture(server_cls=FakeRigServer)
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.f.cfg.camera.min_free_mb = 0
        self.f.cfg.camera.focal_length_mm = 430
        self.cam = CameraService(self.f.hub, self.f.cfg)
        self.srv = self.f.server
        wait(lambda: self.srv.dev(CAM, "UPLOAD_MODE").values["UPLOAD_LOCAL"], what="upload set to local")
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="hub sees it")

    def tearDown(self):
        self.f.close()

    def data(self):
        return sorted(str(p.relative_to(self.f.cfg.data_dir)) for p in self.f.cfg.data_dir.rglob("*.fit"))

    def test_autorun_with_guide_starts_guiding_first(self):
        calls = []
        self.cam.guide_start = lambda dev, cap: calls.append((cap.kind, cap.index, cap.target))
        cap = self.cam.expose(0.05, save="autorun", target="M 13", count=2, wait=True, guide=True)
        self.assertEqual((cap.state, cap.saved), ("done", 2), cap.error)
        self.assertEqual(calls, [("light", 0, "M 13")])                 # once, before the first frame
        self.cam.expose(0.05, save="autorun", target="M 13", count=1, wait=True)              # unticked: unguided
        self.cam.expose(0.05, kind="dark", save="autorun", target="", count=1, wait=True, guide=True)  # darks never
        self.assertEqual(len(calls), 1)

        def no_phd2(dev, cap):
            from acave_devices.errors import DeviceError
            raise DeviceError("Guide is ticked but PHD2 is not reachable")
        self.cam.guide_start = no_phd2
        cap = self.cam.expose(0.05, save="autorun", target="M 13", count=2, wait=True, guide=True)
        self.assertEqual((cap.state, cap.saved), ("failed", 0))           # stops with the reason, takes nothing
        self.assertIn("PHD2", cap.error)

    def test_light_frames_wait_while_parked(self):
        from acave_devices.errors import DeviceError
        parked = [True]
        self.cam.parked = lambda: parked[0]
        with self.assertRaisesRegex(DeviceError, "parked"):
            self.cam.expose(0.05)
        with self.assertRaisesRegex(DeviceError, "parked"):
            self.cam.start_live(0.05)
        cap = self.cam.expose(0.05, kind="dark", wait=True)        # calibration goes on
        self.assertEqual(cap.state, "done", cap.error)
        cap = self.cam.expose(0.05, kind="bias", wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertTrue(self.cam.status()["lights_paused"])
        self.cam.lights_when_parked = True                          # the override
        self.assertEqual(self.cam.expose(0.05, wait=True).state, "done")
        self.cam.lights_when_parked, parked[0] = False, False
        self.assertEqual(self.cam.expose(0.05, wait=True).state, "done")

    def test_parking_stops_the_live_view_and_a_stopped_frame_is_not_left_exposing(self):
        self.cam.start_live(0.3)
        wait(lambda: self.cam.capture.live and self.cam.capture.state == "exposing", what="live frame")
        self.cam.parked = lambda: True
        self.cam.on_parked()
        self.cam.abort()
        wait(lambda: not self.cam.live["on"], what="live view off")
        wait(lambda: self.cam.capture.state != "exposing", what="frame closed")
        self.assertIn(self.cam.capture.state, ("aborted", "done"))

    def test_abort_clears_a_frame_left_exposing_with_nothing_holding_the_camera(self):
        # A stopped Moon frame once stayed "exposing"; every start after it was refused
        from acave_api.camera import Capture
        self.cam.capture = Capture("moon1", "exposing", "light", 0.003, "none", "", "2026-11-20T22:00:00Z")
        self.cam.abort()
        self.assertEqual(self.cam.capture.state, "aborted")

    def test_driver_is_set_up_for_local_files_and_real_devices(self):
        wait(lambda: self.srv.dev(CAM, "ACTIVE_DEVICES").values["ACTIVE_FILTER"] == EFW, what="snoop set")
        self.assertEqual(self.srv.dev(CAM, "UPLOAD_SETTINGS").values["UPLOAD_DIR"],
                         str(self.f.cfg.data_dir / ".incoming"))
        act = self.srv.dev(CAM, "ACTIVE_DEVICES").values
        self.assertEqual((act["ACTIVE_TELESCOPE"], act["ACTIVE_FOCUSER"], act["ACTIVE_FILTER"]),
                         ("ZWO AM5", EAF, EFW))
        self.assertEqual(self.srv.dev(CAM, "SCOPE_INFO").values["FOCAL_LENGTH"], 430.0)
        # another program puts the simulators back: AstroCave corrects it again
        act = self.srv.dev(CAM, "ACTIVE_DEVICES")
        act.values["ACTIVE_TELESCOPE"] = "Telescope Simulator"
        self.srv._push(CAM, "ACTIVE_DEVICES")
        self.cam._snoop_sent = 0.0
        wait(lambda: act.values["ACTIVE_TELESCOPE"] == "ZWO AM5", what="corrected")

    def test_the_guide_camera_gets_its_telescope_and_the_mount(self):
        """The guide camera once had focal length 0 (a driver warning every second while PHD2 looped)
        and snooped simulators that do not exist (no RA/Dec in its frames)."""
        from acave_api.camera import CameraService
        from fake_rig import GCAM
        g = CameraService(self.f.hub, self.f.cfg, role="guide_camera")
        g.scope_info = lambda: (200.0, 50.0)
        wait(lambda: self.srv.dev(GCAM, "SCOPE_INFO").values["FOCAL_LENGTH"] == 200.0, what="guide scope sent")
        self.assertEqual(self.srv.dev(GCAM, "SCOPE_INFO").values["APERTURE"], 50.0)
        act = self.srv.dev(GCAM, "ACTIVE_DEVICES").values
        wait(lambda: act["ACTIVE_TELESCOPE"] == "ZWO AM5", what="guide camera snoops the mount")
        self.assertEqual((act["ACTIVE_FOCUSER"], act["ACTIVE_FILTER"], act["ACTIVE_ROTATOR"]), ("", "", ""))

    def test_preview_only_keeps_no_file(self):
        cap = self.cam.expose(0.2, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(self.data(), [])
        self.assertTrue(self.cam.preview_file.exists())
        self.assertEqual(cap.stats["bayer"], "RGGB")
        self.assertEqual(list((self.f.cfg.data_dir / ".incoming").iterdir()), [])

    def test_preview_and_autorun_keep_their_own_last_frame(self):
        """A Preview must not replace the picture of the last Autorun frame on the Autorun tab."""
        run = self.cam.expose(0.2, save="autorun", target="M 31", wait=True)
        self.assertEqual(run.state, "done", run.error)
        auto = self.cam.lane_file("autorun").read_bytes()
        look = self.cam.expose(0.3, wait=True)
        self.assertEqual(look.state, "done", look.error)
        self.assertEqual(self.cam.lane_file("autorun").read_bytes(), auto)          # untouched by the Preview
        self.assertTrue(self.cam.lane_file("preview").exists())
        last = self.cam.status()["last"]
        self.assertEqual((last["autorun"]["seconds"], last["autorun"]["target"]), (0.2, "M 31"))
        self.assertEqual((last["preview"]["seconds"], last["preview"]["save"]), (0.3, "none"))
        self.assertTrue(last["autorun"]["path"].startswith("Autorun/Light/M 31/"))

    def test_a_flat_test_shot_does_not_replace_the_preview(self):
        """Preview was once "stuck on the flats": the flats' unsaved test shots took its lane."""
        look = self.cam.expose(0.3, wait=True)
        self.assertEqual(look.state, "done", look.error)
        before = self.cam.lane_file("preview").read_bytes()
        test = self.cam.expose(0.2, kind="flat", wait=True)
        self.assertEqual(test.state, "done", test.error)
        self.assertEqual(self.cam.lane_file("preview").read_bytes(), before)
        last = self.cam.status()["last"]
        self.assertEqual(last["preview"]["seconds"], 0.3)
        self.assertEqual(last["calibration"]["kind"], "flat")

    def test_a_mosaic_panel_goes_into_its_mosaic_folder(self):
        """Autorun/Light/Mosaic <name>/<panel>: a mosaic's panels together, apart from other targets."""
        cap = self.cam.expose(0.05, save="autorun", target="M 31 R1C2", group="Mosaic M 31", wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertTrue(cap.path.startswith("Autorun/Light/Mosaic M 31/M 31 R1C2/Light_M 31 R1C2_"), cap.path)
        cap = self.cam.expose(0.05, save="autorun", target="M 13", group="../escape", wait=True)
        self.assertNotIn("..", cap.path)                       # a folder name is cleaned like a target name

    def test_capture_uses_asiair_folders_and_names(self):
        for _ in range(2):
            cap = self.cam.expose(0.2, gain=120, save="autorun", target="M 31", wait=True)
            self.assertEqual(cap.state, "done", cap.error)
        files = self.data()
        self.assertEqual(len(files), 2)
        self.assertTrue(files[0].startswith("Autorun/Light/M 31/Light_M 31_0.2s_Bin1_Red_585MC_gain120_"), files[0])
        self.assertTrue(files[0].endswith("_2C_0001.fit") and files[1].endswith("_0002.fit"), files)
        h = fits.header(self.f.cfg.data_dir / files[0])
        self.assertEqual((h["OBJECT"], h["FOCALLEN"]), ("M 31", 430.0))
        cap = self.cam.expose(0.1, kind="dark", save="autorun", wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertRegex(cap.path, r"^Autorun/Dark/Dark_0\.1s_Bin1_585MC_gain120_\d{8}-\d{6}_2C_0001\.fit$")
        cap = self.cam.expose(0.1, save="preview", target="M 31", wait=True)
        self.assertTrue(cap.path.startswith("Preview/M 31/Light_M 31_"), cap.path)

    def test_numbers_go_on_after_frames_are_deleted(self):
        """Numbering once counted the frames in the folder, so after "delete after copy" it began again at
        0001 and repeated names already on the NAS."""
        for _ in range(2):
            self.assertEqual(self.cam.expose(0.1, save="autorun", target="M 33", wait=True).state, "done")
        for f in self.data():
            (self.f.cfg.data_dir / f).unlink()            # copied away and deleted here
        cap = self.cam.expose(0.1, save="autorun", target="M 33", wait=True)
        self.assertTrue(cap.path.endswith("_0003.fit"), cap.path)
        other = self.cam.expose(0.1, save="autorun", target="M 81", wait=True)
        self.assertTrue(other.path.endswith("_0001.fit"), other.path)   # each folder counts on its own

    def test_frames_already_there_are_never_numbered_again(self):
        from acave_api.camera import next_seq
        folder = self.f.cfg.data_dir / "Autorun" / "Light" / "M 1"
        folder.mkdir(parents=True)
        (folder / "Light_M 1_60s_Bin1_0007.fit").write_bytes(b"")     # from before the record was kept
        self.assertEqual(next_seq(folder, "Light_M 1_", self.f.cfg.state_dir), 8)
        (self.f.cfg.state_dir / "frame-numbers.json").write_text("not json")   # a damaged record
        self.assertEqual(next_seq(folder, "Light_M 1_", self.f.cfg.state_dir), 8)

    def test_errors(self):
        with self.assertRaises(ConfigError):
            self.cam.expose(0)
        with self.assertRaises(ConfigError):
            self.cam.expose(1, kind="flatdark")
        with self.assertRaises(ConfigError):
            self.cam.expose(1, save="autorun")  # light frames need a target
        self.srv.fail_next = True
        cap = self.cam.expose(0.1, wait=True)
        self.assertEqual(cap.state, "failed")
        self.assertIn("exposure error", cap.error)

    def test_busy_and_abort(self):
        cap = self.cam.expose(5)
        wait(lambda: self.f.hub.prop(CAM, "CCD_EXPOSURE").state == "Busy", what="exposing")
        with self.assertRaises(DeviceError):
            self.cam.expose(1)
        self.cam.abort()
        wait(lambda: cap.state == "aborted", what="aborted")
        self.assertIn((CAM, "CCD_ABORT_EXPOSURE", {"ABORT": True}), self.srv.world.log)
        self.assertEqual(self.cam.expose(0.1, wait=True).state, "done")  # free again

    def test_autorun_takes_several_frames(self):
        cap = self.cam.expose(0.1, save="autorun", target="M42", count=3, wait=True)
        self.assertEqual((cap.state, cap.index, cap.saved), ("done", 3, 3), cap.error)
        self.assertEqual([f[-9:] for f in self.data()], ["_0001.fit", "_0002.fit", "_0003.fit"])
        with self.assertRaises(ConfigError):
            self.cam.expose(0.1, count=2)  # several frames only when saved

    def test_cooling_state(self):
        from acave_api.camera import _cooling_state
        from acave_devices.indi import Property
        def p(vals, st="Ok"):
            pr = Property("d", "n", "Number", st, "rw", "", "", "")
            pr.values.update(vals)
            return pr
        on, off = p({"COOLER_ON": True}), p({"COOLER_ON": False})
        self.assertEqual(_cooling_state(p({"CCD_TEMPERATURE_VALUE": 5.0}), off, 0.0, None), "off")
        self.assertEqual(_cooling_state(p({"CCD_TEMPERATURE_VALUE": 5.0}), on, 60.0, -10.0), "cooling")
        self.assertEqual(_cooling_state(p({"CCD_TEMPERATURE_VALUE": -9.8}), on, 40.0, -10.0), "at target")
        self.assertEqual(_cooling_state(p({"CCD_TEMPERATURE_VALUE": -15.0}), on, 0.0, -10.0), "warming up")

    def test_cooler(self):
        self.cam.set_cooler(True, -10)
        wait(lambda: (CAM, "CCD_TEMPERATURE", {"CCD_TEMPERATURE_VALUE": -10.0}) in self.srv.world.log, what="target")
        self.assertIn((CAM, "CCD_COOLER", {"COOLER_ON": True, "COOLER_OFF": False}), self.srv.world.log)
        with self.assertRaises(ConfigError):
            self.cam.set_cooler(True, -80)

    def test_cooler_comes_back_after_a_driver_restart(self):
        """An update restarts the drivers; the cooler must not stay off."""
        on = (CAM, "CCD_COOLER", {"COOLER_ON": True, "COOLER_OFF": False})
        self.cam.set_cooler(True, -15)
        wait(lambda: self.srv.world.log.count(on) == 1, what="cooler on")
        # the fake driver logs a command before it applies it: flipping in between was undone
        wait(lambda: self.f.hub.values(CAM, "CCD_COOLER").get("COOLER_ON"), what="cooler on applied")
        self.srv.dev(CAM, "CCD_COOLER").values.update(COOLER_ON=False, COOLER_OFF=True)   # the driver restarted
        self.srv._push(CAM, "CCD_COOLER")                                                    # noqa: SLF001
        wait(lambda: not self.f.hub.values(CAM, "CCD_COOLER").get("COOLER_ON"), what="cooler seen off")
        CameraService(self.f.hub, self.f.cfg)                    # AstroCave restarted too: a new connection
        wait(lambda: self.srv.world.log.count(on) == 2, what="cooler back on")
        self.assertEqual(self.srv.world.log.count((CAM, "CCD_TEMPERATURE", {"CCD_TEMPERATURE_VALUE": -15.0})), 2)

    def test_the_target_goes_back_even_when_the_driver_comes_back_cooling_and_again_once_it_settles(self):
        """After three updates the camera once warmed up although the cooler was "back on, target -20 C"."""
        from acave_api import camera as camera_mod
        tgt = (CAM, "CCD_TEMPERATURE", {"CCD_TEMPERATURE_VALUE": -15.0})
        self.cam.set_cooler(True, -15)
        wait(lambda: self.srv.world.log.count(tgt) == 1, what="target")
        old = camera_mod.COOLER_RESEND_S
        camera_mod.COOLER_RESEND_S = (0.3, 0.6)
        try:
            CameraService(self.f.hub, self.f.cfg)   # restarted; the driver kept its cooler on (at its own target)
            wait(lambda: self.srv.world.log.count(tgt) >= 2, what="target sent on reconnect")
            wait(lambda: self.srv.world.log.count(tgt) >= 4, what="target sent again as the driver settles")
        finally:
            camera_mod.COOLER_RESEND_S = old

    def test_a_deliberate_off_stays_off(self):
        on = (CAM, "CCD_COOLER", {"COOLER_ON": True, "COOLER_OFF": False})
        self.cam.set_cooler(True, -15)
        self.cam.set_cooler(False)                               # a person, or the cooler-off-when-parked rule
        wait(lambda: (CAM, "CCD_COOLER", {"COOLER_ON": False, "COOLER_OFF": True}) in self.srv.world.log, what="off")
        CameraService(self.f.hub, self.f.cfg)
        time.sleep(0.5)
        self.assertEqual(self.srv.world.log.count(on), 1)

    def test_status(self):
        st = self.cam.status()
        self.assertEqual((st["device"], st["gain"], st["frame_type"], st["sensor"]["bayer"]), (CAM, 200, "light", "RGGB"))


class DarkSlotTests(unittest.TestCase):
    """Darks and bias go through the wheel's dark slot when it has one, and the filter goes back afterwards."""

    def setUp(self):
        self.f = MountFixture(server_cls=FakeRigServer)
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.f.cfg.camera.min_free_mb = 0
        self.cam = CameraService(self.f.hub, self.f.cfg)
        self.wheel = WheelService(self.f.hub, self.f.cfg)
        self.found: list[dict] = []
        self.cam.before_dark = dark_slot_hook(self.wheel, lambda: self.found)
        wait(lambda: self.f.hub.values(EFW, "FILTER_NAME"), what="wheel")
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="hub sees the camera")
        self.wheel.set_slot(2)
        self.wheel.wait_for(2)

    def tearDown(self):
        self.f.close()

    def slots_sent(self):
        return [v["FILTER_SLOT_VALUE"] for d, n, v in self.f.server.world.log if d == EFW and n == "FILTER_SLOT"]

    def test_default_filter_is_kept_and_turned_to(self):
        """A solar session once ran through a light-pollution filter left in the path. A chosen first filter is turned to."""
        self.assertFalse(self.wheel.go_default("start-up"))           # none chosen: nothing moves
        self.wheel.set_default(3)
        self.assertEqual(self.wheel.status()["default_slot"], 3)
        self.assertEqual(WheelService(self.f.hub, self.f.cfg).default_slot, 3)   # kept across a restart
        self.assertTrue(self.wheel.go_default("solar mode"))
        self.wheel.wait_for(3)
        self.assertFalse(self.wheel.go_default("solar mode"))         # already in
        with self.assertRaises(Exception):
            self.wheel.set_default(9)
        self.wheel.set_default(None)
        self.assertIsNone(self.wheel.status()["default_slot"])

    def test_the_wheel_is_turned_off_dark_before_light_is_needed(self):
        """A Sun watch once started on the Dark slot (left from the darks) and never saw the
        Sun. Before the Sun or the Moon the wheel turns off a dark slot, to the default filter if one is set."""
        names = self.wheel.status()["names"]
        self.assertEqual(self.wheel.off_dark("the Sun watch"), "")    # on a plain filter: nothing moves
        dark = next((i + 1 for i, n in enumerate(names) if WheelService.is_dark(n)), None)
        if dark is None:   # the fake wheel has no dark slot: name one
            self.wheel.rename([*names[:-1], "Dark"])
            wait(lambda: self.wheel.status()["names"][-1] == "Dark", what="renamed")
            dark = len(names)
        self.wheel.set_slot(dark)
        self.wheel.wait_for(dark)
        self.wheel.set_default(3)
        msg = self.wheel.off_dark("the Sun watch")
        self.assertIn("for the Sun watch", msg)
        self.assertEqual(self.wheel.status()["slot"], 3)
        # every slot dark and no default: refused with why, never left there silently
        self.wheel.set_default(None)
        self.wheel.rename(["Dark"] * len(names))
        wait(lambda: self.wheel.status()["names"][0] == "Dark", what="renamed")
        with self.assertRaisesRegex(DeviceError, "choose a filter"):
            self.wheel.off_dark("the Sun")

    def test_a_shot_pauses_live_video(self):
        """Shoot during solar live video was once refused ("camera busy"); the video now steps aside."""
        paused = []
        self.cam.release_for_shot = lambda: paused.append(True)
        cap = self.cam.expose(0.05, save="none", wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(paused, [True])

    def test_no_dark_slot_nothing_moves(self):
        cap = self.cam.expose(0.05, kind="dark", save="autorun", wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(self.slots_sent(), [2])

    def test_a_slot_named_dark_and_back(self):
        self.wheel.rename(["Red", "Green", "Blue", "Dark", "SII"])
        wait(lambda: self.wheel.status()["names"][3] == "Dark", what="renamed")
        cap = self.cam.expose(0.001, kind="bias", save="autorun", count=2, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(self.slots_sent(), [2, 4, 2])                 # to the dark slot once, then back
        self.cam.expose(0.05, save="autorun", target="M 13", wait=True)  # lights: left alone
        self.assertEqual(self.slots_sent(), [2, 4, 2])

    def test_the_next_row_can_start_as_soon_as_the_last_one_says_done(self):
        """Bias then darks. "done" came while the filter was still going back, and the darks were
        refused with "the camera is busy". Done now means the camera is free."""
        import threading
        import time as _t
        slow = threading.Event()

        def hook(dev, cap):
            def back():
                _t.sleep(0.6)   # the wheel turning back and the focuser taking its offset
                slow.set()
            return back
        self.cam.before_dark = hook
        cap = self.cam.expose(0.001, kind="bias", save="autorun", wait=False)
        wait(lambda: cap.state in ("done", "failed", "aborted"), timeout=30, what="bias done")
        self.assertEqual(cap.state, "done", cap.error)
        self.assertTrue(slow.is_set())                               # the undo had finished first
        nxt = self.cam.expose(0.05, kind="dark", save="autorun", wait=True)   # no "camera is busy"
        self.assertEqual(nxt.state, "done", nxt.error)

    def test_a_slot_filter_id_found_dark(self):
        self.found = [{"slot": 5, "kind": "dark"}]
        self.cam.expose(0.05, kind="dark", save="autorun", wait=True)
        self.assertEqual(self.slots_sent(), [2, 5, 2])
        self.assertEqual(dark_slot_of(["L", "Blank"]), 2)
        self.assertEqual(dark_slot_of(["Lum", "Ha 7nm"]), None)        # no word match inside other names
        self.assertEqual(dark_slot_of(["L", "R", "Cap"]), 3)


class AccessoryTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture(server_cls=FakeRigServer)
        self.foc, self.wheel = FocuserService(self.f.hub, self.f.cfg), WheelService(self.f.hub, self.f.cfg)
        wait(lambda: self.f.hub.values(EFW, "FILTER_NAME"), what="wheel")

    def tearDown(self):
        self.f.close()

    def test_focuser(self):
        self.assertEqual(self.foc.status()["position"], 25685.0)
        self.foc.move_by(-100)
        wait(lambda: self.foc.status()["position"] == 25585.0 and not self.foc.status()["moving"], what="moved")
        self.assertEqual(self.foc.move_by(-10 ** 6)["target"], 0)  # clamped to the range
        with self.assertRaises(ConfigError):
            self.foc.move_to(200000)

    def test_wheel(self):
        self.assertEqual(self.wheel.status()["names"], ["Red", "Green", "Blue", "H_Alpha", "SII"])
        self.wheel.set_slot(4)
        wait(lambda: self.wheel.status()["filter"] == "H_Alpha", what="slot 4")
        with self.assertRaises(ConfigError):
            self.wheel.set_slot(6)

    def test_rename_filters(self):
        self.wheel.rename(["L", "R", "G", "B", "Ha 7nm"])
        wait(lambda: self.wheel.status()["names"] == ["L", "R", "G", "B", "Ha 7nm"], what="renamed")
        with self.assertRaises(ConfigError):
            self.wheel.rename(["L", "R"])
        with self.assertRaises(ConfigError):
            self.wheel.rename(["L", "R", "G", "B", "  "])


class Bandwidth(unittest.TestCase):
    def test_set_and_put_back(self):
        from types import SimpleNamespace
        from acave_api.camera import usb_bandwidth
        props = {"CCD_CONTROLS": SimpleNamespace(values={"BandWidth": 40, "Gain": 0})}
        sent = []
        c = SimpleNamespace(get=lambda d, n: props.get(n),
                            set=lambda d, n, v, timeout=0: (sent.append(v), props["CCD_CONTROLS"].values.update(v)))
        self.assertEqual(usb_bandwidth(c, "cam", 80, 5), 40)
        self.assertEqual(props["CCD_CONTROLS"].values["BandWidth"], 80)
        self.assertEqual(usb_bandwidth(c, "cam", 40, 5), 80)
        self.assertIsNone(usb_bandwidth(c, "cam", None, 5))          # nothing to put back
        self.assertEqual(len(sent), 2)
        props.clear()
        self.assertIsNone(usb_bandwidth(c, "cam", 80, 5))            # a camera without the control


if __name__ == "__main__":
    unittest.main()


class CameraApiTests(unittest.TestCase):
    def test_expose_and_fetch_preview(self):
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        f = MountFixture(server_cls=FakeRigServer)
        try:
            f.cfg.data_dir, f.cfg.camera.min_free_mb = f.tmp / "data", 0
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            wait(lambda: f.server.dev(CAM, "UPLOAD_MODE").values["UPLOAD_LOCAL"], what="camera set up")
            wait(lambda: f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="hub sees it")
            self.assertEqual(c.get("/api/camera/preview.jpg").status_code, 404)
            r = c.post("/api/camera/expose", json={"seconds": 0.2, "save": "autorun", "target": "M31"})
            self.assertEqual(r.status_code, 200, r.text)
            wait(lambda: c.get("/api/camera").json()["capture"]["state"] == "done", what="capture done")
            r = c.get("/api/camera/preview.jpg")
            self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/jpeg"))
            st = c.get("/api/status").json()
            self.assertTrue(st["camera"]["capture"]["path"].startswith("Autorun/Light/M31/"))
            r = c.get("/api/camera/full.jpg")   # the zoom view: the saved frame itself, not the small preview
            self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/jpeg"))
            self.assertEqual(c.get("/api/camera/full.jpg").content, r.content)   # made once per frame
            self.assertEqual(st["wheel"]["filter"], "Red")
            self.assertEqual(c.post("/api/camera/expose", json={"seconds": -1}).status_code, 400)
            self.assertEqual(c.post("/api/focuser/move", json={}).status_code, 400)
            self.assertEqual(c.post("/api/focuser/move", json={"steps": 50}).status_code, 200)
            self.assertEqual(c.post("/api/wheel/slot", json={"slot": 9}).status_code, 400)
        finally:
            f.close()
