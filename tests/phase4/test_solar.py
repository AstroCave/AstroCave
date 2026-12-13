"""Solar mode: the Sun limit is lifted only for a configured solar camera, mount and a confirmation."""

from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace
from pathlib import Path

import _path  # noqa: F401
from acave_api import astro, solar
from acave_api.config import SolarCfg
from acave_api.solar import SolarService
from acave_devices.errors import ConfigError, DeviceError
from fake_indiserver import MOUNT, P, _vec
from fake_mount import FakeMountServer
from helpers import MountFixture, make_config, wait

CAM = "ZWO CCD ASI432MM"


class SolarServer(FakeMountServer):
    """The fake mount plus its model and tracking rates, and a solar camera that records SER files."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        m = self.world.devices[MOUNT]
        m["MOUNT_FIRMWARE"] = P("Text", {"MODEL": "AM3", "VERSION": "1.4.6"}, perm="ro")
        m["TELESCOPE_TRACK_MODE"] = P("Switch", {"TRACK_SIDEREAL": True, "TRACK_SOLAR": False, "TRACK_LUNAR": False,
                                                 "TRACK_CUSTOM": False}, rule="OneOfMany")
        self.world.devices[CAM] = {
            "CONNECTION": P("Switch", {"CONNECT": True, "DISCONNECT": False}, rule="OneOfMany"),
            "CCD_INFO": P("Number", {"CCD_PIXEL_SIZE": 9.0, "CCD_MAX_X": 1608.0, "CCD_MAX_Y": 1104.0}, perm="ro"),
            "CCD_VIDEO_FORMAT": P("Switch", {"ASI_IMG_RAW8": False, "ASI_IMG_RAW16": True}, rule="OneOfMany"),
            "CCD_STREAM_RECORDER": P("Switch", {"SER": True}, rule="OneOfMany"),
            "CCD_VIDEO_STREAM": P("Switch", {"STREAM_ON": False, "STREAM_OFF": True}, rule="OneOfMany"),
            "STREAMING_EXPOSURE": P("Number", {"STREAMING_EXPOSURE_VALUE": 0.1, "STREAMING_DIVISOR_VALUE": 1}),
            "RECORD_FILE": P("Text", {"RECORD_FILE_DIR": "", "RECORD_FILE_NAME": ""}),
            "RECORD_OPTIONS": P("Number", {"RECORD_DURATION": 1, "RECORD_FRAME_TOTAL": 30}),
            "RECORD_STREAM": P("Switch", {"RECORD_ON": False, "RECORD_DURATION_ON": False, "RECORD_FRAME_ON": False,
                                          "RECORD_OFF": True}, rule="OneOfMany"),
            "FPS": P("Number", {"EST_FPS": 0, "AVG_FPS": 0}, perm="ro"),
            # as live video leaves it: binned 2x2, the whole (binned) frame
            "CCD_BINNING": P("Number", {"HOR_BIN": 2, "VER_BIN": 2}),
            "CCD_STREAM_FRAME": P("Number", {"X": 0, "Y": 0, "WIDTH": 804, "HEIGHT": 552}),
            "CCD_FRAME": P("Number", {"X": 0, "Y": 0, "WIDTH": 1608, "HEIGHT": 1104}),   # the camera's readout area
        }

    def _handle(self, conn, tag, a, kids) -> None:
        super()._handle(conn, tag, a, kids)
        if a.get("device") == CAM and a.get("name") == "RECORD_STREAM" and dict(kids).get("RECORD_FRAME_ON") == "On":
            threading.Thread(target=self._record, daemon=True).start()

    stale_off = False   # the driver's old "off" came back just after the start
    stale_off_growing = False   # ... while the file was already growing

    def _record(self) -> None:  # the driver writes <dir>/<name>.ser, then switches recording off
        cam = self.world.devices[CAM]
        if self.stale_off:
            cam["RECORD_STREAM"].values = {"RECORD_ON": False, "RECORD_DURATION_ON": False, "RECORD_FRAME_ON": False,
                                           "RECORD_OFF": True}
            cam["RECORD_STREAM"].state = "Ok"
            self._broadcast(_vec("set", CAM, "RECORD_STREAM", cam["RECORD_STREAM"]))
            time.sleep(1.2)   # the poll sees "off" before it ever sees the recording
        cam["RECORD_STREAM"].values = {"RECORD_ON": False, "RECORD_DURATION_ON": False, "RECORD_FRAME_ON": True,
                                       "RECORD_OFF": False}
        cam["RECORD_STREAM"].state = "Busy"   # recording, as the ZWO driver says it
        self._broadcast(_vec("set", CAM, "RECORD_STREAM", cam["RECORD_STREAM"]))
        time.sleep(0.8)
        folder = Path(cam["RECORD_FILE"].values["RECORD_FILE_DIR"])
        ser = folder / (cam["RECORD_FILE"].values["RECORD_FILE_NAME"].replace("_T_", "120000") + ".ser")
        ser.write_bytes(b"LUCAM-RECORDER" + b"\0" * 164 + b"\0" * 4096)
        if self.stale_off_growing:
            cam["RECORD_STREAM"].values = {"RECORD_ON": False, "RECORD_DURATION_ON": False, "RECORD_FRAME_ON": False,
                                           "RECORD_OFF": True}
            cam["RECORD_STREAM"].state = "Ok"
            self._broadcast(_vec("set", CAM, "RECORD_STREAM", cam["RECORD_STREAM"]))
            for _ in range(8):   # still recording: the file keeps growing for 4 s after the stale "off"
                time.sleep(0.5)
                with open(ser, "ab") as f:
                    f.write(b"\0" * 4096)
        cam["FPS"].values["AVG_FPS"] = 98.5
        self._broadcast(_vec("set", CAM, "FPS", cam["FPS"]))
        cam["RECORD_STREAM"].values = {"RECORD_ON": False, "RECORD_DURATION_ON": False, "RECORD_FRAME_ON": False,
                                       "RECORD_OFF": True}
        cam["RECORD_STREAM"].state = "Ok"
        self._broadcast(_vec("set", CAM, "RECORD_STREAM", cam["RECORD_STREAM"]))


class SolarTests(unittest.TestCase):
    def setUp(self):
        sra, sdec = astro.sun_radec(astro.now())  # the scope starts 90 deg from the Sun
        self.f = MountFixture(server_cls=SolarServer, server_kwargs={"ra": (sra + 6) % 24, "dec": 0.0})
        self.f.cfg.mount.min_goto_alt_deg = -90  # the test runs at any time of day
        self.f.mount.horizon_alt = lambda az: -90.0
        self.f.cfg.mount.sun_avoid_deg = 20.0  # the fixture turns it off
        self.f.cfg.solar = SolarCfg(enabled=True, telescope="H-alpha 60 mm", focal_mm=500, cameras=["ZWO CCD ASI432"],
                                    mount_models=["AM3"], frames=50, exposure_ms=2.0)
        self.f.cfg.data_dir = self.f.tmp / "data"
        wait(lambda: self.f.hub.values(MOUNT, "MOUNT_FIRMWARE").get("MODEL") and self.f.hub.prop(CAM, "RECORD_STREAM"),
             what="solar devices")
        self.now = [time.time()]
        self.s = SolarService(self.f.hub, self.f.cfg, self.f.mount, clock=lambda: self.now[0])

    def tearDown(self):
        self.f.close()

    def set_model(self, model):
        p = self.f.server.world.devices[MOUNT]["MOUNT_FIRMWARE"]
        p.values["MODEL"] = model
        self.f.server._broadcast(_vec("set", MOUNT, "MOUNT_FIRMWARE", p))
        wait(lambda: self.f.hub.values(MOUNT, "MOUNT_FIRMWARE").get("MODEL") == model, what="model")

    def test_sun_refused_without_solar_mode(self):
        with self.assertRaisesRegex(DeviceError, "needs solar mode"):
            self.s.goto("sun", True)
        sra, sdec = astro.sun_radec(astro.now())
        with self.assertRaisesRegex(DeviceError, "from the Sun"):
            self.f.mount.goto(sra, sdec, confirm=True)   # the ordinary goto keeps the limit
        with self.assertRaisesRegex(DeviceError, "confirmation"):
            self.s.confirm(False)

    def test_another_connected_camera_keeps_solar_mode_off(self):
        self.s.other_cameras = lambda: ["ZWO CCD ASI585MC Pro"]
        with self.assertRaisesRegex(DeviceError, "another camera is connected"):
            self.s.confirm(True)
        self.s.other_cameras = lambda: []
        self.assertTrue(self.s.confirm(True)["active"])
        self.s.other_cameras = lambda: ["ZWO CCD ASI585MC Pro"]   # plugged in mid-session: solar mode ends
        self.assertFalse(self.s.active())

    def test_confirmed_solar_mode_goes_to_the_sun_with_solar_tracking(self):
        st = self.s.confirm(True)
        self.assertTrue(st["active"])
        self.assertEqual((st["pixel_scale"], st["sun_px"]), (3.71, 518))
        self.s.goto("sun", True)
        wait(lambda: self.f.mount.op.state == "done", timeout=8, what="goto done")
        sra, sdec = astro.sun_radec(astro.now())
        eod = self.f.hub.values(MOUNT, "EQUATORIAL_EOD_COORD")
        self.assertLess(astro.separation_deg(eod["RA"], eod["DEC"], sra, sdec), 0.2)
        self.assertTrue(self.f.hub.values(MOUNT, "TELESCOPE_TRACK_MODE").get("TRACK_SOLAR"))
        self.assertEqual(self.s.status()["track_mode"], "solar")

    def test_an_unmeasured_line_never_refuses_the_sun_and_the_offset_after_home_is_added(self):
        """A borrowed horizon line refused the Sun at alt 16 / az 148; and after a Home the Go To
        is aimed off by the last Sun sync's offset."""
        self.s.confirm(True)
        self.f.mount.horizon_alt = lambda az: 89.0   # a wall all round: as if the Sun were behind it
        self.s.line_measured = lambda: True
        with self.assertRaisesRegex(DeviceError, "local horizon"):
            self.s.goto("sun", True)
        self.s.line_measured = lambda: False
        self.s.sun_correction = lambda: {"d_ra_hours": 0.0, "d_dec_deg": 0.5, "note": "aimed 0.5 deg off"}
        out = self.s.goto("sun", True)
        self.assertTrue(any("not measured for this rig" in n for n in out["notes"]))
        self.assertIn("aimed 0.5 deg off", out["notes"])
        wait(lambda: self.f.mount.op.state != "running", timeout=8, what="goto done")
        sra, sdec = astro.sun_radec(astro.now())
        eod = self.f.hub.values(MOUNT, "EQUATORIAL_EOD_COORD")
        self.assertAlmostEqual(eod["DEC"], sdec + 0.5, delta=0.1)

    def test_other_mount_or_expiry_ends_solar_mode(self):
        self.s.confirm(True)
        self.set_model("AM5")   # another rig's mount on this Pi
        self.assertFalse(self.s.active())
        self.assertIn("not one of the solar rig's mounts", " ".join(self.s.problems()))
        with self.assertRaises(DeviceError):
            self.s.confirm(True)
        self.set_model("AM3")
        self.assertFalse(self.s.active())   # a new confirmation is needed
        self.s.confirm(True)
        self.now[0] += 7 * 3600
        self.assertFalse(self.s.active())

    def test_not_enabled_or_no_solar_camera(self):
        self.f.cfg.solar.enabled = False
        self.assertIn("not enabled", self.s.problems()[0])
        self.f.cfg.solar.enabled, self.f.cfg.solar.cameras = True, ["ZWO CCD ASI2600"]
        self.assertIn("no solar camera", self.s.problems()[0])

    def test_any_mount_when_no_models_are_listed(self):
        self.f.cfg.solar.mount_models = []
        self.set_model("AM5")
        self.assertEqual(self.s.problems(), [])

    def test_with_the_stick_gone_it_records_on_the_card(self):
        """The USB stick the solar folder links to drops off: record on the card, and say so."""
        from unittest import mock
        with mock.patch("acave_api.storage.missing_drive", return_value="/mnt/astrocave-usb"):
            self.s.record("sun", frames=200, exposure_ms=1.5, gain=120)
            wait(lambda: self.s.rec.state != "recording", timeout=15, what="recording")
        self.assertEqual(self.s.rec.state, "done", self.s.rec.error)
        self.assertIn("/solar-card/", self.s.rec.file)
        self.assertIn("not mounted", self.s.rec.note)
        rec = self.s.recordings()
        self.assertTrue(rec and rec[0]["on_card"])
        self.s.delete_recording(rec[0]["name"])                       # and it can be deleted from there
        self.assertEqual(self.s.recordings(), [])

    def test_an_old_off_while_the_file_grows_is_not_the_end(self):
        self.f.server.stale_off_growing = True
        self.s.record("sun", frames=200, exposure_ms=1.5, gain=120)
        time.sleep(3.0)
        self.assertEqual(self.s.rec.state, "recording")              # the file still grows: not over
        wait(lambda: self.s.rec.state != "recording", timeout=20, what="recording")
        self.assertEqual(self.s.rec.state, "done", self.s.rec.error)
        self.assertGreaterEqual(Path(self.s.rec.file).stat().st_size, 178 + 9 * 4096)   # all of it, then done

    def test_an_old_off_just_after_the_start_is_not_the_end(self):
        self.f.server.stale_off = True
        self.s.record("sun", frames=200, exposure_ms=1.5, gain=120)
        time.sleep(1.0)
        self.assertEqual(self.s.rec.state, "recording")              # not "done" at 0 frames
        wait(lambda: self.s.rec.state != "recording", timeout=15, what="recording")
        self.assertEqual(self.s.rec.state, "done", self.s.rec.error)
        self.assertTrue(self.s.rec.file.endswith("sun_120000.ser"))

    def test_record_video(self):
        self.s.record("sun", frames=200, exposure_ms=1.5, gain=120)
        wait(lambda: self.s.rec.state != "recording", timeout=10, what="recording")
        self.assertEqual(self.s.rec.state, "done", self.s.rec.error)
        self.assertTrue(self.s.rec.file.endswith("sun_120000.ser"))
        self.assertEqual(self.s.rec.fps, 98.5)
        cam = self.f.server.world.devices[CAM]
        self.assertEqual(cam["RECORD_OPTIONS"].values["RECORD_FRAME_TOTAL"], 200)
        self.assertAlmostEqual(cam["STREAMING_EXPOSURE"].values["STREAMING_EXPOSURE_VALUE"], 0.0015)
        fmt = [v for d, n, v in self.f.server.world.log if d == CAM and n == "CCD_VIDEO_FORMAT"]
        self.assertTrue(fmt[0].get("ASI_IMG_RAW8"))                 # recorded in 8 bits (fast)
        self.assertTrue(cam["CCD_VIDEO_FORMAT"].values["ASI_IMG_RAW16"])   # and put back: still frames are 16-bit
        with self.assertRaises(ConfigError):
            self.s.record("sun", frames=0)
        sent = [(n, v) for d, n, v in self.f.server.world.log if d == CAM and n in ("CCD_BINNING", "CCD_STREAM_FRAME")]
        self.assertEqual(sent[0], ("CCD_BINNING", {"HOR_BIN": 1.0, "VER_BIN": 1.0}))   # full resolution first
        self.assertEqual(sent[1][0], "CCD_STREAM_FRAME")                              # then the crop round the Sun
        self.assertEqual(cam["CCD_BINNING"].values["HOR_BIN"], 2)                     # put back afterwards
        self.assertEqual(cam["CCD_STREAM_FRAME"].values["WIDTH"], 804)

    def test_a_prominence_recording_is_named_prom(self):
        """The limb overexposed on purpose for prominences, kept apart from the disk recordings."""
        self.s.record("sun", frames=50, exposure_ms=6.4, kind="prom")
        wait(lambda: self.s.rec.state != "recording", timeout=10, what="recording")
        self.assertEqual(self.s.rec.state, "done", self.s.rec.error)
        self.assertTrue(Path(self.s.rec.file).name.startswith("prom_"), self.s.rec.file)
        for bad in (dict(target="moon", kind="prom"), dict(target="sun", kind="prom", box={"x": 800, "y": 500}),
                    dict(target="sun", kind="flare")):
            with self.assertRaises(ConfigError):
                self.s.record(frames=50, exposure_ms=6.4, **bad)

    def test_a_prominence_recording_is_16_bit(self):
        """Prominence recordings once came out 8-bit (the Sun's default): at 4x the exposure the
        limb zone sat at 5-45 ADU and the picture showed no prominences. Full depth for them."""
        self.s.record("sun", frames=50, exposure_ms=6.4, kind="prom")
        wait(lambda: self.s.rec.state != "recording", timeout=10, what="recording")
        self.assertEqual(self.s.rec.state, "done", self.s.rec.error)
        self.assertEqual(self.s.rec.bits, 16)
        fmt = [v for d, n, v in self.f.server.world.log if d == CAM and n == "CCD_VIDEO_FORMAT"]
        self.assertTrue(fmt[0].get("ASI_IMG_RAW16"))

    def test_the_moon_records_in_16_bits(self):
        """The Moon's bright limb and dim terminator in one frame need the depth."""
        self.s.record("moon", frames=20, exposure_ms=4.0)
        wait(lambda: self.s.rec.state != "recording", timeout=10, what="recording")
        self.assertEqual(self.s.rec.state, "done", self.s.rec.error)
        self.assertEqual(self.s.rec.bits, 16)
        fmt = [v for d, n, v in self.f.server.world.log if d == CAM and n == "CCD_VIDEO_FORMAT"]
        self.assertTrue(fmt[0].get("ASI_IMG_RAW16"))
        self.s.record("moon", frames=20, exposure_ms=4.0, bits=8)     # 8 when asked (faster)
        wait(lambda: self.s.rec.state != "recording", timeout=10, what="recording")
        self.assertEqual(self.s.rec.bits, 8)
        with self.assertRaises(ConfigError):
            self.s.record("moon", frames=20, bits=12)

    def test_a_spot_box_is_read_by_the_camera_itself_not_cropped_after(self):
        """The stream frame was once a software crop of the whole sensor: a 384 px spot box ran at the full
        sensor's 12 fps. The camera's readout area reads only the box (125 fps on the ASI2600MC)."""
        cam = self.f.server.world.devices[CAM]
        self.s.record("sun", frames=50, exposure_ms=1.0, box={"x": 800, "y": 500, "size": 384})
        wait(lambda: self.s.rec.state != "recording", timeout=10, what="recording")
        self.assertEqual(self.s.rec.state, "done", self.s.rec.error)
        sent = [(n, v) for d, n, v in self.f.server.world.log if d == CAM and n in ("CCD_FRAME", "CCD_STREAM_FRAME")]
        self.assertEqual(sent[0], ("CCD_FRAME", {"X": 608.0, "Y": 308.0, "WIDTH": 384.0, "HEIGHT": 384.0}))
        self.assertEqual(sent[1], ("CCD_STREAM_FRAME", {"X": 0.0, "Y": 0.0, "WIDTH": 384.0, "HEIGHT": 384.0}))
        self.assertEqual(self.s.rec.roi, [608, 308, 384, 384])           # where on the sensor, for the next box
        self.assertEqual(self.s.rec.frame, "384x384")
        self.assertEqual(cam["CCD_FRAME"].values["WIDTH"], 1608)          # the whole sensor again for still frames
        self.assertEqual(cam["CCD_STREAM_FRAME"].values["WIDTH"], 804)

    def test_recording_is_cropped_to_the_sun_and_never_fills_the_card(self):
        """1000 frames of the whole 26-megapixel sensor (26 GB, 11 GB free) at 3.5 fps."""
        from acave_api import solar as mod
        from acave_api.solar import sun_frame
        self.assertEqual(sun_frame(860, 6248, 4176), (2580, 1544, 1088, 1088))   # 860 px + a fifth -> 1088, centred
        self.assertEqual(sun_frame(None, 6248, 4176), (0, 0, 6248, 4176))
        old = mod.shutil.disk_usage
        mod.shutil.disk_usage = lambda p: SimpleNamespace(free=int(2.05 * 1024 ** 3))   # just over the 2 GB kept free
        self.addCleanup(setattr, mod.shutil, "disk_usage", old)
        with self.assertRaisesRegex(ConfigError, "2 GB must stay free"):
            self.s.record("sun", frames=100000, exposure_ms=1.0)
        self.assertEqual(self.s.rec.state, "idle")                      # nothing started

    def test_a_full_drive_records_on_the_card(self):
        """The stick is 93% full and the spot box and prominences were once skipped while
        the card had 43 GB free: record on the card, and say so."""
        from unittest import mock
        from acave_api import solar as mod
        old = mod.shutil.disk_usage
        mod.shutil.disk_usage = lambda p: SimpleNamespace(free=int(2.05 * 1024 ** 3))   # the drive: just over 2 GB
        self.addCleanup(setattr, mod.shutil, "disk_usage", old)
        with mock.patch.object(self.s, "_card_free", return_value=40 * 1024 ** 3):
            self.s.record("sun", frames=2000, exposure_ms=1.0)   # 0.8 GB: over the drive's room, well inside the card's
            wait(lambda: self.s.rec.state != "recording", timeout=60, what="recording")
        self.assertIn("/solar-card/", self.s.rec.file)
        self.assertIn("nearly full", self.s.rec.note)
        self.s._to_card = False

    def test_a_full_drive_and_a_full_card_refuse(self):
        from unittest import mock
        from acave_api import solar as mod
        old = mod.shutil.disk_usage
        mod.shutil.disk_usage = lambda p: SimpleNamespace(free=int(2.05 * 1024 ** 3))
        self.addCleanup(setattr, mod.shutil, "disk_usage", old)
        with mock.patch.object(self.s, "_card_free", return_value=9 * 1024 ** 3), \
                self.assertRaisesRegex(ConfigError, "Pi's card 9.7 GB"):
            self.s.record("sun", frames=100000, exposure_ms=1.0)   # the card would keep under the 8 GB updates need
        self.assertEqual(self.s.rec.state, "idle")

    def test_recordings_listed_and_deleted_only_inside_the_solar_folder(self):
        day = self.s.dir / "2026-10-28"
        day.mkdir(parents=True, exist_ok=True)
        (day / "sun_a.ser").write_bytes(b"x" * 1000)
        (self.s.dir.parent / "keep.ser").write_bytes(b"y")
        sun = self.s.dir.parent / "Sun" / "2026-11-06"     # the Sun's own folder
        sun.mkdir(parents=True)
        (sun / "sun_b.ser").write_bytes(b"z" * 1000)
        self.assertEqual(sorted(r["name"] for r in self.s.recordings()), ["Other recordings/2026-10-28/sun_a.ser", "Sun/2026-11-06/sun_b.ser"])
        for bad in ("../keep.ser", "2026-10-28/../../keep.ser", "2026-10-28/nothing.ser", "Sun/../keep.ser"):
            with self.assertRaises(ConfigError, msg=bad):
                self.s.delete_recording(bad)
        self.assertEqual([r["name"] for r in self.s.delete_recording("2026-10-28/sun_a.ser")], ["Sun/2026-11-06/sun_b.ser"])  # an older page's name
        self.assertEqual(self.s.delete_recording("Sun/2026-11-06/sun_b.ser"), [])
        self.assertTrue((self.s.dir.parent / "keep.ser").exists())

    def test_a_recording_kept_compressed_is_listed_and_deleted_by_its_name(self):
        """The science copy packs recordings (x.ser -> x.ser.zst); the page still deletes them."""
        import shutil
        if not shutil.which("zstd"):
            self.skipTest("zstd not installed here")
        from acave_api import squeeze
        sun = self.s.dir.parent / "Sun" / "2026-11-07"
        sun.mkdir(parents=True)
        f = sun / "sun_c.ser"
        f.write_bytes(bytes(178) + b"\x01\x02" * 50000)
        squeeze.configure(self.s.dir.parent / ".squeeze-cache", cache_max=10**9, keep_free=0)
        squeeze.fingerprint(f, "capture")
        squeeze.pack(f, "zst", level=3, threads=1, keep_free=0)
        self.assertFalse(f.exists())
        self.assertIn("Sun/2026-11-07/sun_c.ser", [r["name"] for r in self.s.recordings()])
        self.assertEqual(self.s.delete_recording("Sun/2026-11-07/sun_c.ser"), [])
        self.assertFalse(f.with_name("sun_c.ser.zst").exists())
        self.assertEqual(squeeze.read_manifest(sun)["sun_c.ser"]["delete"]["by"], "the page (delete recording)")

    def test_each_body_records_into_its_own_folder(self):
        base = self.s.dir.parent
        self.assertEqual(self.s.folder_for("sun"), base / "Sun")
        self.assertEqual(self.s.folder_for("moon"), base / "Moon")
        self.assertEqual(self.s.folder_for("other"), base / "Other recordings")   # was solar/ before 0.13.225

    def test_lunar_tracking_rate(self):
        self.s.track("lunar")
        self.assertTrue(self.f.hub.values(MOUNT, "TELESCOPE_TRACK_MODE").get("TRACK_LUNAR"))
        with self.assertRaises(ConfigError):
            self.s.track("warp")

    def test_a_plain_go_to_goes_back_to_sidereal_but_the_moon_keeps_lunar(self):
        """After the Moon picture the lunar rate once stayed set and the plan's Go To to Cygnus kept it."""
        self.s.track("lunar")
        self.f.mount._sidereal_rate(MOUNT)
        wait(lambda: self.f.hub.values(MOUNT, "TELESCOPE_TRACK_MODE").get("TRACK_SIDEREAL"), what="sidereal")
        self.s.track("lunar")
        self.f.mount._sidereal_rate("no such mount")          # a driver without rates: no error, the Go To goes on
        self.assertTrue(self.f.hub.values(MOUNT, "TELESCOPE_TRACK_MODE").get("TRACK_LUNAR"))
        import inspect
        from acave_api import flip, solar
        self.assertIn("sidereal=False", inspect.getsource(solar.SolarService.goto))   # the Sun and the Moon keep theirs
        self.assertIn("sidereal=False", inspect.getsource(flip))

    def test_tracking_rate_refused_while_parked(self):
        p = self.f.server.world.devices[MOUNT]["TELESCOPE_PARK"]
        p.values.update({"PARK": True, "UNPARK": False})
        self.f.server._broadcast(_vec("set", MOUNT, "TELESCOPE_PARK", p))
        wait(lambda: self.f.hub.values(MOUNT, "TELESCOPE_PARK").get("PARK"), what="parked")
        with self.assertRaisesRegex(DeviceError, "parked"):
            self.s.track("solar")


class ConfigTests(unittest.TestCase):
    def test_bad_solar_settings(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for extra in ("[solar]\nenabled = true\n", "[solar]\nconfirm_hours = 99\n", "[solar]\ncameras = [1]\n"):
                with self.assertRaises(ConfigError, msg=extra):
                    make_config(Path(tmp), extra)
            cfg = make_config(Path(tmp), '[solar]\nenabled = true\ncameras = ["ZWO CCD ASI432"]\n')
            self.assertTrue(cfg.solar.enabled)



class SerCountTests(unittest.TestCase):
    def test_a_zero_frame_count_is_filled_in(self):
        import struct
        import tempfile
        from pathlib import Path

        from acave_api.solar import fix_ser_count
        p = Path(tempfile.mkdtemp()) / "x.ser"
        hdr = bytearray(178)
        hdr[26:42] = struct.pack("<iiii", 4, 2, 8, 0)
        p.write_bytes(bytes(hdr) + bytes(4 * 2 * 5))
        fix_ser_count(p, 5)
        self.assertEqual(struct.unpack("<i", p.read_bytes()[38:42])[0], 5)
        fix_ser_count(p, 3)                                   # a count already there is left alone
        self.assertEqual(struct.unpack("<i", p.read_bytes()[38:42])[0], 5)



class SpotOnAnUnevenDisk(unittest.TestCase):
    """A day's only spot at 0.81 R on the solar scope's dim side was never found (the disk read
    66 px off centre and 17 % small), so the spot box was skipped all day."""

    def test_spot_near_the_limb_on_the_dim_side_is_found(self):
        import numpy as np
        n = 600
        yy, xx = np.indices((n, n))
        rho = np.hypot(xx - 300, yy - 300) / 250
        ld = 0.5 + 0.5 * np.sqrt(np.clip(1 - rho ** 2, 0, 1))
        band = 1.0 - 0.6 * np.clip((xx - 120) / 300, 0, 1)
        for sx in (97, 502):
            img = np.where(rho < 1, 3000 * ld * band, 20.0)
            img[(xx - sx) ** 2 + (yy - 300) ** 2 < 36] *= 0.45
            x, y, dark = solar.darkest_spot(img)
            self.assertLess(abs(x - sx) + abs(y - 300), 4, (sx, x, y))
            self.assertGreater(dark, 0.3)


class OtherCameraKeepsTheSunAway(unittest.TestCase):
    """A night telescope and camera on the solar rig's mount, for night work."""

    def _service(self, devices, guide=None):
        class Hub:
            def devices(self):
                return set(devices)

            def prop(self, d, name):
                return object() if name == "CCD_EXPOSURE" and devices[d].get("camera") else None

            def values(self, d, name):
                return {"CONNECT": devices[d].get("connected", False)} if name == "CONNECTION" else {}

        class Cfg:
            solar = SolarCfg(enabled=True, telescope="H-alpha 60 mm", focal_mm=500, cameras=["ZWO CCD ASI432"],
                             mount_models=[], frames=50, exposure_ms=2.0)
            data_dir = "/tmp"
        return SolarService(Hub(), Cfg(), mount=None, guide_device=lambda: guide)

    def test_a_connected_night_camera_is_named(self):
        s = self._service({"ZWO CCD ASI432MM": {"camera": True, "connected": True},
                           "ZWO CCD ASI585MC Pro": {"camera": True, "connected": True},
                           "ZWO AM3": {"connected": True}})
        self.assertEqual(s._other_cameras(), ["ZWO CCD ASI585MC Pro"])

    def test_guide_camera_and_unplugged_cameras_do_not_count(self):
        s = self._service({"ZWO CCD ASI432MM": {"camera": True, "connected": True},
                           "ZWO CCD ASI120MM Mini": {"camera": True, "connected": True},
                           "ZWO CCD ASI585MC Pro": {"camera": True, "connected": False}}, guide="ZWO CCD ASI120MM Mini")
        self.assertEqual(s._other_cameras(), [])


if __name__ == "__main__":
    unittest.main()
