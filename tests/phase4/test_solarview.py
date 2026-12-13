"""The Sun / Moon view: it shows what the solar camera sees and what is being done, and only reads.

Clicking the view must not interrupt anything: reading it must never start, stop or change the camera, the live
video or a recording."""

from __future__ import annotations

import io
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401
import numpy as np
from acave_api.camera import Capture, CameraService, _utc
from acave_api.solar import Recording
from acave_api.solarview import SER_HEADER, SolarView, ser_complete_frames, ser_header, ser_last_frame
from fake_rig import FakeRigServer
from helpers import MountFixture, wait
from PIL import Image

try:
    from fastapi.testclient import TestClient
except ImportError:  # FastAPI comes from Debian packages on the Pi; off-device it is optional
    TestClient = None


def ser_bytes(frames: list[np.ndarray], color: int = 0, count: int = 0, depth: int | None = None) -> bytes:
    """A SER file as the INDI recorder writes it: the 178-byte header, then the frames (16 bit little-endian)."""
    a = frames[0]
    depth = depth or (16 if a.dtype == np.uint16 else 8)
    h, w = a.shape[:2]
    head = b"LUCAM-RECORDER" + struct.pack("<7i", 0, color, 0, w, h, depth, count) + b"\0" * 120 + b"\0" * 16
    assert len(head) == SER_HEADER
    return head + b"".join(f.astype("<u2" if depth > 8 else np.uint8).tobytes() for f in frames)


class SerReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def frames(self, n: int, dtype, h: int = 40, w: int = 60, scale: int = 1) -> list[np.ndarray]:
        return [np.full((h, w), (i + 1) * scale, dtype) for i in range(n)]

    def test_8_bit_the_newest_whole_frame_a_partial_one_ignored(self):
        p = self.dir / "sun.ser"
        fr = self.frames(3, np.uint8, scale=10)
        p.write_bytes(ser_bytes(fr) + b"\x07" * (40 * 60 // 2))   # half of a 4th frame, still being written
        self.assertEqual(ser_complete_frames(p), 3)
        img, info = ser_last_frame(p)
        self.assertEqual(info["frame"], 3)
        self.assertTrue(np.all(img == 30), img[:2, :4])
        self.assertEqual(img.shape, (40, 60))

    def test_16_bit_little_endian(self):
        p = self.dir / "moon.ser"
        fr = self.frames(2, np.uint16, scale=1000)   # 1000, 2000: over 255, both bytes count
        p.write_bytes(ser_bytes(fr) + b"\x01\x02\x03")
        self.assertEqual(ser_header(p)["frame_bytes"], 40 * 60 * 2)
        img, info = ser_last_frame(p)
        self.assertEqual((info["frame"], info["depth"]), (2, 16))
        self.assertTrue(np.all(img == 2000))

    def test_a_finished_file_counts_its_frames_not_its_time_stamps(self):
        """A finished SER has time stamps after its frames: a spot box's small frames are no bigger than them."""
        p = self.dir / "spot.ser"
        fr = self.frames(4, np.uint8, h=4, w=4, scale=5)   # 16-byte frames
        p.write_bytes(ser_bytes(fr, count=4) + b"\xff" * 8 * 4)   # 32 bytes of time stamps: "two more frames"
        self.assertEqual(ser_complete_frames(p), 4)
        self.assertTrue(np.all(ser_last_frame(p)[0] == 20))

    def test_nothing_yet(self):
        p = self.dir / "new.ser"
        p.write_bytes(ser_bytes(self.frames(1, np.uint8))[:SER_HEADER + 10])
        self.assertIsNone(ser_last_frame(p))
        (self.dir / "short.ser").write_bytes(b"LUCAM")
        self.assertIsNone(ser_last_frame(self.dir / "short.ser"))

    def test_bayer_cells_summed_and_shrunk(self):
        p = self.dir / "colour.ser"
        a = np.zeros((2000, 3000), np.uint8)
        a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2] = 40, 30, 20, 10   # RGGB
        p.write_bytes(ser_bytes([a], color=8))
        img, _ = ser_last_frame(p, width=800)
        self.assertLessEqual(img.shape[1], 800)
        self.assertTrue(np.all(img == 100))   # no colour pattern left


class FakeVideo:
    def __init__(self, on: bool = False):
        self.state = {"on": on, "field": "whole", "exposure_ms": 0.4, "fps": 2.0, "session": 3}
        self.calls: list[str] = []

    def __getattr__(self, name):   # any control method: noted (none may be called)
        if name in ("start", "stop", "watching", "wait_frame", "want_histogram"):
            return lambda *a, **k: self.calls.append(name)
        raise AttributeError(name)


class FakeCam:
    def __init__(self, folder: Path):
        self.folder, self.last = folder, {}
        self.calls: list[str] = []

    def lane_file(self, lane: str) -> Path:
        return self.folder / f"main_camera-{lane}.jpg"

    def __getattr__(self, name):
        if name in ("expose", "abort", "frame", "exclusive", "configure", "stop_live", "keep_live", "start_live"):
            return lambda *a, **k: self.calls.append(name)
        raise AttributeError(name)


class FakeSolar:
    def __init__(self):
        self.rec = Recording()
        self.file: Path | None = None
        self.calls: list[str] = []

    def growing_file(self):
        return self.file if self.rec.state == "recording" else None

    def __getattr__(self, name):
        if name in ("record", "goto", "track", "confirm", "end", "connect_camera", "status"):
            return lambda *a, **k: self.calls.append(name)
        raise AttributeError(name)


class SolarViewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.video, self.cam, self.solar = FakeVideo(), FakeCam(self.dir), FakeSolar()
        self.centre = SimpleNamespace(run=SimpleNamespace(state="idle", step=""))
        self.focus = SimpleNamespace(run=SimpleNamespace(state="idle", step=""))
        self.watch = SimpleNamespace(state="off", step="")
        self.moon = SimpleNamespace(job=SimpleNamespace(state="idle", step="", taken=0, frames=0))
        self.t = 1_000_000.0
        self.view = SolarView(self.solar, self.cam, self.video, self.centre, self.focus, self.watch, self.moon,
                              clock=lambda: self.t)

    def tearDown(self):
        self.tmp.cleanup()

    def still(self, purpose: str = "centring: round 2") -> None:
        Image.new("L", (80, 60), 128).save(self.cam.lane_file("solar"), "JPEG")
        self.cam.last["solar"] = {"id": "abc", "index": 1, "purpose": purpose, "seconds": 0.004,
                                  "finished_utc": "1970-01-12T13:46:40Z"}

    def recording(self, n: int = 3) -> Path:
        p = self.dir / "sun_2026-11-21@17-00-00.ser"
        p.write_bytes(ser_bytes([np.full((30, 40), 50 * (i + 1), np.uint8) for i in range(n)]))
        self.solar.rec = Recording("recording", "sun", 300, 1.6, frame="40x30")
        self.solar.rec.fps = 47.0
        self.solar.file = p
        return p

    def no_control_calls(self) -> None:
        self.assertEqual((self.video.calls, self.cam.calls, self.solar.calls), ([], [], []))

    def test_nothing(self):
        st = self.view.status()
        self.assertEqual(st["source"], "none")
        self.assertIsNone(self.view.picture())
        self.assertIn("Nothing running", st["now"])

    def test_a_still_with_what_it_was_for(self):
        self.still()
        self.centre.run.state, self.centre.run.step = "running", "round 2: moving 1.2 s west"
        st = self.view.status()
        self.assertEqual(st["source"], "still")
        self.assertEqual(st["frame"]["purpose"], "centring: round 2")
        self.assertEqual(st["frame"]["exposure_s"], 0.004)
        self.assertEqual(st["frame"]["age_s"], 0.0)
        self.assertIn("Centring: round 2: moving 1.2 s west", st["now"])
        data, info = self.view.picture()
        self.assertEqual(info["source"], "still")
        self.assertEqual(Image.open(io.BytesIO(data)).size, (80, 60))
        self.no_control_calls()

    def test_a_recording_shows_its_newest_frame_and_progress(self):
        self.still()
        p = self.recording(3)
        self.watch.state, self.watch.step = "session", "recording the disk (300 frames)"
        st = self.view.status()
        self.assertEqual(st["source"], "recording")
        self.assertIn("Recording disk: 3 of 300 frames, 47 fps", st["now"])
        self.assertIn("Sun watch (session): recording the disk", st["now"])
        data, info = self.view.picture()
        self.assertEqual((info["source"], info["frame"]), ("recording", 3))
        self.assertEqual(Image.open(io.BytesIO(data)).size, (40, 30))
        # read again within a second: the same picture, the file not read again
        with open(p, "ab") as f:
            f.write(np.full((30, 40), 250, np.uint8).tobytes())
        self.assertEqual(self.view.picture()[1]["frame"], 3)
        self.t += 1.5
        self.assertEqual(self.view.picture()[1]["frame"], 4)
        self.no_control_calls()

    def test_a_spot_box_and_prominences_are_named(self):
        self.recording(1)
        self.solar.rec.box = True
        self.assertIn("Recording spot box: 1 of 300", self.view.status()["now"])
        self.solar.rec.box, self.solar.rec.kind = False, "prom"
        self.assertIn("Recording prominences", self.view.status()["now"])

    def test_a_recording_without_a_frame_yet_shows_the_last_still(self):
        self.still()
        p = self.recording(1)
        p.write_bytes(p.read_bytes()[:SER_HEADER + 5])
        st = self.view.status()
        self.assertEqual(st["source"], "still")
        self.assertIn("Recording disk: 0 of 300", st["now"])
        self.assertEqual(self.view.picture()[1]["source"], "still")

    def test_live_video_comes_first_and_is_not_copied(self):
        self.still()
        self.recording(2)   # (live video stops for a recording; both on is only a moment)
        self.video.state["on"] = True
        st = self.view.status()
        self.assertEqual(st["source"], "video")
        self.assertEqual(st["frame"]["key"], "video:3")
        self.assertIn("Live video: whole field, 0.4 ms, 2 fps", st["now"])
        self.no_control_calls()   # not even "watching": the view never keeps a video running

    def test_reading_never_controls_anything(self):
        self.still()
        self.recording(2)
        for on in (False, True):
            self.video.state["on"] = on
            for _ in range(5):
                self.view.status()
                self.view.picture()
                self.t += 0.4
        self.no_control_calls()
        self.assertEqual(self.solar.rec.state, "recording")


class SolarLaneTests(unittest.TestCase):
    """The Sun / Moon stills are kept in their own lane, apart from Preview's and Autorun's."""

    def setUp(self):
        self.f = MountFixture(server_cls=FakeRigServer)
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.f.cfg.camera.min_free_mb = 0
        self.cam = CameraService(self.f.hub, self.f.cfg)
        wait(lambda: self.f.hub.values(self.cam.find(), "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="upload local")

    def tearDown(self):
        self.f.close()

    def working_still(self, purpose: str) -> None:   # as centring takes one (suncentre._shot)
        with self.cam.exclusive(timeout=10.0) as dev:
            self.cam.configure(dev, "light", 0, None, 2)
            cap = Capture("sunabcd1234", "exposing", "light", 0.05, "none", "", _utc())
            cap.purpose = purpose
            self.cam.frame(dev, cap, 1, keep=True)
        Path(cap.path).unlink(missing_ok=True)

    def test_a_centring_still_leaves_preview_and_autorun_alone(self):
        run = self.cam.expose(0.2, save="autorun", target="M 31", wait=True)
        self.assertEqual(run.state, "done", run.error)
        look = self.cam.expose(0.3, wait=True)
        self.assertEqual(look.state, "done", look.error)
        auto, prev = self.cam.lane_file("autorun").read_bytes(), self.cam.lane_file("preview").read_bytes()
        last = dict(self.cam.last)
        self.working_still("centring: round 2")
        self.assertEqual(self.cam.lane_file("autorun").read_bytes(), auto)
        self.assertEqual(self.cam.lane_file("preview").read_bytes(), prev)
        self.assertEqual((self.cam.last["preview"], self.cam.last["autorun"]), (last["preview"], last["autorun"]))
        sol = self.cam.status()["last"]["solar"]
        self.assertEqual((sol["purpose"], sol["seconds"]), ("centring: round 2", 0.05))
        self.assertTrue(sol["finished_utc"].endswith("Z"))
        with Image.open(self.cam.lane_file("solar")) as im:
            self.assertLessEqual(im.width, 800)

    def test_a_preview_in_solar_mode_is_kept_in_both(self):
        self.cam.solar_also = lambda dev, cap: "Preview (solar mode)"
        look = self.cam.expose(0.1, wait=True)
        self.assertEqual(look.state, "done", look.error)
        self.assertTrue(self.cam.lane_file("preview").exists())
        self.assertEqual(self.cam.last["solar"]["purpose"], "Preview (solar mode)")
        self.cam.solar_also = lambda dev, cap: ""
        before = self.cam.last["solar"]
        self.cam.expose(0.2, wait=True)
        self.assertEqual(self.cam.last["solar"], before)   # not Sun work: the view's still stays


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class SolarViewAppTests(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_the_endpoints(self):
        st = self.client.get("/api/solar/view")
        self.assertEqual(st.status_code, 200, st.text)
        self.assertEqual(st.json()["source"], "none")
        self.assertEqual(self.client.get("/api/solar/view.jpg").status_code, 404)
        self.assertEqual(self.client.get("/api/camera/video.mjpg?passive=1").status_code, 404)   # video off


if __name__ == "__main__":
    unittest.main()
