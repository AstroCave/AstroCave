import base64
import io
import threading
import time
import unittest
from types import SimpleNamespace

import _path  # noqa: F401
import numpy as np
from acave_api.livevideo import BlobReader, LiveVideo, frame_dims, to_jpeg
from PIL import Image


def blob(data: bytes, fmt: str = ".stream") -> bytes:
    b64 = base64.encodebytes(data)
    return (b'<setBLOBVector device="Cam" name="CCD1" state="Ok"><oneBLOB name="CCD1" size="%d" format="%s" len="%d">'
            % (len(data), fmt.encode(), len(data)) + b64 + b"</oneBLOB></setBLOBVector>")


class PureTests(unittest.TestCase):
    def test_reader_handles_split_messages_and_other_traffic(self):
        r = BlobReader()
        msg = b'<setNumberVector device="Cam" name="FPS"><oneNumber name="EST_FPS">5</oneNumber></setNumberVector>' \
              + blob(b"\x01\x02\x03\x04") + blob(b"\x05" * 8)
        out = []
        for i in range(0, len(msg), 7):   # arrives in small pieces
            out += r.feed(msg[i:i + 7])
        self.assertEqual([d for _, d in out], [b"\x01\x02\x03\x04", b"\x05" * 8])
        self.assertEqual(out[0][0]["format"], ".stream")
        self.assertLessEqual(len(r.buf), len(b"</setBLOBVector>"))   # nothing piles up

    def test_frame_dims_binned_or_not(self):
        self.assertEqual(frame_dims(800 * 600, 1600, 1200, 2), (800, 600, 1))
        self.assertEqual(frame_dims(1600 * 1200, 1600, 1200, 2), (1600, 1200, 1))
        self.assertEqual(frame_dims(40 * 30 * 3, 40, 30, 1), (40, 30, 3))
        self.assertIsNone(frame_dims(12345, 1600, 1200, 1))

    def test_bayer_cells_become_colour_pixels(self):
        a = np.zeros((4, 6), np.uint8)
        a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2] = 200, 100, 100, 50   # RGGB
        im = Image.open(io.BytesIO(to_jpeg(a.tobytes(), 6, 4, 1, cfa="RGGB", quality=100)))
        self.assertEqual(im.size, (3, 2))
        r, g, b = im.convert("RGB").getpixel((1, 1))
        self.assertTrue(abs(r - 200) < 8 and abs(g - 100) < 8 and abs(b - 50) < 8, (r, g, b))
        grey = Image.open(io.BytesIO(to_jpeg(a.tobytes(), 6, 4, 1)))
        self.assertEqual((grey.size, grey.mode), ((6, 4), "L"))


class FakeSock:
    def __init__(self, chunks):
        self.chunks, self.sent, self.closed = list(chunks), b"", False

    def settimeout(self, t):
        pass

    def sendall(self, b):
        self.sent += b

    def close(self):
        self.closed = True

    def recv(self, n):
        if self.chunks:
            return self.chunks.pop(0)
        time.sleep(0.05)
        raise TimeoutError


class FakeClient:
    def __init__(self, props):
        self.props, self.log = props, []

    def get(self, dev, name):
        v = self.props.get(name)
        return SimpleNamespace(values=dict(v)) if v is not None else None

    def set(self, dev, name, values, timeout=0):
        self.log.append((name, dict(values)))
        self.props.setdefault(name, {}).update(values)

    def send(self, dev, name, values):
        self.set(dev, name, values)


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeClient({
            "CCD_VIDEO_STREAM": {"STREAM_ON": False, "STREAM_OFF": True},
            "CCD_VIDEO_FORMAT": {"ASI_IMG_RAW8": False, "ASI_IMG_RAW16": True},
            "CCD_STREAM_ENCODER": {"RAW": True, "MJPEG": False},
            "CCD_STREAM_FRAME": {"X": 0, "Y": 0, "WIDTH": 64, "HEIGHT": 48},
            "CCD_BINNING": {"HOR_BIN": 1, "VER_BIN": 1}, "LIMITS": {"LIMITS_PREVIEW_FPS": 10},
            "STREAMING_EXPOSURE": {"STREAMING_EXPOSURE_VALUE": 0.1}, "CCD_CONTROLS": {"Gain": 0}})
        info = {"CCD_INFO": {"CCD_MAX_X": 64, "CCD_MAX_Y": 48}, "CCD_CFA": {"CFA_TYPE": "RGGB"}}
        self.hub = SimpleNamespace(call=lambda fn, timeout=None: fn(self.client),
                                   prop=lambda d, n: self.client.get(d, n), values=lambda d, n: info.get(n, {}))
        self.cam = SimpleNamespace(device=lambda: "Cam", blocked_by=None, stop_live=lambda wait=False: None,
                                   _busy=threading.Lock())
        self.cfg = SimpleNamespace(devices=SimpleNamespace(indi=SimpleNamespace(host="h", port=1, timeout=1.0)))

    def test_streams_frames_then_puts_the_camera_back(self):
        frame = bytes(range(64)) * 48     # 64x48 RAW8 frame (whole field asked for: 64x48 at bin 2 -> 32x24)
        sock = FakeSock([blob(frame[:32 * 24])[:50], blob(frame[:32 * 24])[50:], blob(frame[:32 * 24])])
        v = LiveVideo(self.hub, self.cfg, self.cam, connect=lambda addr, t: sock)
        v.start(1.5, gain=120, field="whole")
        seq, jpeg = v.wait_frame(0, 5)
        self.assertEqual(jpeg[:2], b"\xff\xd8")
        self.assertTrue(self.cam._busy.locked())               # held like an exposure
        self.assertIn(b'enableBLOB device="Cam">Only', sock.sent)
        self.assertEqual(self.client.props["CCD_VIDEO_FORMAT"]["ASI_IMG_RAW8"], True)
        self.assertEqual(self.client.props["CCD_CONTROLS"]["Gain"], 120)
        self.assertAlmostEqual(self.client.props["STREAMING_EXPOSURE"]["STREAMING_EXPOSURE_VALUE"], 0.0015)
        v.stop(wait=True)
        self.assertFalse(v.state["on"])
        self.assertFalse(self.cam._busy.locked())
        self.assertEqual(v.state["size"], "32x24")
        p = self.client.props
        self.assertTrue(p["CCD_VIDEO_STREAM"]["STREAM_OFF"])
        self.assertTrue(p["CCD_VIDEO_FORMAT"]["ASI_IMG_RAW16"])   # put back
        self.assertEqual(p["CCD_BINNING"]["HOR_BIN"], 1)
        self.assertAlmostEqual(p["STREAMING_EXPOSURE"]["STREAMING_EXPOSURE_VALUE"], 0.1)

    def test_prominences_lift_the_faint_limb_on_screen_only_and_streams_carry_the_mode(self):
        """Prominences in the live view."""
        from acave_api.livevideo import PROM_LUT
        a = np.array([[0, 20, 60, 255]], dtype=np.uint8)
        self.assertEqual(PROM_LUT[0], 0)
        self.assertEqual(PROM_LUT[255], 255)
        self.assertGreater(int(PROM_LUT[20]), 60)                      # a faint prominence (8 %) shown ~3x brighter
        self.assertTrue(np.all(np.diff(PROM_LUT.astype(int)) >= 0))   # never reorders brightness
        plain = np.asarray(Image.open(io.BytesIO(to_jpeg(np.repeat(a, 8, 0).repeat(8, 1).tobytes(), 32, 8, 1, quality=100))))
        lifted = np.asarray(Image.open(io.BytesIO(to_jpeg(np.repeat(a, 8, 0).repeat(8, 1).tobytes(), 32, 8, 1,
                                                          quality=100, lut=PROM_LUT))))
        self.assertGreater(int(lifted[4, 12]), int(plain[4, 12]) + 30)
        v = LiveVideo(self.hub, self.cfg, self.cam, connect=lambda addr, t: FakeSock([]))
        from acave_devices.errors import ConfigError
        with self.assertRaises(ConfigError):
            v.start(6.4, gain=0, field="whole", display="glow")

    def test_whole_field_on_a_sensor_whose_width_the_driver_refuses(self):
        """The ASI2600MC (6248 px) refuses the whole field at 2x2, so no frame would come through."""
        from acave_devices.errors import DeviceError
        self.hub.values = lambda d, n: {"CCD_INFO": {"CCD_MAX_X": 70, "CCD_MAX_Y": 48},
                                        "CCD_CFA": {"CFA_TYPE": "RGGB"}}.get(n, self.client.props.get(n, {}))
        plain_set = self.client.set

        def picky(dev, name, values, timeout=0):   # counts binned pixels: at most 35 wide
            if name == "CCD_STREAM_FRAME" and values.get("WIDTH", 0) > 35:
                raise DeviceError("CCD_STREAM_FRAME reported Alert")
            plain_set(dev, name, values, timeout)
        self.client.set = picky
        frame = bytes(32 * 24)
        sock = FakeSock([blob(frame), blob(frame), blob(frame)])
        v = LiveVideo(self.hub, self.cfg, self.cam, connect=lambda addr, t: sock)
        v.start(1.0, field="whole")
        seq, jpeg = v.wait_frame(0, 5)
        self.assertEqual(jpeg[:2], b"\xff\xd8")
        self.assertEqual(v.state["size"], "32x24")
        self.assertIn(("CCD_STREAM_FRAME", {"X": 0, "Y": 0, "WIDTH": 32, "HEIGHT": 24}), self.client.log)
        v.stop(wait=True)

    def test_fast_readout_while_streaming_and_a_histogram_when_asked(self):
        """The faster readout takes the ASI2600MC from 3.5 to 6 fps; stills keep the normal one."""
        self.client.props["CCD_CONTROLS"] = {"Gain": 0, "HighSpeedMode": 0}
        props = self.client.props

        class Sock(FakeSock):   # a frame every 10 ms
            def recv(self, n):
                time.sleep(0.01)
                a = np.zeros((24, 32), np.uint8)
                a[0::2, 0::2] = 200   # red cells bright (RGGB)
                return blob(a.tobytes())
        v = LiveVideo(self.hub, self.cfg, self.cam, connect=lambda addr, t: Sock([]))
        v.start(1.0, field="whole")
        v.wait_frame(0, 5)
        self.assertEqual(props["CCD_CONTROLS"]["HighSpeedMode"], 1)
        self.assertIsNone(v.hist)                              # nobody asked: no histogram work
        v.want_histogram()
        end = time.time() + 5
        while v.hist is None and time.time() < end:
            time.sleep(0.02)
        h = v.want_histogram()
        self.assertEqual(sorted(k for k in ("r", "g", "b", "l") if k in h), ["b", "g", "r"])
        self.assertEqual(int(np.argmax(h["r"])), 200 * h["bins"] // 256)
        self.assertEqual(int(np.argmax(h["g"])), 0)
        v.stop(wait=True)
        self.assertEqual(props["CCD_CONTROLS"]["HighSpeedMode"], 0)   # put back for still frames
        self.assertIsNone(v.want_histogram())                  # stopped: nothing to show

    def test_auto_exposure_brings_a_saturated_sun_to_mid_grey(self):
        """A solar video can start at 2 s. Auto exposure finds the disk's level and settles."""
        from acave_api import livevideo as lv
        old = lv.AUTO_EVERY_S
        lv.AUTO_EVERY_S = 0.0
        self.addCleanup(setattr, lv, "AUTO_EVERY_S", old)
        props = self.client.props

        class SunSock(FakeSock):   # each frame: a disk whose brightness follows the exposure (full at 0.5 ms)
            def recv(self, n):
                time.sleep(0.01)
                ms = props["STREAMING_EXPOSURE"]["STREAMING_EXPOSURE_VALUE"] * 1000
                a = np.full((24, 32), 5, np.uint8)
                a[6:18, 10:22] = min(255, round(255 * ms / 0.5))
                return blob(a.tobytes())
        v = LiveVideo(self.hub, self.cfg, self.cam, connect=lambda addr, t: SunSock([]))
        v.start(2000, gain=0, field="whole", auto=True)
        deadline = time.time() + 10
        while time.time() < deadline and not v.state["settled"]:
            time.sleep(0.05)
        v.stop(wait=True)
        self.assertTrue(v.state["settled"], v.state)
        self.assertEqual(v.good[1:], ("whole", 0))   # remembered with its field and gain: a recording starts from it
        self.assertGreaterEqual(v.state["level"], lv.AUTO_BAND[0])
        self.assertLessEqual(v.state["level"], lv.AUTO_BAND[1])
        self.assertLess(v.state["exposure_ms"], 0.5)                   # from 2000 ms down to a fraction of a ms
        restarts = [i for i, (n, val) in enumerate(self.client.log) if n == "CCD_VIDEO_STREAM" and val.get("STREAM_OFF")]
        self.assertTrue(restarts)                                        # the driver takes a new exposure at a restart
        i = restarts[0]
        self.assertEqual([n for n, _ in self.client.log[i:i + 3]], ["CCD_VIDEO_STREAM", "STREAMING_EXPOSURE",
                                                                     "CCD_VIDEO_STREAM"])

    def test_next_exposure_steps(self):
        from acave_api.livevideo import AUTO_TARGET, next_exposure, peak_level
        self.assertAlmostEqual(next_exposure(100.0, 1.0), 25.0)         # saturated: a quarter
        self.assertAlmostEqual(next_exposure(1.0, 0.3), 1.0 * AUTO_TARGET / 0.3)
        self.assertAlmostEqual(next_exposure(1.0, 0.0), 8.0)            # nothing seen: at most 8x
        self.assertEqual(next_exposure(0.04, 1.0), 0.03)                 # the shortest
        hot = np.zeros(10000, np.uint8)
        hot[:10] = 255                                                   # a few hot pixels do not count
        self.assertLess(peak_level(hot.tobytes()), 0.1)

    def test_stops_when_nobody_watches(self):
        sock = FakeSock([])
        now = [0.0]
        v = LiveVideo(self.hub, self.cfg, self.cam, connect=lambda addr, t: sock, clock=lambda: now[0], idle_s=5)
        v.start(2.0)
        now[0] = 6.0
        v._thread.join(5)
        self.assertFalse(v.state["on"])
        self.assertFalse(self.cam._busy.locked())

    def test_refuses_bad_values_and_a_busy_camera(self):
        v = LiveVideo(self.hub, self.cfg, self.cam, connect=lambda addr, t: FakeSock([]))
        with self.assertRaises(Exception):
            v.start(0.0)
        with self.assertRaises(Exception):
            v.start(2.0, field="tiny")
        self.cam._busy.acquire()
        with self.assertRaisesRegex(Exception, "busy"):
            v.start(2.0)
        self.cam._busy.release()


if __name__ == "__main__":
    unittest.main()
