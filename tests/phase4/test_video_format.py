"""The prominence recording can ask for RAW16 while the spot box's recording was still
closing; the driver refuses ("Cannot change format while streaming/recording"), which once failed the step."""
from __future__ import annotations

import unittest

import _path  # noqa: F401

from acave_api.camera import set_video_format
from acave_devices.errors import DeviceError


class Prop:
    def __init__(self, values, state="Idle"):
        self.values, self.state = values, state


class Client:
    """A ZWO camera whose recording closes after ``closing`` pumps; it refuses a format change until then."""

    def __init__(self, streaming_pumps=0, refusing_pumps=0):
        self.streaming, self.refusing, self.pumps, self.sets = streaming_pumps, refusing_pumps, 0, []
        self.fmt = {"ASI_IMG_RAW8": True, "ASI_IMG_RAW16": False}

    def get(self, dev, name):
        if name == "CCD_VIDEO_STREAM":
            return Prop({"STREAM_ON": self.pumps < self.streaming, "STREAM_OFF": self.pumps >= self.streaming})
        if name == "RECORD_STREAM":
            return Prop({}, "Busy" if self.pumps < self.streaming else "Idle")
        return Prop(self.fmt) if name == "CCD_VIDEO_FORMAT" else None

    def set(self, dev, name, values, timeout=15.0):
        self.sets.append(dict(values))
        if self.pumps < self.refusing:
            raise DeviceError(f"{dev}.{name} reported Alert")
        self.fmt = {k: k in values for k in self.fmt}

    def pump(self, seconds=0.2):
        self.pumps += 1


class Format(unittest.TestCase):
    def test_waits_for_the_recording_to_close_before_asking(self):
        c = Client(streaming_pumps=3)
        set_video_format(c, "cam", "ASI_IMG_RAW16", 5.0)
        self.assertEqual(c.sets, [{"ASI_IMG_RAW16": True}])     # asked once, after the stream ended
        self.assertTrue(c.fmt["ASI_IMG_RAW16"])

    def test_a_refusal_while_the_driver_still_closes_the_record_is_tried_again(self):
        c = Client(refusing_pumps=2)                               # the stream flag is already off: the race
        set_video_format(c, "cam", "ASI_IMG_RAW16", 5.0)
        self.assertEqual(len(c.sets), 3)
        self.assertTrue(c.fmt["ASI_IMG_RAW16"])

    def test_a_camera_that_never_lets_go_gives_a_clear_error(self):
        c = Client(refusing_pumps=10 ** 6)
        with self.assertRaises(DeviceError) as cm:
            set_video_format(c, "cam", "ASI_IMG_RAW16", 5.0, settle_s=0.2)
        self.assertIn("did not change to ASI_IMG_RAW16", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
