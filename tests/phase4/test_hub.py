"""The INDI hub: one worker thread runs every call; a call that waits too long says what held it up."""

from __future__ import annotations

import time
import unittest

import _path  # noqa: F401
from acave_devices.errors import DeviceTimeout
from helpers import MountFixture


class HubTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture()
        self.hub = self.f.hub

    def tearDown(self):
        self.f.close()

    def test_a_call_stuck_in_line_names_the_one_in_front(self):
        """A centring test once failed with only "no answer through indiserver within 18 s"."""
        import threading

        def slow_setup(c):
            time.sleep(1.5)
        t = threading.Thread(target=lambda: self.hub.call(slow_setup, timeout=10), daemon=True)
        t.start()
        time.sleep(0.3)
        with self.assertRaises(DeviceTimeout) as cm:
            self.hub.call(lambda c: None, timeout=0.5)
        msg = str(cm.exception)
        self.assertIn("waited in line behind", msg)
        self.assertIn("slow_setup", msg)
        t.join(5)

    def test_a_call_that_itself_runs_long_is_named(self):
        def long_one(c):
            time.sleep(1.0)
        with self.assertRaises(DeviceTimeout) as cm:
            self.hub.call(long_one, timeout=0.3)
        self.assertIn("long_one (running", str(cm.exception))
        self.assertNotIn("in line", str(cm.exception))
        time.sleep(1.0)                                  # let it finish: the next call goes through
        self.assertEqual(self.hub.call(lambda c: 42), 42)
        self.assertIsNone(self.hub._running)             # noqa: SLF001


class CameraBudgetTests(unittest.TestCase):
    def test_the_frame_calls_allow_for_every_step(self):
        """The camera's setup sends up to five settings, each waiting up to the INDI timeout: the call as a whole
        gets that much (it had the one-setting 3 + 15 s, and a slow moment ran past it)."""
        from pathlib import Path
        src = (Path(__file__).resolve().parents[2] / "phase4/acave_api/camera.py").read_text()
        self.assertIn("self.hub.call(setup, timeout=5 * to + 5)", src)
        self.assertIn("self.hub.call(start, timeout=3 * to + 5)", src)


if __name__ == "__main__":
    unittest.main()
