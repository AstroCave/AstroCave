"""Installing a release by itself : only when switched on and the rig is still."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.updates import UpdateService


class Auto(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.why = ""
        self.u = UpdateService(Path(self.d.name), "0.13.400", ready=lambda: self.why)
        self.u.latest = {"version": "0.13.401", "_manifest": "{}", "_sig": "", "url": "http://x/latest.json"}
        self.installed = []
        self.u.install = lambda v: self.installed.append(v) or {}

    def test_off_by_default(self):
        self.assertFalse(self.u.settings["auto_install"])

    def test_waits_while_busy_and_says_why(self):
        self.why = "an Autorun is running"
        self.assertIn("an Autorun is running", self.u.auto_step())
        self.assertEqual(self.installed, [])
        self.why = ""
        self.u.auto_ready = lambda: "a Sun watch is running"
        self.assertIn("Sun watch", self.u.auto_step())
        self.assertEqual(self.installed, [])

    def test_installs_when_still(self):
        self.assertIn("installing by itself", self.u.auto_step())
        self.assertEqual(self.installed, ["0.13.401"])

    def test_nothing_newer_nothing_done(self):
        self.u.latest = {"version": "0.13.400"}
        self.assertEqual(self.u.auto_step(), "")
        self.assertEqual(self.installed, [])

    def test_setting_checked(self):
        self.u.update_settings({"auto_install": True})
        self.assertTrue(self.u.settings["auto_install"])
        from acave_devices.errors import ConfigError
        with self.assertRaises(ConfigError):
            self.u.update_settings({"auto_install": "yes"})


if __name__ == "__main__":
    unittest.main()


class Wake(unittest.TestCase):
    def test_turning_auto_on_wakes_the_loop_at_once(self):
        """Auto install turned on mid-wait must not sit out the old 12 h wait (a release was never installed)."""
        import threading
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        u = UpdateService(Path(d.name), "0.13.400")
        u.settings["url"] = "http://x/latest.json"
        steps = threading.Event()
        u.check = lambda: steps.set() or {}
        u.auto_step = lambda: ""
        u._wake.wait = lambda t, real=u._wake.wait: real(min(t, 0.05) if t <= 60 else t)
        u.start()
        self.addCleanup(u.close)
        self.assertTrue(steps.wait(2.0))      # the first look
        steps.clear()
        u.update_settings({"auto_install": True, "url": "http://x/latest.json"})
        self.assertTrue(steps.wait(2.0), "a settings change must end the wait")
