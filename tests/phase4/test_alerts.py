"""A lost-position alarm could sit on the page for hours, and a reconnect counter could use up the day's phone
alerts in two and a half hours. Mount alarms reach the phone, counted repeats are one alert with growing gaps,
and a rig that stops answering is said through another rig (tools/rig_watch.py)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import notify


class Repeats(unittest.TestCase):
    def setUp(self):
        self.now = [1_800_000_000.0]
        self.n = notify.Notifier(Path(tempfile.mkdtemp()), send=lambda *a: None, clock=lambda: self.now[0])
        self.n.settings.enabled = True

    def test_a_counter_in_the_text_does_not_make_a_new_alert(self):
        sent = 0
        for i in range(1, 31):          # every 5 minutes for two and a half hours
            sent += self.n.send("Warning", f"reconnecting the power box (attempt {i})", "warn")
            self.now[0] += 300
        self.assertEqual(sent, 3)       # at once, after 30 min, then an hour later

    def test_gaps_grow_to_six_hours_and_a_day_of_one_problem_is_a_handful(self):
        sent = 0
        for _ in range(288):            # every 5 minutes for a day
            sent += self.n.send("Problem", "power box reconnect failed: unplugged? (next try in 300 s)", "bad")
            self.now[0] += 300
        self.assertLessEqual(sent, 8)
        self.assertGreaterEqual(sent, 6)

    def test_a_failure_still_gets_through_when_notes_used_up_the_day(self):
        for i in range(notify.DAY_MAX):
            self.assertTrue(self.n.send("Warning", f"note number {'x' * i}", "warn"))
        self.assertFalse(self.n.send("Warning", "one more note", "warn"))
        self.assertTrue(self.n.send("Problem", "STOPPED: the mount reports a stalled motor", "bad"))


class MountAlarmHook(unittest.TestCase):
    def test_a_mount_alarm_calls_its_hook(self):
        import datetime as dt
        from acave_api.mount import MountService
        m = MountService.__new__(MountService)
        m.alarms, m.clock, got = [], lambda: dt.datetime(2026, 11, 23, 1, 40, 48), []
        m.on_alarm = got.append
        m._alarm("STOPPED: the mount came back 48 deg from where it last pointed")  # noqa: SLF001
        self.assertEqual(got, ["STOPPED: the mount came back 48 deg from where it last pointed"])
        m.on_alarm = lambda t: 1 / 0      # a hook that fails never stops the mount
        m._alarm("park failed")  # noqa: SLF001
        self.assertEqual(len(m.alarms), 2)


def _watch():
    spec = importlib.util.spec_from_file_location("rig_watch", Path.home() / "ACave-dev" / "tools" / "rig_watch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless((Path.home() / "ACave-dev" / "tools" / "rig_watch.py").exists(), "the processing computer's tool is not here")
class RigWatch(unittest.TestCase):
    def setUp(self):
        self.rw = _watch()
        self.now, self.up, self.relayed, self.shown = [1000.0], {"a", "b"}, [], []
        self.w = self.rw.Watch(clock=lambda: self.now[0], answers=lambda urls: urls[0] if urls[0] in self.up else None,
                               relay=lambda u, t, lvl="bad": self.relayed.append((u, t, lvl)) or True,
                               screen=self.shown.append, say=lambda s: None)
        self.R = {"pier1": ["a"], "pier2": ["b"]}

    def minutes(self, n):
        for _ in range(n):
            self.now[0] += 60
            self.w.look(self.R)

    def test_a_silent_rig_is_said_through_one_that_answers_after_five_minutes_and_its_return_too(self):
        self.w.look(self.R)
        self.up.discard("b")
        self.minutes(4)
        self.assertEqual(self.relayed, [])
        self.minutes(2)
        self.assertEqual(len(self.relayed), 1)
        self.assertEqual(self.relayed[0][0], "a")
        self.assertIn("pier2 is not answering", self.relayed[0][1])
        self.minutes(60)
        self.assertEqual(len(self.relayed), 1)          # not again within six hours
        self.up.add("b")
        self.minutes(1)
        self.assertIn("answering again", self.relayed[-1][1])

    def test_no_rig_answering_is_said_on_the_screen_only(self):
        self.w.look(self.R)
        self.up.clear()
        self.minutes(7)
        self.assertEqual(self.relayed, [])
        self.assertTrue(any("No rig answers" in s for s in self.shown))

    def test_a_sleeping_mac_does_not_count_as_silence(self):
        self.w.look(self.R)
        self.up.discard("b")
        self.minutes(3)
        self.now[0] += 3600                 # the processing computer slept
        self.w.look(self.R)
        self.minutes(3)
        self.assertEqual(self.relayed, [])


if __name__ == "__main__":
    unittest.main()
