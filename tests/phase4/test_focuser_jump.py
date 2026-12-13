"""An SV241 USB cycle can reset the EAF's count by thousands of steps unnoticed. The focuser now
keeps its last count; a reconnect at another count is flagged, alarmed, and autofocus runs before the next frames."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401

from acave_api.accessories import JUMP_STEPS, FocuserService
from acave_api.autofocus import AutofocusService


class Prop:
    def __init__(self, values, state="Idle"):
        self.values, self.state = values, state


class Client:
    def __init__(self, pos, connected=True):
        self.pos, self.connected, self.state = pos, connected, "Idle"

    def devices(self):
        return ["ZWO EAF"]

    def get(self, dev, name):
        if name == "CONNECTION":
            return Prop({"CONNECT": self.connected})
        if name == "ABS_FOCUS_POSITION":
            return Prop({"FOCUS_ABSOLUTE_POSITION": float(self.pos)}, self.state)
        return None


class Hub:
    def __init__(self):
        self.watchers = []

    def watch(self, fn):
        self.watchers.append(fn)


def make(state: Path) -> FocuserService:
    cfg = SimpleNamespace(state_dir=state,
                          devices=SimpleNamespace(device=lambda role: SimpleNamespace(prefixes=["ZWO EAF"])))
    return FocuserService(Hub(), cfg)


class Jump(unittest.TestCase):
    def setUp(self):
        self.state = Path(tempfile.mkdtemp())

    def test_a_reconnect_at_another_count_is_flagged_alarmed_and_kept_across_restarts(self):
        f = make(self.state)
        c = Client(31464)
        f._watch(c)
        self.assertIsNone(f.position_jump)
        c.connected = False
        f._watch(c)                     # the USB link drops ...
        c.connected, c.pos = True, 28864
        sent = []
        f.on_alarm = sent.append
        f._watch(c)                     # ... and comes back 2600 steps lower, not having moved
        self.assertEqual(f.position_jump["steps"], -2600)
        self.assertEqual(len(sent), 1)
        self.assertIn("2600 steps", sent[0])
        f._watch(c)                     # once per reconnect, not every pump
        self.assertEqual(len(sent), 1)
        g = make(self.state)            # AstroCave restarted: the last count survived (the new one, 28864)
        g._watch(Client(28864))
        self.assertIsNone(g.position_jump)

    def test_small_differences_and_moves_while_connected_are_not_jumps(self):
        f = make(self.state)
        c = Client(31464)
        f._watch(c)
        c.state, c.pos = "Busy", 32000
        f._watch(c)
        c.state = "Idle"
        f._watch(c)                     # an ordinary move: saved, not a jump
        c.connected = False
        f._watch(c)
        c.connected, c.pos = True, 32000 + JUMP_STEPS - 1
        f._watch(c)
        self.assertIsNone(f.position_jump)

    def test_autofocus_is_triggered_by_a_jump_twice_at_most_and_a_good_focus_clears_it(self):
        f = make(self.state)
        f.position_jump = {"utc": "2026-12-04T10:13:00Z", "before": 31464, "now": 28864, "steps": -2600}
        af = AutofocusService.__new__(AutofocusService)
        af.focuser = f
        self.assertIn("-2600", af._count_jumped())
        self.assertTrue(af._count_jumped())
        self.assertEqual(af._count_jumped(), "")     # two failed tries: no endless refocusing
        f.focus_found()
        self.assertIsNone(f.position_jump)
        self.assertEqual(f.status.__name__, "status")


if __name__ == "__main__":
    unittest.main()


class MoveLog(unittest.TestCase):
    """Every settled move's requested and reported position is logged; a miss
    (e.g. stopped at 28752, not 28110) is shown."""

    def test_moves_logged_and_a_miss_shown(self):
        import json
        import time as _t
        state = Path(tempfile.mkdtemp())
        f = make(state)
        c = Client(28000)
        f._watch(c)
        f._asked = {"position": 28110, "from": 28000, "t": _t.monotonic() - 5}   # as move_to leaves it
        c.state = "Busy"; f._watch(c)                     # still moving: nothing written
        self.assertFalse(f.moves_file.exists())
        c.state, c.pos = "Idle", 28752; f._watch(c)       # settled far off
        rec = [json.loads(x) for x in f.moves_file.read_text().splitlines()]
        self.assertEqual(rec[-1]["requested"], 28110)
        self.assertEqual(rec[-1]["reported"], 28752)
        self.assertEqual(f.last_miss["miss"], 642)
        f._asked = {"position": 28800, "from": 28752, "t": _t.monotonic() - 5}
        c.pos = 28802; f._watch(c)                        # within 50 steps: logged, not a miss
        self.assertEqual(len(f.moves_file.read_text().splitlines()), 2)
        self.assertEqual(f.last_miss["requested"], 28110)


class LongMoves(unittest.TestCase):
    """A 2000-step "put it back" after a failed Sun refocus failed ("the focuser reported
    an error"): this EAF errors on any move over 1000 steps. Long moves now go in settled pieces."""

    class Hub:
        def __init__(self, pos, limit=1000):
            self.pos, self.limit, self.sent, self.state = pos, limit, [], "Idle"

        def find(self, prefixes):
            return "ZWO EAF"

        def values(self, dev, name):
            if name == "CONNECTION":
                return {"CONNECT": True}
            if name == "ABS_FOCUS_POSITION":
                return {"FOCUS_ABSOLUTE_POSITION": float(self.pos)}
            return {}

        def prop(self, dev, name):
            return Prop(self.values(dev, name), self.state)

        def call(self, fn):
            class C:
                def send(c, dev, name, vals):   # noqa: N805
                    v = vals["FOCUS_ABSOLUTE_POSITION"]
                    self.sent.append(v)
                    if abs(v - self.pos) > self.limit:
                        self.state = "Alert"
                        return
                    self.pos, self.state = v, "Idle"
            return fn(C())

    def make(self, pos):
        hub = self.Hub(pos)
        cfg = SimpleNamespace(state_dir=Path(tempfile.mkdtemp()),
                              devices=SimpleNamespace(device=lambda role: SimpleNamespace(prefixes=["ZWO EAF"])))
        return FocuserService(hub, cfg), hub

    def test_a_2000_step_move_goes_in_two_pieces(self):
        f, hub = self.make(27765)
        f.move_to(29765)
        self.assertEqual(hub.sent, [28765, 29765])
        self.assertEqual((hub.pos, hub.state), (29765, "Idle"))

    def test_a_short_move_is_one_move(self):
        f, hub = self.make(29765)
        f.move_to(29200)
        self.assertEqual(hub.sent, [29200])

    def test_a_piece_that_errors_fails_the_move(self):
        f, hub = self.make(27765)
        hub.limit = 500
        from acave_devices.errors import DeviceError
        with self.assertRaises(DeviceError):
            f.move_to(29765)
