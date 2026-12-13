"""Where a Sun / H-alpha / Moon stack is made: the rig or a processing computer."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import wherestack as ws
from acave_api.processing import ProcessingQueue

PROC = {"id": "p1", "name": "processing computer", "online": True, "enabled": True, "presets": ["sun", "halpha", "moon"],
         "can": ["sun", "halpha", "moon"], "has_cv2": True, "memory_gb": 96}
OLD = {"id": "m1", "name": "old computer", "online": True, "enabled": True, "presets": ["galaxy", "nebula", "mosaic"],
       "can": [], "memory_gb": 32}
RIG = {"budget_mb": 150.0, "has_cv2": False}


class Decide(unittest.TestCase):
    def stats(self):
        return ws.StackStats(Path(tempfile.mkdtemp()))

    def test_no_able_computer_the_rig_does_it(self):
        d = ws.decide("halpha", 123, RIG, [OLD], self.stats(), 300, 3.55)
        self.assertEqual(d["where"], "rig")
        d = ws.decide("halpha", 123, RIG, [{**PROC, "online": False}], self.stats(), 300, 3.55)
        self.assertEqual(d["where"], "rig")

    def test_27_nov_numbers_same_detail_and_not_clearly_quicker_stays_on_the_rig(self):
        """300 frames: a small rig keeps the 30 it wants; the processing computer ~36 s with the copy and the hand-off
        against ~39 s here: not a quarter quicker, so the rig keeps it (same detail and as quick: leave it there)."""
        d = ws.decide("halpha", 123, RIG, [OLD, PROC], self.stats(), 300, 3.55)
        self.assertEqual((d["detail"], d["where"]), ("same", "rig"))

    def test_a_clearly_quicker_computer_takes_it(self):
        st = self.stats()
        st.note_local("sun", 100, 200.0)                 # a slow rig: 2 s/MB
        d = ws.decide("sun", 123, RIG, [PROC], st, 300, 3.55)
        self.assertEqual(d["where"], "p1")
        self.assertIn("quicker", d["why"])

    def test_a_long_recording_has_better_detail_on_the_mac(self):
        d = ws.decide("halpha", 330, RIG, [PROC], self.stats(), 800, 3.55)
        self.assertEqual(d["detail"], "better there")
        self.assertIn("frames kept", d["why"])

    def test_same_detail_and_the_rig_as_quick_stays_here(self):
        st = self.stats()
        st.note_local("sun", 100, 4.0)                   # a quick rig (0.04 s/MB)
        d = ws.decide("sun", 123, {"budget_mb": 150, "has_cv2": True}, [PROC], st, 300, 3.55)
        self.assertEqual(d["where"], "rig")
        self.assertIn("as quick", d["why"])

    def test_the_moon_goes_where_opencv_is(self):
        d = ws.decide("moon", 900, {"budget_mb": 150, "has_cv2": False}, [PROC], self.stats())
        self.assertEqual(d["where"], "p1")
        self.assertIn("OpenCV", d["why"])
        st = self.stats(); st.note_local("moon", 100, 2.0)
        d = ws.decide("moon", 900, {"budget_mb": 150, "has_cv2": True}, [PROC], st)
        self.assertEqual(d["where"], "rig")             # this rig has OpenCV and is quick: stays


class Route(unittest.TestCase):
    def setUp(self):
        self.q = ProcessingQueue(Path(tempfile.mkdtemp()))
        self.now = [0.0]
        self.r = ws.Router(lambda k, f, p: self.q.create_stack(k, f, p), self.get, self.q.cancel, lambda: [PROC],
                           lambda: RIG, ws.StackStats(Path(tempfile.mkdtemp())), sleep=self.tick,
                           clock=lambda: self.now[0])
        self.on_tick = None

    def get(self, jid):
        for j in self.q.status()["jobs"]:
            if j["id"] == jid:
                return j
        raise KeyError(jid)

    def tick(self, s):
        self.now[0] += s
        if self.on_tick:
            self.on_tick()

    def test_the_computer_does_it_and_its_files_come_back(self):
        def work():
            j = self.q.status()["jobs"][-1]
            if j["state"] == "queued":
                c = self.q.claim("proc1", ["sun", "halpha", "moon"], ["sun", "halpha", "moon"])
                d = Path(tempfile.mkdtemp())
                self.q.result_path(c["id"], "sun_x_sharp.tif", c["token"], d)
                self.q.finish(c["id"], '{"compute_s": 5.4}', token=c["token"])
        self.on_tick = work
        out = self.r.run("halpha", ["Sun/2026-11-26/sun_x.ser"], 330, lambda: ["LOCAL"], {"stem": "sun_x"},
                         n_frames=800, frame_mb=3.55)
        self.assertEqual(out["files"], ["sun_x_sharp.tif"])
        self.assertEqual(out["where"], "processing computer")

    def test_a_failed_computer_falls_back_to_the_rig(self):
        def fail():
            j = self.q.status()["jobs"][-1]
            if j["state"] == "queued":
                c = self.q.claim("proc1", ["halpha"], ["halpha"])
                self.q.finish(c["id"], error="PixInsight crashed", token=c["token"])
        self.on_tick = fail
        out = self.r.run("halpha", ["Sun/a/sun_x.ser"], 330, lambda: ["sun_x_sharp.tif"], n_frames=800, frame_mb=3.55)
        self.assertEqual(out["where"], "this rig")

    def test_a_late_computer_is_cancelled_and_the_rig_does_it(self):
        out = self.r.run("halpha", ["Sun/a/sun_x.ser"], 330, lambda: ["here"], n_frames=800, frame_mb=3.55)
        self.assertEqual(out["files"], ["here"])
        self.assertEqual(self.q.status()["jobs"][-1]["state"], "cancelled")


class Queue(unittest.TestCase):
    def setUp(self):
        self.q = ProcessingQueue(Path(tempfile.mkdtemp()))

    def test_old_companions_never_get_a_stack_job(self):
        self.q.create_stack("sun", ["Sun/a/sun_x.ser"])
        self.assertIsNone(self.q.claim("old keyless service"))            # takes "any job": not these
        self.assertIsNone(self.q.claim("old computer", ["galaxy", "sun"], []))  # set to take it, cannot run it
        self.assertIsNotNone(self.q.claim("proc1", ["sun"], ["sun"]))

    def test_result_files_only_next_to_the_recording_by_its_own_names(self):
        j = self.q.create_stack("sun", ["Sun/a/sun_x.ser"], {"stem": "sun_x"})
        c = self.q.claim("proc1", ["sun"], ["sun"])
        d = Path(tempfile.mkdtemp())
        self.assertEqual(self.q.result_path(j["id"], "sun_x_sharp.png", c["token"], d).resolve(), (d / "Sun/a").resolve() / "sun_x_sharp.png")
        for bad in ("../x_sharp.png", "sun_x_sharp.exe", "other_sharp.tif", "sun_x.ser", "sun_x_sharp.tif/../../a"):
            with self.assertRaises(Exception):
                self.q.result_path(j["id"], bad, c["token"], d)
        with self.assertRaises(Exception):
            self.q.result_path(j["id"], "sun_x_sharp.tif", "wrong-token", d)

    def test_stack_inputs_stay_inside_the_data_folder(self):
        for bad in (["/etc/passwd"], ["../x.ser"], []):
            with self.assertRaises(Exception):
                self.q.create_stack("sun", bad)


if __name__ == "__main__":
    unittest.main()
