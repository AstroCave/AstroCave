"""Edit in the registered editor: the processing
computer opens a copy in its registered editor; the owner's save goes back to the rig as a new picture with its record."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "processing"))
sys.path.insert(0, str(HERE.parents[1] / "phase4"))

from acave_processing import editjob  # noqa: E402


class FakeRig:
    def __init__(self, src: bytes):
        self.src, self.sent = src, {}

    def get_file(self, rel, dest, timeout=600):
        Path(dest).write_bytes(self.src)
        return len(self.src)

    def put_result(self, jid, name, token, data, timeout=600):
        self.sent[name] = data
        return {}


class EditJobTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.p = mock.patch.object(editjob, "edits_dir", lambda: self.home / "AstroCave Edits")
        self.p.start()
        editjob.SETTLE_S = 0.3

    def tearDown(self):
        self.p.stop()

    def job(self):
        return {"id": "j1", "files": ["Objects/M 31/2026-11-30 M 31.tif"], "token": "t",
                "params": {"out_stem": "2026-11-30 M 31_touch3", "record": {"source": "Objects/M 31/2026-11-30 M 31.tif"}}}

    def test_the_save_in_the_editor_goes_back_with_its_record_and_nothing_is_left_here(self):
        rig, opened, steps = FakeRig(b"original"), [], []

        def fake_open(path, app=""):
            opened.append(path)
            def save():   # the owner saves in place a moment later
                time.sleep(0.6)
                path.write_bytes(b"edited picture")
            threading.Thread(target=save).start()
            return "Affinity Photo"
        with mock.patch.object(editjob, "open_in_editor", fake_open):
            out = json.loads(editjob.run(self.job(), rig, lambda s, p=None: steps.append(s), sleep=lambda s: time.sleep(0.05)))
        self.assertEqual(opened[0].name, "2026-11-30 M 31_touch3.tif")
        self.assertEqual(rig.sent["2026-11-30 M 31_touch3.tif"], b"edited picture")
        rec = json.loads(rig.sent["2026-11-30 M 31_touch3.touch.json"])
        self.assertEqual(rec["edited_in"], "Affinity Photo")
        self.assertEqual(rec["path"], "Objects/M 31/2026-11-30 M 31_touch3.tif")
        self.assertEqual(rec["source"], "Objects/M 31/2026-11-30 M 31.tif")
        self.assertEqual(out["editor"], "Affinity Photo")
        self.assertEqual(list((self.home / "AstroCave Edits").iterdir()), [])
        self.assertTrue(any("save it there" in s for s in steps))

    def test_no_save_sends_nothing_and_keeps_the_copy(self):
        rig, clock = FakeRig(b"original"), [0.0]
        with mock.patch.object(editjob, "open_in_editor", lambda p, app="": "Preview"), \
                mock.patch.object(editjob, "WAIT_S", 5):
            def tick(s):
                clock[0] += 1
            with self.assertRaises(RuntimeError):
                editjob.run(self.job(), rig, lambda s, p=None: None, clock=lambda: clock[0] + time.time() * 0, sleep=tick)
        self.assertEqual(rig.sent, {})
        self.assertEqual(len(list((self.home / "AstroCave Edits").iterdir())), 1)

    def test_stopped_from_the_page(self):
        with mock.patch.object(editjob, "open_in_editor", lambda p, app="": "Preview"):
            with self.assertRaises(RuntimeError):
                editjob.run(self.job(), FakeRig(b"x"), lambda s, p=None: None, stopped=lambda: "cancelled", sleep=lambda s: None)


if __name__ == "__main__":
    unittest.main()
