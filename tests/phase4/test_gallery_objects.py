"""Objects are not scattered over dated folders: one folder per object holds its stacks from every date. Finished pictures go to Objects/<object>/, dated;
the older Events/<date> <object> folders are sorted there once; tests go to Events/Tests/; real events stay."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401

from acave_api import gallery, storage


def put(p: Path, data: bytes = b"x", mtime: float | None = None) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    if mtime:
        os.utime(p, (mtime, mtime))


class Objects(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        ev = self.d / "Events"
        put(ev / "2026-11-24 M 31" / "M_31_86x_standard.tif")
        put(ev / "2026-11-28 M 31" / "M_31_86x_standard.tif")
        put(ev / "2026-11-28 M 31" / "M_31_86x_standard.jpg")
        put(ev / "2026-11-21 Orion Belt and Sword mosaic" / "Orion_Belt_and_Sword_mosaic_mosaic.tif")
        put(ev / "IC 1805 Heart and Soul mosaic" / "IC_1805_mosaic.tif", mtime=time.mktime((2026, 11, 14, 3, 0, 0, 0, 0, -1)))
        put(ev / "2026-11-26 NGC 281 Pacman" / "NGC_281_Pacman_43x_dynamic_OIII.tif")
        put(ev / "2026-11-02 ISS pass" / "iss.mp4")
        put(ev / "2026-11-02 Moon and Mars" / "moon_mars.jpg")
        put(ev / "2026-11-02 Moon" / "moon.jpg")
        put(ev / "SH2-229 control test" / "a.tif")
        put(ev / "finalize self-test" / "b.tif")

    def test_objects_sorted_into_their_folders_with_dates(self):
        moves = gallery.organize_objects(self.d)
        o = self.d / "Objects"
        self.assertEqual(sorted(p.name for p in (o / "M 31").iterdir()),
                         ["2026-11-24 M_31_86x_standard.tif", "2026-11-28 M_31_86x_standard.jpg",
                          "2026-11-28 M_31_86x_standard.tif"])
        self.assertTrue((o / "Orion Belt and Sword" / "2026-11-21 Orion_Belt_and_Sword_mosaic_mosaic.tif").is_file())
        self.assertTrue((o / "IC 1805 Heart and Soul" / "2026-11-14 IC_1805_mosaic.tif").is_file())   # undated: file date
        self.assertTrue((o / "NGC 281 Pacman" / "2026-11-26 NGC_281_Pacman_43x_dynamic_OIII.tif").is_file())
        ev = self.d / "Events"
        self.assertEqual(sorted(p.name for p in ev.iterdir()), ["2026-11-02 ISS pass", "2026-11-02 Moon",
                                                                "2026-11-02 Moon and Mars", "Tests"])
        self.assertEqual(sorted(p.name for p in (ev / "Tests").iterdir()), ["SH2-229 control test", "finalize self-test"])
        self.assertEqual(len(moves), 8)
        self.assertEqual(gallery.organize_objects(self.d), [])   # nothing left to sort

    def test_the_newest_stack_is_marked_latest(self):
        gallery.organize_objects(self.d)
        j = gallery.listing(self.d, self.d / "state", {}, "Objects/M 31")
        self.assertEqual([f["name"] for f in j["files"] if f.get("latest")], ["2026-11-28 M_31_86x_standard.tif"])
        tops = [x["name"] for x in gallery.listing(self.d, self.d / "state", {})["dirs"]]
        self.assertEqual(tops[:2], ["Objects", "Events"])

    def test_a_finished_picture_goes_to_its_object(self):
        self.assertEqual(gallery.event_folder("Objects/M 31"), "Objects/M 31")
        self.assertEqual(gallery.event_folder("2026-11-02 ISS pass"), "Events/2026-11-02 ISS pass")
        self.assertEqual(gallery.event_folder("Objects/../etc"), "Objects/etc")   # no way out of the folder
        saved = gallery.save_event_file(self.d, "Objects/M 33", "2026-11-28 M_33.tif", b"tif")
        self.assertEqual(saved, "Objects/M 33/2026-11-28 M_33.tif")

    def test_sorted_once_by_the_data_folder_check_with_a_log(self):
        st = storage.DataDrive(self.d, None, busy=lambda: False)
        st.check()
        log = json.loads((self.d / storage.OBJECTS_MARK).read_text())
        self.assertEqual(len(log["moves"]), 8)
        self.assertTrue((self.d / "Objects" / "M 31").is_dir())


if __name__ == "__main__":
    unittest.main()
