"""A data folder on a USB stick that dropped off: found, said so, and how to mount it again."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import storage


class MissingDriveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.data.mkdir()
        (self.data / "Autorun").mkdir()                                       # an ordinary folder: never a drive
        (self.data / "solar").symlink_to("/mnt/astrocave-usb/solar")           # a rig whose solar folder lives on a stick

    def test_a_stick_that_dropped_off_is_named_with_the_command(self):
        """A USB hub reset can unmount the stick; the solar folder looked empty."""
        mounted = lambda p: p == "/"  # noqa: E731 - nothing but the card
        self.assertEqual(storage.missing_drives(self.data, mounted), {"solar": "/mnt/astrocave-usb"})
        text = storage.problem(self.data, mounted)
        self.assertIn("solar", text)
        self.assertIn("sudo mount /mnt/astrocave-usb", text)

    def test_a_mounted_stick_and_plain_folders_are_fine(self):
        mounted = lambda p: p in ("/", "/mnt/astrocave-usb")  # noqa: E731
        self.assertEqual(storage.missing_drives(self.data, mounted), {})
        self.assertEqual(storage.problem(self.data, mounted), "")
        self.assertIsNone(storage.missing_drive(self.data / "Autorun", lambda p: False))   # on the card itself




class DataDriveTests(unittest.TestCase):
    """Data folders on the USB stick, the card as the safety net."""

    def setUp(self):
        import tempfile
        from acave_api.storage import DataDrive
        self.t = Path(tempfile.mkdtemp())
        self.data, self.mnt = self.t / "srv" / "data", self.t / "mnt" / "usb"
        self.data.mkdir(parents=True); self.mnt.mkdir(parents=True)
        (self.data / "Autorun" / "Light" / "M 33").mkdir(parents=True)
        (self.data / "Autorun" / "Light" / "M 33" / "a.fit").write_bytes(b"frame")
        self.mounted, self.busy = True, False
        self.dd = DataDrive(self.data, self.mnt, lambda: self.busy, ismount=lambda p: self.mounted and p == str(self.mnt),
                            folders=("Autorun", ".incoming"))

    def test_moves_onto_the_drive_when_idle_and_falls_back_when_it_goes(self):
        self.busy = True
        self.assertEqual(self.dd.check()["state"], "waiting")            # nothing moves while a plan runs
        self.assertFalse((self.data / "Autorun").is_symlink())
        self.busy = False
        self.assertEqual(self.dd.check()["state"], "drive")
        self.assertTrue((self.data / "Autorun").is_symlink())
        self.assertEqual((self.data / "Autorun" / "Light" / "M 33" / "a.fit").read_bytes(), b"frame")   # same path
        self.assertTrue((self.mnt / "data" / "Autorun" / "Light" / "M 33" / "a.fit").exists())          # on the stick
        # the stick drops: plain folders on the card at once, frames keep saving
        self.mounted = False
        st = self.dd.check()
        self.assertEqual(st["state"], "fallback")
        self.assertFalse((self.data / "Autorun").is_symlink())
        (self.data / "Autorun" / "b.fit").write_bytes(b"night goes on")
        # back, while busy: waits; then idle: the card's frames join the stick's, the link returns
        self.mounted, self.busy = True, True
        self.assertEqual(self.dd.check()["state"], "waiting")
        self.busy = False
        self.assertEqual(self.dd.check()["state"], "drive")
        self.assertTrue((self.mnt / "data" / "Autorun" / "b.fit").exists())
        self.assertTrue((self.mnt / "data" / "Autorun" / "Light" / "M 33" / "a.fit").exists())
        self.assertFalse(list(self.data.glob("*.on-drive")))

    def test_a_read_only_or_missing_drive_keeps_the_card(self):
        self.mounted = False
        st = self.dd.check()
        self.assertEqual(st["state"], "card")
        self.assertIn("not mounted", st["note"])
        self.assertFalse((self.data / "Autorun").is_symlink())
        self.mounted = True
        os.chmod(self.mnt, 0o555)
        try:
            st = self.dd.check()
            self.assertEqual(st["state"], "card")
            self.assertIn("cannot be written", st["note"])
        finally:
            os.chmod(self.mnt, 0o755)

    def test_an_existing_link_elsewhere_comes_along(self):
        old = self.mnt / "Events"; (old / "2026-11-01").mkdir(parents=True); (old / "2026-11-01" / "sun.ser").write_bytes(b"s")
        (self.data / "Events").symlink_to(old)
        from acave_api.storage import DataDrive
        dd = DataDrive(self.data, self.mnt, lambda: False, ismount=lambda p: p == str(self.mnt), folders=("Events",))
        self.assertEqual(dd.check()["state"], "drive")
        self.assertEqual((self.data / "Events" / "2026-11-01" / "sun.ser").read_bytes(), b"s")
        self.assertEqual(os.path.realpath(self.data / "Events"), str((self.mnt / "data" / "Events").resolve()))


class DataDriveStuckTests(unittest.TestCase):
    """A folder AstroCave could copy from but not remove from; each retry copied 355 MB again."""

    def test_an_unremovable_folder_is_not_copied_and_not_retried_at_once(self):
        import tempfile
        from acave_api.storage import DataDrive
        t = Path(tempfile.mkdtemp())
        data, mnt = t / "data", t / "mnt" / "usb"
        data.mkdir(); mnt.mkdir(parents=True)
        old = mnt / "Events" / "2026-10-31"; old.mkdir(parents=True)
        (old / "sun.ser").write_bytes(b"x" * 1000)
        (data / "Events").symlink_to(mnt / "Events")
        os.chmod(old, 0o555)
        try:
            dd = DataDrive(data, mnt, lambda: False, ismount=lambda p: p == str(mnt), folders=("Events",))
            st = dd.check()
            self.assertEqual(st["state"], "stuck")
            self.assertIn("sudo chown", st["note"])
            self.assertFalse(list((mnt / "data").rglob("*.ser")))    # nothing copied
            self.assertEqual(dd.check()["state"], "stuck")            # no new attempt for a while
            os.chmod(old, 0o755)
            dd.failed_at = 0.0                                        # the retry time comes
            self.assertEqual(dd.check()["state"], "drive")
            self.assertEqual(len(list((mnt / "data").rglob("*.ser"))), 1)
        finally:
            if old.exists():
                os.chmod(old, 0o755)

    def test_a_file_already_there_with_the_same_bytes_is_not_copied_again(self):
        import tempfile
        from acave_api.storage import _merge_into
        t = Path(tempfile.mkdtemp())
        src, dst = t / "src", t / "dst"
        src.mkdir(); dst.mkdir()
        (src / "a.ser").write_bytes(b"same"); (dst / "a.ser").write_bytes(b"same")
        (src / "b.ser").write_bytes(b"new"); (dst / "b.ser").write_bytes(b"old")
        _merge_into(src, dst)
        self.assertEqual(sorted(p.name for p in dst.iterdir()), ["a.ser", "b.from-card.ser", "b.ser"])
        self.assertFalse(src.exists())


class SunMoonSorting(unittest.TestCase):
    """The Sun's and the Moon's older files sorted into Sun/<date> and Moon/<date>; nothing lost."""

    def test_recordings_and_pictures_move_once_and_nothing_is_overwritten(self):
        import tempfile
        from acave_api.storage import SORTED_MARK, DataDrive, sort_sun_moon
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            for rel, body in (("solar/2026-11-02/moon_a.ser", b"m"), ("solar/2026-11-02/moon_a.ser.orientation.json", b"{}"),
                              ("solar/2026-11-06/sun_b.ser", b"s"), ("solar/2026-11-06/other_c.ser", b"o"),
                              ("Preview/the Moon/Light_the Moon_0.002s_Bin1_Raw_2600MC_gain100_20261102-041710_-19.8C_0001.fit", b"p"),
                              ("Preview/Moon and Mars/Light_x_20261020-000000_0001.fit", b"q"),
                              ("Sun/2026-11-06/sun_b.ser", b"already here")):
                (data / rel).parent.mkdir(parents=True, exist_ok=True)
                (data / rel).write_bytes(body)
            self.assertEqual(sort_sun_moon(data), 4)
            self.assertEqual((data / "Moon/2026-11-02/moon_a.ser").read_bytes(), b"m")
            self.assertTrue((data / "Moon/2026-11-02/moon_a.ser.orientation.json").exists())
            self.assertEqual((data / "Sun/2026-11-06/sun_b.ser").read_bytes(), b"already here")      # never overwritten
            self.assertEqual((data / "Sun/2026-11-06/sun_b.moved-2.ser").read_bytes(), b"s")
            self.assertTrue((data / "solar/2026-11-06/other_c.ser").exists())                        # not the Sun's
            self.assertFalse((data / "solar/2026-11-02").exists())                                   # emptied: removed
            self.assertTrue(list((data / "Moon/2026-11-02").glob("Light_the Moon_*.fit")))
            self.assertFalse((data / "Preview/the Moon").exists())
            self.assertTrue((data / "Preview/Moon and Mars").exists())                               # two bodies: stays
            busy = [True]
            dd = DataDrive(data, None, busy=lambda: busy[0])
            dd.check()
            self.assertFalse((data / SORTED_MARK).exists(), "not while something runs")
            busy[0] = False
            dd.check()
            self.assertTrue((data / SORTED_MARK).exists())


class SolarRenamed(unittest.TestCase):
    """solar/ becomes "Other recordings"; its files move (the Sun's and the Moon's to theirs)."""

    def test_the_link_and_its_files(self):
        import tempfile
        from acave_api.storage import DataDrive, RENAMED_MARK, rename_solar
        with tempfile.TemporaryDirectory() as d:
            data, stick = Path(d) / "data", Path(d) / "stick" / "solar"
            for rel, body in (("2026-10-30/other_a.ser", b"o"), ("2026-11-06/sun_b.ser", b"s")):
                (stick / rel).parent.mkdir(parents=True, exist_ok=True)
                (stick / rel).write_bytes(body)
            data.mkdir()
            (data / "solar").symlink_to(stick)
            (data / "Other recordings" / "2026-10-30").mkdir(parents=True)
            (data / "Other recordings" / "2026-10-30" / "other_a.ser").write_bytes(b"already")
            self.assertEqual(rename_solar(data), 1)
            self.assertEqual((data / "Other recordings/2026-10-30/other_a.ser").read_bytes(), b"already")
            self.assertEqual((data / "Other recordings/2026-10-30/other_a.moved-2.ser").read_bytes(), b"o")
            self.assertEqual((data / "Sun/2026-11-06/sun_b.ser").read_bytes(), b"s")
            self.assertFalse((data / "solar").exists() or (data / "solar").is_symlink())
            self.assertFalse(stick.exists(), "emptied on the stick: removed")
            self.assertEqual(rename_solar(data), 0)
            DataDrive(data, None, busy=lambda: False).check()
            self.assertTrue((data / RENAMED_MARK).exists())

    def test_a_plain_folder_on_the_card(self):
        import tempfile
        from acave_api.storage import rename_solar
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            (data / "solar" / "2026-10-30").mkdir(parents=True)
            (data / "solar" / "2026-10-30" / "x_1.ser").write_bytes(b"x")
            self.assertEqual(rename_solar(data), 1)
            self.assertTrue((data / "Other recordings/2026-10-30/x_1.ser").exists())
            self.assertFalse((data / "solar").exists())


if __name__ == "__main__":
    unittest.main()
