"""The Moon log (acave_api/moonlog.py): a Moon day's FITS burst, a stack, a recording and the
day's records become Moon/MoonLogs/MoonLog-<day>.html, with gaps, warnings and the report alert."""
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

import _path  # noqa: F401
from acave_api import moonlog

DAY = "2026-12-01"


def ser(path: Path, frames: int) -> None:
    head = bytearray(178)
    head[0:14] = b"LUCAM-RECORDER"
    head[38:42] = frames.to_bytes(4, "little")
    path.write_bytes(bytes(head) + b"\0" * 64)


def fits_name(hms: str, seq: int) -> str:
    return f"Light_Moon_0.00283601s_Bin1_UV-IR_2600MC_gain100_{DAY.replace('-', '')}-{hms}_-19.9C_{seq:04d}.fit"


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        self.day = self.data / "Moon" / DAY
        self.day.mkdir(parents=True)
        for i in range(3):
            (self.day / fits_name(f"0553{30 + i * 5:02d}", i + 1)).write_bytes(b"x")
        for i in range(2):   # a second burst after a 45-min gap, same session
            (self.day / fits_name(f"0640{10 + i * 5:02d}", i + 4)).write_bytes(b"x")
        from PIL import Image
        Image.new("L", (400, 300), 128).save(self.day / "Moon_2026-12-01_055359_sharp.png")
        (self.day / "Moon_2026-12-01_055359_sharp.tif").write_bytes(b"t")
        (self.day / "Moon_2026-12-01_055359_stack.tif").write_bytes(b"t")
        ser(self.day / "moon_2026-12-01@11-05-00.ser", 500)
        self.events = [
            ("2026-12-01T10:52:00Z", "Moon picture: 30 of 30 frames stacked"),
            ("2026-12-01T11:20:00Z", "Moon picture failed: the camera is busy"),
            ("2026-12-01T11:00:00Z", "guiding settled"),   # not a Moon line
        ]
        self.reports = []
        self.log = moonlog.MoonLog(self.data, events=lambda d: self.events, site=lambda: (45.0, -70.0),
                                   info=lambda: {"version": "0.13.387", "rig": "pier1"})
        self.log.on_report = lambda *a: self.reports.append(a)


class MoonLogTests(Fixture):
    def test_the_log_holds_bursts_stack_recording_and_gaps(self):
        p = self.log.run(DAY)
        self.assertEqual(p, self.data / "Moon" / "MoonLogs" / f"MoonLog-{DAY}.html")
        page = p.read_text()
        self.assertIn(moonlog.MARK, page)
        self.assertIn("FITS bursts", page)
        self.assertIn("Moon_2026-12-01_055359_sharp.tif", page)
        self.assertIn("data:image/jpeg;base64,", page)              # the stack's own quick look, smaller
        self.assertIn("moon_2026-12-01@11-05-00.ser", page)
        self.assertIn("<td>500</td>", page)                          # frames read from the SER header
        self.assertIn("nothing captured for", page)                  # 05:53 -> 06:40 burst gap
        self.assertIn("Moon picture failed: the camera is busy", page)
        self.assertNotIn("guiding settled", page)
        self.assertIn("% lit", page)
        self.assertNotIn("45.0", page)                               # never the site
        self.assertIn("2 FITS burst(s)", self.log.last_summary)
        day, path, summary, updated, err = self.reports[-1]
        self.assertEqual((day, path, updated, err), (DAY, p, False, ""))

    def test_a_rebuild_says_updated_and_a_hand_log_is_kept(self):
        self.log.run(DAY)
        self.log.run(DAY)
        self.assertTrue(self.reports[-1][3])
        hand = self.data / "Moon" / "MoonLogs" / f"MoonLog-{DAY}.html"
        hand.write_text("<html>written by hand</html>")
        p = self.log.run(DAY)
        self.assertEqual(p.name, f"MoonLog-{DAY}-auto.html")
        self.assertEqual(hand.read_text(), "<html>written by hand</html>")

    def test_catch_up_finds_days_with_captures_and_no_log(self):
        (self.data / "Moon" / "2026-11-24").mkdir()
        (self.data / "Moon" / "2026-11-24" / fits_name("220850", 1).replace(DAY.replace("-", ""), "20261124")) \
            .write_bytes(b"x")
        (self.data / "Moon" / "2026-11-25").mkdir()          # empty day: nothing to log
        (self.data / "Moon" / "2026-10-30").mkdir()          # before the catch-up's start
        (self.data / "Moon" / "2026-10-30" / "moon_2026-10-30@01-00-00.ser").write_bytes(b"x")
        self.assertEqual(self.log.missing("2026-12-02"), ["2026-11-24", DAY])
        self.log.run(DAY, alert=False)
        self.assertEqual(self.log.missing("2026-12-02"), ["2026-11-24"])
        self.assertEqual(self.reports, [])                   # alert=False: quiet

    def test_no_captures_is_a_failure_not_an_empty_page(self):
        empty = moonlog.MoonLog(self.data / "none", events=None)
        reports = []
        empty.on_report = lambda *a: reports.append(a)
        self.assertIsNone(empty.run(DAY))
        self.assertIn("no Moon captures", reports[-1][4])

    def test_times_on_the_page_are_local(self):
        caps = self.log.captures(DAY)
        ser_row = next(c for c in caps if c["kind"] == "ser")
        want = datetime.fromtimestamp(ser_row["t"]).strftime("%H:%M")
        self.assertEqual(moonlog._local(ser_row["t"]), want)
        fits_row = next(c for c in caps if c["kind"] == "fits")
        self.assertEqual(moonlog._local(fits_row["t"]), "05:53")   # FITS names are already local time


class PageTests(unittest.TestCase):
    def test_the_moon_button_opens_the_moon_group(self):
        page = (Path(_path.__file__).resolve().parents[2] / "phase4/acave_api/static/index.html").read_text()
        self.assertIn("repOpenAt('Moon/MoonLogs')", page)
        self.assertIn("No Moon logs yet.", page)
        self.assertIn("async function repOpenAt(folder)", page)


if __name__ == "__main__":
    unittest.main()


class Item61Tests(Fixture):
    """Fixes after 0.13.387: °C on the page, the advisor's hourly lines in the timeline, Moon
    days with no log because their files were only on the network drive, and a later stack not rebuilding."""

    def test_temperatures_are_in_fahrenheit(self):
        page = self.log.run(DAY).read_text()
        self.assertIn("-4 °F", page)            # -19.9 C
        self.assertNotIn(">-20 °C<", page)

    def test_the_timeline_keeps_only_moon_lines(self):
        self.events.append(("2026-12-01T09:00:00Z", "plan: Tonight: Not tonight: No good stretch that night: the Moon "
                                                    "(100% lit) is up all night.."))
        self.events.append(("2026-12-01T03:00:00Z", "mount: goto done at M 81"))      # hours from any capture
        self.events.append(("2026-12-01T11:04:00Z", "mount: goto done at the Moon"))
        page = self.log.run(DAY).read_text()
        self.assertNotIn("Not tonight", page)
        self.assertNotIn("M 81", page)
        self.assertIn("goto done at the Moon", page)

    def test_days_only_on_the_network_drive_get_a_log(self):
        name = "Light_Moon_0.004s_Bin1_UVIR_2600MC_gain100_20261117-201800_-19.8C_0030.fit"
        ledger = {f"Moon/2026-11-17/{name}": {"size": 52122240, "mtime": 1794964681},
                  "Moon/2026-11-17/moon_2026-11-17@01-18-00.ser": {"size": 9_000_000, "mtime": 1794964000},
                  "Moon/2026-11-16/Moon_2026-11-16_222833_sharp.png": {"size": 100, "mtime": 1794900000}}
        log = moonlog.MoonLog(self.data, events=lambda d: [], nas=lambda: ledger)
        days = log.missing("2026-12-02")
        self.assertIn("2026-11-17", days)
        self.assertIn("2026-11-16", days)
        page = log.run("2026-11-17").read_text()
        self.assertIn("FITS bursts", page)          # the drive-only FITS file is counted from its name
        self.assertIn("4.00 ms", page)
        self.assertIn("(network drive)", page)      # the drive-only recording is listed

    def test_an_old_or_out_of_date_automatic_log_is_rebuilt_but_never_a_hand_written_one(self):
        p = self.log.run(DAY)
        self.assertNotIn(DAY, self.log.missing("2026-12-02"))
        p.write_text(p.read_text().replace(moonlog.VMARK, ""))        # made by 0.13.387 (no version)
        self.assertIn(DAY, self.log.missing("2026-12-02"))
        self.log.run(DAY)
        self.assertNotIn(DAY, self.log.missing("2026-12-02"))
        later = self.day / "Moon_2026-12-01_120000_sharp.tif"           # the processing computer's stack, later
        later.write_bytes(b"t")
        future = time.time() + 600
        import os
        os.utime(later, (future, future))
        self.assertIn(DAY, self.log.missing("2026-12-02"))
        hand = self.data / "Moon" / "MoonLogs" / "MoonLog-2026-11-30.html"
        (self.data / "Moon" / "2026-11-30").mkdir()
        (self.data / "Moon" / "2026-11-30" / fits_name("055330", 1).replace("20261201", "20261130")).write_bytes(b"x")
        hand.write_text("<html>written by hand</html>")
        out = self.log.run("2026-11-30")
        self.assertEqual(out.name, "MoonLog-2026-11-30-auto.html")
        self.assertEqual(hand.read_text(), "<html>written by hand</html>")
        self.assertNotIn("2026-11-30", self.log.missing("2026-12-02"))
