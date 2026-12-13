"""Every finished report alerts with a link to it; the Sun log shows the day's Go To and
Centre runs and flags the stretches of a watch with no recording."""
import tempfile
import threading
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import notify, reportalerts, sunlog

DAY = "2026-12-02"


class FakeNotifier:
    def __init__(self, link_base=""):
        self.sent = []
        self.settings = notify.NotifySettings(link_base=link_base)

    def send(self, title, text, level="warn", link="", **kw):
        self.sent.append({"title": title, "text": text, "level": level, "link": link})
        return True


class ReportAlertTests(unittest.TestCase):
    def test_a_finished_report_alerts_at_the_report_level_with_its_link(self):
        n = FakeNotifier()
        ra = reportalerts.ReportAlerts(n, 8080, address=lambda: "10.0.0.5")
        self.assertTrue(ra.done("sun", DAY, "Sun/SunLogs/SunLog-2026-12-02.html", "5 recordings"))
        a = n.sent[-1]
        self.assertEqual(a["level"], "report")
        self.assertEqual(a["title"], f"Sun log {DAY}")
        self.assertEqual(a["link"], "http://10.0.0.5:8080/#report=Sun/SunLogs/SunLog-2026-12-02.html")
        self.assertNotIn("10.0.0.5", a["text"])   # the address is in the link only

    def test_the_off_site_name_is_used_when_set(self):
        n = FakeNotifier("http://pier1:8080")
        ra = reportalerts.ReportAlerts(n, 8080, address=lambda: "10.0.0.5")
        ra.done("night", DAY, "Reports/Nights/Night-2026-12-02.html", "done")
        self.assertTrue(n.sent[-1]["link"].startswith("http://pier1:8080/#report=Reports/Nights/"))

    def test_a_rebuilt_report_says_updated_and_a_failed_one_says_failed(self):
        n = FakeNotifier()
        ra = reportalerts.ReportAlerts(n, 8080, address=lambda: "h")
        ra.done("moon", DAY, "Moon/MoonLogs/MoonLog-2026-12-02.html", "x", updated=True)
        self.assertIn("(updated)", n.sent[-1]["title"])
        ra.done("sun", DAY, None, error="no recordings could be read")
        self.assertIn("FAILED", n.sent[-1]["title"])
        self.assertEqual(n.sent[-1]["level"], "bad")

    def test_kind_from_the_folder(self):
        self.assertEqual(reportalerts.kind_of("Sun/SunLogs/a.html"), "sun")
        self.assertEqual(reportalerts.kind_of("Moon/MoonLogs/a.html"), "moon")
        self.assertEqual(reportalerts.kind_of("Reports/Predawn/a.html"), "predawn")
        self.assertEqual(reportalerts.kind_of("Reports/Nights/a.html"), "night")


class NotifyLinkTests(unittest.TestCase):
    def test_the_link_goes_in_ntfys_click_and_a_telegram_button_never_the_text(self):
        got, done = {}, threading.Event()
        def send(title, text, level, **kw):
            got["ntfy"] = (text, kw)
            done.set()
        n = notify.Notifier(Path(tempfile.mkdtemp()), send=send)
        n.settings.enabled = True
        self.assertTrue(n.send("Sun log", "ready", "report", link="http://pier1:8080/#report=x.html"))
        self.assertTrue(done.wait(5))
        self.assertEqual(got["ntfy"][1].get("link"), "http://pier1:8080/#report=x.html")
        self.assertNotIn("http", got["ntfy"][0])

    def test_link_base_is_checked(self):
        n = notify.Notifier(Path(tempfile.mkdtemp()), send=lambda *a, **k: None)
        n.update({"link_base": "http://pier1.example.net:8080/"})
        self.assertEqual(n.settings.link_base, "http://pier1.example.net:8080")
        with self.assertRaises(Exception):
            n.update({"link_base": "javascript:alert(1)"})

    def test_telegram_gets_a_url_button(self):
        n = notify.Notifier(Path(tempfile.mkdtemp()), send=lambda *a, **k: None)
        n.settings.telegram_chat = "12345"
        calls = []
        n.tg_api = lambda method, payload: calls.append(payload) or {"ok": True}
        n._post_tg("Sun log", "ready", "report", None, link="http://pier1:8080/#report=x.html")   # noqa: SLF001
        self.assertEqual(calls[0]["reply_markup"]["inline_keyboard"][-1][0]["url"], "http://pier1:8080/#report=x.html")


def row(day, hhmm, text):
    w = sunlog._when(f"{day}T{hhmm}:00Z", day)   # noqa: SLF001
    return (*w, text)


class GapTests(unittest.TestCase):
    def test_the_flip_miss_is_a_gap_with_its_cause(self):
        """Nothing recorded for 41 minutes (the meridian-flip Go To missed, its Centre failed) must not leave the log
        saying "Gaps and warnings: None"."""
        rows = sorted([
            row(DAY, "15:00", "Sun watch: on the Sun: watching"),
            row(DAY, "16:22", "mount: goto started"),
            row(DAY, "16:23", "mount: goto · failed · the Go To ended 1.25 deg off the Sun"),
            row(DAY, "16:24", "Centre e8521872 · failed · Sun not found · by after Go To"),
            row(DAY, "17:10", "Sun watch: Sun watch over (done); 6 recording(s)"),
        ])
        recs = ["15:10:00", "15:25:00", "15:40:00", "15:55:00", "16:10:00", "17:04:00"]
        gaps = sunlog.find_gaps(DAY, rows, recs, 10.0)
        self.assertEqual(len(gaps), 1, gaps)
        self.assertIn("54 min", gaps[0])
        self.assertIn("off the Sun", gaps[0])
        self.assertIn("Centre e8521872", gaps[0])

    def test_a_steady_watch_has_no_gaps(self):
        rows = sorted([row(DAY, "15:00", "Sun watch: on the Sun: watching"),
                       row(DAY, "16:00", "Sun watch: Sun watch over (done)")])
        self.assertEqual(sunlog.find_gaps(DAY, rows, ["15:10:00", "15:25:00", "15:40:00", "15:55:00"], 10.0), [])

    def test_a_gap_with_no_note_says_unknown(self):
        rows = sorted([row(DAY, "15:00", "Sun watch: on the Sun: watching"),
                       row(DAY, "16:00", "Sun watch: Sun watch over (done)")])
        gaps = sunlog.find_gaps(DAY, rows, ["15:05:00"], 10.0)
        self.assertEqual(len(gaps), 1)
        self.assertIn("cause unknown", gaps[0])

    def test_runs_and_gaps_reach_the_page_and_the_report_hook(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        events = [(f"{DAY}T16:23:00Z", "mount: goto · failed · the Go To ended 1.25 deg off the Sun")]
        info = {"sunwatch": {"settings": {"every_min": 10}, "log": [
            {"utc": f"{DAY}T15:00:00Z", "text": "on the Sun: watching"},
            {"utc": f"{DAY}T17:10:00Z", "text": "Sun watch over (done)"}]}}
        log = sunlog.SunLog(Path(tmp.name), lambda: info, events=lambda d: events,
                            fetch=lambda u, t: (_ for _ in ()).throw(OSError("offline")))
        got = []
        log.on_report = lambda *a: got.append(a)
        log.start(DAY, sdo=False)
        for _ in range(200):
            if log.job.state != "working":
                break
            time.sleep(0.05)
        self.assertEqual(log.job.state, "done", log.job.error)
        page = (Path(tmp.name) / "Sun" / "SunLogs" / f"SunLog-{DAY}.html").read_text()
        self.assertIn("goto · failed", page)
        self.assertIn("No recording", page)
        day, p, summary, updated, err = got[-1]
        self.assertEqual((day, err, updated), (DAY, "", False))
        self.assertIn("gap(s) while watching", summary)
        log.start(DAY, sdo=False)   # a rebuild: "updated"
        for _ in range(200):
            if log.job.state != "working":
                break
            time.sleep(0.05)
        self.assertTrue(got[-1][3])


if __name__ == "__main__":
    unittest.main()
