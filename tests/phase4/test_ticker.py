"""The ticker: what is coming, soonest first, nothing past."""
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import _path  # noqa: F401
from acave_api import ticker
from acave_api.ticker import Ticker, crossings_items, flip_item, rises_and_sets, sequence_items

NOW = datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)


class FakeTraffic:
    def __init__(self, sats: int, aircraft: str = "adsblol", satellites: bool = True) -> None:
        self.settings = SimpleNamespace(satellites=satellites, aircraft=aircraft)
        self._sat_names = ["s"] * sats
        self.calls = []

    def crossings(self, seconds, start=None, satellites=None):
        self.calls.append(satellites)
        return [{"kind": "aircraft", "name": "N123AB", "in_s": 40.0, "miss_deg": 1.2}]


class ItemTests(unittest.TestCase):
    def test_crossings_count_from_the_check_and_drop_once_past(self):
        found = [{"kind": "satellite", "name": "IS-32E", "in_s": 60.0, "miss_deg": 0.9},
                 {"kind": "aircraft", "name": "N1", "in_s": 5.0, "miss_deg": 2.0}]
        got = crossings_items(found, NOW - timedelta(seconds=30), NOW)
        self.assertEqual([(i["in_s"], i["text"].split()[0]) for i in got], [(30, "Satellite")])   # the plane is past

    def test_the_flip_only_when_one_is_ahead(self):
        self.assertEqual(flip_item({"flip_ahead": True, "tracking": True, "minutes_to_limit": 18.0}, NOW)[0]["in_s"], 1080)
        self.assertEqual(flip_item({"flip_ahead": False, "tracking": True, "minutes_to_limit": 18.0}, NOW), [])
        self.assertEqual(flip_item(None, NOW), [])

    def test_the_sequence_end_and_its_stop_time(self):
        seq = {"state": "running", "seconds_left": 600, "frames_left": 3,
               "plan": {"options": {"end_utc": "2026-11-01T02:14:00Z"}}}
        got = sequence_items(seq, NOW)
        self.assertEqual([i["in_s"] for i in got], [600, 2 * 3600 + 14 * 60])
        self.assertEqual(sequence_items({"state": "idle"}, NOW), [])

    def test_rises_and_sets_from_an_altitude(self):
        # 10 degrees an hour from -5: through 0 at 30 minutes, rising
        got = rises_and_sets(NOW, 0, 0, lambda t: -5 + 10 * (t - NOW).total_seconds() / 3600,
                             ((0.0, "Moonrise", "Moonset"),))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["text"], "Moonrise")
        self.assertAlmostEqual(got[0]["in_s"], 1800, delta=60)


class SkyAndNewsTests(unittest.TestCase):
    """The ticker carries tonight's sky, alerts, astronomy news and the update's highlights."""

    def test_tonights_sky_once_per_pass_and_only_what_is_worth_a_line(self):
        at = (NOW + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        klu = {"tonight": {"items": [
            {"kind": "satellite", "title": "CSS (TIANHE-1)", "note": "1 min", "best_utc": at, "best_alt": 33, "up": True},
            {"kind": "satellite", "title": "CSS (WENTIAN)", "note": "1 min", "best_utc": at, "best_alt": 33, "up": True},
            {"kind": "conjunction", "title": "The Moon and Mars together", "note": "5.3 deg apart", "best_utc": at},
            {"kind": "planet", "title": "Saturn", "note": "", "best_utc": at},                  # routine: no line
            {"kind": "planet", "title": "Jupiter", "note": "near opposition", "best_utc": at},
            {"kind": "moon", "title": "The Moon: full, 99 % lit", "best_utc": at},
            {"kind": "comet", "title": "C/2026 X", "note": "mag 6", "best_utc": "2026-10-01T00:00:00Z"}]},  # past
            "alerts": [{"title": "Aurora possible: Kp 6.0 forecast", "when_utc": at}]}
        texts = [i["text"] for i in ticker.sky_items(klu, NOW)]
        self.assertEqual(sum("CSS passes" in t for t in texts), 1)
        self.assertTrue(any("Moon and Mars" in t for t in texts) and any("Jupiter" in t for t in texts))
        self.assertFalse(any(t.startswith("Saturn") for t in texts) or any("C/2026" in t for t in texts))
        self.assertTrue(any("full" in t for t in texts) and any("Aurora" in t for t in texts))

    def test_only_recent_news(self):
        klu = {"news": [{"source": "ESA", "title": "new", "date": "Sat, 31 Oct 2026 11:00:00 +0200"},   # RSS dates
                        {"source": "NASA", "title": "iso", "date": "2026-10-30"},
                        {"source": "NASA", "title": "old", "date": "Thu, 01 Oct 2026 10:00:00 +0200"},
                        {"source": "X", "title": "undated"}]}
        self.assertEqual([n["title"] for n in ticker.news_items(klu, NOW)], ["new", "iso"])

    def test_outside_news_and_highlights_carry_their_https_source(self):
        """Outside information in the ticker opens its source in a new tab (https only)."""
        klu = {"news": [{"source": "NASA", "title": "a", "date": "2026-10-31", "link": "https://science.nasa.gov/x"},
                        {"source": "X", "title": "b", "date": "2026-10-31", "link": "javascript:alert(1)"}]}
        self.assertEqual([n["link"] for n in ticker.news_items(klu, NOW)], ["https://science.nasa.gov/x", ""])
        hl = [{"title": "Lunar eclipse", "from": "2026-11-20", "source": "https://eclipse.gsfc.nasa.gov/x.html"},
              {"title": "Leonids", "from": "2026-11-17"}]
        self.assertEqual([i.get("link") for i in ticker.highlight_items(hl, NOW)], ["https://eclipse.gsfc.nasa.gov/x.html", None])

    def test_a_highlight_announced_a_month_ahead(self):
        hl = [{"title": "Total lunar eclipse", "from": "2026-11-20"}, {"title": "far off", "from": "2027-03-01"},
              {"title": "over", "from": "2026-10-01", "to": "2026-10-02"}]
        self.assertEqual([i["text"] for i in ticker.highlight_items(hl, NOW)], ["★ Total lunar eclipse"])

    def test_a_date_only_highlight_keeps_its_date(self):
        """A meteor peak at midnight UTC showed as "00:00 ... in 166 h 06" (19:00 the day before in the eastern US).
        The page shows the date itself."""
        hl = [{"title": "Leonids peak", "from": "2026-11-16"}, {"title": "eclipse", "from": "2026-11-20T03:40:00Z"}]
        items = ticker.highlight_items(hl, NOW)
        self.assertEqual(items[0].get("date"), "2026-11-16")
        self.assertNotIn("date", items[1])                     # a time of its own: shown as a time


class TickerTests(unittest.TestCase):
    def make(self, tr):
        return Ticker(tr, lambda: (40.0, -75.0), lambda: {"state": "idle"},
                      lambda: {"outlook": {"flip_ahead": True, "tracking": True, "minutes_to_limit": 5}},
                      clock=lambda: NOW)

    def test_soonest_first(self):
        t = self.make(FakeTraffic(100))
        t.refresh_crossings()
        items = t.items()["items"]
        self.assertEqual(items[0]["kind"], "crossing")         # in 40 s
        self.assertEqual(items[1]["kind"], "flip")             # in 5 min
        self.assertEqual([i["in_s"] for i in items], sorted(i["in_s"] for i in items))
        self.assertTrue(all(i["in_s"] >= 0 for i in items))

    def test_too_many_satellites_checks_aircraft_only_and_says_so(self):
        """15 903 satellites took over a minute for one check."""
        from unittest import mock
        with mock.patch("acave_api.satworker.compiled", return_value=False):   # pure-Python sgp4
            tr = FakeTraffic(ticker.MAX_SATS + 1)
            t = self.make(tr)
            t.refresh_crossings()
            self.assertEqual(tr.calls, [False])
            self.assertIn("aircraft only", t.items()["note"])
            self.assertTrue(tr.settings.satellites)                # the settings are left as they were
        with mock.patch("acave_api.satworker.compiled", return_value=True):    # compiled: 16 000 in 4 s
            tr = FakeTraffic(ticker.MAX_SATS + 1)
            self.make(tr).refresh_crossings()
            self.assertEqual(tr.calls, [None])

    def test_nothing_to_check(self):
        t = self.make(FakeTraffic(0, aircraft="off", satellites=False))
        t.refresh_crossings()
        self.assertIn("both off", t.items()["note"])


if __name__ == "__main__":
    unittest.main()
