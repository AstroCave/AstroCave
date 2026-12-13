"""Environment Canada's seeing and transparency: fetched on the processing computer, posted to each rig, shown 0-5."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import _path  # noqa: F401
from acave_api.weather import WeatherService
from acave_devices.errors import ConfigError


class Runs(unittest.TestCase):
    def test_newest_complete_run(self):
        from acave_transients import cmcastro
        at = lambda h: datetime(2026, 12, 5, h, 0, tzinfo=timezone.utc)   # noqa: E731
        self.assertEqual(cmcastro.newest_run(at(20)), ("20261205", 12))
        self.assertEqual(cmcastro.newest_run(at(16)), ("20261205", 0), "12Z not complete until ~16:30Z")
        self.assertEqual(cmcastro.newest_run(at(3)), ("20261204", 12))

    def test_fetch_reads_each_hour_and_keeps_no_files(self):
        from acave_transients import cmcastro
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cmcastro, "CACHE", Path(d)), \
                mock.patch.object(cmcastro, "HOURS", range(1, 3)), \
                mock.patch.object(cmcastro, "values_at", lambda p, sites: {s: (4.0 if "Seeing" in p.name else 3.0) for s in sites}):
            got = cmcastro.fetch("20261205", 12, {"pier1": (40.0, -100.0)}, get=lambda url, dest: dest.write_bytes(b"x") or dest)
            self.assertEqual(got["pier1"], [{"utc": "2026-12-05T13:00Z", "seeing": 4, "transparency": 3},
                                           {"utc": "2026-12-05T14:00Z", "seeing": 4, "transparency": 3}])
            self.assertEqual(list(Path(d).iterdir()), [], "the GRIB files are not kept")


class OnTheRig(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.w = WeatherService(SimpleNamespace(state_dir=Path(self.d.name)), site=lambda: (45.123, -69.456),
                                clock=lambda: datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc))

    def test_site_rounded_to_the_grid(self):
        self.assertEqual(self.w.grid_site(), {"lat": 45.1, "lon": -69.45})

    def test_hours_carry_the_classes_and_survive_a_restart(self):
        self.w.set_astro({"source": "Environment Canada RDPS", "run": "20261205T12Z",
                          "hours": [{"utc": "2026-12-06T00:00Z", "seeing": 4, "transparency": 0},
                                    {"utc": "bad", "seeing": 9}]})
        self.w.gfs = {"time": ["2026-12-06T00:00"], "cloud_cover": [10]}
        row = self.w.hours(1)[0]
        self.assertEqual((row["cmc_seeing_word"], row["cmc_transparency_word"]), ("good", "cloud"))
        again = WeatherService(SimpleNamespace(state_dir=Path(self.d.name)), site=lambda: (45.0, -69.0))
        self.assertEqual(again.astro["run"], "20261205T12Z")
        with self.assertRaises(ConfigError):
            self.w.set_astro({"hours": [{"utc": "x"}]})


if __name__ == "__main__":
    unittest.main()
