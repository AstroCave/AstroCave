"""The allowed internet sites: one list, every request through it, each use noted, never a path."""

from __future__ import annotations

import os
import re
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import _path  # noqa: F401
from acave_api import netguard

ROOT = Path(__file__).resolve().parents[2] / "phase4"
# shown to the person as links (opened in their own browser), never fetched by the app
LINKS_ONLY = {"aladin.cds.unistra.fr", "creativecommons.org", "commons.wikimedia.org", "www.w3.org", "github.com",
              "www.amsmeteors.org", "vsx.aavso.org", "ssd.jpl.nasa.gov"}


class Rules(unittest.TestCase):
    def setUp(self):
        self.notes = []
        netguard._state.update(role="rig", record=lambda t, d: self.notes.append((t, d)), mode="enforce")
        netguard._counts.clear(); netguard._last.clear(); netguard._extra.clear()
        self.addCleanup(os.environ.pop, "ACAVE_NETGUARD", None)

    def test_local_network_always_passes_and_is_not_noted(self):
        for u in ("http://192.168.1.231:8080/api/status", "http://nas2:22", "http://pier1.local:8080/",
                  "http://100.101.1.2/", "http://roof1.home.arpa/", "http://[::1]:8080/", "http://adsb.local/x"):
            self.assertIsNone(netguard.check(u), u)
        self.assertEqual(self.notes, [])

    def test_an_allowed_site_is_counted_without_its_path(self):
        self.assertIsNone(netguard.check("https://api.telegram.org/bot123:SECRET/sendMessage"))
        self.assertIsNone(netguard.check("https://api.telegram.org/bot123:SECRET/getUpdates"))
        self.assertEqual(len(self.notes), 1, "one note per site per FLUSH_S")
        text, d = self.notes[0]
        self.assertIn("api.telegram.org", text)
        self.assertNotIn("SECRET", text + repr(d))

    def test_an_unknown_site_is_refused_and_noted(self):
        why = netguard.check("https://evil.example.net/steal?x=1")
        self.assertIn("not on the allowed sites", why)
        self.assertTrue(self.notes[-1][1]["refused"])
        os.environ["ACAVE_NETGUARD"] = "watch"
        self.assertIsNone(netguard.check("https://evil.example.net/"), "watch: noted, not refused")

    def test_roles_keep_science_lookups_on_the_mac(self):
        self.assertIsNotNone(netguard.purpose_of("apps.aavso.org", "mac"))
        self.assertIsNone(netguard.purpose_of("apps.aavso.org", "rig"))
        self.assertIsNotNone(netguard.purpose_of("api.weather.com", "rig"))

    def test_the_users_own_server_can_be_added(self):
        self.assertIsNotNone(netguard.check("https://ntfy.mydomain.org/topic"))
        netguard.allow("ntfy.mydomain.org", "your ntfy server")
        self.assertIsNone(netguard.check("https://ntfy.mydomain.org/topic"))

    def test_the_gate_stops_urlopen_before_any_connection(self):
        op = netguard.opener()
        with self.assertRaises(urllib.error.URLError) as e:
            op.open("https://evil.example.net/", timeout=1)
        self.assertIn("allowed sites", str(e.exception.reason))


class EverySiteListed(unittest.TestCase):
    def test_every_internet_site_in_the_code_is_on_the_list(self):
        """A new site in the code must be added to netguard.SITES (with its purpose) or be a link only."""
        found = {}
        for f in list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.html")) + list(ROOT.rglob("*.js")):
            if "tools" in f.parts or "tests" in f.parts or "vendor" in f.parts or "acave_tess" in f.parts:
                continue
            for h in re.findall(r"https?://([A-Za-z0-9.-]+\.[a-z]{2,})", f.read_text(errors="ignore")):
                h = h.lower()
                if netguard.is_local(h) or h in LINKS_ONLY or h.endswith((".example", "example.com", "example.org")):
                    continue
                if netguard.purpose_of(h, "rig") is None and netguard.purpose_of(h, "mac") is None:
                    found.setdefault(h, f.relative_to(ROOT).as_posix())
        self.assertEqual(found, {}, "sites used in the code but not on the allowed list")


if __name__ == "__main__":
    unittest.main()
