"""Processing computers: paired with a short code from the page; each computer's key opens only what
processing needs; it reports in and gets its settings back; removing it ends its key."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.workers import CODE_S, Computers
from acave_devices.errors import ConfigError


class ComputerTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.t = 1000.0
        self.c = Computers(self.d, clock=lambda: self.t)

    def pair(self, name="processor"):
        code = self.c.start_pairing()["code"]
        return self.c.pair(code, {"name": name, "platform": "macOS 12.7 x64", "pixinsight": "1.8.9-2",
                                  "threads": 24, "memory_gb": 64})

    def test_only_a_this_computer_sign_page_is_kept(self):
        # The Sign for release page runs on the processing computer itself (127.0.0.1)
        from acave_api.workers import Computer, Computers
        cs = Computers(Path(tempfile.mkdtemp()))
        c = Computer(id="x", name="processor", key_sha256="h")
        cs._facts(c, {"sign_url": "http://127.0.0.1:59983/?t=abcdefgh12345678"})
        self.assertEqual(c.sign_url, "http://127.0.0.1:59983/?t=abcdefgh12345678")
        for bad in ("http://10.0.0.5:59983/?t=abcdefgh12345678", "javascript:alert(1)", "http://127.0.0.1:59983/x"):
            cs._facts(c, {"sign_url": bad})
            self.assertEqual(c.sign_url, "http://127.0.0.1:59983/?t=abcdefgh12345678", bad)

    def test_pairing_gives_a_key_kept_only_as_a_hash(self):
        p = self.pair()
        self.assertEqual(len(p["key"]) >= 40, True)
        raw = (self.d / "processing-computers.json").read_text()
        self.assertNotIn(p["key"], raw)                                    # only its hash is kept
        self.assertEqual(self.c.who(p["key"]).name, "processor")
        self.assertIsNone(self.c.who("not-a-key"))
        v = self.c.status()["computers"][0]
        self.assertNotIn("key_sha256", v)
        self.assertEqual((v["pixinsight"], v["threads"], v["online"]), ("1.8.9-2", 24, True))
        again = Computers(self.d, clock=lambda: self.t)                    # kept over a restart
        self.assertEqual(again.who(p["key"]).name, "processor")

    def test_a_code_is_used_once_lasts_ten_minutes_and_stands_five_wrong_tries(self):
        code = self.c.start_pairing()["code"]
        self.pair_ok = self.c.pair(code, {"name": "A"})
        with self.assertRaises(ConfigError):                               # used: gone
            self.c.pair(code, {"name": "B"})
        code = self.c.start_pairing()["code"]
        self.t += CODE_S + 1
        with self.assertRaises(ConfigError):                               # too late
            self.c.pair(code, {"name": "B"})
        code = self.c.start_pairing()["code"]
        wrong = "000000" if code != "000000" else "111111"
        for _ in range(4):
            with self.assertRaisesRegex(ConfigError, "wrong code$"):
                self.c.pair(wrong, {})
        with self.assertRaisesRegex(ConfigError, "too many"):
            self.c.pair(wrong, {})
        with self.assertRaises(ConfigError):                               # void now, even the right one
            self.c.pair(code, {})

    def test_the_key_opens_only_processing(self):
        ok = [("POST", "/api/processing/claim"), ("POST", "/api/processing/heartbeat"),
              ("POST", "/api/processing/jobs/ab12cd34ef56/progress"), ("POST", "/api/processing/jobs/ab12cd34ef56/finish"),
              ("GET", "/api/gallery"), ("GET", "/api/gallery/file"), ("GET", "/api/remote"),
              ("POST", "/api/gallery/event/upload"), ("POST", "/api/gallery/event/upload/u1/finish")]
        no = [("POST", "/api/mount/goto"), ("POST", "/api/processing/settings"), ("POST", "/api/remote/settings"),
              ("GET", "/api/processing/computers"), ("POST", "/api/processing/computers/pairing"),
              ("POST", "/api/update/install"), ("DELETE", "/api/gallery/file"), ("POST", "/api/processing/jobs")]
        for m, path in ok:
            self.assertTrue(Computers.allowed(m, path), (m, path))
        for m, path in no:
            self.assertFalse(Computers.allowed(m, path), (m, path))

    def test_heartbeat_settings_and_removal(self):
        p = self.pair()
        comp = self.c.who(p["key"])
        self.c.update(p["id"], {"presets": ["mosaic"], "destination": "both", "keep_work": True, "name": "Trashcan"})
        hb = self.c.heartbeat(comp, {"state": "working", "note": "stacking M 31", "pixinsight": "1.8.9-2"})
        self.assertEqual(hb["settings"], {"enabled": True, "presets": ["mosaic"], "destination": "both", "keep_work": True})
        self.assertEqual(hb["name"], "Trashcan")
        self.t += 600
        self.assertFalse(self.c.status()["computers"][0]["online"])         # not heard for ten minutes
        with self.assertRaises(ConfigError):
            self.c.update(p["id"], {"presets": ["planets"]})
        with self.assertRaises(ConfigError):
            self.c.update(p["id"], {"destination": "cloud"})
        self.c.remove(p["id"])
        self.assertIsNone(self.c.who(p["key"]))                             # its key ends at once


if __name__ == "__main__":
    unittest.main()
