"""The music pack: fetched once from beside the releases, then only what is new; every file checked
against the signed list; pieces no longer listed removed; the list itself written last."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.musicpack import MusicPack
from acave_devices.errors import DeviceError

BASE = "http://mac:8765/"


def manifest(files: dict[str, bytes]) -> bytes:
    return json.dumps({"files": {n: {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                                 for n, b in files.items()}}).encode()


class MusicPackTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.asked: list[str] = []
        self.set_pack({"01.m4a": b"piano one", "02.m4a": b"piano two",
                       "music.json": json.dumps([{"file": "01.m4a", "seconds": 300}, {"file": "02.m4a", "seconds": 240}]).encode()})
        self.m = MusicPack(self.d, lambda: BASE + "latest.json", fetch=self.fetch, verifier=lambda m, s: s == b"SIG")

    def set_pack(self, files, sig=b"SIG"):
        self.served = {BASE + "music/" + n: b for n, b in files.items()}
        self.served[BASE + "music/music-manifest.json"] = manifest(files)
        self.served[BASE + "music/music-manifest.json.sig"] = sig

    def fetch(self, url, limit):
        self.asked.append(url.rsplit("/", 1)[-1])
        if url not in self.served:
            raise OSError("404")
        return self.served[url]

    def pieces(self):
        return sorted(p.name for p in (self.d / "music").iterdir())

    def test_first_sync_then_only_what_changed(self):
        st = self.m.sync()
        self.assertEqual((st["pieces"], st["hours"]), (2, 0.15))
        self.assertEqual(self.pieces(), ["01.m4a", "02.m4a", "music.json"])
        self.assertEqual(self.asked[-1], "music.json")                       # the list last
        self.asked.clear()
        self.m.sync()                                                        # nothing new: only the manifest
        self.assertEqual(self.asked, ["music-manifest.json", "music-manifest.json.sig"])
        self.set_pack({"01.m4a": b"piano one", "03.m4a": b"piano three",
                       "music.json": json.dumps([{"file": "01.m4a", "seconds": 300}, {"file": "03.m4a", "seconds": 200}]).encode()})
        self.asked.clear()
        self.m.sync()
        self.assertEqual(self.asked[2:], ["03.m4a", "music.json"])           # the new piece and the list, nothing else
        self.assertEqual(self.pieces(), ["01.m4a", "03.m4a", "music.json"])  # 02 is gone
        self.assertEqual(self.m.path("03.m4a").read_bytes(), b"piano three")

    def test_an_unsigned_or_tampered_pack_changes_nothing(self):
        self.m.sync()
        good = self.pieces()
        self.set_pack({"01.m4a": b"other", "music.json": b"[]"}, sig=b"forged")
        with self.assertRaises(DeviceError):
            self.m.sync()
        self.assertEqual(self.pieces(), good)
        self.set_pack({"01.m4a": b"piano one", "02.m4a": b"piano two!", "music.json": b"[]"})
        self.served[BASE + "music/02.m4a"] = b"piano tw0!"                   # not what the list says
        with self.assertRaises(DeviceError):
            self.m.sync()
        self.assertEqual(self.m.path("02.m4a").read_bytes(), b"piano two")   # the old one stays
        self.assertNotIn("02.m4a.part", self.pieces())
        self.assertIn("02.m4a", self.m.status()["error"])

    def test_only_its_own_names(self):
        self.set_pack({"../etc.m4a": b"x", "music.json": b"[]"})
        with self.assertRaises(DeviceError):
            self.m.sync()
        self.assertIsNone(self.m.path("../app.py"))
        self.assertIsNone(self.m.path("01.mp3"))

    def test_kept_files_are_not_hashed_again(self):
        self.m.sync()
        (self.d / "music-index.json").unlink()                               # an index lost: checked once, not refetched
        self.asked.clear()
        self.m.sync()
        self.assertEqual(self.asked, ["music-manifest.json", "music-manifest.json.sig"])

    def test_no_update_address_says_so(self):
        from acave_devices.errors import ConfigError
        m = MusicPack(self.d, lambda: "", fetch=self.fetch)
        with self.assertRaises(ConfigError):
            m.sync()


if __name__ == "__main__":
    unittest.main()
