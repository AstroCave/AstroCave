"""Settings export/import between rigs (acave_api/settingsxfer.py)."""
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import settingsxfer as sx


def rig(tmp: Path) -> Path:
    s = tmp / "state"
    (s / "remote").mkdir(parents=True)
    (s / "optics.json").write_text('{"main_focal_mm": 346.8}')
    (s / "wheel.json").write_text('{"names": ["LPro", "AntT", "UV/IR", "Dark", "Raw"]}')
    (s / "remote" / "settings.json").write_text('{"enabled": true, "kind": "ftp", "host": "192.168.1.10"}')
    (s / "remote" / "rsync.secret").write_text("hunter2\n")                       # the NAS password
    (s / "remote" / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\n")
    (s / "spacetrack.json").write_text('{"user": "x", "password": "y"}')
    (s / "auth.json").write_text('{"token": "abc"}')
    (s / ".claude.json").write_text("{}")
    (s / "transients.json").write_text('{"jobs": []}')
    (s / "gallery-cache").mkdir(); (s / "gallery-cache" / "big.jpg").write_bytes(b"x" * 100)
    (s / "horizons").mkdir(); (s / "horizons" / "summer.json").write_text("[]")
    (s / "roof").mkdir(); (s / "roof" / "settings.json").write_text('{"enabled": true}')
    (s / "roof" / "password").write_text("roofpw-1"); (s / "roof" / "stop-password").write_text("shellypw-2")
    (s / ".PHDGuidingV2").write_text("/profile/1/name\t3\tpier1\n")
    (s / "sky-site.json").write_text('{"name": "SkySite", "api_key": "secret123"}')   # a key slipped in
    (s / "mount-park.json").write_text(json.dumps({"current": "ZWO AM5/AM5", "mounts": {"ZWO AM5/AM5": {
        "position": {"ha_hours": -11.93558, "dec_deg": 42.0411, "pier_side": "PIER_EAST", "alt_deg": -1.92,
                     "az_deg": 0.72, "saved_utc": "2026-10-28T16:20:56Z"}, "parked": True}}, "unclaimed": None}))
    etc = tmp / "etc"; etc.mkdir()
    (etc / "api.toml").write_text("[dew]\n")
    return s


class Export(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data, self.man = sx.export(rig(self.tmp), self.tmp / "etc", version="0.13.230", host="pier1")
        with tarfile.open(fileobj=io.BytesIO(self.data), mode="r:gz") as t:
            self.names = t.getnames()

    def test_settings_go_in(self):
        for n in ("state/optics.json", "state/wheel.json", "state/remote/settings.json", "state/horizons/summer.json",
                  "state/.PHDGuidingV2", "state/mount-park.json", "etc/api.toml", "manifest.json"):
            self.assertIn(n, self.names)

    def test_no_secrets_jobs_or_caches(self):
        joined = " ".join(self.names)
        for bad in ("rsync.secret", "id_ed25519", "spacetrack", "auth.json", ".claude", "transients",
                    "gallery-cache"):
            self.assertNotIn(bad, joined)
        self.assertNotIn(b"hunter2", self.data)

    def test_plain_text_password_files_are_skipped(self):   # e.g. the roof's password files
        self.assertIn("state/roof/settings.json", self.names)
        for bad in ("state/roof/password", "state/roof/stop-password"):
            self.assertNotIn(bad, self.names)
        self.assertNotIn(b"roofpw-1", self.data)
        self.assertNotIn(b"shellypw-2", self.data)

    def test_a_json_file_holding_a_key_is_skipped(self):
        self.assertNotIn("state/sky-site.json", self.names)
        self.assertTrue(any("sky-site.json" in s for s in self.man["skipped"]))


class Import(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data, _ = sx.export(rig(self.tmp), self.tmp / "etc", host="pier1")
        self.new = self.tmp / "new"; self.new.mkdir()
        (self.new / "optics.json").write_text('{"main_focal_mm": 1092.8}')

    def test_settings_arrive_and_the_old_ones_are_saved(self):
        r = sx.import_bundle(self.new, self.data)
        self.assertEqual(json.loads((self.new / "optics.json").read_text())["main_focal_mm"], 346.8)
        self.assertTrue((self.new / r["backup"]).is_file())
        with tarfile.open(self.new / r["backup"]) as t:
            self.assertIn(b"1092.8", t.extractfile("state/optics.json").read())
        self.assertTrue((self.new / "settings.proposed").is_file())        # the root helper finishes it

    def test_remote_storage_arrives_switched_off(self):
        r = sx.import_bundle(self.new, self.data)
        self.assertFalse(json.loads((self.new / "remote" / "settings.json").read_text())["enabled"])
        self.assertTrue(any("password" in n for n in r["notes"]))

    def test_the_park_position_arrives_unclaimed(self):
        sx.import_bundle(self.new, self.data)
        park = json.loads((self.new / "mount-park.json").read_text())
        self.assertEqual(park["mounts"], {})
        self.assertAlmostEqual(park["unclaimed"]["position"]["dec_deg"], 42.0411)

    def test_a_rig_with_its_own_park_position_keeps_it(self):
        own = {"current": "ZWO AM5/AM5", "mounts": {"ZWO AM5/AM5": {"position": {"ha_hours": 1}, "parked": True}},
               "unclaimed": None}
        (self.new / "mount-park.json").write_text(json.dumps(own))
        r = sx.import_bundle(self.new, self.data)
        self.assertEqual(json.loads((self.new / "mount-park.json").read_text()), own)
        self.assertTrue(any("has its own" in n for n in r["notes"]))

    def test_phd2_profile_waits_for_the_root_helper(self):
        sx.import_bundle(self.new, self.data)
        self.assertFalse((self.new / ".PHDGuidingV2").exists())
        self.assertTrue((self.new / "settings-etc.proposed" / "phd2" / ".PHDGuidingV2").is_file())
        r = sx.apply_etc(self.new, self.tmp / "etc")
        self.assertIn(".PHDGuidingV2", r["etc"])
        self.assertIn("pier1", (self.new / ".PHDGuidingV2").read_text())

    def test_etc_files_only_when_asked_and_the_old_ones_kept(self):
        r = sx.import_bundle(self.new, self.data)
        self.assertEqual(r["etc"], [])
        etc = self.tmp / "etc2"; etc.mkdir(); (etc / "api.toml").write_text("old\n")
        r = sx.import_bundle(self.new, self.data, include_etc=True)
        self.assertEqual(r["etc"], ["api.toml"])
        sx.apply_etc(self.new, etc)
        self.assertEqual((etc / "api.toml").read_text(), "[dew]\n")
        self.assertEqual([p.read_text() for p in etc.glob("api.toml.before-import-*")], ["old\n"])

    def test_foreign_or_hostile_archives_are_refused(self):
        with self.assertRaises(ValueError):
            sx.import_bundle(self.new, b"not a tar")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            for name, blob in (("manifest.json", json.dumps({"format": 1}).encode()),
                               ("state/../../etc/passwd", b"x"), ("state/auth.json", b'{"token": "t"}'),
                               ("state/optics.json", b'{"main_focal_mm": 500}')):
                info = tarfile.TarInfo(name); info.size = len(blob); t.addfile(info, io.BytesIO(blob))
        r = sx.import_bundle(self.new, buf.getvalue())
        self.assertEqual(r["imported"], ["optics.json"])
        self.assertFalse((self.new / "auth.json").exists())
        self.assertFalse((self.tmp / "etc" / "passwd").exists())


if __name__ == "__main__":
    unittest.main()
