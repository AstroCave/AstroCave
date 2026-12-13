"""Updates: only a signed release is shown, the download must match it, nothing installs mid-run, and the
installed version's notes are kept for "What's new"."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import updates
from acave_api.updates import UpdateService, version_key
from acave_devices.errors import ConfigError, DeviceError

PKG = b"astrocave package bytes"
NOTES = ["* **Gain & offset** defaults per camera.", "* **HTTPS** without the internet."]


def manifest(version="0.13.99", data=PKG):
    return json.dumps({"version": version, "file": f"astrocave-{version}.tar.gz", "size": len(data),
                       "sha256": hashlib.sha256(data).hexdigest(), "released": "2026-10-27", "notes": NOTES}).encode()


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.files = {"https://x/latest.json": manifest(), "https://x/latest.json.sig": b"SIG",
                      "https://x/astrocave-0.13.99.tar.gz": PKG}
        self.why = ""
        self.u = UpdateService(self.d, "0.13.98", lambda: self.why, fetch=lambda url, limit: self.files[url],
                               verifier=lambda m, s: s == b"SIG")
        self.u.update_settings({"url": "https://x/latest.json"})

    def tearDown(self):
        self.tmp.cleanup()

    def test_signed_newer_release_is_offered_with_its_notes(self):
        st = self.u.check()
        self.assertTrue(st["available"])
        self.assertEqual((st["latest"]["version"], st["latest"]["notes"]), ("0.13.99", NOTES))
        self.assertNotIn("_manifest", st["latest"])

    def test_skipped_versions_notes_are_shown_too(self):
        m = json.loads(manifest("0.13.100"))
        m["changes"] = [{"version": "0.13.100", "notes": ["* a"]}, {"version": "0.13.99", "notes": ["* b"]},
                        {"version": "0.13.98", "notes": ["* old"]}]
        self.files["https://x/latest.json"] = json.dumps(m).encode()
        notes = self.u.check()["latest"]["notes"]
        self.assertEqual(notes, ["### 0.13.100", "* a", "### 0.13.99", "* b"])   # not 0.13.98, installed here

    def test_unsigned_or_older_is_not(self):
        self.files["https://x/latest.json.sig"] = b"forged"
        st = self.u.check()
        self.assertFalse(st["available"])
        self.assertIn("not signed", st["error"])
        self.files["https://x/latest.json.sig"] = b"SIG"
        self.files["https://x/latest.json"] = manifest("0.13.97")
        self.assertFalse(self.u.check()["available"])                  # never a downgrade
        self.assertGreater(version_key("0.13.100"), version_key("0.13.99"))

    def test_install_waits_for_a_quiet_rig_then_hands_over(self):
        self.u.check()
        self.why = "park the mount first"
        with self.assertRaises(DeviceError):
            self.u.install("0.13.99")
        self.assertFalse((self.d / "update.proposed").exists())
        self.why = ""
        told = []
        self.u.before_install = lambda: told.append((self.d / "update.proposed").exists())
        st = self.u.install("0.13.99")
        self.assertEqual(told, [False])                                 # told before the root side takes over
        self.assertEqual(st["state"], "installing")
        self.assertEqual(json.loads((self.d / "update.proposed").read_text()), {"version": "0.13.99"})
        self.assertEqual((self.d / "updates/astrocave-0.13.99.tar.gz").read_bytes(), PKG)
        self.assertEqual((self.d / "updates/latest.json.sig").read_bytes(), b"SIG")

    def test_a_second_install_while_one_runs_is_refused(self):
        # the rig refuses a second install
        # itself, whoever asks, instead of downloading again over the package the installer is using
        self.u.check()
        self.u.installer_running = lambda: None
        self.u.install("0.13.99")
        pkg = self.d / "updates/astrocave-0.13.99.tar.gz"
        before = pkg.stat().st_mtime_ns
        with self.assertRaises(DeviceError) as e:
            self.u.install("0.13.99")
        self.assertIn("already running", str(e.exception))
        self.assertEqual(pkg.stat().st_mtime_ns, before)                # the package was not touched
        (self.d / "update.proposed").unlink()                           # the root side took the request ...
        self.u.installer_running = lambda: True                         # ... and its installer is still running
        with self.assertRaises(DeviceError):
            self.u.install("0.13.99")

    def test_a_refused_install_is_not_shown_as_installing(self):
        """The root side refusing to start the installer must not leave the page saying "installing"."""
        self.u.check()
        self.u.install("0.13.99")
        (self.d / "update.proposed").unlink()                            # the root side took the request...
        (self.d / "update.json").write_text(json.dumps({"ok": False, "version": "0.13.99",
                                                        "message": "the installer did not start: ..."}))
        st = self.u.status()
        self.assertEqual(st["state"], "idle")                            # ...and refused: say so
        self.assertIn("did not start", st["result"]["message"])

    def test_a_tampered_download_is_refused(self):
        self.u.check()
        self.files["https://x/astrocave-0.13.99.tar.gz"] = b"something else"
        with self.assertRaises(DeviceError):
            self.u.install("0.13.99")
        self.assertFalse((self.d / "update.proposed").exists())
        with self.assertRaises(ConfigError):
            self.u.install("0.14.0")                                     # not the offered version

    def test_a_large_package_streams_to_disk_over_http(self):
        """A 241 MB package (with the music) was refused at 200 MB, and the Pi held it all in memory."""
        import http.server
        import threading
        big = bytes(range(256)) * (3 * 1024 * 1024 // 256 + 7)          # just over 3 MB: several 1 MB pieces
        root = self.d / "www"
        root.mkdir()
        (root / "astrocave-0.13.99.tar.gz").write_bytes(big)
        handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(root), **k)  # noqa: E731
        http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        base = f"http://127.0.0.1:{srv.server_port}/"
        files = {base + "latest.json": manifest(data=big), base + "latest.json.sig": b"SIG"}
        u = UpdateService(self.d, "0.13.98", lambda: "", fetch=lambda url, limit: files[url],
                          verifier=lambda m, s: s == b"SIG", save=updates._save)
        u.update_settings({"url": base + "latest.json"})
        u.check()
        self.assertEqual(u.install("0.13.99")["state"], "installing")
        self.assertEqual((self.d / "updates/astrocave-0.13.99.tar.gz").read_bytes(), big)
        self.assertEqual(list((self.d / "updates").glob("*.part")), [])
        # a server sending more than the signed size is cut off, and nothing half-written stays behind
        (root / "astrocave-0.13.99.tar.gz").write_bytes(big + b"x" * (2 * 1024 * 1024))
        (self.d / "update.proposed").unlink()
        u.state = "idle"   # the first install is over (a second one while it runs is refused, tested above)
        with self.assertRaises(DeviceError):
            u.install("0.13.99")
        self.assertEqual(sorted(p.name for p in (self.d / "updates").glob("astrocave-*")), [])

    def test_the_limit_holds_this_release(self):
        self.assertGreater(updates.MAX_PACKAGE, 300 * 1024 * 1024)

    def test_whats_new_after_the_update(self):
        self.u.check()
        self.u.install("0.13.99")
        after = UpdateService(self.d, "0.13.99")                         # the service restarted on the new version
        self.assertEqual(after.status()["whats_new"], NOTES)
        self.assertEqual(UpdateService(self.d, "0.13.98").status()["whats_new"], [])
        (self.d / "updates/installed.json").write_text(json.dumps({"version": "0.14.0", "notes": ["* x"]}))
        self.assertEqual(UpdateService(self.d, "0.14.0").status()["whats_new"], ["* x"])   # from install.sh

    def test_settings_are_checked(self):
        for bad in ({"url": "ftp://x/latest.json"}, {"check_hours": 0}, {"colour": "red"}):
            with self.assertRaises(ConfigError):
                self.u.update_settings(bad)


@unittest.skipIf(shutil.which("openssl") is None, "openssl not installed")
class SignatureTests(unittest.TestCase):
    def test_real_ed25519_signature(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            key, pub = d / "k.pem", d / "p.pem"
            if subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", str(key)],
                              capture_output=True, check=False).returncode:
                self.skipTest("this openssl has no Ed25519")
            subprocess.run(["openssl", "pkey", "-in", str(key), "-pubout", "-out", str(pub)], check=True)
            m = manifest()
            (d / "m").write_bytes(m)
            subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", str(key), "-rawin", "-in", str(d / "m"),
                            "-out", str(d / "s")], check=True)
            sig = (d / "s").read_bytes()
            self.assertTrue(updates.verify(m, sig, pub))
            self.assertFalse(updates.verify(m.replace(b"0.13.99", b"0.13.98"), sig, pub))   # any change breaks it
            self.assertFalse(updates.verify(m, sig, updates.PUBKEY))      # another key (AstroCave's) refuses it


if __name__ == "__main__":
    unittest.main()


class StoppedInstall(unittest.TestCase):
    """A rig must not say "installing" all day after install.sh has stopped."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.now = [1_800_000_000.0]
        self.u = UpdateService(self.d, "0.13.368", clock=lambda: self.now[0])
        self.running = [False]
        self.u.installer_running = lambda: self.running[0]
        self.u.state = "installing"
        import time as _t
        utc = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(self.now[0]))
        (self.d / "update.json").write_text(json.dumps({"ok": True, "message": "installing 0.13.369",
                                                        "version": "0.13.369", "utc": utc}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_still_installing_right_after_the_start(self):
        self.now[0] += 60
        self.assertEqual(self.u.status()["state"], "installing")

    def test_still_installing_while_the_installer_runs(self):
        self.now[0] += 3 * 3600
        self.running[0] = True
        self.assertEqual(self.u.status()["state"], "installing")

    def test_stopped_installer_goes_idle_with_a_reason(self):
        self.now[0] += 11 * 60
        st = self.u.status()
        self.assertEqual(st["state"], "idle")
        self.assertIn("did not finish", st["error"])
        self.assertIn("0.13.369", st["error"])

    def test_cannot_see_processes_keeps_installing(self):
        self.now[0] += 3 * 3600
        self.running[0] = None
        self.assertEqual(self.u.status()["state"], "installing")
