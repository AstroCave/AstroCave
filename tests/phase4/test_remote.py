"""Remote image storage: copies checked, never twice, nothing deleted before its copy is verified."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.remote import RemoteStorage
from acave_devices.errors import ConfigError


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.data, self.state, self.dest = t / "data", t / "state", t / "nas"
        for d in (self.data, self.state, self.dest):
            d.mkdir()
        self.now = time.time() + 3600   # every file "settled"
        self.r = RemoteStorage(self.data, self.state, clock=lambda: self.now)

    def tearDown(self):
        self.tmp.cleanup()

    def frame(self, rel, body=b"x" * 1000):
        p = self.data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
        return p


class Folder(Base):
    def setUp(self):
        super().setUp()
        self.mounted = True
        self.r.is_mount = lambda p: self.mounted
        self.r.update_settings({"enabled": True, "kind": "folder", "path": str(self.dest)})

    def test_copies_checks_and_never_twice(self):
        self.frame("Autorun/Light/NGC 1499/Light_1.fit")
        self.frame("Stacked/stack.fit")
        self.frame("Preview/not-this.fit")                       # not one of the chosen folders
        self.frame(".incoming/half-written.fits")
        self.assertEqual(self.r.sync_once(), 2)
        self.assertEqual((self.dest / "Autorun/Light/NGC 1499/Light_1.fit").read_bytes(), b"x" * 1000)
        self.assertFalse((self.dest / "Preview").exists())
        self.assertEqual(self.r.sync_once(), 0)                  # already there
        self.frame("Autorun/Light/NGC 1499/Light_1.fit", b"y" * 1200)   # changed: copied again
        self.assertEqual(self.r.sync_once(), 1)
        st = self.r.status()["state"]
        self.assertEqual(st["copied_total"], 2)
        self.assertEqual((st["run_files"], st["run_done"], st["run_bytes"], st["run_bytes_done"]), (1, 1, 1200, 1200))

    def test_daily_audit_records_and_reports_always_go_and_stay(self):
        """The day records are backed up: Activity and Reports are copied whatever folders are
        chosen, and never deleted from the rig (a rig set to "after copy" deletes everything else once copied)."""
        self.r.update_settings({"keep_local": "after_copy", "folders": ["Autorun"]})
        day = self.frame("Activity/2026/12/2026-12-01.jsonl")
        rep = self.frame("Reports/Nights/Night-2026-12-01.html")
        light = self.frame("Autorun/Light/a.fit")
        self.assertEqual(self.r.sync_once(), 3)
        self.assertTrue((self.dest / "Activity/2026/12/2026-12-01.jsonl").exists())
        self.assertTrue((self.dest / "Reports/Nights/Night-2026-12-01.html").exists())
        self.assertTrue(day.exists() and rep.exists())
        self.assertFalse(light.exists())
        self.frame("Activity/2026/12/2026-12-01.jsonl", b"z" * 1500)   # the day goes on: copied again
        self.assertEqual(self.r.sync_once(), 1)
        self.assertEqual((self.dest / "Activity/2026/12/2026-12-01.jsonl").stat().st_size, 1500)

    def test_new_files_wait_until_written(self):
        self.now = time.time()
        self.frame("Autorun/Light/new.fit")
        self.assertEqual(self.r.sync_once(), 0)

    def test_unmounted_drive_writes_nothing(self):
        self.mounted = False
        self.frame("Autorun/Light/a.fit")
        self.assertEqual(self.r.sync_once(), 0)
        self.assertEqual(list(self.dest.iterdir()), [])
        st = self.r.status()
        self.assertEqual(st["state"]["state"], "error")
        self.assertIn("not mounted", st["state"]["last_error"])
        self.assertFalse(st["mounted"])
        self.mounted = True                                      # plugged back in: it catches up
        self.assertEqual(self.r.sync_once(), 1)

    def test_local_copies_go_only_after_a_checked_copy(self):
        self.r.update_settings({"keep_local": "after_copy"})
        a = self.frame("Autorun/Light/a.fit")
        self.mounted = False
        self.r.sync_once()
        self.assertTrue(a.exists())                              # not copied: kept
        self.mounted = True
        self.r.sync_once()
        self.assertFalse(a.exists())
        self.assertTrue((self.dest / "Autorun/Light/a.fit").exists())
        self.assertEqual(self.r.status()["state"]["deleted_local"], 1)

    def test_kept_some_days(self):
        self.r.update_settings({"keep_local": "after_days", "keep_days": 7})
        a = self.frame("Autorun/Light/a.fit")
        self.r.sync_once()
        self.assertTrue(a.exists())
        self.now = time.time() + 8 * 86400
        self.r.sync_once()
        self.assertFalse(a.exists())

    def test_a_folder_keeps_its_own_days(self):
        """Solar videos stay a week (Sun/ since 0.13.225); the night's lights still leave once their copy is checked."""
        self.r.update_settings({"keep_local": "after_copy", "folders": ["Autorun", "Sun"],
                                "keep_days_by_folder": {"Sun": 7}})
        light, video = self.frame("Autorun/Light/a.fit"), self.frame("Sun/2026-10-29/sun.ser")
        self.r.sync_once()
        self.assertFalse(light.exists())                         # copied and checked: gone from the Pi
        self.assertTrue(video.exists())                          # kept: 7 days
        self.assertTrue((self.dest / "Sun/2026-10-29/sun.ser").exists())
        self.now = time.time() + 8 * 86400
        self.r.sync_once()
        self.assertFalse(video.exists())
        with self.assertRaises(Exception):
            self.r.update_settings({"keep_days_by_folder": {"solar": 400}})

    def test_test_button(self):
        self.assertTrue(self.r.test()["ok"])
        self.assertFalse((self.data / "astrocave-remote-test.txt").exists())
        self.mounted = False
        self.assertFalse(self.r.test()["ok"])


class Rsync(Base):
    """The real rsync on the Pi was checked by hand; here a stand-in copies like rsync and lists differences."""

    def fake_run(self, cmd, cwd=None, input=None, timeout=None):
        self.calls.append(cmd)
        listing = next(c.split("=", 1)[1] for c in cmd if c.startswith("--files-from="))
        rels = [ln for ln in Path(listing).read_text().splitlines() if ln]
        if "-n" not in cmd:
            for rel in rels:
                out = self.dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(cwd) / rel, out)
                if rel in self.corrupt:
                    out.write_bytes(b"damaged")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        differ = [rel for rel in rels if (self.dest / rel).read_bytes() != (Path(cwd) / rel).read_bytes()]
        return subprocess.CompletedProcess(cmd, 0, "".join(f">fcs....... {r}\n" for r in differ), "")

    def setUp(self):
        super().setUp()
        self.calls, self.corrupt = [], set()
        self.r._run = self.fake_run
        self.r.update_settings({"enabled": True, "kind": "rsyncd", "host": "nas.local", "module": "astro",
                                "path": "pier1", "password": "s3cret"})

    def test_rsyncd_copies_and_a_bad_copy_is_retried(self):
        self.frame("Autorun/Light/NGC 1499/a b.fit")
        self.frame("Autorun/Light/NGC 1499/c.fit")
        self.corrupt = {"Autorun/Light/NGC 1499/c.fit"}
        self.assertEqual(self.r.sync_once(), 1)
        self.assertIn("did not match", self.r.status()["state"]["last_error"])
        cmd = self.calls[0]
        self.assertEqual(cmd[-1], "rsync://nas.local/astro/pier1/")
        self.assertTrue(any(c.startswith("--password-file=") for c in cmd))
        self.corrupt = set()
        self.assertEqual(self.r.sync_once(), 1)                  # only the bad one again
        self.assertEqual(self.r.sync_once(), 0)

    def test_password_is_private_and_never_shown(self):
        st = self.r.status()
        self.assertTrue(st["password_set"])
        self.assertNotIn("s3cret", str(st))
        self.assertEqual(os.stat(self.r.secret).st_mode & 0o777, 0o600)

    def test_ssh_destination(self):
        self.r.public_key = lambda: "ssh-ed25519 AAAA test"
        self.r.update_settings({"kind": "ssh", "user": "astro", "host": "mac.local", "path": "/Volumes/Astro"})
        self.frame("Autorun/Light/a.fit")
        self.r.sync_once()
        cmd = self.calls[-1]
        self.assertEqual(cmd[-1], "astro@mac.local:/Volumes/Astro/")
        e = cmd[cmd.index("-e") + 1]
        self.assertIn("BatchMode=yes", e)
        self.assertIn(str(self.r.key), e)


class Sftp(Base):
    def test_sizes_are_checked(self):
        self.r.public_key = lambda: "ssh-ed25519 AAAA test"
        self.r.update_settings({"enabled": True, "kind": "sftp", "user": "astro", "host": "pc", "path": "/D/astro"})
        a = self.frame("Autorun/Light/NGC 1499/a.fit", b"x" * 1000)
        self.frame("Autorun/Light/NGC 1499/b.fit", b"x" * 2000)
        seen = {}

        def run(cmd, input=None, **kw):
            seen["cmd"], seen["batch"] = cmd, input
            out = ("-rw-r--r--    1 astro    astro        1000 Oct 24 21:13 /D/astro/Autorun/Light/NGC 1499/a.fit\n"
                   "-rw-r--r--    1 astro    astro         999 Oct 24 21:13 /D/astro/Autorun/Light/NGC 1499/b.fit\n")
            return subprocess.CompletedProcess(cmd, 0, out, "")
        self.r._run = run
        self.assertEqual(self.r.sync_once(), 1)                  # b arrived short: not recorded
        self.assertIn(f'put "{a}" "/D/astro/Autorun/Light/NGC 1499/a.fit"', seen["batch"])
        self.assertIn('-mkdir "/D/astro/Autorun/Light/NGC 1499"', seen["batch"])
        self.assertIn("-P", seen["cmd"])
        self.assertEqual(seen["cmd"][-1], "astro@pc")


class FakeFTP:
    """Just enough of an FTP server: files and folders in a dict; can drop bytes to test the size check."""
    store: dict = {}
    dirs: set = set()
    short: set = set()
    logins: list = []
    watch = None

    def __init__(self, timeout=None):
        pass

    def connect(self, host, port):
        self.host = host

    def login(self, user, password):
        if password != "pw":
            import ftplib
            raise ftplib.error_perm("530 Login incorrect.")
        FakeFTP.logins.append(user)

    def voidcmd(self, cmd):
        pass

    def mkd(self, d):
        import ftplib
        if d in FakeFTP.dirs:
            raise ftplib.error_perm("550 exists")
        FakeFTP.dirs.add(d)

    def cwd(self, d):
        import ftplib
        if d != "/" and d not in FakeFTP.dirs:
            raise ftplib.error_perm("550 no such folder")

    seen: list = []   # what the status said during uploads

    def storbinary(self, cmd, f, blocksize=8192, callback=None):
        name = cmd.split(" ", 1)[1]
        data = b""
        while block := f.read(blocksize):
            data += block
            if callback:
                callback(block)
                if FakeFTP.watch:
                    FakeFTP.seen.append(dict(FakeFTP.watch.status()["state"]))
        assert "/." not in name and not name.startswith("."), name   # no hidden names
        FakeFTP.store[name] = data[:-1] if any(name.endswith(x + ".part") for x in FakeFTP.short) else data

    def size(self, name):
        return len(FakeFTP.store[name])

    def delete(self, name):
        import ftplib
        if name not in FakeFTP.store:
            raise ftplib.error_perm("550 no such file")
        del FakeFTP.store[name]

    def rename(self, a, b):
        FakeFTP.store[b] = FakeFTP.store.pop(a)

    def quit(self):
        pass

    def close(self):
        pass


class Ftp(Base):
    def setUp(self):
        super().setUp()
        FakeFTP.store, FakeFTP.dirs, FakeFTP.short, FakeFTP.logins = {}, set(), set(), []
        self.r._ftp_class = lambda cls: FakeFTP
        self.r.update_settings({"enabled": True, "kind": "ftp", "host": "192.168.1.140", "user": "admin",
                                "path": "share/astro", "password": "pw"})

    def test_uploads_renames_and_checks_the_size(self):
        self.frame("Autorun/Light/NGC 2976/a.fit", b"x" * 1000)
        self.frame("Autorun/Light/NGC 2976/b.fit", b"y" * 500)
        FakeFTP.short = {"b.fit"}
        self.assertEqual(self.r.sync_once(), 1)
        self.assertEqual(FakeFTP.store["share/astro/Autorun/Light/NGC 2976/a.fit"], b"x" * 1000)
        self.assertNotIn("share/astro/Autorun/Light/NGC 2976/b.fit", FakeFTP.store)   # short: not renamed
        self.assertIn("wrong size", self.r.status()["state"]["last_error"])
        FakeFTP.short = set()
        self.assertEqual(self.r.sync_once(), 1)
        self.assertEqual(self.r.sync_once(), 0)

    def test_solar_copies_are_renamed_on_the_nas_not_sent_again(self):
        """The old solar/ folder became Sun/, Moon/ and Other recordings on the Pi; the NAS copies follow, once."""
        self.r.update_settings({"folders": ["Autorun", "solar"], "keep_days_by_folder": {"solar": 7, "Live": 3}})
        self.frame("solar/2026-11-06/sun_a.ser", b"s" * 100)
        self.frame("solar/2026-11-02/moon_b.ser", b"m" * 50)
        self.frame("solar/2026-10-30/other_c.ser", b"o" * 20)
        self.r.clock = lambda: time.time() + 3600
        (self.r.dir / "solar-renamed").write_text("not yet")   # the old release: plain copying first
        self.assertEqual(self.r.sync_once(), 3)
        (self.r.dir / "solar-renamed").unlink()
        for rel, new in (("solar/2026-11-06/sun_a.ser", "Sun/2026-11-06/sun_a.ser"),
                         ("solar/2026-11-02/moon_b.ser", "Moon/2026-11-02/moon_b.ser"),
                         ("solar/2026-10-30/other_c.ser", "Other recordings/2026-10-30/other_c.ser")):
            (self.data / new).parent.mkdir(parents=True, exist_ok=True)
            os.rename(self.data / rel, self.data / new)          # what the Pi's own move does (times kept)
        self.assertEqual(self.r.sync_once(), 0, "renamed on the NAS, not sent again")
        self.assertEqual(FakeFTP.store["share/astro/Sun/2026-11-06/sun_a.ser"], b"s" * 100)
        self.assertIn("share/astro/Moon/2026-11-02/moon_b.ser", FakeFTP.store)
        self.assertIn("share/astro/Other recordings/2026-10-30/other_c.ser", FakeFTP.store)
        self.assertFalse([k for k in FakeFTP.store if "/solar/" in k])
        self.assertEqual(sorted(self.r.copied()), ["Moon/2026-11-02/moon_b.ser", "Other recordings/2026-10-30/other_c.ser",
                                                   "Sun/2026-11-06/sun_a.ser"])
        self.assertEqual(self.r.settings.folders, ["Autorun", "Sun", "Moon", "Other recordings"])
        self.assertEqual(self.r.settings.keep_days_by_folder, {"Sun": 7, "Moon": 7, "Other recordings": 7, "Live": 3})
        self.assertTrue((self.r.dir / "solar-renamed").exists())
        self.assertEqual(self.r.renamed_solar(), 0)                # once

    def test_progress_while_uploading(self):
        """Files, bytes, the file going now and time left, updated as each block goes (not once a batch ends)."""
        for k in range(3):
            self.frame(f"Autorun/Light/M31/{k}.fit", bytes([k]) * 200_000)
        FakeFTP.seen, FakeFTP.watch = [], self.r
        try:
            self.assertEqual(self.r.sync_once(), 3)
        finally:
            FakeFTP.watch = None
        mid = [st for st in FakeFTP.seen if st["current"].endswith("1.fit")]
        self.assertTrue(mid)
        self.assertEqual(mid[-1]["state"], "copying")
        self.assertEqual(mid[-1]["run_files"], 3)
        self.assertEqual(mid[-1]["run_done"], 1)                    # the first is counted while the second goes
        self.assertEqual(mid[-1]["copied_total"], 1)
        self.assertEqual(mid[-1]["pending"], 2)
        self.assertGreater(mid[-1]["current_pct"], 90)
        self.assertGreater(mid[-1]["run_bytes_done"], 200_000)
        self.assertEqual(mid[-1]["run_bytes"], 600_000)
        pcts = [st["run_bytes_done"] for st in FakeFTP.seen]
        self.assertEqual(pcts, sorted(pcts))                        # only goes up
        st = self.r.status()["state"]
        self.assertEqual((st["state"], st["run_done"], st["run_bytes_done"], st["current"], st["pending"],
                          st["copied_total"], st["eta_s"]), ("idle", 3, 600_000, "", 0, 3, 0))

    def test_a_failed_file_does_not_count(self):
        self.frame("Autorun/a.fit", b"x" * 1000)
        self.frame("Autorun/b.fit", b"y" * 500)
        FakeFTP.short = {"b.fit"}
        self.r.sync_once()
        st = self.r.status()["state"]
        self.assertEqual((st["run_files"], st["run_done"], st["run_bytes_done"], st["pending"]), (2, 1, 1000, 1))
        self.assertIsNone(st["eta_s"])

    def test_the_test_file_is_not_counted(self):
        self.r.test()
        st = self.r.status()["state"]
        self.assertEqual((st["run_files"], st["run_done"], st["copied_total"]), (0, 0, 0))

    def test_wrong_password_is_reported(self):
        self.r.update_settings({"password": "nope"})
        self.frame("Autorun/Light/a.fit")
        self.assertEqual(self.r.sync_once(), 0)
        self.assertIn("530", self.r.status()["state"]["last_error"])
        t = self.r.test()
        self.assertFalse(t["ok"])
        self.assertIn("Login incorrect", t["error"])

    def test_test_button(self):
        self.assertTrue(self.r.test()["ok"])
        self.assertEqual(FakeFTP.logins, ["admin"])

    def test_needs_a_folder(self):
        """An empty folder would write at the NAS's top level, where only shared folders are."""
        with self.assertRaises(ConfigError):
            self.r.update_settings({"path": ""})


class Mounts(unittest.TestCase):
    def test_real_mount(self):
        from acave_api import remote
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            p = os.path.realpath(d)
            fake = mock.mock_open(read_data=f"systemd-1 {p} autofs rw 0 0\n")
            with mock.patch("builtins.open", fake):
                self.assertFalse(remote.real_mount(d))            # only the automount: the share is away
            fake = mock.mock_open(read_data=f"systemd-1 {p} autofs rw 0 0\n//nas/astro {p} cifs rw 0 0\n")
            with mock.patch("builtins.open", fake):
                self.assertTrue(remote.real_mount(d))
        self.assertFalse(remote.real_mount("/no/such/folder"))


class Settings(Base):
    def test_checks(self):
        with self.assertRaises(ConfigError):
            self.r.update_settings({"enabled": True, "kind": "ssh", "host": "nas; rm -rf /", "user": "a"})
        with self.assertRaises(ConfigError):
            self.r.update_settings({"enabled": True, "kind": "folder", "path": "relative/path"})
        with self.assertRaises(ConfigError):
            self.r.update_settings({"folders": ["../etc"]})
        with self.assertRaises(ConfigError):
            self.r.update_settings({"bogus": 1})

    def test_test_button_with_settings_not_saved(self):
        """When Save is refused, Test must not quietly try the defaults (ssh, no host): say so plainly."""
        r = self.r.test()
        self.assertFalse(r["ok"])
        self.assertIn("Save first", r["error"])

    @unittest.skipIf(shutil.which("ssh-keygen") is None, "no ssh-keygen")
    def test_makes_its_own_key(self):
        pub = self.r.public_key()
        self.assertTrue(pub.startswith("ssh-ed25519 "))
        self.assertEqual(os.stat(self.r.key).st_mode & 0o777, 0o600)
        self.assertEqual(self.r.public_key(), pub)               # made once


if __name__ == "__main__":
    unittest.main()
