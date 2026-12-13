"""The "NAS paused" switch, the rig's own frames for the processing computer, and the search's frame sources
(a storage server can fail; the pause lives in the app, not in hand steps)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import rigframes
from acave_api.naspause import NasPause
from acave_devices.errors import ConfigError

try:
    from fastapi.testclient import TestClient
except ImportError:  # FastAPI comes from Debian packages on the Pi; off-device it is optional
    TestClient = None

L74 = "Light_M 74_60s_Bin1_UVIR_2600MC_gain100_{}_-20C_{:04d}.fit"
D60 = "Dark_Calibration_60s_Bin1_2600MC_gain100_20261124-120000_-20C_{:04d}.fit"
D300 = "Dark_Calibration_300s_Bin1_2600MC_gain100_20261124-130000_-20C_0001.fit"


def autorun(root: Path) -> Path:
    """A small Autorun tree: M 74 on two nights (one under Transients), M 33, 60 s and 300 s darks."""
    a = root / "Autorun"
    for sub, stamp, n in (("Light/M 74", "20261117-192832", 2), ("Light/Transients/M74", "20261205-190000", 3)):
        (a / sub).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            (a / sub / L74.format(stamp, i + 1)).write_bytes(b"x" * (100 + i))
    (a / "Light/M 33").mkdir(parents=True)
    (a / "Light/M 33/Light_M 33_60s_Bin1_UVIR_2600MC_gain100_20261117-200000_-20C_0001.fit").write_bytes(b"y")
    (a / "Dark").mkdir()
    for i in range(2):
        (a / "Dark" / D60.format(i + 1)).write_bytes(b"d" * 50)
    (a / "Dark" / D300).write_bytes(b"e" * 60)
    return a


class Switch(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.p = NasPause(Path(self.d.name), clock=lambda: 1764900000.0)

    def test_off_at_first_and_a_reason_needed_both_ways(self):
        self.assertFalse(self.p.status()["paused"])
        with self.assertRaises(ConfigError):
            self.p.set({"paused": True}, "you (page)")
        st = self.p.set({"paused": True, "why": "a disk failed"}, "you (page)")
        self.assertEqual((st["paused"], st["who"], st["changed"]), (True, "you (page)", ["paused"]))
        self.assertTrue(st["utc"].endswith("Z"))
        self.assertIn("NAS paused", NasPause.journal_text(st))
        with self.assertRaises(ConfigError):
            self.p.set({"paused": False}, "you")
        again = NasPause(Path(self.d.name))   # kept on the rig
        self.assertTrue(again.status()["paused"])
        self.assertEqual(again.status()["history"][-1]["why"], "a disk failed")
        st = again.set({"paused": False, "why": "rebuilt and checked"}, "you")
        self.assertIn("NAS back in use", NasPause.journal_text(st))

    def test_backups_are_ssh_sources_only(self):
        st = self.p.set({"backups": "nas2@192.0.2.10:NAS-rescue/Autorun\n"}, "you")
        self.assertEqual(st["backups"], ["nas2@192.0.2.10:NAS-rescue/Autorun"])
        for bad in ("smb://nas/share", "-oProxyCommand=x:y", "no-colon"):
            with self.assertRaises(ConfigError):
                self.p.set({"backups": [bad]}, "you")
        with self.assertRaises(ConfigError):
            self.p.set({"keep_cache": "yes"}, "you")
        self.assertNotIn("changed", self.p.set({}, "you"), "nothing asked: nothing changed or journaled")


class RigFrames(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.root = Path(self.d.name)
        autorun(self.root)

    def test_lists_the_target_in_any_folder_and_only_its_darks(self):
        got = rigframes.listing(self.root, "M 74")
        paths = [f["path"] for f in got["files"]]
        self.assertEqual(len(paths), 5)   # "M 74" and "M74" are one object
        self.assertTrue(all(p.startswith("Light/") for p in paths))
        self.assertEqual(sorted(d["path"] for d in got["darks"]), ["Dark/" + D60.format(1), "Dark/" + D60.format(2)])
        self.assertEqual(got["files"][0]["size"], 100)
        with self.assertRaises(ValueError):
            rigframes.listing(self.root, "../etc")

    def test_paths_are_checked(self):
        ok = rigframes.resolve(self.root, "Dark/" + D300)
        self.assertEqual(ok.read_bytes(), b"e" * 60)
        (self.root / "secret.fit").write_bytes(b"s")
        (self.root / "Autorun/Light/link.fit").symlink_to(self.root / "secret.fit")
        for bad in ("../secret.fit", "Light/../../secret.fit", "/etc/passwd", "Light/link.fit", "Flat/x.fit",
                    "Light/M 74/notes.txt", "Light//x.fit", ""):
            with self.assertRaises(ValueError, msg=bad):
                rigframes.resolve(self.root, bad)
        with self.assertRaises(FileNotFoundError):
            rigframes.resolve(self.root, "Light/M 74/none.fit")

    def test_a_compressed_frame_is_listed_under_its_original_name(self):
        a = self.root / "Autorun/Light/M 74"
        packed = a / (L74.format("20261118-200000", 1) + ".zst")
        packed.write_bytes(b"zz")
        old = rigframes._squeeze
        fake = type("Sq", (), {"open_original": staticmethod(lambda p: b"ORIGINAL-BYTES"),
                               "original_size": staticmethod(lambda p: 14)})
        rigframes._squeeze = lambda: fake
        try:
            got = {f["path"]: f["size"] for f in rigframes.listing(self.root, "M 74")["files"]}
            name = "Light/M 74/" + L74.format("20261118-200000", 1)
            self.assertEqual(got[name], 14)
            p = rigframes.resolve(self.root, name)
            self.assertEqual(p.name, packed.name)
            with rigframes.open_original(p) as f:
                self.assertEqual(f.read(), b"ORIGINAL-BYTES")
        finally:
            rigframes._squeeze = old
        if rigframes._squeeze() is None:   # no squeeze on this rig: a packed file cannot be served as the original
            with self.assertRaises(FileNotFoundError):
                rigframes.open_original(packed)


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class Api(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.f.cfg.data_dir.mkdir()
        autorun(self.f.cfg.data_dir)
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_the_switch_is_set_and_journaled(self):
        self.assertFalse(self.client.get("/api/nas/pause").json()["paused"])
        r = self.client.post("/api/nas/pause", json={"paused": True})
        self.assertEqual(r.status_code, 400, r.text)
        r = self.client.post("/api/nas/pause", json={"paused": True, "why": "a disk failed",
                                                     "backups": ["nas2@10.0.0.9:NAS-rescue/Autorun"]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(self.client.get("/api/nas/pause").json()["paused"])
        text = "".join(p.read_text() for p in (self.f.cfg.data_dir / "Activity").rglob("*.jsonl"))
        self.assertIn("NAS paused: no frames read from it until it is back (a disk failed)", text)

    def test_frames_listed_and_served_read_only(self):
        got = self.client.get("/api/transients/frames", params={"target": "M 74"}).json()
        self.assertEqual(len(got["files"]), 5)
        rel = got["files"][0]["path"]
        r = self.client.get("/api/transients/frames/file", params={"path": rel})
        self.assertEqual((r.status_code, len(r.content)), (200, got["files"][0]["size"]))
        self.assertEqual(self.client.get("/api/transients/frames/file", params={"path": "../x.fit"}).status_code, 400)
        self.assertEqual(self.client.get("/api/transients/frames/file", params={"path": "Light/none.fit"}).status_code, 404)


class Sources(unittest.TestCase):
    """The Mac side: the backup and the rig copied into the cache, each night's source, sources not reached."""

    def setUp(self):
        from acave_transients import sources
        self.s = sources
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.tmp = Path(self.d.name)
        self.old_cache = sources.CACHE
        sources.CACHE = self.tmp / "frame-cache"
        self.addCleanup(lambda: setattr(sources, "CACHE", self.old_cache))
        self.backup_root = autorun(self.tmp / "backup")   # what the ssh source holds
        self.rig_data = self.tmp / "rig"
        a = self.rig_data / "Autorun"
        (a / "Light/Transients/M 74").mkdir(parents=True)
        (a / "Dark").mkdir()
        (a / "Light/Transients/M 74" / L74.format("20261117-192832", 1)).write_bytes(b"x" * 100)   # also on the backup
        (a / "Light/Transients/M 74" / L74.format("20261206-190000", 1)).write_bytes(b"n" * 77)    # only here
        (a / "Dark" / D60.format(9)).write_bytes(b"d" * 50)
        self.calls = []

    def fake_run(self, cmd, input=None, capture_output=True, text=True, timeout=None):
        """ssh python3 (the listing) and rsync (the copy), against the local 'backup' folder."""
        self.calls.append(cmd[0])
        if cmd[0] == "ssh":
            argv = ["python3", "-", *__import__("shlex").split(cmd[-1])[2:]]
            argv[2] = str(self.backup_root)
            p = subprocess.run(["python3", "-c", input, *argv[2:]], capture_output=True, text=True)
            return p
        if cmd[0] == "rsync":
            lst = Path(next(c for c in cmd if c.startswith("--files-from="))[13:]).read_text().splitlines()
            dest = Path(cmd[-1])
            for rel in lst:
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                (dest / rel).write_bytes((self.backup_root / rel).read_bytes())
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(cmd)

    def rig_get(self, path):
        import urllib.parse
        q = urllib.parse.parse_qs(urllib.parse.urlparse(path).query)
        return rigframes.listing(self.rig_data, q["target"][0])

    def rig_fetch(self, rel):
        return io.BytesIO(rigframes.resolve(self.rig_data, rel).read_bytes())

    def test_paused_backup_then_rig_without_doubles(self):
        nas_read = []
        srcs = [self.s.Source("backup nas2", "backup", "nas2@host:NAS-rescue/Autorun"), self.s.Source("rig", "rig", "http://rig")]
        g = self.s.gather("M 74", True, lambda: nas_read.append(1) or [], srcs, get=self.rig_get, fetch=self.rig_fetch,
                          run=self.fake_run)
        self.assertEqual(nas_read, [], "the NAS is never read while paused")
        self.assertEqual(g.unreachable, [])
        used = {u["name"]: u for u in g.used}
        self.assertEqual(used["backup nas2"]["frames"], 5)
        self.assertEqual(used["rig"]["frames"], 1, "a frame the backup has is not fetched again from the rig")
        fs = g.summary()
        self.assertTrue(fs["nas_paused"])
        self.assertEqual(fs["by_night"]["2026-11-17"], ["backup nas2"])
        self.assertEqual(fs["by_night"]["2026-12-06"], ["rig"])
        cache = self.s.CACHE / "backup_nas2" / "Autorun"
        self.assertTrue((cache / "Dark" / D60.format(1)).exists(), "the matching darks come with the frames")
        self.assertFalse((cache / "Dark" / D300).exists(), "darks of other exposures stay where they are")
        self.assertTrue((self.s.CACHE / "rig" / "Autorun" / "Dark" / D60.format(1)).exists(),
                        "the backup's darks serve the rig's lights of the same setup (pier1 keeps no darks)")
        self.assertTrue(all(Path(d).is_relative_to(self.s.CACHE) for d in g.folders))
        # a second run copies nothing new (same sizes)
        self.calls.clear()
        g2 = self.s.gather("M 74", True, None, srcs, get=self.rig_get, fetch=self.rig_fetch, run=self.fake_run)
        self.assertEqual(self.calls, ["ssh"], "everything cached: no rsync")
        self.assertEqual({u["name"]: u["copied_mb"] for u in g2.used}, {"backup nas2": 0, "rig": 0})
        # after the job: the lights go, the darks stay (within the size limit)
        self.s.drop(g2, "M 74")
        self.assertFalse(list(self.s.CACHE.rglob("Light_*")))
        self.assertTrue((cache / "Dark" / D60.format(1)).exists())

    def test_a_frame_packed_during_the_copy_is_fetched_under_its_new_name(self):
        """The backup's own packing can rename x.fit to x.fit.fz between the listing and the copy; the whole backup
        must not be dropped. Now: listed again, copied, no frame twice."""
        first = self.backup_root / "Light/M 74" / L74.format("20261117-192832", 1)
        rel = first.relative_to(self.backup_root)
        stale = self.s.CACHE / "backup_nas2" / "Autorun" / rel   # an older run left the unpacked name in the cache
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b"old")
        real = self.fake_run
        moved = []

        def packing(cmd, **k):
            if cmd[0] == "rsync" and not moved:
                first.rename(first.with_name(first.name + ".fz"))   # squeeze on the backup, mid-copy
                moved.append(1)
                return subprocess.CompletedProcess(cmd, 24, "", f'file has vanished: "{first}"\n')
            return real(cmd, **k)
        srcs = [self.s.Source("backup nas2", "backup", "nas2@host:NAS-rescue/Autorun")]
        g = self.s.gather("M 74", True, None, srcs, run=packing)
        self.assertEqual(g.unreachable, [])
        self.assertEqual({u["name"]: u["frames"] for u in g.used}, {"backup nas2": 5})
        self.assertTrue(stale.with_name(stale.name + ".fz").exists())
        self.assertFalse(stale.exists(), "the old name is dropped from the cache: the frame is searched once")
        self.assertEqual(self.calls.count("ssh"), 2, "listed again after the move")

    def test_a_copy_that_keeps_failing_still_lists_the_source_as_not_reached(self):
        def broken(cmd, **k):
            if cmd[0] == "rsync":
                return subprocess.CompletedProcess(cmd, 24, "", 'file has vanished: "x"\n')
            return self.fake_run(cmd, **k)
        srcs = [self.s.Source("backup nas2", "backup", "nas2@host:NAS-rescue/Autorun")]
        g = self.s.gather("M 74", True, None, srcs, run=broken)
        self.assertEqual([u["name"] for u in g.unreachable], ["backup nas2"])
        self.assertEqual(self.calls.count("ssh"), self.s.COPY_TRIES)

    def test_a_source_away_is_listed_and_the_others_used(self):
        def away(cmd, **k):
            return subprocess.CompletedProcess(cmd, 255, "", "ssh: connect to host nas2 port 22: No route to host\n")
        srcs = [self.s.Source("backup nas2", "backup", "nas2@host:x"), self.s.Source("rig", "rig", "http://rig")]
        g = self.s.gather("M 74", True, None, srcs, get=self.rig_get, fetch=self.rig_fetch, run=away)
        self.assertEqual([u["name"] for u in g.unreachable], ["backup nas2"])
        self.assertIn("No route to host", g.unreachable[0]["why"])
        self.assertEqual({u["name"]: u["frames"] for u in g.used}, {"rig": 2})
        self.assertIn("not reached: backup nas2", g.text())

    def test_nas_in_use_skips_the_backup_and_a_bad_listing_never_writes_outside(self):
        nas = self.tmp / "nas" / "M 74"
        nas.mkdir(parents=True)
        (nas / L74.format("20261117-192832", 1)).write_bytes(b"x")
        srcs = [self.s.Source("backup nas2", "backup", "nas2@host:x"), self.s.Source("rig", "rig", "http://rig")]
        g = self.s.gather("M 74", False, lambda: [nas], srcs, get=self.rig_get, fetch=self.rig_fetch, run=self.fake_run)
        self.assertNotIn("ssh", self.calls)
        self.assertEqual({u["name"]: u["frames"] for u in g.used}, {"NAS": 1, "rig": 1})
        self.assertEqual(self.s.clean_listing([{"path": "Light/../../x.fit", "size": 1}, {"path": "/etc/x.fit", "size": 1},
                                               {"path": "Light/M 74/a.fit", "size": 3}]), [{"path": "Light/M 74/a.fit", "size": 3}])

    def test_sources_from_the_switch_and_rig_json(self):
        conf = self.tmp / "rig.json"
        conf.write_text(json.dumps({"frame_backups": [{"name": "backup nas2", "ssh": "nas2@h:NAS-rescue/Autorun"}]}))
        old = os.environ.pop("ACAVE_FRAME_BACKUPS", None)
        try:
            got = self.s.from_settings({"backups": ["u@a:path", "u@a:path"], "rig_frames": True}, conf, "http://rig")
            self.assertEqual([(x.name, x.kind) for x in got], [("backup u@a", "backup"), ("backup nas2", "backup"), ("rig", "rig")])
            self.assertEqual([x.kind for x in self.s.from_settings({"rig_frames": False}, self.tmp / "none.json", "http://rig")], [])
        finally:
            if old is not None:
                os.environ["ACAVE_FRAME_BACKUPS"] = old


class ServicePause(unittest.TestCase):
    """The service: the switch read each loop; while paused no NAS look, no mount, no archive checks."""

    def setUp(self):
        from acave_transients import service
        self.s = service
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def test_paused_means_no_mount_and_no_archive_jobs(self):
        old = (self.s.ROOTS, self.s.subprocess.run)
        ran = []
        self.s.ROOTS = [Path(self.d.name) / "not-mounted"]
        self.s.subprocess.run = lambda *a, **k: ran.append(a)
        try:
            self.assertTrue(self.s.archive_ready(paused=True))
            self.assertEqual(ran, [], "no osascript mount while paused")
        finally:
            self.s.ROOTS, self.s.subprocess.run = old
        self.assertNotIn("archive", self.s.kinds(paused=True))
        self.assertIn("archive", self.s.kinds(paused=False))
        self.assertTrue(self.s.is_paused(None), "not known: the NAS is left alone")

    def test_a_paused_job_never_looks_at_the_nas(self):
        calls, looked = [], []

        def api(path, body=None, timeout=120):
            calls.append((path, body))
            if path == "/api/nas/pause":
                return {"paused": True, "why": "disk", "who": "you", "utc": "2026-12-05T12:00:00Z", "rig_frames": True}
            if path.startswith("/api/transients/frames"):
                return {"files": [], "darks": []}
            return {}
        old = (self.s.api, self.s.nas_look, self.s.folders_for)
        self.s.api = api
        self.s.nas_look = lambda t: looked.append(t) or ([], "")
        self.s.folders_for = lambda t, roots=None: looked.append(t) or []
        env = os.environ.pop("ACAVE_FRAME_BACKUPS", None)
        conf = os.environ.get("ACAVE_RIG_CONF")
        os.environ["ACAVE_RIG_CONF"] = str(Path(self.d.name) / "no-rig.json")   # no backups from this Mac's rig.json
        try:
            self.s.run_job({"id": "j9", "token": "t", "kind": "search", "frames_target": "M 74", "object": "M 74"})
        finally:
            self.s.api, self.s.nas_look, self.s.folders_for = old
            os.environ.pop("ACAVE_RIG_CONF", None)
            if conf is not None:
                os.environ["ACAVE_RIG_CONF"] = conf
            if env is not None:
                os.environ["ACAVE_FRAME_BACKUPS"] = env
        self.assertEqual(looked, [])
        fin = [b for p, b in calls if p.endswith("/j9/finish")]
        self.assertEqual(len(fin), 1)
        self.assertIn("no frames of M 74", fin[0]["error"])
        self.assertIn("the NAS is paused", fin[0]["error"])

    def test_the_report_says_where_each_night_came_from(self):
        from acave_transients import search_report
        fs = {"nas_paused": True, "by_night": {"2026-11-17": ["backup nas2"]},
              "sources": [{"name": "backup nas2", "frames": 7, "nights": ["2026-11-17"], "copied_mb": 360.0}],
              "unreachable": [{"name": "rig", "why": "timed out"}]}
        note = search_report.sources_note({"frame_sources": fs})
        self.assertIn("backup nas2: 7 frames, 1 night (360 MB copied)", note)
        self.assertIn("The NAS was paused", note)
        self.assertIn("Not reached:</b> rig (timed out)", note)
        html = self.s.sources_html(fs)
        self.assertIn("2026-11-17: backup nas2", html)
        self.assertIn("rig: timed out", html)


if __name__ == "__main__":
    unittest.main()


class LocalBackup(unittest.TestCase):
    """The backup computer holds the backup copy and searches too: the copy is listed in place and linked, not copied
    over ssh; removing the cached links never touches the copy."""

    def test_local_copy_linked(self):
        import os
        import subprocess
        import tempfile
        from pathlib import Path
        from unittest import mock
        from acave_transients import sources
        self.assertTrue(sources.is_local("nas2@127.0.0.1"))
        self.assertFalse(sources.is_local("nas2@192.0.2.77"))      # TEST-NET: never this computer
        with tempfile.TemporaryDirectory() as t:
            home = Path(t) / "home"
            copy = home / "NAS-rescue" / "Autorun"
            (copy / "Light" / "M 33").mkdir(parents=True); (copy / "Dark").mkdir()
            light = copy / "Light" / "M 33" / "Light_M 33_180s_Bin1_UVIR_2600MC_gain100_20261101-185448_-19.6C_0001.fit"
            light.write_bytes(b"x" * 2880)
            dark = copy / "Dark" / "Dark_180s_Bin1_2600MC_gain100_20261031-222447_-19.5C_0001.fit"
            dark.write_bytes(b"d" * 2880)
            src = sources.Source("backup nas2@127.0.0.1", "backup", "nas2@127.0.0.1:NAS-rescue/Autorun")
            calls = []

            def run(cmd, **kw):
                calls.append(cmd)
                return subprocess.run(cmd, **kw)
            with mock.patch.object(sources, "CACHE", Path(t) / "cache"), mock.patch.object(Path, "home", lambda: home):
                g = sources.gather("M 33", True, None, [src], run=run)
                self.assertFalse(g.unreachable, g.unreachable)
                self.assertFalse(any("ssh" in c[0] or "rsync" in c[0] for c in calls), calls)
                cached = src.cache_root() / "Light" / "M 33" / light.name
                self.assertTrue(cached.exists())
                self.assertEqual(os.stat(cached).st_ino, os.stat(light).st_ino)     # a link, no space used
                sources.drop(g, "M 33")
                self.assertFalse(cached.exists())
                self.assertTrue(light.exists())                                    # the copy itself untouched
                self.assertTrue(dark.exists())
