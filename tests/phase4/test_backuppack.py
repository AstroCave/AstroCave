"""The backup copies packed by the app: once a day, under the host's lock, code synced first."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _path  # noqa: F401
from acave_transients import backuppack
from acave_transients.sources import Source


class Pack(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        p = mock.patch.object(backuppack, "STATE", Path(self.d.name) / "state.json")
        p.start(); self.addCleanup(p.stop)
        self.calls = []

    def fake(self, out="end    done=3 skipped=0 failed=0 1.0 GB -> 0.5 GB", code=0):
        def run(cmd, **k):
            self.calls.append(cmd)
            return subprocess.CompletedProcess(cmd, code if cmd[0] == "ssh" else 0, out if cmd[0] == "ssh" else "", "")
        return run

    def test_roots_from_the_sources(self):
        srcs = [Source("backup backup-host", "backup", "backup@host:archive-copy/Autorun"), Source("rig", "rig", "http://rig")]
        self.assertEqual(backuppack.roots(srcs), [("backup@host", "archive-copy")])

    def test_once_a_day_under_the_lock_after_the_code(self):
        srcs = [Source("backup backup-host", "backup", "backup@host:archive-copy/Autorun")]
        lines = backuppack.run_due(srcs, say=lambda *a: None, run=self.fake(), now=1000.0)
        self.assertIn("done=3", lines[0])
        self.assertEqual(self.calls[0][0], "rsync")
        self.assertIn('flock -n "$HOME"/archive-copy/.squeeze/pack.lock', self.calls[1][-1])   # from home
        self.assertIn('pack-archive "$HOME"/archive-copy ', self.calls[1][-1])
        self.assertIn("--keep-free-gb 400", self.calls[1][-1])
        self.calls.clear()
        self.assertEqual(backuppack.run_due(srcs, run=self.fake(), now=1000.0 + 3600), [])
        self.assertEqual(self.calls, [])

    def test_a_held_lock_is_said(self):
        line = backuppack.pack_one("backup@host", "archive-copy", run=self.fake(out="", code=1))
        self.assertIn("holds the lock", line)


if __name__ == "__main__":
    unittest.main()
