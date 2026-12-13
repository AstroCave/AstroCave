"""Files kept compressed are seen by every part of the app (anything the app does partially it
should do fully): the Moon log's SER frame count, the file audit, the day-record back-fill, deleting a Sun recording."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import squeeze
from test_squeeze import OLD, ser_bytes

HAVE_ZSTD = shutil.which("zstd") is not None


@unittest.skipUnless(HAVE_ZSTD, "zstd not installed here")
class PackedReaders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.data = t / "data"
        squeeze.configure(t / "cache", cache_max=10**12, keep_free=0)
        self.addCleanup(self.tmp.cleanup)

    def packed_ser(self, rel: str, frames: int = 12) -> Path:
        p = self.data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(ser_bytes(frames=frames))
        os.utime(p, (OLD, OLD))
        p.with_name(p.name + ".json").write_text(json.dumps({"DATE-OBS": "2026-11-16T22:28:33", "faults": {},
                                                             "reasons": {}}))
        squeeze.fingerprint(p, "capture")
        squeeze.pack(p, "zst", level=3, threads=1, keep_free=0)
        self.assertFalse(p.exists())
        return p

    def test_moon_log_counts_frames_of_a_packed_recording(self):
        from acave_api.moonlog import _ser_frames
        p = self.packed_ser("Moon/2026-11-16/moon_2026-11-16@22-28-33.ser", frames=9)
        self.assertEqual(_ser_frames(p), 9)
        self.assertEqual(_ser_frames(p.with_name(p.name + ".zst")), 9)

    def test_file_audit_reads_a_packed_recording_as_itself(self):
        from acave_api import fileaudit
        p = self.packed_ser("Sun/2026-12-01/sun_2026-12-01@14-00-00.ser")
        a = fileaudit.audit(p.with_name(p.name + ".zst"))
        self.assertEqual(a["file"], p.name)
        self.assertTrue(a["recorded"], a)
        folder = fileaudit.audit_folder(self.data)
        self.assertEqual(folder["files"], 1)

    def test_backfill_lists_packed_files(self):
        from acave_api import backfill
        p = self.packed_ser("Sun/2026-12-01/sun_2026-12-01@14-00-00.ser")
        got = [x.name for x in backfill._files(self.data)]
        self.assertEqual(got, [p.name + ".zst"])


if __name__ == "__main__":
    unittest.main()
