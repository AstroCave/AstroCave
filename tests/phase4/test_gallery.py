"""The gallery: what is listed, from where, and that nothing outside the data folders can be reached."""
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from PIL import Image

from acave_api import gallery


class PathTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        (self.d / "data" / "Autorun" / "Light").mkdir(parents=True)
        (self.d / "secret.txt").write_text("no")

    def test_only_paths_inside_the_data_folders(self):
        for bad in ("", "/etc/passwd", "../secret.txt", "Autorun/../../secret.txt", "state/x", ".incoming/a.fits",
                    "Autorun/.hidden"):
            with self.assertRaises(ValueError, msg=bad):
                gallery.local_path(self.d / "data", bad)
        self.assertEqual(gallery.clean_rel("/Autorun/Light/"), "Autorun/Light")

    def test_a_link_out_of_a_data_folder_is_refused(self):
        os.symlink(self.d / "secret.txt", self.d / "data" / "Autorun" / "Light" / "out.fits")
        with self.assertRaises(ValueError):
            gallery.local_path(self.d / "data", "Autorun/Light/out.fits")

    def test_a_data_folder_that_is_itself_a_link_is_fine(self):
        """The solar folder can be a link to the USB stick."""
        usb = self.d / "usb" / "solar"
        usb.mkdir(parents=True)
        (usb / "sun.ser").write_bytes(b"x")
        os.symlink(usb, self.d / "data" / "solar")
        self.assertTrue(gallery.local_path(self.d / "data", "solar/sun.ser").is_file())


class ListingTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.data, self.state = self.d / "data", self.d / "state"
        light = self.data / "Autorun" / "Light" / "HCG 92"
        light.mkdir(parents=True)
        (light / "Light_1.fit").write_bytes(b"x" * 10)
        os.utime(light / "Light_1.fit", (1000, 1000))
        self.copied = {"Autorun/Light/HCG 92/Light_1.fit": {"size": 10, "mtime": 1000},     # on both
                       "Autorun/Light/HCG 92/Light_0.fit": {"size": 52, "mtime": 900},      # moved to the NAS
                       "Autorun/Dark/Dark_1.fit": {"size": 52, "mtime": 2000}}              # a folder only on the NAS

    def test_the_pi_and_the_network_drive_together(self):
        top = gallery.listing(self.data, self.state, self.copied)
        self.assertEqual([d["name"] for d in top["dirs"]], ["Autorun"])
        autorun = gallery.listing(self.data, self.state, self.copied, "Autorun")
        self.assertEqual(sorted(d["name"] for d in autorun["dirs"]), ["Dark", "Light"])
        f = gallery.listing(self.data, self.state, self.copied, "Autorun/Light/HCG 92")
        self.assertEqual([(x["name"], x["where"]) for x in f["files"]], [("Light_1.fit", "both"), ("Light_0.fit", "nas")])
        self.assertEqual(f["total"], 2)
        self.assertEqual(gallery.listing(self.data, self.state, self.copied, "Autorun/Light/HCG 92", limit=1)["files"][0]
                         ["name"], "Light_1.fit")                                           # newest first, paged

    def test_a_kept_thumbnail_shows_a_frame_that_left_the_pi(self):
        prev = self.d / "prev.jpg"
        Image.new("RGB", (1600, 1066), (20, 30, 40)).save(prev)
        out = gallery.keep_thumb(prev, "Autorun/Light/HCG 92/Light_0.fit", self.state,
                                 {"stars": 200, "hfr": 2.1, "used": {"gain": 100, "offset": 10}})
        with Image.open(out) as im:
            self.assertLessEqual(max(im.size), gallery.THUMB_W)
        f = gallery.listing(self.data, self.state, self.copied, "Autorun/Light/HCG 92")["files"]
        self.assertTrue(next(x for x in f if x["name"] == "Light_0.fit")["thumb"])
        info = gallery.info(self.data, self.state, "Autorun/Light/HCG 92/Light_0.fit")
        self.assertEqual((info["frame"]["stars"], info["frame"]["gain"]), (200, 100))

    def test_a_thumbnail_never_fails_a_frame(self):
        self.assertIsNone(gallery.keep_thumb(self.d / "missing.jpg", "Autorun/Light/x.fit", self.state))


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class SerTests(unittest.TestCase):
    def test_a_colour_ser_becomes_a_short_mp4(self):
        d = Path(tempfile.mkdtemp())
        w, h, n = 64, 48, 40
        head = b"LUCAM-RECORDER" + struct.pack("<iiiiiii", 0, 8, 0, w, h, 8, n) + b"\0" * (178 - 42)
        frames = (np.arange(n * h * w) % 251).astype(np.uint8).tobytes()
        ser = d / "sun.ser"
        ser.write_bytes(head + frames)
        out = gallery.ser_to_mp4(ser, d / "sun.mp4", max_frames=20, fps=10)
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                                "stream=nb_read_frames,width,codec_name", "-of", "json", str(out)],
                               capture_output=True, text=True, check=True)
        s = json.loads(probe.stdout)["streams"][0]
        self.assertEqual((s["codec_name"], s["width"], int(s["nb_read_frames"])), ("h264", 64, 20))
        self.assertFalse(any(p.name.endswith(".part.mp4") for p in d.iterdir()))


class FetchTests(unittest.TestCase):
    def test_a_frame_comes_back_from_a_folder_target(self):
        from acave_api.remote import RemoteStorage
        d = Path(tempfile.mkdtemp())
        nas = d / "nas"
        (nas / "Autorun" / "Dark").mkdir(parents=True)
        (nas / "Autorun" / "Dark" / "Dark_1.fit").write_bytes(b"dark")
        r = RemoteStorage(d / "data", d / "state")
        r.settings.kind, r.settings.path = "folder", str(nas)
        r.ledger = {"Autorun/Dark/Dark_1.fit": {"target": r.settings.target_id(), "size": 4, "mtime": 1}}
        r.fetch("Autorun/Dark/Dark_1.fit", d / "back.fit")
        self.assertEqual((d / "back.fit").read_bytes(), b"dark")
        with self.assertRaises(Exception):
            r.fetch("Autorun/Dark/never.fit", d / "x.fit")


if __name__ == "__main__":
    unittest.main()


class Events(unittest.TestCase):
    """Special events of the night are in the gallery."""
    def test_an_event_folder_holds_finished_pictures_and_copies(self):
        import tempfile
        from pathlib import Path
        from acave_api import gallery
        with tempfile.TemporaryDirectory() as d:
            data, state = Path(d) / "data", Path(d) / "state"
            (data / "Preview" / "SAT ISS").mkdir(parents=True)
            (data / "Preview" / "SAT ISS" / "Light_1.fit").write_bytes(b"SIMPLE")
            rel = gallery.save_event_file(data, "2026-11-02 Moon and Mars", "moon_mars.jpg", b"\xff\xd8jpeg")
            self.assertEqual(rel, "Events/2026-11-02 Moon and Mars/moon_mars.jpg")
            self.assertEqual(gallery.copy_into_event(data, "2026-11-02 ISS pass", "Preview/SAT ISS/Light_1.fit"),
                             "Events/2026-11-02 ISS pass/Light_1.fit")
            top = gallery.listing(data, state, {}, "")
            self.assertEqual(top["dirs"][0]["name"], "Events")
            ev = gallery.listing(data, state, {}, "Events")
            self.assertEqual(sorted(x["name"] for x in ev["dirs"]), ["2026-11-02 ISS pass", "2026-11-02 Moon and Mars"])
            one = gallery.listing(data, state, {}, "Events/2026-11-02 Moon and Mars")
            self.assertEqual((one["files"][0]["name"], one["files"][0]["kind"]), ("moon_mars.jpg", "image"))
            for bad in (("x", "evil.sh", b"1"), ("", "a.jpg", b"1"), ("../../etc", "a.jpg", b"1")):
                try:
                    p = gallery.save_event_file(data, *bad)
                    self.assertTrue(p.startswith("Events/") and ".." not in p, p)   # cleaned, never outside
                except ValueError:
                    pass
            with self.assertRaises(ValueError):
                gallery.copy_into_event(data, "x", "../secret")


class EventUploadTests(unittest.TestCase):
    """No small upload limit: a 145 MB 16-bit TIF arrives in pieces, straight to disk."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.up = gallery.EventUploads(self.d)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_pieces_make_the_file_in_the_event_folder(self):
        data = os.urandom(250_000)
        old = gallery.STREAM_CHUNK_BYTES
        gallery.STREAM_CHUNK_BYTES = 100_000
        try:
            s = self.up.start("2026-11-01 M 33", "M 33 v6.tif", len(data))
            for off in range(0, len(data), 100_000):
                self.up.piece(s["id"], off, data[off:off + 100_000])
            rel = self.up.finish(s["id"])
        finally:
            gallery.STREAM_CHUNK_BYTES = old
        self.assertEqual(rel, "Events/2026-11-01 M 33/M 33 v6.tif")
        self.assertEqual((self.d / rel).read_bytes(), data)
        self.assertEqual(list((self.d / ".incoming" / "event-uploads").iterdir()), [])

    def test_a_piece_at_the_wrong_offset_is_refused_and_the_upload_resumes(self):
        s = self.up.start("E", "a.tif", 10)
        self.up.piece(s["id"], 0, b"12345")
        with self.assertRaises(ValueError):
            self.up.piece(s["id"], 0, b"12345")   # sent twice: refused
        self.assertEqual(self.up.received(s["id"]), 5)
        self.up.piece(s["id"], 5, b"67890")
        self.assertEqual((self.d / self.up.finish(s["id"])).read_bytes(), b"1234567890")

    def test_unfinished_too_long_wrong_type_and_unknown_ids(self):
        s = self.up.start("E", "a.tif", 10)
        self.up.piece(s["id"], 0, b"123")
        with self.assertRaises(ValueError):
            self.up.finish(s["id"])                 # only 3 of 10 bytes
        with self.assertRaises(ValueError):
            self.up.piece(s["id"], 3, b"x" * 20)    # past the size
        with self.assertRaises(ValueError):
            self.up.start("E", "a.exe", 10)
        with self.assertRaises(ValueError):
            self.up.start("E", "a.tif", gallery.STREAM_MAX_BYTES + 1)
        for bad in ("../../x", "0123", "zzzzzzzzzzzzzzzz"):
            with self.assertRaises((KeyError, FileNotFoundError)):
                self.up.piece(bad, 0, b"1")
        self.up.abort(s["id"])
        self.assertEqual(list((self.d / ".incoming" / "event-uploads").iterdir()), [])

    def test_never_fills_the_disk(self):
        old = gallery.STREAM_FREE_MARGIN
        gallery.STREAM_FREE_MARGIN = shutil.disk_usage(self.d).free   # nothing may be used
        try:
            with self.assertRaises(ValueError):
                self.up.start("E", "a.tif", 1000)
        finally:
            gallery.STREAM_FREE_MARGIN = old


class TiffPreviewTests(unittest.TestCase):
    """16-bit TIFs in an event: shown as a JPEG made from every n-th row (Pillow cannot read 16-bit RGB)."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def _tiff(self, a, big=False, rows_per_strip=None):
        """A plain uncompressed interleaved TIFF of ``a`` (h, w, 3), uint8 or uint16."""
        e = ">" if big else "<"
        h, w, s = a.shape
        bits = a.dtype.itemsize * 8
        rps = rows_per_strip or h
        raw = a.astype(a.dtype.newbyteorder(e)).tobytes()
        row = w * s * a.dtype.itemsize
        strips = [raw[i * row:(i + rps) * row] for i in range(0, h, rps)]
        n = len(strips)
        data_at = 8
        offs, pos = [], data_at
        for st in strips:
            offs.append(pos); pos += len(st)
        extra_at = pos
        bits_at, offs_at, cnt_at = extra_at, extra_at + 6, extra_at + 6 + 4 * n
        ifd_at = cnt_at + 4 * n
        tags = [(256, 4, 1, w), (257, 4, 1, h), (258, 3, 3, bits_at), (259, 3, 1, 1), (262, 3, 1, 2),
                (273, 4, n, offs[0] if n == 1 else offs_at), (277, 3, 1, s), (278, 4, 1, rps),
                (279, 4, n, len(strips[0]) if n == 1 else cnt_at), (284, 3, 1, 1)]
        out = (b"MM" if big else b"II") + struct.pack(e + "HI", 42, ifd_at) + b"".join(strips)
        out += struct.pack(e + "HHH", bits, bits, bits)
        out += struct.pack(e + "I" * n, *offs) + struct.pack(e + "I" * n, *[len(x) for x in strips])
        out += struct.pack(e + "H", len(tags))
        for tag, typ, count, val in tags:
            v = struct.pack(e + "HH", val, 0) if typ == 3 and count == 1 else struct.pack(e + "I", val)
            out += struct.pack(e + "HHI", tag, typ, count) + v
        out += struct.pack(e + "I", 0)
        p = self.d / "t.tif"
        p.write_bytes(out)
        return p

    def _check(self, p, a, max_w):
        out = gallery.tiff_preview(p, self.d / "out.jpg", max_w)
        im = np.asarray(Image.open(out).convert("RGB"), dtype=float)
        step = -(-a.shape[1] // max_w)
        want = a[::step, ::step, :3].astype(float)
        if a.dtype == np.uint16:
            want = np.floor(want / 256)
        self.assertEqual(im.shape, want.shape)
        self.assertLess(np.abs(im - want).mean(), 6)   # JPEG

    def test_16bit_little_and_big_endian_and_several_strips(self):
        y, x = np.mgrid[0:90, 0:120]
        a = np.stack([x * 500, y * 700, (x + y) * 250], axis=2).astype(np.uint16)
        self._check(self._tiff(a), a, 40)
        self._check(self._tiff(a, big=True), a, 40)
        self._check(self._tiff(a, rows_per_strip=7), a, 40)

    def test_8bit_and_pillow_for_compressed(self):
        y, x = np.mgrid[0:60, 0:80]
        a = np.stack([x * 3, y * 4, x + y], axis=2).astype(np.uint8)
        self._check(self._tiff(a), a, 80)
        p = self.d / "lzw.tif"
        Image.fromarray(a, "RGB").save(p, compression="tiff_lzw")
        self.assertIsNone(gallery._tiff_layout(p))
        out = gallery.tiff_preview(p, self.d / "lzw.jpg", 40)
        self.assertEqual(Image.open(out).size, (40, 30))
