"""The science copy (squeeze.py): capture fingerprints, lossless packing checked against them, transparent reading,
the scrub, the cache, files in use left alone."""

from __future__ import annotations

import io
import json
import os
import shutil
import struct
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_api import fits, gallery, squeeze

HAVE_ZSTD = bool(shutil.which("zstd"))
HAVE_ASTROPY = squeeze.have_astropy()
OLD = time.time() - 3 * 86400   # "written three days ago"


def ser_bytes(frames=12, w=320, h=240, seed=1) -> bytes:
    rng = np.random.default_rng(seed)
    head = bytearray(178)
    head[0:14] = b"LUCAM-RECORDER"
    struct.pack_into("<7i", head, 14, 0, 0, 0, w, h, 16, frames)
    y, x = np.mgrid[0:h, 0:w]
    disk = (2000 + 1500 * np.exp(-((x - w / 2) ** 2 + (y - h / 2) ** 2) / 8000)).astype(np.uint16)
    body = b"".join((disk + rng.integers(0, 24, (h, w), dtype=np.uint16)).astype("<u2").tobytes()
                    for _ in range(frames))
    return bytes(head) + body


def sky(h=600, w=800, seed=2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (1000 + rng.poisson(40, (h, w))).astype(np.uint16)


@unittest.skipUnless(HAVE_ZSTD, "zstd is not installed")
class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.data, self.state = t / "data", t / "state"
        self.data.mkdir()
        self.state.mkdir()
        squeeze.configure(t / "cache", cache_max=10**12, keep_free=0)
        self._written = squeeze._written

    def tearDown(self):
        squeeze._written = self._written
        self.tmp.cleanup()

    def put(self, rel, body: bytes, mtime=OLD) -> Path:
        p = self.data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
        os.utime(p, (mtime, mtime))
        return p

    def fits_file(self, rel, data, mtime=OLD) -> Path:
        p = self.data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        fits.write_image(p, data, {"OBJECT": ("M 74", "target"), "EXPTIME": (60.0, "s")})
        os.utime(p, (mtime, mtime))
        return p

    def read_all(self, f) -> bytes:
        with f:
            return f.read()


class Recordings(Base):
    def test_ser_round_trip_byte_identical(self):
        body = ser_bytes()
        p = self.put("Sun/2026-12-04/spot_x.ser", body)
        fp = squeeze.fingerprint(p, "capture")
        e = squeeze.pack(p, "zst", level=3, threads=1, keep_free=0)
        self.assertFalse(p.exists())
        z = p.with_name(p.name + ".zst")
        self.assertTrue(z.is_file())
        self.assertEqual(e["sha256"], fp["sha256"])
        self.assertEqual(e["fp_when"], "capture")
        self.assertTrue(e["byte_identical"])
        self.assertGreater(e["ratio"], 1.1)
        self.assertEqual(int(z.stat().st_mtime), int(OLD))            # the packed file keeps the original's time
        self.assertEqual(self.read_all(squeeze.open_original(p)), body)   # by the original name
        self.assertEqual(self.read_all(squeeze.open_original(z)), body)   # by the packed name
        self.assertEqual(squeeze.plain_path(p).read_bytes(), body)
        self.assertEqual(squeeze.original_size(p), len(body))
        from acave_api.sunreport import read_ser
        data, _c, depth, _t = read_ser(p)
        self.assertEqual(depth, 16)
        self.assertEqual(data.shape[0], 12)

    def test_already_compressed_and_low_gain_skipped(self):
        rng = np.random.default_rng(5)
        noise = rng.integers(0, 256, 2_000_000, dtype=np.uint8).tobytes()
        p = self.put("Other recordings/d/x.ser", noise)
        e = squeeze.pack(p, "zst", level=3, keep_free=0)
        self.assertEqual(e["ev"], "skip")
        self.assertTrue(p.is_file())
        self.assertEqual(p.read_bytes(), noise)
        self.assertFalse(list(p.parent.glob("*.zst")))
        self.put("Other recordings/d/clip.mp4", noise)
        self.put("Other recordings/d/pic.jpg", noise)
        sq = squeeze.Squeezer(self.data, self.state, clock=lambda: time.time())
        sq.settings["folders"]["other"] = True
        names = [q.name for q, _ in sq.pending()]
        self.assertEqual(names, [])   # the skipped .ser is not tried again; mp4/jpg are never candidates

    def test_corrupted_temp_never_replaces_original(self):
        body = ser_bytes()
        p = self.put("Sun/d/sun_x.ser", body)

        def flip(tmp: Path) -> None:
            b = bytearray(tmp.read_bytes())
            b[len(b) // 2] ^= 0xFF
            tmp.write_bytes(bytes(b))
        squeeze._written = flip
        with self.assertRaises((squeeze.Failed, OSError)):
            squeeze.pack(p, "zst", level=3, keep_free=0)
        self.assertEqual(p.read_bytes(), body)
        self.assertEqual([q.name for q in p.parent.iterdir() if q.name != squeeze.MANIFEST], [p.name])

    def test_changed_after_capture_is_refused(self):
        body = ser_bytes()
        p = self.put("Sun/d/sun_x.ser", body)
        squeeze.fingerprint(p, "capture")
        b = bytearray(body)
        b[500] ^= 1   # same size, same time: only the fingerprint can tell
        p.write_bytes(bytes(b))
        os.utime(p, (OLD, OLD))
        with self.assertRaises(squeeze.Failed):
            squeeze.pack(p, "zst", level=3, keep_free=0)
        self.assertEqual(p.read_bytes(), bytes(b))
        self.assertFalse(p.with_name(p.name + ".zst").exists())

    def test_written_during_pack_keeps_original(self):
        body = ser_bytes()
        p = self.put("Sun/d/sun_x.ser", body)

        def append(_tmp):
            with open(p, "ab") as f:
                f.write(b"more")
        squeeze._written = append
        with self.assertRaises(squeeze.Failed):
            squeeze.pack(p, "zst", level=3, keep_free=0)
        self.assertEqual(p.read_bytes(), body + b"more")
        self.assertFalse(p.with_name(p.name + ".zst").exists())


class Fingerprints(Base):
    def test_capture_and_backfill(self):
        now = time.time()
        new = self.put("Autorun/Light/M 74/Light_new.fit", b"x" * 5000, mtime=now - 60)
        old = self.put("Autorun/Light/M 74/Light_old.fit", b"y" * 5000, mtime=now - 5 * 86400)
        fresh = self.put("Autorun/Light/M 74/Light_wip.fit", b"z" * 5000, mtime=now - 2)
        seen = []
        sq = squeeze.Squeezer(self.data, self.state, journal=lambda k, t, **d: seen.append((k, t, d)))
        self.assertEqual(sq.fingerprint_new(), 1)            # only the new settled file, at once
        man = squeeze.read_manifest(new.parent)
        self.assertEqual(man["Light_new.fit"]["fp"]["when"], "capture")
        self.assertNotIn("Light_old.fit", man)
        self.assertNotIn("Light_wip.fit", man)                # still being written
        self.assertTrue(any("fingerprint Autorun/Light/M 74/Light_new.fit" in t for _k, t, _d in seen))
        self.assertEqual(sq.fingerprint_new(backfill=True), 1)
        e = squeeze.read_manifest(old.parent)["Light_old.fit"]["fp"]
        self.assertEqual(e["when"], "later")
        self.assertIn("fingerprinted later", e["note"])
        self.assertEqual(e["sha256"], squeeze.sha256_file(old)[0])
        self.assertEqual(sq.fingerprint_new(backfill=True), 0)   # nothing twice
        self.assertTrue(fresh.is_file())

    def test_open_file_not_touched(self):
        p = self.put("Sun/d/sun_x.ser", ser_bytes(), mtime=time.time() - 120)
        orig = squeeze.open_files
        squeeze.open_files = lambda: {str(p)}
        try:
            sq = squeeze.Squeezer(self.data, self.state)
            self.assertEqual(sq.fingerprint_new(), 0)
            sq.settings["min_age_min"] = 1
            self.assertEqual(sq.pending(), [])
        finally:
            squeeze.open_files = orig
        sq.settings["min_age_min"] = 60   # too new for packing even when closed
        self.assertEqual(sq.pending(), [])


class Service(Base):
    def test_busy_rig_packs_nothing_idle_rig_packs(self):
        body = ser_bytes()
        p = self.put("Sun/d/sun_x.ser", body)
        busy = {"why": "plan M 74 (exposing)"}
        seen, t = [], [time.time()]
        sq = squeeze.Squeezer(self.data, self.state, busy=lambda: busy["why"], clock=lambda: t[0],
                              journal=lambda k, text, **d: seen.append(text))
        self.assertFalse(sq.settings["enabled"])               # off until a person turns it on
        ch = sq.update_settings({"enabled": True, "level_recordings": 3})
        self.assertEqual(ch["changed"]["enabled"], [False, True])
        sq.tick()
        self.assertTrue(p.is_file())
        self.assertIn("waiting", sq.st["note"])
        busy["why"] = ""
        sq.tick()                                              # idle, but not for two minutes yet
        self.assertTrue(p.is_file())
        t[0] += 200
        sq.tick()
        self.assertFalse(p.is_file())
        self.assertEqual(squeeze.plain_path(p).read_bytes(), body)
        self.assertTrue(any("1 file(s) packed" in x for x in seen))
        self.assertEqual(sq.count()["packed"], 1)

    def test_scrub_finds_a_flipped_byte_and_deletes_nothing(self):
        p = self.put("Sun/d/sun_x.ser", ser_bytes())
        squeeze.pack(p, "zst", level=3, keep_free=0)
        z = p.with_name(p.name + ".zst")
        alerts, seen = [], []
        sq = squeeze.Squeezer(self.data, self.state, alert=lambda *a: alerts.append(a),
                              journal=lambda k, t, **d: seen.append((k, t)))
        r = sq.scrub(all_files=True)
        self.assertEqual((r["ok"], r["bad"]), (1, []))
        b = bytearray(z.read_bytes())
        b[len(b) // 2] ^= 0x01
        z.write_bytes(bytes(b))
        r = sq.scrub(all_files=True)
        self.assertEqual(len(r["bad"]), 1)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0][2], "bad")
        self.assertTrue(any(k == "alarm" for k, _ in seen))
        self.assertTrue(z.is_file())   # never deleted

    def test_recover_after_reset(self):
        body = ser_bytes()
        p = self.put("Sun/d/sun_x.ser", body)
        squeeze.pack(p, "zst", level=3, keep_free=0)
        z = p.with_name(p.name + ".zst")
        self.put("Sun/d/sun_x.ser", body)                        # a reset before the original was removed
        (p.parent / f".sun_y.ser{squeeze.TMP_TAG}1").write_bytes(b"half")
        notes = squeeze.recover(p.parent)
        self.assertFalse(p.exists())
        self.assertTrue(z.is_file())
        self.assertEqual(len(notes), 2)
        q = self.put("Sun/d/sun_q.ser", body)                    # an unrecorded packed copy: it goes, never the original
        (p.parent / "sun_q.ser.zst").write_bytes(b"junk")
        squeeze.recover(p.parent)
        self.assertEqual(q.read_bytes(), body)
        self.assertFalse((p.parent / "sun_q.ser.zst").exists())

    def test_cache_expiry_and_limit(self):
        body = ser_bytes()
        p = self.put("Sun/d/sun_x.ser", body)
        squeeze.pack(p, "zst", level=3, keep_free=0)
        c = squeeze.plain_path(p)
        self.assertTrue(c.is_file())
        self.assertFalse(os.access(c, os.W_OK))                  # the cached copy is read-only
        self.assertEqual(squeeze.plain_path(p), c)              # used again: the same copy
        self.assertEqual(squeeze.recent_opens()[-1]["cached"], True)
        squeeze.trim_cache(idle_s=3600)
        self.assertTrue(c.is_file())                             # used just now
        os.utime(c, (time.time() - 7200, time.time() - 7200))
        squeeze.trim_cache(idle_s=3600)
        self.assertFalse(c.is_file())                            # unused for 2 h: gone (when the person is done with it)
        c = squeeze.plain_path(p)
        squeeze.configure(squeeze.cache_dir(), cache_max=1000)
        squeeze.trim_cache()
        self.assertFalse(c.is_file())                            # over the size limit
        self.assertTrue(p.with_name(p.name + ".zst").is_file())   # the packed file is never touched

    def test_gallery_lists_by_original_name(self):
        p = self.put("Sun/d/sun_x.ser", ser_bytes())
        squeeze.pack(p, "zst", level=3, keep_free=0)
        out = gallery.listing(self.data, self.state, {}, "Sun/d")
        self.assertEqual([f["name"] for f in out["files"]], ["sun_x.ser"])
        f = out["files"][0]
        self.assertEqual(f["packed"], "zst")
        self.assertEqual(f["size"], len(ser_bytes()))
        self.assertLess(f["packed_size"], f["size"])

    def test_remote_skips_fz_only_when_nas_has_original(self):
        p = self.data / "Autorun/Light/x.fit.fz"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x")
        squeeze.append(p.parent, {"ev": "pack", "name": "x.fit", "file": "x.fit.fz", "form": "fz", "nas_form": "zst"})
        self.assertTrue(squeeze.remote_skip(p))
        squeeze.append(p.parent, {"ev": "pack", "name": "x.fit", "file": "x.fit.fz", "form": "fz",
                                  "nas_form": "pending"})
        self.assertFalse(squeeze.remote_skip(p))


class Fits(Base):
    def test_uint16_fits_zst_byte_identical(self):
        p = self.fits_file("Autorun/Light/M 74/Light_a.fit", sky())
        body = p.read_bytes()
        e = squeeze.pack(p, "zst", level=3, keep_free=0)
        self.assertEqual(e["fits_kind"], "int")
        self.assertEqual(self.read_all(squeeze.open_original(p)), body)
        h, img = fits.read_image(p)
        self.assertTrue(np.array_equal(img, sky()))
        self.assertEqual(fits.header(p)["OBJECT"], "M 74")

    def test_float32_fits_zst_lossless(self):
        p = self.data / "Autorun/Light/f.fits"
        p.parent.mkdir(parents=True)
        rng = np.random.default_rng(3)
        a = np.round(rng.normal(100, 2, (700, 500)), 1).astype(np.float32)
        fits.write_float(p, a)
        os.utime(p, (OLD, OLD))
        body = p.read_bytes()
        self.assertEqual(squeeze.fits_kind(p), "float")
        sq = squeeze.Squeezer(self.data, self.state)
        self.assertEqual([w for _q, w in sq.pending()], ["zst-fits"])   # floats: never .fz
        e = squeeze.pack(p, "zst", level=3, keep_free=0, min_gain=0.0)
        self.assertTrue(e["byte_identical"])
        self.assertEqual(self.read_all(squeeze.open_original(p)), body)
        _h, back = fits.read_image(p)
        self.assertTrue(np.array_equal(back, a))

    @unittest.skipUnless(HAVE_ASTROPY, "astropy is not installed")
    def test_uint16_fits_fz_pixels_cards_and_bytes(self):
        from astropy.io import fits as afits
        img = sky()
        p = self.fits_file("Autorun/Light/M 74/Light_b.fit", img)
        body = p.read_bytes()
        squeeze.fingerprint(p, "capture")
        e = squeeze.pack(p, "fz", ctype="GZIP_2", keep_free=0)
        fz = p.with_name(p.name + ".fz")
        self.assertFalse(p.exists())
        self.assertTrue(e["byte_identical"])
        self.assertEqual(e["fp_when"], "capture")
        with afits.open(fz, checksum=True) as hd:                   # astropy reads it in place, CHECKSUM present
            self.assertIn(b"CHECKSUM= ", fz.read_bytes()[:20000])
            self.assertIn(b"DATASUM = ", fz.read_bytes()[:20000])
            self.assertTrue(np.array_equal(hd[1].data, img))
            self.assertEqual(hd[1].header["OBJECT"], "M 74")
        _h, back = fits.read_image(p)                               # our reader, by the original name, in place
        self.assertTrue(np.array_equal(back, img))
        self.assertEqual(fits.header(p)["EXPTIME"], 60.0)
        self.assertEqual(self.read_all(squeeze.open_original(p)), body)   # rebuilt, byte for byte
        self.assertTrue(squeeze.verify_packed(fz)["ok"])
        with self.assertRaises(ValueError):
            fits.set_cards(p, {"OBJECT": ("x", "")})                 # never rewritten

    @unittest.skipUnless(HAVE_ASTROPY, "astropy is not installed")
    def test_corrupted_fz_never_replaces_original(self):
        p = self.fits_file("Autorun/Light/M 74/Light_d.fit", sky())
        body = p.read_bytes()

        def flip(tmp: Path) -> None:
            b = bytearray(tmp.read_bytes())
            b[-3000] ^= 0x10   # inside the compressed pixel heap
            tmp.write_bytes(bytes(b))
        squeeze._written = flip
        with self.assertRaises(squeeze.Failed):
            squeeze.pack(p, "fz", keep_free=0)
        self.assertEqual(p.read_bytes(), body)
        self.assertFalse(p.with_name(p.name + ".fz").exists())

    @unittest.skipUnless(HAVE_ASTROPY, "astropy is not installed")
    def test_int16_fits_fz(self):
        from astropy.io import fits as afits
        rng = np.random.default_rng(4)
        a = rng.integers(-300, 300, (300, 400)).astype(np.int16)
        p = self.data / "Autorun/Dark/d.fits"
        p.parent.mkdir(parents=True)
        afits.PrimaryHDU(a).writeto(p)
        os.utime(p, (OLD, OLD))
        body = p.read_bytes()
        squeeze.pack(p, "fz", keep_free=0, min_gain=0.0)
        self.assertEqual(self.read_all(squeeze.open_original(p)), body)
        with afits.open(p.with_name(p.name + ".fz")) as hd:
            self.assertTrue(np.array_equal(hd[1].data, a))

    @unittest.skipUnless(HAVE_ASTROPY, "astropy is not installed")
    def test_fz_refuses_float_and_keeps_original(self):
        p = self.data / "Autorun/Light/f.fits"
        p.parent.mkdir(parents=True)
        fits.write_float(p, np.ones((50, 60), np.float32))
        body = p.read_bytes()
        with self.assertRaises(squeeze.Failed):
            squeeze.pack(p, "fz", keep_free=0, min_gain=0.0)
        self.assertEqual(p.read_bytes(), body)
        self.assertFalse(p.with_name(p.name + ".fz").exists())

    @unittest.skipUnless(HAVE_ASTROPY, "astropy is not installed")
    def test_zst_becomes_fz_once_the_nas_has_it(self):
        img = sky()
        p = self.fits_file("Autorun/Light/M 74/Light_c.fit", img)
        body = p.read_bytes()
        squeeze.pack(p, "zst", level=3, keep_free=0)
        z = p.with_name(p.name + ".zst")
        sq = squeeze.Squeezer(self.data, self.state, nas_has=lambda rel: False)
        sq.settings.update(enabled=True, fz_without_nas_original=False)
        self.assertEqual(sq.pending(), [])                      # strict: stays .zst until the NAS has its bytes
        sq.nas_has = lambda rel: rel.endswith(".zst")
        self.assertEqual([w for _q, w in sq.pending()], ["zst->fz"])
        sq.batch()
        self.assertFalse(z.exists())
        fz = p.with_name(p.name + ".fz")
        self.assertTrue(fz.is_file())
        e = squeeze.entry(fz)["pack"]
        self.assertEqual((e["form"], e["nas_form"]), ("fz", "zst"))
        self.assertTrue(squeeze.remote_skip(fz))
        self.assertEqual(self.read_all(squeeze.open_original(p)), body)

    @unittest.skipUnless(HAVE_ASTROPY, "astropy is not installed")
    def test_cli_unpack(self):
        img = sky()
        a = self.fits_file("nas/Light/a.fit", img)
        b = self.put("nas/Sun/s.ser", ser_bytes())
        ab, bb = a.read_bytes(), b.read_bytes()
        squeeze.pack(a, "fz", keep_free=0)
        squeeze.pack(b, "zst", level=3, keep_free=0)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = squeeze.main(["unpack", str(self.data / "nas")])
        self.assertEqual(rc, 0)
        self.assertEqual(a.read_bytes(), ab)
        self.assertEqual(b.read_bytes(), bb)
        self.assertIn("byte-identical", out.getvalue())
        # a .fz without its manifest (copied alone): said plainly, no fake original
        lone = self.data / "lone"
        lone.mkdir()
        shutil.copy(a.with_name(a.name + ".fz"), lone / "a.fit.fz")
        out = io.StringIO()
        with redirect_stdout(out):
            squeeze.main(["unpack", str(lone)])
        self.assertIn("ONLY THE PIXEL-IDENTICAL .fz EXISTS", out.getvalue())
        self.assertFalse((lone / "a.fit").exists())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(squeeze.main(["verify", str(self.data / "nas")]), 0)


class Backlog(Base):
    def test_backlog_oldest_first_and_resumable(self):
        a = self.put("Sun/2026-10-01/sun_a.ser", ser_bytes(seed=1), mtime=OLD - 86400 * 30)
        b = self.put("Sun/2026-11-01/sun_b.ser", ser_bytes(seed=2), mtime=OLD - 86400)
        c = self.put("Moon/2026-09-01/moon_c.ser", ser_bytes(seed=3), mtime=OLD - 86400 * 60)
        sq = squeeze.Squeezer(self.data, self.state)
        sq.settings.update(enabled=True, level_recordings=3)
        self.assertEqual([q.name for _m, q, _s in sq.unfingerprinted()], ["moon_c.ser", "sun_a.ser", "sun_b.ser"])
        self.assertEqual([q.name for q, _w in sq.pending()], ["moon_c.ser", "sun_a.ser", "sun_b.ser"])
        bl = sq.backlog(fresh=True)
        self.assertEqual((bl["files_left"], bl["fingerprints_left"]), (3, 3))
        self.assertGreaterEqual(bl["eta_s_j4125"], 0)
        self.assertGreater(bl["gb_left"], 0)
        calls = {"n": 0}

        def busy_after_one():   # the rig gets busy after the first file: the rest waits
            calls["n"] += 1
            return "" if calls["n"] <= 3 else "plan started"
        sq.busy = busy_after_one
        sq.fingerprint_new(backfill=True)
        sq.busy = lambda: ""
        sq.fingerprint_new(backfill=True)
        e = squeeze.read_manifest(c.parent)["moon_c.ser"]["fp"]
        self.assertEqual(e["when"], "later")
        sq2 = squeeze.Squeezer(self.data, self.state)   # "after a restart": the manifests say what is done
        sq2.settings.update(enabled=True, level_recordings=3)
        self.assertEqual(sq2.unfingerprinted(), [])
        r = sq2.batch()
        self.assertEqual(r["done"], 3)
        self.assertEqual(sq2.backlog(fresh=True)["files_left"], 0)
        for q in (a, b, c):
            self.assertTrue(q.with_name(q.name + ".zst").is_file())
            self.assertEqual(squeeze.entry(q)["pack"]["fp_when"], "later")


class Archive(Base):
    def test_pack_archive_leaves_other_folders_alone(self):
        root = self.data
        s1 = self.put("Sun/2026-10-29/sun_x.ser", ser_bytes())
        keep = {}
        for rel in ("Documents/notes.ser", "git/x.ser", "MyAdventures/y.ser", "Reports/r.ser"):
            keep[rel] = self.put(rel, ser_bytes(seed=9)).read_bytes()
        lines = []
        squeeze.pack_archive(root, dry_run=True, keep_free_gb=0, out=lines.append)
        self.assertTrue(s1.is_file())                                    # dry run: nothing changed
        self.assertFalse((root / ".squeeze").exists())
        self.assertTrue(any("left alone" in x and "Documents" in x for x in lines))
        r = squeeze.pack_archive(root, keep_free_gb=0, out=lambda *_: None)
        self.assertEqual(r["done"], 1)
        self.assertFalse(s1.exists())
        for rel, body in keep.items():
            self.assertEqual((root / rel).read_bytes(), body)
            self.assertFalse((root / rel).with_name(Path(rel).name + ".zst").exists())
        self.assertTrue((root / ".squeeze" / "log").is_file())
        r = squeeze.pack_archive(root, keep_free_gb=0, out=lambda *_: None)   # resumable: nothing twice
        self.assertEqual(r["files"], 0)


class Transients(Base):
    @unittest.skipUnless(HAVE_ASTROPY, "astropy is not installed")
    def test_search_finds_and_reads_packed_frames(self):
        from acave_transients import frames as tframes
        from acave_transients.packed import fits as pfits
        from acave_transients.sources import _REMOTE_LIST, clean_listing
        d = self.data / "Autorun/Light/M 74"
        a = self.fits_file("Autorun/Light/M 74/Light_M 74_60s_Bin1_UV-IR_2600MC_gain100_20261204-191136_-20C_0001.fit",
                           sky(seed=7))
        b = self.fits_file("Autorun/Light/M 74/Light_M 74_60s_Bin1_UV-IR_2600MC_gain100_20261204-191314_-20C_0002.fit",
                           sky(seed=8))
        c = self.fits_file("Autorun/Light/M 74/Light_M 74_60s_Bin1_UV-IR_2600MC_gain100_20261204-191500_-20C_0003.fit",
                           sky(seed=9))
        squeeze.pack(a, "fz", keep_free=0)
        squeeze.pack(b, "zst", level=3, keep_free=0)
        got = tframes.target_frames("M 74", [d])
        self.assertEqual(sorted(p.name for p in got), sorted([a.name + ".fz", b.name + ".zst", c.name]))
        for p, seed in zip(sorted(got), (7, 8, 9)):
            self.assertEqual(pfits.getheader(p)["OBJECT"], "M 74")
            self.assertTrue(np.array_equal(pfits.getdata(p), sky(seed=seed)))
        rows = clean_listing([{"path": "Light/M 74/" + a.name + ".fz", "size": 1}, {"path": "Light/x.txt", "size": 1}])
        self.assertEqual(len(rows), 1)
        self.assertIn("def orig(f)", _REMOTE_LIST)


if __name__ == "__main__":
    unittest.main()
