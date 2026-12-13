"""Deeper map stars from ASTAP's D50 tiles."""
from __future__ import annotations

import math
import random
import struct
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import deepstars as ds


def tile_bytes(stars):
    """Build a 1476 tile from [(ra, dec, mag)], grouped as ASTAP does (by dec high byte and magnitude)."""
    out = bytearray(b"test tile".ljust(ds.HEADER))
    rows = []
    for ra, dec, mag in stars:
        rr = round(ra / 360.0 * (256 ** 3 - 1)); dd = round(dec / 90.0 * (128 * 256 * 256 - 1))
        rows.append((dd >> 16, round(mag * 10) + 16, rr, dd & 0xFFFF))
    rows.sort(key=lambda r: (r[1], r[0]))
    group = None
    for hi, m, rr, lo in rows:
        if group != (hi, m):
            out += bytes([255, 255, 255, (hi + 128) & 0xFF, m]); group = (hi, m)
        out += bytes([rr & 0xFF, (rr >> 8) & 0xFF, rr >> 16, lo & 0xFF, lo >> 8])
    return bytes(out)


def tile_of(ra, dec):
    ring = ds.ring_of(dec); n = ds.RING_TILES[ring - 1]
    return ring, min(n, int(ra / (360.0 / n)) + 1)


class Tiles(unittest.TestCase):
    def test_1476_tiles(self):
        self.assertEqual(sum(ds.RING_TILES), 1476)
        self.assertEqual(ds.ring_band(1)[0], -90.0); self.assertEqual(ds.ring_band(36)[1], 90.0)
        lo, hi = ds.ring_band(9); self.assertAlmostEqual(lo, -51.43, places=2); self.assertAlmostEqual(hi, -46.29, places=2)

    def test_every_point_and_its_neighbourhood_is_covered(self):
        rnd = random.Random(7)
        for _ in range(4000):
            ra, dec, r = rnd.uniform(0, 360), math.degrees(math.asin(rnd.uniform(-1, 1))), rnd.choice([0.5, 2, 5, 12, 25])
            got = set(ds.tiles_for(ra, dec, r))
            # the centre and points on the circle's edge must all be in a listed tile
            for k in range(8):
                b = 2 * math.pi * k / 8
                d2 = math.degrees(math.asin(math.sin(math.radians(dec)) * math.cos(math.radians(r * 0.98))
                                            + math.cos(math.radians(dec)) * math.sin(math.radians(r * 0.98)) * math.cos(b)))
                y = math.sin(b) * math.sin(math.radians(r * 0.98)) * math.cos(math.radians(dec))
                x = math.cos(math.radians(r * 0.98)) - math.sin(math.radians(dec)) * math.sin(math.radians(d2))
                ra2 = (ra + math.degrees(math.atan2(y, x))) % 360
                self.assertIn(tile_of(ra2, d2), got, (ra, dec, r, ra2, d2))
            self.assertIn(tile_of(ra, dec), got)

    def test_a_small_view_reads_few_tiles(self):
        self.assertLessEqual(len(ds.tiles_for(83.8, -5.4, 1.0)), 6)


class Decode(unittest.TestCase):
    def test_round_trip(self):
        stars = [(10.5, -48.9, 7.3), (359.99, 61.45, 11.0), (0.01, -89.95, 9.9), (200.0, 0.001, 12.4), (45.0, -0.002, 15.0)]
        ra, dec, mag = ds.decode(tile_bytes(stars))
        got = sorted(zip(ra.tolist(), dec.tolist(), mag.tolist()), key=lambda s: s[2])
        for (a, d, m), (a2, d2, m2) in zip(sorted(stars, key=lambda s: s[2]), got):
            self.assertAlmostEqual(a, a2, delta=1e-4); self.assertAlmostEqual(d, d2, delta=1e-4); self.assertAlmostEqual(m, m2, places=4)
        self.assertEqual(len(ds.decode(tile_bytes(stars), 10.0)[0]), 2)   # 7.3 and 9.9

    def test_real_tiles_if_present(self):   # the samples copied from a rig (not part of the release)
        d = Path.home() / "ACave-dev/sources/astap-d50-sample"
        if not (d / "d50_0901.1476").exists():
            self.skipTest("no sample tiles")
        t = time.time(); ra, dec, mag = ds.decode((d / "d50_0901.1476").read_bytes())
        self.assertLess(time.time() - t, 2.0)
        self.assertGreater(len(ra), 100000)
        lo, hi = ds.ring_band(9)
        self.assertGreaterEqual(float(dec.min()), lo - 0.01); self.assertLessEqual(float(dec.max()), hi + 0.01)
        self.assertLessEqual(float(ra.max()), 360 / 43 + 0.01)


class Query(unittest.TestCase):
    def test_query_filters_by_circle_and_magnitude_brightest_first(self):
        with tempfile.TemporaryDirectory() as td:
            ring, t = tile_of(83.8, -5.4)
            stars = [(83.8, -5.4, 8.0), (83.9, -5.3, 6.5), (84.5, -5.4, 9.0), (83.8, -5.4, 14.5), (83.85, -5.45, 12.9)]
            (Path(td) / f"d50_{ring:02d}{t:02d}.1476").write_bytes(tile_bytes(stars))
            (Path(td) / "d50_0101.1476").write_bytes(tile_bytes([(0, -89.9, 9)]))
            q = ds.DeepStars(td)
            self.assertTrue(q.available)
            got = q.query(83.8, -5.4, 0.3, 13.0, 6.0)
            self.assertEqual([round(float(m), 1) for m in got[:, 2]], [6.5, 8.0, 12.9])   # 84.5 is outside, 14.5 too faint
            self.assertEqual(len(q.query(83.8, -5.4, 0.3, 13.0, 7.0)), 2)                    # brighter ones left to the map list
            self.assertEqual(len(ds.DeepStars(td + "/none").query(0, 0, 1, 10)), 0)


class Index(unittest.TestCase):
    def test_bright_index_is_built_once_then_serves_wide_views(self):
        with tempfile.TemporaryDirectory() as td:
            ring, t = tile_of(83.8, -5.4)
            (Path(td) / f"d50_{ring:02d}{t:02d}.1476").write_bytes(tile_bytes([(83.8, -5.4, 8.0), (83.9, -5.3, 11.5), (100.0, 20.0, 9.0)]))
            (Path(td) / "d50_0101.1476").write_bytes(tile_bytes([(0, -89.9, 9.5)]))
            q = ds.DeepStars(td, index=Path(td) / "bright.npy"); q.pause = 0
            self.assertEqual(len(q.query(83.8, -5.4, 30, 10, 6)), 0)   # wide view: nothing until the index exists
            for _ in range(200):
                if q._bright is not None: break
                time.sleep(0.02)
            self.assertTrue((Path(td) / "bright.npy").exists())
            self.assertEqual(sorted(round(float(m), 1) for m in q.query(83.8, -5.4, 30, 13, 6)[:, 2]), [8.0, 9.0])   # wide: to 10 only
            self.assertEqual(len(ds.DeepStars(td, index=Path(td) / "bright.npy").query(83.8, -5.4, 30, 10, 6)), 2)  # loaded, not rebuilt
            self.assertEqual(sorted(round(float(m), 1) for m in q.query(83.8, -5.4, 2, 12, 6)[:, 2]), [8.0, 11.5])   # narrow: tiles


if __name__ == "__main__":
    unittest.main()
