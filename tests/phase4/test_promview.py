"""The prominence picture from a Sun watch prominence recording: made automatically, with the disk's blocking
smooth at the edges."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

import _path  # noqa: F401

from acave_api import promview


def write_ser(path: Path, frames: list, t0: datetime) -> None:
    """A mono 8-bit SER, as the ASI432MM records prominences."""
    import struct
    from datetime import timedelta
    h, w = frames[0].shape
    head = bytearray(178)
    head[:14] = b"INDI-RECORDER "
    struct.pack_into("<7i", head, 14, 0, 0, 0, w, h, 8, len(frames))
    struct.pack_into("<q", head, 170, int((t0 - datetime(1, 1, 1, tzinfo=timezone.utc)) / timedelta(microseconds=1)) * 10)
    with open(path, "wb") as f:
        f.write(head)
        for fr in frames:
            f.write(np.asarray(fr, np.uint8).tobytes())


def prom_frames(n=24, seed=1):
    """An overexposed H-alpha telescope disk (r 100) with a scattered glow, one prominence at the top, jitter and noise."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        dy, dx = rng.uniform(-2, 2, 2)
        yy, xx = np.indices((300, 300)).astype(np.float32)
        rho = np.hypot(yy - 150 - dy, xx - 150 - dx)
        img = np.where(rho < 100, 255.0, 60.0 * np.exp(-(rho - 100) / 12.0))
        img += 50.0 * np.exp(-(((xx - 150 - dx) / 3.0) ** 2 + ((yy - 44 - dy) / 4.0) ** 2))   # the prominence
        img += rng.normal(0, 2, img.shape)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


class PromView(unittest.TestCase):
    def test_the_picture_is_made_beside_the_recording_with_the_prominence_standing_out_of_the_glow(self):
        d = Path(tempfile.mkdtemp())
        ser = d / "prom_2026-12-04@15-43-36.ser"
        write_ser(ser, prom_frames(), datetime(2026, 12, 4, 15, 43, 36, tzinfo=timezone.utc))
        out = promview.make(ser)
        self.assertTrue(Path(out["tif"]).is_file() and Path(out["png"]).is_file())
        self.assertGreaterEqual(out["used"], 10)
        self.assertAlmostEqual(out["radius_px"], 100, delta=3)
        pic = np.asarray(Image.open(out["tif"])).astype(np.float32) / 65535
        self.assertEqual(Image.open(out["tif"]).mode[:3], "I;1")                # 16 bit
        prom = pic[42:47, 147:154].mean()
        glow_same_height = pic[42:47, 60:67].mean()                              # the glow alone, same radius-ish
        self.assertGreater(prom, glow_same_height + 0.3)
        self.assertGreater(pic[150, 150], 0.99)                                  # the disk stays white

    def test_the_limb_has_no_hard_steps(self):
        d = Path(tempfile.mkdtemp())
        ser = d / "prom_x.ser"
        write_ser(ser, prom_frames(seed=2), datetime(2026, 12, 4, tzinfo=timezone.utc))
        pic = np.asarray(Image.open(promview.make(ser)["tif"])).astype(np.float32) / 65535
        row = pic[150, 30:70]                                                    # across the west limb
        self.assertLess(float(np.abs(np.diff(row)).max()), 0.45)                 # a blend, not a cliff


if __name__ == "__main__":
    unittest.main()
