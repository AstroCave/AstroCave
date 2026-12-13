"""Was the guide camera's streak in the main camera's frame too?

The guide camera watches all the time (a frame every couple of seconds); the main camera takes long frames of a
smaller field. When the guide camera saw something cross during a main frame, that frame is compared with the one
before it (same target, filter, binning and exposure), both shrunk: a trail in the new one only is the same object
seen sharper, and its ends go in the frame's header. Only then: reading a whole frame costs about a second on a Pi.

The frame before is kept shrunk in memory (it may already be on its way to the network drive). A dither between
frames moves the stars a few pixels: shrunk 4x and with the earlier frame's stars grown a pixel, they cancel out.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from . import fits
from .guidevideo import background, find_faint_streak, find_streak
from .preview import release_memory

log = logging.getLogger(__name__)

SHRINK = 4  # main frame pixels per compared pixel (a 6248 x 4176 frame: 1562 x 1044)
MIN_LEN = 30  # compared pixels: 120 frame pixels


def shrink(img: np.ndarray, k: int = SHRINK) -> np.ndarray:
    """k x k blocks averaged (a colour sensor's Bayer pattern averages out too)."""
    h, w = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    return img[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3), dtype=np.float32)


class MainTrails:
    def __init__(self) -> None:
        self._last: tuple[tuple, np.ndarray] | None = None   # (what kind of frame, shrunk frame)

    def check(self, path: Path, key: tuple, look: bool) -> dict | None:
        """``path``: a new light frame; ``key``: target, filter, binning, exposure (frames compared only like with
        like); ``look``: the guide camera saw something during it. Returns the trail (frame pixels) or None."""
        try:
            _, img = fits.read_image(path)
            small = shrink(img)
            del img
            release_memory()
        except Exception as exc:  # noqa: BLE001 - only a note
            log.info("main frame trail check: %s", exc)
            self._last = None
            return None
        prev = self._last if self._last and self._last[0] == key and self._last[1].shape == small.shape else None
        self._last = (key, small)
        if not look or prev is None:
            return None
        bg = background([prev[1]])
        ev = find_streak(bg, small, 6.0, MIN_LEN) or find_faint_streak(bg, small, MIN_LEN)
        if ev is None:
            return None
        out = {k: round(float(ev[k]) * SHRINK, 1) for k in ("x0", "y0", "x1", "y1", "length")}
        out.update(angle=ev["angle"], faint=bool(ev.get("faint")), touches_edge=bool(ev.get("touches_edge")))
        log.info("main frame %s: the guide camera's streak is in it too (%.0f px)", path.name, out["length"])
        return out
