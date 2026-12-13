"""Even depth across a mosaic's panels.

An IC 1805 rebuild had panel 1-1 at 55 frames against 31 in the others: the deeper panel's smoother sky
met the noisier ones in a visible change at the joins. Before stacking, each panel's total exposure is compared
with the deepest one's; a panel below DEPTH_RATIO of it is named with how much noisier its sky will be (noise goes
as 1/sqrt(exposure)), so the run log says so before hours of PixInsight, not after the blend. A warning only: the
run goes on (a thin panel is still better than a hole).

The line is at half: an approved IC 1805 mosaic had 31, 20, 20 and 18 frames (the thinnest 0.58 of the
deepest, about 31 % noisier) and no join showed; at 2/3 it would have been warned about.
"""
from __future__ import annotations

import math

DEPTH_RATIO = 0.5   # below half the deepest panel's exposure its noise is >41 % higher


def panel_depth(lights: list[str], read_exptime) -> float:
    """Total exposure (s) of a panel's lights; a frame without EXPTIME counts as the panel's median."""
    got = []
    for p in lights:
        try:
            v = read_exptime(p)
            got.append(float(v) if v is not None else None)
        except Exception:  # noqa: BLE001 - an unreadable header: exposure unknown
            got.append(None)
    known = sorted(x for x in got if x is not None and x > 0)
    fill = known[len(known) // 2] if known else 1.0
    return sum(x if x is not None and x > 0 else fill for x in got)


def depth_check(depths: dict[str, float], ratio: float = DEPTH_RATIO) -> list[str]:
    """Warnings (empty: the panels are even enough). ``depths``: panel name -> total exposure (s)."""
    if len(depths) < 2:
        return []
    deep_name, deep = max(depths.items(), key=lambda kv: kv[1])
    out = []
    for name, d in depths.items():
        if d <= 0:
            out.append(f"{name} has no frames: the mosaic will have a hole there")
        elif d < ratio * deep:
            more = (math.sqrt(deep / d) - 1) * 100
            out.append(f"{name} has {d / 60:.0f} min against {deep / 60:.0f} min in {deep_name}: its sky will be "
                       f"about {more:.0f} % noisier and the joins may show it. Shoot more of {name}, or leave "
                       f"frames of the deeper panels out")
    return out
