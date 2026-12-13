"""spectrakit's procedure for one spectrum target, written against a small host interface.

The host is whatever runs the telescope: AstroCave today (acave_api/spectrum_host.py), a plugin for another
capture program later. It needs only these few abilities; spectrakit never talks to a device itself.

    centre(ra_hours, dec_deg, label)  -> {"ra_hours", "dec_deg", "scale_arcsec_px", "rotation_deg"}
        Go To and plate-solve centring through a filter that shows stars (not the grating), as the host always
        does. J2000 in, the frame centre's solved J2000 position out.
    grating()                         turn the filter wheel to the grating (focus offset included, as for any filter)
    test_frame(seconds)               -> (image array, header dict, clipping ceiling or None), through the grating
    note(text, level="info")          a line for the host's log
    stopped()                         -> True when the observer stopped the run
    tolerance_arcsec                  how close ``centre`` gets (a placement error below this is not corrected)
    memory / remember(dict)           a small dict the host keeps between nights (how the camera lies on the sky)

``prepare`` returns where the star ended up and the exposure to use; the host then takes its frames as usual (no
dithering: the star stays put) and stacks them with engine.stack.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from . import capture


class Host(Protocol):
    tolerance_arcsec: float
    memory: dict

    def centre(self, ra_hours: float, dec_deg: float, label: str) -> dict: ...
    def grating(self) -> None: ...
    def test_frame(self, seconds: float) -> tuple: ...
    def note(self, text: str, level: str = "info") -> None: ...
    def stopped(self) -> bool: ...
    def remember(self, memory: dict) -> None: ...


class Stopped(Exception):
    """The observer stopped the run."""


@dataclass
class Prepared:
    exposure_s: float
    star_px: list
    goal_px: list
    direction: int
    slope: float
    fraction: float | None
    reach: list | None
    placed: bool
    cut_off: bool
    notes: list = field(default_factory=list)


MAX_EXPOSURE_TRIES = 5


def _check(host: Host) -> None:
    if host.stopped():
        raise Stopped


def _expose_until_right(host: Host, seconds: float, expect, radius: float, lo: float, hi: float,
                        notes: list) -> tuple[dict | None, float]:
    """Test frames until the spectrum's brightest pixel is about 60 % of full scale: (the last measure, exposure)."""
    m = None
    for _ in range(MAX_EXPOSURE_TRIES):
        _check(host)
        a, h, ceiling = host.test_frame(seconds)
        try:
            m = capture.measure(a, h, ceiling, expect, radius)
        except capture.NoSpectrum as exc:
            m = None
            notes.append(f"test {seconds:g} s: {exc}")
        nxt, why = capture.next_exposure(m, seconds, lo, hi)
        host.note(f"test frame {seconds:g} s: {why}")
        if nxt == seconds:
            return m, seconds
        if m is None and seconds >= hi:
            break
        seconds = nxt
    return m, seconds


def prepare(host: Host, name: str, ra_hours: float, dec_deg: float, seconds: float,
            lo: float = capture.MIN_EXPOSURE_S, hi: float = capture.MAX_EXPOSURE_S) -> Prepared:
    """Centre the target, find its spectrum, set the exposure, and put the star at the edge opposite its
    spectrum. Raises capture.NoSpectrum when no spectrum shows at any exposure, Stopped when stopped."""
    notes: list = []
    star = (ra_hours, dec_deg)
    # 1. centred as any target, then through the grating: the star is in the middle, its spectrum to one side
    solved = host.centre(ra_hours, dec_deg, name)
    _check(host)
    host.grating()
    scale = float(solved.get("scale_arcsec_px") or 0) or None
    tol_px = (host.tolerance_arcsec / scale) if scale else 150.0
    radius = max(150.0, 2.5 * tol_px)
    m, seconds = _expose_until_right(host, seconds, None, None, lo, hi, notes)
    if m is not None and m.get("shape"):
        cy, cx = m["shape"][0] / 2, m["shape"][1] / 2
        if math.hypot(m["star"][0] - cx, m["star"][1] - cy) > radius:   # brightest is a neighbour: look in the middle
            m, seconds = _expose_until_right(host, seconds, (cx, cy), radius, lo, hi, notes)
    if m is None or not m.get("spectrum"):
        raise capture.NoSpectrum(f"{name}: no spectrum seen through the grating up to {seconds:g} s")
    shape, centre_px = m["shape"], (m["shape"][1] / 2, m["shape"][0] / 2)
    margin = capture.EDGE_PX + tol_px
    want = capture.goal(shape, m["direction"], m["slope"], margin, (m["reach"] or [0, 0])[1] or None)
    if scale is None or solved.get("rotation_deg") is None:
        host.note(f"{name}: the solve gave no scale or angle: the star stays in the middle", "warn")
        return Prepared(seconds, m["star"], want, m["direction"], m["slope"], m["fraction"], m["reach"], False,
                        m["cut_off"], notes)

    # 2. how the camera lies on the sky: learnt once from a short diagonal move, then remembered
    cand = tuple(host.memory.get("axes") or ()) or None
    if cand not in capture.CANDIDATES:
        side = -1 if want[0] < centre_px[0] else 1
        reach = max(60.0, shape[0] / 2 - margin)   # any wrong guess still keeps the star in the frame
        trial = (centre_px[0] + side * 0.8 * reach, centre_px[1] + 0.6 * reach)
        ra_a, dec_a = capture.aim_for(star, trial, centre_px, scale, solved["rotation_deg"], capture.CANDIDATES[0])
        host.note(f"{name}: learning how the camera lies on the sky (one short move)")
        s2 = host.centre(ra_a, dec_a, name + " (placement check)")
        _check(host)
        host.grating()
        a, h, ceiling = host.test_frame(seconds)
        seen = capture.measure(a, h, ceiling)   # the brightest star: the target, moved
        cand, miss = capture.learn_mapping(star, s2, centre_px, seen["star"])
        if miss > max(80.0, tol_px * 1.5):
            host.note(f"{name}: the move did not match any camera orientation ({miss:.0f} px off): "
                      "the star stays where it is", "warn")
            return Prepared(seconds, seen["star"], want, m["direction"], m["slope"], m["fraction"], m["reach"],
                            False, m["cut_off"], notes)
        host.remember({**host.memory, "axes": list(cand)})
        solved = s2

    # 3. the placement itself, checked on a test frame and corrected once
    placed = None
    for attempt in (1, 2):
        ra_a, dec_a = capture.aim_for(star, want, centre_px, scale, solved["rotation_deg"], cand)
        if attempt == 2:   # aim off by what the first attempt missed
            dx, dy = want[0] - placed["star"][0], want[1] - placed["star"][1]
            xi, eta = capture.pixel_to_sky(dx, dy, scale, solved["rotation_deg"], cand)
            ra_a, dec_a = capture.offset_point(solved["ra_hours"], solved["dec_deg"], -xi, -eta)
        solved = host.centre(ra_a, dec_a, name + " (star to the edge)")
        _check(host)
        host.grating()
        expect = capture.predict(star, {**solved, "scale_arcsec_px": solved.get("scale_arcsec_px") or scale}, centre_px, cand)
        placed, seconds = _expose_until_right(host, seconds, expect, radius, lo, hi, notes)
        if placed is None or not placed.get("spectrum"):
            raise capture.NoSpectrum(f"{name}: the star was not found after moving it to the edge")
        off = math.hypot(placed["star"][0] - want[0], placed["star"][1] - want[1])
        if off <= max(60.0, 1.5 * tol_px):
            break
        host.note(f"{name}: the star is {off:.0f} px from its place" + ("; once more" if attempt == 1 else ""), "warn")
    if placed["cut_off"]:
        host.note(f"{name}: the spectrum runs off the frame's far edge (it is longer than the frame)", "warn")
    host.note(f"{name}: star at x {placed['star'][0]:.0f}, y {placed['star'][1]:.0f}, spectrum to the "
              f"{'left' if placed['direction'] < 0 else 'right'}, {seconds:g} s")
    return Prepared(seconds, placed["star"], want, placed["direction"], placed["slope"], placed["fraction"],
                    placed["reach"], True, placed["cut_off"], notes)
