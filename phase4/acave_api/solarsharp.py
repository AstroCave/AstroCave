"""Sharpened Sun pictures, for imaging only (whole disk and spot box).

From a Sun recording (a whole-disk ``sun_*.ser`` or a spot box ``spot_*.ser``) AstroCave stacks the sharpest frames
and sharpens the stack by deconvolution (Richardson-Lucy with a round Gaussian blur: the seeing and the optics). Three
files are written next to the recording, never over it and never marked, turned solar north up, east left (as SDO
and SOHO show the Sun) from the recording's ``.orientation.json``; the recording itself stays as the
camera saw it. Without an orientation they stay unturned, and the job says so:

    <stem>_stack.tif    the stack, 16 bit, not sharpened
    <stem>_sharp.tif    the stack sharpened, 16 bit
    <stem>_sharp.png    a quick look (8 bit)

A whole-disk recording is stacked patch by patch (mpstack.py: each part of the disk keeps its own
sharp moments); a spot box as before. On an H-alpha rig (its solar telescope named as an H-alpha one) also:

    <stem>_halpha.tif / .png     the disk flattened, sharpened and stretched, the limb stretched on its own
    <stem>_halpha_orange.png     the same in H-alpha orange

Not for AAVSO: AAVSO's sunspot number is counted by eye at the eyepiece, and a sharpened picture shows more spots
than an eye does (a big umbra splits into several cores). The AAVSO helper (sunreport.py) never reads these.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import json

import numpy as np

from . import mpstack, sunreport

STRENGTHS = {   # blur width (px, Gaussian sigma) and rounds: tuned on a small refractor at 2.26"/px
    "gentle": (1.2, 15),
    "strong": (1.6, 25),   # the umbra split into its cores; the quiet Sun just starting to look grainy
}
DEFAULT = "strong"


def deconvolve(img: np.ndarray, sigma: float, rounds: int, check=None):
    """Richardson-Lucy with a round Gaussian (it is its own mirror image, so one blur serves both ways).

    ``check`` (the guards): called after every round with (estimate, round); a reason (text) back stops
    the sharpening and the last good round is kept. With a check the result is (picture, rounds kept, reason or "")."""
    from scipy import ndimage as nd  # noqa: PLC0415
    img = np.maximum(np.asarray(img, dtype=np.float32), 1e-6)
    est = img.copy()
    kept, why = int(rounds), ""
    for k in range(1, int(rounds) + 1):
        prev = est.copy() if check is not None else None
        conv = nd.gaussian_filter(est, sigma, mode="reflect")
        est *= nd.gaussian_filter(img / np.maximum(conv, 1e-6), sigma, mode="reflect")
        if check is not None:
            why = check(est, k) or ""
            if why:
                est, kept = prev, k - 1
                break
    return (est, kept, why) if check is not None else est


# ---------------------------------------------------------------------------- automatic sharpening choices
# limb_sigma: the blur width (sigma) measured from the limb's edge in the stack instead of a fixed number
# guards: a dark ring at the limb or the sky lifted by the sharpening stops it at the last good round
# data_rounds: the rounds set from the stack's own measured noise (its depth) and the blur, instead of a fixed number
# Each can be turned off here (or per job with ``auto=``); the fixed STRENGTHS stay the fallback and the old way.
# Tested on real H-alpha stacks and white-light frames:
#   limb_sigma OFF: the limb measures 2.0-2.5 px on every recording (the limb's own width: chromosphere, limb darkening, and
#     the limb patches aligned only as a whole), wider than the disc's blur; sharpening with it rang at the limb (a
#     dark ring 6-15 % of the disc inside it at 25 rounds, vs at most 1.2 % with the fixed 1.6 px). The measurement
#     is still made and recorded (a seeing number for the report).
#   guards ON: with the fixed sigma it never trips on these recordings (nothing changes); it stops the limb sigma's rings.
#   data_rounds ON, only ever gentler (ROUNDS_MAX_X 1.0): a 3-frame stack got 6 rounds (its noise 0.25 -> 0.17 %, detail per
#     noise up 15 %); usual 15-frame H-alpha stacks 20-25 (about as before). Allowing more than the strength's rounds
#     on deep stacks (1.6 x: 40 on 60/150 frames) gave 7-8 % more detail for 13-15 % more noise: not a clear gain,
#     so off (``auto={"rounds_max_x": 1.6}`` turns it on).
AUTO = {"limb_sigma": False, "guards": True, "data_rounds": False}   # the fixed settings looked better side by side
SIGMA_RANGE = (0.5, 4.0)    # a limb measurement outside this is not trusted (the fixed sigma is used)
MIN_ANGLES = 24             # limb profiles that must fit (of 180) for the measurement to count
RING_IN = 0.015             # a dark ring inside the limb: deeper than this share of the disc (beyond the stack's own)
RING_OUT = 0.008            # outside: deeper than this share of the disc, and 3 sky noise, beyond the stack's own
SKY_NOISE_X = 1.5           # the sky's noise grown more than this many times
SKY_LIFT = 0.003            # the sky lifted more than this share of the disc (and 3 sky noise)
NOISE_BUDGET = {"gentle": 0.0007, "strong": 0.0010}   # data_rounds: the sharpened grain, a share of the disc
#                             ("strong"'s 25 rounds on usual 15-frame H-alpha stacks predict 0.10 %)
ROUNDS_MAX_X = 1.0          # data_rounds: at most this many times the strength's rounds (1.0: only ever gentler)
ROUNDS_MIN = 3
GRAIN_SCALE = 1.5           # data_rounds: the noise that counts is the grain finer than this Gaussian (px)


def disk_geometry(img: np.ndarray) -> tuple[float, float, float] | None:
    """(cx, cy, r) of the disc from its edge pixels (a circle fit, so a disc cut by the frame still fits), or None."""
    from scipy import ndimage as nd  # noqa: PLC0415
    a = np.asarray(img, np.float32)
    top = float(np.percentile(a, 99.5))
    if top <= 0:
        return None
    disk = a > 0.5 * top
    lab, n = nd.label(disk)
    if n == 0:
        return None
    disk = lab == (1 + int(np.argmax(nd.sum(disk, lab, range(1, n + 1)))))
    edge = disk & ~nd.binary_erosion(disk)
    h, w = a.shape
    ys, xs = np.nonzero(edge)
    ok = (ys > 3) & (ys < h - 4) & (xs > 3) & (xs < w - 4)
    ys, xs = ys[ok].astype(float), xs[ok].astype(float)
    if len(xs) < 50:
        return None
    m = np.column_stack([2 * xs, 2 * ys, np.ones_like(xs)])
    (cx, cy, c), *_ = np.linalg.lstsq(m, xs * xs + ys * ys, rcond=None)
    r = float(np.sqrt(max(c + cx * cx + cy * cy, 0.0)))
    # an edge that is a real circle: the points sit on it (a spot box's spot or a cut edge does not)
    if r < 30 or np.median(np.abs(np.hypot(xs - cx, ys - cy) - r)) > 2.0:
        return None
    return float(cx), float(cy), r


def measure_limb(img: np.ndarray, half: float = 16.0, step_deg: float = 2.0) -> dict | None:
    """limb_sigma: the blur at the limb. Across the limb at every ``step_deg`` a Gaussian-blurred step (an erf, with a slope
    inside for limb darkening) is fitted; the median width of the fits is the stack's effective blur (sigma, px).
    None when no limb is in the picture (a spot box) or too few angles fit."""
    from scipy import ndimage as nd  # noqa: PLC0415
    from scipy.optimize import curve_fit  # noqa: PLC0415
    from scipy.special import erfc  # noqa: PLC0415
    a = np.asarray(img, np.float32)
    g = disk_geometry(a)
    if g is None:
        return None
    cx, cy, r0 = g
    h, w = a.shape
    coef = nd.spline_filter(a, order=3, output=np.float32)
    wide = half + 14   # sampled wider, then the fit window centred on each ray's own half-light point
    rr = np.arange(-wide, wide + 1e-9, 0.25)

    def model(r, b, amp, c, s, k):
        return b + amp * 0.5 * erfc((r - c) / (np.sqrt(2) * s)) * (1 + k * np.clip(c - r, 0, None) / half)
    sig, cen, lev, sky = [], [], [], []
    for th in np.deg2rad(np.arange(0, 360, step_deg)):
        prof = np.zeros_like(rr)
        inside = True
        for dth in (-0.004, 0.0, 0.004):   # three close rays averaged (less noise)
            xs = cx + (r0 + rr) * np.cos(th + dth)
            ys = cy + (r0 + rr) * np.sin(th + dth)
            if xs.min() < 2 or ys.min() < 2 or xs.max() > w - 3 or ys.max() > h - 3:
                inside = False
                break
            prof += nd.map_coordinates(coef, [ys, xs], order=3, prefilter=False) / 3
        if not inside:
            continue
        b0 = float(np.median(prof[rr > wide - 6]))
        top0 = float(np.median(prof[rr < -wide + 6]))
        if top0 - b0 <= 0:
            continue
        below = np.nonzero(prof < b0 + 0.5 * (top0 - b0))[0]
        if not below.size:
            continue
        rc = float(rr[below[0]])   # the first point below half way: the limb on this ray
        win = np.abs(rr - rc) <= half
        if win.sum() < 40:
            continue
        x, y = r0 + rr[win], prof[win]
        b0 = float(np.median(y[-8:]))
        a0 = float(np.median(y[:8])) - b0
        if a0 <= 0:
            continue
        try:
            p, _ = curve_fit(model, x, y, p0=[b0, a0, r0 + rc, 1.5, 0.3],
                             bounds=([-np.inf, 0, r0 + rc - 4, 0.15, -1], [np.inf, np.inf, r0 + rc + 4, 8.0, 5]),
                             maxfev=4000)
        except (RuntimeError, ValueError):
            continue
        if 0.16 < p[3] < 7.9:
            sig.append(p[3])
            cen.append(p[2])
            lev.append(p[0] + p[1])
            sky.append(p[0])
    if len(sig) < MIN_ANGLES:
        return None
    s = np.asarray(sig)
    med = float(np.median(s))
    return {"sigma": med, "spread": float(1.4826 * np.median(np.abs(s - med))), "angles": len(s),
            "cx": cx, "cy": cy, "r": float(np.median(cen)), "disc": float(np.median(lev)), "sky": float(np.median(sky))}


class LimbGuard:
    """guards: watches the sharpening at the limb. Profiles across the limb (16 sectors, median of them: a spot or a
    prominence does not count) and the sky beyond are compared with the stack's own: a dark ring inside or outside
    the limb, or the sky's level or noise lifted, is a reason to stop."""

    def __init__(self, img: np.ndarray, limb: dict) -> None:
        a = np.asarray(img, np.float32)
        h, w = a.shape
        self.r0, s = limb["r"], max(limb["sigma"], 0.5)
        yy, xx = np.ogrid[0:h, 0:w]
        yy, xx = (yy - limb["cy"]).astype(np.float32), (xx - limb["cx"]).astype(np.float32)
        r = np.hypot(xx, yy)
        self.out_end = self.r0 + 6 * s + 8
        self.far_end = self.out_end + 30
        sel = (r > self.r0 - 25) & (r < self.far_end)
        self.idx = np.flatnonzero(sel)
        rb = r.ravel()[self.idx]
        self.rbin = np.floor((rb - (self.r0 - 25)) / 0.5).astype(np.int64)
        self.nb = int(self.rbin.max()) + 1
        iy, ix = np.divmod(self.idx, w)
        sector = ((np.arctan2(yy[iy, 0], xx[0, ix]) + np.pi) / (2 * np.pi) * 16).astype(np.int64) % 16
        self.key = sector * self.nb + self.rbin
        self.cnt = np.bincount(self.key, minlength=16 * self.nb).astype(np.float64)
        self.radii = self.r0 - 25 + 0.5 * (np.arange(self.nb) + 0.5)
        far = (r > self.out_end) & (r < self.far_end)
        far[:, -1] = False   # the right-hand neighbour below must exist
        self.far = np.flatnonzero(far)
        self.amp = max(limb["disc"] - limb["sky"], 1e-9)
        self.base = self.measure(a)
        # the sky's noise, at least 0.05 % of the disc: an 8-bit sky can be one flat number (no noise to measure)
        self.noise = max(self.base["sky_noise"], 0.0005 * self.amp)
        self.last = self.base

    @staticmethod
    def _dip(p: np.ndarray) -> float:
        """The deepest dip below the profile's monotone envelope (a ring: a value lower than one further from the
        disc's middle... inside, or further out beyond the limb)."""
        p = p[np.isfinite(p)]
        if not p.size:
            return 0.0
        return float(np.max(np.maximum.accumulate(p[::-1])[::-1] - p))

    def measure(self, a: np.ndarray) -> dict:
        flat = np.asarray(a, np.float64).ravel()
        sums = np.bincount(self.key, weights=flat[self.idx], minlength=16 * self.nb)
        with np.errstate(invalid="ignore", divide="ignore"):
            prof = np.nanmedian(np.where(self.cnt > 0, sums / self.cnt, np.nan).reshape(16, self.nb), axis=0)
        # inside, the light falls towards the limb (limb darkening); outside, it keeps falling into the sky (the
        # aureole): a dip below a value further out is a ring
        res = {"dip_in": self._dip(prof[(self.radii > self.r0 - 25) & (self.radii < self.r0 - 2)]),
               "ring_out": self._dip(prof[self.radii > self.r0 + 1]),
               "sky": 0.0, "sky_noise": 0.0, "has_sky": self.far.size > 200}
        if res["has_sky"]:
            fv = flat[self.far]
            res["sky"] = float(np.median(fv))
            d = (fv - flat[self.far + 1]) / np.sqrt(2)   # neighbour differences: the pixel noise, not the gradient
            res["sky_noise"] = float(1.4826 * np.median(np.abs(d - np.median(d))))
            if res["sky_noise"] == 0.0:
                res["sky_noise"] = float(np.std(d))
        return res

    def reason(self, m: dict) -> str:
        b, amp, noise = self.base, self.amp, self.noise
        if m["dip_in"] - b["dip_in"] > RING_IN * amp:
            return f"a dark ring inside the limb ({100 * (m['dip_in'] - b['dip_in']) / amp:.2f} % of the disc)"
        if m["ring_out"] - b["ring_out"] > max(RING_OUT * amp, 3 * noise):
            return (f"a dark ring outside the limb ({(m['ring_out'] - b['ring_out']) / noise:.1f} sky noise, "
                    f"{100 * (m['ring_out'] - b['ring_out']) / amp:.2f} % of the disc)")
        if m["has_sky"]:
            if m["sky_noise"] > SKY_NOISE_X * noise:
                return f"the sky's noise lifted {m['sky_noise'] / noise:.2f} times"
            if m["sky"] - b["sky"] > max(SKY_LIFT * amp, 3 * noise):
                return f"the sky lifted {(m['sky'] - b['sky']) / noise:.1f} sky noise"
        return ""

    def __call__(self, est: np.ndarray, k: int) -> str:
        self.last = self.measure(est)
        return self.reason(self.last)


def disc_noise(img: np.ndarray, noise: np.ndarray | None, limb: dict | None) -> tuple[float, float, np.ndarray]:
    """(the disc level, the stack's noise as a share of it, the central disc mask) for data_rounds. With the stack's noise image
    (mpstack's even-minus-odd) its spread; without (a spot box) the finest-scale spread of the picture itself
    (neighbour differences: the stack's noise and the finest detail, so it errs on the gentle side)."""
    a = np.asarray(img, np.float32)
    h, w = a.shape
    if limb:
        yy, xx = np.ogrid[0:h, 0:w]
        mask = np.hypot((xx - limb["cx"]).astype(np.float32), (yy - limb["cy"]).astype(np.float32)) < 0.7 * limb["r"]
    else:
        mask = a > 0.7 * np.percentile(a, 99)
    if mask.sum() < 100:
        mask = np.ones_like(a, bool)
    level = float(np.median(a[mask]))
    if noise is not None:
        v = np.asarray(noise, np.float32)[mask]
        sd = float(1.4826 * np.median(np.abs(v - np.median(v))))
    else:
        d = ((a[:, 1:] - a[:, :-1]) / np.sqrt(2))[mask[:, 1:] & mask[:, :-1]]
        sd = float(1.4826 * np.median(np.abs(d - np.median(d))))
    return level, sd / max(level, 1e-9), mask


def _rl_transfer(sigma: float, n: int, shape: tuple[int, int]) -> np.ndarray:
    """What n Richardson-Lucy rounds do to a small change (the linearised RL, a Landweber step): (1-(1-G^2)^n)/G."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    g = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))
    return (1 - (1 - g * g) ** n) / np.maximum(g, 1e-12)


def rounds_from_data(sigma: float, rounds_cap: int, level: float, rel_noise: float, noise: np.ndarray | None,
                     mask: np.ndarray, budget: float = NOISE_BUDGET["strong"]) -> tuple[int, list]:
    """data_rounds: the most rounds (up to ``rounds_cap``) whose sharpened grain stays within ``budget`` of the disc level.
    The noise after n rounds: the stack's own noise image put through the linearised RL (its real grain and
    correlations); without one, white noise of the measured spread. A deep, quiet stack gets more rounds; a shallow,
    noisy one fewer. A wider blur (worse seeing, when sigma is measured) lifts the finest grain more slowly per round,
    so it is allowed more rounds (measured). Returns (rounds, [(n, grain share), ...])."""
    if noise is not None:
        ys, xs = np.nonzero(mask)   # the middle of the disc, at most 512 px square (the noise is the same all over)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        y0, x0 = max(0, cy - 256), max(0, cx - 256)
        mask, noise = mask[y0:y0 + 512, x0:x0 + 512], np.asarray(noise)[y0:y0 + 512, x0:x0 + 512]
        f = np.fft.rfft2(np.where(mask, noise, 0.0).astype(np.float64))
        msum = max(int(mask.sum()), 1)
        shape = mask.shape
    else:
        shape = (128, 128)
        rng = np.random.default_rng(0)
        f = np.fft.rfft2(rng.standard_normal(shape) * rel_noise * level)
        msum = shape[0] * shape[1]
        mask = np.ones(shape, bool)
    trail, best = [], ROUNDS_MIN
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    fine = 1 - np.exp(-2 * np.pi ** 2 * GRAIN_SCALE ** 2 * (fx ** 2 + fy ** 2))   # the grain: finer than ~2 px
    for n in range(1, int(rounds_cap) + 1):
        out = np.fft.irfft2(f * _rl_transfer(sigma, n, shape) * fine, s=shape)
        v = out[mask]
        share = float(np.sqrt(np.sum(v * v) / msum)) / max(level, 1e-9)
        trail.append((n, share))
        if share <= budget:
            best = max(best, n)
        else:
            break
    return max(ROUNDS_MIN, min(best, int(rounds_cap))), trail


def sharpen(img: np.ndarray, strength: str = DEFAULT, noise: np.ndarray | None = None, frames: int | None = None,
            auto: dict | None = None) -> tuple[np.ndarray, dict]:
    """The stack sharpened, and how: sigma from the limb (limb_sigma), the rounds from the stack's noise
    and the blur (data_rounds), the guards at the limb (guards); each falls back to the fixed STRENGTHS when off or not measurable."""
    sw = {**AUTO, **(auto or {})}
    sigma, rounds = STRENGTHS[strength]
    info = {"strength": strength, "sigma": sigma, "sigma_from": "fixed", "rounds_planned": rounds,
            "rounds_from": "fixed", "rounds": rounds, "guard": "", "frames": frames}
    limb = measure_limb(img) if (sw["limb_sigma"] or sw["guards"] or sw["data_rounds"]) else None
    if limb:
        info["limb"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in limb.items()}
    if sw["limb_sigma"]:
        if limb and SIGMA_RANGE[0] <= limb["sigma"] <= SIGMA_RANGE[1]:
            sigma = limb["sigma"]
            info["sigma"], info["sigma_from"] = round(sigma, 3), (f"the limb ({limb['angles']} angles, "
                                                                f"spread {limb['spread']:.2f})")
        else:
            info["sigma_from"] = ("fixed: no limb in the picture" if not limb else
                                  f"fixed: the limb's {limb['sigma']:.2f} px is outside {SIGMA_RANGE}")
    if sw["data_rounds"]:
        level, rel, mask = disc_noise(img, noise, limb)
        cap = max(ROUNDS_MIN, int(round(rounds * float(sw.get("rounds_max_x", ROUNDS_MAX_X)))))
        n, trail = rounds_from_data(sigma, cap, level, rel, noise, mask, NOISE_BUDGET.get(strength, 0.001))
        rounds = n
        info.update(rounds_planned=n, rounds=n, stack_noise=round(rel, 5),
                    rounds_from=(f"the noise budget ({100 * rel:.3f} % stack noise"
                                 f"{' measured' if noise is not None else ' estimated'}"
                                 f"{f', {frames} frames' if frames else ''}; at most {cap})"),
                    noise_after=round(trail[min(n, len(trail)) - 1][1], 5) if trail else None)
    if sw["guards"] and limb:
        guard = LimbGuard(img, limb)
        sharp, kept, why = deconvolve(img, sigma, rounds, check=guard)
        info["rounds"], info["guard"] = kept, (f"stopped after round {kept}: {why}" if why else "passed")
    else:
        sharp = deconvolve(img, sigma, rounds)
        if sw["guards"]:
            info["guard"] = "not run: no limb in the picture"
    return sharp, info


def describe(info: dict) -> str:
    """One line for the job and the TIFF: how the picture was sharpened, and why."""
    t = f"sharpened: sigma {info['sigma']:.2f} px ({info['sigma_from']}), {info['rounds']} rounds"
    if info["rounds_from"] != "fixed":
        t += f" ({info['rounds_from']})"
    if info.get("guard") and info["guard"] != "passed":
        t += f"; guard {info['guard']}"
    return t


def ser_is_colour(ser: Path) -> bool:
    """The SER header's ColorID: 0 mono, 8+ a colour (Bayer/RGB) sensor. Without it the colour
    grid filter below would run on MONO recordings too, blurring the finest scale away before sharpening."""
    import struct  # noqa: PLC0415
    try:
        from . import squeeze  # noqa: PLC0415 - a recording kept compressed: its original header
        with squeeze.open_original(ser) as f:
            h = f.read(22)
        return struct.unpack("<i", h[18:22])[0] >= 8
    except (OSError, struct.error):
        return True   # unknown: the safe side for a colour sensor (no grid made visible)


def no_grid(img: np.ndarray) -> np.ndarray:
    """Takes out the colour sensor's 2-pixel pattern (a [1 2 1]/4 filter both ways: nothing left at that period) before
    sharpening, which would otherwise turn it into a visible grid."""
    from scipy import ndimage as nd  # noqa: PLC0415
    k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    a = nd.convolve1d(np.asarray(img, dtype=np.float32), k, axis=0, mode="reflect")
    return nd.convolve1d(a, k, axis=1, mode="reflect")


def orientation_of(ser: Path) -> dict | None:
    """The turn kept with a recording (solar.py writes it), or None."""
    try:
        o = json.loads(ser.with_name(ser.name + ".orientation.json").read_text())
    except (OSError, ValueError):
        return None
    return o if o.get("rotate_deg") is not None else None


def north_up(img: np.ndarray, orient: dict | None) -> np.ndarray:
    """A picture turned solar north up, east left: mirrored first if the picture is (as the page's CSS does), then
    turned ``rotate_deg`` clockwise. The canvas grows so no corner is cut; the new corners are black."""
    if not orient:
        return img
    from scipy import ndimage as nd  # noqa: PLC0415
    a = np.asarray(img, dtype=np.float32)
    if orient.get("mirrored"):
        a = a[:, ::-1]
    # ndimage turns anticlockwise as seen (rows down) for a positive angle: clockwise is negative
    return np.maximum(nd.rotate(a, -float(orient["rotate_deg"]), reshape=True, order=3, mode="constant", cval=0.0), 0)


def to16(img: np.ndarray, top: float) -> np.ndarray:
    return (np.clip(img / max(top, 1e-6), 0, 1) * 65535).astype(np.uint16)


@dataclass
class Job:
    state: str = "idle"   # idle | working | done | failed
    ser: str = ""
    strength: str = ""
    step: str = ""
    error: str = ""
    files: list = field(default_factory=list)
    started: float = 0.0
    finished: float = 0.0
    where: str = ""        # this rig, or the processing computer that made it
    sharpening: dict = field(default_factory=dict)   # the sigma, rounds and guard, and why


class SolarSharpen:
    def __init__(self, data_dir: Path, telescope: str = "") -> None:
        self.data_dir = Path(data_dir)
        t = (telescope or "").lower()
        self.halpha = any(w in t for w in ("lunt", "h-alpha", "halpha", "h alpha", "coronado", "daystar"))
        self.job = Job()
        self._lock = threading.Lock()
        self.router = None   # wherestack.Router (set by the app): here or on a processing computer

    def status(self) -> dict:
        return dict(self.job.__dict__)

    def _resolve(self, rel: str) -> Path:
        rel = str(rel or "").lstrip("/")
        p = (self.data_dir / rel)
        root = (self.data_dir / "Sun")
        ok = rel.startswith("Sun/") and ".." not in Path(rel).parts and p.suffix == ".ser"
        from . import squeeze  # noqa: PLC0415
        if not ok or not squeeze.exists(p):   # a recording kept compressed is read through squeeze
            raise ValueError("not a Sun recording")
        if not str(p.resolve()).startswith(str(root.resolve()) + os.sep):
            raise ValueError("not a Sun recording")
        return p

    def picture(self, ser_rel: str) -> Path:
        q = Path(str(self._resolve(ser_rel).with_suffix("")) + "_sharp.png")
        if not q.is_file():
            raise ValueError("not sharpened yet")
        return q

    def start(self, ser_rel: str, strength: str = DEFAULT) -> dict:
        if strength not in STRENGTHS:
            raise ValueError(f"strength is {' or '.join(STRENGTHS)}")
        ser = self._resolve(ser_rel)
        with self._lock:
            if self.job.state == "working":
                raise ValueError("a picture is being sharpened: wait for it")
            self.job = Job("working", ser_rel, strength, "stacking the sharpest frames", started=time.time())
        threading.Thread(target=self._make, args=(ser, strength), name="solarsharp", daemon=True).start()
        return self.status()

    def _make(self, ser: Path, strength: str) -> None:
        if self.router is None:
            return self._make_here(ser, strength)
        try:
            import struct as _st  # noqa: PLC0415
            from . import squeeze  # noqa: PLC0415
            with squeeze.open_original(ser) as f:
                h = f.read(178)
            w, ht, depth, n = _st.unpack("<iii", h[26:38]) + (_st.unpack("<i", h[38:42])[0],)
            frame_mb = w * ht * 2 / 1e6
            rel = str(ser.relative_to(self.data_dir))
            files = [rel]
            for o in (ser.with_name(ser.name + ".orientation.json"), ser.with_suffix(".orientation.json")):
                if o.is_file():
                    files.append(str(o.relative_to(self.data_dir)))
                    break
            kind = "halpha" if self.halpha and ser.name.startswith("sun_") else "sun"

            def here() -> list:
                self._make_here(ser, strength)
                if self.job.state == "failed":
                    raise RuntimeError(self.job.error)
                return list(self.job.files)

            def step(text: str) -> None:
                self.job.step = text[:200]
            r = self.router.run(kind, files, squeeze.original_size(ser) / 1e6, here,
                                {"strength": strength, "halpha": self.halpha, "stem": ser.stem},
                                n_frames=n, frame_mb=frame_mb, step=step)
            self.job.files = r["files"]
            self.job.where = r["where"]
            if self.job.state != "done":
                self.job.state = "done"
                self.job.step = f"made on {r['where']} ({r['why']})"
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.job.state, self.job.error = "failed", str(exc)
            self.job.finished = time.time()
        finally:
            if not self.job.finished:
                self.job.finished = time.time()

    def _make_here(self, ser: Path, strength: str) -> None:
        try:
            noise = None
            if ser.name.startswith("sun_"):   # the whole disk: patch by patch
                self.job.step = "stacking patch by patch (each part of the disk its own sharp moments)"
                img, used, n, noise = mpstack.stack(ser, with_noise=True)
            else:
                img, _t0, used, n, noise = sunreport.stack(ser, with_noise=True)
            if ser_is_colour(ser):   # a mono sensor has no 2-pixel pattern: its finest detail is kept
                img = no_grid(img)
                noise = no_grid(noise) if noise is not None else None
            self.job.step = f"sharpening ({used} of {n} frames stacked)"
            sharp, info = sharpen(img, strength, noise=noise, frames=used)
            top = float(np.percentile(img, 99.9))
            orient = orientation_of(ser)
            if orient:
                self.job.step = "turning solar north up"
                img, sharp = north_up(img, orient), north_up(sharp, orient)
            how = (f"solar north up (turned {orient['rotate_deg']:.1f} deg"
                   f"{', mirrored' if orient.get('mirrored') else ''})" if orient
                   else "not turned: the recording has no orientation")
            self.job.sharpening = info
            self.job.files = self.write(ser, img, sharp, top, how, describe(info))
            if self.halpha and ser.name.startswith("sun_"):
                self.job.step = "the H-alpha finish"
                self.job.files += self.write_halpha(ser, img, how)
            self.job.state, self.job.step = "done", f"{used} of {n} frames stacked, {strength}: {describe(info)}, {how}"
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.job.state, self.job.error = "failed", str(exc)
        finally:
            self.job.finished = time.time()

    @staticmethod
    def write_halpha(ser: Path, img: np.ndarray, how: str = "") -> list[str]:
        from PIL import Image  # noqa: PLC0415
        grey, orange = mpstack.halpha_finish(img)
        stem = ser.with_suffix("")
        out = []
        p = Path(f"{stem}_halpha.tif")
        tmp = p.with_name(p.name + ".part")
        Image.fromarray((grey * 65535).astype(np.uint16)).save(tmp, format="TIFF",
                                                               tiffinfo={270: f"AstroCave: the Sun in H-alpha, {how}"})
        os.replace(tmp, p)
        out.append(p.name)
        for name, a in (("_halpha.png", grey), ("_halpha_orange.png", orange)):
            q = Path(f"{stem}{name}")
            Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(q)
            out.append(q.name)
        return out

    @staticmethod
    def write(ser: Path, img: np.ndarray, sharp: np.ndarray, top: float, how: str = "", sharpened: str = "") -> list[str]:
        from PIL import Image  # noqa: PLC0415
        stem = ser.with_suffix("")
        out = []
        for name, a in (("_stack.tif", img), ("_sharp.tif", sharp)):
            p = Path(f"{stem}{name}")
            tmp = p.with_name(p.name + ".part")
            note = f"AstroCave: the Sun, {how}" + (f"; {sharpened}" if sharpened and name == "_sharp.tif" else "")
            Image.fromarray(to16(a, top)).save(tmp, format="TIFF", tiffinfo={270: note})
            os.replace(tmp, p)
            out.append(p.name)
        p = Path(f"{stem}_sharp.png")
        Image.fromarray((np.clip(sharp / max(top, 1e-6), 0, 1) * 255).astype(np.uint8)).save(p)
        out.append(p.name)
        return out
