"""Search a target's nights for anything that changed: new or brighter, fainter or gone, moving.

Ported from the first blink search (which found Nova M31 2025-10a, and 822 other "candidates", nearly all
from a one-frame night, a light-pollution-filter night and a reference with a clouded hour in it). The search
itself is the same; what changed is what a spot must pass before it is shown:

  1. the night: its filter must be CV (same fingerprint as follow uses), and it needs MIN_FRAMES frames after the
     cloud gate (a single frame cannot tell a cosmic ray from a star)
  2. the reference: the deepest CV night; its plate solve confirmed on catalogue stars
  3. each night aligned to the reference, matched in sky, star size, brightness (a smooth map over the frame) and
     the faint-to-bright trend; night minus reference judged against MEASURED aperture noise
  4. a spot: star-shaped, not a misalignment pair, a real change (6x the noise and at least half the light)
  5. NEW: it must show in BOTH halves of its night (3x each half's noise): a cosmic ray, a satellite glint or a hot
     pixel is in one half only; a mover is in both, at different places
  6. NEW: a night measured poorly when it has more than MAX_PER_NIGHT spots or its steady stars scatter more than
     MAX_STAR_SCATTER against the reference; what is seen only on such nights is listed last, as likely artefacts
  7. NEW: spots are grouped by sky position over all nights (a source); one beside a much brighter star is flagged
     (a subtraction leftover is likely)
  8. who is it: VSX (variables, novae), the MPE M 31 nova catalogue, SkyBoT (asteroids and comets at that time);
     the position and time only are sent. Gaia says whether a catalogued star sits there.
  9. a rough brightness from Gaia stars in the same image (G, not V: for finding, never for reporting)
 10. NEW (M 81: 22 false "new" sources, every one a catalogued Gaia star, 13 of them all 1.47-1.64x
     brighter against a 300 s reference from a year before):
     a. many changes with the same ratio: when COMMON_MIN or more spots on stars that were already there changed by
        the same factor (within COMMON_LN), those spots are a mismatch with the reference (calibration, filter,
        exposure), not stars changing together. Only those spots are set aside, never the night: a new star (little
        light in the reference) is never part of such a group (marking whole nights poor once hid Nova M31
        2025-10a behind "an artefact of that night");
     b. flat-topped stars: a star whose peak is low for its light (clipped in the reference's frames) is masked
        like the brightest pixels already were;
     c. a reference of another setup than the newest night (camera, exposure, binning, focal length) is named in
        the report (the deepest night stays the reference: a shallow same-setup one was tried and was worse).
 11. NEW (M 106, M 81 and M 101):
     a. three or more stars agreeing within COMMON_TIGHT_LN are a mismatch too, and a spot counts as on a star when
        the reference has ON_STAR times the noise there;
     b. the newest setup's deepest night is the reference when it has SAME_SETUP_DEPTH of the deepest's exposure;
     c. a catalogued star changed on one shallow night only (under SHALLOW of the reference's exposure) is held;
     d. a catalogued star fainter on one night only is held until a second night agrees.

Nothing here measures for AAVSO: a source worth reporting is followed with the follow job (target.follow), which
does the photometry with every check.

    python -m acave_transients.search --frames "M 31" --out search-m31 FOLDER [FOLDER ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from .packed import fits  # frames kept compressed (.fz/.zst) read too
from scipy import ndimage
from scipy.spatial import cKDTree

from . import (ENGINE_VERSION, advisor, align, blink, calib, checks, framecheck, framephot, frames, inject, motion, quality, realbogus,
               samenight, samenight_score, variables)

MIN_FRAMES = 3          # a night with fewer (after the cloud gate) is not searched
SIGMA = 6.0             # a spot in the difference: this many times the local noise
HALF_SIGMA = 3.0        # and in each half of the night: this many times that half's aperture noise
MAX_PER_NIGHT = 25      # more spots than this: the night subtracted badly
MAX_STAR_SCATTER = 0.15 # steady stars scattering more than this (night/reference, robust, in ln): the night measured
                        # poorly (one M 31 night's frames did not line up in parts of the field, single stars
                        # jumped 0.03-1.9x frame to frame, and 10 steady G 14 stars read "gone"; good nights 0.09-0.12)
GROUP_PX = 2.0          # spots this close (reference pixels) on different nights are one source
BRIGHT_RATIO = 20.0     # a star this many times the spot's change ...
BRIGHT_FWHM = 3.0       # ... within this many star widths: the spot may be its subtraction leftover
VSX_ARCSEC, ASTEROID_ARCSEC = 10.0, 20.0
COMMON_MIN = 5          # this many changes on stars already in the reference ...
COMMON_LN = 0.15        # ... sharing one ratio (night / reference, within this in ln): a mismatch, not changes
COMMON_TIGHT_MIN = 3    # M 106: 3 Gaia stars all x1.49-1.51 on one night: so few, but agreeing within
COMMON_TIGHT_LN = 0.04  # ... this (max - min, in ln: about 4 %), are a mismatch too (still at least half the spots)
ON_STAR = 10.0          # a spot is on a star already in the reference when its light there is this many times the
                        # noise (M 101: 7 G 14-15 stars all ~0.5x straddled the old 20x and were missed)
SAME_SETUP_DEPTH = 0.35 # the deepest night of the newest night's setup is the reference when it has this share of
                        # the deepest night's exposure (M 81: four G 13-15 stars 1.75-2.3x on every
                        # newer 60 s night against an older 5x300 s reference; M 31's 20x300 s stays: 600 s is 0.1 of it)
SHALLOW = 0.35          # a night with under this share of the reference's exposure is shallow: a catalogued star
                        # seen changed only there is held until a second night agrees (M 101: 6x60 s
                        # against 30x60 s, seven G 14-15 stars "fainter" ~0.5x)
FLAT_PEAK = 0.7         # a bright star whose peak per light is under this share of the typical one: flat-topped
SHARP_FRAC = 0.6        # a spot narrower than this share of its night's star width (or SHARP_MIN_PX) is a hot pixel or a
SHARP_MIN_PX = 1.8      # cosmic ray (Cygnus R4C2: 1.1-2.3 px spots, stars 3+ px)
UA = {"User-Agent": "AstroCave transient engine (amateur observatory)"}
M31_NAMES = {"m31", "m 31", "ngc224", "ngc 224", "andromeda", "andromeda galaxy"}


SIG_AP_FWHM = 0.8       # the significance tests use an aperture this many star widths across (r 2-5 px);
                        # r=5 everywhere hid faint compact spots: (5222) Ioffe on M 74, plain to the eye, was 1.9
                        # sigma at r=5 and 11.5 at r=2. Light and magnitudes are still measured at r=5. 0 = the old way.
FAINT_SIGMA = 2.5       # spots this strong (under SIGMA) are kept only to link a mover over nights
LINK_MIN_NIGHTS = 3     # a mover linked over this many nights at least ...
DEEP_REF_NIGHTS = 3     # less noise: the reference is the median of the best nights
DEEP_REF_FWHM = 1.15    # ... as sharp as the reference night (star width at most this many times its own)
DEEP_REF_NOISE = 1.2    # ... and as quiet (background scatter, matched to it, at most this many times its own).
                        # As sharp alone let a twilight night (sky 5x) and a Moon night in, and the median of
                        # them cost 0.1-0.2 mag of depth instead of gaining it
LINK_MIN_SOLID = 2      # (M 106 S1): ... of which this many show it on their own (not faint links): one
                        # camera mark plus two noise spots (S/N 2.7, 3.7) made a "mover" nobody else saw
LINK_RATE = (0.02, 3.0) # ... moving this fast (degrees a day: slower is a star misaligned; faster, a satellite)
LINK_TOL = 10.0         # arcsec, plus LINK_CURVE x (days from the pair)^2 for a path that bends (1991 PN13: ~26"/day^2)
LINK_CURVE = 20.0
LINK_FIT = 5.0          # arcsec: the chain's spots round a smooth (quadratic) path, RMS
HISTORY_MAX = 15        # finds that get the public record and a survey picture (the first, worth-a-look ones)
DISMISS_ARCSEC = 8.0   # a dismissed point covers its source on later searches (alignment is ~1-2 arcsec)


def say(s: str) -> None:
    print(time.strftime("%H:%M:%S"), s, flush=True)


# ------------------------------------------------------------------------------------------------ measuring
def aperture(img: np.ndarray, xy: np.ndarray, r: int = 5) -> np.ndarray:
    """The light of each spot inside a radius-r circle, less the median of a ring round it."""
    yy, xx = np.mgrid[-r - 4:r + 5, -r - 4:r + 5]
    rr = np.hypot(yy, xx)
    inner, ring = rr <= r, (rr > r + 1) & (rr <= r + 4)
    out = []
    for x, y in np.asarray(xy, float).reshape(-1, 2):
        x, y = int(round(x)), int(round(y))
        if y - r - 4 < 0 or x - r - 4 < 0:
            out.append(np.nan); continue
        p = img[y - r - 4:y + r + 5, x - r - 4:x + r + 5]
        if p.shape != rr.shape:
            out.append(np.nan); continue
        out.append(float(p[inner].sum() - np.median(p[ring]) * inner.sum()))
    return np.array(out)


def aperture_noise(img: np.ndarray, mask: np.ndarray, n: int = 3000, r: int = 5) -> float:
    """The robust spread of aperture sums at random places inside the mask: the noise of a star-sized spot,
    measured (stacking and aligning smooth the pixels, so per-pixel noise understates it)."""
    rng = np.random.default_rng(1)
    ys, xs = np.nonzero(mask[::7, ::7])
    if not len(ys):
        return float("inf")
    pick = rng.choice(len(ys), min(n, len(ys)), replace=False)
    sums = aperture(np.nan_to_num(img), np.stack([xs[pick] * 7, ys[pick] * 7], axis=1).astype(float), r)
    sums = sums[np.isfinite(sums)]
    return float(1.4826 * np.median(np.abs(sums - np.median(sums)))) if len(sums) else float("inf")


def psf_width(img: np.ndarray) -> float:
    """The median FWHM (px) of bright unsaturated stars (second moments)."""
    st = align.stars(img, 120)
    top = 0.8 * np.nanmax(img)
    w = []
    yy, xx = np.mgrid[-5:6, -5:6]
    for x, y, _ in st:
        x, y = int(round(x)), int(round(y))
        p = np.clip(img[y - 5:y + 6, x - 5:x + 6], 0, None)
        if p.shape != (11, 11) or p.max() > top:
            continue
        t = p.sum()
        my, mx = (p * yy).sum() / t, (p * xx).sum() / t
        w.append(2.3548 * np.sqrt(((p * (yy - my) ** 2).sum() + (p * (xx - mx) ** 2).sum()) / (2 * t)))
    return float(np.median(w)) if w else 3.0


def ratio_map(xy: np.ndarray, ratio: np.ndarray, shape) -> np.ndarray:
    """A smooth brightness ratio over the frame (no flats: vignetting differs wherever the target sat on the
    sensor): log(ratio) as a 2nd-order surface, outliers clipped; one number when there are too few stars."""
    if len(ratio) < 30:
        return np.full(shape, float(np.median(ratio)) if len(ratio) else 1.0, np.float32)
    h, w = shape
    x, y, v = xy[:, 0] / w - 0.5, xy[:, 1] / h - 0.5, np.log(ratio)
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    keep = np.ones(len(v), bool)
    for _ in range(4):
        c, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
        r = v - A @ c
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-9
        keep = np.abs(r) < 3 * s
    gy, gx = np.mgrid[0:h:16, 0:w:16]
    gx, gy = gx / w - 0.5, gy / h - 0.5
    small = np.exp(c[0] + c[1] * gx + c[2] * gy + c[3] * gx * gx + c[4] * gx * gy + c[5] * gy * gy).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def flux_trend(fr: np.ndarray, fn: np.ndarray) -> tuple[float, float]:
    """log(night/ref) = a + b * log(ref), outliers clipped: (a, b)."""
    if len(fr) < 30:
        return 0.0, 0.0
    x, y = np.log(fr), np.log(fn / fr)
    keep = np.ones(len(x), bool)
    for _ in range(4):
        b, a = np.polyfit(x[keep], y[keep], 1)
        r = y - (a + b * x)
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-9
        keep = np.abs(r) < 3 * s
    return float(a), float(b)


def _shape(p: np.ndarray):
    """(centroid dx, dy, FWHM, elongation) of a positive 11x11 patch, or None."""
    t = p.sum()
    if t <= 0 or p.shape != (11, 11):
        return None
    yy, xx = np.mgrid[-5:6, -5:6]
    my, mx = (p * yy).sum() / t, (p * xx).sum() / t
    sxx, syy = (p * (xx - mx) ** 2).sum() / t, (p * (yy - my) ** 2).sum() / t
    sxy = (p * (xx - mx) * (yy - my)).sum() / t
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    ell = np.sqrt(max(tr * tr / 4 - det, 0))
    return mx, my, 2.3548 * np.sqrt(tr / 2), (tr / 2 + ell) / max(tr / 2 - ell, 1e-3)


def _half_peak(dh: np.ndarray, x: int, y: int, r: int = 8):
    """Where a half-night difference is brightest near (x, y), smoothed: (x, y) or None."""
    win = dh[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    if not win.size:
        return None
    sm = cv2.GaussianBlur(np.nan_to_num(win).astype(np.float32), (0, 0), 1.2)
    j, i = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return float(max(0, x - r) + i), float(max(0, y - r) + j)


def sig_radius(img: np.ndarray) -> int:
    """The aperture radius for the significance tests: SIG_AP_FWHM star widths, 2-5 px (5 when switched off)."""
    if not SIG_AP_FWHM:
        return 5
    return int(np.clip(round(SIG_AP_FWHM * psf_width(np.nan_to_num(img))), 2, 5))


def find(night: np.ndarray, ref: np.ndarray, h1, h2, mask: np.ndarray, trend=(0.0, 0.0),
         sigma: float = SIGMA, faint: list | None = None, zmap: np.ndarray | None = None,
         rejects: list | None = None, sig_r: int | None = None,
         trace: list | None = None) -> tuple[list[dict], Counter]:
    """Spots where the night differs from the reference (both matched already). (spots, {reason: count left out}).
    ``faint`` (a list) also collects star-shaped new spots between FAINT_SIGMA and the search's limit: never sources
    by themselves, only links of a mover over several nights (M 33: 1991 PN13 at 15.8-15.9 on three nights
    was under the 6-sigma cut, plain to the eye). ``zmap``: a significance image to find the spots on in place
    of the smoothed difference over local noise (ZOGY's Scorr, zogy.py); every check after is the same."""
    expect = lambda f: f * np.exp(trend[0] + trend[1] * np.log(f)) if f > 0 else 0.0
    d = night - ref
    ap_night, ap_diff = aperture_noise(night, mask), aperture_noise(d, mask)
    halves = [h for h in (h1, h2) if h is not None]
    dh = [np.nan_to_num(h - ref) for h in halves] if len(halves) == 2 else []
    rs = sig_r or sig_radius(night)
    ap_s = aperture_noise(d, mask, r=rs)                 # the significance tests' noise (a star-sized aperture)
    ap_h = [aperture_noise(x, mask, r=rs) for x in dh]
    loc = 1.4826 * ndimage.median_filter(np.abs(d - ndimage.median_filter(d, 15))[::4, ::4], 15)
    noise = cv2.resize(loc, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR) + 1e-6
    z = cv2.GaussianBlur(np.nan_to_num(d), (0, 0), 1.2) / noise if zmap is None else np.nan_to_num(zmap)
    noise_med = float(np.median(noise[mask])) if mask.any() else 1.0
    out, why = [], Counter()

    def T(x, y, z, sign, rule, **nums):   # every decision at every spot, for "why not caught?" (whynot.py)
        if trace is not None:
            trace.append({"x": float(x), "y": float(y), "sigma": round(float(z), 1), "sign": sign, "rule": rule,
                          "aperture_r": rs, **{k: (round(float(v), 2) if isinstance(v, (int, float, np.floating)) else v)
                                               for k, v in nums.items()}})
    for sign in (1, -1):
        zz = z * sign
        lo = min(sigma, FAINT_SIGMA) if (faint is not None and sign > 0) else sigma
        pk = (zz == ndimage.maximum_filter(zz, 11)) & (zz > lo) & mask
        for y, x in zip(*np.nonzero(pk)):
            s = _shape(np.clip(np.nan_to_num(sign * d[y - 5:y + 6, x - 5:x + 6]), 0, None))
            if s is None:
                continue
            mx, my, fwhm, elong = s
            if elong > 2.5 or not 1.0 <= fwhm <= 6.0:
                T(x, y, zz[y, x], sign, "not star-shaped", fwhm_px=fwhm, elongation=elong, fwhm_limits="1-6 px",
                  elongation_limit=2.5)
                why["not star-shaped (a trail or a smear)"] += 1; continue
            win = zz[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
            if np.nanmin(win) < -0.5 * zz[y, x]:
                T(x, y, zz[y, x], sign, "a bright and dark pair", dark_beside=float(np.nanmin(win)))
                why["a bright and dark pair (a star slightly misaligned)"] += 1
                if rejects is not None and sign > 0 and zz[y, x] > sigma:
                    rejects.append({"x": float(x + mx), "y": float(y + my), "sigma": round(float(zz[y, x]), 1),
                                    "fwhm_px": round(float(fwhm), 2), "why": "pair"})
                continue
            xy = np.array([[x, y]], float)
            got_n, got_r = aperture(np.nan_to_num(night), xy)[0], aperture(np.nan_to_num(ref), xy)[0]
            if not (np.isfinite(got_n) and np.isfinite(got_r)):
                continue
            want = expect(got_r)
            change = sign * (got_n - want)
            sn_, sr_ = aperture(np.nan_to_num(night), xy, rs)[0], aperture(np.nan_to_num(ref), xy, rs)[0]
            want_s = expect(sr_)
            change_s = sign * (sn_ - want_s) if np.isfinite(sn_) and np.isfinite(sr_) else -np.inf
            base = want if sign < 0 else max(want, 0.0)
            local = max(1.0, noise[y, x] / noise_med)   # more noise in a galaxy's bright core
            csig = change_s / (ap_s * local) if ap_s > 0 else 0.0
            if faint is not None and sign > 0 and (zz[y, x] <= sigma or change_s < 6 * ap_s * local) \
                    and change_s >= FAINT_SIGMA * ap_s * local and not (base > 0 and change < 0.5 * base):
                faint.append({"x": float(x + mx), "y": float(y + my), "sigma": round(float(zz[y, x]), 1),
                              "fwhm_px": round(float(fwhm), 2), "change": float(change), "night_light": float(got_n),
                              "ref_light": float(got_r), "faint": True})
                T(x, y, zz[y, x], sign, "faint list only", change_sigma=csig, needed_sigma=6, detector_cut=sigma)
                continue
            if zz[y, x] <= sigma:
                T(x, y, zz[y, x], sign, "under the detector's cut", detector_cut=sigma, change_sigma=csig)
                continue
            if change_s < 6 * ap_s * local or (base > 0 and change < 0.5 * base):
                T(x, y, zz[y, x], sign, "too small a change", change_sigma=csig, needed_sigma=6,
                  change_vs_reference=(change / base if base > 0 else None))
                why["too small a change for the noise there"] += 1; continue
            if sign < 0 and (not np.isfinite(got_r) or got_r < 10 * ap_night):
                T(x, y, zz[y, x], sign, "fainter, but the night could not show it")
                why["fainter, but the night could not have shown it clearly"] += 1; continue
            c = {"x": float(x + mx), "y": float(y + my), "sigma": round(float(zz[y, x]), 1), "fwhm_px": round(float(fwhm), 2),
                 "kind": "brighter / new" if sign > 0 else "fainter / gone", "change": float(change),
                 "night_light": float(got_n), "ref_light": float(got_r)}
            if len(dh) == 2:
                need = [HALF_SIGMA * a * local for a in ap_h]
                ch = [sign * (aperture(np.nan_to_num(hh), xy, rs)[0] - want_s) for hh in halves]
                c["half_sigma"] = [round(float(v / a), 1) if a > 0 else None for v, a in zip(ch, ap_h)]
                both = all(np.isfinite(v) and v >= n_ for v, n_ in zip(ch, need))
                if sign > 0:
                    pa, pb = (_half_peak(x_, x, y) for x_ in dh)
                    if pa and pb:
                        shift = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
                        c["shift_px"] = round(shift, 2)
                        if shift > 1.5:   # a mover: each half's spot where it was, each significant on its own
                            sa, sb = aperture(dh[0], np.array([pa]), rs)[0], aperture(dh[1], np.array([pb]), rs)[0]
                            if sa >= need[0] and sb >= need[1]:
                                c["kind"], c["half_xy"] = "moving", [pa, pb]
                                T(x, y, zz[y, x], sign, "found (moving)", change_sigma=csig, half_sigma=c["half_sigma"])
                                out.append(c); continue
                if not both:
                    T(x, y, zz[y, x], sign, "in one half of the night only", change_sigma=csig,
                      half_sigma=c["half_sigma"], needed_half_sigma=HALF_SIGMA)
                    why["in one half of the night only (a cosmic ray, a glint, a hot pixel)"] += 1
                    if rejects is not None and sign > 0:
                        rejects.append({**c, "why": "one half"})
                    continue
            else:
                c["half_sigma"] = None
            T(x, y, zz[y, x], sign, "found", change_sigma=csig, half_sigma=c.get("half_sigma"))
            out.append(c)
    # a mover leaves two spots in the full stack (half its light at each end): one source, kept once
    kept: list[dict] = []
    for c in sorted(out, key=lambda c: -c["sigma"]):
        if c["kind"] == "moving" and any(k["kind"] == "moving" and all(np.hypot(a[0] - b[0], a[1] - b[1]) < 2.0
                                                                        for a, b in zip(c["half_xy"], k["half_xy"])) for k in kept):
            continue
        kept.append(c)
    return kept, why


# ------------------------------------------------------------------------------------------------ a night against the reference
def compare(S: dict, R: dict, ref_bg: np.ndarray, M: np.ndarray, sat: np.ndarray, fw_r: float) -> dict:
    """One night (stack parts) aligned and matched to the reference: {"im", "ref", "h1", "h2", "mask", "trend",
    "scale", "fwhm"}."""
    shape = R["full"].shape
    im, i1, i2 = (align.warp(x, M, shape) if x is not None else None for x in (S["full"], S["h1"], S["h2"]))
    valid = np.isfinite(im) & np.isfinite(R["full"])
    bi = align.background(np.nan_to_num(im))
    im, i1, i2 = ((np.nan_to_num(x) - bi) if x is not None else None for x in (im, i1, i2))
    im0 = im                     # unblurred, for ZOGY (it needs each image at its own star size)
    rf = ref_bg.copy()
    fw_n = psf_width(im)
    blur = np.sqrt(abs(fw_n ** 2 - fw_r ** 2)) / 2.3548
    if fw_n < fw_r and blur > 0.2:
        im, i1, i2 = (cv2.GaussianBlur(x, (0, 0), blur) if x is not None else None for x in (im, i1, i2))
    elif blur > 0.2:
        rf = cv2.GaussianBlur(rf, (0, 0), blur)
    ps = align.stars(im, 600)
    tree = cKDTree(R["stars"][:, :2])
    dd, j = tree.query(ps[:, :2], 1, distance_upper_bound=2.0)
    ok = np.isfinite(dd)
    fn, fr = aperture(im, ps[ok, :2]), aperture(rf, R["stars"][j[ok], :2])
    good = (fn > 0) & (fr > 0)
    kmap = ratio_map(ps[ok][good, :2], fr[good] / fn[good], shape)
    im, i1, i2 = ((x * kmap) if x is not None else None for x in (im, i1, i2))
    im0 = im0 * kmap
    rs_all = align.stars(rf, 2000)
    fr_all, fn_all = aperture(rf, rs_all[:, :2]), aperture(im, rs_all[:, :2])
    okf = (fr_all > 0) & (fn_all > 0) & np.isfinite(fn_all)
    trend = flux_trend(fr_all[okf], fn_all[okf])
    cov = align.warp(S["cover"], M, shape)
    good_cov = (np.nan_to_num(cov) >= 0.8) & (R["cover"] >= 0.8)
    mask = ndimage.binary_erosion(valid & good_cov, iterations=15) & ~sat
    return {"im": im, "ref": rf, "h1": i1, "h2": i2, "mask": mask, "trend": trend, "scale": float(np.median(kmap)), "fwhm": fw_n,
            "im0": im0, "ref0": ref_bg, "fwhm_ref": fw_r}


ZOGY_TILES = True   # ZOGY tile by tile, each tile its own measured star shape (zogy.scorr_tiled)
DETECTOR = "zogy"   # ZOGY by default; "zogy" (zogy.py) or "blur" (the smoothed difference over local noise); --detector chooses


def detect_map(C: dict, ref_stars: np.ndarray, detector: str) -> np.ndarray | None:
    """The significance image ``find`` looks on: ZOGY's Scorr, or None for the search's own."""
    if detector != "zogy":
        return None
    from . import zogy
    if ZOGY_TILES:
        return zogy.scorr_tiled(C["im0"], C["ref0"], C["fwhm"], C["fwhm_ref"], C["mask"], ref_stars)["scorr"]
    return zogy.scorr(C["im0"], C["ref0"], C["fwhm"], C["fwhm_ref"], C["mask"], ref_stars)["scorr"]


def star_scatter(C: dict, ref_stars: np.ndarray) -> float:
    """How much steady stars disagree with the reference after matching: the robust spread of ln(night / expected)
    over the reference's stars (the faint-to-bright trend taken out)."""
    st = ref_stars[:3000, :2]
    fn, fr = aperture(C["im"], st), aperture(C["ref"], st)
    ok = np.isfinite(fn) & np.isfinite(fr) & (fn > 0) & (fr > 0)
    if ok.sum() < 30:
        return float("nan")
    a, b = C["trend"]
    lr = np.log(fn[ok] / fr[ok]) - (a + b * np.log(fr[ok]))
    return float(1.4826 * np.median(np.abs(lr - np.median(lr))))


# ------------------------------------------------------------------------------------------------ sources
def common_ratio(found: list[dict], noise: float) -> tuple[int, float] | None:
    """(how many, the ratio) when spots on stars already in the reference (at least half of them) changed by the
    same factor: COMMON_MIN or more within COMMON_LN, or COMMON_TIGHT_MIN or more within COMMON_TIGHT_LN of each
    other. The night against the reference is off for those stars, not the stars. Those spots get "common": the
    ratio. A new star (little light in the reference) is never one of them."""
    on = [c for c in found if c.get("kind") != "moving" and c.get("ref_light", 0) > ON_STAR * max(noise, 1e-9)
          and c.get("night_light", 0) > 0]
    if len(on) < COMMON_TIGHT_MIN:
        return None
    lr = np.log([c["night_light"] / c["ref_light"] for c in on])
    med = float(np.median(lr))
    pick = np.abs(lr - med) < COMMON_LN
    if not (pick.sum() >= COMMON_MIN and pick.sum() >= 0.5 * len(on)):
        # the tightest agreeing group: the longest run of sorted ratios spanning no more than COMMON_TIGHT_LN
        o = np.sort(lr)
        best = (0, 0)
        for i in range(len(o)):
            j = int(np.searchsorted(o, o[i] + COMMON_TIGHT_LN, side="right"))
            if j - i > best[1] - best[0]:
                best = (i, j)
        lo, hi = o[best[0]], o[best[1] - 1]
        pick = (lr >= lo) & (lr <= hi)
        if not (pick.sum() >= COMMON_TIGHT_MIN and pick.sum() >= 0.5 * len(on)):
            return None
        med = float(np.median(lr[pick]))
    ratio = float(np.exp(med))
    for c, k in zip(on, pick):
        if k:
            c["common"] = round(ratio, 2)
    return int(pick.sum()), ratio


PEER_SPAN = 1.6       # stars within this factor of a spot's reference light are its peers
PEER_MIN = 8
PEER_SIGMAS = 3.0     # a spot within this many robust spreads of its peers' ratio changed like them


def like_peers(found: list[dict], C: dict, ref_stars: np.ndarray, noise: float) -> int:
    """(M 106 at dawn: three G 11.8-12.5 stars x1.49-1.59 once darks were subtracted, just
    outside the common-ratio check's 4 %): a spot on a star already in the reference that changed by the same factor
    as the other stars of its brightness that night (their median, within PEER_SIGMAS of their spread) measured like
    them: a mismatch of that night at that brightness, not a change. Such spots get "common" like the common-ratio
    ones. A new star (little light in the reference) is never one."""
    on = [c for c in found if c.get("kind") != "moving" and c.get("ref_light", 0) > ON_STAR * max(noise, 1e-9)
          and c.get("night_light", 0) > 0 and not c.get("common")]
    if not on:
        return 0
    st = np.asarray(ref_stars)[:3000, :2]
    fr = aperture(C["ref"], st)
    fn = aperture(C["im"], st)
    ok = np.isfinite(fr) & np.isfinite(fn) & (fr > 0) & (fn > 0)
    st, fr, fn = st[ok], fr[ok], fn[ok]
    n = 0
    for c in on:
        near = np.hypot(st[:, 0] - c["x"], st[:, 1] - c["y"]) > 10
        peer = near & (fr > c["ref_light"] / PEER_SPAN) & (fr < c["ref_light"] * PEER_SPAN)
        if peer.sum() < PEER_MIN:
            continue
        lr = np.log(fn[peer] / fr[peer])
        med = float(np.median(lr))
        mad = float(1.4826 * np.median(np.abs(lr - med)))
        mine = float(np.log(c["night_light"] / c["ref_light"]))
        if abs(mine - med) <= max(PEER_SIGMAS * mad, 0.08):
            c["common"] = round(float(np.exp(mine)), 2)
            c["peers"] = int(peer.sum())
            n += 1
    return n


def flat_topped(ref_bg: np.ndarray, stars: np.ndarray, radius: int = 10) -> tuple[np.ndarray, int]:
    """A mask round the reference's flat-topped stars (clipped in its frames: their peak is low for their light,
    and stacking lowered the peak below the brightest pixel the plain test looks for), and how many."""
    h, w = ref_bg.shape
    xy = stars[:, :2]
    light = aperture(ref_bg, xy)
    peaks = np.array([np.nanmax(ref_bg[max(0, int(y) - 1):int(y) + 2, max(0, int(x) - 1):int(x) + 2])
                      if 1 <= x < w - 1 and 1 <= y < h - 1 else np.nan for x, y in xy])
    ok = np.isfinite(light) & np.isfinite(peaks) & (light > 0) & (peaks > 0)
    mask = np.zeros(ref_bg.shape, bool)
    if ok.sum() < 30:
        return mask, 0
    pf = peaks[ok] / light[ok]
    lo, mid, hi = np.percentile(light[ok], [20, 70, 80])
    typical = float(np.median(pf[(light[ok] >= lo) & (light[ok] <= hi)]))
    flat = (light[ok] >= mid) & (pf < FLAT_PEAK * typical)
    yy, xx = np.ogrid[:h, :w]
    for x, y in xy[ok][flat]:
        x0, x1, y0, y1 = max(0, int(x) - radius), min(w, int(x) + radius + 1), max(0, int(y) - radius), min(h, int(y) + radius + 1)
        mask[y0:y1, x0:x1] |= (xx[:, x0:x1] - x) ** 2 + (yy[y0:y1, :] - y) ** 2 <= radius ** 2
    return mask, int(flat.sum())


def pointing_apart(p1: Path, p2: Path) -> tuple[float, float] | None:
    """(degrees between two frames' pointings, the field's short side in degrees) from their headers, or None."""
    try:
        h1, h2 = fits.getheader(p1), fits.getheader(p2)
        r1, d1, r2, d2 = (float(h[k]) for h, k in ((h1, "RA"), (h1, "DEC"), (h2, "RA"), (h2, "DEC")))
        px = float(h1.get("XPIXSZ") or 3.76) * float(h1.get("XBINNING") or 1)
        scale = 206.265 * px / float(h1.get("FOCALLEN") or 250) / 3600   # degrees a pixel
        short = min(float(h1["NAXIS1"]), float(h1["NAXIS2"])) * scale
    except (OSError, KeyError, TypeError, ValueError):
        return None
    c = (np.sin(np.radians(d1)) * np.sin(np.radians(d2))
         + np.cos(np.radians(d1)) * np.cos(np.radians(d2)) * np.cos(np.radians(r1 - r2)))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1)))), short


def pick_reference(nights: list, expo: dict, setups: dict, newest: str) -> str:
    """The deepest night; but when that is of another setup than the newest night, the newest setup's deepest night
    if it has SAME_SETUP_DEPTH of the deepest's exposure (M 81: a newer 10x60 s over an older 5x300 s;
    M 31's 20x300 s stays the reference: 600 s is a tenth of it, and a shallow reference finds its own noise)."""
    deepest = max(nights, key=lambda n: expo[n])
    if setups.get(deepest) == setups.get(newest):
        return deepest
    same = [n for n in nights if setups.get(n) == setups.get(newest)]
    if not same:
        return deepest
    best = max(same, key=lambda n: (expo[n], n))
    return best if expo[best] >= SAME_SETUP_DEPTH * expo[deepest] else deepest


def setup_of(frames_: list) -> tuple:
    """The camera, exposure, binning and focal length of a night's frames (from the first one's header)."""
    try:
        h = fits.getheader(frames_[0].path)
    except Exception:  # noqa: BLE001 - unreadable: a setup of its own
        return ("?",)
    return (str(h.get("INSTRUME") or "").strip(), round(float(h.get("EXPTIME") or h.get("EXPOSURE") or 0)),
            int(h.get("XBINNING") or 1), round(float(h.get("FOCALLEN") or 0)))


def group(spots: list[dict], radius: float = GROUP_PX) -> list[list[dict]]:
    """Spots at the same reference position on different nights are one source; each mover is its own."""
    sources: list[list[dict]] = []
    for c in sorted(spots, key=lambda c: -c["sigma"]):
        if c["kind"] != "moving":
            for s in sources:
                if s[0]["kind"] != "moving":
                    x0, y0 = np.mean([q["x"] for q in s]), np.mean([q["y"] for q in s])
                    if np.hypot(c["x"] - x0, c["y"] - y0) <= radius and c["night"] not in {q["night"] for q in s}:
                        s.append(c); break
            else:
                sources.append([c])
        else:
            sources.append([c])
    return sources


def beside_bright(c: dict, ref_stars: np.ndarray, ref_light: np.ndarray, fwhm: float) -> float | None:
    """The ratio of the brightest star within BRIGHT_FWHM star widths (not the spot itself) to the spot's change,
    when it is over BRIGHT_RATIO."""
    d = np.hypot(ref_stars[:, 0] - c["x"], ref_stars[:, 1] - c["y"])
    near = (d > max(1.0, 0.6 * fwhm)) & (d < BRIGHT_FWHM * fwhm) & np.isfinite(ref_light)
    if not near.any() or c["change"] <= 0:
        return None
    r = float(np.nanmax(ref_light[near]) / c["change"])
    return r if r > BRIGHT_RATIO else None


def zero_point(ref_bg: np.ndarray, sm: align.SkyMap, field: list, sat_level: float) -> float | None:
    """G magnitude of one unit of aperture light, from Gaia stars G 11.5-15 in the reference (rough: G, not V)."""
    h, w = ref_bg.shape
    xy, g = [], []
    for s in field:
        if 11.5 < s.mag < 15.0:
            x, y = sm.to_pixel(s.ra, s.dec)
            if 20 < x < w - 20 and 20 < y < h - 20 and ref_bg[int(y), int(x)] < sat_level:
                xy.append((x, y)); g.append(s.mag)
    if len(xy) < 10:
        return None
    f = aperture(ref_bg, np.array(xy))
    ok = np.isfinite(f) & (f > 0)
    return float(np.median(np.array(g)[ok] + 2.5 * np.log10(f[ok]))) if ok.sum() >= 10 else None


# ------------------------------------------------------------------------------------------------ who is it
def _get(url: str, timeout: int = 60) -> str:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read().decode("utf-8", "replace")


VSX_LOCAL = True                # the whole VSX on this computer first (vsxlocal.py)
VSX_WAITS = (5.0, 15.0, 30.0)   # seconds before each repeat of an empty answer
VSX_EMPTY_BELIEVED_DEG = 0.3    # an empty answer for a cone wider than this is not believed


def vsx_cone(ra: float, dec: float, radius_deg: float, waits=VSX_WAITS) -> list[dict]:
    """VSX's variables in the cone. (M 77: VX Cet read "unidentified"; then M 33 with 0 after three
    quick tries, where VizieR holds 793): VizieR sometimes answers with its table and no rows for a while. An empty
    answer is asked again after each of ``waits``; still empty for a wide cone, it is "VSX did not answer" (the
    finds stay "not looked up", never "unidentified"), for a small one it is believed.
    With the whole VSX on this computer (vsxlocal.py) nothing is asked online at all."""
    if VSX_LOCAL:
        from . import vsxlocal
        if vsxlocal.available():
            try:
                return vsxlocal.cone(ra, dec, radius_deg)
            except Exception as e:  # noqa: BLE001 - an unreadable copy: ask online as before
                say(f"the local VSX copy could not be read ({e}): asking VizieR")
    out = _vsx_cone_once(ra, dec, radius_deg)
    for w in waits:
        if out:
            return out
        time.sleep(w)
        out = _vsx_cone_once(ra, dec, radius_deg)
    if not out and radius_deg > VSX_EMPTY_BELIEVED_DEG:
        raise RuntimeError(f"VizieR's VSX answered with no variables {len(waits) + 1} times for a {radius_deg:.1f} deg field")
    return out


def _vsx_cone_once(ra: float, dec: float, radius_deg: float) -> list[dict]:
    q = urllib.parse.urlencode({"-source": "B/vsx/vsx", "-c": f"{ra:.5f} {dec:+.5f}", "-c.rd": f"{radius_deg:.3f}",
                                "-out": "Name,RAJ2000,DEJ2000,Type,max,min", "-out.max": "5000"})
    out = []
    text = _get("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q, 120)
    # M 81's search once said "0 known variables" where VizieR lists 128: an error page or an empty answer
    # read as an empty field. Only VizieR's own table (it opens with its #-header) counts as an answer
    if "vizier" not in text[:3000].lower():
        raise RuntimeError("VizieR did not answer with a table")
    for line in text.splitlines():
        if not line or line[0] in "#-" or line.startswith("Name"):
            continue
        f = line.split("\t")
        try:
            out.append({"name": f[0].strip(), "ra": float(f[1]), "dec": float(f[2]), "type": f[3].strip(),
                        "max": f[4].strip(), "min": f[5].strip()})
        except (ValueError, IndexError):
            continue
    return out


def mpe_novae(cache: Path) -> list[dict]:
    from astropy.coordinates import SkyCoord
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(_get("https://www.mpe.mpg.de/~m31novae/opt/m31/M31_table.html", 120))
    s = cache.read_text(errors="replace")
    out = []
    for r in re.findall(r"<tr.*?</tr>", s, re.S)[1:]:
        cells = [re.sub(r"<[^>]+>|\s", "", c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
        m = re.match(r"(\d+):(\d+):([\d.]+)([+-]\d+):(\d+):([\d.]+)", cells[1] if len(cells) > 1 else "")
        if m:
            c = SkyCoord(f"{m[1]}h{m[2]}m{m[3]}s {m[4]}d{m[5]}m{m[6]}s")
            out.append({"name": "M31N " + cells[0], "ra": float(c.ra.deg), "dec": float(c.dec.deg)})
    return out


def asteroids_at(ra: float, dec: float, jd: float, radius_deg: float) -> list[dict]:
    """Local copies first: known asteroids from the MPCORB copy on this computer (no network);
    SkyBoT online only when that copy is missing or stale."""
    from . import mpcorblocal
    try:
        if mpcorblocal.available() and not mpcorblocal.info().get("stale"):
            return mpcorblocal.cone(ra, dec, radius_deg, jd, ASTEROID_MAG_LIMIT)
    except Exception as e:  # noqa: BLE001 - an unreadable copy: ask online as before
        say(f"the local asteroid orbits could not be read ({e}): asking SkyBoT")
    return skybot(ra, dec, jd, radius_deg)


ASTEROID_MAG_LIMIT = 21.0


def skybot(ra: float, dec: float, jd: float, radius_deg: float) -> list[dict]:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    q = urllib.parse.urlencode({"-ep": f"{jd:.5f}", "-ra": ra, "-dec": dec, "-rd": round(radius_deg, 3), "-mime": "json",
                                "-output": "object", "-loc": "500", "-filter": "0", "-objFilter": "111", "-from": "AstroCave"})
    txt = _get("https://ssp.imcce.fr/webservices/skybot/api/conesearch.php?" + q)
    rows = json.loads(txt) if txt.strip().startswith("[") else []
    out = []
    for r in rows:
        c = SkyCoord(r["RA (hms)"], r["DEC (dms)"], unit=(u.hourangle, u.deg))
        # (Triberga is asteroid 619, Amata is asteroid 1035): the catalogue number comes from
        # SkyBoT itself, "(619) Triberga", so no number is ever filled in by hand
        num = r.get("Num")
        name = f"({num}) {r['Name']}" if isinstance(num, int) or (isinstance(num, str) and num.isdigit()) else r["Name"]
        out.append({"name": name, "number": num if num not in ("", None) else None, "class": r.get("Class"),
                    "vmag": r.get("VMag (mag)"), "ra": float(c.ra.deg), "dec": float(c.dec.deg)})
    return out


def asteroid_tracks(sm, shape: tuple, night_jd: dict, mag_limit: float, cache_dir: Path, step, ask=None) -> list[dict]:
    """(M 33: S7 one night, S2 the next, then marks on the nights after were the same
    object, its path across the sky computable): every known asteroid and comet in the whole field on each
    night (SkyBoT, at the night's mid time), brighter than ``mag_limit``, as tracks in reference pixels for the blink's
    overlay. Answers are cached per night and field (a re-run asks nothing again). A failed night is left out, said."""
    ask = ask or asteroids_at
    h, w = shape
    ra0, dec0 = sm.to_sky(w / 2, h / 2)
    corners = [sm.to_sky(x, y) for x, y in ((0, 0), (w, 0), (0, h), (w, h))]
    radius = max(_sep(ra0, dec0, r, d) for r, d in corners) / 3600 + 0.02
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_name: dict = {}
    failed = []
    for n, jd in sorted(night_jd.items()):
        f = cache_dir / f"skybot_{n}_{ra0:.2f}_{dec0:.2f}_{radius:.2f}.json"
        try:
            rows = json.loads(f.read_text()) if f.exists() else None
        except (OSError, ValueError):
            rows = None
        if rows is None:
            try:
                rows = ask(ra0, dec0, jd, radius)
                f.write_text(json.dumps(rows))
            except Exception:  # noqa: BLE001 - the overlay is a help, never a reason to stop
                failed.append(n); continue
        for r in rows:
            try:
                v = float(r.get("vmag"))
            except (TypeError, ValueError):
                continue
            if v > mag_limit:
                continue
            x, y = sm.to_pixel(r["ra"], r["dec"])
            if not (np.isfinite(x) and np.isfinite(y)) or not (0 <= x < w and 0 <= y < h):
                continue
            t = by_name.setdefault(r["name"], {"name": r["name"], "class": r.get("class") or "", "points": []})
            t["points"].append({"night": n, "x": round(float(x), 1), "y": round(float(y), 1), "vmag": round(v, 1),
                                "ra": round(r["ra"], 5), "dec": round(r["dec"], 5)})
    tracks = sorted(by_name.values(), key=lambda t: min(p["vmag"] for p in t["points"]))
    step("asteroid tracks", not failed, f"{len(tracks)} known asteroids and comets brighter than {mag_limit:.1f} cross the "
         f"field on {len(night_jd) - len(failed)} nights" + (f"; SkyBoT not reachable for {', '.join(failed)}" if failed else ""))
    return tracks


SOFT_FWHM = 1.12   # (M 31: stars 2.9 px against 2.5): this much wider than the reference: "soft"
SHALLOW_MAG = 0.7  # this much shallower than the target's deepest searched night: "shallow"


def night_quality(v: dict, nights: dict) -> str:
    """One line on why a night may
    show less, for the blink's night list and the report: not searched (and why), soft stars, shallow. "" when fine."""
    out = []
    if v.get("searched") is False and v.get("why") and "reference" not in str(v["why"]):   # the reference is not "weak"
        out.append(f"not searched: {v['why']}")
    fw, rf = v.get("fwhm_px"), v.get("ref_fwhm_px")
    if isinstance(fw, (int, float)) and isinstance(rf, (int, float)) and rf > 0 and fw / rf >= SOFT_FWHM:
        out.append(f"soft stars ({round(100 * (fw / rf - 1))}% wider than the reference: haze, dew, focus or seeing)")
    deep = [x.get("depth_mag") for x in nights.values() if isinstance(x.get("depth_mag"), (int, float))]
    d = v.get("depth_mag")
    if isinstance(d, (int, float)) and deep and max(deep) - d >= SHALLOW_MAG:
        out.append(f"shallow (reaches about mag {d:.1f}; the best night {max(deep):.1f})")
    if v.get("poor"):
        out.append(str(v["poor"]))
    return "; ".join(out)


def mark_seen(tracks: list[dict], sources: list[dict], faint_by_night: dict) -> list[dict]:
    """((7419) 1991 PN13 on M 33: S5, S3, S4 and a marked F2 were one asteroid):
    each known asteroid's night on the blink says whether the search SAW it there: "S<n>" (a source of this search,
    numbered as on the blink), "faint" (on the night's faint list only) or "" (not seen), within ASTEROID_ARCSEC of
    where its orbit puts it. Returns ``[{"name", "nights": [{"night", "seen", "sigma", "vmag"}]}]`` for the ones seen
    at least once (the report's "known asteroids caught")."""
    caught = []
    for t in tracks:
        for p in t["points"]:
            p["seen"], p["sigma"] = "", None
            for i, src in enumerate(sources, 1):
                for q in src.get("spots") or []:
                    if q.get("night") == p["night"] and _sep(q.get("ra", src.get("ra")), q.get("dec", src.get("dec")),
                                                             p["ra"], p["dec"]) < ASTEROID_ARCSEC:
                        p["seen"], p["sigma"] = f"S{i}", q.get("sigma")
                        break
                if p["seen"]:
                    break
            if not p["seen"]:
                near = [f for f in faint_by_night.get(p["night"]) or []
                        if f.get("ra") is not None and _sep(f["ra"], f["dec"], p["ra"], p["dec"]) < ASTEROID_ARCSEC]
                if near:
                    best = max(near, key=lambda f: f.get("sigma") or 0)
                    p["seen"], p["sigma"] = "faint", best.get("sigma")
        if any(p["seen"] for p in t["points"]):
            caught.append({"name": t["name"], "nights": [{k: p.get(k) for k in ("night", "seen", "sigma", "vmag")}
                                                         for p in sorted(t["points"], key=lambda p: p["night"])]})
    return caught


def jump_points(out: Path, target: str) -> list[dict]:
    """For the blink's "Jump to" list: the points dismissed for this target and every earlier search's finds
    of it ({"label", "ra", "dec", "note"}), from this job's dismissed.json and the other job folders beside it. The
    same spot found again and again is one entry ("S1, 6 Dec 04:50, and 9 earlier searches")."""
    pts = []
    try:
        for q in json.loads((out / "dismissed.json").read_text()):
            ra, dec = (q["ra"], q["dec"]) if isinstance(q, dict) else (q[0], q[1])
            pts.append({"label": "dismissed by you", "ra": float(ra), "dec": float(dec),
                        "note": q.get("note", "") if isinstance(q, dict) else ""})
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    runs = []
    for d in out.parent.iterdir():
        f = d / "result.json"
        if d == out or not f.is_file():
            continue
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if r.get("target") == target and r.get("kind", "search") == "search" and r.get("sources"):
            runs.append((f.stat().st_mtime, r))
    found: list[dict] = []
    for t, r in sorted(runs, key=lambda z: -z[0]):   # newest first: its label and note are kept
        when = time.strftime("%d %b %H:%M", time.localtime(t))
        for i, s_ in enumerate(r["sources"]):
            if "ra" not in s_ or "dec" not in s_:
                continue
            same = next((g for g in found if _sep(g["ra"], g["dec"], s_["ra"], s_["dec"]) <= 5.0), None)
            if same:
                same["n"] += 1
            else:
                found.append({"ra": s_["ra"], "dec": s_["dec"], "first": f"S{i + 1}, {when}", "n": 1,
                              "note": (s_.get("flags") or [""])[0]})
    for g in found:
        more = f", and {g['n'] - 1} earlier search{'es' if g['n'] > 2 else ''}" if g["n"] > 1 else ""
        pts.append({"label": f"earlier find: {g['first']}{more}", "ra": g["ra"], "dec": g["dec"], "note": g["note"]})
    return pts


def link_movers(points: dict, night_jd: dict) -> list[list[dict]]:
    """(M 33: S7, S2 and three marked points over 3 nights were one object with a computable
    path): chains of spots, one a night on LINK_MIN_NIGHTS nights or more, moving at LINK_RATE along a smooth path.
    ``points``: {night: [spot with ra, dec, sigma, faint?]}. Every pair of nights proposes a motion; the others are
    searched along it (LINK_TOL, wider with the days for a bending path); a chain is kept when a quadratic path fits its
    spots within LINK_FIT, and when it has a full-strength spot or LINK_MIN_NIGHTS + 1 nights (faint spots alone are
    easily chance). Each spot belongs to one chain at most; the most nights and the best fit go first."""
    nights = sorted(n for n in points if points[n] and n in night_jd)
    if len(nights) < LINK_MIN_NIGHTS:
        return []
    all_p = [q for n in nights for q in points[n]]
    ra0 = float(np.median([q["ra"] for q in all_p])); dec0 = float(np.median([q["dec"] for q in all_p]))
    cd = np.cos(np.radians(dec0))
    T = {n: float(night_jd[n]) for n in nights}
    XY = {n: np.array([[(q["ra"] - ra0) * cd * 3600, (q["dec"] - dec0) * 3600] for q in points[n]]) for n in nights}
    cands = []
    for i, ni in enumerate(nights):
        for nj in nights[i + 1:]:
            dt = T[nj] - T[ni]
            if dt <= 0.2:
                continue
            A, B = XY[ni], XY[nj]
            dv = (B[None, :, :] - A[:, None, :]) / dt                    # arcsec a day, every pair
            rate = np.hypot(dv[..., 0], dv[..., 1]) / 3600
            ia, ib = np.nonzero((rate >= LINK_RATE[0]) & (rate <= LINK_RATE[1]))
            for a_, b_ in zip(ia, ib):
                v = dv[a_, b_]
                chain = {ni: a_, nj: b_}
                for nk in nights:
                    if nk in chain:
                        continue
                    ext = min(abs(T[nk] - T[ni]), abs(T[nk] - T[nj])) if not (T[ni] < T[nk] < T[nj]) else 0.0
                    pred = A[a_] + v * (T[nk] - T[ni])
                    d = np.hypot(*(XY[nk] - pred).T)
                    k = int(np.argmin(d))
                    if d[k] <= LINK_TOL + LINK_CURVE * max(ext, 0.5) ** 2:
                        chain[nk] = k
                if len(chain) < LINK_MIN_NIGHTS:
                    continue
                ns = sorted(chain, key=lambda n: T[n])
                t = np.array([T[n] - T[ns[0]] for n in ns]); xy = np.array([XY[n][chain[n]] for n in ns])
                deg = 2 if len(ns) >= 4 else 1
                res = np.concatenate([xy[:, c] - np.polyval(np.polyfit(t, xy[:, c], deg), t) for c in (0, 1)])
                rms = float(np.sqrt(np.mean(res ** 2)))
                if rms > LINK_FIT:
                    continue
                spots = [points[n][chain[n]] for n in ns]
                if all(q.get("faint") for q in spots) and len(ns) < LINK_MIN_NIGHTS + 1:
                    continue
                cands.append((len(ns), -rms, ns, [chain[n] for n in ns]))
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    used, out = set(), []
    for _, _, ns, idx in cands:
        keys = {(n, k) for n, k in zip(ns, idx)}
        if keys & used:
            continue
        used |= keys
        out.append([points[n][k] for n, k in zip(ns, idx)])
    return out


def _sep(ra1, dec1, ra2, dec2) -> float:
    return float(np.hypot((ra1 - ra2) * np.cos(np.radians(dec1)), dec1 - dec2) * 3600)


def gcvs_of(v: dict) -> dict:
    """The GCVS copy on this computer adds its type and literature reference to a VSX match ({} when
    the star is not in GCVS or the copy is missing)."""
    try:
        from . import gcvslocal
        if not gcvslocal.available():
            return {}
        for g in gcvslocal.cone(float(v["ra"]), float(v["dec"]), 10 / 3600):
            if g["name"].replace(" ", "").lower() == str(v.get("name", "")).replace(" ", "").lower() or len(v.get("name", "")) == 0:
                return {"gcvs": {"type": g["type"], "range": f"{g['max']}-{g['min']} {g['band']}".strip(),
                                 "references": g["references"]}}
    except Exception:  # noqa: BLE001 - only an addition
        pass
    return {}


def identify(sources: list[dict], night_jd: dict, target: str, cache_dir: Path, step, lookups=None,
             ref_night: str | None = None) -> None:
    """Each source's "known": what the catalogues hold there (VSX and the MPE M 31 list within VSX_ARCSEC, SkyBoT
    within ASTEROID_ARCSEC at that night's time). A lookup that fails leaves "identified" as None: unknown, not
    "unidentified". `lookups` replaces the three online calls (tests)."""
    placed = [s for s in sources if s.get("ra") is not None]
    if not placed:
        return
    L = lookups or {"vsx": vsx_cone, "mpe": lambda: mpe_novae(cache_dir / "m31_novae_table.html"), "skybot": asteroids_at}
    ra0, dec0 = float(np.median([s["ra"] for s in placed])), float(np.median([s["dec"] for s in placed]))
    # (M 33: TW Tri, a known dwarf nova in outburst, read "unidentified"): the cone's radius is the
    # largest true distance from the centre, not the largest RA or Dec offset; a source in a corner lay outside it
    span = max(_sep(ra0, dec0, s["ra"], s["dec"]) / 3600.0 for s in placed) + 0.05
    failed = []
    try:
        variables = L["vsx"](ra0, dec0, span)
        src = ""
        if not lookups and VSX_LOCAL:
            from . import vsxlocal
            vi = vsxlocal.info() if vsxlocal.available() else {}
            if vi:
                src = f" (the VSX copy on this computer, of {vi.get('file_date', '?')}" + \
                      (f": {vi['age_days']} days old, worth renewing" if vi.get("stale") else "") + ")"
        step("lookup VSX", True, f"{len(variables)} known variables and novae in the field" + src)
    except Exception as e:  # noqa: BLE001
        variables = None; failed.append("VSX"); step("lookup VSX", False, f"not reachable ({e})")
    novae = []
    if target.strip().lower() in M31_NAMES:
        try:
            novae = L["mpe"]()
            step("lookup M 31 novae", True, f"{len(novae)} historic M 31 novae (MPE catalogue)")
        except Exception as e:  # noqa: BLE001
            novae = None; failed.append("MPE"); step("lookup M 31 novae", False, f"not reachable ({e})")
    asteroids = {}
    # (M 77: two "gone" spots with no star under them were an object in the reference night only): a
    # spot fainter or gone is looked for among the asteroids of the reference night too, when it was there
    gone = any(q.get("kind") == "fainter / gone" for s in placed for q in s["spots"])
    for n in sorted({q["night"] for s in placed for q in s["spots"]} | ({ref_night} if gone and ref_night in night_jd else set())):
        try:
            asteroids[n] = L["skybot"](ra0, dec0, night_jd[n], span)
        except Exception as e:  # noqa: BLE001
            asteroids[n] = None; failed.append(f"SkyBoT {n}")
            step(f"lookup asteroids {n}", False, f"not reachable ({e})")
    if any(v is not None for v in asteroids.values()):
        from . import mpcorblocal  # noqa: PLC0415
        mi = mpcorblocal.info() if (not lookups and mpcorblocal.available()) else {}
        who = (f"the MPCORB copy on this computer (orbits of {mi['file_date']})" if mi and not mi.get("stale")
               else "SkyBoT")
        step("lookup asteroids", True, f"{who} asked for {sum(v is not None for v in asteroids.values())} nights' "
             f"known asteroids and comets ({sum(len(v) for v in asteroids.values() if v)} in the field in all)")
    for s in placed:
        known = []
        for v in variables or []:
            d = _sep(s["ra"], s["dec"], v["ra"], v["dec"])
            if d < VSX_ARCSEC:
                k = {"catalogue": "VSX", **v, "sep_arcsec": round(d, 1)}
                if not lookups:
                    k.update(gcvs_of(v))
                known.append(k)
        for v in novae or []:
            d = _sep(s["ra"], s["dec"], v["ra"], v["dec"])
            if d < VSX_ARCSEC:
                known.append({"catalogue": "MPE M 31 novae", **v, "sep_arcsec": round(d, 1)})
        for q in s["spots"]:
            ra_q, dec_q = q.get("ra", s["ra"]), q.get("dec", s["dec"])
            when = [q["night"]] + ([ref_night] if q.get("kind") == "fainter / gone" and ref_night else [])
            for n_ in when:
                for a in asteroids.get(n_) or []:
                    d = _sep(ra_q, dec_q, a["ra"], a["dec"])
                    if d < ASTEROID_ARCSEC:
                        # (M 74 S1: "gone" on two nights because (726) Joella sat there on the
                        # reference night; the report named the wrong nights): the night the match was made
                        known.append({"catalogue": a.get("source") or "SkyBoT (MPC orbits)", "night": q["night"], **a,
                                      "sep_arcsec": round(d, 1), "matched_night": n_,
                                      "in_reference": n_ != q["night"]})
        s["known"] = known
        unsure = variables is None or novae is None or any(asteroids.get(q["night"]) is None for q in s["spots"])
        s["identified"] = True if known else (None if unsure else False)


# ------------------------------------------------------------------------------------------------ pictures
def tile(img: np.ndarray, x: float, y: float, r: int = 30, diff: bool = False) -> np.ndarray:
    """A plain 8-bit picture round (x, y): nothing drawn in it."""
    xi, yi = int(round(x)), int(round(y))
    t = np.zeros((2 * r, 2 * r), np.float32)
    src = np.nan_to_num(img[max(0, yi - r):yi + r, max(0, xi - r):xi + r])
    t[:src.shape[0], :src.shape[1]] = src
    if diff:
        k = float(np.percentile(np.abs(t), 99.5)) or 1.0
        v = np.clip(0.5 + t / (2 * k), 0, 1)
    else:
        lo, hi = np.percentile(t, 5), np.percentile(t, 99.7)
        v = np.clip((t - lo) / max(hi - lo, 1e-6), 0, 1)
    return (v * 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ the run
def _shape_job(path: str):
    try:
        return Path(path).name, samenight.frame_shape(align.luminance(Path(path)))
    except Exception as e:  # noqa: BLE001 - a frame that cannot be read is judged by the stacking as before
        return Path(path).name, {"fwhm": None, "elong": None, "angle": None, "stars": 0, "error": str(e)}


def frame_shapes(fr: list, cache_file: Path, workers: int = 8) -> dict:
    """{frame file name: samenight.frame_shape()} of a night's frames (the frame gate), kept in
    ``cache_file`` by name and size so a search run again does not read the frames again."""
    try:
        memo = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    except (OSError, ValueError):
        memo = {}
    key = lambda p: f"{Path(p).name}|{Path(p).stat().st_size if Path(p).exists() else 0}"   # noqa: E731
    todo = [str(f.path) for f in fr if key(f.path) not in memo]
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as pool:
            for p, (_nm, s) in zip(todo, pool.map(_shape_job, todo)):
                memo[key(p)] = s
        try:
            cache_file.write_text(json.dumps(memo))
        except OSError:
            pass
    return {Path(f.path).name: memo.get(key(f.path)) or {} for f in fr}


def _stack(job):
    name, paths, cache = job
    cache = Path(cache)
    # the master darks used are part of the key (a stack made from raw lights is made again, calibrated)
    key = "|".join(Path(p).name for p in paths) + ("|" + calib.tag(paths) if align.CALIBRATE else "") \
        + ("|weighted" if align.WEIGHTED else "") + "|" + align.band_key() \
        + ("|cr2" if align.CR_CLEAN else "")   # one- and two-frame nights cleaned of cosmic rays
    if cache.exists():
        try:
            z = np.load(cache, allow_pickle=False)
            if str(z["key"]) == key:
                return name, str(cache)
        except Exception:  # noqa: BLE001
            pass
    r = align.stack_parts([Path(p) for p in paths])
    if r is None:
        return name, None
    none = np.zeros(1, np.float32)
    np.savez(cache, key=key, full=r["full"], h1=r["h1"] if r["h1"] is not None else none,
             h2=r["h2"] if r["h2"] is not None else none, cover=r["cover"], used=np.array([str(p) for p in r["used"]]),
             transparency=json.dumps(r["transparency"]), cleaned=json.dumps(r.get("cleaned") or {}))
    return name, str(cache)


def _load(cache: str) -> dict:
    z = np.load(cache, allow_pickle=False)
    part = lambda k: z[k].astype(np.float32) if z[k].size > 1 else None
    return {"full": z["full"].astype(np.float32), "h1": part("h1"), "h2": part("h2"), "cover": z["cover"],
            "used": [Path(p) for p in z["used"]], "transparency": json.loads(str(z["transparency"])),
            "cleaned": json.loads(str(z["cleaned"])) if "cleaned" in z.files else {}}


def main(argv=None) -> int:
    from acave_api import netguard   # the allowed sites, the processing computer's list; each site's use in a day file
    netguard.install("mac", netguard.day_file_recorder(Path.home() / "ACave-dev" / "transients" / "netlog"))
    from .run import gaia_field, solve
    from . import search_report
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--frames", required=True, help="the target name in the frame files, e.g. 'M 31'")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ra", type=float, help="plate-solve hint, degrees (default: the frames' own RA/DEC)")
    ap.add_argument("--dec", type=float)
    ap.add_argument("--cache", type=Path, help="where night stacks are kept between runs (default OUT/cache)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dismissed", type=Path, help="JSON list of [ra, dec] the user dismissed: set aside as 'dismissed'")
    ap.add_argument("--reference", default="", help="the reference night the user chose on the blink page (YYYY-MM-DD); "
                    "used when it is a night of this search without a filter that needs a band, else the deepest is")
    ap.add_argument("--detector", choices=("zogy", "blur"), default=None, help="how spots are found: ZOGY proper "
                    "subtraction or the smoothed difference (default: DETECTOR)")
    ap.add_argument("--no-inject", action="store_true", help="leave out the fake-star test (faster)")
    ap.add_argument("--hide", default="", help="nights the user hid (YYYY-MM-DD, comma separated): left out entirely")
    ap.add_argument("--also", action="append", default=[],
                    help="another name the same field's frames were saved under (a follow-up or path target): its "
                         "nights join the search where the main name has none")
    ap.add_argument("--frame-sources", type=Path, help="JSON from the service (sources.Gathered.summary): where each "
                    "night's frames came from (NAS, backup copy, the rig) and the sources not reached")
    a = ap.parse_args(argv)
    a.detector = a.detector or DETECTOR
    out = a.out.expanduser()
    cache = (a.cache or out / "cache").expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    log: dict = {"engine": ENGINE_VERSION, "kind": "search", "target": a.frames, "steps": [], "nights": {}}
    step = lambda name, ok, why: (log["steps"].append({"step": name, "ok": bool(ok), "why": why}), say(f"{name}: {why}"))
    log["detector"] = a.detector
    if a.frame_sources:   # (when the NAS is paused): which source each night came from
        try:
            log["frame_sources"] = json.loads(a.frame_sources.read_text())
        except (OSError, ValueError) as e:
            say(f"frame sources not read: {e}")

    paths, repeats = frames.drop_repeats(frames.target_frames(a.frames, a.folders))
    groups = frames.group_nights(paths)
    # so the blinks stay up to date: a night
    # shot only under a follow-up's name ("M 106 F3-F2 line path", "M 81 follow-up point") is the same sky,
    # pointed a little differently; it joins the search and the blink, aligned on the reference like any night. A
    # night that already has frames under the main name keeps only those (two pointings are never stacked together).
    also_nights: dict[str, str] = {}
    also_out: list[str] = []
    for other in a.also:
        more, _ = frames.drop_repeats(frames.target_frames(other, a.folders))
        for n, ps in frames.group_nights(more).items():
            if n in groups or not paths:
                continue
            # (M 106: the F3-F2 path frames were 5 deg from M 106, a different patch of sky): only a night
            # pointed well inside the field joins (centres closer than 0.6 of the field's short side, so at least
            # ~40% is shared sky)
            far = pointing_apart(paths[0], ps[0])
            if far is None or far[0] > 0.6 * far[1]:
                also_out.append(f"{n} ({other}): " + ("its pointing is not in the frame headers" if far is None else
                                f"pointed {far[0]:.1f} deg away, the field is {far[1]:.1f} deg on its short side"))
                continue
            groups[n] = ps
            paths = paths + ps
            also_nights[n] = other
    if also_out:
        log["also_left_out"] = also_out
        step("also", True, "nights under another name left out (another patch of sky): " + "; ".join(also_out))
    if also_nights:
        groups = dict(sorted(groups.items()))
        log["also_nights"] = also_nights
        step("also", True, "nights shot under another name joined: "
             + "; ".join(f"{n} ({o})" for n, o in sorted(also_nights.items())))
    # hide, don't delete (old 1-2 frame nights of M 31): a night hidden on the blink
    # page is left out of the search and the blink (its files stay); unhiding it brings it back on the next search
    hidden = sorted({h.strip() for h in a.hide.split(",") if h.strip()} & set(groups))
    if hidden:
        for n in hidden:
            groups.pop(n)
        log["hidden"] = hidden
    step("frames", bool(groups), f"{sum(len(v) for v in groups.values())} frames in {len(groups)} nights"
         + (f" ({len(hidden)} hidden by you: {', '.join(hidden)})" if hidden else ""))
    if repeats:
        log["repeats"] = [p.name for p in repeats]
        step("repeats", True, f"{len(repeats)} files left out: the same exposure saved twice")
    if not groups:
        step("nights", False, "no nights of frames"); return 2
    if len(groups) < 2:
        # (NGC 925, NGC 1023 "failed"): one night has nothing to compare, but the report and the blink
        # are still made, so the night can be looked at and the advisor says what is missing
        # (the asteroid-field test): one night is still searched for movers WITHIN it, from its
        # two looks (a break in its frames, or its two halves)
        try:
            one_split = samenight.split_looks([frames.read_frame(p) for p in next(iter(groups.values()))], halves=True,
                                              min_frames=MIN_FRAMES)
        except Exception:  # noqa: BLE001 - a header that cannot be read: said below as before
            one_split = None
        if one_split:
            step("nights", True, "one night only: nothing to compare night to night until a second night; its two looks "
                 f"({len(one_split[0])} + {len(one_split[1])} frames, {one_split[2]}) are searched for movers within the night")
        else:
            step("nights", False, "one night only: nothing to compare until a second night (too few frames for two looks "
                 "within it); the blink and this report show it")
    here = {p.name: p for p in paths}
    jobs = [(n, [str(p) for p in ps], str(cache / f"{n}.parts.npz")) for n, ps in groups.items()]
    # master darks built here once (not by each worker at the same time); a night without one stays raw
    darks = {}
    if align.CALIBRATE:
        for n, ps in groups.items():
            try:
                got = calib.master_for(ps[0])
            except Exception as e:  # noqa: BLE001
                got = None; say(f"master dark for {n} left out: {e}")
            darks[n] = got[0] if got else ""
        made = sorted({v for v in darks.values() if v})
        raw = sorted(n for n, v in darks.items() if not v)
        whys = {}
        for n in raw:   # what is missing, so the darks to take are plain
            whys.setdefault(calib.why_no_dark(groups[n][0]) or "no reason found", []).append(n)
        step("calibration", True, (f"master dark{'s' if len(made) != 1 else ''} {', '.join(made)}" if made else "no master dark")
             + (f"; no matching darks for {', '.join(raw)} (used raw: " + "; ".join(f"{', '.join(ns)}: {w}" for w, ns in whys.items()) + ")"
                if raw else "") + "; no flats (the brightness map takes vignetting out)")
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(jobs)))) as pool:
        stacked = dict(pool.map(_stack, jobs))
    S, NT = {}, {}
    for n, c in stacked.items():
        if c is None:
            log["nights"][n] = {"searched": False, "why": "no frame could be stacked"}; continue
        S[n] = _load(c)
        # a cached stack keeps its frames' paths; after the NAS came back as another mount
        # (/Volumes/AstronomyProjects-1 -> /Volumes/AstronomyProjects) every M 31 search failed opening them.
        # The cache is keyed by file name: take each frame from where it is now
        S[n]["used"] = [here.get(p.name, p) for p in S[n]["used"]]
        NT[n] = frames.night_from(n, S[n]["used"])
        tr = S[n]["transparency"]
        dropped = [k for k, v in tr.items() if v is not None and v < align.CLOUD_KEEP]
        if dropped:
            step(f"cloud {n}", True, f"{len(dropped)} of {len(tr)} frames left out (under {align.CLOUD_KEEP:.0%} of the night's clear-sky light)")
        cr = S[n].get("cleaned") or {}
        if cr:   # auditable: each spike put back to the sky is listed (frame, x, y in that night's pixels)
            step(f"cosmic rays {n}", True, f"{sum(len(v) for v in cr.values())} one/two-pixel spikes sharper than any star "
                                           f"put back to the sky ({len(tr)} frame{'s' if len(tr) != 1 else ''}: too few to vote them out)")
    # (M 74: the Moon 3.6 deg away, all frames washed out, and that night was the reference):
    # each night measured first; a washed-out night is never the reference and is not searched
    try:
        h_any = fits.getheader(NT[max(S)].frames[0].path)
        fra, fdec = float(a.ra if a.ra is not None else h_any.get("RA") or 0), float(a.dec if a.dec is not None else h_any.get("DEC") or 0)
        Q = quality.measure(S, NT, fra, fdec)
    except Exception as e:  # noqa: BLE001 - quality is a help: it never stops the search
        Q = {}; say(f"night quality left out: {e}")
    washed = {n for n, v in Q.items() if v.get("washed")}
    if washed:
        step("washed-out nights", False, "; ".join(f"{n}: {Q[n]['why']}" for n in sorted(washed)) + ": not searched, never the reference")
    cv_all = [n for n in S if all(frames.filter_is_cv(f) for f in NT[n].filters)]
    cv_hdr = [n for n in cv_all if n not in washed]
    band = None
    if not cv_hdr:
        # some targets (Cygnus mosaic panels) are only ever shot through one narrowband filter. A search compares nights with
        # each other, so when every night went through the same filter, like is compared with like (no magnitudes:
        # Gaia's G means nothing through a narrowband filter)
        names = {f for n in S for f in NT[n].filters if f}
        same = {f.strip().lower().replace(" ", "") for f in names}
        if len(same) == 1 and all(NT[n].filters for n in S):
            band = sorted(names)[0]
            cv_hdr = [n for n in S if n not in washed]
            log["band"] = band
            step("filter", True, f"every night through {band}: nights compared with each other through it (not a "
                                 "standard band, so no brightness in magnitudes)")
        else:
            step("reference", False, "no night without a filter in its header, and the nights' filters differ "
                                     f"({', '.join(sorted(names)) or 'none given'})"); return 2
    if not cv_hdr:
        step("reference", False, "every night that could be the reference is washed out"); return 2
    if len([n for n in S if n not in washed]) < 2:
        # (M 74's re-run "failed" and could not be blinked to see why): with one usable night there is
        # nothing to compare, but the blink and the report are still made, the advisor saying what is missing
        step("nights", False, f"one usable night ({', '.join(n for n in S if n not in washed)}): nothing to compare night to "
                              "night until a second night that is not washed out (its two looks are still searched for movers "
                              "within the night when it has enough frames); the blink and this report show the nights as they are")
    # the deepest CV night (a same-setup reference was tried and taken back: one shallow 60 s night as
    # the reference gave sources on every other night, the reference's own noise; the deepest is what found Nova
    # M31 2025-10a). A reference of another setup than the newest night is said, and the common-ratio check covers it
    newest = max(S)
    expo = {n: sum(f.exptime_s for f in NT[n].frames) for n in S}
    # (M 81: a night with its sky 9x the darkest night's by the Moon was made the reference on exposure alone,
    # so every night was compared with a shallow picture): a night's depth is its exposure over its sky brightness
    # (a faint star's signal grows with exposure, the noise with exposure x sky), so a dark night wins
    depth_eff = {n: expo[n] / max(1.0, float((Q.get(n) or {}).get("sky_x") or 1.0)) for n in S}
    # (M 106: one night's 37 path frames, pointed 2.4 deg off, became the reference and no other night
    # could be searched): a night joined from another name is never the reference while the main name has one
    ref_pool = [n for n in cv_hdr if n not in also_nights] or cv_hdr
    deepest = max(ref_pool, key=lambda n: depth_eff[n])
    refn = pick_reference(ref_pool, depth_eff, {n: setup_of(NT[n].frames) for n in S}, newest)
    picked_same = "" if refn == deepest else \
        f"; the newest setup's deepest night, over {deepest} ({NT[deepest].frames_text}, another setup)"
    # a reference other than the default: a night picked on the blink page
    want = (getattr(a, "reference", "") or "").strip()
    if want and want in washed:
        picked_same += f"; your chosen reference {want} is washed out ({Q[want]['why']}), so it was not used"
    elif want and want in ref_pool:
        refn, picked_same = want, f"; your choice on the blink page (the deepest is {deepest}, {NT[deepest].frames_text})" \
            if want != deepest else "; your choice on the blink page (also the deepest)"
    elif want:
        picked_same += f"; your chosen reference {want} is not among the nights compared here, so it was not used"
    R = S[refn]
    R["stars"] = align.stars(np.nan_to_num(R["full"]), 4000)
    other = refn != newest and setup_of(NT[refn].frames) != setup_of(NT[newest].frames)
    step("reference", True, f"{refn} ({NT[refn].frames_text})" + picked_same + ("; another setup than the newest night (camera, "
         "exposure, binning or focal length): stars measured alike by a common ratio are set aside" if other else ""))
    h0 = fits.getheader(NT[refn].frames[0].path)
    ra0 = a.ra if a.ra is not None else float(h0.get("RA") or 0)
    dec0 = a.dec if a.dec is not None else float(h0.get("DEC") or 0)
    w = solve(np.nan_to_num(R["full"]), out / "solve", ra0, dec0, float(h0.get("FOCALLEN") or 360), float(h0.get("XPIXSZ") or 3.76))
    if w is None:
        step("plate solve", False, "Siril could not solve the reference"); return 2
    sm = align.SkyMap(w, R["full"].shape[0])
    field = gaia_field(out / "solve" / "gaia_field.csv")
    ok, why = checks.solve_ok(np.nan_to_num(R["full"]), sm, [(s.ra, s.dec, s.mag) for s in field if s.mag < 13.5])
    step("plate solve", ok, why)
    if not ok:
        return 2
    fps = checks.night_fingerprints({n: (NT[n].frames, NT[n].filters) for n in S}, np.nan_to_num(R["full"]),
                                      cache=cache / "frame_light.json", band=band)

    ref_full = np.nan_to_num(R["full"])
    ref_bg = ref_full - align.background(ref_full)
    sat_level = 0.85 * float(np.nanmax(ref_full))
    sat = ndimage.binary_dilation(ref_full > sat_level, iterations=8)
    flat, n_flat = flat_topped(ref_bg, R["stars"])
    sat |= flat
    if n_flat:
        step("flat-topped stars", True, f"{n_flat} stars clipped in the reference's frames: masked")
    fw_r = psf_width(ref_bg)
    zp = None if band else zero_point(ref_bg, sm, field, sat_level - float(np.median(ref_full)))
    ref_light = aperture(ref_bg, R["stars"][:, :2])
    mag = lambda f: round(zp - 2.5 * np.log10(f), 1) if zp is not None and f and f > 0 else None
    # a deeper reference. Every night was compared with ONE night (10 x 60 s on M 106), so that night's
    # own noise was in every difference (the faint M 106 F2/F3 "spots"). The best other nights, as sharp, aligned and
    # matched to it, join it; each night is searched against those that are not itself, by their median (a real
    # change in one of them cannot leak into the others as a "fainter" spot) or their mean when only two are left.
    deep = {refn: ref_bg}

    def bg_noise(img, m):
        v = img[m][::53]
        v = v[np.isfinite(v)]
        return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size > 100 else float("inf")
    try:
        pool = [k for k in S if k != refn and k not in washed and len(NT[k].frames) >= MIN_FRAMES
                and (fps.get(k) is None or fps[k].cv_ok)]
        for k in sorted(pool, key=lambda k: -expo[k]):
            if len(deep) >= DEEP_REF_NIGHTS + 1:   # one spare: a night searched leaves its own place
                break
            Mk = align.match(align.stars(np.nan_to_num(S[k]["full"]), 4000), R["stars"])
            if Mk is None:
                continue
            Ck = compare(S[k], R, ref_bg, Mk, sat, fw_r)
            if Ck["fwhm"] > DEEP_REF_FWHM * fw_r:
                continue
            quiet = Ck["mask"] & (np.abs(ref_bg) < 5 * bg_noise(ref_bg, Ck["mask"]))   # the sky between the stars
            if bg_noise(Ck["im0"], quiet) > DEEP_REF_NOISE * bg_noise(ref_bg, quiet):
                continue
            # where this night has no cover (its edges, clipped stars) the reference night itself stands in
            deep[k] = np.where(Ck["mask"] & np.isfinite(Ck["im0"]), Ck["im0"], ref_bg).astype(np.float32)
    except Exception as e:  # noqa: BLE001 - the single reference, as before
        say(f"deeper reference left out: {e}")
        deep = {refn: ref_bg}

    def ref_for(n):
        use = [deep[k] for k in deep if k != n][:DEEP_REF_NIGHTS]
        if len(use) <= 1:
            return ref_bg
        return (np.median(use, axis=0) if len(use) >= 3 else np.mean(use, axis=0)).astype(np.float32)
    if len(deep) > 1:
        step("deeper reference", True, f"{refn} with {', '.join(k for k in deep if k != refn)} (as sharp, matched to it): "
             f"each night is searched against up to {DEEP_REF_NIGHTS} of them, never itself")
    spots, pics, rejected = [], {}, Counter()
    try:   # the nights as the search saw them, to blink by eye (never stops the search)
        bk = blink.Blink(ref_bg, sm, a.frames, refn)
    except Exception as e:  # noqa: BLE001
        bk = None; say(f"blink pictures left out: {e}")
    def blink_only(n, label):   # a night the search leaves out still belongs in the blink's timeline
        if bk is None:
            return
        try:
            M = align.match(align.stars(np.nan_to_num(S[n]["full"]), 4000), R["stars"])
            if M is not None:
                bk.add(n, compare(S[n], R, ref_bg, M, sat, fw_r)["im"], label)
        except Exception as e:  # noqa: BLE001
            say(f"blink picture of {n} left out: {e}")
    link_pts: dict = {}
    ex = realbogus.Examples()       # training rows for the real-or-false sorter
    rows: dict = {}                 # spot id -> its feature row (scored, and labelled once its source is known)
    faint_rows: list = []           # (faint spot, row): noise peaks, labelled false unless a mover links them
    faint_pics: dict = {}   # small cut-outs of the faint spots, kept for the ones a mover links (not whole nights)
    for n in S:
        nt, fp = NT[n], fps.get(n)
        info = {"mid_utc": nt.mid_utc, "frames": nt.frames_text, "files": [str(p) for p in S[n]["used"]]}
        if n in Q:
            info["quality"] = Q[n]
        if darks.get(n):
            info["dark"] = darks[n]
        if S[n].get("cleaned"):
            info["cosmic_rays_cleaned"] = S[n]["cleaned"]
        log["nights"][n] = info
        if n == refn:
            info.update(searched=False, why="the reference", reference=True); continue
        if n in washed:
            info.update(searched=False, why=f"washed out: {Q[n]['why']}")
            blink_only(n, "not searched (washed out)"); continue
        if fp is not None and not fp.cv_ok:
            info.update(searched=False, why=f"not {band}: {fp.why}" if band else f"not CV: {fp.why}")
            blink_only(n, "not searched (another filter)"); continue
        if len(nt.frames) < MIN_FRAMES:
            info.update(searched=False, why=f"{len(nt.frames)} frame{'s' if len(nt.frames) != 1 else ''} after the cloud gate "
                        f"(a search needs {MIN_FRAMES}: one frame cannot tell a cosmic ray from a star)")
            blink_only(n, f"not searched ({len(nt.frames)} frame{'s' if len(nt.frames) != 1 else ''})"); continue
        M = align.match(align.stars(np.nan_to_num(S[n]["full"]), 4000), R["stars"])
        if M is None:
            info.update(searched=False, why="could not be aligned with the reference"); continue
        C = compare(S[n], R, ref_for(n), M, sat, fw_r)
        if bk is not None:
            try:
                bk.add(n, C["im"], "aligned and matched to the reference")
            except Exception as e:  # noqa: BLE001
                say(f"blink picture of {n} left out: {e}")
        faint_n: list = []
        zmap = detect_map(C, R["stars"], a.detector)
        rej: list = []
        found, why_out = find(C["im"], C["ref"], C["h1"], C["h2"], C["mask"], C["trend"], faint=faint_n, zmap=zmap, rejects=rej)
        for i, c in enumerate(faint_n):
            c["night"], c["id"], c["kind"] = n, f"{n}_f{i:03d}", "faint (linked only)"
            c["ra"], c["dec"] = (round(v, 6) for v in sm.to_sky(c["x"], c["y"]))
            c["change_mag"], c["night_mag"], c["ref_mag"] = mag(c["change"]), mag(c["night_light"]), mag(c["ref_light"])
            faint_pics[c["id"]] = [tile(C["im"], c["x"], c["y"]), tile(C["ref"], c["x"], c["y"]),
                                   tile(C["im"] - C["ref"], c["x"], c["y"], diff=True)]
        link_pts[n] = faint_n
        rejected.update(why_out)
        diff = C["im"] - C["ref"]
        depth = aperture_noise(diff, C["mask"])
        nmed = float(np.median(C["ref"][C["mask"]][::97])) if C["mask"].any() else 0.0
        for c in found:
            rows[f"{n}#{c['x']:.1f},{c['y']:.1f}"] = realbogus.features(c, diff, depth, C["fwhm"])
        for c in faint_n:
            faint_rows.append((c, realbogus.features(c, diff, depth, C["fwhm"])))
        for c in rej[:300]:   # what the checks threw out: false examples (a cosmic ray, a glint, a misaligned star)
            ex.add(realbogus.features(c, diff, depth, C["fwhm"]), 0, 1.0, night=n, why=c["why"])
        if not a.no_inject:
            # the night's real depth, from artificial new stars searched for like any other
            try:
                inj = inject.run(C, find, (lambda C2: detect_map(C2, R["stars"], a.detector)), zp=zp)
                info["limit"] = {k: inj[k] for k in ("limit_sigma", "limit_mag", "levels")}
                d2 = inj["images"]["im"] - inj["images"]["ref"]
                for sp, lev in inj["matched"]:
                    ex.add(realbogus.features(sp, d2, depth, C["fwhm"]), 1, 1.0, night=n, why="fake star", level=lev)
                del inj, d2
            except Exception as e:  # noqa: BLE001 - a help, never a reason to stop
                say(f"fake-star test of {n} left out: {e}")
        scat = star_scatter(C, R["stars"])
        common = common_ratio(found, depth)
        n_peers = like_peers(found, C, R["stars"], depth)
        if n_peers:
            info["peers"] = f"{n_peers} star{'s' if n_peers != 1 else ''} changed like the other stars of their brightness that night: set aside as a mismatch"
        n_real = len(found) - (common[0] if common else 0) - n_peers
        poor_why = ([f"{n_real} spots (over {MAX_PER_NIGHT})"] if n_real > MAX_PER_NIGHT else []) + \
                   ([f"steady stars scatter {scat:.2f} (over {MAX_STAR_SCATTER})"] if scat > MAX_STAR_SCATTER else [])
        if common:
            info["common"] = f"{common[0]} stars all measured x{common[1]:.2f} together: set aside as a mismatch with the reference"
        shallow = expo[n] < SHALLOW * expo[refn]
        info.update(searched=True, shallow=shallow, spots=len(found), poor="; ".join(poor_why), star_scatter=round(scat, 3), scale=round(C["scale"], 3),
                    fwhm_px=round(C["fwhm"], 2), ref_fwhm_px=round(fw_r, 2), trend=round(C["trend"][1], 3),
                    depth_mag=mag(6 * depth), left_out=dict(why_out))
        for i, c in enumerate(found):
            c["night"], c["id"] = n, f"{n}_{i:03d}"
            c["ra"], c["dec"] = (round(v, 6) for v in sm.to_sky(c["x"], c["y"]))
            c["change_mag"] = mag(c["change"])
            c["night_mag"] = mag(c["night_light"])
            c["ref_mag"] = mag(c["ref_light"])
            pics[c["id"]] = [tile(C["im"], c["x"], c["y"]), tile(C["ref"], c["x"], c["y"]), tile(C["im"] - C["ref"], c["x"], c["y"], diff=True)]
        spots += found
        link_pts[n] = link_pts[n] + [c for c in found if c["kind"] != "fainter / gone"]
        say(f"{n}: {len(found)} spots, steady stars scatter {scat:.3f}" + (f" (poor: {info['poor']})" if poor_why else ""))
    # (the asteroid-field test: 3 of 19 known asteroids to V 17.5): movers WITHIN a night, from
    # its two looks (samenight.py). A night with a break of LOOK_GAP_SEARCH min or more in its frames is stacked as two
    # looks; a search of one night only uses its break or its two halves. Look 2 minus look 1: an asteroid's bright
    # spot beside its own dark spot is linked when it passes samenight's tests (everything else stays a misaligned star)
    same_sources: list = []
    look_jd: dict = {}
    usable = [k for k in S if k not in washed and (fps.get(k) is None or fps[k].cv_ok)]
    try:
        from astropy.time import Time
        only = len(usable) == 1
        splits, look_jobs = {}, []
        gate_cache = cache / "frame_shapes.json"
        for n in usable:
            fr_n = [frames.read_frame(p) for p in groups[n]]
            if not only and samenight.longest_gap_min(fr_n) < samenight.LOOK_GAP_SEARCH:
                continue
            # trailed or swollen frames are left out of the looks, each said (samenight.gate_frames)
            try:
                shapes = frame_shapes(fr_n, gate_cache, a.workers)
            except Exception as e:  # noqa: BLE001 - no gate: the night's frames as they are, and that is said
                shapes = {}
                step(f"frame gate {n}", False, f"frames not measured ({e}): every frame used in the looks")
            plan = samenight.night_plan(fr_n, only=only, min_frames=MIN_FRAMES, shapes=shapes)
            if plan["left_out"] or plan["gate"]:
                info = log["nights"].setdefault(n, {})
                info["looks_left_out"] = plan["left_out"]
                info["looks_gate"] = plan["gate"]
                if plan["left_out"]:
                    step(f"frame gate {n}", True, f"{len(plan['left_out'])} frame{'s' if len(plan['left_out']) != 1 else ''} "
                         "left out of the night's looks: " + "; ".join(f"{d['name']}: {d['why']}" for d in plan["left_out"]))
            sp = plan["pair"]
            if sp is None:
                continue
            # three or more looks are also searched as tracks (each plan of looks: its mode)
            spn = plan["tracks"]
            splits[n] = (sp, {f.path.name: f.mid_jd for f in fr_n}, spn)
            for k, part in ((1, sp[0]), (2, sp[1])):
                look_jobs.append((f"{n}|{k}", [str(f.path) for f in part], str(cache / f"{n}.look{k}.parts.npz")))
            for looks_, _how, mode in spn:
                tag = "" if mode == "breaks" else f".{mode}"
                for k, part in enumerate(looks_, 1):
                    look_jobs.append((f"{n}|{mode}{k}", [str(f.path) for f in part],
                                      str(cache / f"{n}{tag}.look{k}of{len(looks_)}.parts.npz")))
        stacked_l = {}
        if look_jobs:
            with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(look_jobs)))) as pool:
                stacked_l = dict(pool.map(_stack, look_jobs))
        for n, (sp, jd_of, spn) in splits.items():
            info = log["nights"].setdefault(n, {})
            c1, c2 = stacked_l.get(f"{n}|1"), stacked_l.get(f"{n}|2")
            if not (c1 and c2):
                info["same_night"] = {"searched": False, "why": "a look could not be stacked"}; continue
            L1, L2 = _load(c1), _load(c2)
            T1 = samenight.look_times([jd_of[p.name] for p in L1["used"] if p.name in jd_of])
            T2 = samenight.look_times([jd_of[p.name] for p in L2["used"] if p.name in jd_of])
            M1R = align.match(align.stars(np.nan_to_num(L1["full"]), 4000), R["stars"])
            if M1R is None:
                info["same_night"] = {"searched": False, "why": "look 1 could not be aligned with the reference"}; continue
            to_ref = lambda x, y, M=M1R: tuple(float(v) for v in align.apply(M, (x, y)))   # noqa: E731
            got = samenight.search_looks(L1, L2, T1, T2, sm.scale_arcsec(), sky=lambda x, y: sm.to_sky(*to_ref(x, y)))
            movers = got.get("movers") or []
            names = (samenight.look_name(n, 1), samenight.look_name(n, 2))
            look_jd.update({names[0]: T1["mid"], names[1]: T2["mid"]})
            info["same_night"] = {"searched": "C" in got, "why": got.get("why", ""), "how": sp[2],
                                  "looks": [{"name": nm, "frames": T["n"], "mid_utc": Time(T["mid"], format="jd", scale="utc").iso[:16],
                                             "minutes": round((T["last"] - T["first"]) * 1440, 1)} for nm, T in zip(names, (T1, T2))],
                                  "minutes_apart": round((T2["mid"] - T1["mid"]) * 1440, 1), "movers": len(movers)}
            if "looks_left_out" in info:
                info["same_night"]["left_out"] = info.pop("looks_left_out")
                info["same_night"]["gate"] = info.pop("looks_gate", "")
            # the night's three or more looks as tracks (lower threshold: three positions on one line at
            # one rate); a two-look pair that is one of the tracks is folded into it. Each plan of looks (its mode:
            # the breaks in the frames, the night cut in sub-looks ...) is searched on its own; a track found by two
            # plans is kept once (the first plan's)
            tracks, runs = [], []
            for mi, (looks_, how_, mode) in enumerate(spn):
                key = "tracks" if mi == 0 else f"tracks_{mode}"
                try:
                    cn = [stacked_l.get(f"{n}|{mode}{k}") for k in range(1, len(looks_) + 1)]
                    gotn, tk, Tn_m, M0R = {}, [], None, None
                    if all(cn):
                        Ln = [_load(c) for c in cn]
                        Tn_m = [samenight.look_times([jd_of[p.name] for p in L["used"] if p.name in jd_of]) for L in Ln]
                        M0R = align.match(align.stars(np.nan_to_num(Ln[0]["full"]), 4000), R["stars"])
                        if M0R is not None:
                            to_ref0 = lambda x, y, M=M0R: tuple(float(v) for v in align.apply(M, (x, y)))   # noqa: E731
                            gotn = samenight.search_n_looks(Ln, Tn_m, sm.scale_arcsec(), sky=lambda x, y, f=to_ref0: sm.to_sky(*f(x, y)),
                                                            mode=mode)
                            tk = gotn.get("movers") or []
                            for m in tk:
                                m["mode"] = mode
                                for q in m["positions"]:
                                    q["x_ref"], q["y_ref"] = (round(v, 2) for v in to_ref0(q["x"], q["y"]))
                            runs.append({"mode": mode, "Tn": Tn_m, "to_ref0": to_ref0, "gotn": gotn, "M0R": M0R, "how": how_})
                    info["same_night"][key] = {"looks": len(looks_), "how": how_, "mode": mode, "searched": "D" in gotn,
                                               "why": gotn.get("why", ""), "movers": len(tk)}
                    tracks = samenight.merge_tracks(tracks, tk)
                except Exception as e:  # noqa: BLE001 - the tracks are an addition: the pairs stand without them
                    info["same_night"][key] = {"searched": False, "why": str(e), "mode": mode}
            for r_ in runs:
                r_["tracks"] = [t for t in tracks if t.get("mode") == r_["mode"]]
            Tn = runs[0]["Tn"] if runs else None
            merged = samenight.merge_movers(movers, tracks)
            pairs_left = [m for m in merged if "positions" not in m]
            srcs = samenight.as_sources(pairs_left, n, T1, T2, to_ref)
            for r_ in runs:
                if not r_["tracks"]:
                    continue
                Tm, gn_ = r_["Tn"], r_["gotn"]
                srcs_n = samenight.as_sources_n(r_["tracks"], n, Tm, r_["to_ref0"], mode=r_["mode"])
                look_jd.update({samenight.look_name_n(n, k + 1, len(Tm), r_["mode"]): T["mid"] for k, T in enumerate(Tm)})
                all_ = np.sum(gn_["images"], axis=0)
                for s_ in srcs_n:
                    for q in s_["spots"]:
                        here_ = gn_["images"][q["look"] - 1]
                        rest = (all_ - here_) / (len(Tm) - 1)
                        pics[q["id"]] = [tile(here_, q["x_look"], q["y_look"]), tile(rest, q["x_look"], q["y_look"]),
                                         tile(gn_["D"][q["look"] - 1], q["x_look"], q["y_look"], diff=True)]
                srcs = srcs_n + srcs
            info["same_night"]["movers"] = len(merged)
            # every night with looks is scored against the known asteroids (samenight_score.py)
            try:
                jds_ = [T["mid"] for T in Tn] if Tn else [T1["mid"], T2["mid"]]
                sc = samenight_score.score_night(merged, jds_, sm, R["full"].shape)
                info["same_night"]["known_asteroids"] = {k: sc[k] for k in ("line", "recall", "known_to_limit", "caught_to_limit",
                                                                            "mag_limit", "faintest_caught", "false_movers",
                                                                            "caught", "missed")}
                step(f"known asteroids {n}", True, sc["line"])
            except Exception as e:  # noqa: BLE001 - scoring is a measure of the search, never a part of it
                info["same_night"]["known_asteroids"] = {"line": f"not scored: {e}"}
            C_ = got.get("C")
            if C_ is not None:
                for s_ in srcs:
                    if (s_.get("same_night") or {}).get("n_looks"):
                        continue        # a track's pictures are made above, from its own looks
                    for q in s_["spots"]:
                        here_, there = (C_["ref"], C_["im"]) if q["look"] == 1 else (C_["im"], C_["ref"])
                        pics[q["id"]] = [tile(here_, q["x_look"], q["y_look"]), tile(there, q["x_look"], q["y_look"]),
                                         tile(here_ - there, q["x_look"], q["y_look"], diff=True)]
                if bk is not None and (only or movers):
                    try:   # the two looks in the blink, on the reference's grid, beside the nights
                        for nm, img in zip(names, (C_["ref"], C_["im"])):
                            bk.add(nm, align.warp(np.nan_to_num(img), M1R, R["full"].shape), "a look of the night (same-night movers)")
                    except Exception as e:  # noqa: BLE001
                        say(f"blink pictures of {n}'s looks left out: {e}")
            for r_ in runs:
                if bk is None or r_["gotn"].get("images") is None or not (only or r_["tracks"]):
                    continue
                Tm = r_["Tn"]
                try:   # the N-look search's own looks too, on the reference's grid
                    for k, img in enumerate(r_["gotn"]["images"]):
                        bk.add(samenight.look_name_n(n, k + 1, len(Tm), r_["mode"]),
                               align.warp(np.nan_to_num(img).astype(np.float32), r_["M0R"], R["full"].shape),
                               f"look {k + 1} of {len(Tm)} of the night (same-night tracks, {samenight.MODE_TEXT.get(r_['mode'], r_['mode'])})")
                except Exception as e:  # noqa: BLE001
                    say(f"blink pictures of {n}'s {len(Tm)} looks left out: {e}")
            same_sources += srcs
            step(f"same-night movers {n}", "C" in got, (f"two looks {info['same_night']['minutes_apart']:.0f} min apart "
                 f"({T1['n']} + {T2['n']} frames, {sp[2]}): {len(movers)} mover{'s' if len(movers) != 1 else ''} linked "
                 "(a bright spot and its own dark spot, moving the same way within each look)"
                 + "".join(f"; {len(r_['tracks'])} {'more ' if i_ else ''}track{'s' if len(r_['tracks']) != 1 else ''} through "
                           f"{len(r_['Tn'])} looks ({r_['how']})" for i_, r_ in enumerate(runs)))
                 if "C" in got else got.get("why", ""))
    except Exception as e:  # noqa: BLE001 - an addition: it never stops the search
        step("same-night movers", False, f"left out: {e}")
    searched = [n for n, v in log["nights"].items() if v.get("searched")]
    looks_searched = [n for n, v in log["nights"].items() if (v.get("same_night") or {}).get("searched")]
    step("search", bool(searched) or bool(looks_searched), f"{len(searched)} nights searched against {refn}; "
         f"{len(log['nights']) - len(searched) - 1} not searched (reasons in the table)"
         + (f"; {len(looks_searched)} night{'s' if len(looks_searched) != 1 else ''} searched as two looks for movers "
            "within the night" if looks_searched else ""))
    if rejected:
        step("spots left out", True, "; ".join(f"{v} {k}" for k, v in rejected.most_common()))

    poor = {n for n, v in log["nights"].items() if v.get("poor")}
    # movers over nights, linked from every night's spots and faint spots (see link_movers)
    try:   # the points the linker had, kept beside the result (to see why a mover was or was not linked)
        (out / "link_points.json").write_text(json.dumps({n: [{k: q.get(k) for k in ("id", "ra", "dec", "x", "y", "sigma", "faint")}
                                                              for q in v] for n, v in link_pts.items()}))
    except OSError:
        pass
    try:
        chains = link_movers(link_pts, {n: NT[n].mid_jd for n in link_pts})
    except Exception as e:  # noqa: BLE001 - linking is extra: it never stops the search
        chains = []; step("movers", False, f"linking left out: {e}")
    weak = [ch for ch in chains if sum(1 for q in ch if not q.get("faint")) < LINK_MIN_SOLID]
    if weak:
        chains = [ch for ch in chains if ch not in weak]
        step("movers", True, f"{len(weak)} chain{'s' if len(weak) != 1 else ''} set aside: fewer than {LINK_MIN_SOLID} "
             "nights show the spot on their own (the rest were faint links)")
    in_chain = {q["id"] for ch in chains for q in ch}
    for ch in chains:
        for q in ch:
            if q.get("faint") and q["id"] in faint_pics:
                pics[q["id"]] = faint_pics[q["id"]]
    faint_pics.clear()
    if chains:
        step("movers", True, f"{len(chains)} mover{'s' if len(chains) != 1 else ''} linked over "
             + ", ".join(f"{len(ch)} nights" for ch in chains) + " (faint spots used only as links)")
    spots = [q for q in spots if q["id"] not in in_chain]
    sources = []
    for ch in chains:
        T0 = NT[ch[0]["night"]].mid_jd
        dt = NT[ch[-1]["night"]].mid_jd - T0
        rate = _sep(ch[0]["ra"], ch[0]["dec"], ch[-1]["ra"], ch[-1]["dec"]) / 3600 / dt if dt > 0 else 0.0
        nf = sum(1 for q in ch if q.get("faint"))
        newest_q = ch[-1]
        sources.append({"ra": newest_q["ra"], "dec": newest_q["dec"], "x": round(newest_q["x"], 1), "y": round(newest_q["y"], 1),
                        "spots": ch, "nights": [q["night"] for q in ch], "moving": True,
                        "flags": [f"moving over {len(ch)} nights at {rate:.2f} deg a day"
                                  + (f" ({nf} of the spots too faint to count on their own night)" if nf else "")],
                        "poor_only": False, "max_sigma": max(q["sigma"] for q in ch), "sharp": False, "gaia": None,
                        "track": [{"night": q["night"], "x": round(q["x"], 1), "y": round(q["y"], 1), "faint": bool(q.get("faint"))}
                                  for q in ch], "rate_deg_day": round(rate, 3)})
    sources += same_sources   # movers within a night (two looks), with their own looks' times
    for g in group(spots):
        good = [q for q in g if q["night"] not in poor and not q.get("common")]
        ra = float(np.mean([q["ra"] for q in g])); dec = float(np.mean([q["dec"] for q in g]))
        flags = []
        rb = max((beside_bright(q, R["stars"], ref_light, fw_r) or 0) for q in g)
        if rb:
            flags.append(f"beside a star {rb:.0f}x brighter than the change: may be what is left of it after subtraction")
        if not good and all(q.get("common") for q in g):
            flags.append(f"measured x{g[0]['common']} like the other stars of its brightness that night: a mismatch with "
                         "the reference, not a change" if any(q.get("peers") for q in g) else
                         f"measured x{g[0]['common']} like many other stars that night: a mismatch with the reference, "
                         "not a change")
        elif not good:
            flags.append("only on nights that measured poorly: most likely an artefact of that night")
        elif any(q["night"] in poor for q in g):
            flags.append("also on a night that measured poorly")
        # Cygnus R4C2 (small pixel squares on the image): 9 spots 1.1-2.3 px wide on a
        # night whose stars were 3+ px. Nothing in the sky is sharper than the stars: a hot pixel or a cosmic ray
        def night_fw(q):
            return float(log["nights"].get(q["night"], {}).get("fwhm_px") or fw_r or 0)
        sharp = all(q.get("fwhm_px") and q["fwhm_px"] < max(SHARP_MIN_PX, SHARP_FRAC * night_fw(q)) for q in g) \
            and all(q["kind"] != "moving" for q in g)
        if sharp:
            flags.insert(0, f"sharper than any star ({min(q['fwhm_px'] for q in g):.1f} px wide; that night's stars "
                            f"{night_fw(g[0]):.1f} px): a hot pixel or a cosmic ray, not something in the sky")
            good = []
        # (M 106: 4 frames, two "finds" no single frame showed): seen only on thin nights, held
        if good and all(Q.get(q["night"], {}).get("thin") for q in good) and all(q["kind"] != "moving" for q in g):
            flags.append(f"only on nights with fewer than {quality.THIN_FRAMES} frames: held until a fuller night agrees")
            good = []
        gaia = [(s, _sep(ra, dec, s.ra, s.dec)) for s in field]
        gaia = [(s, d) for s, d in gaia if d < max(4.0, 1.5 * sm.scale_arcsec())]
        # (M 106: three G 11.8-12.5 stars x1.5-1.6 only on a dawn night and a 4-frame night; no
        # variable catalogue has them): a catalogued star changed by under 2x only on bright (twilight, Moon) or thin
        # nights is held until a dark, full night agrees. A new star (no catalogued star there) is never held by this
        if good and gaia and all(q["kind"] != "moving" for q in g) \
                and all(Q.get(q["night"], {}).get("bright") or Q.get(q["night"], {}).get("thin") for q in good) \
                and all(q.get("ref_light", 0) > 0 and 0.5 < q["night_light"] / q["ref_light"] < 2.0 for q in good):
            flags.append("a catalogued star changed by under 2x only on bright (twilight or moonlit) or thin nights: "
                         "held until a dark, full night agrees")
            good = []
        one_night = len({q["night"] for q in g}) == 1
        if not other and good and gaia and one_night and all(q["kind"] != "moving" for q in g) \
                and log["nights"][g[0]["night"]].get("shallow"):
            # M 101: seven G 14-15 stars ~0.5x on a 6x60 s night against a 30x60 s reference
            flags.append("a catalogued star, one shallow night only (under "
                         f"{SHALLOW:.0%} of the reference's exposure): held until a second night agrees")
            good = []
        if good and gaia and one_night and all(q["kind"] == "fainter / gone" for q in g):
            # M 81: four G 13-15 stars 0.38-0.47x on one 10x60 s night against another of the same
            # setup, three of them in one corner. The search is for what appears or brightens; a catalogued star
            # fainter on one night only waits for a second night (a nova is found brightening, then followed)
            flags.append("a catalogued star fainter on one night only: held until a second night agrees")
            good = []
        if other and good and gaia and one_night \
                and all(q["kind"] != "moving" for q in g):
            # M 81: 10 faint catalogued stars "changed" on one night against a year-old reference of
            # another setup (300 s against 60 s). A star already there, on one night, against another setup: held
            # until a second night agrees (a nova or a supernova is where no star was: never held by this)
            flags.append("a catalogued star, one night only, against a reference of another setup: held until a "
                         "second night agrees")
            good = []
        sources.append({"ra": round(ra, 6), "dec": round(dec, 6), "x": round(float(np.mean([q["x"] for q in g])), 1),
                        "y": round(float(np.mean([q["y"] for q in g])), 1), "spots": g, "nights": sorted({q["night"] for q in g}),
                        "moving": g[0]["kind"] == "moving", "flags": flags, "poor_only": not good, "max_sigma": max(q["sigma"] for q in g),
                        "sharp": sharp,
                        "gaia": ({"name": gaia[0][0].name, "G": gaia[0][0].mag, "sep_arcsec": round(gaia[0][1], 1)} if gaia else None)})
    if poor:
        step("poor nights", False, "; ".join(f"{n}: {log['nights'][n]['poor']}" for n in sorted(poor)) +
             f". {sum(s['poor_only'] for s in sources)} sources seen only there are listed last, as likely artefacts")
    identify(sources, {n: NT[n].mid_jd for n in S} | look_jd, a.frames, Path.home() / "ACave-dev" / "transients" / "catalogues", step,
             ref_night=refn)
    for s in sources:
        s["rank"] = (3 if s["identified"] is True else 4 if s["poor_only"] else 0 if s["identified"] is False and len(s["nights"]) >= 2 and not s["flags"] else
                     1 if s["identified"] is False and not s["flags"] else
                     2 if s["identified"] is not True else 3)
        # nearly all were real, existing objects, not artefacts: every M 81, M 101
        # and NGC 2403 source was a Gaia star measured differently on a poor or single night. Set aside, by name
        if s.get("track") and s["identified"] is False:
            s["rank"] = 0   # a mover over 3+ nights that no catalogue knows: look at this first
        if s.get("sharp"):
            s["rank"] = 6
        elif s["poor_only"] and s.get("gaia") and s["identified"] is not True and not s["moving"]:
            s["rank"] = 5
    # dismissed finds never come up in the search again: a source within
    # DISMISS_ARCSEC of a point dismissed on the blink page is set aside as "dismissed by you" (rank 7): listed folded
    # with the other set-aside spots, never a candidate or an alarm. Undismissing on the page brings it back next time
    gone = []
    if a.dismissed and a.dismissed.exists():
        try:
            gone = [(float(p[0]), float(p[1])) for p in json.loads(a.dismissed.read_text())]
        except (OSError, ValueError, TypeError, IndexError):
            gone = []
    n_dis = 0
    for s in sources:
        if any(_sep(s["ra"], s["dec"], ra, dec) <= DISMISS_ARCSEC for ra, dec in gone):
            s["rank"], s["dismissed"] = 7, True
            n_dis += 1
    if gone:
        step("dismissed", True, f"{n_dis} source{'s' if n_dis != 1 else ''} at a point you dismissed: set aside")
    sources.sort(key=lambda s: (s["rank"], s["poor_only"], -len(s["nights"]), -s["max_sigma"]))
    # labels for the sorter from what is known about each source, then every find scored
    key = lambda q: f"{q['night']}#{q['x']:.1f},{q['y']:.1f}"  # noqa: E731
    for s_ in sources:
        lab = 1 if s_.get("identified") is True and not s_.get("poor_only") else \
              0 if (s_.get("sharp") or s_.get("dismissed") or any(q.get("common") for q in s_["spots"])) else None
        for q in s_["spots"]:
            if lab is not None and rows.get(key(q)) is not None:
                ex.add(rows[key(q)], lab, 1.0, night=q["night"], why=("known" if lab else "set aside"))
        sc = [realbogus.score(rows.get(key(q))) for q in s_["spots"] if not q.get("faint")]
        sc = [v for v in sc if v is not None]
        if sc:
            s_["real_score"] = round(max(sc), 2)
    if field:
        gra, gdec = np.array([g_.ra for g_ in field]), np.array([g_.dec for g_ in field])
    for c, row in faint_rows:
        if c["id"] in in_chain or row is None:
            continue
        if field and np.min(np.hypot((gra - c["ra"]) * np.cos(np.radians(c["dec"])), gdec - c["dec"])) * 3600 < 4.0:
            continue
        ex.add(row, 0, 0.5, night=c["night"], why="noise peak")
    try:
        n_ex = ex.save(out / "training.npz", a.frames)
        if n_ex:
            step("sorter examples", True, f"{n_ex} examples kept for the real-or-false sorter "
                 f"({sum(ex.y)} real, {len(ex.y) - sum(ex.y)} false)")
    except OSError:
        pass
    # the finds worth a look, measured in their single frames (M 106 F4, F6: only in the stack)
    try:
        framecheck.check(sources, {n: [str(p) for p in S[n]["used"]] for n in S}, R["full"], R["stars"], say)
    except Exception as e:  # noqa: BLE001
        say(f"single-frame check left out: {e}")
    # (M 77's two lights moved over 9 frames in one night): a find that moves within its
    # night is followed frame by frame and its path checked against the asteroid lists at that time
    def night_image(n):
        try:
            Mn = align.match(align.stars(np.nan_to_num(S[n]["full"]), 4000), R["stars"])
            if Mn is None:
                return None
            im = np.nan_to_num(align.warp(S[n]["full"], Mn, R["full"].shape))
            return im - align.background(im)
        except Exception:  # noqa: BLE001
            return None
    try:
        # a same-night mover has its own two looks' check (samenight.py); its "nights" are looks, not nights
        n_moved = motion.check([s_ for s_ in sources if not s_.get("same_night")], {n: [str(p) for p in S[n]["used"]] for n in S}, refn, R["full"], R["stars"],
                               night_image, sm.to_sky, skybot=skybot, say=say)
        for s_ in sources:
            if (s_.get("motion") or {}).get("ok") and s_.get("identified") is True and s_.get("rank", 9) < 3:
                s_["rank"] = 3
            # (M 106): a light that crosses the frames with the camera's own drift is a warm pixel
            if s_.get("camera_fixed") and s_.get("identified") is not True and s_.get("rank", 9) < 6:
                s_["rank"], s_["sharp"], s_["moving"] = 6, True, False
        if n_moved:
            step("motion", True, f"{n_moved} find{'s' if n_moved != 1 else ''} moving within the night (positions in the report)")
    except Exception as e:  # noqa: BLE001
        say(f"motion fitting left out: {e}")
    # every known variable bright enough for the stacks, measured on every usable night (variables.py):
    # the search itself reports only what is new, so M 81's eclipsing binaries went unrecorded
    variables_out = None
    if not band:
        try:
            hh_, ww_ = ref_bg.shape
            cra, cde = sm.to_sky(ww_ / 2, hh_ / 2)
            vlist = vsx_cone(cra, cde, 0.5 * float(np.hypot(hh_, ww_)) * sm.scale_arcsec() / 3600.0 + 0.05)
            imgs = {refn: ref_bg}
            for n in S:
                if n != refn and (log["nights"].get(n) or {}).get("searched"):
                    imgs[n] = night_image(n)
            # per-frame photometry: the stacks measured a steady star to only
            # +-0.1 mag a night; every frame is measured where the camera recorded it (framephot.py). The stacks'
            # way stays as the fallback
            try:
                variables_out = framephot.monitor(vlist, field, sm.to_pixel, ref_bg, sat_level - float(np.median(ref_full)),
                                                  {n: [str(p) for p in S[n]["used"]] for n in imgs}, R["stars"], (cra, cde),
                                                  cache, a.workers, say)
                with open(out / "variables_frames.csv", "w", newline="") as fh:
                    __import__("csv").writer(fh).writerows(framephot.csv_rows(variables_out))
            except Exception as e:  # noqa: BLE001
                say(f"frame photometry left out ({e}): the known variables are measured on the nightly stacks")
                variables_out = variables.monitor(vlist, field, sm.to_pixel, ref_bg, sat_level - float(np.median(ref_full)),
                                                  imgs, {n: NT[n].mid_jd for n in imgs}, say)
            step("known variables", True, f"{variables_out['measured']} of the field's {variables_out['in_field']} VSX variables "
                 f"measured on {len(variables_out['nights'])} night{'s' if len(variables_out['nights']) != 1 else ''}"
                 + (f" ({variables_out['frames']} single frames, a steady star to +-{variables_out.get('precision_mag', 0):.3f} mag a night)"
                    if variables_out.get("method") == "frames" else " (nightly stacks)") + ": "
                 f"{variables_out['changed']} changed between nights, {variables_out['far']} far outside their catalogue range")
        except Exception as e:  # noqa: BLE001 - a record, never a reason to stop the search
            say(f"known variables left out: {e}")
    # history and survey pictures: the finds worth a look (not the set-aside ones) get
    # their public record (Pan-STARRS 2010-14, ZTF 2018 on), a Pan-STARRS picture and an Aladin link
    from . import history
    looked = [s for s in sources if s["rank"] <= 3][:HISTORY_MAX]
    for s in looked:
        try:
            s["history"] = history.lookup(s["ra"], s["dec"], Path.home() / "ACave-dev" / "transients" / "catalogues" / "history")
            s["history"]["summary"] = history.summary(s["history"])
        except Exception as e:  # noqa: BLE001 - a help, never a reason to stop
            s["history"] = {"summary": f"history left out: {e}", "aladin": history.aladin_url(s["ra"], s["dec"])}
    if looked:
        step("history", True, f"public record looked up for {len(looked)} find{'s' if len(looked) != 1 else ''} "
             "(Pan-STARRS, ZTF, a Pan-STARRS picture)")
    for n, v in log["nights"].items():   # each night says where its frames came from
        got = ((log.get("frame_sources") or {}).get("by_night") or {}).get(n)
        if got:
            v["frame_source"] = ", ".join(got)
    result = {**log, "reference": refn, "zero_point_G": zp, "sources": sources,
              "summary": {"searched": len(searched), "sources": len(sources),
                          # a light that rides the camera (rank 6 by motion.py) is not "unidentified"
                          "unidentified": sum(s["identified"] is False and not s["poor_only"] and s["rank"] != 7
                                              and not s.get("camera_fixed") for s in sources),
                          "unknown": sum(s["identified"] is None and not s["poor_only"] and s["rank"] != 7
                                         and not s.get("camera_fixed") for s in sources),
                          "dismissed": sum(s["rank"] == 7 for s in sources),
                          "poor_only": sum(s["rank"] == 4 and not s["identified"] for s in sources),
                          "existing_stars": sum(s["rank"] == 5 for s in sources),
                          "sharp": sum(s["rank"] == 6 for s in sources),
                          "known": sum(bool(s["identified"]) for s in sources),  # poor nights' too: a catalogue has it
                          "repeated_unidentified": sum(s["rank"] == 0 for s in sources),
                          "same_night_movers": sum(bool(s.get("same_night")) for s in sources)}}
    if variables_out is not None:
        result["variables"] = variables_out
    result["advisor"] = advisor.notes(result)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
    blinked = False
    if bk is not None and len(bk.frames) >= 1:
        try:
            tracks = []
            try:   # known asteroids' paths over every night in the blink (an overlay, T on the page)
                deep = [v.get("depth_mag") for v in log["nights"].values() if isinstance(v.get("depth_mag"), (int, float))]
                lim = min(19.0, (max(deep) if deep else 17.0) + 0.7)
                in_blink = {f["name"] for f in bk.frames}
                tracks = asteroid_tracks(sm, ref_full.shape, {n: jd for n, jd in ({n: NT[n].mid_jd for n in S} | look_jd).items()
                                                              if n in in_blink}, lim, cache, step)
                caught = mark_seen(tracks, sources, link_pts)
                if caught:
                    result["asteroids_seen"] = caught
                    (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
                    step("known asteroids caught", True, "; ".join(
                        f"{c['name']}: {sum(bool(n['seen']) for n in c['nights'])} of {len(c['nights'])} nights" for c in caught))
            except Exception as e:  # noqa: BLE001
                say(f"asteroid tracks left out: {e}")
            (out / "blink.html").write_text(bk.build(sources, {n: {"frames": v.get("frames", ""), "mid_utc": v.get("mid_utc", ""),
                                                                   "quality": night_quality(v, log["nights"])} for n, v in log["nights"].items()},
                                                     hidden=log.get("hidden", []), tracks=tracks, advice=result.get("advisor"),
                                                     jumps=jump_points(out, a.frames)))
            blinked = True
        except Exception as e:  # noqa: BLE001
            say(f"blink page left out: {e}")
    # the report points back to the blink and the source images, to verify: the
    # report links the blink (at the top and at each source, opened on the spot) and lists each night's frame files
    report_html = search_report.build(json.loads((out / "result.json").read_text()), pics, blink=blinked)
    (out / "report.html").write_text(report_html)
    sm_ = result["summary"]
    say(f"done: {sm_['searched']} nights searched, {sm_['sources']} sources ({sm_['known']} known, "
        f"{sm_['unidentified']} unidentified, {sm_['unknown']} not looked up) -> {out / 'result.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
