"""Gate the deconvolution tool so it runs only when it will help: gate it on star peak >= 8x sky noise, and
measure roundness and faint structure.

Deconvolution invents detail when there is nothing real to sharpen. Running it on every finish is wasteful at
best. This measures the linear master that feeds the finish
and says yes or no, with the numbers, so pi_stack.py can pick the deconvolution finish (finish_v8 / finish_nebula /
finish_palette) or the no-deconvolution one (finish_*_norc) per picture.

The firm gate (auto), logged to blurx.json:
* sharp stars: enough local peaks at >= 8x the sky noise (the same 8x grade.py uses) and below saturation -- a
  real PSF sample for the deconvolution tool to fit;
* roundness is MEASURED and reported, not a reason to skip: a lab test on real data showed deconvolution
  rounds trailed stars (eccentricity 0.75 -> 0.33), so skipping it would leave a trailed stack trailed.

A third number, faint structure, is MEASURED and written down but is advisory, not a veto: it is the fraction
of the frame carrying extended signal above the local
background, so a master with few stars and no structure is flagged as "little for deconvolution to work on", but a
star-rich target with little nebulosity (a cluster, a bare galaxy field) is not wrongly skipped. This is a first,
conservative measure; every number is logged so a real veto threshold can be set from actual pictures later.

No host imports; numpy, scipy, astropy (and the companion's xisf_read) only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Thresholds (first cut -- tune from blurx.json on real masters).
PEAK_SNR = 8.0        # a star peak counts when it is this many times the sky noise above sky (grade.py's 8x)
MIN_SHARP = 25        # at least this many such stars: a PSF sample the deconvolution tool can fit
MAX_ECC = 0.50        # median star eccentricity above this: too elongated, deconvolution worsens it
STRUCT_SNR = 3.0      # extended (smoothed) signal counts as structure at this many sigma above sky
MIN_STRUCT = 0.02     # at least this fraction of the frame carries such extended signal


def _load_luma(path: Path, step: int = 2) -> np.ndarray:
    """The master as a 2-D float32 luminance, decimated by `step` for speed. XISF via the companion's reader,
    else FITS/anything astropy opens."""
    p = str(path)
    if p.lower().endswith(".xisf"):
        import xisf_read  # noqa: PLC0415 - the companion's minimal XISF reader (c, h, w)
        d = np.asarray(xisf_read.read(p, step=step), np.float32)
        return d.mean(axis=0) if d.ndim == 3 else d
    from astropy.io import fits  # noqa: PLC0415
    with fits.open(path, memmap=False) as hd:
        d = np.asarray(hd[0].data, np.float32)
    if d.ndim == 3:                       # (c, h, w)
        d = d.mean(axis=0)
    return d[::step, ::step] if step > 1 else d


def _star_stats(c: np.ndarray, sky: float, mad: float, sat: float) -> tuple[int, float | None]:
    """Count peaks at >= PEAK_SNR sky noise (below saturation) and the median eccentricity of the brightest,
    from second moments -- the same measurement grade.py makes on each light."""
    from scipy import ndimage as nd  # noqa: PLC0415
    peaks = (c == nd.maximum_filter(c, 7)) & (c > sky + PEAK_SNR * mad) & (c < 0.9 * sat)
    ys, xs = np.nonzero(peaks)
    sharp = int(len(ys))
    if sharp == 0:
        return 0, None
    order = np.argsort(c[ys, xs])[::-1][:150]
    r = 5
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    ec: list[float] = []
    for y, x in zip(ys[order], xs[order]):
        if y < r or x < r or y >= c.shape[0] - r or x >= c.shape[1] - r:
            continue
        s = np.clip(c[y - r:y + r + 1, x - r:x + r + 1] - sky, 0, None)
        t = s.sum()
        if t <= 0:
            continue
        my, mx = (s * yy).sum() / t, (s * xx).sum() / t
        vyy = (s * (yy - my) ** 2).sum() / t
        vxx = (s * (xx - mx) ** 2).sum() / t
        vxy = (s * (yy - my) * (xx - mx)).sum() / t
        tr, det = vxx + vyy, vxx * vyy - vxy ** 2
        disc = max(tr * tr / 4 - det, 0.0) ** 0.5
        l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-6)
        ec.append(float(np.sqrt(max(0.0, 1 - l2 / l1))))
    return sharp, (float(np.median(ec)) if ec else None)


def _extended_frac(c: np.ndarray, sky: float, mad: float) -> float:
    """Fraction of the frame carrying real NON-stellar extended signal. Median-filter away star spikes, mask the
    neighbourhood of every bright star (so stars are not counted as structure), subtract a large-scale local
    background (so a broad glow or a leftover gradient is not read as 'sky' and hidden), then the share of the
    remaining, unmasked pixels whose signal is >= STRUCT_SNR sigma from that local background. Nebulosity and galaxy
    detail lift or dip a broad area; a bare star field or pure noise does not. The first measure for h's 'faint
    structure' -- conservative, advisory only, and logged so a threshold can be set later."""
    from scipy import ndimage as nd  # noqa: PLC0415
    starless = nd.median_filter(c, size=3)                      # kill star cores
    # large-scale background: the median of each block (1/16 of the frame's longer side), smoothly upsampled back.
    # a full-frame median_filter of 1/8 the frame (283 px on 1500x2270) ran for hours at ~25 GB, which
    # would stall every stack before its finish; block medians give the same broad background in well under 1 s
    blk = max(16, max(c.shape) // 16)
    hb, wb = c.shape[0] // blk, c.shape[1] // blk
    if hb < 2 or wb < 2:
        return 0.0
    tiles = starless[:hb * blk, :wb * blk].reshape(hb, blk, wb, blk).swapaxes(1, 2).reshape(hb, wb, -1)
    coarse = np.median(tiles, axis=2)
    background = nd.zoom(coarse, (c.shape[0] / hb, c.shape[1] / wb), order=1)[:c.shape[0], :c.shape[1]]
    if background.shape != c.shape:                             # zoom rounding: pad the last row/column
        background = np.pad(background, ((0, c.shape[0] - background.shape[0]), (0, c.shape[1] - background.shape[1])),
                            mode="edge")
    detail = starless - background
    star = nd.binary_dilation(c > sky + PEAK_SNR * mad, iterations=3)   # drop star neighbourhoods
    keep = ~star
    if not keep.any():
        return 0.0
    return float(np.mean((np.abs(detail) >= STRUCT_SNR * mad)[keep]))


def measure(path: Path, step: int = 2) -> dict:
    """The master's numbers for the gate (no decision)."""
    d = _load_luma(Path(path), step=step)
    hh, ww = d.shape
    c = d[hh // 8:hh - hh // 8, ww // 8:ww - ww // 8]   # drop the edges (stacking leaves a ragged frame)
    sky = float(np.median(c))
    mad = float(np.median(np.abs(c[::4, ::4] - sky))) * 1.4826 or 1.0
    sat = float(np.percentile(c, 99.999))
    sharp, med_ecc = _star_stats(c, sky, mad, sat)
    return {"sky": sky, "noise": mad, "sharp_stars": sharp, "med_ecc": med_ecc,
            "extended_frac": _extended_frac(c, sky, mad)}


def decide(path: Path, mode: str = "auto", installed: bool = True, step: int = 2) -> dict:
    """Decide whether the finish should use the deconvolution tool. `mode` is --blurx (auto/on/off); `installed` is
    whether the deconvolution tools are on this computer (for the spoken line only -- the finish still falls back to
    the no-RC path when they are absent). Returns the verdict and every number, for blurx.json."""
    thresholds = {"peak_snr": PEAK_SNR, "min_sharp": MIN_SHARP, "max_ecc": MAX_ECC,
                  "struct_snr": STRUCT_SNR, "min_struct": MIN_STRUCT}
    if mode not in ("auto", "on", "off"):
        mode = "auto"
    if mode == "off":
        return {"mode": mode, "use_bxt": False, "master": Path(path).name, "reasons": ["--blurx off"],
                "thresholds": thresholds, "say": "off (--blurx off): no deconvolution"}

    try:
        m = measure(path, step=step)
    except Exception as exc:  # noqa: BLE001 - a master we cannot read is not a reason to fail the stack
        use = (mode == "on")
        return {"mode": mode, "use_bxt": use, "master": Path(path).name,
                "reasons": [f"could not measure the master ({exc})"], "thresholds": thresholds,
                "say": f"{'on' if use else 'off'} (master unreadable: {exc})"}

    # The firm gate: enough sharp stars (star peak >= 8x sky noise); roundness is reported below.
    reasons: list[str] = []
    if m["sharp_stars"] < MIN_SHARP:
        reasons.append(f"{m['sharp_stars']} stars >= {PEAK_SNR:.0f}x sky noise (need {MIN_SHARP})")
    # Validation (real NGC 7331 data with a trail added): deconvolution FIXES elongated stars, it does not worsen
    # them: eccentricity 0.75 -> 0.33 (4 px trail), 0.87 -> 0.36 (8 px), stars 4.2 -> 2.1 px.
    # So elongation is never a reason to skip it; it is reported (guiding / tilt to look at) and deconvolution runs.
    elongated = m["med_ecc"] is not None and m["med_ecc"] > MAX_ECC
    passed = not reasons
    # Faint structure is advisory: only noted, and only a reason-to-skip when there is also
    # barely a star to sharpen, so a star-rich low-nebulosity target (cluster, bare galaxy field) still gets it.
    low_structure = m["extended_frac"] < MIN_STRUCT
    # Validation: on 8 real masters this measure did not tell nebula from bare sky (NGC 281 0.014, NGC
    # 7331 0.000: block medians take a broad nebula as background), so it is logged only, never said as a note
    note = (f"stars elongated (median eccentricity {m['med_ecc']:.2f} > {MAX_ECC}): deconvolution corrects their shape; "
            "check the guiding, tilt or wind for this night") if elongated else ""

    use = True if mode == "on" else passed
    ecc_s = "n/a" if m["med_ecc"] is None else f"{m['med_ecc']:.2f}"
    nums = f"{m['sharp_stars']} sharp stars, median ecc {ecc_s}, structure {m['extended_frac']:.3f}"
    if mode == "on":
        say = f"on (--blurx on): deconvolution forced ({nums})"
    elif passed:
        say = f"on: the master warrants deconvolution ({nums})" + (f"; {note}" if note else "")
    else:
        say = f"off: {'; '.join(reasons)} ({nums})"
        if not installed:
            say += " -- deconvolution tools absent here anyway"
    return {"mode": mode, "use_bxt": use, "master": Path(path).name,
            "sky": m["sky"], "noise": m["noise"], "sharp_stars": m["sharp_stars"], "med_ecc": m["med_ecc"],
            "extended_frac": m["extended_frac"], "low_structure": low_structure, "note": note,
            "reasons": reasons, "thresholds": thresholds, "say": say}
