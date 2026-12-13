"""Proper image subtraction (ZOGY): Zackay, Ofek & Gal-Yam 2016, ApJ 830, 27 (arXiv:1601.02655).

Related codes: ZiP (GOTO-OBS, "ZOGY in Parallel", GPL-3.0) and Vreeswijk's ZOGY (ascl:2105.010). Both need SExtractor, PSFEx and SWarp, which the rigs and this engine do not have; this is the paper's
statistic written for the engine's own aligned, flux-matched stacks (align.py, search.compare), with nothing taken
from either code.

Why: the search's own detector blurs the sharper image to the other's star size and divides the smoothed difference
by a local noise. ZOGY is the statistic that is optimal for a point source in a difference of two images with
different seeing and noise, without blurring either image first, and its significance takes the stars' own photon
noise into account (Scorr), so a bright star's residual is not a find.

For new image N and reference R, both with the sky taken out, PSFs Pn, Pr (Gaussian, from each image's measured
star width), background noise sigma_n, sigma_r and flux scales Fn, Fr (1: the search has matched their fluxes):

    D^   = (Fr Pr^ N^ - Fn Pn^ R^) / sqrt(sigma_n^2 Fr^2 |Pr^|^2 + sigma_r^2 Fn^2 |Pn^|^2)        (eq. 13)
    FD   = Fr Fn / sqrt(sigma_n^2 Fr^2 + sigma_r^2 Fn^2)                                          (eq. 15)
    PD^  = Fr Fn Pr^ Pn^ / (FD sqrt(...))                                                          (eq. 14)
    S    = FD D (x) PD reversed: S^ = FD D^ conj(PD^)                                              (eq. 17)
    kr^  = Fr Fn^2 conj(Pr^) |Pn^|^2 / (...),   kn^ = Fn Fr^2 conj(Pn^) |Pr^|^2 / (...)            (eq. 28, 29)
    V(Sn) = eps_n (x) kn^2,  V(Sr) = eps_r (x) kr^2                                                (eq. 26, 27)
    Scorr = S / sqrt(V(Sn) + V(Sr))                                                                (eq. 25)

eps is each image's variance: the background noise squared plus its own light (a stack's gain is not known, so the
light's share is fitted on the reference's steady stars: Scorr there should scatter like noise, sigma 1).
Scorr is in units of sigma: the search uses it in place of its smoothed difference over local noise.
"""

from __future__ import annotations

import math

import numpy as np


def _gauss_hat(shape, sigma_px: float) -> np.ndarray:
    """The Fourier transform of a unit-sum circular Gaussian centred on (0, 0), for rfft2 of ``shape``."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    return np.exp(-2.0 * np.pi ** 2 * sigma_px ** 2 * (fx ** 2 + fy ** 2))


def _noise(img: np.ndarray, mask: np.ndarray | None) -> float:
    v = img[::3, ::3]
    if mask is not None:
        v = v[mask[::3, ::3]]
    v = v[np.isfinite(v)]
    if not len(v):
        return 1.0
    med = np.median(v)
    return float(1.4826 * np.median(np.abs(v - med))) or 1.0


def scorr(N: np.ndarray, R: np.ndarray, fwhm_n: float, fwhm_r: float, mask: np.ndarray | None = None,
          stars: np.ndarray | None = None, Fn: float = 1.0, Fr: float = 1.0) -> dict:
    """ZOGY for two aligned, flux-matched, sky-subtracted images: {"scorr", "s", "d", "sigma_n", "sigma_r",
    "source_term"}. ``stars``: the reference's steady stars (x, y, ...) to fit the light's share of the noise."""
    N = np.nan_to_num(N).astype(np.float64)
    R = np.nan_to_num(R).astype(np.float64)
    shape = N.shape
    sn, sr = _noise(N, mask), _noise(R, mask)
    Pn = _gauss_hat(shape, max(fwhm_n, 1.0) / 2.3548)
    Pr = _gauss_hat(shape, max(fwhm_r, 1.0) / 2.3548)
    den2 = sn ** 2 * Fr ** 2 * Pr ** 2 + sr ** 2 * Fn ** 2 * Pn ** 2
    den = np.sqrt(den2)
    Nh, Rh = np.fft.rfft2(N), np.fft.rfft2(R)
    Dh = (Fr * Pr * Nh - Fn * Pn * Rh) / den
    FD = Fr * Fn / np.sqrt(sn ** 2 * Fr ** 2 + sr ** 2 * Fn ** 2)
    PDh = Fr * Fn * Pr * Pn / (FD * den)
    Sh = FD * Dh * np.conj(PDh)
    S = np.fft.irfft2(Sh, s=shape)
    # the variance of S: background (white, so a constant) plus each image's own light through kn^2, kr^2
    kn = np.fft.irfft2(Fn * Fr ** 2 * Pn * Pr ** 2 / den2, s=shape)
    kr = np.fft.irfft2(Fr * Fn ** 2 * Pr * Pn ** 2 / den2, s=shape)
    kn2h, kr2h = np.fft.rfft2(kn ** 2), np.fft.rfft2(kr ** 2)
    v_bg = sn ** 2 * float((kn ** 2).sum()) + sr ** 2 * float((kr ** 2).sum())
    v_src = np.fft.irfft2(np.fft.rfft2(np.clip(N, 0, None)) * kn2h + np.fft.rfft2(np.clip(R, 0, None)) * kr2h, s=shape)
    v_src = np.clip(v_src, 0, None)
    # the light's share of the variance (photons per count, over all the stacked frames) is not in a stack's header:
    # fitted so that Scorr on the reference's steady stars scatters by 1 (the background alone sets it elsewhere)
    alpha = 0.0
    if stars is not None and len(stars) >= 30:
        xy = np.round(np.asarray(stars)[:, :2]).astype(int)
        ok = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < shape[1]) & (xy[:, 1] < shape[0])
        xy = xy[ok]
        if mask is not None:
            xy = xy[mask[xy[:, 1], xy[:, 0]]]
        if len(xy) >= 30:
            s_at, vs_at = S[xy[:, 1], xy[:, 0]], v_src[xy[:, 1], xy[:, 0]]
            spread = lambda al: float(1.4826 * np.median(np.abs(s_at / np.sqrt(v_bg + al * vs_at))))  # noqa: E731
            if spread(0.0) > 1.0:
                lo, hi = 0.0, 1.0
                while spread(hi) > 1.0 and hi < 1e12:
                    hi *= 10.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if spread(mid) > 1.0 else (lo, mid)
                alpha = hi
    Z = S / np.sqrt(v_bg + alpha * v_src)
    # what is left of the scale: the background's own scatter in Scorr is 1 by construction; measured, not assumed
    k = _noise(Z, mask)
    return {"scorr": (Z / k).astype(np.float32), "s": S.astype(np.float32), "sigma_n": sn, "sigma_r": sr,
            "source_term": alpha, "scale": k}


# ------------------------------------------------------------------------------------------------ tiles
# Each tile its own star shape: on a wide-field refractor the stars change
# shape toward the corners, and one round star size for the whole frame leaves small leftovers there. ZOGY is now
# done tile by tile, each tile with its own measured star shape in both images (an elliptical Gaussian from the
# second moments of the same stars in the night and the reference), tiles overlapping by GUARD so their seams carry
# no edge of a transform. The light's share of the variance and the final scale stay one fit over the whole frame.
TILE = 640
GUARD = 48
MIN_STARS = 6


def _ell_hat(shape, sxx: float, syy: float, sxy: float) -> np.ndarray:
    """Fourier transform of a unit-sum elliptical Gaussian with second moments (px^2), centred on (0, 0)."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    return np.exp(-2.0 * np.pi ** 2 * (sxx * fx ** 2 + 2.0 * sxy * fx * fy + syy * fy ** 2))


def moments(img: np.ndarray, xy: np.ndarray, r: int = 5) -> tuple[float, float, float] | None:
    """The median second moments (sxx, syy, sxy) of the stars at ``xy`` (bright, unsaturated), or None."""
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    top = 0.8 * float(np.nanmax(img)) if img.size else 0.0
    m = []
    for x, y in np.asarray(xy, float).reshape(-1, 2):
        xi, yi = int(round(x)), int(round(y))
        p = img[yi - r:yi + r + 1, xi - r:xi + r + 1]
        if p.shape != yy.shape or not np.isfinite(p).all() or p.max() > top:
            continue
        p = np.clip(p - np.median(np.r_[p[0], p[-1], p[:, 0], p[:, -1]]), 0, None)
        t = p.sum()
        if t <= 0:
            continue
        mx, my = (p * xx).sum() / t, (p * yy).sum() / t
        sxx, syy = (p * (xx - mx) ** 2).sum() / t, (p * (yy - my) ** 2).sum() / t
        sxy = (p * (xx - mx) * (yy - my)).sum() / t
        if 0.2 < sxx < 12 and 0.2 < syy < 12:
            m.append((sxx, syy, sxy))
    if len(m) < MIN_STARS:
        return None
    a = np.median(np.array(m), axis=0)
    return float(a[0]), float(a[1]), float(a[2])


def _terms(Nt, Rt, sn, sr, Pn, Pr):
    """ZOGY on one tile: (S, the background's variance of S, the light's variance of S before its share)."""
    shape = Nt.shape
    den2 = sn ** 2 * Pr ** 2 + sr ** 2 * Pn ** 2
    den = np.sqrt(den2)
    FD = 1.0 / math.sqrt(sn ** 2 + sr ** 2)
    Dh = (Pr * np.fft.rfft2(Nt) - Pn * np.fft.rfft2(Rt)) / den
    PDh = Pr * Pn / (FD * den)
    S = np.fft.irfft2(FD * Dh * np.conj(PDh), s=shape)
    kn = np.fft.irfft2(Pn * Pr ** 2 / den2, s=shape)
    kr = np.fft.irfft2(Pr * Pn ** 2 / den2, s=shape)
    v_bg = sn ** 2 * float((kn ** 2).sum()) + sr ** 2 * float((kr ** 2).sum())
    v_src = np.clip(np.fft.irfft2(np.fft.rfft2(np.clip(Nt, 0, None)) * np.fft.rfft2(kn ** 2)
                                  + np.fft.rfft2(np.clip(Rt, 0, None)) * np.fft.rfft2(kr ** 2), s=shape), 0, None)
    return S, v_bg, v_src


def scorr_tiled(N: np.ndarray, R: np.ndarray, fwhm_n: float, fwhm_r: float, mask: np.ndarray | None = None,
                stars: np.ndarray | None = None, tile: int = TILE, guard: int = GUARD) -> dict:
    """``scorr`` with each tile's own measured star shape (round, of the given FWHM, where a tile has too few stars):
    {"scorr", "s", "sigma_n", "sigma_r", "source_term", "scale", "tiles": [{"x", "y", "n": (sxx, syy, sxy),
    "r": (...)}]}."""
    N = np.nan_to_num(N).astype(np.float64)
    R = np.nan_to_num(R).astype(np.float64)
    H, W = N.shape
    sn, sr = _noise(N, mask), _noise(R, mask)
    S = np.zeros((H, W))
    VB = np.zeros((H, W))
    VS = np.zeros((H, W))
    st = np.asarray(stars)[:, :2] if stars is not None and len(stars) else np.zeros((0, 2))
    rn, rr = (max(fwhm_n, 1.0) / 2.3548) ** 2, (max(fwhm_r, 1.0) / 2.3548) ** 2
    info = []
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            ya, xa = max(0, y0 - guard), max(0, x0 - guard)
            yb, xb = min(H, y1 + guard), min(W, x1 + guard)
            Nt, Rt = N[ya:yb, xa:xb], R[ya:yb, xa:xb]
            inside = st[(st[:, 0] >= xa + 6) & (st[:, 0] < xb - 6) & (st[:, 1] >= ya + 6) & (st[:, 1] < yb - 6)]
            loc = inside - [xa, ya]
            mr, mn = moments(Rt, loc[:60]), moments(Nt, loc[:60])
            cr = mr if mr is not None else (rr, rr, 0.0)
            cn = mn if mn is not None else (rn, rn, 0.0)
            Pn, Pr = _ell_hat(Nt.shape, *cn), _ell_hat(Rt.shape, *cr)
            St, vb, vs = _terms(Nt, Rt, sn, sr, Pn, Pr)
            sy, sx = slice(y0 - ya, y0 - ya + (y1 - y0)), slice(x0 - xa, x0 - xa + (x1 - x0))
            S[y0:y1, x0:x1] = St[sy, sx]
            VB[y0:y1, x0:x1] = vb
            VS[y0:y1, x0:x1] = vs[sy, sx]
            info.append({"x": x0, "y": y0, "n": [round(v, 2) for v in cn], "r": [round(v, 2) for v in cr],
                         "measured": mr is not None and mn is not None})
    alpha = 0.0
    if len(st) >= 30:
        xy = np.round(st).astype(int)
        ok = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W) & (xy[:, 1] < H)
        xy = xy[ok]
        if mask is not None:
            xy = xy[mask[xy[:, 1], xy[:, 0]]]
        if len(xy) >= 30:
            s_at, vb_at, vs_at = S[xy[:, 1], xy[:, 0]], VB[xy[:, 1], xy[:, 0]], VS[xy[:, 1], xy[:, 0]]
            spread = lambda al: float(1.4826 * np.median(np.abs(s_at / np.sqrt(vb_at + al * vs_at))))  # noqa: E731
            if spread(0.0) > 1.0:
                lo, hi = 0.0, 1.0
                while spread(hi) > 1.0 and hi < 1e12:
                    hi *= 10.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if spread(mid) > 1.0 else (lo, mid)
                alpha = hi
    Z = S / np.sqrt(VB + alpha * VS)
    k = _noise(Z, mask)
    return {"scorr": (Z / k).astype(np.float32), "s": S.astype(np.float32), "sigma_n": sn, "sigma_r": sr,
            "source_term": alpha, "scale": k, "tiles": info}
