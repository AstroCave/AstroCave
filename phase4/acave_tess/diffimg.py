"""Difference imaging and candidate detection on a TESS cutout cube.

Steps
1. Drop bad cadences (quality bitmask) and remove a per-frame background plane
   (handles TESS scattered light to first order).
2. Bin in time (median per bin) to beat down noise and cosmic rays.
3. Reference image = pixel-wise MIN of the median of the first and last
   `ref_days` of the sector. Using the fainter of the two catches events that
   rise and stay up (supernovae) as well as ones that come and go (flares,
   novae, CV outbursts).
4. Per-pixel noise from the scatter inside the reference windows.
5. A pixel is "hit" when it stays above `nsigma` for >= `min_bins`
   consecutive bins (or a single very strong burst for >= 2 bins).
6. Hit pixels are grouped into candidates and measured: position, light
   curve, rise time, duration, and artifact tests (dipole = pointing-drift
   residual of a bright star; moving = asteroid).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .fetch import Cube, btjd_to_mjd

# Cadences to drop: attitude tweak, safe mode, coarse point, earth point,
# desaturation event, manual exclude (same spirit as lightkurve "default").
DEFAULT_BITMASK = 1 | 2 | 4 | 8 | 32 | 128
TESS_ZP = 20.44  # Tmag of 1 e-/s

# Tuning presets. "general" = everything (the default).
PRESETS = {
    "general":       dict(bin_hours=1.0, min_bins=3, nsigma=5.0, strong_sigma=12.0, ref_days=2.0),
    "extragalactic": dict(bin_hours=6.0, min_bins=4, nsigma=4.5, strong_sigma=1e9,  ref_days=3.0),
    "galactic":      dict(bin_hours=0.5, min_bins=2, nsigma=5.0, strong_sigma=10.0, ref_days=2.0),
}


@dataclass
class DiffResult:
    tbin: np.ndarray       # bin centre times (BTJD)
    diff: np.ndarray       # binned difference cube (nb, ny, nx), e-/s
    sig: np.ndarray        # significance cube diff/sigma
    sigma: np.ndarray      # per-pixel noise (ny, nx)
    ref: np.ndarray        # reference image
    time: np.ndarray       # unbinned good times
    diff_raw: object = None  # (unused, kept for compatibility)


def remove_background(flux: np.ndarray, frac: float = 0.5) -> np.ndarray:
    """Subtract a fitted plane a + b*x + c*y from each frame, using the
    faintest `frac` of pixels (by median image) as background pixels."""
    nt, ny, nx = flux.shape
    med = np.nanmedian(flux, axis=0)
    finite = np.isfinite(med)
    thresh = np.nanpercentile(med[finite], 100 * frac)
    bmask = finite & (med <= thresh)
    yy, xx = np.mgrid[0:ny, 0:nx]
    A = np.vstack([np.ones(bmask.sum()), xx[bmask] / nx, yy[bmask] / ny]).T
    vals = flux[:, bmask]                       # (nt, npix)
    vals = np.where(np.isfinite(vals), vals, np.nanmedian(vals, axis=1, keepdims=True))
    coef, *_ = np.linalg.lstsq(A, vals.T, rcond=None)  # (3, nt)
    full = np.vstack([np.ones(ny * nx), xx.ravel() / nx, yy.ravel() / ny]).T
    plane = (full @ coef).T.reshape(nt, ny, nx)
    return (flux - plane).astype(np.float32)


def bin_cube(time, flux, bin_hours):
    dt = bin_hours / 24.0
    idx = np.floor((time - time[0]) / dt).astype(int)
    out_t, out_f = [], []
    for b in np.unique(idx):
        sel = idx == b
        if sel.sum() < 2 and bin_hours > 0.4:   # need >=2 frames unless very fine bins
            continue
        out_t.append(time[sel].mean())
        out_f.append(np.nanmedian(flux[sel], axis=0))
    return np.array(out_t), np.array(out_f, dtype=np.float32)


def difference_image(cube: Cube, bin_hours=1.0, ref_days=2.0, bitmask=DEFAULT_BITMASK,
                     drop_high_bkg_pct: float | None = 95.0,
                     correct_systematics: bool = True) -> DiffResult:
    good = (cube.quality & bitmask) == 0
    good &= np.isfinite(cube.flux).sum(axis=(1, 2)) > 0.5 * np.prod(cube.shape)
    t = cube.time[good]
    f = cube.flux[good]
    if drop_high_bkg_pct is not None:
        # Drop the worst scattered-light frames.
        bkg = np.nanpercentile(f.reshape(len(f), -1), 20, axis=1)
        keep = bkg <= np.nanpercentile(bkg, drop_high_bkg_pct)
        t, f = t[keep], f[keep]
    f = remove_background(f)
    tb, fb = bin_cube(t, f, bin_hours)
    if len(tb) < 10:
        raise ValueError("too few good time bins in this sector")

    # Reference windows: the first and last `ref_days` worth of good bins
    # (counted in bins, so data gaps at the sector edges don't empty them).
    nref = max(3, int(round(ref_days * 24 / bin_hours)))
    nref = min(nref, len(tb) // 3)
    if nref < 3:
        raise ValueError("too few good time bins for reference windows")

    def _ref(cube_):
        r1 = np.nanmedian(cube_[:nref], axis=0)
        r2 = np.nanmedian(cube_[-nref:], axis=0)
        return r1, r2, np.fmin(r1, r2)

    r1, r2, ref0 = _ref(fb)
    diff = np.nan_to_num(fb - ref0)
    if correct_systematics:
        diff = _remove_global_systematics(diff, np.nan_to_num(ref0))
    # re-reference the corrected cube
    r1, r2, refc = _ref(diff)
    diff = diff - refc
    resid = np.concatenate([diff[:nref] + refc - r1, diff[-nref:] + refc - r2])
    sigma = 1.4826 * np.nanmedian(np.abs(resid), axis=0)
    floor = 0.5 * np.nanmedian(sigma)
    sigma = np.where(np.isfinite(sigma), np.maximum(sigma, floor), np.inf)
    sig = diff / sigma
    return DiffResult(tb, diff.astype(np.float32), sig, sigma, ref0, t, None)


def _remove_global_systematics(diff, ref):
    """Per time bin, fit and subtract a model built from the reference image:
    a brightness scale, sub-pixel shifts and PSF-width changes (image
    gradients and curvatures), each allowed to vary linearly across the
    cutout. In early sectors every star drifts by a few percent over an
    orbit; this removes most of that while leaving a new point source
    (which no combination of these terms can mimic) alone."""
    ny, nx = ref.shape
    gy, gx = np.gradient(ref)
    gyy, _ = np.gradient(gy)
    gxy, gxx = np.gradient(gx)
    yy, xx = np.mgrid[0:ny, 0:nx]
    X, Y = xx / nx - 0.5, yy / ny - 0.5
    base = [ref, gx, gy, gxx, gyy, gxy]
    G = np.stack([b.ravel() for b in base + [b * X for b in base] + [b * Y for b in base]], 1)
    D = diff.reshape(len(diff), -1)
    coef, *_ = np.linalg.lstsq(G, D.T, rcond=None)
    return (D - (G @ coef).T).reshape(diff.shape)


def _psf_corr(stamp, sigma=0.9):
    """Correlation of a difference stamp with a centred Gaussian PSF (1 = clean point source)."""
    st = np.nan_to_num(np.asarray(stamp, float))
    if st.size < 9:
        return 0.0
    ny, nx = st.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    w = np.clip(st, 0, None)
    if w.sum() <= 0:
        return 0.0
    cy, cx = (yy * w).sum() / w.sum(), (xx * w).sum() / w.sum()
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    a, b = st.ravel() - st.mean(), g.ravel() - g.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def _shape_metrics(st, cy, cx):
    """concentration: share of positive flux (9x9) inside the central 3x3; ~0.7 for a
    point source, small for diffuse scattered light. streak: positive flux along the
    centre's column or row outside the 3x3, relative to the 3x3; ~0.2 for a point
    source, >1 for bleed columns / CCD straps / row glints."""
    st = np.clip(np.nan_to_num(np.asarray(st, float)), 0, None)
    if st.size == 0 or st.sum() <= 0:
        return 0.0, 0.0
    ny, nx = st.shape
    core = st[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2].sum()
    if core <= 0:
        return 0.0, 9.9
    conc = core / st.sum()
    col = st[:, max(cx - 1, 0):cx + 2].sum() - core
    row = st[max(cy - 1, 0):cy + 2, :].sum() - core
    # normalise by how much band lies outside the core (edges have less)
    col /= max(ny - 3, 1) / 6
    row /= max(nx - 3, 1) / 6
    return float(conc), float(max(col, row) / core)


def box3(a):
    """3x3 aperture sum at every pixel (PSF-matched filter for TESS)."""
    size = (1, 3, 3) if a.ndim == 3 else 3
    return ndimage.uniform_filter(np.nan_to_num(a), size=size, mode="nearest") * 9


def common_mode_scores(lcs, k=2):
    """For each light curve, the fraction of its variance explained by the top-k
    shapes shared by all the *other* candidates. Systematics share a shape
    across the field (score near 1); a real transient has its own (lower)."""
    L = np.asarray(lcs, float)
    if len(L) < 6:
        return np.full(len(L), np.nan)
    L = L - L.mean(1, keepdims=True)
    L /= np.linalg.norm(L, axis=1, keepdims=True) + 1e-12
    out = []
    for i in range(len(L)):
        _, _, vt = np.linalg.svd(np.delete(L, i, 0), full_matrices=False)
        out.append(float(np.sum((vt[:k] @ L[i]) ** 2)))
    return np.array(out)


def _max_run(det):
    """Longest run of True along axis 0, and the index where it ends."""
    run = np.zeros(det.shape[1:], dtype=int)
    best = np.zeros_like(run)
    best_end = np.zeros_like(run)
    for i in range(det.shape[0]):
        run = (run + 1) * det[i]
        better = run > best
        best = np.where(better, run, best)
        best_end = np.where(better, i, best_end)
    return best, best_end


def _segment(mask, i):
    """Contiguous True segment of 1-D mask that contains index i."""
    if not mask[i]:
        return i, i
    a = i
    while a > 0 and mask[a - 1]:
        a -= 1
    b = i
    while b < len(mask) - 1 and mask[b + 1]:
        b += 1
    return a, b


def classify_event(rise_d, dur_d, still_up_at_end, moving, dipole, streak=False, diffuse=False):
    if moving:
        return "moving (asteroid?)"
    if streak:
        return "artifact (column/row streak)"
    if diffuse:
        return "artifact (diffuse glow, not a point source)"
    if dipole:
        return "artifact (pointing/drift residual)"
    if rise_d < 0.1 and dur_d < 1.0:
        return "flare"
    if dur_d < 3.0 and not still_up_at_end:
        return "fast outburst (flare/CV/microlensing?)"
    if rise_d >= 2.0 or still_up_at_end:
        return "slow rise (SN/TDE/nova-like)"
    return "outburst (CV/nova/YSO?)"


def detect(cube: Cube, mode="general", bin_hours=None, min_bins=None, nsigma=None,
           strong_sigma=None, ref_days=None, edge=2, ap_radius=1, max_candidates=300, min_sep=2, cm_max=0.85):
    p = dict(PRESETS[mode])
    for k, v in dict(bin_hours=bin_hours, min_bins=min_bins, nsigma=nsigma,
                     strong_sigma=strong_sigma, ref_days=ref_days).items():
        if v is not None:
            p[k] = v
    dr = difference_image(cube, p["bin_hours"], p["ref_days"])
    psig = np.nan_to_num(dr.sig, nan=0.0)          # per-pixel significance
    # detect on 3x3 aperture sums: matches the TESS PSF and keeps a faint
    # source from being swamped by a brighter neighbour
    ap_diff = box3(dr.diff)
    ap_err = np.sqrt(box3(np.where(np.isfinite(dr.sigma), dr.sigma, 0) ** 2))
    sig = np.where(ap_err > 0, ap_diff / np.where(ap_err > 0, ap_err, 1), 0.0)
    nb, ny, nx = sig.shape

    det = sig > p["nsigma"]
    run, run_end = _max_run(det)
    smax = sig.max(axis=0)
    hit = (run >= p["min_bins"]) | ((smax > p["strong_sigma"]) & (run >= 2))
    hit[:edge, :] = hit[-edge:, :] = False
    hit[:, :edge] = hit[:, -edge:] = False

    labels, n = ndimage.label(hit, structure=np.ones((3, 3)))
    # One candidate per local maximum (not per connected blob): in crowded
    # fields a real transient can touch a bright star's residual blob.
    sm = np.where(hit, smax, 0.0)
    peaks = hit & (sm == ndimage.maximum_filter(sm, size=2 * min_sep + 1))
    cands = []
    for y0, x0 in zip(*np.nonzero(peaks)):
        comp = labels == labels[y0, x0]

        # 3x3 aperture light curve
        lc = ap_diff[:, y0, x0]
        lc_err = float(ap_err[y0, x0])
        lc_sig = lc / lc_err
        ipk = int(np.nanargmax(lc_sig))
        a, b = _segment(lc_sig > 3.0, ipk)
        t_start, t_peak, t_end = dr.tbin[a], dr.tbin[ipk], dr.tbin[b]
        still_up = b >= nb - 2

        # dipole test at peak: strong negative lobe next to the positive one
        yy = slice(max(y0 - 2, 0), y0 + 3)
        xx = slice(max(x0 - 2, 0), x0 + 3)
        stamp = dr.diff[ipk, yy, xx]
        pos = np.nansum(stamp[stamp > 0])
        neg = -np.nansum(stamp[stamp < 0])
        dipole_ratio = float(neg / pos) if pos > 0 else 9.9
        dipole = dipole_ratio > 0.6

        # moving test: centroid of significant pixels per detected bin
        cents = []
        box = psig[a:b + 1, max(y0 - 4, 0):y0 + 5, max(x0 - 4, 0):x0 + 5]
        oy, ox = max(y0 - 4, 0), max(x0 - 4, 0)
        for fr in box:
            w = np.where(fr > p["nsigma"], fr, 0)
            if w.sum() > 0:
                gy, gx = np.mgrid[0:fr.shape[0], 0:fr.shape[1]]
                cents.append(((gy * w).sum() / w.sum() + oy, (gx * w).sum() / w.sum() + ox))
        span = 0.0
        if len(cents) >= 2:
            c = np.array(cents)
            span = float(np.hypot(*(c.max(0) - c.min(0))))
        moving = span > 2.0 and (t_end - t_start) < 1.0

        # extra vetting features
        ref_ap = float(np.nansum(np.nan_to_num(dr.ref)[max(y0 - 1, 0):y0 + 2, max(x0 - 1, 0):x0 + 2]))
        seg = dr.diff[a:b + 1, max(y0 - 2, 0):y0 + 3, max(x0 - 2, 0):x0 + 3]
        mean_stamp = np.nanmean(seg, axis=0) if len(seg) else stamp
        psf_corr = _psf_corr(mean_stamp)
        # shape tests on a 9x9 mean difference stamp over the event
        big = dr.diff[a:b + 1, max(y0 - 4, 0):y0 + 5, max(x0 - 4, 0):x0 + 5]
        conc, streak = _shape_metrics(np.nanmean(big, axis=0), y0 - max(y0 - 4, 0), x0 - max(x0 - 4, 0))
        # light-curve roughness: point-to-point scatter vs amplitude
        d1 = np.diff(lc)
        rough = float(1.4826 * np.median(np.abs(d1)) / max(abs(lc[ipk]), 1e-6)) if len(d1) else 0.0

        coord = cube.pix_to_sky(x0, y0)
        peak_flux = float(lc[ipk])
        cands.append(dict(
            sector=cube.sector, camera=cube.camera, ccd=cube.ccd,
            x=int(x0), y=int(y0), ra=round(coord.ra.deg, 6), dec=round(coord.dec.deg, 6),
            t_start_btjd=round(float(t_start), 4), t_peak_btjd=round(float(t_peak), 4),
            t_end_btjd=round(float(t_end), 4), mjd_peak=round(float(btjd_to_mjd(t_peak)), 4),
            rise_days=round(float(t_peak - t_start), 3), duration_days=round(float(t_end - t_start), 3),
            peak_sigma_pix=round(float(smax[y0, x0]), 1), peak_sigma_ap=round(float(lc_sig[ipk]), 1),
            peak_flux_e_s=round(peak_flux, 2),
            peak_tmag_diff=round(TESS_ZP - 2.5 * np.log10(peak_flux), 2) if peak_flux > 0 else None,
            n_pix=int(comp.sum()), run_bins=int(run[y0, x0]),
            dipole_ratio=round(dipole_ratio, 2), centroid_span_px=round(span, 2),
            still_up_at_end=bool(still_up),
            ref_ap_flux=round(ref_ap, 1), frac_amp=round(peak_flux / max(ref_ap, 1.0), 3),
            psf_corr=round(psf_corr, 3), lc_rough=round(rough, 4),
            frac_up=round(float((b - a + 1) / nb), 3),
            concentration=round(conc, 3), streak=round(streak, 3),
            class_guess=classify_event(t_peak - t_start, t_end - t_start, still_up, moving, dipole,
                                       streak > 2.5, conc < 0.12),
            _lc=(dr.tbin, lc, lc_err),
        ))
    # Common-mode test: shapes shared across the field are systematics.
    scores = common_mode_scores([c["_lc"][1] for c in cands])
    for c, sc in zip(cands, scores):
        c["common_mode"] = None if np.isnan(sc) else round(float(sc), 2)
        if not np.isnan(sc) and sc > cm_max and not c["class_guess"].startswith(("artifact", "moving")):
            c["class_guess"] = "artifact (field-wide systematic)"
    # real-looking candidates first, then by significance
    cands.sort(key=lambda c: (c["class_guess"].startswith(("artifact", "moving")), -c["peak_sigma_ap"]))
    return cands[:max_candidates], dr, p
