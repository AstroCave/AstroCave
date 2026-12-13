"""Photometry of one target on one night, AAVSO style, with the safeguards learned on Nova M31 2025-10a.

Everything is on the 2x2 luminance stacks (pixel coordinates of the night) and goes through the same PSF:
  shape        a Moffat fitted to isolated, unsaturated stars near the target (then held fixed)
  zero point   the PSF flux of AAVSO chart comparison stars (V): median, with its scatter; the check star is held out
  check gate   the check star must come out within CHECK_TOL of its chart value, or the night is not reported
  neighbours   catalogued stars within NEIGHBOUR_FWHM star widths are fitted together with the target. Their
               brightness is HELD at the value measured on nights without the target (free fits trade light
               between stars 3 px apart), so they are subtracted, not shared
  position     with the target detected, its fitted position must be within POSITION_TOL of the catalogue position
               (otherwise a steady star 13.5" away can be measured as the nova)
  noise        three estimates (PSF fits on empty sky, apertures on empty sky, and how much light a 10 % error in
               the neighbours moves); the largest is used, so a "fainter than" limit is never too deep
  limit        then checked by injection: an artificial star at the limit, at the target position, must come out at
               LIMIT_SIGMA or more in both the PSF fit and the aperture, or it is brightened until it does (on
               the real M 31 nights a star at the formula's limit gave only 2.6 sigma; the PSF fit recovers
               84-99 % of a faint star's light)
  detection    S/N >= DETECT_SNR by both the PSF fit and an aperture on the neighbour-subtracted image
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import align

CHECK_TOL = 0.4           # mag: a check star further off than this fails the night
NEIGHBOUR_FWHM = 2.5      # catalogued stars within this many FWHM of the target are fitted with it
UNRESOLVED_FWHM = 0.5     # ... and one closer than this cannot be separated at all: the night is not reported
POSITION_TOL_FWHM = 0.5   # a detection further than this (in FWHM) from the catalogue position is flagged
DETECT_SNR = 5.0
LIMIT_SIGMA = 3.0
LIMIT_MARGIN = 1.15       # the injected (model-shaped) star must reach LIMIT_SIGMA x this: a real star is fitted less
                          # well than the model (synthetic test: 8 % less signal), so the margin covers it
EMPTY_SPOTS = 120         # empty-sky samples per noise estimate


@dataclass
class Star:
    ra: float
    dec: float
    mag: float
    name: str = ""


@dataclass
class NightResult:
    night: str
    ok: bool                       # reportable at all (check star, neighbours resolvable, enough comparison stars)
    detected: bool = False
    mag: float | None = None
    err_stat: float | None = None
    limit: float | None = None     # conservative 3-sigma "fainter than"
    snr_psf: float = 0.0
    snr_ap: float = 0.0
    zp: float = 0.0
    zp_scatter: float = 0.0
    n_comps: int = 0
    check_mag: float | None = None
    fwhm_px: float = 0.0
    offset_arcsec: float | None = None
    neighbours: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------------------- the PSF
class Psf:
    def __init__(self, fwhm: float, beta: float, half: int = 9):
        self.fwhm, self.beta, self.half = float(fwhm), float(beta), int(half)
        self.yy, self.xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)

    def model(self, cx: float, cy: float) -> np.ndarray:
        """Unit total flux, centred at (cx, cy) relative to the box centre."""
        a = self.fwhm / (2 * np.sqrt(2 ** (1 / self.beta) - 1))
        m = (1 + ((self.xx - cx) ** 2 + (self.yy - cy) ** 2) / a ** 2) ** -self.beta
        return m * (self.beta - 1) / (np.pi * a * a)

    def box(self, img: np.ndarray, x: float, y: float):
        x0, y0 = int(round(x)), int(round(y))
        h = self.half
        c = img[y0 - h:y0 + h + 1, x0 - h:x0 + h + 1]
        if c.shape != self.xx.shape or not np.all(np.isfinite(c)):
            return None, 0.0, 0.0
        return c.astype(np.float64), x - x0, y - y0

    def fit(self, img: np.ndarray, x: float, y: float, offsets=((0.0, 0.0),), fixed=(), free_shift: float = 1.0):
        """Fluxes of stars at (x,y)+offsets (shared small shift, background plane), plus ``fixed`` stars
        [(dx, dy, flux)] subtracted at their given flux. Returns (fluxes, shift, residual rms) or None."""
        c, fx, fy = self.box(img, x, y)
        if c is None:
            return None
        k = len(offsets)

        def model(q):
            m = q[k + 2] + q[k + 3] * self.xx + q[k + 4] * self.yy
            for i, (ox, oy) in enumerate(offsets):
                m = m + q[i] * self.model(fx + ox + q[k], fy + oy + q[k + 1])
            for ox, oy, f in fixed:
                m = m + f * self.model(fx + ox + q[k], fy + oy + q[k + 1])
            return m

        b0 = float(np.median(np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])))
        q0 = [max(c.sum() - b0 * c.size, 1.0)] + [0.0] * (k - 1) + [0, 0, b0, 0, 0]
        lo = [-np.inf] * k + [-free_shift, -free_shift, -np.inf, -np.inf, -np.inf]
        hi = [np.inf] * k + [free_shift, free_shift, np.inf, np.inf, np.inf]
        r = least_squares(lambda q: (model(q) - c).ravel(), q0, bounds=(lo, hi))
        return r.x[:k], (float(r.x[k]), float(r.x[k + 1])), float(np.sqrt(np.mean(r.fun ** 2)))


def fit_shape(img: np.ndarray, pts, half: int = 9) -> Psf:
    """A Moffat (FWHM, beta) shared by the given isolated stars."""
    probe = Psf(3.0, 3.0, half)
    cuts = []
    for x, y in pts:
        c, fx, fy = probe.box(img, x, y)
        if c is not None:
            cuts.append((c, fx, fy))
    if len(cuts) < 3:
        raise ValueError("too few isolated stars to measure the star shape")

    def res(q):
        p = Psf(q[0], q[1], half)
        out = []
        for i, (c, fx, fy) in enumerate(cuts):
            f, dx, dy, b0 = q[2 + 4 * i: 6 + 4 * i]
            out.append((c - b0 - f * p.model(fx + dx, fy + dy)).ravel() / max(np.abs(c).max(), 1))
        return np.concatenate(out)

    q0 = [2.5, 2.5]
    lo, hi = [0.8, 1.2], [12, 10]
    for c, _, _ in cuts:
        b0 = np.median(np.concatenate([c[0], c[-1]]))
        q0 += [c.sum() - b0 * c.size, 0, 0, b0]; lo += [0, -1.5, -1.5, -np.inf]; hi += [np.inf, 1.5, 1.5, np.inf]
    r = least_squares(res, q0, bounds=(lo, hi))
    return Psf(r.x[0], r.x[1], half)


def aperture(img: np.ndarray, x: float, y: float, r: float, r_in: float, r_out: float) -> float:
    n = int(np.ceil(r_out)) + 1
    xi, yi = int(round(x)), int(round(y))
    p = img[yi - n:yi + n + 1, xi - n:xi + n + 1]
    if p.shape != (2 * n + 1, 2 * n + 1):
        return float("nan")
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    rr = np.hypot(xx - (x - xi), yy - (y - yi))
    ring = p[(rr > r_in) & (rr <= r_out)]
    return float(p[rr <= r].sum() - np.median(ring) * (rr <= r).sum())


def mag(flux: float, zp: float) -> float | None:
    return round(float(zp - 2.5 * np.log10(flux)), 3) if flux > 0 else None


# ------------------------------------------------------------------------------------------------- one night
class NightPhotometry:
    """Everything one night needs, set up once: star list, PSF shape, zero point, check star."""

    def __init__(self, name: str, img: np.ndarray, to_px, scale_arcsec: float, comps: list[Star], check: Star,
                 near_xy: tuple[float, float]):
        self.name, self.img, self.to_px, self.scale = name, np.nan_to_num(img.astype(np.float64)), to_px, scale_arcsec
        self.flags: list[str] = []
        st = align.stars(self.img, 8000)
        self.tree = cKDTree(st[:, :2]) if len(st) else None
        self.top = 0.5 * float(np.nanmax(self.img))
        h, w = self.img.shape
        nx, ny = near_xy
        iso = [(x, y) for x, y, _ in st if 30 < np.hypot(x - nx, y - ny) < 300 and self.isolated(x, y, 9)
               and self.img[int(y), int(x)] < self.top][:25]
        self.psf = fit_shape(self.img, iso)
        self.r_ap = max(1.5, 0.6 * self.psf.fwhm)
        zps, apc = [], []
        for s in comps:
            x, y = to_px(s.ra, s.dec)
            if not self.inside(x, y) or self.img[int(round(y)), int(round(x))] > self.top or not self.isolated(x, y, 5):
                continue
            r = self.psf.fit(self.img, x, y)
            fa = aperture(self.img, x, y, self.r_ap, 4 + self.r_ap, 8 + self.r_ap)
            if r is not None and r[0][0] > 0:
                zps.append(s.mag + 2.5 * np.log10(r[0][0]))
                if fa > 0:
                    apc.append(fa / r[0][0])
        if len(zps) < 5:
            raise ValueError(f"{name}: only {len(zps)} comparison stars measurable")
        z = np.array(zps)
        self.zp = float(np.median(z))
        self.zp_scatter = float(1.4826 * np.median(np.abs(z - self.zp)))
        self.n_comps = len(zps)
        self.ap_frac = float(np.median(apc)) if apc else 1.0   # aperture light / PSF light, for a star
        cx, cy = to_px(check.ra, check.dec)
        r = self.psf.fit(self.img, cx, cy) if self.inside(cx, cy) else None
        self.check_mag = mag(r[0][0], self.zp) if r is not None else None
        self.check_ok = self.check_mag is not None and abs(self.check_mag - check.mag) <= CHECK_TOL
        if not self.check_ok:
            self.flags.append(f"check star {check.name} read {self.check_mag} against {check.mag} on the chart")

    def inside(self, x, y, m: int = 20) -> bool:
        h, w = self.img.shape
        return m < x < w - m and m < y < h - m

    def isolated(self, x, y, r) -> bool:
        return self.tree is None or len(self.tree.query_ball_point((x, y), r)) <= 1

    def empty_spots(self, around, seed: int, n: int = EMPTY_SPOTS):
        rng = np.random.default_rng(seed)
        out, tries = [], 0
        while len(out) < n and tries < n * 50:
            tries += 1
            x, y = np.asarray(around) + rng.uniform(-150, 150, 2)
            if self.inside(x, y) and (self.tree is None or not self.tree.query_ball_point((x, y), 2 * self.psf.fwhm)):
                out.append((x, y))
        return out

    def flux_of(self, m: float) -> float:
        return 10 ** (-0.4 * (m - self.zp))

    def cutouts(self, xy, neighbours: list[tuple[float, float, float]], half: int = 20):
        """(as stacked, with the neighbours subtracted), both resampled so the catalogue position is the exact
        centre pixel, and stretched alike (asinh on this night's sky noise): 8-bit, unmarked."""
        import cv2
        sub = self.img.copy()
        if neighbours:
            r = self.psf.fit(self.img, xy[0], xy[1], fixed=[(dx, dy, self.flux_of(m)) for dx, dy, m in neighbours])
            shift = r[1] if r is not None else (0.0, 0.0)
            x0, y0, hb = int(round(xy[0])), int(round(xy[1])), self.psf.half
            fx, fy = xy[0] - x0, xy[1] - y0
            for dx, dy, m in neighbours:
                sub[y0 - hb:y0 + hb + 1, x0 - hb:x0 + hb + 1] -= self.flux_of(m) * self.psf.model(fx + dx + shift[0], fy + dy + shift[1])
        sky = float(np.median(self.img[::4, ::4]))
        noise = float(1.4826 * np.median(np.abs(self.img[::4, ::4] - sky))) + 1e-6
        M = np.float32([[1, 0, half - xy[0]], [0, 1, half - xy[1]]])
        out = []
        for im in (self.img, sub):
            c = cv2.warpAffine(im.astype(np.float32), M, (2 * half + 1, 2 * half + 1), flags=cv2.INTER_LINEAR)
            v = np.arcsinh(np.clip((c - sky) / (3 * noise), -1, None)) / np.arcsinh(60)
            out.append((np.clip(v, 0, 1) * 255).astype(np.uint8))
        return out[0], out[1]

    def neighbour_alone(self, xy, offset) -> float | None:
        """The neighbour's magnitude with the target forced to nothing (for nights without the target)."""
        r = self.psf.fit(self.img, xy[0] + offset[0], xy[1] + offset[1])
        return mag(r[0][0], self.zp) if r is not None else None

    def add_star(self, img: np.ndarray, x: float, y: float, flux: float) -> None:
        hb = self.psf.half
        x0, y0 = int(round(x)), int(round(y))
        img[y0 - hb:y0 + hb + 1, x0 - hb:x0 + hb + 1] += flux * self.psf.model(x - x0, y - y0)

    def injected_limit(self, xy, fixed, shift, flux: float, noise_psf: float, noise_ap: float) -> float:
        """The faintest flux that an artificial star at the target position shows at LIMIT_SIGMA x LIMIT_MARGIN or more in BOTH the
        PSF fit and the aperture, starting from ``flux`` and only ever brightening it (never a deeper limit)."""
        if not (flux > 0 and noise_psf > 0 and noise_ap > 0):
            return flux
        x0, y0, hb = int(round(xy[0])), int(round(xy[1])), self.psf.half
        _, fx, fy = self.psf.box(self.img, xy[0], xy[1])
        for _ in range(60):
            img = self.img.copy()
            self.add_star(img, xy[0], xy[1], flux)
            r = self.psf.fit(img, xy[0], xy[1], fixed=fixed)
            sub = img.copy()
            for dx, dy, fl in fixed:
                sub[y0 - hb:y0 + hb + 1, x0 - hb:x0 + hb + 1] -= fl * self.psf.model(fx + dx + shift[0], fy + dy + shift[1])
            fa = aperture(sub, xy[0] + shift[0], xy[1] + shift[1], self.r_ap, 4 + self.r_ap, 8 + self.r_ap) / self.ap_frac
            need = LIMIT_SIGMA * LIMIT_MARGIN
            if r is not None and float(r[0][0]) / noise_psf >= need and fa / noise_ap >= need:
                return flux
            flux *= 1.02
        return flux

    def measure(self, xy, neighbours: list[tuple[float, float, float]]) -> NightResult:
        """The target at pixel ``xy``; ``neighbours``: (dx, dy, magnitude) held fixed and subtracted."""
        res = NightResult(self.name, ok=self.check_ok, zp=round(self.zp, 3), zp_scatter=round(self.zp_scatter, 3),
                          n_comps=self.n_comps, check_mag=self.check_mag, fwhm_px=round(self.psf.fwhm, 2),
                          flags=list(self.flags))
        fixed = [(dx, dy, self.flux_of(m)) for dx, dy, m in neighbours]
        r = self.psf.fit(self.img, xy[0], xy[1], fixed=fixed)
        if r is None:
            res.ok = False; res.flags.append("the target is too near the edge"); return res
        f, shift, _ = r
        f = float(f[0])
        # noise 1: the same fit on empty sky
        e1 = []
        for x, y in self.empty_spots(xy, 1):
            q = self.psf.fit(self.img, x, y)
            if q is not None:
                e1.append(q[0][0])
        # noise 2: apertures on empty sky, in PSF-flux units
        e2 = [aperture(self.img, x, y, self.r_ap, 4 + self.r_ap, 8 + self.r_ap) / self.ap_frac
              for x, y in self.empty_spots(xy, 2)]
        mad = lambda v: float(1.4826 * np.median(np.abs(np.asarray(v) - np.median(v)))) if len(v) else float("inf")
        n1, n2 = mad(e1), mad(e2)
        # noise 3: the neighbours' brightness uncertain by 10 %: how far the target's light moves
        leak = 0.0
        if fixed:
            lo = self.psf.fit(self.img, xy[0], xy[1], fixed=[(dx, dy, fl * 0.9) for dx, dy, fl in fixed])
            hi = self.psf.fit(self.img, xy[0], xy[1], fixed=[(dx, dy, fl * 1.1) for dx, dy, fl in fixed])
            if lo is not None and hi is not None:
                leak = abs(float(lo[0][0]) - float(hi[0][0])) / 2
        noise_psf = float(np.hypot(n1, leak))
        noise_all = max(noise_psf, float(np.hypot(n2, leak)))
        # second estimator: aperture on the neighbour-subtracted image
        sub = self.img.copy()
        c, fx, fy = self.psf.box(sub, xy[0], xy[1])
        if fixed:
            x0, y0, hb = int(round(xy[0])), int(round(xy[1])), self.psf.half
            for dx, dy, fl in fixed:
                sub[y0 - hb:y0 + hb + 1, x0 - hb:x0 + hb + 1] -= fl * self.psf.model(fx + dx + shift[0], fy + dy + shift[1])
        fa = aperture(sub, xy[0] + shift[0], xy[1] + shift[1], self.r_ap, 4 + self.r_ap, 8 + self.r_ap) / self.ap_frac
        res.snr_psf = round(f / noise_psf, 1) if noise_psf > 0 else 0.0
        res.snr_ap = round(fa / max(float(np.hypot(n2, leak)), 1e-9), 1)
        # a faint something below the detection threshold still counts: the limit sits above it
        lim_flux = max(f, fa, 0.0) + LIMIT_SIGMA * noise_all
        res.limit = mag(self.injected_limit(xy, fixed, shift, lim_flux, noise_psf, float(np.hypot(n2, leak))), self.zp)
        if res.snr_psf >= DETECT_SNR and res.snr_ap >= DETECT_SNR:
            res.detected = True
            res.mag = mag(f, self.zp)
            res.err_stat = round(float(np.hypot(1.0857 * noise_psf / f, self.zp_scatter / np.sqrt(self.n_comps))), 3)
            # position: free fit of the target alone (neighbours held), up to 2 FWHM away
            p = self.psf.fit(self.img, xy[0], xy[1], fixed=fixed, free_shift=2 * self.psf.fwhm)
            if p is not None:
                off = float(np.hypot(*p[1])) * self.scale
                res.offset_arcsec = round(off, 2)
                if off > POSITION_TOL_FWHM * self.psf.fwhm * self.scale:
                    res.ok = False
                    res.flags.append(f"the light peaks {off:.1f}\" from the catalogue position: a different star?")
        elif res.snr_psf >= DETECT_SNR or res.snr_ap >= DETECT_SNR:
            res.flags.append(f"one estimator sees it (S/N {res.snr_psf} PSF, {res.snr_ap} aperture), the other does "
                             "not: reported only as a limit")
        return res
