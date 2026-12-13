"""Fake-star injection: how faint a new star each night could have shown, measured, not guessed.

Artificial stars of known light, shaped like that night's stars, are added at random empty places of the night
(both halves too: a real star is in each), and the night is searched again exactly as the search does. The share
found at each brightness gives the night's completeness; the light at which half are found is its 50 % limit, in
sigma of the difference's aperture noise and, with a zero point, in Gaia G magnitudes. This is how surveys state
their depth (PTF/iPTF, ZTF); it also yields real-star examples for the real-or-false sorter (realbogus.py).

Fakes are put where the reference shows no star (so they are new, not brighter), ``SPACING`` px apart, never in the
masked parts. The images given are copied; the search's own are never changed.
"""

from __future__ import annotations

import numpy as np

LEVELS = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 20.0)   # fake light, in sigma of the difference's aperture noise
PER_LEVEL = 30
SPACING = 40
MATCH_PX = 2.5


def _psf(fwhm: float, r: int = 8) -> np.ndarray:
    s = max(fwhm, 1.0) / 2.3548
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    p = np.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))
    return p / p.sum()


def places(mask: np.ndarray, ref: np.ndarray, n: int, seed: int = 7) -> np.ndarray:
    """n random (x, y) inside the mask, on empty sky of the reference, SPACING apart."""
    rng = np.random.default_rng(seed)
    h, w = mask.shape
    noise = 1.4826 * np.median(np.abs(ref[mask][::50] - np.median(ref[mask][::50]))) + 1e-6
    out: list = []
    tries = 0
    while len(out) < n and tries < 200 * n:
        tries += 1
        x, y = int(rng.uniform(30, w - 30)), int(rng.uniform(30, h - 30))
        if not mask[y, x] or abs(ref[y - 3:y + 4, x - 3:x + 4]).max() > 5 * noise:
            continue
        if out and np.min(np.hypot(np.array(out)[:, 0] - x, np.array(out)[:, 1] - y)) < SPACING:
            continue
        out.append((x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5)))
    return np.array(out, float).reshape(-1, 2)


def add(img: np.ndarray, xy: np.ndarray, light: np.ndarray, fwhm: float) -> np.ndarray:
    """A copy of ``img`` with stars of total ``light`` at ``xy`` (sub-pixel by interpolating the PSF)."""
    out = np.array(img, np.float32, copy=True)
    r = 8
    for (x, y), f in zip(xy, light):
        xi, yi = int(np.floor(x)), int(np.floor(y))
        s = max(fwhm, 1.0) / 2.3548
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        p = np.exp(-((xx - (x - xi)) ** 2 + (yy - (y - yi)) ** 2) / (2 * s * s))
        p /= p.sum()
        sl = out[yi - r:yi + r + 1, xi - r:xi + r + 1]
        if sl.shape == p.shape:
            sl += (f * p).astype(np.float32)
    return out


def run(C: dict, find, detect_map=None, ref_stars=None, zp: float | None = None, seed: int = 7) -> dict:
    """Inject, search again, count. ``find``: search.find; ``detect_map(C2) -> zmap or None`` for the detector.
    Returns {"levels": [{"sigma", "found", "of"}], "limit_sigma", "limit_mag", "examples": [(xy, sigma, found)]}."""
    from .search import aperture_noise
    noise = aperture_noise(C["im"] - C["ref"], C["mask"])
    xy = places(C["mask"], C["ref"], len(LEVELS) * PER_LEVEL, seed)
    if len(xy) < len(LEVELS) * 5:
        return {"levels": [], "limit_sigma": None, "limit_mag": None, "examples": []}
    lev = np.repeat(np.array(LEVELS), int(np.ceil(len(xy) / len(LEVELS))))[:len(xy)]
    np.random.default_rng(seed + 1).shuffle(lev)
    # a fake star of "k sigma" is one whose aperture light is k times the difference's aperture noise
    light = lev * noise
    C2 = dict(C)
    fw_b = max(C["fwhm"], C.get("fwhm_ref") or 0.0)        # "im" was blurred to the reference's width when sharper
    C2["im"] = add(C["im"], xy, light, fw_b)
    if C.get("h1") is not None:
        C2["h1"] = add(C["h1"], xy, light, fw_b)
        C2["h2"] = add(C["h2"], xy, light, fw_b)
    if C.get("im0") is not None:
        C2["im0"] = add(C["im0"], xy, light, C["fwhm"])
    zmap = detect_map(C2) if detect_map is not None else None
    found, _ = find(C2["im"], C2["ref"], C2.get("h1"), C2.get("h2"), C2["mask"], C2["trend"], zmap=zmap)
    pts = np.array([[c["x"], c["y"]] for c in found if c["kind"] != "fainter / gone"], float).reshape(-1, 2)
    got = np.zeros(len(xy), bool)
    matched: list = []    # (the spot the search made of a fake, its level): real examples for the sorter
    if len(pts):
        news = [c for c in found if c["kind"] != "fainter / gone"]
        d = np.hypot(xy[:, None, 0] - pts[None, :, 0], xy[:, None, 1] - pts[None, :, 1])
        got = d.min(axis=1) <= MATCH_PX
        for i in np.nonzero(got)[0]:
            matched.append((news[int(np.argmin(d[i]))], float(lev[i])))
    levels = [{"sigma": float(k), "found": int(got[lev == k].sum()), "of": int((lev == k).sum())} for k in LEVELS]
    frac = np.array([l["found"] / max(l["of"], 1) for l in levels])
    lim = None
    for i in range(len(LEVELS)):
        if frac[i] >= 0.5:
            if i == 0:
                lim = LEVELS[0]
            else:
                f0, f1 = frac[i - 1], frac[i]
                lim = float(LEVELS[i - 1] + (0.5 - f0) / max(f1 - f0, 1e-6) * (LEVELS[i] - LEVELS[i - 1]))
            break
    lim_mag = round(zp - 2.5 * np.log10(lim * noise), 2) if (zp is not None and lim) else None
    # false spots the fakes did not explain: what the detector finds on this night without them is the search's own
    return {"levels": levels, "limit_sigma": round(lim, 2) if lim else None, "limit_mag": lim_mag,
            "noise": float(noise), "examples": [(tuple(map(float, p)), float(k), bool(g)) for p, k, g in zip(xy, lev, got)],
            "images": C2, "matched": matched}
