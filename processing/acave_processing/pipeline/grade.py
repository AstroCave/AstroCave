"""Grade a night's lights against the night itself before stacking (a common approach
rejects only against the session's median, so a fault every frame shares never rejects anything, while a
cloudy, windy or trailed frame stands out).

Each light is measured on a 2x2-binned copy (the colour pattern averaged away): the sky level above its own noise,
how many stars stand out, their size (FWHM from second moments) and roundness (eccentricity). A frame goes out when
it is far from the night's median:

* stars wider than 1.35x the median FWHM (seeing, focus, wind), or more elongated than the median by 0.2
  (trailing; a shared elongation is the optics and stays);
* fewer than half the median star count (cloud, dew, haze);
* sky more than 1.5x the median above the bias (Moon, dawn, light);
* or the rig's own guiding note on the frame says bad (GUIDEQ, written by AstroCave).

Never more than 40% of the night: when that many stand out, the night is like that and every frame stays (said).
No host imports; numpy, scipy, astropy only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MAX_OUT = 0.4
FWHM_X = 1.35
ECC_PLUS = 0.2
STARS_X = 0.5
SKY_X = 1.5


def measure(path: Path, pedestal: float = 0.0) -> dict:
    from astropy.io import fits  # noqa: PLC0415
    from scipy import ndimage as nd  # noqa: PLC0415
    with fits.open(path, memmap=False) as hd:   # uint16 frames carry BZERO: no memory map
        h = hd[0].header
        d = np.asarray(hd[0].data, np.float32)
    hh, ww = (d.shape[0] // 2) * 2, (d.shape[1] // 2) * 2
    b = d[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2).mean(axis=(1, 3))
    c = b[b.shape[0] // 8:-b.shape[0] // 8, b.shape[1] // 8:-b.shape[1] // 8]
    sky = float(np.median(c))
    mad = float(np.median(np.abs(c[::4, ::4] - sky))) * 1.4826 or 1.0
    sat = float(np.percentile(c, 99.999))
    peaks = (c == nd.maximum_filter(c, 7)) & (c > sky + 8 * mad) & (c < 0.9 * sat)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(c[ys, xs])[::-1][:150]
    fw, ec = [], []
    r = 5
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    for y, x in zip(ys[order], xs[order]):
        if y < r or x < r or y >= c.shape[0] - r or x >= c.shape[1] - r:
            continue
        s = c[y - r:y + r + 1, x - r:x + r + 1] - sky
        s = np.clip(s, 0, None)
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
        fw.append(2.355 * np.sqrt((l1 + l2) / 2) * 2)   # x2: back to unbinned pixels
        ec.append(float(np.sqrt(max(0.0, 1 - l2 / l1))))
    return {"file": path.name, "sky": sky - pedestal, "stars": int(len(ys)),
            "fwhm": float(np.median(fw)) if fw else None, "ecc": float(np.median(ec)) if ec else None,
            "guide": str(h.get("GUIDEQ") or "")}


def grade(rows: list[dict]) -> tuple[list[str], list[str]]:
    """(files kept, reasons for each file left out, in the night's order)."""
    def med(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return float(np.median(v)) if v else None
    mf, me, ms, mk = med("fwhm"), med("ecc"), med("stars"), med("sky")
    why: dict[str, str] = {}
    for r in rows:
        w = []
        if r.get("guide") == "bad":
            w.append("guiding marked bad")
        if mf and r.get("fwhm") and r["fwhm"] > FWHM_X * mf:
            w.append(f"stars {r['fwhm']:.1f} px wide (night {mf:.1f})")
        if me is not None and r.get("ecc") is not None and r["ecc"] > me + ECC_PLUS:
            w.append(f"stars elongated {r['ecc']:.2f} (night {me:.2f})")
        if ms and r["stars"] < STARS_X * ms:
            w.append(f"{r['stars']} stars (night {ms:.0f}): cloud or haze")
        if mk and mk > 0 and r["sky"] > SKY_X * mk:
            w.append(f"sky {r['sky']:.0f} (night {mk:.0f})")
        if w:
            why[r["file"]] = "; ".join(w)
    if len(why) > MAX_OUT * len(rows):
        return [r["file"] for r in rows], [f"{len(why)} of {len(rows)} frames stand out: the night was like that, "
                                           "every frame kept"]
    return [r["file"] for r in rows if r["file"] not in why], [f"{f}: {w}" for f, w in why.items()]
