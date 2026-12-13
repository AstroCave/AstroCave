"""Offline end-to-end test on a synthetic TESS-like cube.

Injects a slowly rising supernova, a stellar flare, a moving asteroid and an
eclipsing binary into a noisy star field with pointing jitter and scattered
light, then checks that the detector finds the SN and flare, does not report
the asteroid as a real transient, and that the variability module gets the EB
period. Run from phase4:  python3 -m acave_tess.selftest
"""
import os
import sys

import numpy as np
from astropy.wcs import WCS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from acave_tess.fetch import Cube  # noqa: E402
from acave_tess.diffimg import detect  # noqa: E402
from acave_tess.variability import characterize  # noqa: E402

rng = np.random.default_rng(42)
N, NT, CAD = 50, 1300, 30 / 1440  # 50x50 px, 1300 x 30-min frames (~27 d)
EXPT = 1440.0  # effective seconds per FFI
t = 1325.3 + np.arange(NT) * CAD
gap = (t > t[0] + 13.0) & (t < t[0] + 14.0)  # mid-sector downlink gap
t = t[~gap]
nt = len(t)
yy, xx = np.mgrid[0:N, 0:N]


def psf(x0, y0, s=0.85):
    g = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s))
    return g / g.sum()


stars = [(rng.uniform(3, 47), rng.uniform(3, 47), 10 ** rng.uniform(2, 4.6)) for _ in range(40)]
SN = (30.0, 20.0)
FLARE_STAR = (12.0, 38.0, 600.0)
EB = (40.0, 40.0, 6000.0)
stars += [FLARE_STAR, EB]

jit = rng.normal(0, 0.03, size=(nt, 2))
flux = np.zeros((nt, N, N), np.float32)
dt = t - t[0]
for i in range(nt):
    img = np.full((N, N), 120.0)
    # scattered light ramp at orbit ends
    img += 300 * (np.exp(-(dt[i]) / 0.8) + np.exp(-(dt[i] - 13.5) ** 2 / 0.3)) * (xx / N)
    for (x0, y0, f0) in stars:
        f = f0
        if (x0, y0) == EB[:2]:
            ph = ((t[i] - 1326.0) / 2.3) % 1.0
            f *= 1 - 0.15 * np.exp(-((min(ph, 1 - ph)) / 0.02) ** 2) \
                   - 0.06 * np.exp(-((ph - 0.5) / 0.02) ** 2)
        if (x0, y0) == FLARE_STAR[:2] and dt[i] > 7.0:
            f += 500 * np.exp(-(dt[i] - 7.0) / (1.5 / 24))
        img += f * psf(x0 + jit[i, 0], y0 + jit[i, 1])
    # supernova: rises from day 9, ~linear in mag, ~200 e/s at end
    if dt[i] > 9:
        fsn = 200 * min(1.0, ((dt[i] - 9) / 16) ** 1.5)
        img += fsn * psf(SN[0] + jit[i, 0], SN[1] + jit[i, 1])
    # asteroid: crosses field in ~2 days around day 18
    if 17 < dt[i] < 19:
        f_ = (dt[i] - 17) / 2
        img += 250 * psf(5 + 40 * f_, 5 + 8 * f_)
    flux[i] = rng.normal(img, np.sqrt(img * EXPT) / EXPT)

w = WCS(naxis=2)
w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
w.wcs.crval = [64.5, -63.6]
w.wcs.crpix = [25, 25]
w.wcs.cdelt = [-21 / 3600, 21 / 3600]
cube = Cube(t, flux, np.ones_like(flux), np.zeros(nt, int), w, sector=99, camera=1, ccd=1)

cands, dr, params = detect(cube, mode="general")
print(f"params: {params}")
for c in cands:
    print(f"  ({c['x']:2d},{c['y']:2d}) sig={c['peak_sigma_ap']:6.1f} rise={c['rise_days']:5.2f}d "
          f"dur={c['duration_days']:5.2f}d dip={c['dipole_ratio']:.2f} span={c['centroid_span_px']:.1f} "
          f"-> {c['class_guess']}")


def near(c, x, y, r=2):
    return abs(c["x"] - x) <= r and abs(c["y"] - y) <= r


real = [c for c in cands if not c["class_guess"].startswith(("artifact", "moving"))]
sn = [c for c in real if near(c, *SN)]
fl = [c for c in real if near(c, *FLARE_STAR[:2])]
ast = [c for c in real if 5 <= c["x"] <= 45 and abs(c["y"] - (5 + 8 * (c["x"] - 5) / 40)) < 2
       and not near(c, *SN) and not near(c, *FLARE_STAR[:2])]
assert sn, "supernova not recovered"
assert "slow rise" in sn[0]["class_guess"], sn[0]["class_guess"]
assert fl, "flare not recovered"
assert fl[0]["class_guess"] == "flare", fl[0]["class_guess"]
assert not ast, f"asteroid reported as real transient: {ast}"
others = [c for c in real if not (near(c, *SN) or near(c, *FLARE_STAR[:2]) or near(c, *EB[:2]))]
print(f"false positives (non-artifact, not SN/flare/EB): {len(others)}")
assert len(others) <= 1, others

# variability module on the EB
good = slice(None)
ys, xs = slice(39, 42), slice(39, 42)
from acave_tess.diffimg import remove_background  # noqa: E402
fb = remove_background(flux)
lc = fb[:, ys, xs].sum(axis=(1, 2))
lc /= np.median(lc)
res = characterize(t, lc)
P = res["period_bls"]
print(f"EB: class={res['class_guess']} P_bls={P:.4f} P_ls={res['period_ls']:.4f} "
      f"n_minima={len(res.get('eclipse_times', []))}")
print({k:v for k,v in res.items() if k!="eclipse_times"}); assert res["class_guess"].startswith("eclipsing")
assert min(abs(P - 2.3), abs(2 * P - 2.3)) < 0.01, P
print("ALL SYNTHETIC TESTS PASSED")
for e in res["eclipse_times"]:
    true = 1326.0 + round((e["t_min"] - 1326.0) / 2.3) * 2.3
    print(f"  min {e['t_min']:.5f} +/- {e['err']:.5f}  true {true:.5f}  diff {(e['t_min']-true)*1440:+.1f} min")
