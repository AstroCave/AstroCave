#!/usr/bin/env python3
"""Blend reprojected mosaic panels (MosaicByCoordinates *_ra.xisf) into one seamless linear mosaic.

Per channel, each panel is matched to the panels already placed by a straight-line fit (scale and offset) over their
overlap: the scale from the total light of the stars in both, the offset from the sky (by star peaks a
panel in worse seeing was over-scaled, up to 60 %, and left a seam); with --sky plane also a tilted sky plane fitted
along the join (off by default: it tinted real panels); then all are feathered together by distance from each
panel edge,
and the result cropped to the rectangle every pixel of which is covered. Output: a float32 RGB XISF.

    mosaic_blend.py OUT.xisf PANEL_ra.xisf ... [--feather 400] [--sky plane|off]
"""
import argparse, struct, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
from xisf_read import read

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("panels", nargs="+")
ap.add_argument("--feather", type=int, default=400, help="px over which a panel fades in from its edge")
ap.add_argument("--keyword", action="append", default=[], help="NAME=VALUE FITS keywords for the output (DATE-OBS, FOCALLEN, ...)")
ap.add_argument("--sky", choices=("plane", "off"), default="off",
                help="after scale and offset, also match the sky along each join with a tilted plane (off by default: on the "
                     "IC 1805 full stacks the per-channel planes tinted whole panels yellow and purple)")
a = ap.parse_args()
t0 = time.time()
say = lambda s: print(f"{time.time() - t0:6.1f}s {s}", flush=True)

# one panel in memory at a time, and only its own area (each reprojected panel is the size of the
# whole mosaic, mostly empty): all of them at once needed ~5 GB for 2x2 and would need ~40 GB for 4x4. The panels
# stay on disk (memory-mapped); a first pass finds where each one has data from every 8th row and column.
mm = [read(p) for p in a.panels]
C, H, W = mm[0].shape
say(f"{len(mm)} panels, {W} x {H}")
small, box = [], []
for m in mm:
    v = (np.asarray(m[:, ::8, ::8]) > 0).all(axis=0)
    ys, xs = np.nonzero(v)
    if not len(ys):
        raise SystemExit("a panel has no data")
    small.append(v)
    box.append((max(0, ys.min() * 8 - 8), min(H, ys.max() * 8 + 16), max(0, xs.min() * 8 - 8), min(W, xs.max() * 8 + 16)))
say("panel areas found")


def load(i):
    """Panel i inside its box: (the image, where it has data, its feather weight)."""
    y0, y1, x0, x1 = box[i]
    img = np.array(mm[i][:, y0:y1, x0:x1], dtype=np.float32)
    v = (img > 0).all(axis=0)
    # feather weight: distance from the panel edge, worked out at 1/8 scale, ramped over --feather px
    sm = v[::8, ::8]
    d = ndimage.distance_transform_edt(np.pad(sm, 1))[1:-1, 1:-1] * 8.0
    w = np.clip(d / a.feather, 0, 1) ** 2
    w = ndimage.zoom(w, (v.shape[0] / w.shape[0], v.shape[1] / w.shape[1]), order=1)[:v.shape[0], :v.shape[1]]
    return img, v, (w * v).astype(np.float32)


def fit(x, y):
    """y = s*x + o the way PhotometricMosaic does it (a straight-line fit over a narrow, mostly empty
    overlap collapsed to s ~ 0): the scale from STARS (the ratio of their brightness above the sky, in both panels),
    the offset from the SKY (its median in both)."""
    bx, by = np.median(x), np.median(y)
    mx = 1.4826 * np.median(np.abs(x - bx)); my = 1.4826 * np.median(np.abs(y - by))
    star = (x - bx > 25 * mx) & (y - by > 25 * my) & (x < 0.9) & (y < 0.9)   # bright, unsaturated, in both
    if star.sum() >= 100:
        s = float(np.median((y[star] - by) / (x[star] - bx)))
    else:
        s = 1.0
    return s, float(by - s * bx), int(star.sum())


BLOCK = 64   # px: sky differences are measured as medians of blocks this size (which leaves out the stars)
AP, RING = 8, (10, 14)   # px: a star's light within AP, its local sky from the ring


def fit_light(x, y, ov):
    """y = s*x + o with the scale from the TOTAL light of the stars in both panels. The pixel fit above
    compares star pixels, which follow the PEAKS: a panel shot in worse seeing has lower peaks for the same light, and
    the IC 1805 test mosaic's lower row was scaled up 22-60 % (more in blue) where its light was 4-14 % less, which
    made the seam between the rows. Light within AP px less the local sky does not change with seeing. Falls back to
    the pixel fit with fewer than 20 stars. The offset as before: from the sky medians."""
    bx, by = np.median(x[ov]), np.median(y[ov])
    my = 1.4826 * np.median(np.abs(y[ov] - by))
    inner = ndimage.binary_erosion(ov, iterations=RING[1] + 1)
    pk = inner & (y == ndimage.maximum_filter(y, 7)) & (y - by > 30 * my) & (y < 0.9) & (x < 0.9)
    py, px = np.nonzero(pk)
    if len(py) > 3000:   # the brightest 3000 are plenty
        k = np.argsort(y[py, px])[-3000:]; py, px = py[k], px[k]
    g = np.mgrid[-RING[1]:RING[1] + 1, -RING[1]:RING[1] + 1]; r = np.hypot(g[0], g[1])
    ap, ring = r <= AP, (r >= RING[0]) & (r <= RING[1])
    ratios = []
    for yy, xx in zip(py, px):
        cx = x[yy - RING[1]:yy + RING[1] + 1, xx - RING[1]:xx + RING[1] + 1]
        cy = y[yy - RING[1]:yy + RING[1] + 1, xx - RING[1]:xx + RING[1] + 1]
        if cx[ap].max() >= 0.9 or cy[ap].max() >= 0.9:   # saturated in either: its light is not all there
            continue
        fx = (cx[ap] - np.median(cx[ring])).sum(); fy = (cy[ap] - np.median(cy[ring])).sum()
        if fx > 0 and fy > 0:
            ratios.append(fy / fx)
    if len(ratios) < 20:
        s, _, n = fit(x[ov], y[ov])
    else:
        s, n = float(np.median(ratios)), len(ratios)
    return s, sky_offset(x, y, ov, s), n


def sky_offset(x, y, ov, s):
    """o for y = s*x + o: the median over 64 px blocks of the overlap of each block's median of y - s*x.
    One median over the whole overlap counted nebula that only one panel shows (another filter, moonlight) and lifted
    the other panel's whole sky; patches that differ move only some blocks, so the median of the blocks ignores them."""
    H, W = x.shape
    gh, gw = -(-H // BLOCK), -(-W // BLOCK)
    d = np.pad(np.where(ov, y - s * x, np.nan), ((0, gh * BLOCK - H), (0, gw * BLOCK - W)), constant_values=np.nan)
    d = d.reshape(gh, BLOCK, gw, BLOCK).transpose(0, 2, 1, 3).reshape(gh, gw, BLOCK * BLOCK)
    good = np.isfinite(d).sum(axis=2) >= BLOCK * BLOCK // 2
    if good.sum() < 6:
        return float(np.median(y[ov]) - s * np.median(x[ov]))
    return float(np.median(np.nanmedian(d[good], axis=1)))


def sky_surface(x, y, ov, v):
    """A tilted plane to add to panel x so that its sky follows y along the overlap. Panels from
    different nights, each with its own gradient model, can differ by a slope along the join that one offset leaves as
    a seam. The leftover difference y - x is measured as block medians over the overlap and a plane a + b*row + c*col
    fitted to them, rejecting blocks more than 3 sigma off (nebula that differs between the panels: different filters
    or moonlight). A plane, not a block-by-block surface: carried away from the join block by block, nebula
    differences ran down the IC 1805 test's Heart panel as dark bands. The plane is held within the range it takes on
    the overlap, so it never grows away from the join. Also returns the spread of the block differences along the join
    before and after (10th-90th percentile) in units of the panel's pixel sky noise: ~0.1 or more shows as a seam."""
    H, W = x.shape
    gh, gw = -(-H // BLOCK), -(-W // BLOCK)
    d = np.pad(np.where(ov, y - x, np.nan), ((0, gh * BLOCK - H), (0, gw * BLOCK - W)), constant_values=np.nan)
    d = d.reshape(gh, BLOCK, gw, BLOCK).transpose(0, 2, 1, 3).reshape(gh, gw, BLOCK * BLOCK)
    good = np.isfinite(d).sum(axis=2) >= BLOCK * BLOCK // 2   # a block counts when half of it is overlap
    if good.sum() < 6:
        return np.zeros_like(x), 0.0, 0.0
    med = np.nanmedian(d[good], axis=1)
    by, bx = np.nonzero(good)
    by = (by + 0.5) * BLOCK; bx = (bx + 0.5) * BLOCK
    A = np.stack([np.ones_like(by), by / H, bx / W], axis=1)
    keep = np.ones(len(med), bool)
    for _ in range(5):   # robust: refit without the blocks far off the plane
        coef = np.linalg.lstsq(A[keep], med[keep], rcond=None)[0]
        res = med - A @ coef
        s_ = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) or 1e-12
        new_keep = np.abs(res) < 3 * s_
        if new_keep.sum() < 6 or (new_keep == keep).all():
            break
        keep = new_keep
    on = A @ coef
    lo, hi = float(on.min()), float(on.max())
    rows = (np.arange(H, dtype=np.float32) + 0.5) / H; cols = (np.arange(W, dtype=np.float32) + 0.5) / W
    surf = np.clip(np.float32(coef[0]) + np.float32(coef[1]) * rows[:, None] + np.float32(coef[2]) * cols[None, :], lo, hi)
    sky = x[ov]
    sig = 1.4826 * float(np.median(np.abs(sky - np.median(sky)))) or 1e-9
    spread = lambda z: float(np.percentile(z, 90) - np.percentile(z, 10)) / sig
    return (surf * v).astype(np.float32), spread(med[keep]), spread(med[keep] - on[keep])


# matching: the panel with most coverage first, then each panel with the most overlap with those placed
acc = np.zeros((C, H, W), np.float32); wsum = np.zeros((H, W), np.float32); placed = np.zeros((H, W), bool)
placed_small = np.zeros_like(small[0])
order = []
while len(order) < len(mm):
    rest = [i for i in range(len(mm)) if i not in order]
    i = (max(rest, key=lambda k: small[k].sum()) if not order
         else max(rest, key=lambda k: (small[k] & placed_small).sum()))
    y0, y1, x0, x1 = box[i]
    img, v, w = load(i)
    if order:
        ov = v & placed[y0:y1, x0:x1]
        ov = ndimage.binary_erosion(ov, iterations=20)   # away from the reprojected edges
        ref = acc[:, y0:y1, x0:x1] / np.maximum(wsum[y0:y1, x0:x1], 1e-9)
        fits = []
        for c in range(C):
            s, o, n = fit_light(img[c], ref[c], ov)
            img[c] = np.where(v, img[c] * s + o, 0)
            # the seam between panel rows. Panels shot on different nights, each with its own gradient
            # model, differ by a SLOPE across the join, which one offset cannot take out. Match the sky along the
            # whole join: the smoothed leftover difference, carried from the join into the rest of the panel.
            if a.sky == "plane":
                surf, before, after = sky_surface(img[c], ref[c], ov, v)
                img[c] += surf
                fits.append((round(s, 4), f"{o:+.2e}", f"{n} stars", f"join {before:.2f}->{after:.2f} x sky noise"))
            else:
                fits.append((round(s, 4), f"{o:+.2e}", f"{n} stars"))
        del ref
        say(f"{Path(a.panels[i]).name}: matched over {ov.sum() / 1e6:.1f} Mpx, per channel (scale, offset) {fits}")
    acc[:, y0:y1, x0:x1] += img * w; wsum[y0:y1, x0:x1] += w; placed[y0:y1, x0:x1] |= v
    placed_small |= small[i]
    order.append(i)
    del img, v, w
# one band, feathered: the panels line up to 0-2 px; a two-band blend (stars from one panel) was tried
# and left dark rings round bright stars where the star and its halo came from different panels, so it was dropped.
# Softer stars in the overlaps come from the panel edges themselves: shoot with more overlap (20-25 %) and flats.
covered = wsum > 0
acc /= np.maximum(wsum, 1e-9)[None]   # in place: no second canvas
mosaic = acc
del wsum, placed

# crop to the fully covered rectangle: grow a box from the centre while every edge row/column is covered
cy, cx = H // 2, W // 2
y0, y1, x0, x1 = cy, cy + 1, cx, cx + 1
grew = True
while grew:
    grew = False
    if y0 > 0 and covered[y0 - 1, x0:x1].all(): y0 -= 1; grew = True
    if y1 < H and covered[y1, x0:x1].all(): y1 += 1; grew = True
    if x0 > 0 and covered[y0:y1, x0 - 1].all(): x0 -= 1; grew = True
    if x1 < W and covered[y0:y1, x1].all(): x1 += 1; grew = True
mosaic = np.ascontiguousarray(mosaic[:, y0:y1, x0:x1], dtype=np.float32)
say(f"cropped to {x1 - x0} x {y1 - y0} (fully covered)")

# a plain XISF: XML header, then the planar float32 image as one attachment
c, h, w = mosaic.shape
# the observation date and the optics (without DATE-OBS the plate solve against the local Gaia failed:
# "missing observation time metadata")
def fkw(k, v):
    v = v if v.replace(".", "", 1).replace("-", "", 1).isdigit() else "'" + v + "'"
    return f'<FITSKeyword name="{k}" value="{v}" comment=""/>'
kw = "".join(fkw(*x.split("=", 1)) for x in a.keyword)
def header(pos):
    return (f'<?xml version="1.0" encoding="UTF-8"?><xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
            f'<Image geometry="{w}:{h}:{c}" sampleFormat="Float32" bounds="0:1" colorSpace="RGB" '
            f'location="attachment:{pos}:{mosaic.nbytes}">{kw}</Image></xisf>').encode()
pos = 4096
while True:
    hd = header(pos)
    if 16 + len(hd) <= pos: break
    pos += 4096
with open(a.out, "wb") as f:
    f.write(b"XISF0100" + struct.pack("<II", len(hd), 0) + hd)
    f.write(b"\0" * (pos - 16 - len(hd)))
    f.write(np.clip(mosaic, 0, 1).tobytes())
say(f"saved {a.out} ({mosaic.nbytes / 1e9:.2f} GB)")
