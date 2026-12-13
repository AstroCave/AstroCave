"""A finished picture measured, and compared with its previous version (the quality lab's yardsticks).

  core_white_pct   share of the brightest object area above 90 % (a core washed out to white)
  star_area_px     median area of the stars (smaller = finer stars)
  star_colour      median colour of the stars (0 = grey; higher = more colour)
  sky_blotch       spread of the sky's tile levels (lower = smoother sky)
  sky_grain        pixel noise in the sky (lower = smoother)
  sky_cast         how far the sky is from grey (a green/magenta cast)
  detail           fine structure where the object is (higher = more)

Only measures; it never changes a picture. Needs numpy + scipy and a reader for 16-bit TIFFs (tifffile); without
them the report says the check could not run instead of guessing.
"""
from __future__ import annotations


def load(path):
    import numpy as np  # noqa: PLC0415
    import tifffile  # noqa: PLC0415
    a = tifffile.imread(str(path)).astype(np.float32)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return a[..., :3] / (65535.0 if a.max() > 1.5 else 1.0)


def measure(path) -> dict:
    import numpy as np  # noqa: PLC0415
    from scipy import ndimage as nd  # noqa: PLC0415
    a = load(path)
    L = a.mean(-1)
    h, w = L.shape
    s = max(8, min(h, w) // 32)
    ny, nx = h // s, w // s
    t = L[:ny * s, :nx * s].reshape(ny, s, nx, s)
    med = np.median(t, axis=(1, 3))
    sky = med <= np.percentile(med, 60)
    bg = float(np.median(med[sky]))
    hp = L - nd.uniform_filter(L, 5)
    tt = hp[:ny * s, :nx * s].reshape(ny, s, nx, s)
    grain = float(np.median([1.4826 * np.median(np.abs(tt[y, :, x, :])) for y, x in zip(*np.nonzero(sky))][::4]))
    top = med >= np.percentile(med, 97)
    white = float(np.mean(t[top.nonzero()[0], :, top.nonzero()[1], :] > 0.90))
    lab, _ = nd.label(L > bg + max(0.25, 8 * grain))
    areas = np.bincount(lab.ravel())[1:]
    keep = np.nonzero((areas >= 3) & (areas < 400))[0] + 1
    star_area = float(np.median(areas[keep - 1])) if keep.size else 0.0
    colour = 0.0
    if keep.size:
        idx = nd.maximum_position(L, lab, keep[: min(keep.size, 4000)])
        c = np.array([a[y, x] for y, x in idx])
        colour = float(np.median((c.max(1) - c.min(1)) / np.maximum(c.max(1), 1e-3)))
    sk = a[:ny * s, :nx * s].reshape(ny, s, nx, s, 3)[sky.nonzero()[0], :, sky.nonzero()[1], :].reshape(-1, 3)
    cm = np.median(sk, 0)
    obj = med >= np.percentile(med, 92)
    detail = float(np.median([np.std(tt[y, :, x, :]) for y, x in zip(*np.nonzero(obj))]))
    return {"core_white_pct": round(100 * white, 2), "star_area_px": round(star_area, 1), "stars": int(keep.size),
            "star_colour": round(colour, 3), "sky_level": round(bg, 4),
            "sky_blotch": round(float(np.percentile(med[sky], 95) - np.percentile(med[sky], 5)), 4),
            "sky_grain": round(grain, 4), "sky_cast": round(float(cm.max() - cm.min()), 4), "detail": round(detail, 4)}


# what "better" means for each number, and how big a change counts
BETTER = {"core_white_pct": ("lower", 0.3), "star_area_px": ("lower", 0.5), "star_colour": ("higher", 0.005),
          "sky_blotch": ("lower", 0.002), "sky_grain": ("lower", 0.0005), "sky_cast": ("lower", 0.003),
          "detail": ("higher", 0.0005)}
WORDS = {"core_white_pct": "core blown to white (%)", "star_area_px": "star size (px)", "star_colour": "star colour",
         "sky_blotch": "sky evenness (blotch)", "sky_grain": "sky grain", "sky_cast": "sky colour cast",
         "detail": "detail in the object"}


def compare(new_path, old_path) -> dict:
    """{new, old, changes: [{what, old, new, verdict: better|worse|same}], summary}"""
    try:
        new, old = measure(new_path), measure(old_path)
    except ImportError as exc:
        return {"error": f"the picture check needs numpy, scipy and tifffile on this computer ({exc})"}
    except (OSError, ValueError) as exc:
        return {"error": f"could not read the pictures: {exc}"}
    changes, better, worse = [], 0, 0
    for k, (way, step) in BETTER.items():
        d = new[k] - old[k]
        verdict = "same" if abs(d) < step else ("better" if (d < 0) == (way == "lower") else "worse")
        better += verdict == "better"
        worse += verdict == "worse"
        changes.append({"what": WORDS[k], "old": old[k], "new": new[k], "verdict": verdict})
    return {"new": new, "old": old, "changes": changes,
            "summary": f"{better} better, {worse} worse, {len(changes) - better - worse} the same"}
