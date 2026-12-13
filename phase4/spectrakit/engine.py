"""spectrakit's engine: Star Analyser 200 spectra from frames (moved out of AstroCave's
acave_api/spectro.py so other programs can use it too).

Ported from an earlier SA200 spectrum workbench (GPL-3.0 like AstroCave: its engine.py and
calibration.py), on a small FITS reader of its own (fitsio.py), with one addition: the spectrum's direction and slope are found from
the frame (``find_trace``), where the workbench asked for them, so a plan can run without anyone typing them in.

A transmission grating in the filter wheel puts each star's undispersed image (the zero order) and, beside it, its
first-order spectrum on the sensor. For one star:

1. ``zero_orders``  compact bright sources; the observer (or a plan's centred target) picks the star;
2. ``find_trace``   which side of the zero order the spectrum lies and at what slope;
3. ``extract``      the trace refitted along its ridge, then summed across it column by column, less the sky on
                    either side; clipped pixels are counted, never used;
4. ``stack``        every frame's profile per second, the median of all, and of the odd and even frames apart
                    (their correlation is the repeatability check);
5. ``fit_calibration`` / ``apply_calibration``  pixel distance from the zero order to wavelength, from lines the
                    observer assigns (at least three), with held-out checks and leave-one-out errors.

What it does not do, as in the workbench: no automatic line identification, no element or molecule is ever marked
confirmed, no dark/flat/response correction unless a response curve is supplied, no temperatures, velocities or
abundances. Results carry their limitations with them.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from . import fitsio as fits

MAX_PIXELS = 40_000_000
LIMITATIONS = [
    "Source selection is user-confirmed, not independently catalog matched.",
    "Trace overlap may contaminate the aperture.",
    "No dark, flat, atmospheric or instrument-response correction.",
    "Repeatability does not establish chemical identity.",
    "No abundance, temperature, or radial velocity is fitted.",
]


# ------------------------------------------------------------------------------------------------ frames
def ceiling_of(h: dict, data: np.ndarray) -> float | None:
    """The value a clipped pixel reads. The ASI585 writes 12-bit data into 16 bits (65520 at most); other 16-bit
    integer frames clip at 65535, 8-bit at 255; floating-point frames have no known ceiling."""
    if data.dtype == np.uint16:
        return 65520.0 if "585" in str(h.get("INSTRUME", "")) else 65535.0
    if data.dtype == np.uint8:
        return 255.0
    return None


def read(path: str | Path) -> tuple[np.ndarray, dict, float | None]:
    """(the image as float32, its header, its clipping ceiling)."""
    h, data = fits.read_image(Path(path))
    if data.size > MAX_PIXELS:
        raise ValueError(f"{Path(path).name}: {data.size} pixels is more than this reads")
    ceiling = ceiling_of(h, data)
    a = data.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError(f"{Path(path).name}: the image has non-finite pixels")
    return a, h, ceiling


def intensity(a: np.ndarray, h: dict) -> tuple[np.ndarray, int]:
    """A colour frame's 2x2 cells averaged (one value per Bayer cell), less the median: (image, 2 or 1)."""
    if h.get("BAYERPAT"):
        ny, nx = a.shape
        v = a[:ny // 2 * 2, :nx // 2 * 2].reshape(ny // 2, 2, nx // 2, 2).mean((1, 3))
        return v - np.median(v), 2
    return a - np.median(a), 1


def is_light(path: str | Path, h: dict | None = None) -> bool:
    """A light frame (not a Preview): previews have other exposures and must not join a stack."""
    name = Path(path).name.lower()
    if name.startswith("preview"):
        return False
    t = str((h or {}).get("IMAGETYP", "")).strip().lower()
    return t == "light" or name.startswith("light")


GROUP_KEYS = ("OBJECT", "FILTER", "INSTRUME", "EXPTIME", "GAIN", "XBINNING", "YBINNING", "FOCUSPOS", "BAYERPAT",
              "NAXIS1", "NAXIS2", "FOCALLEN", "SET-TEMP")


def groups(files: list) -> list[dict]:
    """Light frames grouped by the settings they were shot with (as the workbench's inventory does): a stack never
    mixes exposures, gains, focus or targets. Largest group first; {"settings", "files"}; previews are left out."""
    out: dict[str, dict] = {}
    for p in files:
        try:
            h = fits.header(Path(p))
        except (OSError, ValueError):
            continue
        if not is_light(p, h):
            continue
        cfg = {k: h.get(k, "") for k in GROUP_KEYS}
        key = json.dumps(cfg, sort_keys=True, default=str)
        out.setdefault(key, {"settings": cfg, "files": []})["files"].append(str(p))
    return sorted(out.values(), key=lambda g: len(g["files"]), reverse=True)


# ------------------------------------------------------------------------------------------------ finding
def zero_orders(v: np.ndarray, count: int = 8) -> list[dict]:
    """Compact bright sources (9x9 box sums), brightest first: candidates, not identities."""
    if min(v.shape) < 20:
        return []
    ii = np.pad(np.cumsum(np.cumsum(v, 0), 1), ((1, 0), (1, 0)))
    score = ii[9:, 9:] - ii[:-9, 9:] - ii[9:, :-9] + ii[:-9, :-9]
    noise = max(float(np.median(np.abs(v - np.median(v))) * 1.4826), 1.0)
    out = []
    for _ in range(count):
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        peak = float(score[y, x])
        if peak < noise * 81 * 8:
            break
        out.append({"x": int(x) + 4, "y": int(y) + 4, "score": peak})
        score[max(0, y - 35):y + 35, max(0, x - 35):x + 35] = -np.inf
    return out


def _local_peak(v: np.ndarray, sx: float, sy: float, rad: int) -> tuple[int, int]:
    ix, iy = int(round(sx)), int(round(sy))
    y0, y1 = max(4, iy - rad), min(v.shape[0] - 4, iy + rad + 1)
    x0, x1 = max(4, ix - rad), min(v.shape[1] - 4, ix + rad + 1)
    if y0 >= y1 or x0 >= x1:
        raise ValueError("the chosen star is outside the frame")
    cut = v[y0:y1, x0:x1]
    j, i = np.unravel_index(int(np.argmax(cut)), cut.shape)
    return x0 + int(i), y0 + int(j)


def find_trace(a: np.ndarray, h: dict, seed, window=(350, 1100), slopes=np.arange(-0.30, 0.3001, 0.0025),
               near: int = 60) -> dict:
    """Which side of the zero order the spectrum lies and its slope (rows per column), from the frame itself:
    the line, out to either side over ``window`` (sensor pixels), along which the most light lies.
    {"direction": -1|1, "slope", "contrast": how far above the other candidates' median the best one is}."""
    v, f = intensity(a, h)
    sx, sy = _local_peak(v, seed[0] / f, seed[1] / f, int(near / f))
    dist = np.arange(int(window[0] / f), int(window[1] / f) + 1)
    best, scores = None, []
    for direction in (-1, 1):
        x = sx + direction * dist
        keep = (x >= 0) & (x < v.shape[1])
        if keep.sum() < 30:
            continue
        xs, ds = x[keep], dist[keep]
        for s in slopes:
            y = np.round(sy + s * ds).astype(int)
            ok = (y >= 1) & (y < v.shape[0] - 1)
            if ok.sum() < 30:
                continue
            # three rows: a trace a pixel off the line still counts
            val = float((v[y[ok] - 1, xs[ok]] + v[y[ok], xs[ok]] + v[y[ok] + 1, xs[ok]]).mean())
            scores.append(val)
            if best is None or val > best[0]:
                best = (val, direction, float(s))
    if best is None:
        raise ValueError("no room beside the star for a spectrum")
    spread = float(np.median(np.abs(np.array(scores) - np.median(scores)))) or 1.0
    return {"direction": best[1], "slope": round(best[2], 4),
            "contrast": round((best[0] - float(np.median(scores))) / spread, 1)}


REACH_FRACTION = 0.02   # the spectrum's ends: where its smoothed light falls below this share of its peak
SEED_SHARE = 0.5       # stars at least this bright, as a share of the brightest, may be the target
REACH_MARGIN = 0.07     # widened by this share of its length on each side (794-2110 px measured -> 700-2200 chosen)


def auto_settings(a: np.ndarray, h: dict) -> dict:
    """Everything a stack needs, from one frame and nothing typed in: the zero order (the brightest compact source:
    with a grating the star is put near an edge so its spectrum crosses the frame, and the spectrum's bright
    stretches are sources too), the trace's side and slope, and the range of distances its light reaches.
    {"seed": [x, y], "direction", "slope", "min_distance", "max_distance", "reach": [first, last], "contrast"}."""
    v, f = intensity(a, h)
    zs = zero_orders(v)
    if not zs:
        raise ValueError("no star bright enough for a spectrum in this frame")
    # M 45: the brightest star's spectrum ran off the frame edge 800 px out; another
    # star was nearly as bright with 2900 px of room. Of the stars at least half as bright as the brightest,
    # the one whose spectrum has the most room on its side is taken.
    best = None
    for z in zs:
        if z["score"] < SEED_SHARE * zs[0]["score"]:
            continue
        s = [z["x"] * f, z["y"] * f]
        try:
            t = find_trace(a, h, s, window=(100, max(s[0], a.shape[1] - s[0]) - 40))
        except ValueError:
            continue
        r = (s[0] if t["direction"] < 0 else a.shape[1] - s[0]) - 40
        if best is None or r > best[0]:
            best = (r, s, t)
    if best is None:
        raise ValueError("no bright star with room beside it for a spectrum")
    room, seed, t = best
    prof, _ = extract(a, h, None, seed, slope=t["slope"], direction=t["direction"], window=(60, room))
    d, fl = prof[:, 0], np.convolve(prof[:, 1], np.ones(15) / 15, "same")
    on = np.where(fl > REACH_FRACTION * fl.max())[0]
    if len(on) < 20:
        raise ValueError("the spectrum is too faint to measure its reach")
    first, last = float(d[on.min()]), float(d[on.max()])
    pad = REACH_MARGIN * (last - first)
    lo = max(float(d[0]), first - pad)
    hi = min(float(d[-1]), last + pad)
    return {"seed": seed, "direction": t["direction"], "slope": t["slope"], "contrast": t["contrast"],
            "min_distance": int(lo // 2 * 2), "max_distance": int(hi // 2 * 2), "reach": [first, last]}


# ------------------------------------------------------------------------------------------------ one frame
def extract(a: np.ndarray, h: dict, ceiling: float | None, seed, slope: float = -0.08, direction: int = -1,
            near: int = 60, window=(350, 1100)) -> tuple[np.ndarray, dict]:
    """One frame's spectrum: (rows of [distance from the zero order in sensor pixels, flux], checks)."""
    v, f = intensity(a, h)
    # the chosen star is followed locally, so a brighter neighbour cannot take its place
    sx, sy = _local_peak(v, float(seed[0]) / f, float(seed[1]) / f, int(near / f))
    dist = np.arange(int(window[0] / f), int(window[1] / f) + 1)
    x = sx + direction * dist
    guess = sy + slope * dist
    valid = (x >= 2) & (x < v.shape[1] - 2) & (guess >= 40) & (guess < v.shape[0] - 40)
    dist, x, guess = dist[valid], x[valid], guess[valid]
    if len(x) < 30:
        raise ValueError("not enough room for the chosen spectrum range")
    ridge = np.array([int(y) - 14 + int(np.argmax(v[int(y) - 14:int(y) + 15, c])) for c, y in zip(x, guess)])
    coef = np.polyfit(dist, ridge, 1)
    res = ridge - np.polyval(coef, dist)
    good = np.abs(res - np.median(res)) < max(3, 3 * np.median(np.abs(res - np.median(res))))
    if good.sum() < 20:
        raise ValueError("unable to fit a stable trace")
    coef = np.polyfit(dist[good], ridge[good], 1)
    ys = np.polyval(coef, dist)
    flux, widths, peak, clipped = [], [], -np.inf, 0
    for c, y in zip(x, ys):
        j = int(round(y))
        if j < 34 or j + 34 >= v.shape[0]:
            raise ValueError("the trace crosses the image edge")
        bg = np.median(np.r_[v[j - 32:j - 22, c], v[j + 23:j + 33, c]])
        col = v[j - 12:j + 13, c] - bg
        flux.append(float(col.sum()))
        raw = a[(j - 12) * f:(j + 13) * f, c * f:(c + 1) * f]
        peak = max(peak, float(raw.max()))
        if ceiling is not None:
            clipped += int(np.sum(raw >= ceiling))
        ids = np.where(col >= max(col.max() / 2, 1))[0]
        if len(ids):
            widths.append(float((ids[-1] - ids[0] + 1) * f))
    return np.c_[dist * f, flux], {
        "zero_order": [int(sx * f), int(sy * f)], "spectral_peak": peak, "clipped_pixels": clipped,
        "ceiling": ceiling, "trace_slope": float(coef[0]),
        "ridge_scatter_pixels": float(np.std((ridge - np.polyval(coef, dist))[good]) * f),
        "cross_trace_width_pixels": float(np.median(widths)) if widths else None, "bayer_factor": f}


# ------------------------------------------------------------------------------------------------ many frames
def stack(files: list, seed, options: dict, progress=lambda s: None) -> tuple[dict, dict]:
    """Every light frame's profile per second over [min_distance, max_distance] (sensor px, every 2nd), their
    median, and the medians of the odd and even frames apart: (result, chart). Clipped frames are left out."""
    common = np.arange(int(options["min_distance"]), int(options["max_distance"]) + 1, 2, dtype=float)
    profiles, checks, rejected, tracked = [], [], [], seed
    lights = [p for p in files if is_light(p)]
    for p in files:
        if p not in lights:
            rejected.append({"file": Path(p).name, "reason": "not a light frame (a preview)"})
    for i, path in enumerate(lights):
        progress(f"frame {i + 1} of {len(lights)}")
        try:
            a, h, ceiling = read(path)
            prof, check = extract(a, h, ceiling, tracked, slope=float(options.get("slope", -0.08)),
                                  direction=int(options.get("direction", -1)),
                                  window=(options["min_distance"], options["max_distance"]))
            tracked = check["zero_order"]
            check["file"] = Path(path).name
            checks.append(check)
            if check["clipped_pixels"]:
                rejected.append({"file": Path(path).name, "reason": "clipped spectrum"})
                continue
            if prof[0, 0] > common[0] or prof[-1, 0] < common[-1]:
                raise ValueError("the frame does not cover the whole range asked for")
            exposure = float(h.get("EXPTIME", h.get("EXPOSURE", 0)) or 0)
            if exposure <= 0:
                raise ValueError("no exposure time in the header")
            profiles.append(np.interp(common, prof[:, 0], prof[:, 1]) / exposure)
        except (ValueError, OSError, KeyError) as e:
            rejected.append({"file": Path(path).name, "reason": str(e)})
    if not profiles:
        raise ValueError("no usable frames: check the star, the trace direction and range, and clipping")
    arr = np.array(profiles)
    full, odd = np.median(arr, 0), np.median(arr[::2], 0)
    even = np.median(arr[1::2], 0) if len(arr) > 1 else None
    scale = options.get("scale")
    axis = common * float(scale) + float(options.get("offset_nm", 0)) if scale else common
    rep = (float(np.corrcoef(odd, even)[0, 1])
           if even is not None and np.std(odd) > 0 and np.std(even) > 0 else None)
    result = {"used_frames": len(arr), "input_frames": len(files), "rejected": rejected, "checks": checks,
              "settings": dict(options),
              "axis": "approximate wavelength (nm)" if scale else "distance from zero order (pixels)",
              "response_corrected": False, "chemical_identifications": [],
              "calibration_status": "provisional transferred scale" if scale else "uncalibrated",
              "repeatability_correlation": rep, "limitations": list(LIMITATIONS)}
    chart = {"axis": axis.tolist(), "full": full.tolist(), "odd": odd.tolist(),
             "even": even.tolist() if even is not None else None, "label": result["axis"]}
    return result, chart


def save(out: Path, result: dict, chart: dict) -> None:
    """spectrum.csv, evidence.json, chart.json and findings.txt in ``out`` (as the workbench writes them)."""
    out.mkdir(parents=True, exist_ok=True)
    even = chart["even"] if chart["even"] is not None else [float("nan")] * len(chart["axis"])
    np.savetxt(out / "spectrum.csv", np.c_[chart["axis"], chart["full"], chart["odd"], even], delimiter=",",
               header="axis,signal_per_second,odd_frames,even_frames", comments="")
    (out / "evidence.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "chart.json").write_text(json.dumps(chart, allow_nan=False))
    (out / "findings.txt").write_text(
        f"Used {result['used_frames']} of {result['input_frames']} frames. Calibration: "
        f"{result['calibration_status']}. No element or molecule is automatically confirmed.\n\n"
        + "\n".join(result["limitations"]) + "\n")


# ------------------------------------------------------------------------------------------------ wavelengths
def fit_calibration(rows: list[dict], model: str = "origin") -> dict:
    """Pixel distance -> wavelength from observer-assigned lines ({distance, wavelength, name, role: fit | check |
    exclude}): ``origin`` (lambda = a d) or ``affine`` (lambda = a d + b). Check lines are held out of the fit."""
    if model not in ("origin", "affine"):
        raise ValueError("unknown wavelength model")
    if not isinstance(rows, list) or len(rows) > 100:
        raise ValueError("give at most 100 line assignments")
    clean = []
    for i, r in enumerate(rows):
        try:
            d, w = float(r["distance"]), float(r["wavelength"])
        except (ValueError, TypeError, KeyError):
            raise ValueError(f"line {i + 1}: give both a measured pixel distance and a laboratory wavelength") from None
        role = r.get("role", "fit")
        if role not in ("fit", "check", "exclude"):
            raise ValueError("a line's role is fit, check or exclude")
        if not np.isfinite([d, w]).all() or d <= 0 or w <= 0:
            raise ValueError("distances and wavelengths must be finite and positive")
        clean.append({"id": str(r.get("id", i))[:80], "name": str(r.get("name", "Manual line"))[:100], "distance": d,
                      "wavelength": w, "role": role,
                      "reference_source": str(r.get("reference_source",
                                                    "Observer-assigned; no external source supplied"))[:500],
                      "identity_verified": False})
    train = [r for r in clean if r["role"] == "fit"]
    n, params = len(train), 1 if model == "origin" else 2
    if n < 3:
        raise ValueError("at least three fit lines are needed (check lines are not used in the fit)")
    x = np.array([r["distance"] for r in train])
    y = np.array([r["wavelength"] for r in train])
    if len(np.unique(x)) != n or len(np.unique(y)) != n:
        raise ValueError("fit lines need distinct distances and wavelengths")
    if np.any(np.diff(y[np.argsort(x)]) <= 0):
        raise ValueError("wavelengths must increase with distance from the zero order")
    X = np.c_[x / 1000, np.ones(n)] if model == "affine" else (x / 1000)[:, None]
    if np.linalg.matrix_rank(X) < params:
        raise ValueError("degenerate line assignments")
    coeff = np.linalg.lstsq(X, y, rcond=None)[0]
    scale = float(coeff[0] / 1000)
    offset = float(coeff[1]) if model == "affine" else 0.0
    if scale <= 0:
        raise ValueError("the fitted dispersion is not positive")
    for r in clean:
        r.update(predicted_nm=scale * r["distance"] + offset, residual_nm=scale * r["distance"] + offset - r["wavelength"])
    residual = np.array([r["residual_nm"] for r in train])
    checks = [r for r in clean if r["role"] == "check"]
    loo = []
    for i, r in enumerate(train):
        keep = np.arange(n) != i
        if np.linalg.matrix_rank(X[keep]) < params:
            continue
        c = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        loo.append({"id": r["id"], "predicted_minus_reference_nm": float(X[i] @ c - y[i])})
    warnings = ["Manual line identities are not independently verified.",
                "Fit residuals and leave-one-out errors are not absolute wavelength accuracy.",
                "Reference-to-target transfer may depend on detector position, focus and optical geometry."]
    if any("region" in r["name"].lower() for r in train):
        warnings.append("A blended-region assignment is included: its listed centre is not an exact line centroid.")
    if not checks:
        warnings.append("No held-out line check supplied.")
    if model == "affine":
        warnings.append("Free intercept: zero distance need not map to zero wavelength.")
    if np.ptp(x) < 100:
        warnings.append("Fit lines span fewer than 100 sensor pixels; extrapolation may be unstable.")
    return {"schema_version": 1, "model": model, "scale_nm_per_pixel": scale, "offset_nm": offset, "lines": clean,
            "fit_count": n, "check_count": len(checks), "rms_nm": float(np.sqrt(np.mean(residual ** 2))),
            "max_fit_error_nm": float(np.max(np.abs(residual))),
            "max_check_error_nm": max((abs(r["residual_nm"]) for r in checks), default=None),
            "leave_one_out": loo, "fit_interval_pixels": [float(x.min()), float(x.max())],
            "condition_number_scaled": float(np.linalg.cond(X)), "degrees_of_freedom": n - params,
            "weighting": "unweighted; no per-line centroid uncertainties supplied",
            "status": "provisional manual calibration", "warnings": warnings}


def _distances(result: dict, chart: dict) -> np.ndarray:
    old = result["settings"].get("scale")
    x = np.asarray(chart["axis"], float)
    return (x - float(result["settings"].get("offset_nm", 0))) / float(old) if old else x


def digest(chart: dict) -> str:
    return hashlib.sha256(json.dumps(chart, sort_keys=True, allow_nan=False).encode()).hexdigest()


def apply_calibration(source: dict, record: dict, response: dict | None = None) -> tuple[dict, dict]:
    """A new (result, chart) on a wavelength axis from ``record`` (fit_calibration's); ``source`` ({id, result,
    chart}) is left as it was. ``response`` ({points: [[nm, sensitivity]...], source}) optionally divides out a
    relative response; uncovered wavelengths are cropped, never extrapolated."""
    if source["result"].get("response_corrected"):
        raise ValueError("start from an uncorrected extraction (response correction would be applied twice)")
    result, chart = copy.deepcopy(source["result"]), copy.deepcopy(source["chart"])
    d = _distances(result, chart)
    scale, offset = float(record["scale_nm_per_pixel"]), float(record.get("offset_nm", 0))
    w = d * scale + offset
    if not np.isfinite(w).all() or np.any(w <= 0) or np.any(np.diff(w) <= 0):
        raise ValueError("this calibration gives invalid wavelengths over this spectrum")
    result["settings"].update(scale=scale, offset_nm=offset, calibration_id=record.get("id"))
    result.update(axis="approximate wavelength (nm)", calibration_status="provisional saved wavelength calibration",
                  chemical_identifications=[])
    result["provenance"] = {"parent_job": source.get("id"), "parent_chart_sha256": digest(source["chart"]),
                            "calibration_id": record.get("id"),
                            "applied_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    chart.update(axis=w.tolist(), label=result["axis"])
    lo, hi = record["fit_interval_pixels"]
    outside = int(np.sum((d < lo) | (d > hi)))
    result["calibration_diagnostics"] = {"extrapolated_samples": outside, "total_samples": len(d),
                                         "rms_fit_nm": record["rms_nm"],
                                         "max_held_out_error_nm": record.get("max_check_error_nm"),
                                         "status": "not independently validated"}
    if outside:
        result["limitations"].append(f"{outside} wavelength samples lie outside the reference fit interval.")
    if response is not None:
        curve = np.asarray(response["points"], float)
        if (curve.ndim != 2 or curve.shape[1] != 2 or len(curve) < 3 or len(curve) > 50000
                or not np.isfinite(curve).all() or (curve <= 0).any() or (np.diff(curve[:, 0]) <= 0).any()):
            raise ValueError("a response curve needs three or more strictly increasing positive (nm, sensitivity) pairs")
        if not str(response.get("source", "")).strip():
            raise ValueError("say where the response curve comes from and how it was obtained")
        mask = (w >= curve[0, 0] - 1e-9) & (w <= curve[-1, 0] + 1e-9)
        if mask.sum() < 20:
            raise ValueError("the response curve overlaps fewer than 20 spectral samples")
        sens = np.interp(w[mask], curve[:, 0], curve[:, 1])
        sens /= np.median(sens)
        for key in ("full", "odd", "even"):
            if chart.get(key) is not None:
                chart[key] = (np.asarray(chart[key])[mask] / sens).tolist()
        chart["axis"] = np.clip(w[mask], curve[0, 0], curve[-1, 0]).tolist()
        result["response_corrected"] = True
        result["provenance"]["response"] = {"source": str(response["source"])[:1000],
                                            "curve_sha256": hashlib.sha256(curve.tobytes()).hexdigest(),
                                            "normalization": "median sensitivity over covered samples",
                                            "coverage_nm": [float(curve[0, 0]), float(curve[-1, 0])],
                                            "cropped_samples": int((~mask).sum()), "validated": False}
        result["limitations"] = [s for s in result["limitations"] if s != LIMITATIONS[2]]
        result["limitations"] += ["User-supplied relative response curve applied; source and applicability not "
                                  "independently verified.",
                                  "No dark, flat or independent atmospheric correction. Relative flux is not absolute flux."]
    if chart.get("even") is not None:
        odd, even = np.asarray(chart["odd"]), np.asarray(chart["even"])
        result["repeatability_correlation"] = (float(np.corrcoef(odd, even)[0, 1])
                                               if np.std(odd) > 0 and np.std(even) > 0 else None)
    return result, chart
