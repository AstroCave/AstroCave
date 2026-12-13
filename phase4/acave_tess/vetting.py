"""Injection-recovery tests and a learned real-vs-systematic candidate ranker.

1. inject_events(): add synthetic transients (SN, TDE, flare, outburst) to a
   real cutout cube, using a Gaussian PSF.
2. injection_run(): run the detector on the injected cube and label every
   candidate: 1 = recovered injection, 0 = everything else (field systematics,
   variable stars, asteroids...). Because real new transients are rare, the
   "0" class is overwhelmingly junk, which is what we want to learn to reject.
3. train(): fit a gradient-boosted classifier on candidate features.
4. score(): add `real_score` (0..1) to candidates from any search.

The model is small (a few hundred kB) and trains in seconds on a laptop CPU.
"""
from __future__ import annotations

import copy
import os

import numpy as np

from .diffimg import detect
from .fetch import Cube

FEATURES = ["peak_sigma_ap", "peak_sigma_pix", "rise_days", "duration_days", "frac_up",
            "dipole_ratio", "centroid_span_px", "common_mode", "frac_amp", "ref_ap_flux",
            "psf_corr", "lc_rough", "n_pix", "run_bins", "still_up_at_end", "log_flux",
            "concentration", "streak"]

KINDS = ("sn", "tde", "flare", "outburst")


def template(kind, t, t0, rng):
    """Normalised (peak = 1) light curve shape."""
    dt = t - t0
    f = np.zeros_like(t, dtype=float)
    if kind in ("sn", "tde"):
        rise = rng.uniform(8, 18) if kind == "sn" else rng.uniform(15, 30)
        fall = rng.uniform(15, 30) if kind == "sn" else rng.uniform(30, 60)
        up = (dt > -rise) & (dt <= 0)
        f[up] = ((dt[up] + rise) / rise) ** 2
        f[dt > 0] = np.exp(-dt[dt > 0] / fall)
    elif kind == "flare":
        tau = rng.uniform(0.3, 3.0) / 24  # 20 min to 3 h decay
        r = 5 / 1440
        up = (dt > -r) & (dt <= 0)
        f[up] = (dt[up] + r) / r
        f[dt > 0] = np.exp(-dt[dt > 0] / tau)
    elif kind == "outburst":  # dwarf nova / YSO-like
        rise = rng.uniform(0.3, 1.5)
        fall = rng.uniform(2, 8)
        up = (dt > -rise) & (dt <= 0)
        f[up] = (dt[up] + rise) / rise
        f[dt > 0] = np.exp(-dt[dt > 0] / fall)
    return f


def _psf(ny, nx, x0, y0, s=0.9):
    yy, xx = np.mgrid[0:ny, 0:nx]
    g = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s))
    return g / g.sum()


def inject_events(cube: Cube, n=6, rng=None, edge=5, min_sep=7, flux_range=(3, 300)):
    """Return (new_cube, truth list). Peak fluxes are log-uniform in e-/s."""
    rng = rng or np.random.default_rng()
    ny, nx = cube.shape
    t = cube.time
    tmin, tmax = np.nanmin(t), np.nanmax(t)
    pos = []
    for _ in range(200):
        if len(pos) >= n:
            break
        x, y = rng.uniform(edge, nx - edge), rng.uniform(edge, ny - edge)
        if all(np.hypot(x - a, y - b) >= min_sep for a, b, *_ in pos):
            pos.append((x, y))
    flux = cube.flux.copy()
    truth = []
    for (x, y) in pos:
        kind = rng.choice(KINDS)
        peak = float(np.exp(rng.uniform(*np.log(flux_range))))
        if kind in ("sn", "tde"):
            t0 = rng.uniform(tmin + 5, tmax + 15)  # peak may fall after the sector
        else:
            t0 = rng.uniform(tmin + 3, tmax - 3)
        lc = template(kind, t, t0, rng) * peak
        psf = _psf(ny, nx, x, y)
        # add Poisson-like noise for the extra flux (30-min FFI ~ 1440 s exposure)
        add = lc[:, None, None] * psf[None]
        noise = rng.normal(0, np.sqrt(np.clip(add, 0, None) / 1440.0))
        flux += (add + noise).astype(flux.dtype)
        truth.append(dict(x=x, y=y, kind=str(kind), peak_flux=peak, t_peak=t0,
                          in_sector=bool(np.max(lc) > 0.3 * peak)))
    new = copy.copy(cube)
    new.flux = flux
    return new, truth


def features(c, names=None):
    row = []
    for f in (names or FEATURES):
        if f == "log_flux":
            v = np.log10(max(c.get("peak_flux_e_s") or 0, 0.1))
        else:
            v = c.get(f)
        if isinstance(v, bool):
            v = float(v)
        row.append(np.nan if v is None else float(v))
    return row


def injection_run(cube: Cube, n=6, rng=None, mode="general", exclude=(), match_px=1.5, **kw):
    """Inject, detect, label. `exclude` = [(x, y), ...] of known real objects to drop."""
    rng = rng or np.random.default_rng()
    inj, truth = inject_events(cube, n=n, rng=rng)
    cands, _, _ = detect(inj, mode=mode, **kw)
    rows, labels = [], []
    for tr in truth:
        tr["recovered"] = False
    for c in cands:
        if any(np.hypot(c["x"] - ex, c["y"] - ey) < 3 for ex, ey in exclude):
            continue
        hit = None
        for tr in truth:
            if np.hypot(c["x"] - tr["x"], c["y"] - tr["y"]) <= match_px:
                hit = tr
        if hit is not None:
            hit["recovered"] = hit["recovered"] or not c["class_guess"].startswith(("artifact", "moving"))
            hit["detected_any"] = True
            labels.append(1)
        else:
            # injected-but-offset or neighbouring junk: only clear negatives
            if any(np.hypot(c["x"] - tr["x"], c["y"] - tr["y"]) < 4 for tr in truth):
                continue
            labels.append(0)
        rows.append(features(c))
    return np.array(rows, float), np.array(labels, int), truth


def train(X, y, path=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         class_weight="balanced", random_state=0)
    prob = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
    clf.fit(X, y)
    if path:
        import joblib
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(dict(model=clf, features=FEATURES), path)
    return clf, prob


def load_model(path):
    import joblib
    return joblib.load(path)


def score(cands, model_path):
    """Add real_score to each candidate (in place). No-op if the model is missing."""
    if not model_path or not os.path.exists(model_path) or not cands:
        return cands
    m = load_model(model_path)
    X = np.array([features(c, m.get("features")) for c in cands], float)
    p = m["model"].predict_proba(X)[:, 1]
    for c, s in zip(cands, p):
        c["real_score"] = round(float(s), 3)
    return cands


def run_training(paths, runs=8, n=6, model_path="models/vetter.joblib", known=(), mode="general",
                 seed=0, report_path=None, verbose=True, labels_csv=None):
    """Injection-recovery on each cutout, then train the ranker.

    known: [(ra, dec), ...] of real objects in these fields to leave out of the labels.
    Returns (summary dict, truth table as list of dicts).
    """
    import pandas as pd
    from .fetch import load_cutout
    rng = np.random.default_rng(seed)
    Xs, ys, truths = [], [], []
    for p in paths:
        cube = load_cutout(p)
        excl = []
        for ra, dec in known:
            x, y = cube.wcs.all_world2pix(ra, dec, 0)
            if 0 <= x < cube.shape[1] and 0 <= y < cube.shape[0]:
                excl.append((float(x), float(y)))
        for r in range(runs):
            try:
                X, y, truth = injection_run(cube, n=n, rng=rng, mode=mode, exclude=excl)
            except ValueError as exc:
                if verbose:
                    print(f"  {os.path.basename(p)}: skipped ({exc})")
                break
            Xs.append(X); ys.append(y)
            for t in truth:
                t.update(sector=cube.sector, file=os.path.basename(p))
            truths += truth
            if verbose:
                print(f"  S{cube.sector} run {r + 1}/{runs}: {int(y.sum())} injected found, "
                      f"{int((y == 0).sum())} other candidates", flush=True)
    X = np.vstack([x for x in Xs if len(x)]); y = np.concatenate(ys)
    if labels_csv and os.path.exists(labels_csv):
        Xl, yl = labels_from_review(labels_csv)
        if len(yl):
            if verbose:
                print(f"  + {len(yl)} hand-labelled candidates from {labels_csv} "
                      f"({int(yl.sum())} real, {int((yl == 0).sum())} not)")
            # each hand label counts as 5 examples
            X = np.vstack([X] + [Xl] * 5); y = np.concatenate([y] + [yl] * 5)
    clf, prob = train(X, y, model_path)
    tt = pd.DataFrame(truths)
    tt["recovered"] = tt["recovered"].fillna(False)
    tt["mag"] = 20.44 - 2.5 * np.log10(tt["peak_flux"])
    # how well does the score rank? keep top-k per field
    from sklearn.metrics import roc_auc_score
    summary = dict(n_candidates=int(len(y)), n_injected_found=int(y.sum()),
                   auc=round(float(roc_auc_score(y, prob)), 3))
    for thr in (0.5, 0.8):
        keep = prob >= thr
        summary[f"keep_real@{thr}"] = round(float(keep[y == 1].mean()), 3)
        summary[f"keep_junk@{thr}"] = round(float(keep[y == 0].mean()), 3)
    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        tt.to_csv(report_path, index=False)
    return summary, tt


def recovery_table(tt):
    """Fraction of in-sector injections recovered, by kind and TESS-mag bin."""
    import pandas as pd
    t = tt[tt["in_sector"]].copy()
    t["mag_bin"] = pd.cut(t["mag"], [13, 14, 15, 16, 17, 18, 19])
    return t.pivot_table(index="mag_bin", columns="kind", values="recovered", aggfunc="mean",
                         observed=False).round(2)


REAL_WORDS = ("real", "yes", "y", "candidate", "good", "transient")


def labels_from_review(csv_path):
    """Read review.csv 'verdict' notes: real/yes/candidate -> 1, anything else written -> 0,
    blank -> ignored."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    if "verdict" not in df:
        return np.empty((0, len(FEATURES))), np.empty(0, int)
    df = df[df["verdict"].notna() & (df["verdict"].astype(str).str.strip() != "")]
    X = np.array([features(r.to_dict()) for _, r in df.iterrows()], float).reshape(-1, len(FEATURES))
    y = np.array([1 if str(v).strip().lower().startswith(REAL_WORDS) else 0 for v in df["verdict"]], int)
    return X, y
