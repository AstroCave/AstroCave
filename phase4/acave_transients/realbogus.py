"""The real-or-false sorter: a small model that scores each find 0 (false) to 1 (real), trained on this
observatory's own data.

Surveys do this ("real/bogus": PTF, iPTF, ZTF): each
candidate's cut-out and measurements go to a classifier trained on labelled examples. Ours are labelled without
anyone's time:

  real   fake stars the search found again (inject.py), every night of every search;
         spots of finds a catalogue knows (variables, novae, asteroids)
  false  faint peaks of the noise on nights with nothing new there (FAINT_SIGMA up to the search's cut, no star,
         no asteroid, not linked as a mover); hot pixels and cosmic rays (sharper than any star); spots set aside as a
         mismatch with the reference; points the user dismissed on the blink page

Each search writes its examples beside its result (training.npz). ``python -m acave_transients.realbogus train``
gathers them all, trains (scikit-learn, on this computer: free, nothing sent), keeps a quarter of the targets out
to test on, and writes the model with its scores. A search with a model scores its finds; the score is advice in the
report and the advisor's notes, never a reason to hide anything (hiding nights once hid Nova M31 2025-10a).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path.home() / "ACave-dev" / "transients"
MODEL_DIR = ROOT / "realbogus"
CUT = 5   # cut-out half-size: 11 x 11 px
SCALARS = ("sigma", "fwhm_ratio", "elong", "half_min", "half_max", "ref_snr", "night_snr", "change_snr",
           "shift_px", "neg_frac", "local", "sym")


def _shape(p: np.ndarray):
    t = p.sum()
    if t <= 0:
        return 0.0, 1.0
    yy, xx = np.mgrid[-CUT:CUT + 1, -CUT:CUT + 1]
    my, mx = (p * yy).sum() / t, (p * xx).sum() / t
    sxx, syy = (p * (xx - mx) ** 2).sum() / t, (p * (yy - my) ** 2).sum() / t
    sxy = (p * (xx - mx) * (yy - my)).sum() / t
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    ell = np.sqrt(max(tr * tr / 4 - det, 0))
    return 2.3548 * np.sqrt(max(tr / 2, 0)), (tr / 2 + ell) / max(tr / 2 - ell, 1e-3)


def features(spot: dict, diff: np.ndarray, noise: float, fwhm: float, local_noise: float = 1.0) -> np.ndarray | None:
    """One find's feature row: its scalars, then its 11 x 11 difference cut-out in units of the noise per pixel."""
    x, y = int(round(spot["x"])), int(round(spot["y"]))
    c = diff[y - CUT:y + CUT + 1, x - CUT:x + CUT + 1]
    if c.shape != (2 * CUT + 1, 2 * CUT + 1) or not np.isfinite(c).all():
        return None
    pix_noise = noise / (np.pi * 25) ** 0.5 + 1e-6      # aperture noise (r = 5 px) to per-pixel
    cz = (c / pix_noise).astype(np.float32)
    fw, el = _shape(np.clip(cz, 0, None))
    hs = [v for v in (spot.get("half_sigma") or []) if v is not None]
    peak = cz[CUT, CUT] if cz[CUT, CUT] > 0 else (cz.max() or 1.0)
    sc = [float(spot.get("sigma") or 0), fw / max(fwhm, 0.5), el, min(hs) if hs else 0.0, max(hs) if hs else 0.0,
          float(spot.get("ref_light") or 0) / max(noise, 1e-6), float(spot.get("night_light") or 0) / max(noise, 1e-6),
          float(spot.get("change") or 0) / max(noise, 1e-6), float(spot.get("shift_px") or 0),
          float(np.clip(-cz.min() / max(peak, 1e-6), 0, 5)), float(local_noise),
          float(np.abs(cz - cz[::-1, ::-1]).sum() / (np.abs(cz).sum() + 1e-6))]
    return np.concatenate([np.array(sc, np.float32), cz.ravel()])


class Examples:
    """Training rows collected during one search."""

    def __init__(self) -> None:
        self.X: list = []
        self.y: list = []
        self.w: list = []
        self.meta: list = []

    def add(self, row, label: int, weight: float, **meta) -> None:
        if row is None:
            return
        self.X.append(row); self.y.append(int(label)); self.w.append(float(weight)); self.meta.append(meta)

    def save(self, path: Path, target: str) -> int:
        if not self.X:
            return 0
        np.savez_compressed(path, X=np.array(self.X, np.float32), y=np.array(self.y, np.int8), w=np.array(self.w, np.float32),
                            meta=json.dumps({"target": target, "rows": self.meta}))
        return len(self.X)


# ------------------------------------------------------------------------------------------------ the model
_model = None
# M 77: two noise-or-asteroid spots scored 1.00 and the known variable VX Cet 0.00. Trained mostly on
# perfect fake stars and plain rejects, the sorter is too sure of itself. It scores finds only once it has learned
# from enough REAL labelled finds: catalogue-known ones (real) and ones set aside or dismissed by you (false)
READY_KNOWN = 40
READY_FALSE = 40


def load():
    global _model
    if _model is None:
        f = MODEL_DIR / "model.joblib"
        rep = MODEL_DIR / "report.json"
        if f.exists():
            try:
                ready = bool(json.loads(rep.read_text()).get("ready"))
            except (OSError, ValueError):
                ready = False
            if ready:
                import joblib
                _model = joblib.load(f)
    return _model


def score(row: np.ndarray | None) -> float | None:
    m = load()
    if m is None or row is None:
        return None
    return float(m.predict_proba(row.reshape(1, -1))[0, 1])


def gather(root: Path = ROOT) -> tuple:
    """Every search's examples; the newest search of each target only (a re-run searches the same nights again)."""
    newest: dict = {}
    for f in root.glob("*/training.npz"):
        try:
            meta = json.loads(str(np.load(f, allow_pickle=False)["meta"]))
        except Exception:  # noqa: BLE001
            continue
        t = meta.get("target", "?")
        if t not in newest or f.stat().st_mtime > newest[t].stat().st_mtime:
            newest[t] = f
    X, y, w, groups = [], [], [], []
    whys: list = []
    for t, f in newest.items():
        z = np.load(f, allow_pickle=False)
        X.append(z["X"]); y.append(z["y"]); w.append(z["w"]); groups += [t] * len(z["y"])
        try:
            whys += [r.get("why", "") for r in json.loads(str(z["meta"]))["rows"]]
        except (ValueError, KeyError):
            whys += [""] * len(z["y"])
    gather.whys = whys
    if not X:
        return None, None, None, []
    return np.concatenate(X), np.concatenate(y), np.concatenate(w), groups


def train(root: Path = ROOT) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    import joblib
    X, y, w, groups = gather(root)
    if X is None or len(set(y.tolist())) < 2:
        return {"ok": False, "why": "not enough examples yet (searches write them as they run)"}
    targets = sorted(set(groups))
    rng = np.random.default_rng(3)
    test_t = set(rng.choice(targets, max(1, len(targets) // 4), replace=False).tolist()) if len(targets) >= 4 else set()
    g = np.array(groups)
    tr = ~np.isin(g, list(test_t))
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
                                         class_weight="balanced", random_state=0)
    clf.fit(X[tr], y[tr], sample_weight=w[tr])
    whys = getattr(gather, "whys", [])
    n_known = sum(1 for k in whys if k == "known")
    n_user_false = sum(1 for k in whys if k in ("set aside", "dismissed"))
    rep = {"ok": True, "trained": time.strftime("%Y-%m-%d %H:%M"), "examples": int(len(y)), "real": int(y.sum()),
           "false": int((y == 0).sum()), "targets": targets, "held_out_targets": sorted(test_t),
           "real_known_finds": n_known, "false_set_aside_or_dismissed": n_user_false,
           "ready": n_known >= READY_KNOWN and n_user_false >= READY_FALSE}
    if (~tr).any() and len(set(y[~tr].tolist())) == 2:
        p = clf.predict_proba(X[~tr])[:, 1]
        yt = y[~tr]
        rep["held_out"] = {"examples": int((~tr).sum()), "auc": round(float(roc_auc_score(yt, p)), 3),
                           "real_kept_at_0.5": round(float((p[yt == 1] >= 0.5).mean()), 3),
                           "false_dropped_at_0.5": round(float((p[yt == 0] < 0.5).mean()), 3)}
        # by sigma: how it does where it matters (faint finds)
        sig = X[~tr][:, 0]
        rep["held_out"]["under_8_sigma"] = {
            "real_kept": round(float((p[(yt == 1) & (sig < 8)] >= 0.5).mean()), 3) if ((yt == 1) & (sig < 8)).any() else None,
            "false_dropped": round(float((p[(yt == 0) & (sig < 8)] < 0.5).mean()), 3) if ((yt == 0) & (sig < 8)).any() else None}
    clf.fit(X, y, sample_weight=w)    # the model kept is trained on everything
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("train", "status"))
    a = ap.parse_args(argv)
    if a.cmd == "train":
        print(json.dumps(train(), indent=1))
    else:
        f = MODEL_DIR / "report.json"
        print(f.read_text() if f.exists() else "no model yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
