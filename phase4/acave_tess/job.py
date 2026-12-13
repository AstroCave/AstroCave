"""One TESS job from the rig: search a field's TESS sectors, rank, review, and write the report.

    python3 -m acave_tess.job --name "M 31" [--ra 10.6847 --dec 41.2690] --out DIR [--sectors 2] ...

Started by the processing computer's transients service (acave_transients.service) for a "tess" job; the same contract as the blink
search: every line it prints starts with the time (HH:MM:SS) and then the step ("position", "sectors", "[i/n]" while
searching, "review", "done"), and it leaves DIR/report.html (self-contained: the plots are inside it) and
DIR/result.json for the rig. Re-running with the same DIR resumes (the batch keeps DIR/run/state.json).

The vetting model is the newest of --model, $ACAVE_TESS_MODEL, ~/ACave-dev/tess/models/vetter.joblib and the old
~/ACave/tess_transients/models/vetter.joblib; train it on this computer (``python3 -m acave_tess train``), a
model pickled by another scikit-learn may not load. TNS keys: environment (TNS_BOT_ID, TNS_BOT_NAME, TNS_API_KEY) or
~/ACave-dev/tess/tns.json with the same three keys (launchd gives the service no shell environment).
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")   # no screen under launchd

HOME_TESS = Path.home() / "ACave-dev" / "tess"
MODEL_PLACES = [HOME_TESS / "models" / "vetter.joblib", Path.home() / "ACave" / "tess_transients" / "models" / "vetter.joblib"]
KEEP_COLS = ("field", "sector", "ra", "dec", "mjd_peak", "peak_tmag_diff", "peak_sigma_ap", "rise_days",
             "duration_days", "class_guess", "real_score", "status", "match", "cand_id", "plot")


class Stamped:
    """stdout with the time in front of every line (the service reads the step from what follows it)."""

    def __init__(self, f):
        self.f, self.bol = f, True

    def write(self, s):
        for part in str(s).splitlines(True):
            if self.bol and part.strip():
                self.f.write(time.strftime("%H:%M:%S "))
            self.f.write(part)
            self.bol = part.endswith("\n")
        self.f.flush()
        return len(s)

    def flush(self):
        self.f.flush()


def find_model(given: str | None) -> str | None:
    for p in [given, os.environ.get("ACAVE_TESS_MODEL")] + [str(p) for p in MODEL_PLACES]:
        if p and os.path.exists(p):
            return p
    return None


def load_tns_keys() -> bool:
    keys = ("TNS_BOT_ID", "TNS_BOT_NAME", "TNS_API_KEY")
    if all(os.environ.get(k) for k in keys):
        return True
    try:
        d = json.loads((HOME_TESS / "tns.json").read_text())
    except (OSError, ValueError):
        return False
    for k in keys:
        if d.get(k):
            os.environ.setdefault(k, str(d[k]))
    return all(os.environ.get(k) for k in keys)


def inline_plots(page: str, base: Path) -> str:
    """review.html points at plots/*.png beside it: put them inside, the rig keeps only the one file."""
    def sub(m):
        p = base / html.unescape(m.group(1))
        try:
            return 'src="data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode() + '"'
        except OSError:
            return m.group(0)
    return re.sub(r'src="(plots/[^"]+\.png)"', sub, page)


def summary_block(s: dict) -> str:
    secs = ", ".join(str(x) for x in s["sectors"]) or "none"
    lines = [f"<b>{html.escape(s['field'])}</b> (RA {s['ra']:.4f}°, Dec {s['dec']:+.4f}°), TESS sectors {secs}: "
             f"{s['candidates']} candidates, {s['shortlisted']} with no catalogue match, the best {s['reviewed']} shown below."]
    if not s["model"]:
        lines.append("No vetting model on this computer: candidates are not ranked (python3 -m acave_tess train).")
    if not s["tns"]:
        lines.append("TNS was not asked (no TNS bot keys on this computer): a reported supernova can show as UNKNOWN.")
    for e in s["errors"]:
        lines.append(html.escape(e))
    lines.append("TESS data is weeks to months old: these are past events. Experimental: about 15-20 false candidates "
                 "per field are normal in the early sectors; look at every plot before believing one.")
    return '<div style="border:1px solid #888;border-radius:6px;padding:8px 10px;margin:8px 0">' + "<br>".join(lines) + "</div>"


def plain_page(title: str, block: str) -> str:
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>body{{font:14px system-ui,sans-serif;margin:16px}}'
            f'@media (prefers-color-scheme:dark){{body{{background:#111;color:#eee}}}}</style></head><body>'
            f'<h1>{html.escape(title)}</h1>{block}<p>Nothing to review.</p></body></html>')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help="the field's name (also looked up when RA/Dec are not given)")
    ap.add_argument("--ra", type=float); ap.add_argument("--dec", type=float)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sectors", type=int, default=2, help="newest N sectors (0 = every sector)")
    ap.add_argument("--size", type=int, default=40, help="cutout size in TESS pixels (21\"/px)")
    ap.add_argument("--mode", default="general", choices=["general", "extragalactic", "galactic"])
    ap.add_argument("--cache", default=str(HOME_TESS / "cache"))
    ap.add_argument("--model")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    sys.stdout = Stamped(sys.stdout)

    import pandas as pd
    from astropy.coordinates import SkyCoord
    from .batch import run_batch
    from .review import run_review

    out = Path(a.out)
    (out / "run").mkdir(parents=True, exist_ok=True)
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    if a.ra is None or a.dec is None:
        print(f"position: looking up {a.name}", flush=True)
        try:
            c = SkyCoord.from_name(a.name)
        except Exception as exc:  # noqa: BLE001
            print(f"position: {a.name} not found ({exc}); give RA and Dec", flush=True)
            return 2
        a.ra, a.dec = float(c.ra.deg), float(c.dec.deg)
    print(f"position: {a.name} at RA {a.ra:.5f} Dec {a.dec:+.5f}", flush=True)
    model = find_model(a.model)
    if model:
        try:
            from .vetting import load_model
            load_model(model)
        except Exception as exc:  # noqa: BLE001 - pickled by another scikit-learn: search unranked, say so
            print(f"sectors: the vetting model {model} does not load here ({exc}); retrain it with this Python "
                  "(python3 -m acave_tess train --cutouts ...)", flush=True)
            model = None
    tns = load_tns_keys()
    print(f"sectors: newest {a.sectors or 'all'}, {a.size}x{a.size} px, model {model or 'none'}, "
          f"TNS {'on' if tns else 'off (no keys)'}", flush=True)

    fields = out / "run" / "fields.csv"
    pd.DataFrame([{"name": re.sub(r"\s+", "", a.name) or "field", "ra": a.ra, "dec": a.dec}]).to_csv(fields, index=False)
    run_batch(str(fields), outdir=str(out / "run"), size=a.size, sectors_per_field=a.sectors, workers=a.workers,
              mode=a.mode, model=model, xmatch=True, keep=False, cache_dir=a.cache)

    state = json.loads((out / "run" / "state.json").read_text()) if (out / "run" / "state.json").exists() else {"done": {}}
    sectors = sorted(int(k.split("|")[1]) for k, v in state["done"].items() if "error" not in v)
    errors = [f"sector {k.split('|')[1]}: {v['error']}" for k, v in state["done"].items() if "error" in v]
    all_csv, short_csv = out / "run" / "all_candidates.csv", out / "run" / "shortlist.csv"
    n_all = len(pd.read_csv(all_csv)) if all_csv.exists() else 0
    short = pd.read_csv(short_csv) if short_csv.exists() else pd.DataFrame()
    if not state["done"]:
        print("failed: no TESS sector of this field could be searched (MAST unreachable from this computer, or TESS "
              "never looked here: python3 -m acave_tess sectors --ra ... --dec ...)", flush=True)
        return 3

    reviewed = pd.DataFrame()
    if len(short):
        print(f"review: plots for the best {min(a.top, len(short))} of {len(short)}", flush=True)
        run_review(str(short_csv), outdir=str(out / "review"), top=a.top, min_score=a.min_score if model else 0.0,
                   cache_dir=a.cache, recheck=False)
        if (out / "review" / "review.csv").exists():
            reviewed = pd.read_csv(out / "review" / "review.csv")

    top = float(short["real_score"].max()) if len(short) and "real_score" in short and short["real_score"].notna().any() else None
    s = {"field": a.name, "ra": a.ra, "dec": a.dec, "sectors": sectors, "field_sectors": len(sectors),
         "candidates": n_all, "shortlisted": int(len(short)), "reviewed": int(len(reviewed)),
         "top_score": None if top is None else round(top, 3), "model": bool(model), "tns": tns, "errors": errors}
    rows = []
    for _, r in reviewed.iterrows():
        d = {k: (None if pd.isna(r[k]) else (r[k].item() if hasattr(r[k], "item") else r[k])) for k in KEEP_COLS if k in r}
        d.pop("plot", None)
        rows.append(d)
    title = f"TESS search: {a.name}"
    block = summary_block(s)
    page_p = out / "review" / "review.html"
    if page_p.exists():
        page = inline_plots(page_p.read_text(), out / "review")
        page = page.replace("<title>TESS candidate review</title>", f"<title>{html.escape(title)}</title>")
        page = page.replace("<h1>TESS transient candidates</h1>", f"<h1>{html.escape(title)}</h1>{block}", 1)
        page = page.replace("Write your call in review.csv (verdict column).", "Keep or dismiss them in AstroCave's Science panel.")
    else:
        page = plain_page(title, block)
    (out / "report.html").write_text(page)
    (out / "result.json").write_text(json.dumps({"kind": "tess", "summary": s, "candidates": rows}, indent=1))
    print(f"done: {len(sectors)} sectors, {n_all} candidates, {len(short)} unidentified", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
