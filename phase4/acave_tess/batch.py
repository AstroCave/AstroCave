"""Unattended search over many fields: parallel downloads, resumable, ranked output.

    python3 tess_hunt.py make-fields --out fields.csv          # nearby galaxies -> field list
    python3 tess_hunt.py batch --fields fields.csv --out runs   # run it (Ctrl+C safe, re-run resumes)

State lives in <out>/state.json; every finished (field, sector) is recorded so a
re-run skips it. Each field+sector's candidates are appended to
<out>/all_candidates.csv, and <out>/shortlist.csv keeps the best UNKNOWN ones.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .fetch import to_coord, get_sectors, download_cutouts, load_cutout
from .pipeline import search_cube, _public, _drop


def make_fields(out_csv, max_cz=6000.0, kmax=11.0, dec_min=-90, dec_max=90, limit=500):
    """Nearby bright galaxies from the 2MASS Redshift Survey (VizieR J/ApJS/199/26),
    one field per galaxy, closest first. Needs VizieR access."""
    from .netutil import use_working_vizier, vizier
    if not use_working_vizier():
        raise RuntimeError("No VizieR mirror reachable. Use the bundled list instead: "
                           "--fields " + os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "fields_nearby_galaxies.csv"))
    v = vizier(row_limit=-1, columns=["**"])
    tabs = v.get_catalogs("J/ApJS/199/26")
    tab = max(tabs, key=len).to_pandas()
    cols = {c.lower(): c for c in tab.columns}

    def col(*names):
        for n in names:
            for lc, c in cols.items():
                if lc == n.lower():
                    return c
        raise KeyError(f"none of {names} in {list(tab.columns)[:30]}")
    ra, de = col("RAJ2000", "_RA"), col("DEJ2000", "_DE")
    cz = col("cz", "Vel", "HV")
    k = col("Ktmag", "Kmag", "Kcmag", "K")
    name = None
    for n in ("ID", "Name", "2MASS", "Galaxy"):
        if n.lower() in cols:
            name = cols[n.lower()]
            break
    df = tab[(tab[cz] > 300) & (tab[cz] < max_cz) & (tab[k] < kmax)].copy()
    c = [to_coord(r, d) for r, d in zip(df[ra], df[de])]
    df["ra"] = [x.ra.deg for x in c]
    df["dec"] = [x.dec.deg for x in c]
    df = df[(df["dec"] >= dec_min) & (df["dec"] <= dec_max)].sort_values(cz).head(limit)
    df["name"] = df[name].astype(str).str.replace(" ", "") if name else [f"gal{i}" for i in range(len(df))]
    df["cz"] = df[cz]
    df[["name", "ra", "dec", "cz"]].to_csv(out_csv, index=False)
    return df[["name", "ra", "dec", "cz"]]


class State:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.d = {"done": {}}
        if os.path.exists(path):
            with open(path) as fh:
                self.d = json.load(fh)

    def done(self, key):
        return key in self.d["done"]

    def mark(self, key, info):
        with self.lock:
            self.d["done"][key] = info
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self.d, fh)
            os.replace(tmp, self.path)


def _append_csv(df, path):
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def run_batch(fields_csv, outdir="runs", size=40, sectors_per_field=2, sector_min=1, sector_max=None,
              workers=3, mode="general", model="models/vetter.joblib", xmatch=True, tns_csv=None,
              keep=False, cache_dir="tess_cache", **det):
    os.makedirs(outdir, exist_ok=True)
    st = State(os.path.join(outdir, "state.json"))
    fields = pd.read_csv(fields_csv, comment="#")
    all_csv = os.path.join(outdir, "all_candidates.csv")

    # 1. plan: which (field, sector) jobs
    jobs = []
    for _, f in fields.iterrows():
        coord = to_coord(f["ra"], f["dec"])
        try:
            secs = [s["sector"] for s in get_sectors(coord)]
        except Exception as exc:
            print(f"! {f['name']}: sector lookup failed: {exc}")
            continue
        secs = [s for s in secs if s >= sector_min and (sector_max is None or s <= sector_max)]
        for s in sorted(secs)[-sectors_per_field:] if sectors_per_field else secs:
            key = f"{f['name']}|{s}"
            if not st.done(key):
                jobs.append((key, str(f["name"]), coord, s))
    print(f"{len(jobs)} field-sectors to search ({len(st.d['done'])} already done)")

    # 2. download in parallel, search as each finishes (search is CPU-bound, one at a time)
    def fetch(job):
        key, name, coord, s = job
        for attempt in range(3):
            paths = download_cutouts(coord, size=size, sectors=[s], cache_dir=cache_dir, verbose=False)
            if paths:
                return job, paths[0]
            time.sleep(5 * (attempt + 1))
        return job, None

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (job, path) in enumerate(pool.map(fetch, jobs), 1):
            key, name, coord, s = job
            if path is None:
                print(f"[{i}/{len(jobs)}] {name} S{s}: download failed, will retry next run")
                continue
            try:
                cube = load_cutout(path)
                cands, _, _ = search_cube(cube, mode=mode, xmatch=xmatch, tns_csv=tns_csv,
                                          outdir=None, plots=False, tag=f"{name}_", model=model, **det)
            except ValueError as exc:  # bad/short data: record and move on
                print(f"[{i}/{len(jobs)}] {name} S{s}: skipped ({exc})")
                st.mark(key, {"error": str(exc)})
                if not keep:
                    _drop(path, cache_dir)
                continue
            pub = pd.DataFrame(_public(cands))
            if len(pub):
                pub.insert(0, "field", name)
                _append_csv(pub, all_csv)
            n_unk = int(pub["status"].astype(str).str.startswith("UNKNOWN").sum()) if len(pub) else 0
            st.mark(key, {"n": len(pub), "unknown": n_unk})
            if not keep:
                _drop(path, cache_dir)
            el = (time.time() - t0) / i
            print(f"[{i}/{len(jobs)}] {name} S{s}: {len(pub)} candidates, {n_unk} unknown  "
                  f"(~{el * (len(jobs) - i) / 60:.0f} min left)", flush=True)

    # 3. shortlist
    if os.path.exists(all_csv):
        df = pd.read_csv(all_csv)
        st_ = df["status"].astype(str)
        sel = st_.str.startswith("UNKNOWN")
        if "real_score" in df:  # without cross-match, fall back to the vetting score
            sel |= (st_ == "not cross-matched") & (df["real_score"] >= 0.5)
        unk = df[sel]
        if "real_score" in unk:
            unk = unk.sort_values("real_score", ascending=False)
        else:
            unk = unk.sort_values("peak_sigma_ap", ascending=False)
        unk.to_csv(os.path.join(outdir, "shortlist.csv"), index=False)
        print(f"\nshortlist: {len(unk)} candidates -> {os.path.join(outdir, 'shortlist.csv')}")
        return unk
    return None
