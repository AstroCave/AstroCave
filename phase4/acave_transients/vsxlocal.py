"""The whole VSX on this computer.

Why: VizieR can answer the search's VSX question with an empty table again and again (VX Cet "unidentified",
M 33 with 0 of its 793 variables), and its other server may not be reachable; finds then end "not looked up".
The AAVSO's Variable Star Index is published whole (CDS catalogue B/vsx, ``vsx_csv.dat``, about 1 GB): read once
into a small indexed database, a field's variables come back in milliseconds, with no network and no empty answers.
It also carries what the online question did not ask for: each star's period and epoch (the variables monitor).

    python -m acave_transients.vsxlocal build ~/ACave-dev/transients/catalogues/vsx/vsx_csv.dat
    python -m acave_transients.vsxlocal cone 40.67 -0.01 0.5

The copy is as old as its file (said with every lookup); stars south of SOUTH_DEC, never above this site's horizon,
are left out. A copy older than STALE_DAYS is still used, and said to be old.
"""

from __future__ import annotations

import csv
import math
import os
import sqlite3
import sys
import time
from pathlib import Path

SOUTH_DEC = -45.0
STALE_DAYS = 120
DEFAULT = Path.home() / "ACave-dev" / "transients" / "catalogues" / "vsx" / "vsx.sqlite"


def db_path() -> Path:
    return Path(os.environ.get("ACAVE_VSX_DB") or DEFAULT)


def available(path: Path | None = None) -> bool:
    p = path or db_path()
    try:
        return p.exists() and p.stat().st_size > 4096
    except OSError:
        return False


def _num(s: str) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def build(csv_path: Path, out: Path | None = None, say=print) -> int:
    """vsx_csv.dat -> the database (written beside it, then moved in place). Returns the number of stars kept."""
    out = out or db_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".building")
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    db.execute("create table v (name text, ra real, dec real, type text, max text, min text, amp integer, "
               "band text, period real, epoch real)")
    db.execute("create table meta (k text primary key, v text)")
    n, rows = 0, []
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as fh:
        rd = csv.reader(fh)
        head = [h.lstrip("#") for h in next(rd)]
        ix = {h: i for i, h in enumerate(head)}
        need = ("Name", "RAdeg", "DEdeg", "Type", "MagMax", "MagMin")
        if any(k not in ix for k in need):
            raise ValueError(f"not a vsx_csv.dat: its columns are {head[:8]}...")
        def col(r, k):
            i = ix.get(k)
            return r[i].strip() if i is not None and i < len(r) else ""
        for r in rd:
            ra, dec = _num(col(r, "RAdeg")), _num(col(r, "DEdeg"))
            if ra is None or dec is None or dec < SOUTH_DEC:
                continue
            amp = col(r, "MinIsAmplitude").upper() == "Y"
            mx = (col(r, "LimitFlagOnMax") + col(r, "MagMax")).strip()
            mn = (col(r, "LimitFlagOnMin") + col(r, "MagMin")).strip()
            rows.append((col(r, "Name"), ra, dec, col(r, "Type"), mx, f"({mn})" if amp and mn else mn, int(amp),
                         col(r, "MaxPassband"), _num(col(r, "Period")), _num(col(r, "Epoch"))))
            if len(rows) >= 50000:
                db.executemany("insert into v values (?,?,?,?,?,?,?,?,?,?)", rows)
                n += len(rows); rows = []
                if n % 1000000 == 0:
                    say(f"{n:,} stars")
        db.executemany("insert into v values (?,?,?,?,?,?,?,?,?,?)", rows)
        n += len(rows)
    db.execute("create index v_dec on v (dec)")
    made = time.strftime("%Y-%m-%d", time.gmtime(Path(csv_path).stat().st_mtime))
    db.executemany("insert into meta values (?,?)", [("stars", str(n)), ("file_date", made),
                                                    ("built", time.strftime("%Y-%m-%d", time.gmtime()))])
    db.commit(); db.close()
    tmp.replace(out)
    say(f"{n:,} stars north of {SOUTH_DEC:g} deg -> {out}")
    return n


def info(path: Path | None = None) -> dict:
    p = path or db_path()
    if not available(p):
        return {}
    db = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        d = dict(db.execute("select k, v from meta").fetchall())
    finally:
        db.close()
    try:
        age = (time.time() - time.mktime(time.strptime(d.get("file_date", ""), "%Y-%m-%d"))) / 86400.0
    except ValueError:
        age = None
    d["age_days"] = None if age is None else round(age)
    d["stale"] = bool(age is not None and age > STALE_DAYS)
    return d


def cone(ra: float, dec: float, radius_deg: float, path: Path | None = None) -> list[dict]:
    """VSX's stars within the cone: {"name", "ra", "dec", "type", "max", "min", "period", "epoch", "band"} (max and
    min as VSX writes them: a "<" limit kept, an amplitude in brackets)."""
    p = path or db_path()
    db = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        d0, d1 = dec - radius_deg, dec + radius_deg
        cosd = max(math.cos(math.radians(min(89.9, abs(dec) + radius_deg))), 1e-3)
        w = radius_deg / cosd
        if w >= 180 or d1 >= 89.9 or d0 <= -89.9:
            spans = [(0.0, 360.0)]
        else:
            a0, a1 = ra - w, ra + w
            spans = [(a0, a1)] if a0 >= 0 and a1 <= 360 else \
                    ([(a0 % 360, 360.0), (0.0, a1 % 360)])
        out = []
        for a0, a1 in spans:
            for r in db.execute("select name, ra, dec, type, max, min, period, epoch, band from v "
                                "where dec between ? and ? and ra between ? and ?", (d0, d1, a0, a1)):
                dra = (r[1] - ra + 180) % 360 - 180
                if math.hypot(dra * math.cos(math.radians(dec)), r[2] - dec) <= radius_deg:
                    out.append({"name": r[0], "ra": r[1], "dec": r[2], "type": r[3], "max": r[4] or "", "min": r[5] or "",
                                "period": r[6], "epoch": r[7], "band": r[8] or ""})
        return out
    finally:
        db.close()


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) >= 2 and a[0] == "build":
        build(Path(a[1]).expanduser(), Path(a[2]).expanduser() if len(a) > 2 else None)
        return 0
    if len(a) == 4 and a[0] == "cone":
        got = cone(float(a[1]), float(a[2]), float(a[3]))
        for v in sorted(got, key=lambda v: v["name"])[:40]:
            print(f"{v['name']:32s} {v['ra']:10.5f} {v['dec']:+9.5f} {v['type']:10s} {v['max']:>8s} {v['min']:>9s} {v['period'] or ''}")
        print(f"{len(got)} stars; {info()}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
