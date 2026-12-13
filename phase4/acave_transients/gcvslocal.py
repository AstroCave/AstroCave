"""The General Catalogue of Variable Stars on this computer (local copies first).

VSX (vsxlocal.py) already holds every GCVS star; GCVS adds the catalogue's own type, range and the literature
reference behind each star (e.g. TW Tri: UGZ, 13.3-17.0, N. E. Kurochkin, Astron. Tsirk. 1023, 1978), which a
Discoveries entry quotes. Read once from the VizieR tables B/gcvs/gcvs_cat and B/gcvs/refs (tab-separated) into a
small database.

    python -m acave_transients.gcvslocal build GCVS_CAT.tsv GCVS_REFS.tsv
    python -m acave_transients.gcvslocal cone 24.154 32.011 0.01
"""

from __future__ import annotations

import math
import sqlite3
import sys
import time
from pathlib import Path

FOLDER = Path.home() / "ACave-dev" / "transients" / "catalogues" / "gcvs"
DB = FOLDER / "gcvs.sqlite"


def _hms(s: str, hours: bool) -> float | None:
    p = s.replace(":", " ").split()
    if len(p) < 2:
        return None
    sign = -1 if p[0].startswith("-") else 1
    v = abs(float(p[0])) + float(p[1]) / 60 + (float(p[2]) if len(p) > 2 else 0) / 3600
    return sign * v * (15 if hours else 1)


def _rows(path: Path):
    for line in path.read_text(encoding="latin-1").splitlines():
        if not line or line.startswith("#") or line.startswith("-") or "\t" not in line:
            continue
        yield [c.strip() for c in line.split("\t")]


def build(cat: Path, refs: Path, out: Path = DB, say=print) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("create table v (name text, ra real, dec real, type text, max text, min text, band text, period text, "
               "year text, ref1 text, ref2 text)")
    db.execute("create table r (ref text primary key, text text)")
    it = _rows(cat)
    head = next(it)
    ix = {k: head.index(k) for k in ("GCVS", "RAJ2000", "DEJ2000", "VarType", "magMax", "Min1", "flt", "Period",
                                     "Year", "Ref1", "Ref2")}
    n = 0
    for c in it:
        if len(c) < len(head):
            c = c + [""] * (len(head) - len(c))
        try:   # the units line under the header ("h:m:s") and blank positions are skipped
            ra, dec = _hms(c[ix["RAJ2000"]], True), _hms(c[ix["DEJ2000"]], False)
        except ValueError:
            continue
        if ra is None or dec is None:
            continue
        db.execute("insert into v values (?,?,?,?,?,?,?,?,?,?,?)",
                   (" ".join(c[ix["GCVS"]].split()), ra, dec, c[ix["VarType"]], c[ix["magMax"]], c[ix["Min1"]],
                    c[ix["flt"]], c[ix["Period"]], c[ix["Year"]], c[ix["Ref1"]], c[ix["Ref2"]]))
        n += 1
    it = _rows(refs)
    head = next(it)
    ri, ti = head.index("Ref"), head.index("Text")
    for c in it:
        if len(c) > max(ri, ti):
            db.execute("insert or replace into r values (?,?)", (c[ri], c[ti]))
    db.execute("create index vd on v (dec)")
    db.execute("create table meta (k text, v text)")
    db.execute("insert into meta values ('built', ?)", (time.strftime("%Y-%m-%d"),))
    db.commit()
    db.close()
    tmp.replace(out)
    say(f"{n} GCVS stars -> {out}")
    return n


def available(path: Path = DB) -> bool:
    return path.exists()


def cone(ra: float, dec: float, radius_deg: float, path: Path = DB) -> list[dict]:
    """GCVS stars in the cone with their references' text."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        out = []
        for r in db.execute("select v.*, a.text, b.text from v left join r a on a.ref = v.ref1 "
                            "left join r b on b.ref = v.ref2 where v.dec between ? and ?",
                            (dec - radius_deg, dec + radius_deg)):
            dra = (r[1] - ra + 180) % 360 - 180
            if math.hypot(dra * math.cos(math.radians(dec)), r[2] - dec) <= radius_deg:
                out.append({"name": r[0], "ra": r[1], "dec": r[2], "type": r[3], "max": r[4], "min": r[5], "band": r[6],
                            "period": r[7], "year": r[8],
                            "references": [t for t in (r[11], r[12]) if t] if r[9] != r[10] else [t for t in (r[11],) if t]})
        return out
    finally:
        db.close()


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) == 3 and a[0] == "build":
        build(Path(a[1]).expanduser(), Path(a[2]).expanduser())
        return 0
    if len(a) == 4 and a[0] == "cone":
        for v in cone(float(a[1]), float(a[2]), float(a[3])):
            print(v)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
