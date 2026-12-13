"""Keep the local catalogue copies fresh (local copies, the internet only under rules).

Each copy is renewed when older than its own limit, by the processing computer's search service between jobs (never during one):
  MPCORB (asteroid orbits)  every 30 days   minorplanetcenter.net, ~95 MB
  GCVS (variable stars)     every 180 days  vizier.cfa.harvard.edu (B/gcvs), ~9 MB
  VSX                       renewed by hand (vsxlocal.py; ~1 GB): said here when older than vsxlocal.STALE_DAYS
A download goes to a temporary file, is checked (gzip whole, enough rows), and only then replaces the old copy: a
failed renewal leaves the old copy in use and says why. Only the allowed sites (acave_api.netguard) are asked.

    python -m acave_transients.refresh          renew what is due
    python -m acave_transients.refresh --all    renew everything now
"""

from __future__ import annotations

import gzip
import sys
import time
import urllib.request
from pathlib import Path

from . import gcvslocal, mpcorblocal

MPCORB_URL = "https://minorplanetcenter.net/iau/MPCORB/MPCORB.DAT.gz"
GCVS_CAT_URL = ("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=B/gcvs/gcvs_cat&-out.max=unlimited"
                "&-out=GCVS,RAJ2000,DEJ2000,VarType,magMax,Min1,flt,Epoch,Year,Period,SpType,Ref1,Ref2&-out.form=mini")
GCVS_REF_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=B/gcvs/refs&-out.max=unlimited&-out.all"
DUE_DAYS = {"mpcorb": 30, "gcvs": 180}
MIN_ROWS = {"mpcorb": 1_000_000, "gcvs": 50_000}


def _age_days(p: Path) -> float:
    return (time.time() - p.stat().st_mtime) / 86400 if p.exists() else 1e9


def _get(url: str, dest: Path, timeout: int = 900) -> None:
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AstroCave (catalogue copy)"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:  # noqa: S310 - allowed sites only
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    tmp.replace(dest)


def renew_mpcorb(say=print) -> str:
    FOL = mpcorblocal.FOLDER
    FOL.mkdir(parents=True, exist_ok=True)
    new = FOL / "MPCORB.DAT.gz.new"
    _get(MPCORB_URL, new)
    with gzip.open(new, "rb") as f:   # whole and readable
        while f.read(1 << 22):
            pass
    tmp_arrays = FOL / "mpcorb.new.npz"
    n = mpcorblocal.build(new, tmp_arrays, say=lambda *_: None)
    if n < MIN_ROWS["mpcorb"]:
        new.unlink(missing_ok=True); tmp_arrays.unlink(missing_ok=True)
        raise ValueError(f"only {n} orbits in the new file: kept the old copy")
    new.replace(mpcorblocal.SOURCE)
    tmp_arrays.replace(mpcorblocal.ARRAYS)
    return f"MPCORB renewed: {n} orbits"


def renew_gcvs(say=print) -> str:
    FOL = gcvslocal.FOLDER
    FOL.mkdir(parents=True, exist_ok=True)
    cat, ref = FOL / "gcvs_cat.tsv.new", FOL / "gcvs_refs.tsv.new"
    _get(GCVS_CAT_URL, cat)
    _get(GCVS_REF_URL, ref)
    tmp_db = FOL / "gcvs.new.sqlite"
    n = gcvslocal.build(cat, ref, tmp_db, say=lambda *_: None)
    if n < MIN_ROWS["gcvs"]:
        for p in (cat, ref, tmp_db):
            p.unlink(missing_ok=True)
        raise ValueError(f"only {n} stars in the new GCVS: kept the old copy")
    cat.replace(FOL / "gcvs_cat.tsv"); ref.replace(FOL / "gcvs_refs.tsv"); tmp_db.replace(gcvslocal.DB)
    return f"GCVS renewed: {n} stars"


def due() -> list[str]:
    out = []
    if _age_days(mpcorblocal.ARRAYS) > DUE_DAYS["mpcorb"]:
        out.append("mpcorb")
    if _age_days(gcvslocal.DB) > DUE_DAYS["gcvs"]:
        out.append("gcvs")
    return out


def run(everything: bool = False, say=print) -> list[str]:
    """Renew what is due; one line per copy (renewed, or why not). Never raises."""
    lines = []
    for name in (["mpcorb", "gcvs"] if everything else due()):
        try:
            lines.append((renew_mpcorb if name == "mpcorb" else renew_gcvs)(say))
        except Exception as e:  # noqa: BLE001 - the old copy stays in use
            lines.append(f"{name} not renewed ({e}); the old copy stays in use")
    try:
        from . import vsxlocal
        vi = vsxlocal.info() if vsxlocal.available() else {}
        if vi.get("stale"):
            lines.append(f"VSX copy is {vi.get('age_days')} days old: renew it by hand (vsxlocal.py)")
    except Exception:  # noqa: BLE001
        pass
    for line in lines:
        say(line)
    return lines


def main(argv=None) -> int:
    from acave_api import netguard
    netguard.install("mac", netguard.day_file_recorder(Path.home() / "ACave-dev" / "transients" / "netlog"))
    run("--all" in (sys.argv[1:] if argv is None else argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
