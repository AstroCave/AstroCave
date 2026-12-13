"""Check which online services this computer can reach, with one real query each."""
import time
import warnings

import astropy.units as u
from astropy.coordinates import SkyCoord


def run():
    warnings.filterwarnings("ignore")
    from . import crossmatch as X
    from .netutil import use_working_vizier, vizier
    tests = []
    algol = SkyCoord(47.0422 * u.deg, 40.9556 * u.deg)       # Algol: must be in VSX + SIMBAD
    field = SkyCoord(187.7059 * u.deg, 12.3911 * u.deg)      # M87: Gaia stars + a galaxy

    def t(name, fn):
        t0 = time.time()
        try:
            rows, err = fn()
            tests.append((name, len(rows), err, time.time() - t0, rows[:2]))
        except Exception as exc:
            tests.append((name, 0, f"{type(exc).__name__}: {exc}", time.time() - t0, []))

    print("VizieR mirror:", use_working_vizier())
    t("VSX (Algol, 1')", lambda: X.query_vsx(algol, 1 * u.arcmin))
    t("Gaia DR3 (M87, 1')", lambda: X.query_gaia(field, 1 * u.arcmin))

    def gaia_esa():
        return X._gaia_esa(field, 1 * u.arcmin, 21), None
    t("Gaia DR3 via ESA archive", gaia_esa)

    def gaia_raw():
        v = vizier(columns=["Source", "Gmag", "_r"], row_limit=20)
        res = v.query_region(field, radius=1 * u.arcmin, catalog="I/355/gaiadr3")
        return ([dict(n=len(res[0]), cols=res[0].colnames[:6])] if len(res) else []), None
    t("Gaia DR3 via VizieR mirror", gaia_raw)
    t("SIMBAD (M87, 1')", lambda: X.query_simbad(field, 1 * u.arcmin))
    t("SkyBoT (ecliptic, 2020-01-01)", lambda: X.query_skybot(SkyCoord(0 * u.deg, 0 * u.deg), 58849.0,
                                                           radius=10 * u.arcmin))
    t("TNS API (needs keys)", lambda: X.query_tns(field))

    def mast():
        from .fetch import get_sectors
        return get_sectors(algol), None
    t("MAST TESScut sectors (Algol)", mast)

    print(f"\n{'service':32s} {'rows':>5s} {'secs':>5s}  result")
    for name, n, err, dt, sample in tests:
        status = "OK" if n and not err else ("EMPTY" if not err else "FAIL")
        print(f"{name:32s} {n:5d} {dt:5.1f}  {status}  {err or ''}")
        if sample and status == "OK":
            print(f"{'':45s}e.g. {str(sample[0])[:90]}")
