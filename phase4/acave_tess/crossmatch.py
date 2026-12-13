"""Catalog cross-matching, reusable on its own (also for AAVSO / VSX work).

Each query returns (rows, error). rows is a list of plain dicts sorted by
distance; error is None or a short string, so a single dead service never
stops a run.

Catalogs
- TNS      Transient Name Server (needs a free TNS bot: env TNS_BOT_ID,
           TNS_BOT_NAME, TNS_API_KEY) or a local TNS CSV export.
- VSX      AAVSO Variable Star Index (VizieR B/vsx/vsx).
- SIMBAD   object types, incl. galaxies (possible SN hosts), AGN, CVs.
- Gaia DR3 nearby sources, their G mag and Gaia variability flag (VizieR I/355/gaiadr3).
- SkyBoT   known asteroids at the event time, seen from TESS (MPC code C57).
"""
from __future__ import annotations

import json
import os

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

TESS_PIX = 21.0 * u.arcsec


def _r_to_arcsec(table, radius=None) -> float:
    """VizieR's _r column comes in the unit the query radius was given in, and without a unit (arcmin for a
    TESS-sized search in arcmin, arcsec for a ground one): the factor that turns it into arcsec (without it a
    0.47" match read as 28")."""
    unit = ""
    try:
        unit = str(table["_r"].unit or "")
    except Exception:  # noqa: BLE001
        pass
    if not unit and radius is not None:
        unit = str(getattr(radius, "unit", "") or "")
    unit = unit or "arcmin"
    return 1.0 if "arcsec" in unit else 3600.0 if unit == "deg" else 60.0


def _rows(table, colmap, coord=None, ra_col=None, dec_col=None):
    out = []
    if table is None:
        return out
    names = {c.lower(): c for c in table.colnames}
    for r in table:
        d = {}
        for key, cands in colmap.items():
            for c in cands:
                if c.lower() in names:
                    v = r[names[c.lower()]]
                    if np.ma.is_masked(v):
                        v = None
                    elif hasattr(v, "unit") and hasattr(v, "value"):  # Quantity
                        v = v.value
                    d[key] = v.item() if hasattr(v, "item") else v
                    if isinstance(d[key], bytes):
                        d[key] = d[key].decode()
                    break
        if coord is not None and ra_col and dec_col and ra_col.lower() in names:
            try:
                c2 = SkyCoord(r[names[ra_col.lower()]], r[names[dec_col.lower()]],
                              unit=(u.deg, u.deg))
            except Exception:
                c2 = SkyCoord(r[names[ra_col.lower()]], r[names[dec_col.lower()]],
                              unit=(u.hourangle, u.deg))
            d["sep_arcsec"] = round(coord.separation(c2).arcsec, 1)
        out.append(d)
    out.sort(key=lambda d: d.get("sep_arcsec", 0) or 0)
    return out


def query_vsx(coord: SkyCoord, radius=2 * TESS_PIX):
    try:
        from .netutil import use_working_vizier, vizier
        if not use_working_vizier():
            return [], "VSX: no VizieR mirror reachable"
        v = vizier(columns=["**", "_r"], row_limit=50)
        res = v.query_region(coord, radius=radius, catalog="B/vsx/vsx")
        if not len(res):
            return [], None
        rows = _rows(res[0], dict(name=["Name"], type=["Type"], period=["Period"],
                                  max=["max"], min=["min"], band=["n_max", "Band"],
                                  sep_arcsec=["_r"]))
        k = _r_to_arcsec(res[0], radius)
        for r in rows:
            if "sep_arcsec" in r and r["sep_arcsec"] is not None:
                r["sep_arcsec"] = round(float(r["sep_arcsec"]) * k, 1)
        rows.sort(key=lambda d: d.get("sep_arcsec") or 0)
        return rows, None
    except Exception as exc:
        return [], f"VSX: {exc}"


def _gaia_esa(coord, radius, gmax):
    """Cone search on the ESA Gaia archive (TAP)."""
    from astroquery.gaia import Gaia
    r = radius.to(u.deg).value
    q = (f"SELECT source_id, phot_g_mean_mag, bp_rp, parallax, phot_variable_flag, "
         f"DISTANCE(POINT(ra, dec), POINT({coord.ra.deg:.7f}, {coord.dec.deg:.7f})) AS dist "
         f"FROM gaiadr3.gaia_source WHERE 1 = CONTAINS(POINT(ra, dec), "
         f"CIRCLE({coord.ra.deg:.7f}, {coord.dec.deg:.7f}, {r:.6f})) "
         f"AND phot_g_mean_mag < {gmax}")
    tab = Gaia.launch_job(q).get_results()
    rows = _rows(tab, dict(source_id=["source_id", "SOURCE_ID"], gmag=["phot_g_mean_mag"],
                           bp_rp=["bp_rp"], plx=["parallax"], varflag=["phot_variable_flag"],
                           sep_arcsec=["dist"]))
    for x in rows:
        if x.get("sep_arcsec") is not None:
            x["sep_arcsec"] = round(float(x["sep_arcsec"]) * 3600, 1)
    rows.sort(key=lambda d: d.get("sep_arcsec") or 0)
    return rows


def _gaia_vizier(coord, radius, gmax):
    from .netutil import use_working_vizier, vizier
    if not use_working_vizier():
        raise RuntimeError("no VizieR mirror reachable")
    v = vizier(columns=["Source", "Gmag", "BP-RP", "Plx", "VarFlag", "_r"],
               column_filters={"Gmag": f"<{gmax}"}, row_limit=200)
    res = v.query_region(coord, radius=radius, catalog="I/355/gaiadr3")
    if not len(res):
        return None  # mirror may not carry Gaia DR3; can't tell "none" from "not served"
    rows = _rows(res[0], dict(source_id=["Source"], gmag=["Gmag"], bp_rp=["BP-RP"],
                              plx=["Plx"], varflag=["VarFlag"], sep_arcsec=["_r"]))
    k = _r_to_arcsec(res[0], radius)
    for x in rows:
        if x.get("sep_arcsec") is not None:
            x["sep_arcsec"] = round(float(x["sep_arcsec"]) * k, 1)
    rows.sort(key=lambda d: d.get("sep_arcsec") or 0)
    return rows


_GAIA_SOURCE = None


def query_gaia(coord: SkyCoord, radius=2 * TESS_PIX, gmax=19.0):
    """Gaia DR3 cone search: ESA Gaia archive first, VizieR as fallback."""
    global _GAIA_SOURCE
    errs = []
    if _GAIA_SOURCE in (None, "esa"):
        try:
            rows = _gaia_esa(coord, radius, gmax)
            _GAIA_SOURCE = "esa"
            return rows, None
        except Exception as exc:
            errs.append(f"ESA archive: {str(exc)[:80]}")
            if _GAIA_SOURCE is None:
                _GAIA_SOURCE = "vizier"
    try:
        rows = _gaia_vizier(coord, radius, gmax)
        if rows is None:
            return [], "Gaia: " + "; ".join(errs + ["VizieR returned no table"])
        return rows, None
    except Exception as exc:
        return [], "Gaia: " + "; ".join(errs + [f"VizieR: {str(exc)[:80]}"])


def query_simbad(coord: SkyCoord, radius=2 * TESS_PIX):
    try:
        from .netutil import simbad
        s = simbad()
        if s is None:
            return [], "SIMBAD: no SIMBAD mirror reachable"
        s.add_votable_fields("otype")
        tab = s.query_region(coord, radius=radius)
        if tab is None or not len(tab):
            return [], None
        rows = _rows(tab, dict(name=["main_id", "MAIN_ID"], otype=["otype", "OTYPE"]),
                     coord, ra_col="ra", dec_col="dec")
        if rows and "sep_arcsec" not in rows[0]:
            rows = _rows(tab, dict(name=["main_id", "MAIN_ID"], otype=["otype", "OTYPE"]),
                         coord, ra_col="RA", dec_col="DEC")
        return rows, None
    except Exception as exc:
        return [], f"SIMBAD: {exc}"


def query_skybot(coord: SkyCoord, epoch_mjd: float, radius=3 * u.arcmin):
    try:
        from astroquery.imcce import Skybot
        ep = Time(epoch_mjd, format="mjd")
        try:
            tab = Skybot.cone_search(coord, radius, ep, location="C57")  # TESS
        except Exception:
            tab = Skybot.cone_search(coord, radius, ep, location="500")  # geocentre
        rows = _rows(tab, dict(name=["Name"], v_mag=["V"], sep_arcsec=["centerdist"]))
        for r in rows:
            if r.get("sep_arcsec") is not None:
                r["sep_arcsec"] = round(float(r["sep_arcsec"]), 1)
        return rows, None
    except Exception as exc:
        msg = str(exc)
        if "No solar system object" in msg or "RuntimeError" in type(exc).__name__:
            return [], None
        return [], f"SkyBoT: {exc}"


def query_tns(coord: SkyCoord, radius=2 * TESS_PIX):
    """TNS API cone search. Needs a (free) TNS bot; see README."""
    bot_id, bot_name, key = (os.environ.get(k) for k in ("TNS_BOT_ID", "TNS_BOT_NAME", "TNS_API_KEY"))
    if not (bot_id and bot_name and key):
        return [], "TNS: no API credentials set (TNS_BOT_ID/TNS_BOT_NAME/TNS_API_KEY)"
    try:
        import requests
        base = os.environ.get("TNS_URL", "https://www.wis-tns.org/api/get")
        headers = {"User-Agent": 'tns_marker{"tns_id":%s,"type":"bot","name":"%s"}' % (bot_id, bot_name)}
        q = {"ra": f"{coord.ra.deg:.6f}", "dec": f"{coord.dec.deg:.6f}",
             "radius": f"{radius.to(u.arcsec).value:.1f}", "units": "arcsec"}
        r = requests.post(f"{base}/search", headers=headers,
                          data={"api_key": key, "data": json.dumps(q)}, timeout=30)
        r.raise_for_status()
        reply = r.json().get("data", {})
        reply = reply.get("reply", reply) if isinstance(reply, dict) else reply
        rows = []
        for obj in reply or []:
            name = obj.get("objname")
            row = dict(name=f"{obj.get('prefix', '')} {name}".strip())
            g = requests.post(f"{base}/object", headers=headers,
                              data={"api_key": key, "data": json.dumps({"objname": name})}, timeout=30)
            if g.ok:
                det = g.json().get("data", {})
                det = det.get("reply", det)
                row.update(type=(det.get("object_type") or {}).get("name"),
                           discoverydate=det.get("discoverydate"),
                           ra=det.get("radeg"), dec=det.get("decdeg"))
                if det.get("radeg") is not None:
                    row["sep_arcsec"] = round(coord.separation(
                        SkyCoord(det["radeg"] * u.deg, det["decdeg"] * u.deg)).arcsec, 1)
            rows.append(row)
        return rows, None
    except Exception as exc:
        return [], f"TNS: {exc}"


_TNS_CSV_CACHE = {}


def query_tns_csv(coord: SkyCoord, csv_path: str, radius=2 * TESS_PIX):
    """Match against a local TNS export (e.g. tns_public_objects.csv)."""
    try:
        import pandas as pd
        if csv_path not in _TNS_CSV_CACHE:
            df = pd.read_csv(csv_path, comment="#", skiprows=_tns_skip(csv_path))
            cols = {c.lower(): c for c in df.columns}
            rac = cols.get("ra"); decc = cols.get("declination") or cols.get("dec")
            cat = SkyCoord(df[rac].values, df[decc].values,
                           unit=(u.deg, u.deg) if np.issubdtype(df[rac].dtype, np.number) else (u.hourangle, u.deg))
            _TNS_CSV_CACHE[csv_path] = (df, cat, cols)
        df, cat, cols = _TNS_CSV_CACHE[csv_path]
        sep = coord.separation(cat)
        idx = np.where(sep < radius)[0]
        rows = []
        for i in idx[np.argsort(sep[idx])]:
            r = df.iloc[i]
            rows.append(dict(name=f"{r.get(cols.get('name_prefix', ''), '')}{r[cols['name']]}".strip(),
                             type=r.get(cols.get("type", ""), None),
                             discoverydate=r.get(cols.get("discoverydate", ""), None),
                             sep_arcsec=round(sep[i].arcsec, 1)))
        return rows, None
    except Exception as exc:
        return [], f"TNS CSV: {exc}"


def _tns_skip(path):
    with open(path) as fh:
        first = fh.readline()
    return 1 if first.startswith('"20') or first[:4].isdigit() else 0


VAR_OTYPES = ("V*", "EB", "Ro", "RR", "Ce", "dS", "gD", "BY", "RS", "Mi", "LP", "Er", "Fl",
              "CV", "No", "DN", "NL", "XB", "Ir", "Or", "TT", "Y*O", "Pu", "sr", "WU", "Al",
              "El", "EllipVar", "Eruptive", "Variable")
EXTRAGAL_TRANSIENT = ("SN", "TDE")
AGN_OTYPES = ("AGN", "QSO", "Sy", "Bla", "BLL", "Sy1", "Sy2", "SyG", "LIN")
GAL_OTYPES = ("G", "GiG", "GiC", "GiP", "BiC", "IG", "PaG", "SBG", "H2G", "EmG", "LSB", "rG", "LSG")


def crossmatch(coord: SkyCoord, epoch_mjd: float | None = None, tns_csv: str | None = None,
               use=("tns", "vsx", "simbad", "gaia", "skybot")):
    """Run all catalog queries for one position. Returns dict of results + errors."""
    out, errs = {}, []
    if "tns" in use:
        rows, e = query_tns_csv(coord, tns_csv) if tns_csv else query_tns(coord)
        out["tns"] = rows
        if e:
            errs.append(e)
    for name, fn in (("vsx", query_vsx), ("simbad", query_simbad), ("gaia", query_gaia)):
        if name in use:
            rows, e = fn(coord)
            out[name] = rows
            if e:
                errs.append(e)
    if "skybot" in use and epoch_mjd is not None:
        rows, e = query_skybot(coord, epoch_mjd)
        out["skybot"] = rows
        if e:
            errs.append(e)
    out["errors"] = errs
    return out


def verdict(xm: dict, cand: dict | None = None):
    """Turn cross-match results into a status. 'UNKNOWN*' = worth a human look."""
    cls = (cand or {}).get("class_guess", "")
    if cls.startswith("artifact"):
        return "likely artifact", ""
    if cls.startswith("moving"):
        return "likely asteroid (moving)", ""
    failed = {e.split(":")[0] for e in xm.get("errors", [])}
    if {"VSX", "SIMBAD", "Gaia"} <= failed:
        return "UNCHECKED (catalogs unreachable)", ""
    if xm.get("skybot"):
        return "known asteroid", xm["skybot"][0].get("name", "")
    if xm.get("tns"):
        t = xm["tns"][0]
        return "known transient (TNS)", f"{t.get('name')} {t.get('type') or ''}".strip()
    if xm.get("vsx"):
        v = xm["vsx"][0]
        return "known variable (VSX)", f"{v.get('name')} [{v.get('type')}]"
    for s in xm.get("simbad", []):
        ot = str(s.get("otype", ""))
        if ot in EXTRAGAL_TRANSIENT:
            return "known transient (SIMBAD)", f"{s.get('name')} [{ot}]"
        if ot in AGN_OTYPES:
            return "known AGN/QSO (SIMBAD)", f"{s.get('name')} [{ot}]"
        if any(ot.startswith(v) for v in VAR_OTYPES):
            return "known variable (SIMBAD)", f"{s.get('name')} [{ot}]"
    for g in xm.get("gaia", []):
        if str(g.get("varflag", "")).upper().startswith("VARIABLE") and (g.get("sep_arcsec") or 99) < 25:
            return "Gaia-flagged variable", f"Gaia DR3 {g.get('source_id')}"
    hosts = [s for s in xm.get("simbad", []) if str(s.get("otype", "")) in GAL_OTYPES]
    if hosts:
        return "UNKNOWN near galaxy", f"host? {hosts[0].get('name')}"
    stars = [g for g in xm.get("gaia", []) if (g.get("sep_arcsec") or 99) < 15]
    if stars:
        b = min(stars, key=lambda g: g.get("gmag") or 99)
        return "UNKNOWN on star", f"Gaia G={b.get('gmag')}"
    return "UNKNOWN (no counterpart)", ""
