"""What is already known at a point the user marks on a blink page.

A saved mark holds only a position, a night and a note, so a known variable, an asteroid or a catalogued star could
sit in the list as if it were new (for example eclipsing binaries in the M 81 field). So each
saved point is looked up at once and labelled:

  VSX      known variables, novae and the like within VSX_ARCSEC (name, type, range)
  SkyBoT   known asteroids and comets at that night's time within ASTEROID_ARCSEC, with their catalogue number from
           SkyBoT itself ("(619) Triberga"; never filled in by hand)
  Gaia     the nearest catalogued star within GAIA_ARCSEC (G), or none to about G 21

Only a point none of them explains is "unknown: worth a follow-up". The position and time only are sent (no site,
no name); answers are cached in memory. Nothing is reported anywhere.

VizieR can answer with empty tables for hours, so the catalogues are kept on the rig, a square degree
at a time. The first check in a part of the sky asks VizieR as before and, behind it, fetches that square degree of
VSX and of Gaia (to G TILE_GMAG) into ``CACHE_DIR``; every later check there is answered from the rig's own copy,
at once and with no network (asteroids move, so SkyBoT is always asked). A copy is renewed after TILE_DAYS.

Gaia DR4 is asked first, at ESA's own
archive (ESA_TAP; VizieR does not carry DR4 yet). It is slower than VizieR and busy after the release (503s), so when
it does not answer the check falls back to DR3 on VizieR and says which release answered ("cat"). Square degrees
kept from DR3 are still used and renewed from DR4 behind.

A DR4 look-up can take 15-40 seconds, so DR4 and DR3 are asked at the
same time; DR4's answer is used when it comes within RACE_S, otherwise DR3's (labelled DR3, not kept in memory, so the
next check asks again). And ``prefetch`` keeps DR4 for the square degrees around the survey targets ahead of time (the
app runs it while no plan is on), so checks on our own fields are answered at once from DR4.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

VSX_ARCSEC = 10.0
ASTEROID_ARCSEC = 20.0
# a click 5" from a G 15 Gaia star must still name it: the
# blink picture's pixels are ~4.5" (2x2 superpixels of 2.24"), so a click lands up to a pixel or more off a star
GAIA_ARCSEC = 8.0
# SkyBoT lists every known body passing, however
# faint; only one bright enough to show in our frames explains a point. Fainter ones are named as passing, not as the
# answer. Comets ("C/", "P/", or SkyBoT's Comet class) are called comets.
SHOWS_VMAG = 18.0
UA = {"User-Agent": "AstroCave point check (amateur observatory)"}
VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
ESA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync?"
GAIA_TABLE = "gaiadr4.gaia_source"
GAIA_DR3 = "I/355/gaiadr3"
RACE_S = 3.0            # how long a check waits for DR4 before DR3's answer is used
PREFETCH_HALF_DEG = 1.5  # square degrees kept ahead around each survey target: our widest frame is ~3.5 x 2.3 deg
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php?"
_cache: dict = {}
_lock = threading.Lock()

CACHE_DIR = None        # set by the app (its state folder / "catalogues"); None: no copies kept (and in the tests)
TILE_DAYS = 90.0
TILE_GMAG = 18.5        # our frames show stars to about G 18: brighter than this is all a point can be
TILE_MAX = 250000       # a square degree of the Milky Way holds fewer stars than this to G 18.5
TILE_RETRY_S = 600.0
_tiles: dict = {}       # (kind, key) -> rows, the last few used
_fetching: dict = {}    # (kind, key) -> when its fetch was last started
log = logging.getLogger(__name__)


def _tile_key(ra: float, dec: float) -> tuple[int, int, float, float, float]:
    """The square degree holding a point: (band, column, centre RA, centre Dec, radius that covers it)."""
    b = int(math.floor(dec))
    c = max(math.cos(math.radians(b + 0.5)), 0.02)
    k = int(math.floor((ra % 360.0) * c))
    return b, k, (k + 0.5) / c, b + 0.5, 0.75


def _tile_path(kind: str, b: int, k: int):
    return CACHE_DIR / f"{kind}_{b:+03d}_{k:03d}.json"


def _tap(adql: str, timeout: float = 45.0) -> list[list[str]]:
    """Rows of an ESA Gaia archive query (CSV). Only its own answer counts: an error page raises, so an empty table
    really is an empty patch of sky. One more try after a 503 (the archive was busy after DR4 came out)."""
    q = ESA_TAP + urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql})
    try:
        txt = _get(q, timeout)
    except urllib.error.HTTPError as e:
        if e.code not in (502, 503, 504):
            raise
        time.sleep(3.0)
        txt = _get(q, timeout)
    lines = txt.strip().splitlines()
    if not lines or "," not in lines[0] or lines[0].lstrip().startswith("<"):
        raise ValueError("the Gaia archive did not answer with a table")
    return [ln.split(",") for ln in lines[1:] if ln.strip()]


def _gaia_dr4_near(ra: float, dec: float, arcsec: float) -> list[list[str]]:
    """[[separation ", G], ...] nearest first, from Gaia DR4."""
    return _tap(f"SELECT TOP 5 DISTANCE(POINT(ra,dec),POINT({ra:.6f},{dec:+.6f}))*3600 AS r, phot_g_mean_mag "
                f"FROM {GAIA_TABLE} WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra:.6f},{dec:+.6f},{arcsec / 3600.0:.6f})) "
                "AND phot_g_mean_mag IS NOT NULL ORDER BY r")


def _fetch_tile(kind: str, ra_c: float, dec_c: float, radius: float) -> tuple[list, str]:
    """(rows, catalogue): a square degree of VSX, or of Gaia (DR4, or DR3 when ESA's archive does not answer)."""
    if kind == "gaia":
        try:
            rows = [[round(float(r[0]), 6), round(float(r[1]), 6), round(float(r[2]), 2)]
                    for r in _tap(f"SELECT ra, dec, phot_g_mean_mag FROM {GAIA_TABLE} WHERE 1=CONTAINS(POINT(ra,dec),"
                                  f"CIRCLE({ra_c:.5f},{dec_c:+.5f},{radius:.3f})) AND phot_g_mean_mag<{TILE_GMAG}",
                                  timeout=180.0) if len(r) >= 3 and r[2].strip()]
            if rows and len(rows) < TILE_MAX:
                return rows, "DR4"
            log.info("point check: Gaia DR4 gave %d rows for a square degree: asking DR3", len(rows))
        except Exception as exc:  # noqa: BLE001 - DR3 on VizieR instead
            log.info("point check: Gaia DR4 square degree not fetched (%s): asking DR3", exc)
    if kind == "vsx":
        q = {"-source": "B/vsx/vsx", "-out": "RAJ2000,DEJ2000,Name,Type,max,min", "-out.max": 50000}
    else:
        q = {"-source": GAIA_DR3, "-out": "RA_ICRS,DE_ICRS,Gmag", "Gmag": f"<{TILE_GMAG}", "-out.max": TILE_MAX}
    q.update({"-c": f"{ra_c:.5f} {dec_c:+.5f}", "-c.rd": f"{radius:.3f}"})
    rows = []
    for ln in _get(VIZIER + urllib.parse.urlencode(q), timeout=180.0).splitlines():
        r = ln.split("\t")
        try:
            a, d = float(r[0]), float(r[1])
        except (ValueError, IndexError):
            continue
        if kind == "vsx" and len(r) >= 6:
            rows.append([a, d, r[2].strip(), r[3].strip(), r[4].strip(), r[5].strip()])
        elif kind == "gaia" and len(r) >= 3 and r[2].strip():
            rows.append([round(a, 6), round(d, 6), round(float(r[2]), 2)])
    # an empty answer is VizieR's hiccup, not an empty square degree; a full one was cut short
    if not rows or len(rows) >= (50000 if kind == "vsx" else TILE_MAX):
        raise ValueError(f"{kind}: {len(rows)} rows for a square degree: not kept")
    return rows, ("DR3" if kind == "gaia" else "VSX")


def _want_tile(kind: str, ra: float, dec: float) -> None:
    """Fetch this point's square degree in the background (once; again after TILE_RETRY_S when it failed)."""
    if CACHE_DIR is None:
        return
    b, k, ra_c, dec_c, radius = _tile_key(ra, dec)
    with _lock:
        if time.time() - _fetching.get((kind, b, k), -1e18) < TILE_RETRY_S:
            return
        _fetching[(kind, b, k)] = time.time()

    def work():
        try:
            rows, cat = _fetch_tile(kind, ra_c, dec_c, radius)
            _keep_tile(kind, b, k, rows, cat)
            log.info("point check: kept %s %s for the square degree at %.1f %+.1f (%d rows)", kind, cat, ra_c, dec_c, len(rows))
        except Exception as exc:  # noqa: BLE001 - tried again later; the online answer stands meanwhile
            log.info("point check: %s copy not fetched: %s", kind, exc)
    threading.Thread(target=work, name=f"catalogue-{kind}", daemon=True).start()


def _keep_tile(kind: str, b: int, k: int, rows: list, cat: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _tile_path(kind, b, k).with_suffix(".part")
    tmp.write_text(json.dumps({"fetched": time.time(), "cat": cat, "rows": rows}))
    tmp.replace(_tile_path(kind, b, k))
    with _lock:
        _tiles.pop((kind, b, k), None)


def _tiles_around(ra: float, dec: float, half: float) -> list[tuple[int, int, float, float, float]]:
    """Every square degree (_tile_key) touching the box of +-``half`` degrees around a point."""
    out = {}
    steps = max(2, int(math.ceil(half * 4)))
    for i in range(steps + 1):
        d = max(-89.9, min(89.9, dec - half + 2 * half * i / steps))
        c = max(math.cos(math.radians(d)), 0.02)
        span = min(half / c, 180.0)
        n = max(2, int(math.ceil(span * 4)))
        for j in range(n + 1):
            key = _tile_key((ra - span + 2 * span * j / n) % 360.0, d)
            out[key[:2]] = key
    return list(out.values())


def prefetch(fields: list[tuple[float, float]], stop=lambda: False, half: float = PREFETCH_HALF_DEG) -> dict:
    """Keep Gaia DR4 for the square degrees around each (RA deg, Dec deg) ahead of time: missing, DR3 or older than
    TILE_DAYS ones are fetched, one at a time; ``stop()`` is asked between them (a plan starting). Never raises."""
    done = {"kept": 0, "already": 0, "failed": 0, "stopped": False}
    if CACHE_DIR is None:
        return done
    seen = set()
    for ra, dec in fields:
        for b, k, ra_c, dec_c, radius in _tiles_around(ra, dec, half):
            if (b, k) in seen:
                continue
            seen.add((b, k))
            try:
                d = json.loads(_tile_path("gaia", b, k).read_text())
                if d.get("cat") == "DR4" and time.time() - (d.get("fetched") or 0) < TILE_DAYS * 86400.0:
                    done["already"] += 1
                    continue
            except (OSError, ValueError):
                pass
            if stop():
                done["stopped"] = True
                return done
            try:
                rows, cat = _fetch_tile("gaia", ra_c, dec_c, radius)
                if cat != "DR4":          # ESA did not answer: keep what we have, try again next time
                    done["failed"] += 1
                    continue
                _keep_tile("gaia", b, k, rows, cat)
                done["kept"] += 1
            except Exception as exc:  # noqa: BLE001
                done["failed"] += 1
                log.info("point check: DR4 ahead of time not fetched at %.1f %+.1f: %s", ra_c, dec_c, exc)
    return done


def _tile(kind: str, ra: float, dec: float) -> list | None:
    """This point's square degree from the rig's own copy, or None when there is none yet. An old copy is still
    used (and renewed behind); so is a Gaia copy from DR3 (renewed from DR4 behind)."""
    got = _tile_entry(kind, ra, dec)
    return None if got is None else got[1]


def _tile_entry(kind: str, ra: float, dec: float) -> tuple[float, list, str] | None:
    if CACHE_DIR is None:
        return None
    b, k, *_ = _tile_key(ra, dec)
    with _lock:
        got = _tiles.get((kind, b, k))
    if got is None:
        try:
            d = json.loads(_tile_path(kind, b, k).read_text())
        except (OSError, ValueError):
            _want_tile(kind, ra, dec)
            return None
        got = (d.get("fetched") or 0.0, d.get("rows") or [], d.get("cat") or ("DR3" if kind == "gaia" else "VSX"))
        with _lock:
            if len(_tiles) >= 6:
                _tiles.clear()
            _tiles[(kind, b, k)] = got
    if time.time() - got[0] > TILE_DAYS * 86400.0 or (kind == "gaia" and got[2] != "DR4"):
        _want_tile(kind, ra, dec)
    return got


def _near(rows: list, ra: float, dec: float, arcsec: float) -> list[tuple[float, list]]:
    lim, c = arcsec / 3600.0, math.cos(math.radians(dec))
    out = []
    for r in rows:
        dd = r[1] - dec
        if -lim <= dd <= lim:
            d = math.hypot(((r[0] - ra + 180.0) % 360.0 - 180.0) * c, dd) * 3600.0
            if d <= arcsec:
                out.append((d, r))
    return sorted(out, key=lambda z: z[0])


def _get(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace")


def _tsv(source: str, ra: float, dec: float, radius: float, cols: str) -> list[list[str]]:
    q = urllib.parse.urlencode({"-source": source, "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": radius, "-out": cols,
                                "-out.add": "_r", "-sort": "_r", "-out.max": 5})
    out = []
    for ln in _get(VIZIER + q).splitlines():
        if not ln or ln.startswith("#"):
            continue
        r = ln.split("\t")
        try:
            float(r[0])          # data rows start with the distance; the header and its dashes do not
        except ValueError:
            continue
        out.append(r)
    return out


def _hms(ra: str, dec: str) -> tuple[float, float]:
    h, m, s = (float(x) for x in ra.split())
    sign = -1.0 if dec.strip().startswith("-") else 1.0
    d, dm, ds = (abs(float(x)) for x in dec.split())
    return 15.0 * (h + m / 60 + s / 3600), sign * (d + dm / 60 + ds / 3600)


def _sep(ra1, dec1, ra2, dec2) -> float:
    return math.hypot((ra1 - ra2) * math.cos(math.radians(dec1)), dec1 - dec2) * 3600.0


def vsx(ra: float, dec: float) -> list[dict]:
    t = _tile("vsx", ra, dec)
    if t is not None:
        return [{"sep_arcsec": round(d, 1), "name": r[2], "type": r[3], "max": r[4], "min": r[5]}
                for d, r in _near(t, ra, dec, VSX_ARCSEC)]
    rows = _tsv("B/vsx/vsx", ra, dec, VSX_ARCSEC, "Name,Type,max,min")
    if not rows:   # VizieR sometimes answers with an empty table where it holds the star: ask once more
        time.sleep(1.5)
        rows = _tsv("B/vsx/vsx", ra, dec, VSX_ARCSEC, "Name,Type,max,min")
    out = []
    for r in rows:
        if len(r) >= 5:
            out.append({"sep_arcsec": round(float(r[0]), 1), "name": r[1].strip(), "type": r[2].strip(),
                        "max": r[3].strip(), "min": r[4].strip()})
    return out


def _gaia_dr4(ra: float, dec: float) -> dict | None:
    for r in _gaia_dr4_near(ra, dec, GAIA_ARCSEC):
        if len(r) >= 2 and r[1].strip():
            return {"sep_arcsec": round(float(r[0]), 1), "G": round(float(r[1]), 2), "cat": "DR4"}
    return None


def _gaia_online(ra: float, dec: float) -> dict | None:
    """The nearest Gaia star within GAIA_ARCSEC. DR4 (ESA) and DR3 (VizieR) are asked together: DR4's answer when it
    comes within RACE_S, else DR3's; DR4 failing outright means DR3's whenever it comes."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout   # noqa: PLC0415
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gaia")
    try:
        f4 = pool.submit(_gaia_dr4, ra, dec)
        f3 = pool.submit(_gaia_dr3, ra, dec)
        try:
            return f4.result(timeout=RACE_S)
        except FutureTimeout:
            log.info("point check: Gaia DR4 slower than %.0f s: DR3's answer used", RACE_S)
        except Exception as exc:  # noqa: BLE001 - DR3 below
            log.info("point check: Gaia DR4 did not answer (%s): DR3's answer used", exc)
        return f3.result()
    finally:
        pool.shutdown(wait=False)


def _gaia_dr3(ra: float, dec: float) -> dict | None:
    rows = _tsv(GAIA_DR3, ra, dec, GAIA_ARCSEC, "Gmag")
    if not rows:   # an empty table can be VizieR's hiccup (as for VSX): ask once more before "no star here"
        time.sleep(1.5)
        rows = _tsv(GAIA_DR3, ra, dec, GAIA_ARCSEC, "Gmag")
    for r in rows:
        if len(r) >= 2 and r[1].strip():
            return {"sep_arcsec": round(float(r[0]), 1), "G": round(float(r[1]), 2), "cat": "DR3"}
    return None


def gaia(ra: float, dec: float) -> dict | None:
    t = _tile_entry("gaia", ra, dec)
    if t is not None:
        near = _near(t[1], ra, dec, GAIA_ARCSEC)
        if near:
            return {"sep_arcsec": round(near[0][0], 1), "G": near[0][1][2], "cat": t[2]}
        try:   # no star to G TILE_GMAG here: a fainter one is only worth a mention, so ask once, and never fail on it
            return _gaia_online(ra, dec)
        except Exception:  # noqa: BLE001
            return None
    return _gaia_online(ra, dec)


def asteroids(ra: float, dec: float, jd: float) -> list[dict]:
    q = urllib.parse.urlencode({"-ep": f"{jd:.5f}", "-ra": ra, "-dec": dec, "-rd": round(ASTEROID_ARCSEC / 3600 * 3, 4),
                                "-mime": "json", "-output": "object", "-loc": "500", "-filter": "0", "-objFilter": "111",
                                "-from": "AstroCave"})
    txt = _get(SKYBOT + q)
    rows = json.loads(txt) if txt.strip().startswith("[") else []
    out = []
    for r in rows:
        try:
            a_ra, a_dec = _hms(r["RA (hms)"], r["DEC (dms)"])
        except (KeyError, ValueError):
            continue
        d = _sep(ra, dec, a_ra, a_dec)
        if d <= ASTEROID_ARCSEC:
            num = r.get("Num")
            name = f"({num}) {r['Name']}" if isinstance(num, int) or (isinstance(num, str) and num.isdigit()) else r["Name"]
            cls = str(r.get("Class") or "")
            comet = "comet" in cls.lower() or str(r.get("Name", "")).startswith(("C/", "P/", "D/", "I/")) or "/" in str(r.get("Name", ""))[:3]
            out.append({"name": name, "class": cls, "vmag": r.get("VMag (mag)"), "sep_arcsec": round(d, 1),
                        "kind": "comet" if comet else "asteroid"})
    return sorted(out, key=lambda a: a["sep_arcsec"])


def check(ra: float, dec: float, jd: float | None = None) -> dict:
    """{"vsx": [...], "asteroids": [...] | None (no time given), "gaia": {...} | None, "verdict", "label", "failed": [...]}"""
    key = (round(ra, 5), round(dec, 5), round(jd, 3) if jd else None)
    with _lock:
        if key in _cache:
            return _cache[key]
    failed = []
    try:
        v = vsx(ra, dec)
    except Exception:  # noqa: BLE001 - a catalogue that does not answer is said, not hidden
        v, failed = [], failed + ["VSX"]
    try:
        g = gaia(ra, dec)
    except Exception:  # noqa: BLE001
        g, failed = None, failed + ["Gaia"]
    a = None
    if jd:
        try:
            a = asteroids(ra, dec, jd)
        except Exception:  # noqa: BLE001
            a, failed = None, failed + ["SkyBoT"]
    def _bright(x):
        try:
            return float(x.get("vmag")) <= SHOWS_VMAG
        except (TypeError, ValueError):
            return False
    shows = [x for x in (a or []) if _bright(x)]
    faint = [x for x in (a or []) if not _bright(x)]
    if shows:
        x = shows[0]
        verdict, label = "asteroid", f"{x.get('kind', 'asteroid')} {x['name']}, V {x['vmag']}, {x['sep_arcsec']}″ away"
    elif v:
        x = v[0]
        verdict, label = "variable", f"known variable {x['name']} ({x['type']}, {x['max']}–{x['min']}), {x['sep_arcsec']}″ away"
    elif g and g["G"] <= SHOWS_VMAG:
        verdict, label = "star", f"a catalogued star (Gaia {g.get('cat', '')} G {g['G']}) {g['sep_arcsec']}″ away: a known star, not a new object"
    elif g:
        # a star far too faint (e.g. G 21) must not be labelled "a known star": a star far too faint for our frames cannot be
        # what the user sees there
        verdict, label = "unknown", (f"only a very faint catalogued star (Gaia {g.get('cat', '')} G {g['G']}) {g['sep_arcsec']}″ away, too faint "
                                     "to show in our frames: if you see something here, it is not this star; unknown, "
                                     "worth a follow-up")
    elif failed:
        verdict, label = "unchecked", "could not be checked (" + ", ".join(failed) + " did not answer): try again"
    else:
        verdict, label = "unknown", "no variable, asteroid or catalogued star here: unknown, worth a follow-up"
    if not jd and verdict in ("unknown", "star"):
        label += " (asteroids not checked: no night time)"
    if faint and verdict != "asteroid":
        x = faint[0]
        label += (f"; also a faint {x.get('kind', 'asteroid')} {x['name']} passes {x['sep_arcsec']}″ away (V {x['vmag']}), "
                  "too faint to be what you see")
    out = {"vsx": v, "asteroids": a, "gaia": g, "verdict": verdict, "label": label, "failed": failed,
           "checked_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    if not failed and (g or {}).get("cat") != "DR3":   # a DR3 stand-in: the next check asks DR4 again
        with _lock:
            if len(_cache) > 500:
                _cache.clear()
            _cache[key] = out
    return out
