"""Same-night movers scored against the known asteroids, automatically.

After any same-night search: which known asteroids were in the field at the looks' times (the local MPCORB copy first,
SkyBoT online when that is missing or stale: search.asteroids_at, the same lookup the search names its finds with),
which of them the search caught, which it missed, and which of its movers no list knows (false or new). The result
is one line for the report ("known asteroids caught: 13 of 19 to V 17.5, faintest V 17.4; 0 movers no list knows")
and the numbers by V bin, so every night with looks measures the mover search itself.

Truth is a known asteroid inside the frame (EDGE_PX from the edges) at every look and with a V magnitude; a mover
catches it when every one of its positions is within ``match_arcsec`` of where the asteroid was at that position's
time (positions between the lookup times are interpolated linearly: slow main-belt motion over an hour).
"""

from __future__ import annotations

import math

BINS = (("<15", -99.0, 15.0), ("15-16", 15.0, 16.0), ("16-17", 16.0, 17.0), ("17-17.5", 17.0, 17.5),
        ("17.5-18", 17.5, 18.0), (">18", 18.0, 99.0))
MAG_LIMIT = 17.5
MATCH_ARCSEC = 10.0        # SkyBoT's positions (the asteroid-field re-scores)
MATCH_ARCSEC_NIGHT = 20.0  # the worker's: the local MPCORB copy is two-body (worst 8" off SkyBoT), as identify's 20"
EDGE_PX = 30


def sep_arcsec(ra1, de1, ra2, de2) -> float:
    r = math.radians
    c = math.sin(r(de1)) * math.sin(r(de2)) + math.cos(r(de1)) * math.cos(r(de2)) * math.cos(r(ra1 - ra2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c)))) * 3600.0


def _positions(m: dict) -> list[dict]:
    """A mover's positions {ra, dec, jd}: a track's, or a two-look pair's ends."""
    if m.get("positions"):
        return [p for p in m["positions"] if p.get("ra") is not None]
    return [{"ra": m["ra1"], "dec": m["dec1"], "jd": m["jd1"]}, {"ra": m["ra2"], "dec": m["dec2"], "jd": m["jd2"]}]


def truth(look_jds: list[float], center: tuple, radius_deg: float, to_pixel, shape: tuple, lookup=None,
          edge_px: int = EDGE_PX) -> list[dict]:
    """The known asteroids in the frame at every look's time: {name, vmag, cls, at: [{jd, ra, dec, x, y}],
    rate_deg_day}. ``lookup(ra, dec, jd, radius_deg) -> [{name, vmag, ra, dec, class}]`` (default: search.asteroids_at);
    ``to_pixel(ra, dec) -> (x, y)``; ``shape`` (h, w)."""
    if lookup is None:
        from .search import asteroids_at as lookup
    h, w = shape
    got: dict = {}
    for jd in look_jds:
        for r in lookup(center[0], center[1], jd, radius_deg) or []:
            x, y = to_pixel(r["ra"], r["dec"])
            e = got.setdefault(r["name"], {"name": r["name"], "vmag": r.get("vmag"), "cls": r.get("class"), "at": []})
            e["at"].append({"jd": jd, "ra": float(r["ra"]), "dec": float(r["dec"]), "x": float(x), "y": float(y)})
    out = []
    for e in got.values():
        if len(e["at"]) != len(look_jds) or e["vmag"] in (None, ""):
            continue
        try:
            e["vmag"] = float(e["vmag"])
        except (TypeError, ValueError):
            continue
        if not all(edge_px < a["x"] < w - edge_px and edge_px < a["y"] < h - edge_px for a in e["at"]):
            continue
        a, b = e["at"][0], e["at"][-1]
        e["rate_deg_day"] = round(sep_arcsec(a["ra"], a["dec"], b["ra"], b["dec"]) / 3600 / (b["jd"] - a["jd"]), 3) \
            if b["jd"] > a["jd"] else None
        out.append(e)
    return sorted(out, key=lambda e: e["vmag"])


def where(e: dict, jd: float) -> tuple[float, float]:
    """A known asteroid's (ra, dec) at ``jd``, linear between (or beyond) its lookup times."""
    at = e["at"]
    if len(at) == 1:
        return at[0]["ra"], at[0]["dec"]
    k = 0
    while k < len(at) - 2 and jd > at[k + 1]["jd"]:
        k += 1
    a, b = at[k], at[k + 1]
    f = (jd - a["jd"]) / (b["jd"] - a["jd"]) if b["jd"] != a["jd"] else 0.0
    return a["ra"] + f * (b["ra"] - a["ra"]), a["dec"] + f * (b["dec"] - a["dec"])


def score(movers: list[dict], known: list[dict], match_arcsec: float = MATCH_ARCSEC, mag_limit: float = MAG_LIMIT,
          bins=BINS) -> dict:
    """{"recall": [{bin, known, caught}], "known_to_limit", "caught_to_limit", "faintest_caught", "false_movers",
    "caught": [...], "missed": [...], "false": [mover indices], "line"}. Each mover is matched to the known asteroid
    nearest along all its positions; a known one is caught once."""
    for e in known:
        e["caught_by"] = None
    for i, m in enumerate(movers):
        P = _positions(m)
        best = None
        for e in known:
            d = [sep_arcsec(p["ra"], p["dec"], *where(e, p["jd"])) for p in P]
            if P and max(d) <= match_arcsec and (best is None or sum(d) < best[0]):
                best = (sum(d), e, d)
        if best:
            m["truth"], m["truth_off_arcsec"] = best[1]["name"], [round(x, 1) for x in best[2]]
            if best[1]["caught_by"] is None:
                best[1]["caught_by"] = i
        else:
            m["truth"] = None
    rec = [{"bin": lab, "known": sum(lo <= e["vmag"] < hi for e in known),
            "caught": sum(lo <= e["vmag"] < hi and e["caught_by"] is not None for e in known)} for lab, lo, hi in bins]
    to_lim = [e for e in known if e["vmag"] < mag_limit]     # "to V 17.5": brighter than it
    caught = [e for e in known if e["caught_by"] is not None]
    faint = max(caught, key=lambda e: e["vmag"]) if caught else None
    false = [i for i, m in enumerate(movers) if not m.get("truth")]
    n_c = sum(e["caught_by"] is not None for e in to_lim)
    line = (f"known asteroids caught: {n_c} of {len(to_lim)} to V {mag_limit:g}"
            + (f" ({len(caught) - n_c} fainter too)" if len(caught) > n_c else "")
            + (f", faintest {faint['name']} V {faint['vmag']:.1f}" if faint else "")
            + f"; {len(false)} mover{'s' if len(false) != 1 else ''} no asteroid list knows")
    return {"recall": rec, "known_to_limit": len(to_lim), "caught_to_limit": n_c, "mag_limit": mag_limit,
            "faintest_caught": {"name": faint["name"], "vmag": faint["vmag"]} if faint else None,
            "false_movers": len(false), "false": false, "match_arcsec": match_arcsec,
            "caught": [{"name": e["name"], "vmag": e["vmag"], "mover": e["caught_by"]} for e in caught],
            "missed": [{"name": e["name"], "vmag": e["vmag"]} for e in to_lim if e["caught_by"] is None],
            "line": line}


def score_night(movers: list[dict], look_jds: list[float], sm, shape: tuple, lookup=None,
                match_arcsec: float = MATCH_ARCSEC_NIGHT, mag_limit: float = MAG_LIMIT) -> dict:
    """The worker's call after a night's same-night search: the field from ``sm`` (align.SkyMap of the grid the
    movers' sky positions came from) and ``shape``; known asteroids at the looks' times; the score with its line."""
    h, w = shape
    cra, cde = sm.to_sky(w / 2, h / 2)
    radius = 0.5 * math.hypot(h, w) * sm.scale_arcsec() / 3600.0 + 0.05
    known = truth(list(look_jds), (cra, cde), radius, sm.to_pixel, shape, lookup=lookup)
    out = score(movers, known, match_arcsec, mag_limit)
    out["known"] = [{k: e[k] for k in ("name", "vmag", "rate_deg_day")} | {"caught": e["caught_by"] is not None}
                    for e in known if e["vmag"] < mag_limit + 1.0]
    return out
