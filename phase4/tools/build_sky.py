"""Build AstroCave's sky catalogue and map data from open sources (run on a dev machine, output committed).

Sources (download into SRC first; see README "Sky data"):
  OpenNGC (CC-BY-SA-4.0, Mattia Verga): NGC.csv, addendum.csv
      https://github.com/mattiaverga/OpenNGC  -> database_files/
  d3-celestial (BSD-3-Clause, Olaf Frohn): stars.6.json, starnames.json, constellations.lines.json,
      constellations.json, mw.json  https://github.com/ofrohn/d3-celestial -> data/

Writes:
  acave_api/data/catalog.json   searchable objects: deep sky (NGC/IC/Messier/addendum) + named stars
  acave_api/static/sky/stars.json   [[ra_deg, dec_deg, mag, b-v, label], ...] to magnitude 6
  acave_api/static/sky/lines.json   constellation stick figures: [[[ra, dec], ...], ...]
  acave_api/static/sky/labels.json  [[name, ra_deg, dec_deg], ...]
  acave_api/static/sky/mw.json      Milky Way outlines [[level 1-5, [[ra, dec], ...]], ...]

Usage: python3 tools/build_sky.py SRC_DIR
       python3 tools/build_sky.py --more OPENNGC_DIR   only add/refresh each deep-sky object's "more" fields
                                                       in catalog.json; nothing else changes
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "acave_api"
TYPES = {"G": "galaxy", "GPair": "galaxy pair", "GTrpl": "galaxy triplet", "GGroup": "galaxy group",
         "OCl": "open cluster", "GCl": "globular cluster", "Cl+N": "cluster + nebula", "HII": "HII region",
         "EmN": "emission nebula", "RfN": "reflection nebula", "Neb": "nebula", "PN": "planetary nebula",
         "SNR": "supernova remnant", "DrkN": "dark nebula", "**": "double star", "*Ass": "stellar association",
         "Nova": "nova", "Other": "asterism or other"}
SKIP = {"Dup", "NonEx", "*"}


def hms(s: str) -> float:
    h, m, sec = (float(x) for x in s.split(":"))
    return h + m / 60 + sec / 3600


def dms(s: str) -> float:
    sign = -1 if s.strip().startswith("-") else 1
    d, m, sec = (abs(float(x)) for x in s.split(":"))
    return sign * (d + m / 60 + sec / 3600)


def pretty(name: str) -> str:
    """NGC0224 -> NGC 224, IC0434 -> IC 434, Mel022 -> Mel 22, B033 -> B 33, M040 -> M 40."""
    m = re.fullmatch(r"([A-Za-z]+)0*(\d+)(.*)", name)
    return f"{m.group(1)} {m.group(2)}{m.group(3)}" if m else name


def _num(r: dict, col: str) -> float | None:
    try:
        return float(r.get(col) or "")
    except ValueError:
        return None


def more_fields(r: dict) -> dict:
    """The object panel's extra lines (planetarium-style detail): magnitudes, surface
    brightness, B-V, galaxy type, parallax (-> distance), radial velocity, redshift, central star, other names,
    and OpenNGC's notes. Only the fields an object has are kept."""
    b, v = _num(r, "B-Mag"), _num(r, "V-Mag")
    m = {"bmag": b, "vmag": v, "bv": round(b - v, 2) if b is not None and v is not None else None,
         "sb": _num(r, "SurfBr"), "hubble": (r.get("Hubble") or "").strip() or None, "pax": _num(r, "Pax"),
         "radvel": _num(r, "RadVel"), "z": _num(r, "Redshift"),
         "cstar": ", ".join(x.strip() for x in (r.get("Cstar Names") or "").split(",") if x.strip()) or None,
         "cstar_v": _num(r, "Cstar V-Mag"),
         "ids": [x.strip() for x in (r.get("Identifiers") or "").split(",") if x.strip()][:12] or None,
         "notes": (r.get("OpenNGC notes") or "").strip() or None}
    return {k: v for k, v in m.items() if v is not None}


def deep_sky(src: Path) -> list[dict]:
    out, dup_aliases = [], []
    for fname in ("NGC.csv", "addendum.csv"):
        with open(src / fname, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter=";"):
                if r["Type"] == "Dup" and r.get("M") and r["Name"].startswith("M"):
                    dup_aliases.append((pretty(r["Name"]), int(r["M"])))  # M102 = M101 in OpenNGC
                    continue
                if r["Type"] in SKIP or not r["RA"] or not r["Dec"]:
                    continue
                names = [pretty(r["Name"])]
                if r.get("M"):
                    names.insert(0, f"M {int(r['M'])}")
                for col, pre in (("NGC", "NGC"), ("IC", "IC")):
                    for n in filter(None, (r.get(col) or "").split(",")):
                        names.append(f"{pre} {n.lstrip('0')}")
                names = list(dict.fromkeys(names))
                common = [c.strip() for c in (r.get("Common names") or "").split(",") if c.strip()]
                mag = r.get("V-Mag") or r.get("B-Mag")
                out.append({
                    "id": names[0].replace(" ", ""), "name": names[0], "aliases": names[1:], "common": common,
                    "type": TYPES.get(r["Type"], r["Type"]), "ra": round(hms(r["RA"]), 6), "dec": round(dms(r["Dec"]), 5),
                    "mag": round(float(mag), 1) if mag else None,
                    "size": round(float(r["MajAx"]), 1) if r.get("MajAx") else None, "con": r.get("Const") or "",
                    "minor": round(float(r["MinAx"]), 1) if r.get("MinAx") else None,
                    "pa": int(float(r["PosAng"])) if r.get("PosAng") else None,
                })
                more = more_fields(r)
                if more:
                    out[-1]["more"] = more
    by_m = {o["name"]: o for o in out if o["name"].startswith("M ")}
    for alias, target in dup_aliases:
        if f"M {target}" in by_m:
            by_m[f"M {target}"]["aliases"].append(alias)
    return out


def stars(src: Path) -> tuple[list, list[dict]]:
    data = json.loads((src / "stars.6.json").read_text())
    names = json.loads((src / "starnames.json").read_text())
    compact, named = [], []
    for f in data["features"]:
        lon, lat = f["geometry"]["coordinates"]
        ra_deg = lon % 360.0
        mag = f["properties"]["mag"]
        try:
            bv = float(f["properties"].get("bv") or 0.6)
        except ValueError:
            bv = 0.6
        n = names.get(str(f["id"]), {})
        desig = " ".join(x for x in (n.get("desig") or n.get("bayer") or n.get("flam") or "", n.get("c", "")) if x)
        label = " · ".join(x for x in (n.get("name", ""), desig) if x) or n.get("hd", "") or f"HIP {f['id']}"
        compact.append([round(ra_deg, 3), round(lat, 3), round(mag, 2), round(bv, 2), label.replace("\u2009", " ")])
        label = n.get("name") or ""
        desig = f"{n.get('desig', '')} {n.get('c', '')}".strip()
        if label:
            out = {"id": label.replace(" ", ""), "name": label, "aliases": [a for a in (desig, n.get("hd", ""),
                   n.get("hip", "")) if a], "common": [], "type": "star", "ra": round(ra_deg / 15.0, 6),
                   "dec": round(lat, 5), "mag": round(mag, 2), "size": None, "con": n.get("c", "")}
            named.append(out)
    return compact, named


def lines(src: Path) -> tuple[list, list]:
    ln = json.loads((src / "constellations.lines.json").read_text())
    polys = [[[round(lo % 360.0, 3), round(la, 3)] for lo, la in seg]
             for f in ln["features"] for seg in f["geometry"]["coordinates"]]
    cn = json.loads((src / "constellations.json").read_text())
    labels = [[f["properties"]["name"], round(f["geometry"]["coordinates"][0] % 360.0, 2),
               round(f["geometry"]["coordinates"][1], 2)] for f in cn["features"]]
    return polys, labels


def milky_way(src: Path) -> list:
    """[[level, [[ra, dec], ...]], ...]: d3-celestial's Milky Way brightness outlines (ol1 faint .. ol5 bright)."""
    data = json.loads((src / "mw.json").read_text())
    out = []
    for f in data["features"]:
        level = int(str(f["id"]).lstrip("ol") or 1)
        for poly in f["geometry"]["coordinates"]:
            for ring in poly[:1]:  # outer rings only
                pts, last = [], None
                for lo, la in ring:
                    q = [round(lo % 360.0, 1), round(la, 1)]
                    if q != last:
                        pts.append(q)
                    last = q
                if len(pts) > 3:
                    out.append([level, pts])
    return out


def main(src: Path) -> None:
    dso = deep_sky(src)
    star_list, named = stars(src)
    polys, labels = lines(src)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "static" / "sky").mkdir(parents=True, exist_ok=True)
    (HERE / "data" / "catalog.json").write_text(json.dumps(dso + named, separators=(",", ":"), ensure_ascii=False))
    (HERE / "static" / "sky" / "stars.json").write_text(json.dumps(star_list, separators=(",", ":")))
    (HERE / "static" / "sky" / "lines.json").write_text(json.dumps(polys, separators=(",", ":")))
    (HERE / "static" / "sky" / "mw.json").write_text(json.dumps(milky_way(src), separators=(",", ":")))
    (HERE / "static" / "sky" / "labels.json").write_text(json.dumps(labels, separators=(",", ":"), ensure_ascii=False))
    print(f"{len(dso)} deep-sky objects ({sum(1 for o in dso if o['name'].startswith('M '))} Messier), "
          f"{len(named)} named stars, {len(star_list)} map stars, {len(polys)} constellation lines")


def merge_more(src: Path) -> None:
    path = HERE / "data" / "catalog.json"
    cat = json.loads(path.read_text())
    more = {o["id"]: o["more"] for o in deep_sky(src) if "more" in o}
    n = 0
    for o in cat:
        if o["id"] in more:
            o["more"] = more[o["id"]]
            n += 1
    path.write_text(json.dumps(cat, separators=(",", ":"), ensure_ascii=False))
    print(f"{n} of {len(cat)} objects have extra fields")


if __name__ == "__main__":
    if sys.argv[1] == "--more":
        merge_more(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]))
