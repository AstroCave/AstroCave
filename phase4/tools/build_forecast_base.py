"""Build the forecast map's North America base (static/forecast/na_relief.png and na_outlines.json).

Source: Natural Earth (https://www.naturalearthdata.com), public domain. Download into one folder:
  SR_50M.zip (1:50m shaded relief), ne_50m_coastline, ne_50m_admin_0_boundary_lines_land,
  ne_50m_admin_1_states_provinces_lines, ne_50m_lakes (as GeoJSON), ne_10m_populated_places_simple (GeoJSON).
Then: python3 build_forecast_base.py FOLDER
The relief is cropped to the map's box (20-60 N, 130-50 W) at 30 px per degree; outlines are clipped to the same
box; towns are the populated places of 150 000 people or more. Downloads are read as data only.
"""
import json, sys, zipfile
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
D = Path(sys.argv[1]).expanduser()                  # the downloaded Natural Earth files
OUT = Path(__file__).resolve().parents[1] / "acave_api" / "static" / "forecast"
LAT0, LAT1, LON0, LON1 = 20, 60, -130, -50          # forecastmap.NA_BOX
PX = 30                                            # pixels per degree for the relief (2100 x 1200)
with zipfile.ZipFile(D / "SR_50M.zip") as z:
    for n in ("SR_50M.tif", "SR_50M.tfw"):
        (D / n).write_bytes(z.read(n))
a, _, _, e, c, f = [float(v) for v in (D / "SR_50M.tfw").read_text().split()]
im = Image.open(D / "SR_50M.tif")
box = (round((LON0 - c) / a), round((LAT1 - f) / e), round((LON1 - c) / a), round((LAT0 - f) / e))
rel = im.crop(box).convert("L").resize(((LON1 - LON0) * PX, (LAT1 - LAT0) * PX), Image.BICUBIC)
rel.save(OUT / "na_relief.png", optimize=True)
G0, G1, L0, L1 = LON0 - 1, LON1 + 1, LAT0 - 1, LAT1 + 1
inside = lambda x, y: G0 <= x <= G1 and L0 <= y <= L1
def lines(g):
    t, cc = g["type"], g["coordinates"]
    return [cc] if t == "LineString" else cc if t == "MultiLineString" else [r for p in ([cc] if t == "Polygon" else cc if t == "MultiPolygon" else []) for r in p]
def clip(line):
    out, run = [], []
    for i, (x, y) in enumerate(line):
        if inside(x, y) or (i + 1 < len(line) and inside(*line[i + 1][:2])) or (i > 0 and inside(*line[i - 1][:2])):
            run.append([round(x, 3), round(y, 3)])
        elif run:
            out.append(run); run = []
    if run: out.append(run)
    return [r for r in out if len(r) > 1]
res = {"box": [LAT0, LAT1, LON0, LON1], "coast": [], "borders": [], "states": [], "lakes": [], "towns": []}
for key, name in (("coast", "ne_50m_coastline"), ("borders", "ne_50m_admin_0_boundary_lines_land"),
                  ("states", "ne_50m_admin_1_states_provinces_lines"), ("lakes", "ne_50m_lakes")):
    for ft in json.loads((D / f"{name}.geojson").read_text())["features"]:
        for ln in lines(ft["geometry"] or {"type": "", "coordinates": []}):
            res[key].extend(clip(ln))
for ft in json.loads((D / "ne_10m_populated_places_simple.geojson").read_text())["features"]:
    x, y = ft["geometry"]["coordinates"][:2]; p = ft["properties"]
    if inside(x, y) and (p.get("pop_max") or 0) >= 150000:
        res["towns"].append({"name": str(p.get("name"))[:40], "lon": round(x, 3), "lat": round(y, 3), "pop": int(p.get("pop_max") or 0)})
(OUT / "na_outlines.json").write_text(json.dumps(res, separators=(",", ":")))
for n in ("SR_50M.tif", "SR_50M.tfw"):
    (D / n).unlink()
print(rel.size, {k: len(v) for k, v in res.items() if k != "box"}, [f"{p.name} {p.stat().st_size/1e6:.2f} MB" for p in OUT.iterdir()])
