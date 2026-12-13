"""Colour calibration through the filter that was really in front of the camera.

SPCC calibrates star colours against Gaia spectra through the camera's R, G and B curves. The PixInsight script
uses the colour sensor's R/G/B "UV/IR-cut" curves (pi/spcc_user_all.json) whatever filter took the lights. Through
a narrow multi-band filter each colour only sees the filter's passbands, so the plain curves are wrong: the colour
fit is poor or follows the background. Here each channel's curve is the sensor's own R/G/B curve times the
filter's transmission, so SPCC integrates the Gaia spectra over what each pixel really saw.

Filter curves (2 nm steps, 352-748 nm), by name:
* filter_curves.json beside this file: modelled curves made from published passband numbers only (flat tops,
  linear edges): "Triband" (bands 422-447, 481-508 and 648-679 nm, 92 %) and "UVIR" (98 % over 420-685 nm).
* filter_curves.json in the companion's settings folder (or the file ACAVE_FILTER_CURVES names): the owner's own
  measured curves, same format; an entry there replaces the modelled one of the same name.
A filter not listed (Raw, an unknown name) keeps the plain curves: nothing changes for it.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# FILTER header (letters/digits only, lower case) -> the curve set
ALIASES = {"antt": "Triband", "triband": "Triband", "tribandrgb": "Triband", "tribandrgbultra": "Triband",
           "tribandrgbultraii": "Triband",
           "lpro": "LPS", "lps": "LPS",
           "uvir": "UVIR", "uvircut": "UVIR", "l": "UVIR", "lum": "UVIR", "luminance": "UVIR"}


def fnorm(v) -> str:
    return "".join(ch for ch in str(v or "").lower() if ch.isalnum())


# Which curve sets are used by default (validated on real stacks, same script, curves only):
# * Triband ON: the colour fit's scatter fell 0.274 -> 0.204; red R/G slope 2.58 -> 1.42, offset -0.72 -> -0.01.
#   (Blue stays uncorrelated through the narrow bands with either set; white balance moved < 1 %.)
# * UVIR OFF: scatter 0.087 -> 0.090 and blue sigma 0.068 -> 0.090 (worse): the curve is only a model, and its
#   420 nm edge drops blue that the sensor's own UV/IR-cut curve keeps.
# * LPS (light-pollution broadband) OFF until tested on a real stack; --spcc-curves on uses any known set anyway.
ENABLED = {"Triband"}


def key_for(filter_header, force: bool = False) -> str:
    """The curve set for a light's FILTER header, or "" (keep the plain curves). force: any known set (tests, lab)."""
    k = ALIASES.get(fnorm(filter_header), "")
    return k if (force or k in ENABLED) else ""


def _settings_dir() -> Path:
    if os.environ.get("ACAVE_PROCESSING_HOME"):
        return Path(os.environ["ACAVE_PROCESSING_HOME"]).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "AstroCave Processing"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "astrocave-processing"


def _entries(path: Path) -> dict:
    """{name: (display name, [(nm, transmission), ...])} from one curve file; entries may be a bare list."""
    out = {}
    for k, v in json.loads(path.read_text()).items():
        if k.startswith("_"):
            continue
        name, pts = (v.get("name", k), v["curve"]) if isinstance(v, dict) else (k, v)
        out[k] = (name, [(float(a), float(b)) for a, b in pts])
    return out


def load_curves(table: Path | None = None) -> dict:
    """The modelled curves beside this file, then the owner's own file on top (unless a table is given)."""
    if table is not None:
        return _entries(table)
    cur = _entries(HERE / "filter_curves.json")
    own = os.environ.get("ACAVE_FILTER_CURVES")
    own_path = Path(own).expanduser() if own else _settings_dir() / "filter_curves.json"
    if own != "" and own_path.is_file():
        cur.update(_entries(own_path))
    return cur


def _pairs(s: str) -> list[tuple[float, float]]:
    v = [float(x) for x in str(s).split(",") if x.strip()]
    return list(zip(v[0::2], v[1::2]))


def _interp(x: float, pts: list[tuple[float, float]]) -> float:
    if x <= pts[0][0] or x >= pts[-1][0]:
        return 0.0                      # outside the curve's range: treated as blocked
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0
    return 0.0


def curves_for(filter_header, user_settings: Path | None = None, table: Path | None = None,
               force: bool = False) -> dict:
    """SPCC settings to override for this filter: {redFilterTrCurve, redFilterName, ... , "filter": key} or {}."""
    key = key_for(filter_header, force)
    if not key:
        return {}
    curves = load_curves(table)
    if key not in curves:
        return {}
    cur = json.loads((user_settings or HERE / "pi" / "spcc_user_all.json").read_text())
    fname, filt = curves[key]
    out = {"filter": key}
    for ch in ("red", "green", "blue"):
        sensor = _pairs(cur[f"{ch}FilterTrCurve"])
        prod = [(w, round(t * _interp(w, filt), 4)) for w, t in sensor]
        if max(t for _, t in prod) <= 0.01:
            # this channel sees almost nothing through the filter (a triband's red sees Ha/SII, green Hb/OIII,
            # blue the 422-447 band, so none of them). A zero curve would break SPCC, so keep the sensor's own
            continue
        out[f"{ch}FilterTrCurve"] = ",".join(f"{w:g},{t:g}" for w, t in prod)
        out[f"{ch}FilterName"] = f"{cur.get(f'{ch}FilterName', ch)} x {fname}"
    return out
