"""Plate solving with the ASTAP command-line solver.

``astap_cli -f IMAGE [-ra HOURS -spd DEG -r RADIUS] -fov HEIGHT_DEG -z N -d DBDIR -o BASE``
writes BASE.ini with key=value lines (PLTSOLVD=T, CRVAL1/2, CDELT1/2, CROTA1/2, WARNING, ERROR).
Option names are from the astap_cli usage text (Linux aarch64 build, 2026-09).

ASTAP needs the field height to within roughly 10-20%. It comes, in order, from: an explicit --fov;
an explicitly chosen setup or focal length; the image's own FITS header; the configured default
setup. ``-fov 0`` lets ASTAP read the header itself or sweep 9.5 -> 0.7 deg (slow but finds any field);
a solve with a field AstroCave only assumed is retried that way once, so images from any equipment solve.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import OpticsCfg, SolverCfg
from .errors import NotInstalled, SolveFailed, Timeout

log = logging.getLogger(__name__)


@dataclass
class Solution:
    ra_deg: float
    dec_deg: float
    scale_arcsec_px: float
    rotation_deg: float
    warning: str = ""
    field_deg: float | None = None       # measured: image height x scale
    fov_used_deg: float | None = None    # what ASTAP was given (0 = ASTAP worked it out)
    fov_source: str = ""
    cd: tuple[float, float, float, float] | None = None   # CD1_1, CD1_2, CD2_1, CD2_2: which way north and east lie

    def as_dict(self) -> dict:
        h = self.ra_deg / 15.0
        out = {"solved": True, "ra_deg": round(self.ra_deg, 6), "dec_deg": round(self.dec_deg, 6),
               "ra_hms": _sexa(h, 24), "dec_dms": _sexa(self.dec_deg, 90, signed=True),
               "scale_arcsec_px": round(self.scale_arcsec_px, 4), "rotation_deg": round(self.rotation_deg, 2)}
        if self.field_deg is not None:
            out["field_height_deg"] = round(self.field_deg, 3)
        if self.fov_source:
            out["fov_given_deg"] = round(self.fov_used_deg or 0.0, 3)
            out["fov_source"] = self.fov_source
        if self.warning:
            out["warning"] = self.warning
        if self.cd is not None:
            out["cd"] = [round(v, 10) for v in self.cd]
        return out


def _sexa(v: float, _range: int, signed: bool = False) -> str:
    sign = "-" if v < 0 else ("+" if signed else "")
    v = abs(v)
    d = int(v)
    m = int((v - d) * 60)
    s = (v - d - m / 60) * 3600
    return f"{sign}{d:02d}:{m:02d}:{s:05.2f}"


def parse_ini(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        k, v = (x.strip() for x in line.split("=", 1))
        k = k.upper()
        if k not in ("WARNING", "ERROR") and " /" in v:   # FITS-style trailing comment
            v = v.split(" /", 1)[0].strip()
        out[k] = v.strip("'").strip()
    return out


def solution_from_ini(text: str) -> Solution:
    kv = parse_ini(text)
    if kv.get("PLTSOLVD", "F").upper() != "T":
        raise SolveFailed(kv.get("ERROR") or kv.get("WARNING") or "no solution found")
    try:
        ra, dec = float(kv["CRVAL1"]), float(kv["CRVAL2"])
        cdelt = abs(float(kv.get("CDELT2", kv.get("CDELT1", "nan"))))
        rot = float(kv.get("CROTA2", kv.get("CROTA1", "0")))
    except (KeyError, ValueError) as exc:
        raise SolveFailed(f"ASTAP reported a solution but the result is incomplete: {exc}") from exc
    try:
        field = 2 * float(kv["CRPIX2"]) * cdelt   # reference pixel is the image centre
    except (KeyError, ValueError):
        field = None
    return Solution(ra % 360.0, dec, cdelt * 3600.0, rot, kv.get("WARNING", ""), field, cd=_cd(kv, rot))


def _cd(kv: dict[str, str], rot: float) -> tuple[float, float, float, float] | None:
    """The solution's CD matrix (degrees per pixel: east, north from x, y), else built from CDELT and CROTA2: it says
    which way north and east point in the picture, mirror included (CROTA2 alone does not)."""
    try:
        return tuple(float(kv[k]) for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"))  # type: ignore[return-value]
    except (KeyError, ValueError):
        pass
    try:
        d1, d2 = float(kv["CDELT1"]), float(kv["CDELT2"])
    except (KeyError, ValueError):
        return None
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    return d1 * c, -d2 * s, d1 * s, d2 * c


FITS_SUFFIXES = {".fits", ".fit", ".fts"}


def read_fits_header(path: Path, max_blocks: int = 64) -> dict[str, str] | None:
    """Primary-HDU keywords of a FITS file (2880-byte blocks of 80-character cards), or None if not FITS."""
    try:
        with path.open("rb") as f:
            if not f.read(9).startswith(b"SIMPLE"):
                return None
            f.seek(0)
            cards: dict[str, str] = {}
            for _ in range(max_blocks):
                block = f.read(2880)
                if not block:
                    break
                for i in range(0, len(block), 80):
                    card = block[i:i + 80].decode("ascii", errors="replace")
                    key = card[:8].strip()
                    if key == "END":
                        return cards
                    if card[8:10] == "= ":
                        val = card[10:]
                        if val.lstrip().startswith("'"):
                            val = val.strip()[1:].split("'", 1)[0]
                        else:
                            val = val.split("/", 1)[0]
                        cards.setdefault(key, val.strip())
            return cards
    except OSError:
        return None


def _num(hdr: dict[str, str], *keys: str) -> float | None:
    for k in keys:
        try:
            v = float(hdr[k])
        except (KeyError, ValueError):
            continue
        if math.isfinite(v) and v != 0:
            return v
    return None


def header_fov(hdr: dict[str, str]) -> tuple[float, str] | None:
    """Field height from the header: a recorded scale, or FOCALLEN with the (binned) pixel size."""
    height = _num(hdr, "NAXIS2")
    if not height:
        return None
    scale = _num(hdr, "CDELT2")
    if scale is not None:
        fov, how = abs(scale) * height, "CDELT2"
    elif (arcsec := _num(hdr, "PIXSCALE", "SCALE")) is not None:
        fov, how = abs(arcsec) * height / 3600, "pixel scale"
    else:
        focal, pix = _num(hdr, "FOCALLEN"), _num(hdr, "YPIXSZ", "XPIXSZ")
        if not (focal and pix and focal > 0 and pix > 0):
            return None
        # XPIXSZ/YPIXSZ include binning (the usual convention among capture programs)
        fov, how = math.degrees(height * pix * 1e-3 / focal), f"FOCALLEN {focal:g} mm, pixel {pix:g} um"
    return (fov, how) if 0.01 <= fov <= 60 else None


def sensor_height_mm(hdr: dict[str, str]) -> float | None:
    """The imaged height in mm: rows times the (binned) pixel size, from the frame's own header."""
    rows, pix = _num(hdr, "NAXIS2"), _num(hdr, "YPIXSZ", "XPIXSZ")
    return rows * pix / 1000.0 if rows and pix and rows > 0 and pix > 0 else None


def choose_fov(cfg: SolverCfg, image: Path, fov: float | None = None, setup: str | None = None,
               focal_length_mm: float | None = None) -> tuple[float, str, bool]:
    """(field height for -fov, where it came from, whether the user gave it explicitly)."""
    if fov is not None:
        if fov < 0:
            raise SolveFailed("--fov must be >= 0 (0 = let ASTAP work it out)")
        return fov, ("astap (header or search)" if fov == 0 else "--fov"), True
    if setup or focal_length_mm:
        o = cfg.optics(setup)
        source = f"setup {setup or cfg.setup}"
        if focal_length_mm:
            # The frame says how tall the sensor is (rows x binned pixel size): the configured setup may be
            # another camera's (a large sensor solved with a small sensor's height gets a third of the field).
            height_mm = sensor_height_mm(read_fits_header(image) or {}) or o.sensor_height_mm
            o = OpticsCfg(focal_length_mm, height_mm, 0.0)
            source = f"{focal_length_mm:g} mm focal length"
        f = o.fov()
        if f is None:
            raise SolveFailed(f"setup {setup or cfg.setup!r} has no sensor_height_mm to go with the focal length")
        # a focal length handed over by the caller (remembered, maybe for another scope) is a hint: when it
        # does not solve, ASTAP searches for the scale itself
        return f, source, not focal_length_mm
    hdr = read_fits_header(image)
    if hdr and (hf := header_fov(hdr)):
        return hf[0], f"image header ({hf[1]})", False
    return cfg.fov_deg(), f"setup {cfg.setup} (default)", False


DOWNSAMPLE_TARGET_ARCSEC = 9.0   # the pixel scale a downsampled frame is solved at (measured on pier1)


def auto_downsample(fov_deg: float, height_px: float | None) -> int:
    """The -z for a frame: its pixel scale brought to about 9"/px (1-4); 0 (ASTAP chooses) when it is unknown."""
    if not fov_deg or not height_px:
        return 0
    scale = fov_deg * 3600.0 / float(height_px)
    return max(1, min(4, round(DOWNSAMPLE_TARGET_ARCSEC / scale)))


def build_command(cfg: SolverCfg, image: Path, out_base: Path, ra_deg: float | None = None,
                  dec_deg: float | None = None, radius_deg: float | None = None,
                  fov_deg: float | None = None) -> list[str]:
    fov = cfg.fov_deg() if fov_deg is None else fov_deg
    z = cfg.downsample
    if not z and fov:   # "0 = let ASTAP choose" chose wrongly: work it out from the frame's scale
        hdr = read_fits_header(image) or {}
        z = auto_downsample(fov, _num(hdr, "NAXIS2"))
    cmd = [cfg.astap, "-f", str(image), "-fov", f"{fov:.3f}", "-z", str(z),
           "-d", cfg.database_dir, "-o", str(out_base)]
    if ra_deg is not None and dec_deg is not None:
        cmd += ["-ra", f"{(ra_deg % 360.0) / 15.0:.6f}", "-spd", f"{dec_deg + 90.0:.6f}",
                "-r", f"{radius_deg or cfg.search_radius_deg:g}"]
    else:
        cmd += ["-r", "180"]   # blind solve
    return cmd


def solve(cfg: SolverCfg, image: Path, ra_deg: float | None = None, dec_deg: float | None = None,
          radius_deg: float | None = None, fov: float | None = None, setup: str | None = None,
          focal_length_mm: float | None = None) -> Solution:
    if not (Path(cfg.astap).exists() or shutil.which(cfg.astap)):
        raise NotInstalled(f"{cfg.astap} not found; run phase3/install-astap.sh")
    if not image.is_file():
        raise SolveFailed(f"no such image: {image}")
    if dec_deg is not None and not -90 <= dec_deg <= 90:
        raise SolveFailed("dec must be within -90..90")
    fov_deg, source, explicit = choose_fov(cfg, image, fov, setup, focal_length_mm)
    try:
        sol = _run(cfg, image, ra_deg, dec_deg, radius_deg, fov_deg)
    except SolveFailed as first:
        if explicit or fov_deg == 0:
            raise
        log.info("no solution with a %.3f deg field (%s); retrying with ASTAP's own field search", fov_deg, source)
        try:
            sol = _run(cfg, image, ra_deg, dec_deg, radius_deg, 0.0)
        except SolveFailed as second:
            raise SolveFailed(f"{first} (field {fov_deg:.3f} deg from {source}); "
                              f"also with ASTAP's field search: {second}") from second
        fov_deg, source = 0.0, f"astap search (the {fov_deg:.3f} deg field from {source} did not solve)"
    sol.fov_used_deg, sol.fov_source = fov_deg, source
    return sol


def _run(cfg: SolverCfg, image: Path, ra_deg: float | None, dec_deg: float | None, radius_deg: float | None,
         fov_deg: float) -> Solution:
    with tempfile.TemporaryDirectory(prefix="acave-solve-") as tmp:
        base = Path(tmp) / "solution"
        cmd = build_command(cfg, image, base, ra_deg, dec_deg, radius_deg, fov_deg)
        log.debug("astap: %s", cmd)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            raise Timeout(f"ASTAP did not finish within {cfg.timeout_s:.0f}s") from exc
        ini = base.with_suffix(".ini")
        if not ini.exists():
            raise SolveFailed(f"ASTAP wrote no result (exit {proc.returncode}): "
                              f"{(proc.stderr or proc.stdout).strip()[-300:]}")
        return solution_from_ini(ini.read_text(errors="replace"))


def arcsec_per_px(pixel_um: float, focal_mm: float) -> float:
    return 206.265 * pixel_um / focal_mm if focal_mm > 0 else math.nan
