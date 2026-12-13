"""Framing: sky-survey pictures sized to the telescope's field, kept on the Pi.

The sky map's all-sky photograph is too coarse to frame a target (a 2.6 deg field is ~60 of its pixels).
The Framing view instead shows a survey image (DSS2 colour) cut to the field around the target, with the
camera frame drawn true to size and turned to the rotator angle. Images come from CDS's hips2fits service
(Strasbourg): only the sky position and field size are sent, nothing about the site or the user. Each
image is kept in ``<state_dir>/framing`` and reused for nearby requests (positions rounded to ~1/40 of
the field). Surveys do not change, so an image is fetched again only after ``max_age_days`` or when
asked; the store is capped at ``max_mb`` (oldest removed first).

The last plate-solved frame is kept too (``solved.jpg`` + ``solved.json``), so the view can lay what
the camera really saw over the survey at its true position and angle.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from acave_devices.errors import ConfigError

log = logging.getLogger(__name__)
HIPS2FITS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
SURVEYS = {"dss2": "CDS/P/DSS2/color"}
USER_AGENT = "ACave/1 (open astro controller)"


def _fetch(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URL
        return r.read()


class FramingImages:
    def __init__(self, state_dir: Path, fetch: Callable[[str], bytes] | None = None,
                 max_mb: float = 300.0, max_age_days: float = 365.0) -> None:
        self.dir = Path(state_dir) / "framing"
        self.fetch = fetch or _fetch
        self.engine = None   # hips.SurveyEngine: rendered on the Pi from HiPS tiles (mirrors, works offline)
        self.max_bytes, self.max_age_s = max_mb * 1e6, max_age_days * 86400

    # ------------------------------------------------------------- survey
    @staticmethod
    def key(ra_deg: float, dec_deg: float, fov_deg: float, size: int, survey: str) -> tuple[str, float, float, float]:
        """Cache key and the (rounded) position and field actually fetched."""
        fov = float(f"{fov_deg:.2g}") if fov_deg < 1 else round(fov_deg, 1)
        step = max(fov / 40.0, 0.001)
        dec = round(dec_deg / step) * step
        ra_step = step / max(math.cos(math.radians(dec)), 0.05)
        ra = (round(ra_deg / ra_step) * ra_step) % 360.0
        return f"{survey}_{ra:.4f}_{dec:+.4f}_{fov:g}_{size}.jpg", ra, dec, fov

    def image(self, ra_deg: float, dec_deg: float, fov_deg: float, size: int = 1024, survey: str = "dss2",
              refresh: bool = False) -> tuple[bytes, dict]:
        """A JPEG of ``fov_deg`` square around (RA, Dec) J2000, north up, east left; and what it shows."""
        if survey not in SURVEYS:
            raise ConfigError(f"survey must be one of {', '.join(SURVEYS)}")
        if not (0 <= ra_deg < 360 and -90 <= dec_deg <= 90):
            raise ConfigError("RA must be 0-360 deg and Dec -90..90 deg")
        if not 0.02 <= fov_deg <= 30:
            raise ConfigError("the framing field must be 0.02-30 deg")
        if not 256 <= size <= 2048:
            raise ConfigError("image size must be 256-2048 px")
        name, ra, dec, fov = self.key(ra_deg, dec_deg, fov_deg, size, survey)
        f = self.dir / name
        info = {"ra_deg": ra, "dec_deg": dec, "fov_deg": fov, "size": size, "survey": survey,
                "source": "CDS hips2fits, " + SURVEYS[survey]}
        fresh = f.exists() and time.time() - f.stat().st_mtime < self.max_age_s
        if fresh and not refresh:
            os.utime(f, (time.time(), f.stat().st_mtime))  # last used: kept longest when trimming
            return f.read_bytes(), {**info, "cached": True}
        if self.engine is not None:   # rendered on the Pi from HiPS tiles: several mirrors, kept for offline
            try:
                k = (size / 2) / math.tan(math.radians(fov) / 4)
                data, einfo = self.engine.render(ra, dec, 0.0, -90.0, k, size, size, survey="auto")
                self.dir.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, f)
                self._trim()
                return data, {**info, "cached": False, "survey": einfo["survey"],
                              "source": einfo.get("credit", info["source"])}
            except Exception as exc:  # noqa: BLE001 - the survey service below instead
                log.info("framing: the Pi's survey renderer could not make this field (%s): asking CDS", exc)
                if not self.engine.reachable("panstarrs"):   # CDS is down too: do not wait on it again
                    if f.exists():
                        return f.read_bytes(), {**info, "cached": True, "stale": True}
                    raise ConfigError(f"no survey picture here: {exc}") from exc
        q = urllib.parse.urlencode({"hips": SURVEYS[survey], "width": size, "height": size, "fov": fov,
                                    "projection": "STG", "coordsys": "icrs", "ra": f"{ra:.5f}", "dec": f"{dec:.5f}",
                                    "format": "jpg"})
        try:
            data = self.fetch(f"{HIPS2FITS}?{q}")
        except Exception as exc:  # noqa: BLE001 - offline: an older copy is better than nothing
            if f.exists():
                log.warning("framing: could not refresh %s (%s): using the kept copy", name, exc)
                return f.read_bytes(), {**info, "cached": True, "stale": True}
            raise ConfigError(f"could not fetch the survey image (offline?): {exc}") from exc
        if not data.startswith(b"\xff\xd8"):
            raise ConfigError(f"the survey service did not return an image: {data[:120]!r}")
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, f)
        self._trim()
        return data, {**info, "cached": False}

    def _trim(self) -> None:
        files = sorted((p for p in self.dir.glob("*.jpg") if p.name != "solved.jpg"), key=lambda p: p.stat().st_atime)
        total = sum(p.stat().st_size for p in files)
        while files and total > self.max_bytes:
            p = files.pop(0)
            total -= p.stat().st_size
            p.unlink(missing_ok=True)

    def status(self) -> dict:
        files = [p for p in self.dir.glob("*.jpg") if p.name != "solved.jpg"] if self.dir.exists() else []
        return {"images": len(files), "mb": round(sum(p.stat().st_size for p in files) / 1e6, 1),
                "max_mb": self.max_bytes / 1e6, "solved": self.solved()}

    # -------------------------------------------------------- solved frame
    def keep_solved(self, preview: Path, solution: dict, width_deg: float | None, height_deg: float | None) -> None:
        """Keep the frame a plate solve just used, with where it is on the sky."""
        if not preview.exists():
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "solved.tmp"
        tmp.write_bytes(preview.read_bytes())
        os.replace(tmp, self.dir / "solved.jpg")
        meta = {k: solution.get(k) for k in ("ra_deg", "dec_deg", "rotation_deg", "scale_arcsec_px", "object")}
        meta.update({"width_deg": width_deg, "height_deg": height_deg,
                     "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        (self.dir / "solved.json").write_text(json.dumps(meta) + "\n")

    def solved(self) -> dict | None:
        try:
            return json.loads((self.dir / "solved.json").read_text())
        except (OSError, ValueError):
            return None
