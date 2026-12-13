"""The telescopes' optics, set from the page: focal length and aperture of the main and guide scopes.

Used for:
* plate solving: the main scope's focal length and the camera's sensor give the field size ASTAP
  searches for (a wrong one makes solves slow or fail);
* the main camera: INDI's SCOPE_INFO and the FITS headers (FOCALLEN, APTDIA) of every frame;
* the guide scope's focal length: how PHD2 turns guide pixels into arcseconds. PHD2 reads it from its
  profile, so a change there needs phase 3's setup run again (shown on the page); the guide logs PHD2
  wrote with another focal length are shown at this one.

The main scope's focal length can also be measured: a plate solve gives the image scale (arcsec per
pixel), and with the camera's pixel size that is the focal length the camera really sees (including
reducers, flatteners and spacing). Settings live in <state_dir>/optics.json; the first defaults come
from the phase 3 configuration (guiding.toml).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields

from acave_devices.errors import ConfigError

from .files import write_atomic
from .config import ApiConfig

log = logging.getLogger(__name__)
ARCSEC_PER_RAD = 206264.806


@dataclass
class Optics:
    main_focal_mm: float = 0.0
    main_aperture_mm: float = 0.0
    guide_focal_mm: float = 0.0
    guide_aperture_mm: float = 0.0
    auto_main_focal: float = 1.0  # 1: each plate solve keeps the main focal length up to date (0: only by hand)

    def check(self) -> None:
        for k in ("main_focal_mm", "guide_focal_mm"):
            v = getattr(self, k)
            if v and not 20 <= v <= 20000:
                raise ConfigError("focal lengths must be 20-20000 mm (0 = not set)")
        if self.auto_main_focal not in (0.0, 1.0):
            raise ConfigError("auto_main_focal is 0 or 1")
        for k in ("main_aperture_mm", "guide_aperture_mm"):
            v = getattr(self, k)
            if v and not 5 <= v <= 2000:
                raise ConfigError("apertures must be 5-2000 mm (0 = not set)")


def focal_from_scale(scale_arcsec_px: float, pixel_um: float) -> float:
    """Focal length (mm) from an image scale (arcsec per unbinned pixel) and the pixel size (um)."""
    return ARCSEC_PER_RAD * pixel_um / 1000.0 / scale_arcsec_px


class OpticsService:
    def __init__(self, cfg: ApiConfig, defaults: Optics | None = None, apply=None) -> None:
        self.cfg, self.file = cfg, cfg.state_dir / "optics.json"
        self.apply = apply  # (Optics) -> None: push the values to the camera and the solver
        self.optics = defaults or Optics()
        self.saved = False
        try:
            data = json.loads(self.file.read_text())
            self.optics = Optics(**{k: float(v) for k, v in data.items() if k in {f.name for f in fields(Optics)}})
            self.saved = True
        except (OSError, ValueError, TypeError):
            pass
        if self.apply:
            self.apply(self.optics)

    def measured(self, scale_arcsec_px: float, pixel_um: float | None, utc: str = "") -> bool:
        """A plate solve measured the image scale: with auto_main_focal, update the main focal length if
        it is off by more than 0.5% (or not set). Returns True when it changed."""
        if not self.optics.auto_main_focal or not pixel_um or not scale_arcsec_px:
            return False
        f = round(focal_from_scale(scale_arcsec_px, pixel_um), 1)
        cur = self.optics.main_focal_mm
        if cur and abs(f - cur) / cur <= 0.005:
            return False
        if not 20 <= f <= 20000:
            return False
        self.update({"main_focal_mm": f})
        log.info("main focal length set to %.1f mm from a plate solve (%s)", f, utc or "now")
        return True

    def update(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(Optics)}
        if unknown:
            raise ConfigError(f"unknown optics setting(s): {', '.join(sorted(unknown))}")
        try:
            new = Optics(**{**asdict(self.optics), **{k: float(v or 0) for k, v in changes.items()}})
        except (TypeError, ValueError) as exc:
            raise ConfigError("optics values must be numbers (mm)") from exc
        new.check()
        guide_changed = new.guide_focal_mm != self.optics.guide_focal_mm
        self.optics, self.saved = new, True
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        if self.apply:
            self.apply(new)
        log.info("optics: %s", asdict(new))
        out = asdict(new)
        if guide_changed:
            out["note"] = ("PHD2 takes the new guide focal length within a minute, as soon as it is not guiding "
                           "(it restarts; its calibration is kept). Earlier guide logs are shown at the new scale.")
        return out

    def status(self, scale_arcsec_px: float | None = None, pixel_um: float | None = None, scale_utc: str = "") -> dict:
        out: dict = {**asdict(self.optics), "saved": self.saved, "auto_main_focal": bool(self.optics.auto_main_focal)}
        if self.optics.main_focal_mm and self.optics.main_aperture_mm:
            out["main_f_ratio"] = round(self.optics.main_focal_mm / self.optics.main_aperture_mm, 2)
        if self.optics.guide_focal_mm and self.optics.guide_aperture_mm:
            out["guide_f_ratio"] = round(self.optics.guide_focal_mm / self.optics.guide_aperture_mm, 2)
        if scale_arcsec_px and pixel_um:
            out["measured_main_focal_mm"] = round(focal_from_scale(scale_arcsec_px, pixel_um), 1)
            out["measured_scale_arcsec_px"] = round(scale_arcsec_px, 4)
            out["measured_utc"] = scale_utc
        return out
