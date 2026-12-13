"""/etc/acave/guiding.toml: PHD2 equipment profile and ASTAP solver settings."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .errors import ConfigError

DEFAULT_PATH = Path("/etc/acave/guiding.toml")


@dataclass
class Phd2Cfg:
    host: str = "127.0.0.1"
    port: int = 4400              # PHD2 event server: 4400 + instance - 1
    instance: int = 1
    timeout: float = 10.0


@dataclass
class GuideCfg:
    camera: str = "ZWO CCD ASI120MM-S"   # exact INDI device name (check: acave-devices status)
    mount: str = "ZWO AM5"               # INDI device that receives the guide pulses
    indi_host: str = "localhost"
    indi_port: int = 7624
    focal_length_mm: int = 120           # guide scope; drives calibration step size
    pixel_size_um: float = 3.75          # ASI120MM-S
    guide_rate: float = 0.5              # mount guide speed, x sidereal (the AM3/AM5 default); sets the step size
    exposure_ms: int = 2000
    settle_pixels: float = 1.5
    settle_time_s: int = 10
    settle_timeout_s: int = 60


@dataclass
class OpticsCfg:
    """One imaging setup (scope + camera), as far as the solver cares: the field height."""
    focal_length_mm: float = 0.0
    sensor_height_mm: float = 0.0        # short side: pixels x pixel size; unchanged by binning
    fov_deg: float = 0.0                 # or give the field height directly

    def fov(self) -> float | None:
        if self.fov_deg > 0:
            return self.fov_deg
        if self.focal_length_mm > 0 and self.sensor_height_mm > 0:
            return math.degrees(2 * math.atan(self.sensor_height_mm / (2 * self.focal_length_mm)))
        return None


# The default setup when guiding.toml names none: main scope from the ASIAIR solve log (focal_len 1092.818604)
# with the ASI585MC (2160 px x 2.9 um).
DEFAULT_OPTICS = OpticsCfg(focal_length_mm=1092.8, sensor_height_mm=6.26)


@dataclass
class SolverCfg:
    astap: str = "/opt/astap/astap_cli"
    database_dir: str = "/opt/astap"
    setup: str = "default"               # which [solver.setups.NAME] to use when the image header has no optics
    setups: dict[str, OpticsCfg] = field(default_factory=lambda: {"default": OpticsCfg(**vars(DEFAULT_OPTICS))})
    search_radius_deg: float = 30.0      # around the hint; 180 = blind
    downsample: int = 0                  # 0 = ASTAP chooses
    timeout_s: float = 120.0

    def optics(self, name: str | None = None) -> OpticsCfg:
        name = name or self.setup
        try:
            return self.setups[name]
        except KeyError:
            raise ConfigError(f"no solver setup {name!r} (have: {', '.join(sorted(self.setups))})") from None

    def fov_deg(self, name: str | None = None) -> float:
        """Field height in degrees, as ASTAP's -fov expects, for a configured setup."""
        fov = self.optics(name).fov()
        if fov is None:
            raise ConfigError(f"solver setup {name or self.setup!r} needs fov_deg, or focal_length_mm and "
                              "sensor_height_mm")
        return fov


_SOLVER_KEYS = {"astap", "database_dir", "setup", "setups", "search_radius_deg", "downsample", "timeout_s",
                "focal_length_mm", "sensor_height_mm"}   # the last two: one-scope form, kept as setup "default"


def _solver(table: dict) -> SolverCfg:
    table = dict(table)
    unknown = set(table) - _SOLVER_KEYS
    if unknown:
        raise ConfigError(f"unknown key(s) in [solver]: {', '.join(sorted(unknown))} "
                          f"(valid keys: {', '.join(sorted(_SOLVER_KEYS))})")
    raw_setups = table.pop("setups", {})
    if not isinstance(raw_setups, dict):
        raise ConfigError("[solver] setups must be tables: [solver.setups.NAME]")
    setups = {name: _section(OpticsCfg, t if isinstance(t, dict) else {}, f"solver.setups.{name}")
              for name, t in raw_setups.items()}
    legacy = {k: table.pop(k) for k in ("focal_length_mm", "sensor_height_mm") if k in table}
    if legacy or not setups:
        setups.setdefault("default", OpticsCfg(**{**vars(DEFAULT_OPTICS), **legacy}))
    if "setup" not in table and "default" not in setups:
        table["setup"] = next(iter(setups))
    s = _section(SolverCfg, {**table, "setups": setups}, "solver")
    s.optics()   # the chosen setup exists
    for name, o in setups.items():
        if min(o.focal_length_mm, o.sensor_height_mm, o.fov_deg) < 0 or o.fov() is None:
            raise ConfigError(f"[solver.setups.{name}] needs fov_deg, or focal_length_mm and sensor_height_mm (> 0)")
        if not 0.01 <= o.fov() <= 60:
            raise ConfigError(f"[solver.setups.{name}] gives a field of {o.fov():.3g} deg; check the units (mm)")
    return s


@dataclass
class GuidingConfig:
    phd2: Phd2Cfg = field(default_factory=Phd2Cfg)
    guide: GuideCfg = field(default_factory=GuideCfg)
    solver: SolverCfg = field(default_factory=SolverCfg)


def _section(cls, table: dict, where: str):
    known = {f.name for f in fields(cls)}
    unknown = set(table) - known
    if unknown:
        raise ConfigError(f"unknown key(s) in [{where}]: {', '.join(sorted(unknown))} "
                          f"(valid keys: {', '.join(sorted(known))})")
    try:
        return cls(**table)
    except TypeError as exc:
        raise ConfigError(f"[{where}]: {exc}") from exc


def parse(data: dict) -> GuidingConfig:
    unknown = set(data) - {"phd2", "guide", "solver"}
    if unknown:
        raise ConfigError(f"unknown section(s): {', '.join(sorted(unknown))}")
    cfg = GuidingConfig(_section(Phd2Cfg, data.get("phd2", {}), "phd2"),
                        _section(GuideCfg, data.get("guide", {}), "guide"),
                        _solver(data.get("solver", {})))
    g, s = cfg.guide, cfg.solver
    if not 50 <= g.exposure_ms <= 30000:
        raise ConfigError("guide.exposure_ms must be 50-30000")
    if g.focal_length_mm <= 0 or g.pixel_size_um <= 0:
        raise ConfigError("guide.focal_length_mm and guide.pixel_size_um must be > 0")
    if not 0 < s.search_radius_deg <= 180:
        raise ConfigError("solver.search_radius_deg must be in (0, 180]")
    return cfg


def load(path: Path = DEFAULT_PATH) -> GuidingConfig:
    if not path.exists():
        return GuidingConfig()
    try:
        return parse(tomllib.loads(path.read_text()))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
