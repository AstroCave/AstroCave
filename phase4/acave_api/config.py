"""api.toml: the web service, mount safety limits and where state is kept.

Device names (which INDI device is the mount, the power box, ...) come from the phase 2
devices.toml, so they are configured in one place.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from acave_devices.config import DevicesConfig
from acave_devices.config import load as load_devices
from acave_devices.errors import ConfigError

DEFAULT_PATH = Path("/etc/acave/api.toml")


@dataclass
class ServerCfg:
    host: str = "0.0.0.0"  # noqa: S104 - LAN service; the phase 1 firewall limits it to the LAN
    port: int = 8080
    token: str = ""  # when set, every API call needs it (Authorization: Bearer ... or ?token=)
    https_port: int = 443  # https with the Pi's own certificate (acave-tls); 0 = http only
    tls_dir: str = "/etc/acave/tls"  # server.crt / server.key / ca.crt from acave-tls


@dataclass
class MountCfg:
    sync_time: bool = True  # set the mount's clock and UTC offset from the Pi on connect
    home_is_safe: bool = False  # false: AstroCave never sends HOME and stops anyone else's park/home
    guard_driver_park: bool = True  # stop motion if any client starts an unpatched driver's park (= go home)
    park_method: str = "auto"  # auto: the mount's own park when AstroCave's patched ZWO driver is running, else acave
    park_tolerance_deg: float = 1.0
    park_timeout_s: float = 240.0
    max_nudge_s: float = 10.0
    nudge_rates: list[str] = field(default_factory=lambda: ["0.25x", "0.5x", "1x", "2x", "4x", "8x", "20x", "60x", "720x", "1440x"])
    default_nudge_rate: str = "20x"
    sun_avoid_deg: float = 20.0  # refuse gotos (including park) this close to the Sun
    min_goto_alt_deg: float = 15.0  # refuse gotos to targets lower than this
    goto_timeout_s: float = 300.0


@dataclass
class DewCfg:
    heater: str = ""  # "dc:1".."dc:5" (a 12 V barrel port, switched on/off), "pwm:1"/"pwm:2" (RCA dew), "" = none
    heaters: dict[str, str] = field(default_factory=dict)  # several: name -> output (replaces ``heater``)
    mode: str = "auto"  # starting mode: auto | fixed | off (the UI's choice is then kept in state_dir/dew.json)
    fixed_percent: float = 50.0
    no_probe_percent: float = 50.0  # auto without a working ambient probe (humidity unknown)
    full_below_c: float = 2.0  # optics this close to the dew point (or closer): full heat
    off_above_c: float = 6.0  # optics this far above the dew point (or more): no heat
    max_percent: float = 100.0
    cycle_s: float = 120.0  # dc heaters: on/off window
    min_switch_s: float = 15.0  # dc heaters: shortest on or off period


@dataclass
class CameraCfg:
    max_exposure_s: float = 1800.0
    download_timeout_s: float = 60.0  # after the exposure ends, wait this long for the file
    preview_width: int = 1600  # JPEG preview width (pixels)
    min_free_mb: int = 1000  # refuse to expose with less free space on data_dir
    focal_length_mm: float = 0.0  # main scope; written to FITS FOCALLEN when set (0 = leave to plate solving)
    aperture_mm: float = 0.0
    live_timeout_s: float = 30.0  # live view stops this long after the page stops asking for it
    # rows with no gain would be shot at whatever the camera had last (e.g. gain 0 after another run) and match no
    # master dark: a plan's light row with no gain / offset is taken at these (None: the camera's own)
    light_gain: int | None = 100
    light_offset: int | None = 50


@dataclass
class GuideCfg:
    enabled: bool = True
    port: int = 4400  # PHD2 event server (instance 1)
    refresh_s: float = 2.0  # live view: fetch a frame at most this often (or once per guide exposure)
    view_timeout_s: float = 30.0  # stop fetching (and the looping AstroCave started) this long after the page looks away
    loop_for_view: bool = True  # start PHD2 looping when the guide view is opened and PHD2 is idle
    stop_when_parked: bool = True  # the mount is parked: stop PHD2's exposures (unless the guide view is open)
    preview_width: int = 960
    reconnect_s: float = 10.0
    settle_px: float = 1.5  # Guide button: settle within this many pixels ...
    settle_s: int = 10  # ... for this long ...
    settle_timeout_s: int = 60  # ... within this time


@dataclass
class HealthCfg:
    enabled: bool = True
    period_s: float = 2.0
    min_input_volts: float = 11.0  # power box input outside this range: alarm
    max_input_volts: float = 15.5
    link_errors: int = 10  # this many power-box serial errors within link_window_s = link lost
    link_window_s: float = 10.0
    reconnect_powerbox: bool = True
    reconnect_devices: bool = True
    settle_s: float = 15.0  # a problem must last this long before AstroCave acts on it
    startup_grace_s: float = 90.0  # leave bring-up alone this long after start
    retry_s: float = 30.0  # first retry gap; doubles per attempt up to retry_max_s
    retry_max_s: float = 300.0
    connect_timeout_s: float = 30.0


@dataclass
class SolarCfg:
    """Solar mode (solar.py). Off unless a rig's cameras only ever see the Sun through a solar filter."""
    enabled: bool = False
    telescope: str = ""  # e.g. "60 mm H-alpha solar scope" (shown on the page and in the confirmation)
    focal_mm: float = 0.0  # its focal length (pixel scale on the page)
    cameras: list[str] = field(default_factory=list)  # INDI name prefixes of the solar-filtered camera(s)
    mount_models: list[str] = field(default_factory=list)  # e.g. ["AM3"]: only on these mounts; [] = any
    confirm_hours: float = 6.0  # a confirmation lasts this long (and ends when the camera or mount changes)
    frames: int = 1000  # video: frames per recording
    exposure_ms: float = 2.0  # video: exposure per frame
    gain: int | None = None  # video: camera gain (None: leave the camera's)


@dataclass
class ApiConfig:
    server: ServerCfg = field(default_factory=ServerCfg)
    mount: MountCfg = field(default_factory=MountCfg)
    dew: DewCfg = field(default_factory=DewCfg)
    health: HealthCfg = field(default_factory=HealthCfg)
    camera: CameraCfg = field(default_factory=CameraCfg)
    guide: GuideCfg = field(default_factory=GuideCfg)
    solar: SolarCfg = field(default_factory=SolarCfg)
    state_dir: Path = Path("/var/lib/acave")
    data_dir: Path = Path("/srv/acave/data")
    # a USB drive for the data folders (storage.DataDrive); None: the card only
    data_drive: Path | None = None
    devices_config: Path = Path("/etc/acave/devices.toml")
    devices: DevicesConfig = field(default_factory=DevicesConfig)


def _section(table: dict, name: str, cls: type) -> object:
    sect = table.get(name, {})
    if not isinstance(sect, dict):
        raise ConfigError(f"[{name}] must be a table")
    known = cls.__dataclass_fields__  # type: ignore[attr-defined]
    unknown = set(sect) - set(known)
    if unknown:
        raise ConfigError(f"[{name}] unknown key(s): {', '.join(sorted(unknown))}")
    try:
        return cls(**sect)
    except TypeError as exc:
        raise ConfigError(f"[{name}]: {exc}") from exc


def load(path: Path = DEFAULT_PATH, devices_path: Path | None = None) -> ApiConfig:
    table: dict = {}
    if path.exists():
        try:
            table = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"{path}: {exc}") from exc
    elif path != DEFAULT_PATH:
        raise ConfigError(f"{path} not found")
    server = _section(table, "server", ServerCfg)
    mount = _section(table, "mount", MountCfg)
    dew = _section(table, "dew", DewCfg)
    health = _section(table, "health", HealthCfg)
    camera = _section(table, "camera", CameraCfg)
    guide = _section(table, "guide", GuideCfg)
    solar = _section(table, "solar", SolarCfg)
    assert isinstance(solar, SolarCfg)
    _check_solar(solar)
    assert isinstance(camera, CameraCfg) and isinstance(guide, GuideCfg)
    assert isinstance(server, ServerCfg) and isinstance(mount, MountCfg) and isinstance(dew, DewCfg)
    assert isinstance(health, HealthCfg)
    paths = table.get("paths", {})
    state_dir = Path(paths.get("state_dir", "/var/lib/acave"))
    data_dir = Path(paths.get("data_dir", "/srv/acave/data"))
    # the data drive: [paths] data_drive = "/mnt/..." (or "" for none); by default the AstroCave stick, when there
    drv = paths.get("data_drive", "/mnt/astrocave-usb")
    data_drive = Path(drv) if drv and Path(drv).is_dir() else None
    dev_path = devices_path or Path(paths.get("devices_config", "/etc/acave/devices.toml"))
    if mount.default_nudge_rate not in mount.nudge_rates:
        raise ConfigError("[mount] default_nudge_rate must be one of nudge_rates")
    if not 0 < mount.max_nudge_s <= 10:
        raise ConfigError("[mount] max_nudge_s must be 0-10 s")
    if mount.park_method not in ("auto", "mount", "acave"):
        raise ConfigError('[mount] park_method must be "auto", "mount" or "acave"')
    if not 0.05 <= mount.park_tolerance_deg <= 5:
        raise ConfigError("[mount] park_tolerance_deg must be 0.05-5")
    _check_dew(dew)
    if not health.min_input_volts < health.max_input_volts:
        raise ConfigError("[health] min_input_volts must be less than max_input_volts")
    if health.link_errors < 1 or health.period_s <= 0 or health.retry_s <= 0 or health.retry_max_s < health.retry_s:
        raise ConfigError("[health] link_errors >= 1, period_s > 0, 0 < retry_s <= retry_max_s")
    for k in ("light_gain", "light_offset"):
        v = getattr(camera, k)
        if v is not None and (not isinstance(v, int) or not 0 <= v <= 1000):
            raise ConfigError(f"[camera] {k} must be 0-1000 (or left out)")
    if not 0 < camera.max_exposure_s <= 7200 or camera.download_timeout_s <= 0 or camera.preview_width < 200:
        raise ConfigError("[camera] max_exposure_s 0-7200, download_timeout_s > 0, preview_width >= 200")
    return ApiConfig(server=server, mount=mount, dew=dew, health=health, camera=camera, guide=guide, solar=solar, state_dir=state_dir,
                     data_dir=data_dir, data_drive=data_drive, devices_config=dev_path, devices=load_devices(dev_path))


def _check_solar(sc: SolarCfg) -> None:
    if not isinstance(sc.cameras, list) or not all(isinstance(c, str) and c.strip() for c in sc.cameras):
        raise ConfigError('[solar] cameras must list INDI camera name prefixes, e.g. ["ZWO CCD ASI432"]')
    if not isinstance(sc.mount_models, list) or not all(isinstance(m, str) and m for m in sc.mount_models):
        raise ConfigError('[solar] mount_models must list mount models, e.g. ["AM3"] (or [] for any)')
    if sc.enabled and not sc.cameras:
        raise ConfigError("[solar] enabled needs cameras: the camera(s) that only ever see the Sun through the "
                          "solar filter")
    if not 0.25 <= sc.confirm_hours <= 14:
        raise ConfigError("[solar] confirm_hours must be 0.25-14")
    if not 1 <= sc.frames <= 100000 or not 0.01 <= sc.exposure_ms <= 10000 or not 0 <= sc.focal_mm <= 10000:
        raise ConfigError("[solar] frames 1-100000, exposure_ms 0.01-10000, focal_mm 0-10000")
    if sc.gain is not None and not 0 <= sc.gain <= 1000:
        raise ConfigError("[solar] gain must be 0-1000")


def _check_dew(dew: DewCfg) -> None:
    from .dew import MODES, heater_list  # noqa: PLC0415 - dew imports this module

    if not isinstance(dew.heaters, dict):
        raise ConfigError('[dew] heaters must be a table, e.g. { "Main scope" = "pwm:1", "Guide scope" = "pwm:2" }')
    heater_list(dew)
    if dew.mode not in MODES:
        raise ConfigError(f"[dew] mode must be one of {', '.join(MODES)}")
    for k in ("fixed_percent", "no_probe_percent", "max_percent"):
        if not 0 <= getattr(dew, k) <= 100:
            raise ConfigError(f"[dew] {k} must be 0-100")
    if not dew.full_below_c < dew.off_above_c:
        raise ConfigError("[dew] full_below_c must be less than off_above_c")
    if not 1 <= dew.cycle_s <= 3600 or not 0 <= dew.min_switch_s <= dew.cycle_s / 2:
        raise ConfigError("[dew] cycle_s must be 1-3600 s and min_switch_s at most half of it")
