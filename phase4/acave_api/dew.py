"""Dew heater control from the SV241 probes.

Each heater is a power-box output, named in ``[dew] heaters`` (e.g. ``{ "Main scope" = "pwm:1",
"Guide scope" = "pwm:2" }``) or, for a single heater, ``[dew] heater``:

* ``pwm:1`` / ``pwm:2`` (the RCA dew outputs): AstroCave sets the duty cycle directly.
* ``dc:N`` (a plain 12 V barrel port): the port can only be on or off, so AstroCave switches it
  on for ``percent`` of every ``cycle_s`` window (time-proportional control), never for less
  than ``min_switch_s`` at a time.

Modes: ``auto`` (from the probes), ``fixed`` (a set percentage) and ``off``. In auto, the heat
follows the margin between the optics' temperature (the lens probe, else the ambient probe) and
the dew point: full power at ``full_below_c`` or less, off at ``off_above_c`` or more, linear in
between. Without a working ambient probe the humidity is unknown, so auto runs
``no_probe_percent``. Every heater has its own mode and fixed percentage (e.g. the guide scope's
small heater can run lower); the choices made in the UI are kept in ``<state_dir>/dew.json``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from acave_devices.cli import apply_power
from acave_devices.errors import ConfigError

from .config import ApiConfig
from .files import write_atomic
from .hub import DeviceHub

log = logging.getLogger(__name__)
MODES = ("auto", "fixed", "off")
NO_PROBE_C = -100.0  # the SV241 reports -127 C for an unplugged DS18B20 lens probe


def dew_point_c(temp_c: float, humidity: float) -> float:
    """Magnus formula (good to ~0.4 C over -40..50 C)."""
    a, b = 17.62, 243.12
    g = math.log(humidity / 100.0) + a * temp_c / (b + temp_c)
    return b * g / (a - g)


def probes(sensors: dict) -> dict:
    """SV241 probe readings, with None for a probe that is not plugged in.

    Unplugged, the lens probe (DS18B20) reads -127 C. The ambient probe (SHT40) has been seen
    reading exactly 2.0 C / 2.0 %, and 2.0 C / -54 % with dew point -100, on a real SV241 Pro:
    a humidity outside 0-100 % means no probe.
    """
    lens = sensors.get("DS18B20_TEMP")
    t, h, dp = sensors.get("SHT40_TEMP"), sensors.get("SHT40_HUMI"), sensors.get("DEW_POINT")
    ambient = None
    if isinstance(t, (int, float)) and isinstance(h, (int, float)) and 0 < h <= 100 and not (t == 2.0 and h == 2.0):
        if not isinstance(dp, (int, float)) or dp <= NO_PROBE_C:
            dp = round(dew_point_c(t, h), 2)
        ambient = {"temp_c": t, "humidity": h, "dew_point_c": dp}
    return {"lens_temp_c": lens if isinstance(lens, (int, float)) and lens > NO_PROBE_C else None,
            "ambient": ambient}


def parse_heater(spec: str) -> tuple[str, int] | None:
    """``"dc:5"`` -> ("dc", 5); ``""`` -> None (AstroCave does not run a heater)."""
    if not spec:
        return None
    kind, _, ch = spec.partition(":")
    limits = {"dc": 5, "pwm": 2}
    if kind not in limits or not ch.isdigit() or not 1 <= int(ch) <= limits[kind]:
        raise ConfigError(f'[dew] heater must be "dc:1".."dc:5", "pwm:1", "pwm:2" or "" (got {spec!r})')
    return kind, int(ch)


def heater_list(dcfg) -> list[tuple[str, str, int]]:
    """``[(name, kind, channel)]`` from ``[dew] heaters`` (name -> output), else ``[dew] heater``."""
    out: list[tuple[str, str, int]] = []
    items = list(dcfg.heaters.items()) if dcfg.heaters else [("Dew heater", dcfg.heater)]
    for name, spec in items:
        h = parse_heater(str(spec))
        if h is None:
            continue
        if any((k, c) == h for _, k, c in out):
            raise ConfigError(f"[dew] heaters: {spec} is listed twice")
        if not str(name).strip() or len(str(name)) > 40:
            raise ConfigError("[dew] heaters: names must be 1-40 characters")
        out.append((str(name).strip(), *h))
    return out


@dataclass
class Heater:
    name: str
    kind: str  # dc | pwm
    ch: int
    mode: str
    fixed_percent: float
    percent: float = 0.0  # the heat AstroCave is asking for now
    reason: str = "starting"
    error: str = ""
    window_start: float = 0.0
    retry_at: float = 0.0

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.ch}"

    @property
    def label(self) -> str:
        return f"DC {self.ch}" if self.kind == "dc" else f"Dew {self.ch} (PWM)"


class CameraHeaters:
    """Heaters built into cameras: the sensor-window heater of cooled ZWO cameras such as the ASI2600MC Pro
    (INDI ``CCD_CONTROLS.AntiDewHeater``, 0 or 1). Cameras without one (e.g. the ASI120MM-S) are left out.

    ``auto`` (the default) turns it on while the camera's cooler is on (a cold sensor window collects dew or
    frost, whatever the air does), while the sensor is still colder than the dew point + ``dew.off_above_c``
    after the cooler goes off (warming up is when a cold window meets damp air), or while the air is within
    ``dew.off_above_c`` of its dew point (the power box's probe), and off otherwise: it draws power, and a warm
    window needs none. ``on`` / ``off`` hold it. Only cameras whose driver offers the control are listed.
    For example, an ASI2600MC Pro's cooler ran at 42 % with its window heater off."""

    CONTROL = "AntiDewHeater"
    MODES = ("auto", "on", "off")

    def __init__(self, hub: DeviceHub, cfg: ApiConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.hub, self.cfg, self.clock = hub, cfg, clock
        self.file = cfg.state_dir / "camera-heaters.json"
        self.modes: dict[str, str] = {}
        self.reasons: dict[str, str] = {}
        self.errors: dict[str, str] = {}
        self._retry: dict[str, float] = {}
        try:
            self.modes = {k: v for k, v in json.loads(self.file.read_text()).items() if v in self.MODES}
        except (OSError, ValueError, AttributeError):
            pass

    def cameras(self) -> list[str]:
        devices = getattr(self.hub, "devices", None)
        if not callable(devices):
            return []
        return sorted(d for d in devices() if self.CONTROL in self.hub.values(d, "CCD_CONTROLS"))

    def want(self, dev: str, pr: dict) -> tuple[bool, str]:
        mode = self.modes.get(dev, "auto")
        if mode != "auto":
            return mode == "on", f"set {mode}"
        if self.hub.values(dev, "CCD_COOLER").get("COOLER_ON"):
            return True, "the cooler is on: a cold sensor window collects dew or frost"
        amb = pr.get("ambient")
        sensor = self.hub.values(dev, "CCD_TEMPERATURE").get("CCD_TEMPERATURE_VALUE")
        if amb is not None and isinstance(sensor, (int, float)) \
                and sensor < amb["dew_point_c"] + float(self.cfg.dew.off_above_c):
            # the cooler is off but the sensor is still cold: its window is what the damp air meets
            return True, f"cooler off, the sensor still cold ({sensor:.1f} °C, dew point {amb['dew_point_c']:.1f} °C)"
        if amb is not None:
            margin = amb["temp_c"] - amb["dew_point_c"]
            if margin < float(self.cfg.dew.off_above_c):
                return True, f"the air is {margin:.1f} °C above its dew point"
            return False, f"cooler off, the air {margin:.1f} °C above its dew point: not needed"
        return False, "cooler off (no humidity probe)"

    def step(self, pr: dict) -> None:
        now = self.clock()
        for dev in self.cameras():
            want, why = self.want(dev, pr)
            self.reasons[dev] = why
            have = self.hub.values(dev, "CCD_CONTROLS").get(self.CONTROL)
            if not isinstance(have, (int, float)) or (have >= 0.5) == want or now < self._retry.get(dev, 0.0):
                continue
            try:
                self.hub.call(lambda c, d=dev, w=want: c.set(d, "CCD_CONTROLS", {self.CONTROL: 1 if w else 0},
                                                             timeout=self.cfg.devices.indi.timeout))
                self.errors[dev] = ""
                log.info("%s window heater %s (%s)", dev, "on" if want else "off", why)
            except Exception as exc:  # noqa: BLE001 - retried; shown in the status
                self.errors[dev] = str(exc)
                self._retry[dev] = now + 30.0
                log.warning("%s window heater: %s", dev, exc)

    def set_mode(self, dev: str, mode: str) -> list[dict]:
        if mode not in self.MODES:
            raise ConfigError(f"camera heater mode must be one of {', '.join(self.MODES)}")
        if dev not in self.cameras():
            raise ConfigError(f"{dev} has no built-in heater")
        self.modes[dev] = mode
        write_atomic(self.file, json.dumps(self.modes, indent=1) + "\n")
        self._retry.pop(dev, None)
        return self.status()

    def status(self) -> list[dict]:
        return [{"device": d, "mode": self.modes.get(d, "auto"),
                 "on": (self.hub.values(d, "CCD_CONTROLS").get(self.CONTROL) or 0) >= 0.5,
                 "reason": self.reasons.get(d, ""), "error": self.errors.get(d, "")} for d in self.cameras()]


class DewService:
    def __init__(self, hub: DeviceHub, cfg: ApiConfig, clock: Callable[[], float] = time.monotonic,
                 period_s: float = 1.0) -> None:
        self.hub, self.cfg, self.dcfg = hub, cfg, cfg.dew
        self.clock, self.period_s = clock, period_s
        self.state_file = cfg.state_dir / "dew.json"
        self.heaters = [Heater(n, k, c, self.dcfg.mode, float(self.dcfg.fixed_percent), window_start=self.clock())
                        for n, k, c in heater_list(self.dcfg)]
        self.cameras = CameraHeaters(hub, cfg, clock)
        self._cam_at = 0.0
        self._load()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def find(self, which: str) -> Heater:
        """A heater by output (``pwm:1``) or name."""
        for h in self.heaters:
            if which in (h.key, h.name):
                return h
        raise ConfigError(f"no dew heater {which!r} (known: {', '.join(h.key for h in self.heaters) or 'none'})")

    # ---------------------------------------------------------------- state
    def _load(self) -> None:
        try:
            data = json.loads(self.state_file.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.error("ignoring unreadable %s: %s", self.state_file, exc)
            return
        saved = data.get("heaters") if isinstance(data.get("heaters"), dict) else None
        for h in self.heaters:
            d = saved.get(h.key, {}) if saved is not None else data  # before 0.13.55: one setting for the heater
            if not isinstance(d, dict):
                continue
            if d.get("mode") in MODES:
                h.mode = d["mode"]
            if isinstance(d.get("fixed_percent"), (int, float)) and 0 <= d["fixed_percent"] <= 100:
                h.fixed_percent = float(d["fixed_percent"])

    def _save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        data = {"heaters": {h.key: {"mode": h.mode, "fixed_percent": h.fixed_percent} for h in self.heaters}}
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, self.state_file)

    def manages(self, what: str, ch: int) -> bool:
        """True if (what, ch) is a heater output: manual power commands must not fight the controller."""
        return any(h.ch == ch and what == ("dc" if h.kind == "dc" else "dew") for h in self.heaters)

    def set_mode(self, mode: str, percent: float | None = None, heater: str | None = None) -> dict:
        """Mode (and fixed percentage) for one heater, or for all of them when ``heater`` is not given."""
        if not self.heaters:
            raise ConfigError("no dew heater configured ([dew] heaters in api.toml)")
        if mode not in MODES:
            raise ConfigError(f"dew mode must be one of {', '.join(MODES)}")
        if percent is not None and not 0 <= percent <= 100:
            raise ConfigError("dew percentage must be 0-100")
        chosen = [self.find(heater)] if heater else self.heaters
        with self._lock:
            for h in chosen:
                h.mode = mode
                if percent is not None:
                    h.fixed_percent = float(percent)
                h.window_start = self.clock() - self.dcfg.cycle_s  # apply the change now
                h.retry_at = 0.0
            self._save()
        for h in chosen:
            log.info("dew heater %s (%s): %s%s", h.name, h.key, mode,
                     f" ({h.fixed_percent:.0f} %)" if mode == "fixed" else "")
        return self.status()

    # -------------------------------------------------------------- control
    def target(self, h: Heater, pr: dict) -> tuple[float, str]:
        """(percent, why) for the heater's mode and the probe readings."""
        if h.mode == "off":
            return 0.0, "off"
        if h.mode == "fixed":
            return h.fixed_percent, f"fixed {h.fixed_percent:.0f} %"
        amb, lens = pr.get("ambient"), pr.get("lens_temp_c")
        if amb is None:
            return float(self.dcfg.no_probe_percent), (f"no ambient probe (humidity unknown): "
                                                       f"running {self.dcfg.no_probe_percent:.0f} %")
        ref, src = (lens, "lens") if lens is not None else (amb["temp_c"], "ambient")
        margin = ref - amb["dew_point_c"]
        lo, hi = self.dcfg.full_below_c, self.dcfg.off_above_c
        pct = 100.0 if margin <= lo else 0.0 if margin >= hi else 100.0 * (hi - margin) / (hi - lo)
        pct = min(pct, float(self.dcfg.max_percent))
        return round(pct, 1), (f"{src} {ref:.1f} °C, dew point {amb['dew_point_c']:.1f} °C: "
                               f"{margin:.1f} °C above dew point")

    def _want_on(self, h: Heater, percent: float, now: float) -> bool:
        cycle, min_s = self.dcfg.cycle_s, self.dcfg.min_switch_s
        if now - h.window_start >= cycle:
            h.window_start = now
        on_s = cycle * percent / 100.0
        if on_s < min_s:
            on_s = 0.0
        elif cycle - on_s < min_s:
            on_s = cycle
        return now - h.window_start < on_s

    def step(self) -> None:
        """One control pass (called every ``period_s``)."""
        pb = self.cfg.devices.powerbox
        box = self.hub.values(pb.device, "CONNECTION") if self.hub.connected else {}
        pr = probes(self.hub.values(pb.device, "WEATHER_SV_SENSORS")) if box.get("CONNECT") else {}
        now = self.clock()
        if self.hub.connected and now - self._cam_at >= 10.0:  # cameras' own heaters: every 10 s is plenty
            self._cam_at = now
            self.cameras.step(pr)
        if not self.heaters:
            return
        if not self.hub.connected or not box.get("CONNECT"):
            for h in self.heaters:
                h.reason = "power box not connected"
            return
        for h in self.heaters:
            self._step(h, pr)

    def _step(self, h: Heater, pr: dict) -> None:
        pb = self.cfg.devices.powerbox
        with self._lock:
            h.percent, h.reason = self.target(h, pr)
            now = self.clock()
            if h.kind == "dc":
                want = self._want_on(h, h.percent, now)
                have = self.hub.values(pb.device, "POWER_CHANNELS").get(f"POWER_CHANNEL_{h.ch}")
                if have == want or now < h.retry_at:
                    return
                what, value = "dc", "on" if want else "off"
            else:
                duty = self.hub.values(pb.device, "DEW_DUTY_CYCLES").get(f"DEW_CHANNEL_{h.ch}")
                enabled = self.hub.values(pb.device, "DEW_CHANNELS").get(f"DEW_CHANNEL_{h.ch}")
                want_pct = round(h.percent)
                if (isinstance(duty, (int, float)) and abs(duty - want_pct) < 1 and bool(enabled) == (want_pct > 0)) \
                        or now < h.retry_at:
                    return
                what, value = "dew", str(want_pct)
        try:
            self.hub.call(lambda c: apply_power(c, self.cfg.devices, what, h.ch, value))
            h.error = ""
        except Exception as exc:  # noqa: BLE001 - retried; shown in the status
            h.error = str(exc)
            h.retry_at = self.clock() + 10.0
            log.warning("dew heater %s: %s %s -> %s failed: %s", h.name, what, h.ch, value, exc)

    # ------------------------------------------------------------ lifecycle
    def start(self) -> DewService:
        self._thread = threading.Thread(target=self._run, name="dew", daemon=True)  # also the cameras' own heaters
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def _run(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                self.step()
            except Exception:  # the controller must keep running
                log.exception("dew control pass failed")

    def heater_status(self, h: Heater) -> dict:
        pb = self.cfg.devices.powerbox.device
        on = (self.hub.values(pb, "POWER_CHANNELS").get(f"POWER_CHANNEL_{h.ch}") if h.kind == "dc"
              else self.hub.values(pb, "DEW_CHANNELS").get(f"DEW_CHANNEL_{h.ch}"))
        return {"heater": h.key, "name": h.name, "label": h.label, "mode": h.mode, "fixed_percent": h.fixed_percent,
                "percent": h.percent, "reason": h.reason, "output_on": on, "error": h.error,
                "cycle_s": self.dcfg.cycle_s if h.kind == "dc" else None}

    def status(self) -> dict:
        """The first heater's fields at the top (older pages), every heater in ``heaters``."""
        cams = self.cameras.status()
        if not self.heaters:
            return {"heater": None, "heaters": [], "cameras": cams}
        all_ = [self.heater_status(h) for h in self.heaters]
        return {**all_[0], "heaters": all_, "cameras": cams}
