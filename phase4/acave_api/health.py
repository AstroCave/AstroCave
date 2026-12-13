"""Rig health: notice what fails silently, recover what can be recovered, raise alarms.

Checked every ``period_s``:

* **Power-box link.** When the box drops off USB and comes back, Linux gives it a new tty but
  the INDI driver keeps writing to the dead one: a storm of "Serial write/read error" messages
  while the property still says connected. ``link_errors`` such messages within ``link_window_s``
  (or the driver reporting disconnected) count as a lost link. AstroCave then disconnects and
  reconnects the box on whichever port it is now plugged into (every free serial port with the box's
  USB id is tried until its driver connects, see acave_devices.ports; opening it reboots the box's
  controller) and switches the bring-up outputs back on.
* **Input voltage.** Outside ``min_input_volts``..``max_input_volts`` for ``settle_s``: an alarm.
  A reading of a few volts usually means the 12 V supply is missing (the box's controller keeps
  running on USB power) or its sensor has failed; either way the DC outputs cannot be trusted.
* **Devices** from devices.toml (``connect = true``). Disconnected for ``settle_s``: AstroCave
  reconnects it, with growing gaps between attempts (``retry_s`` doubling up to ``retry_max_s``).
  A device missing from INDI altogether (unplugged, unpowered USB) only raises an alarm.
  A device that re-appeared on USB under a new tty (e.g. the mount after a power cut) leaves its
  driver reading the dead one: a stream of "Error reading ..." while it still says connected. The
  same ``link_errors`` rule applies; AstroCave then disconnects and reconnects the driver (no motion), for a
  serial device with ``usb_ids`` on whichever port it now has.

* **Late USB devices.** Some drivers (the ZWO CAA's) look for their device only when they start. When a
  new USB device appears and a configured device is still missing from INDI, AstroCave restarts that one
  driver through indiserver's control FIFO; a driver already running other devices is left alone.
* **Frozen USB links.** A ZWO driver logging "Unknown transfer code" many times a second has lost its
  device's USB link; reconnecting the driver does not help and resetting the USB port can hang the device
  completely. AstroCave says so and asks for the device to be unplugged and plugged back in, then restarts
  its driver when it re-appears.

Recovery runs on its own thread with short, non-blocking INDI commands, so the hub's safety
watchers (the mount guard) keep running throughout.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from acave_devices import plan, ports
from acave_devices.indi import Message

from .config import ApiConfig
from .hub import DeviceHub

log = logging.getLogger(__name__)
LINK_ERROR_MARKS = ("Serial write error", "Serial read error", "Handshake failed")
DEVICE_ERROR_MARKS = (*LINK_ERROR_MARKS, "Error reading", "TTY error", "tty_read", "Timeout error")
USB_FROZEN_MARKS = ("Unknown transfer code",)  # ZWO SDK: its USB reads keep failing; only a replug clears it
USB_SETTLE_S = 5.0  # after a new USB device appears, let it enumerate before restarting a driver
DRIVER_RESTART_GAP_S = 60.0
MISSING_RESTARTS = 3  # driver restarts for a device gone from INDI, per outage
SILENT_S = 60.0  # a connected device quiet this long is asked whether its driver is still there
PING_ANSWER_S = 20.0  # ... and a driver that has not answered by then, while others did, missed once
PING_MISSES = 2  # missed this many times in a row: asked once more ...
FINAL_WAIT_S = 45.0  # ... and given this long before its driver is restarted (restarting idle accessory
                     # drivers on every slow answer caused far too many restarts: a slow answer is now logged, not "fixed")
LATE_ANSWER_S = 5.0  # an answer slower than this is logged with its delay (to learn how slow the drivers get)
HUB_BUSY_S = 2.0  # the hub read nothing for this long (a call holding it): nobody's silence counts
BUSY_PROPS = (("CCD_VIDEO_STREAM", "STREAM_ON"), ("RECORD_STREAM", "RECORD_ON"), ("RECORD_STREAM", "RECORD_FRAME_ON"),
              ("RECORD_STREAM", "RECORD_DURATION_ON"))   # a camera at work talks on its own connection: not asked


def _fifo_write(path: str, line: str, patience_s: float = 3.0) -> None:
    """Write one command to indiserver's control FIFO. indiserver closes and reopens its end after each
    writer leaves, so for a moment there is no reader (ENXIO on open), or the reader we opened against
    goes away before we write (EPIPE): try again briefly."""
    end = time.monotonic() + patience_s
    while True:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
            try:
                os.write(fd, line.encode())
                return
            finally:
                os.close(fd)
        except OSError as exc:
            if exc.errno not in (errno.ENXIO, errno.EPIPE) or time.monotonic() > end:
                raise
            time.sleep(0.05)


def driver_snapshot(driver: str, proc: Path = Path("/proc")) -> str:
    """What a driver process is doing: its state and where each thread waits (e.g. "S hid_read", "D usb_..."),
    to learn why a driver stops answering."""
    out = []
    try:
        pids = [p for p in proc.iterdir() if p.name.isdigit()]
    except OSError:
        return "no /proc"
    for p in pids:
        try:
            cmd = (p / "cmdline").read_bytes().split(b"\0")[0].decode(errors="replace")
        except OSError:
            continue
        if Path(cmd).name != driver:
            continue
        threads = []
        for t in sorted((p / "task").iterdir()) if (p / "task").is_dir() else []:
            try:
                st = (t / "stat").read_text().rsplit(")", 1)[1].split()[0]
                wchan = (t / "wchan").read_text().strip() or "-"
            except OSError:
                continue
            threads.append(f"{st} {wchan}")
        out.append(f"pid {p.name}: " + ", ".join(threads[:12]))
    return "; ".join(out) or f"{driver}: no such process"


@dataclass
class Tracker:
    state: str = "unknown"  # unknown | ok | down | missing | recovering
    seen_ok: bool = False
    since: float = 0.0  # when the current bad state began
    attempts: int = 0
    next_try: float = 0.0
    ok_since: float = 0.0
    alarmed: bool = False  # the alarm for the current bad state has been raised
    ping_at: float = 0.0  # when its driver was last asked whether it is still there
    misses: int = 0  # asks in a row it did not answer while others did
    final_at: float = 0.0  # when it was asked the last time before a restart
    missing_restarts: int = 0  # driver restarts tried while the device is missing from INDI


class HealthService:
    def __init__(self, hub: DeviceHub, cfg: ApiConfig, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.hub, self.cfg, self.hcfg = hub, cfg, cfg.health
        # a role may reconnect its own way (the mount by USB or its network, as configured); the hook
        # returns True when it handled it (or a switch is under way: hands off)
        self.reconnect_hooks: dict = {}
        self.clock, self.sleep = clock, sleep
        self.started = clock()
        self.quiet: Callable[[], str] | None = None   # e.g. "an install is running" (app.py)
        self.problems: list[dict] = []  # what is wrong right now
        self.alarms: deque[dict] = deque(maxlen=50)  # what happened (newest last)
        self.pb = Tracker()
        self.volts_bad_since = 0.0
        self.volts_alarmed = False
        self.devices: dict[str, Tracker] = {}
        self.checks: list[tuple[str, Callable[[], str]]] = []  # (name, fn -> problem text or "") from other services
        self._check_alarmed: set[str] = set()
        self._errors: deque[float] = deque(maxlen=500)  # arrival times of power-box link errors
        self._dev_errors: dict[str, deque[float]] = {}  # INDI device -> arrival times of link errors
        self._frozen: dict[str, deque[float]] = {}  # INDI device -> arrival times of "USB link froze" lines
        self._frozen_drivers: set[str] = set()  # restart these once their device is plugged back in
        self.usb_root = "/sys/bus/usb/devices"
        self._usb: set[str] | None = None
        self._usb_new_at = 0.0
        self._driver_restarted: dict[str, float] = {}
        self._recovering: threading.Thread | None = None
        self.scan = None  # serial devices on USB (tests); default: acave_devices.identify.scan()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # warnings muted on this rig, by
        # their "what" (a role, "powerbox", "pi_power", "drive", ...). Kept across restarts; a muted warning leaves the
        # banner and sounds no alarm, but stays in the log and in the muted list (one click to unmute)
        self.muted_file = Path(cfg.state_dir) / "health_muted.json"
        self.muted: dict[str, dict] = self._load_muted()
        self.muted_now: list[dict] = []   # muted warnings that are true right now
        hub.on_message(self._message)

    def _load_muted(self) -> dict[str, dict]:
        try:
            d = json.loads(self.muted_file.read_text())
            return {str(k): dict(v) for k, v in d.items()} if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def mute(self, what: str, mute: bool = True) -> dict:
        what = str(what or "").strip()[:60]
        if not what:
            raise ValueError("which warning? (its 'what')")
        if mute:
            text = next((p["text"] for p in self.problems + self.muted_now if p.get("what") == what), "")
            self.muted[what] = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "text": text[:300]}
            self.problems = [p for p in self.problems if p.get("what") != what]
        else:
            self.muted.pop(what, None)
        try:
            self.muted_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.muted_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.muted, indent=1))
            os.replace(tmp, self.muted_file)
        except OSError as exc:
            log.warning("health: muted warnings not saved: %s", exc)
        log.info("health: %s %s", "muted" if mute else "unmuted", what)
        return self.status()

    # ---------------------------------------------------------------- input
    def _message(self, m: Message) -> None:  # hub worker thread
        if any(k in m.text for k in USB_FROZEN_MARKS):
            self._frozen.setdefault(m.device, deque(maxlen=500)).append(self.clock())
            return
        if m.device == self.cfg.devices.powerbox.device and any(k in m.text for k in LINK_ERROR_MARKS):
            self._errors.append(self.clock())
        elif any(k in m.text for k in DEVICE_ERROR_MARKS):
            self._dev_errors.setdefault(m.device, deque(maxlen=500)).append(self.clock())

    QUIET_FACTOR = 3.0   # device alarms wait 3 x the start-up grace after AstroCave starts (270 s)

    def quiet_reason(self) -> str:
        """While an install
        runs, and for the first few minutes after AstroCave starts, the devices are expected to drop and come back.
        Their alarms are logged, not sent; a device still down after that alarms as usual."""
        try:
            reason = (self.quiet or (lambda: ""))() if getattr(self, "quiet", None) else ""
        except Exception:  # noqa: BLE001
            reason = ""
        if reason:
            return reason
        if self.clock() - self.started < self.QUIET_FACTOR * self.hcfg.startup_grace_s:
            return "AstroCave has just started"
        return ""

    def _alarm(self, text: str, level: str = "bad", device: str = "", what: str = "") -> bool:
        """Raise an alarm; False when it was only logged (a device's alarm in the quiet period)."""
        if what and what in getattr(self, "muted", {}) and level in ("bad", "warn"):
            level = "info"   # a muted warning: logged, no alarm sound
        quiet = self.quiet_reason() if what and what != "nightwatch" and level in ("bad", "warn", "ok") else ""
        if quiet:
            log.info("health (quiet: %s): %s%s", quiet, text, f" [{device}]" if device else "")
            return False
        (log.warning if level == "bad" else log.info)("health: %s%s", text, f" [{device}]" if device else "")
        a = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "text": text, "level": level}
        if device:
            a["device"] = device
        self.alarms.append(a)
        hook = getattr(self, "on_alarm", None)   # the phone (notify.py)
        if hook is not None:
            try:
                hook(a)
            except Exception as exc:  # noqa: BLE001 - an alert that cannot go out never stops the health checks
                log.warning("health: alarm hook: %s", exc)
        return True

    def _backoff(self, attempts: int) -> float:
        return min(self.hcfg.retry_max_s, self.hcfg.retry_s * 2 ** max(0, attempts - 1))

    def _connected(self, dev: str) -> bool:
        p = self.hub.prop(dev, "CONNECTION")
        return bool(p and p.values.get("CONNECT") is True and p.state != "Alert")

    # ---------------------------------------------------------------- checks
    def check(self) -> None:
        """One pass over everything (called every ``period_s``)."""
        now, problems = self.clock(), []
        if not self.hub.connected:
            self.problems = [{"what": "indiserver", "text": f"not connected to indiserver ({self.hub.last_error})"}]
            return
        if self.cfg.devices.powerbox.enabled:
            self._check_powerbox(now, problems)
        if not (self._recovering and self._recovering.is_alive()):  # devices behind the box wait for it
            for d in self.cfg.devices.devices:
                if d.connect:
                    self._check_device(d, now, problems)
            self._check_new_usb(now)
        for name, fn in self.checks:
            try:
                text = fn()
            except Exception as exc:  # noqa: BLE001 - a broken check is itself a problem
                text = f"{name} check failed: {exc}"
            if text:
                problems.append({"what": name, "text": text})
                if name not in self._check_alarmed:
                    self._check_alarmed.add(name)
                    self._alarm(text, "info" if name in self.muted else "bad")
            elif name in self._check_alarmed:
                self._check_alarmed.discard(name)
                self._alarm(f"{name} is fine again", "ok")
        self.muted_now = [p for p in problems if p.get("what") in self.muted]
        self.problems = [p for p in problems if p.get("what") not in self.muted]

    def _check_powerbox(self, now: float, problems: list[dict]) -> None:
        pb, tr, h = self.cfg.devices.powerbox, self.pb, self.hcfg
        if self._recovering and self._recovering.is_alive():
            problems.append({"what": "powerbox", "text": "power box link lost: reconnecting"})
            return
        if pb.device not in self.hub.devices():
            problems.append({"what": "powerbox", "text": f"power box driver not running (no INDI device {pb.device!r})"})
            return
        while self._errors and now - self._errors[0] > h.link_window_s:
            self._errors.popleft()
        connected = self._connected(pb.device)
        why = ""
        if len(self._errors) >= h.link_errors:
            why = f"{len(self._errors)} serial errors in {h.link_window_s:.0f} s"
        elif not connected and (tr.seen_ok or now - self.started > h.startup_grace_s):
            why = "the driver reports it disconnected"
        if why:
            if tr.state != "down":
                tr.state, tr.since = "down", now
                self._alarm(f"power box link lost ({why})", what="powerbox")
            problems.append({"what": "powerbox", "text": f"power box link lost ({why})"})
            if h.reconnect_powerbox and now >= tr.next_try:
                tr.attempts += 1
                tr.next_try = now + self._backoff(tr.attempts)
                self._recovering = threading.Thread(target=self._recover_powerbox, args=(tr.attempts,),
                                                    name="powerbox-recovery", daemon=True)
                self._recovering.start()
            return
        if not connected:
            return  # still starting up
        if tr.state == "down":
            self._alarm("power box link restored", "ok", what="powerbox")
        if tr.state != "ok":
            tr.state, tr.ok_since = "ok", now
        tr.seen_ok = True
        if tr.attempts and now - tr.ok_since > h.retry_max_s:
            tr.attempts = 0  # stable again: the next failure starts with short retries
        self._check_volts(pb.device, now, problems)

    def _check_volts(self, dev: str, now: float, problems: list[dict]) -> None:
        v = self.hub.values(dev, "POWER_SENSORS").get("SENSOR_VOLTAGE")
        h = self.hcfg
        if not isinstance(v, (int, float)) or h.min_input_volts <= v <= h.max_input_volts:
            if self.volts_alarmed and isinstance(v, (int, float)):
                self._alarm(f"power box input back to {v:.2f} V", "ok")
            self.volts_bad_since, self.volts_alarmed = 0.0, False
            return
        self.volts_bad_since = self.volts_bad_since or now
        if now - self.volts_bad_since < h.settle_s:
            return
        sens = self.hub.values(dev, "POWER_SENSORS")
        i, w = sens.get("SENSOR_CURRENT"), sens.get("SENSOR_POWER")
        if isinstance(i, (int, float)) and isinstance(w, (int, float)) and v and abs(i * 1000 - v) < 0.01 \
                and abs(w * 1000 - v) < 0.01:
            # volts, amps and watts all the same raw number (e.g. 1.56 / 0.00156 / 0.00156): not a measurement
            # a faulty sensor, not a power problem: say so once (alarm log) rather than as a standing error
            if not self.volts_alarmed:
                self.volts_alarmed = True
                self._alarm(f"power box sensors are stuck (input {v:.2f}, current {i:g}, power {w:g}: one raw value): "
                            "AstroCave cannot check the 12 V input. If the DC outputs work, the box's power sensor is "
                            "faulty; a 10 s power cycle of the box may clear it", "warn")
            return
        if v < 5:
            text = (f"power box input reads {v:.2f} V: its 12 V supply is missing or its power sensor has failed. "
                    "The DC outputs (and the dew heater) may have no power; check the 12 V lead and supply")
        elif v < h.min_input_volts:
            text = f"power box input is low: {v:.2f} V (minimum {h.min_input_volts:.1f} V)"
        else:
            text = f"power box input is high: {v:.2f} V (maximum {h.max_input_volts:.1f} V)"
        problems.append({"what": "power", "text": text})
        if not self.volts_alarmed:
            self.volts_alarmed = True
            self._alarm(text)

    def _check_device(self, d, now: float, problems: list[dict]) -> None:
        tr = self.devices.setdefault(d.role, Tracker())
        h = self.hcfg
        name = next((n for n in sorted(self.hub.devices()) if n.startswith(tuple(d.prefixes))), None)
        if name and self.link_frozen(name):
            label = d.role.replace("_", " ")
            text = (f"{label}: its USB link froze (the driver cannot read it). Unplug its USB cable "
                    f"(and power) for 10 s and plug it back in; AstroCave then restarts its driver")
            problems.append({"what": d.role, "text": text})
            self._frozen_drivers.add(d.driver)
            if tr.state != "frozen":
                tr.state, tr.since = "frozen", now
                self._alarm(text, what=d.role)
            return
        if name and self._connected(name) and self._link_storm(name, now):
            label = d.role.replace("_", " ")
            text = f"{label}: its driver keeps failing to read it (USB link lost?): reconnecting"
            problems.append({"what": d.role, "text": text})
            if tr.state != "down":
                tr.state, tr.since = "down", now
            if h.reconnect_devices and now >= tr.next_try:
                tr.attempts += 1
                tr.next_try = now + self._backoff(tr.attempts)
                self._alarm(f"{text} (attempt {tr.attempts})", "warn", what=d.role)
                self._dev_errors.pop(name, None)
                threading.Thread(target=self._reconnect, args=(name, d), name="device-reconnect", daemon=True).start()
            return
        if name and self._connected(name) and self._hung(d, name, tr, now, problems):
            return
        if name and self._connected(name):
            tr.missing_restarts = 0
            if tr.state in ("down", "missing", "hung"):
                self._alarm(f"{d.role.replace('_', ' ')} is connected again", "ok", device=name, what=d.role)
            if tr.state != "ok":
                tr.state, tr.ok_since = "ok", now
            tr.seen_ok = True
            if tr.attempts and now - tr.ok_since > h.retry_max_s:
                tr.attempts = 0
            return
        if not tr.seen_ok and now - self.started < h.startup_grace_s:
            return  # bring-up may still be connecting it
        label = d.role.replace("_", " ")
        if name is None and not tr.seen_ok and getattr(d, "optional", False):
            return  # an optional device (e.g. a rotator used on another rig) that is not plugged in
        if name is None:
            if tr.state != "missing":
                tr.state, tr.since, tr.alarmed = "missing", now, False
            if now - tr.since >= h.settle_s:
                text = f"{label} not found in INDI (unplugged, or its USB power is off?)"
                problems.append({"what": d.role, "text": text})
                if not tr.alarmed:
                    tr.alarmed = self._alarm(text, what=d.role)   # quiet: asked again on the next pass
                # after a power-box / USB reset a mount can stay gone from INDI for hours if nothing is
                # tried again. A device seen before and missing now: its driver is
                # restarted, up to MISSING_RESTARTS times per outage, spaced, and never under another busy device
                driver = getattr(d, "driver", "")
                if (h.reconnect_devices and tr.seen_ok and driver and tr.missing_restarts < MISSING_RESTARTS
                        and now >= tr.next_try and now - self._driver_restarted.get(driver, -1e9) >= DRIVER_RESTART_GAP_S
                        and not self._shared_at_work(driver, "")):
                    tr.missing_restarts += 1
                    tr.next_try = now + self._backoff(tr.missing_restarts)
                    self._driver_restarted[driver] = now
                    threading.Thread(target=self._restart_driver, args=(
                        driver, d.role, f"it is gone from INDI (try {tr.missing_restarts} of {MISSING_RESTARTS})"),
                        name="driver-restart", daemon=True).start()
            return
        if tr.state != "down":
            tr.state, tr.since = "down", now
        # no maker in the words: the name is the configured
        # driver's device, not necessarily what is on the cable; it stays as a detail
        problems.append({"what": d.role, "text": f"{label} is disconnected", "device": name})
        if not h.reconnect_devices or now - tr.since < h.settle_s or now < tr.next_try:
            return
        tr.attempts += 1
        tr.next_try = now + self._backoff(tr.attempts)
        self._alarm(f"{label} disconnected: reconnecting (attempt {tr.attempts})", "warn", device=name, what=d.role)
        driver = getattr(d, "driver", "")
        if self.hub.prop(name, "CONNECTION") is None and driver and not self._driver_shared(driver, name):
            # a USB fault can leave a driver running with none of its properties, so reconnects
            # each fail with "CONNECTION is not defined"; only a fresh driver brings it back
            if now - self._driver_restarted.get(driver, -1e9) >= DRIVER_RESTART_GAP_S:
                self._driver_restarted[driver] = now
                threading.Thread(target=self._restart_driver, args=(driver, d.role, "its driver lost it"),
                                 name="driver-restart", daemon=True).start()
            return
        if getattr(d, "usb_ids", None):  # it may be on another port now
            threading.Thread(target=self._reconnect, args=(name, d), name="device-reconnect", daemon=True).start()
            return
        try:
            self.hub.call(lambda c: c.send(name, "CONNECTION", {"CONNECT": True}), timeout=10)
        except Exception as exc:  # noqa: BLE001 - retried later
            self._alarm(f"could not send reconnect to {name}: {exc}", what=d.role)

    def _hung(self, d, name: str, tr: Tracker, now: float, problems: list[dict]) -> bool:
        """Has the device's driver stopped answering? Its last properties still say "connected", so nothing else
        notices (a camera driver can hang after a stopped recording; its cameras are then gone from INDI
        while AstroCave still shows them connected). A device quiet for SILENT_S is asked for its CONNECTION; one that has
        not answered within PING_ANSWER_S, while other devices were heard, misses once; PING_MISSES in a row and its
        driver is restarted. Not counted: silence while the hub reads nothing (a call holding it: counting it
        once restarted the filter wheel's and the camera's drivers that way, mid-video), an ask that could
        not be sent, and a camera streaming, recording or exposing (its frames come on another connection)."""
        hub = self.hub
        if now - getattr(hub, "pumped_at", now) > HUB_BUSY_S or self._at_work(name):
            tr.ping_at, tr.misses = 0.0, 0
            return False
        heard = hub.heard.setdefault(name, now)
        if now - heard < SILENT_S:
            tr.ping_at, tr.misses = 0.0, 0
            return False
        if tr.final_at:
            return self._final_ask(d, name, tr, now, heard, problems)
        if tr.ping_at and heard >= tr.ping_at:   # it answered
            if heard - tr.ping_at > LATE_ANSWER_S or tr.misses:
                log.info("health: %s answered after %.0f s (%d missed ask(s) before)", name, heard - tr.ping_at,
                         tr.misses)
            tr.ping_at, tr.misses = 0.0, 0
            return False
        if tr.ping_at and now - tr.ping_at >= PING_ANSWER_S:
            others = max((t for n, t in hub.heard.items() if n != name), default=0.0)
            if others > tr.ping_at:   # the hub heard others meanwhile: this one did not answer
                tr.misses += 1
            tr.ping_at = 0.0
        if not tr.ping_at and tr.misses < PING_MISSES:
            try:
                hub.ping(name)
                tr.ping_at = now
            except Exception as exc:  # noqa: BLE001 - not asked: nothing counted, asked again next time
                log.info("health: could not ask %s whether it is there: %s", name, exc)
            return False
        if tr.misses < PING_MISSES:
            return False
        try:   # one last ask, and a long wait, before a restart (an idle driver may only be slow)
            hub.ping(name)
        except Exception as exc:  # noqa: BLE001 - not asked: start over
            log.info("health: could not ask %s whether it is there: %s", name, exc)
            tr.misses = 0
            return False
        tr.final_at, tr.ping_at = now, 0.0
        log.info("health: %s missed %d asks: asking once more, %.0f s before its driver is restarted", name,
                 tr.misses, FINAL_WAIT_S)
        return False

    def _final_ask(self, d, name: str, tr: Tracker, now: float, heard: float, problems: list[dict]) -> bool:
        if heard >= tr.final_at:
            log.warning("health: %s answered the last ask after %.0f s: driver left running (slow, not hung)",
                        name, heard - tr.final_at)
            tr.final_at, tr.ping_at, tr.misses = 0.0, 0.0, 0
            return False
        if now - tr.final_at < FINAL_WAIT_S:
            return False
        others = max((t for n, t in self.hub.heard.items() if n != name), default=0.0)
        if others <= tr.final_at:   # nobody was heard: the hub, not this driver
            tr.final_at, tr.ping_at, tr.misses = 0.0, 0.0, 0
            return False
        label, driver = d.role.replace("_", " "), getattr(d, "driver", "")
        log.warning("health: %s silent %.0f s after the last ask; %s", name, now - tr.final_at,
                    driver_snapshot(driver) if driver else "no driver named")
        for m in self.hub.device_messages(name, 5):
            log.warning("health: %s said before: %s", name, m.get("text", m))
        tr.final_at = 0.0
        text = f"{label}: its driver stopped answering"
        problems.append({"what": d.role, "text": text + (f": restarting it ({driver})" if driver else "")})
        if tr.state != "hung":
            tr.state, tr.since = "hung", now
        working = self._shared_at_work(driver, name) if driver else ""
        if working:
            # a guide camera going quiet must not restart a driver shared with the main camera:
            # restarting indi_asi_ccd drops the other camera too, mid-plan (cooler warms, a frame is lost). The other camera's
            # work comes first: only this device is disconnected and connected again
            tr.ping_at, tr.misses = 0.0, 0
            self._alarm(f"{label}: its driver stopped answering; not restarting {driver}: it also runs {working}. "
                        f"Reconnecting {label} only", "warn", device=name, what=d.role)
            threading.Thread(target=self._reconnect, args=(name, d), name="reconnect", daemon=True).start()
            return True
        if driver and now - self._driver_restarted.get(driver, -1e9) >= DRIVER_RESTART_GAP_S:
            self._driver_restarted[driver] = now
            tr.ping_at, tr.misses = 0.0, 0
            threading.Thread(target=self._restart_driver, args=(driver, d.role, "its driver stopped answering"),
                             name="driver-restart", daemon=True).start()
        return True

    def _at_work(self, name: str) -> bool:
        """A camera streaming or recording, or exposing (Busy), talks on its own connection: not asked."""
        if any(self.hub.values(name, prop).get(el) is True for prop, el in BUSY_PROPS):
            return True
        p = self.hub.prop(name, "CCD_EXPOSURE")
        return bool(p and p.state == "Busy")

    def link_frozen(self, name: str) -> bool:
        """Is this INDI device's USB link frozen right now (a burst of SDK transfer errors)?"""
        q, now = self._frozen.get(name), self.clock()
        while q and now - q[0] > self.hcfg.link_window_s:
            q.popleft()
        return bool(q) and len(q) >= self.hcfg.link_errors

    # ------------------------------------------------------- late USB devices
    def _usb_devices(self) -> set[str]:
        out: set[str] = set()
        try:
            entries = os.listdir(self.usb_root)
        except OSError:
            return out
        for e in entries:
            try:
                ids = [Path(self.usb_root, e, f).read_text().strip() for f in ("idVendor", "idProduct", "devnum")]
            except OSError:
                continue  # interfaces and hubs' ports have no ids
            out.add(":".join([e, *ids]))
        return out

    def _check_new_usb(self, now: float) -> None:
        seen = self._usb_devices()
        if self._usb is None:
            self._usb = seen
            return
        if seen - self._usb:
            self._usb_new_at = now
        self._usb = seen
        if not self._usb_new_at or now - self._usb_new_at < USB_SETTLE_S:
            return
        self._usb_new_at = 0.0
        present = self.hub.devices()
        running = {p.values.get("DRIVER_EXEC") for (_, name), p in self.hub.snapshot().items() if name == "DRIVER_INFO"}
        for d in self.cfg.devices.devices:
            frozen = d.driver in self._frozen_drivers
            if not d.connect or (not frozen and any(n.startswith(tuple(d.prefixes)) for n in present)):
                continue
            if d.driver in running and not frozen:
                continue  # it runs other devices (ZWO's camera/focuser/wheel drivers also find new ones themselves)
            if now - self._driver_restarted.get(d.driver, -1e9) < DRIVER_RESTART_GAP_S:
                continue
            busy = self._shared_at_work(d.driver, "")
            if busy:   # never drop a working camera to bring back another on the same driver
                log.warning("health: %s not restarted for %s: it also runs %s", d.driver, d.role, busy)
                continue
            self._driver_restarted[d.driver] = now
            self._frozen_drivers.discard(d.driver)
            threading.Thread(target=self._restart_driver, args=(d.driver, d.role), name="driver-restart",
                             daemon=True).start()

    def _shared_at_work(self, driver: str, name: str) -> str:
        """Another connected device of the same driver that is busy: exposing, streaming or recording, or a camera
        with its cooler on (a plan's, a calibration's). "" when none: then the driver may be restarted."""
        for (n, pn), p in self.hub.snapshot().items():
            if pn != "DRIVER_INFO" or n == name or p.values.get("DRIVER_EXEC") != driver or not self._connected(n):
                continue
            if self._at_work(n):
                return f"{n} (exposing)"
            if self.hub.values(n, "CCD_COOLER").get("COOLER_ON") is True:
                return f"{n} (cooled)"
        return ""

    def _driver_shared(self, driver: str, name: str) -> bool:
        """Does ``driver`` also run another connected device (a restart would drop it too)?"""
        return any(pn == "DRIVER_INFO" and n != name and p.values.get("DRIVER_EXEC") == driver and self._connected(n)
                   for (n, pn), p in self.hub.snapshot().items())

    def _restart_driver(self, driver: str, role: str, why: str = "a USB device was plugged in") -> None:
        if not re.fullmatch(r"[\w.+-]+", driver):
            return
        self._alarm(f"{role.replace('_', ' ')}: {why}; restarting its driver ({driver})", "warn")
        path = self.cfg.devices.indi.control_fifo
        try:
            # a restart can leave TWO indi_asi_ccd copies running; both
            # touch the same camera (many USB resets, random exposure errors). Stop until none is left, start one,
            # and check: a second copy is stopped again and said.
            for _ in range(3):
                _fifo_write(path, f"stop {driver}\n")
                self.sleep(2.0)  # let the old driver let go of its device before the new one opens it
                if self.driver_copies(driver) == 0:
                    break
            _fifo_write(path, f"start {driver}\n")
            self.sleep(3.0)
            n = self.driver_copies(driver)
            if n > 1:
                for _ in range(n):
                    _fifo_write(path, f"stop {driver}\n")
                    self.sleep(2.0)
                _fifo_write(path, f"start {driver}\n")
                self.sleep(3.0)
                self._alarm(f"{driver}: {n} copies were running after its restart: stopped all, started one "
                            f"(now {self.driver_copies(driver)})", "warn")
        except OSError as exc:
            self._alarm(f"could not restart {driver} ({exc}): restart acave-indi, or rerun phase 2 setup "
                        "(it adds INDI's control channel)")

    @staticmethod
    def driver_copies(driver: str) -> int:
        """How many processes of this INDI driver run (-1 when it cannot be told: pgrep missing)."""
        import subprocess  # noqa: PLC0415
        try:
            r = subprocess.run(["pgrep", "-xc", driver[:15]], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return -1
        try:
            return int((r.stdout or "0").strip() or 0)
        except ValueError:
            return -1

    def _link_storm(self, name: str, now: float) -> bool:
        q = self._dev_errors.get(name)
        while q and now - q[0] > self.hcfg.link_window_s:
            q.popleft()
        return bool(q) and len(q) >= self.hcfg.link_errors

    def _reconnect(self, name: str, d=None) -> None:
        """Disconnect and connect a driver so it reopens its port; a serial device listing ``usb_ids`` is
        looked for on every matching port (it may have moved to another USB socket or tty)."""
        hook = self.reconnect_hooks.get(getattr(d, "role", "")) if d is not None else None
        if hook is not None:
            try:
                if hook(name):
                    return
            except Exception as exc:  # noqa: BLE001 - retried later
                self._alarm(f"could not reconnect {name}: {exc}")
                return
        try:
            self.hub.call(lambda c: c.send(name, "CONNECTION", {"DISCONNECT": True}), timeout=10)
            self.sleep(2.0)
            if d is not None and d.usb_ids:
                port = self._attach(name, d.port, d.usb_ids)
                self._alarm(f"{d.role.replace('_', ' ')} reconnected on {port}", "ok", device=name)
                return
            self.hub.call(lambda c: c.send(name, "CONNECTION", {"CONNECT": True}), timeout=10)
        except Exception as exc:  # noqa: BLE001 - retried later
            self._alarm(f"could not reconnect {name}: {exc}")

    def _busy_ports(self, device: str) -> list[str]:
        out = ports.gpsd_ports()
        for d in self.hub.devices():
            p = self.hub.values(d, "DEVICE_PORT").get("PORT")
            if d != device and p and self._connected(d):
                out.append(str(p))
        return out

    def _attach(self, dev: str, port: str, usb_ids: list[str]) -> str:
        """Connect ``dev`` (disconnected) on whichever free port with its USB id its driver accepts."""
        to = self.hcfg.connect_timeout_s

        def try_port(p: str) -> None:
            if self.hub.values(dev, "DEVICE_PORT").get("PORT") != p:
                self.hub.call(lambda c: c.set(dev, "DEVICE_PORT", {"PORT": p}, timeout=5), timeout=10)
            self.hub.call(lambda c: c.send(dev, "CONNECTION", {"CONNECT": True}), timeout=10)
            def state() -> str:
                p = self.hub.prop(dev, "CONNECTION")
                return p.state if p else ""

            self._wait(lambda: state() == "Alert" or (self._connected(dev) and state() == "Ok"), to)
            if self._connected(dev) and state() == "Ok":
                return
            self.hub.call(lambda c: c.send(dev, "CONNECTION", {"DISCONNECT": True}), timeout=10)
            self._wait(lambda: self.hub.values(dev, "CONNECTION").get("CONNECT") is False, 5)
            raise RuntimeError(f"its driver did not connect within {to:.0f} s")

        cands = ports.candidates(usb_ids, port, self._busy_ports(dev), self.scan() if self.scan else None)
        return ports.search(dev, cands, try_port, usb_ids)

    # -------------------------------------------------------------- recovery
    def _wait(self, pred: Callable[[], bool], timeout: float) -> bool:
        end = self.clock() + timeout
        while self.clock() < end:
            if pred():
                return True
            self.sleep(0.25)
        return pred()

    def _recover_powerbox(self, attempt: int) -> None:
        pb, h = self.cfg.devices.powerbox, self.hcfg
        dev = pb.device
        self._alarm(f"reconnecting the power box (attempt {attempt})", "warn")
        try:
            self.hub.call(lambda c: c.send(dev, "CONNECTION", {"DISCONNECT": True}), timeout=10)
            self._wait(lambda: self.hub.values(dev, "CONNECTION").get("CONNECT") is False, 10)
            self._errors.clear()
            port = self._attach(dev, pb.port, pb.usb_ids)
            log.info("power box connected on %s", port)
            self.sleep(h.link_window_s)  # does the link hold?
            if len(self._errors) >= h.link_errors:
                raise RuntimeError("serial errors continue after reconnecting")
            dcs = sorted(set(pb.dc_on) | {c for d in self.cfg.devices.devices for c in d.dc})
            usbs = sorted(set(pb.usb_on) | {d.usb_group for d in self.cfg.devices.devices if d.usb_group})
            to = self.cfg.devices.indi.timeout
            if dcs:
                self.hub.call(lambda c: c.set(dev, "POWER_CHANNELS", {plan.dc(n): True for n in dcs}, timeout=to))
            if usbs:
                self.hub.call(lambda c: c.set(dev, "USB_PORTS", {plan.usb(n): True for n in usbs}, timeout=to))
            self._alarm("power box reconnected and its outputs switched back on", "ok")
            self.sleep(pb.enumerate_wait)  # USB devices behind it re-enumerate before device checks resume
        except Exception as exc:  # noqa: BLE001 - reported; retried with backoff
            self._alarm(f"power box reconnect failed: {exc} (next try in "
                        f"{max(0.0, self.pb.next_try - self.clock()):.0f} s)")

    # ------------------------------------------------------------ lifecycle
    def start(self) -> HealthService:
        if self.hcfg.enabled:
            self._thread = threading.Thread(target=self._run, name="health", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def _run(self) -> None:
        while not self._stop.wait(self.hcfg.period_s):
            try:
                self.check()
            except Exception:  # the monitor must keep running
                log.exception("health check failed")

    def status(self) -> dict:
        now = {p.get("what") for p in self.muted_now}
        return {"enabled": self.hcfg.enabled, "problems": list(self.problems), "alarms": list(self.alarms)[-10:],
                "muted": [{"what": w, **m, "active": w in now} for w, m in sorted(self.muted.items())],
                "powerbox": {"link": self.pb.state, "attempts": self.pb.attempts},
                "devices": {r: {"state": t.state, "attempts": t.attempts} for r, t in self.devices.items()}}


class PiPower:
    """Raspberry Pi supply problems from the firmware (``vcgencmd get_throttled``; needs the video group).

    Bits: 0 under-voltage now, 2 throttled now, 16 under-voltage has happened since boot, 18 throttled
    has happened. A supply dip can reset the Pi without any log entry, so it is worth an alarm. The
    "has happened" bits stay set until the next reboot, so a past dip is reported only until the supply
    has been fine for ``clear_after_s`` (it stays in the alarm log); a dip seen now restarts that wait.
    """

    def __init__(self, run=None, clock=time.monotonic, clear_after_s: float = 600.0) -> None:
        self.run, self.clock, self.clear_after_s = run, clock, clear_after_s
        self.last_bad: float | None = None

    def _read(self) -> str:
        import subprocess  # noqa: PLC0415

        if self.run:
            return self.run()
        try:
            return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True,
                                  timeout=5, check=False).stdout
        except (OSError, subprocess.SubprocessError):
            return ""  # not a Raspberry Pi, or no vcgencmd

    def __call__(self) -> str:
        out = self._read()
        if "=" not in out:
            return ""
        try:
            bits = int(out.split("=", 1)[1].strip(), 16)
        except ValueError:
            return ""
        now = self.clock()
        if bits & 0x1:
            self.last_bad = now
            return "the Raspberry Pi's supply voltage is too low right now (under-voltage): use a stronger 5 V supply or shorter cable"
        if bits & 0x10000:
            if self.last_bad is None:
                self.last_bad = now
            if now - self.last_bad < self.clear_after_s:
                return ("the Raspberry Pi's supply voltage dipped since it started (under-voltage). Dips can reset the Pi "
                        "(e.g. when the mount slews): check the Pi's power supply and cable")
        if bits & 0x4:
            return "the Raspberry Pi is throttling (too hot or low voltage)"
        return ""


def pi_power_problem(run=None) -> str:
    """One-off check (no memory of earlier dips)."""
    return PiPower(run)()

