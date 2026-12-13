"""Focuser and filter wheel: status and simple moves.

Moves are sent without waiting (the page shows the focuser/wheel as moving until the driver
reports done); targets are checked against the device's own limits first.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable

from acave_devices.errors import ConfigError, DeviceError

from .config import ApiConfig
from .files import write_atomic
from .hub import DeviceHub

log = logging.getLogger(__name__)


class _RoleDevice:
    role = ""

    def __init__(self, hub: DeviceHub, cfg: ApiConfig) -> None:
        self.hub, self.cfg = hub, cfg

    def find(self) -> str | None:
        try:
            return self.hub.find(tuple(self.cfg.devices.device(self.role).prefixes))
        except ConfigError:
            return None

    def device(self) -> str:
        name = self.find()
        label = self.role.replace("_", " ")
        if name is None:
            raise DeviceError(f"no {label} in INDI")
        if not self.hub.values(name, "CONNECTION").get("CONNECT"):
            raise DeviceError(f"{name} is not connected")
        return name

    def _num(self, dev: str, prop: str, elem: str) -> float | None:
        v = self.hub.values(dev, prop).get(elem)
        return float(v) if isinstance(v, (int, float)) else None


JUMP_STEPS = 200   # a focuser that comes back this far from its last count has lost its place
MAX_MOVE_STEPS = 1000   # the EAF reports an error on any move over 1000 steps (a 2000-step "put it back" after a
#                         failed Sun refocus failed this way): longer moves go in pieces this long, each one settled
#                         before the next
CHUNK_WAIT_S = 120.0    # a piece not settled within this long: the move fails
MOVE_MISS_STEPS = 50   # a settled move this far from what was asked is logged as a miss


class FocuserService(_RoleDevice):
    """A USB cycle of the SV241's hub can reset the EAF's count (once by ~2600 steps) without the focuser
    moving; if nothing notices, the stored focus positions are all wrong and autofocus starts far off. The last count
    is now kept (state_dir/focuser-last.json); when the focuser connects again with another count, the position is
    flagged lost, an alarm says so, and autofocus runs before the next frames (autofocus.py) and clears it."""
    role = "focuser"

    def __init__(self, hub: DeviceHub, cfg: ApiConfig) -> None:
        super().__init__(hub, cfg)
        self.last_file = cfg.state_dir / "focuser-last.json"
        self.position_jump: dict | None = None
        self.alerts: list[dict] = []
        # A focuser can stop short of the asked position (e.g. at 28752, not 28110). Every move's
        # requested and reported position, once it settles, in focuser-moves.jsonl; a miss is logged and shown
        self.moves_file = cfg.state_dir / "focuser-moves.jsonl"
        self._asked: dict | None = None      # {"position", "from", "t"} of the move under way
        self.last_miss: dict | None = None
        self._checked_for = ""
        try:
            self._saved: dict = json.loads(self.last_file.read_text())
        except (OSError, ValueError):
            self._saved = {}
        if hasattr(hub, "watch"):
            hub.watch(self._watch)

    def _watch(self, c) -> None:  # noqa: ANN001 - IndiClient, in the hub thread on every pump
        try:
            prefixes = tuple(self.cfg.devices.device(self.role).prefixes)
        except ConfigError:
            return
        dev = next((d for d in sorted(c.devices()) if d.startswith(prefixes)), None)
        conn = c.get(dev, "CONNECTION") if dev else None
        if dev is None or not (conn and conn.values.get("CONNECT")):
            self._checked_for = ""   # gone or disconnected: its next count is checked against the last one
            return
        p = c.get(dev, "ABS_FOCUS_POSITION")
        v = p.values.get("FOCUS_ABSOLUTE_POSITION") if p else None
        if not isinstance(v, (int, float)):
            return
        pos, episode = int(v), f"{id(c)}:{dev}"
        last = self._saved.get("position")
        if self._checked_for != episode:
            self._checked_for = episode
            if isinstance(last, (int, float)) and abs(pos - int(last)) > JUMP_STEPS and not self.position_jump:
                self.position_jump = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                      "before": int(last), "now": pos, "steps": pos - int(last)}
                text = (f"the focuser came back at {pos}, {abs(pos - int(last))} steps from its last count "
                        f"({int(last)}): its count was reset (USB/power) or it was moved elsewhere. Stored focus "
                        "positions no longer match: autofocus runs before the next frames")
                self.alerts.append({"utc": self.position_jump["utc"], "text": text, "level": "error"})
                del self.alerts[:-20]
                log.error("focuser position jump: %s", text)
                hook = getattr(self, "on_alarm", None)
                if hook is not None:
                    try:
                        hook(text)
                    except Exception as exc:  # noqa: BLE001 - an alert that cannot go out never stops the focuser
                        log.warning("focuser: alarm hook: %s", exc)
        asked = self._asked
        if asked is not None and p.state != "Busy" and time.monotonic() - asked["t"] > 1.0:
            self._asked = None
            rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "from": asked["from"],
                   "requested": asked["position"], "reported": pos, "miss": pos - asked["position"],
                   "state": p.state}
            try:
                with open(self.moves_file, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            except OSError as exc:
                log.warning("could not write %s: %s", self.moves_file, exc)
            if abs(rec["miss"]) > MOVE_MISS_STEPS:
                self.last_miss = rec
                log.warning("focuser asked for %d, reports %d (%+d steps; from %s)", rec["requested"], pos,
                            rec["miss"], rec["from"])
        if p.state != "Busy" and pos != last:
            self._saved = {"position": pos, "device": dev, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            try:
                write_atomic(self.last_file, json.dumps(self._saved))
            except OSError as exc:
                log.error("could not write %s: %s", self.last_file, exc)

    def focus_found(self) -> None:
        """An autofocus finished: the focuser's count means something again."""
        if self.position_jump:
            log.info("focuser position jump cleared by autofocus")
        self.position_jump = None

    def status(self) -> dict:
        dev = self.find()
        if dev is None:
            return {"device": None}
        pos = self.hub.prop(dev, "ABS_FOCUS_POSITION")
        return {"device": dev, "connected": bool(self.hub.values(dev, "CONNECTION").get("CONNECT")),
                "position": self._num(dev, "ABS_FOCUS_POSITION", "FOCUS_ABSOLUTE_POSITION"),
                "max": self._num(dev, "FOCUS_MAX", "FOCUS_MAX_VALUE"),
                "temperature_c": self._num(dev, "FOCUS_TEMPERATURE", "TEMPERATURE"),
                "moving": bool(pos and pos.state == "Busy"), "alert": bool(pos and pos.state == "Alert"),
                "position_jump": self.position_jump, "last_miss": self.last_miss}

    def move_to(self, position: int) -> dict:
        dev = self.device()
        top = self._num(dev, "FOCUS_MAX", "FOCUS_MAX_VALUE")
        if position < 0 or (top is not None and position > top):
            raise ConfigError(f"focuser position must be 0-{top:.0f}" if top is not None else "position must be >= 0")
        was = self._num(dev, "ABS_FOCUS_POSITION", "FOCUS_ABSOLUTE_POSITION")
        self._aborted = False
        at = was
        while at is not None and abs(int(position) - int(at)) > MAX_MOVE_STEPS:
            step = int(at) + (MAX_MOVE_STEPS if position > at else -MAX_MOVE_STEPS)
            log.info("%s -> %d (a piece of the move to %d)", dev, step, position)
            self.hub.call(lambda c, v=step: c.send(dev, "ABS_FOCUS_POSITION", {"FOCUS_ABSOLUTE_POSITION": v}))
            at = self._settle(dev, step)
        self.hub.call(lambda c: c.send(dev, "ABS_FOCUS_POSITION", {"FOCUS_ABSOLUTE_POSITION": int(position)}))
        self._asked = {"position": int(position), "from": None if was is None else int(was), "t": time.monotonic()}
        log.info("%s -> %d", dev, position)
        return {"device": dev, "target": int(position)}

    def _settle(self, dev: str, target: int) -> float:
        """Wait for one piece of a long move to finish; its position. A move that errors or never settles fails."""
        t0 = time.monotonic()
        busy = False
        while time.monotonic() - t0 < CHUNK_WAIT_S:
            if getattr(self, "_aborted", False):
                raise DeviceError(f"{dev}: the move was stopped")
            p = self.hub.prop(dev, "ABS_FOCUS_POSITION")
            state = getattr(p, "state", None)
            pos = self._num(dev, "ABS_FOCUS_POSITION", "FOCUS_ABSOLUTE_POSITION")
            if state == "Alert":
                raise DeviceError(f"{dev} reported an error moving to {target} (at {pos})")
            if state == "Busy":
                busy = True
            elif pos is not None and (busy or abs(pos - target) <= MOVE_MISS_STEPS * 2 or time.monotonic() - t0 > 3):
                return pos
            time.sleep(0.25)
        raise DeviceError(f"{dev} did not finish moving to {target} within {CHUNK_WAIT_S:.0f} s")

    def move_by(self, steps: int) -> dict:
        dev = self.device()
        pos = self._num(dev, "ABS_FOCUS_POSITION", "FOCUS_ABSOLUTE_POSITION")
        if pos is None:
            raise DeviceError(f"{dev} has not reported its position")
        top = self._num(dev, "FOCUS_MAX", "FOCUS_MAX_VALUE")
        target = max(0, int(pos) + int(steps))
        if top is not None:
            target = min(int(top), target)
        return self.move_to(target)

    def abort(self) -> None:
        self._aborted = True
        dev = self.device()
        self.hub.call(lambda c: c.send(dev, "FOCUS_ABORT_MOTION", {"ABORT": True}))


class WheelService(_RoleDevice):
    role = "filter_wheel"

    def __init__(self, hub: DeviceHub, cfg: ApiConfig) -> None:
        super().__init__(hub, cfg)
        self.after_change: Callable[[int | None, int], None] | None = None  # (old slot, new slot), e.g. focus offsets
        self.file = cfg.state_dir / "wheel.json"
        self.default_slot: int | None = None   # the filter to start with (start-up, solar mode); None: leave it
        try:
            self.default_slot = json.loads(self.file.read_text()).get("default_slot")
        except (OSError, ValueError):
            pass

    def set_default(self, slot: int | None) -> dict:
        """The filter the wheel goes to when AstroCave starts and when solar mode begins (None: none)."""
        if slot is not None:
            n = len(self.names(self.device()))
            if not 1 <= int(slot) <= max(n, 1):
                raise ConfigError(f"filter slot must be 1-{n}")
            slot = int(slot)
        self.default_slot = slot
        write_atomic(self.file, json.dumps({"default_slot": slot}))
        log.info("default filter: %s", f"slot {slot}" if slot else "none")
        return self.status()

    def go_default(self, why: str) -> bool:
        """Turn to the default filter (if one is set and it is not already in); True when it moved."""
        dev = self.find()
        if not self.default_slot or dev is None or not self.hub.values(dev, "CONNECTION").get("CONNECT"):
            return False
        cur = self._num(dev, "FILTER_SLOT", "FILTER_SLOT_VALUE")
        if cur is not None and int(cur) == self.default_slot:
            return False
        self.set_slot(self.default_slot)
        log.info("%s: default filter (slot %d) for %s", dev, self.default_slot, why)
        return True

    DARK_WORDS = ("dark", "blank", "cap", "shut", "closed")
    LIGHT_PREFER = ("raw", "clear", "l", "lum", "luminance", "uv/ir", "uvir", "ir cut", "ircut", "none", "empty")

    @classmethod
    def is_dark(cls, name: str | None) -> bool:
        return bool(name) and any(w in str(name).lower() for w in cls.DARK_WORDS)

    def off_dark(self, why: str, timeout_s: float = 60.0) -> str:
        """A Sun watch started with the wheel still on Dark from the night's darks sits at
        "waiting for the Sun: no reading yet". Before light is needed: off a dark slot to the default filter, else
        the first plain one (Raw, Clear, L, UV/IR...); a message when it moved, "" when nothing was needed; raises
        when the wheel is on a dark slot and there is nothing to turn to."""
        dev = self.find()
        if dev is None or not self.hub.values(dev, "CONNECTION").get("CONNECT"):
            return ""
        names = self.names(dev)
        cur = self._num(dev, "FILTER_SLOT", "FILTER_SLOT_VALUE")
        if cur is None or not 0 < int(cur) <= len(names) or not self.is_dark(names[int(cur) - 1]):
            return ""
        to = None
        if self.default_slot and 0 < self.default_slot <= len(names) and not self.is_dark(names[self.default_slot - 1]):
            to = self.default_slot
        else:
            low = [n.strip().lower() for n in names]
            for want in self.LIGHT_PREFER:
                if want in low:
                    to = low.index(want) + 1
                    break
        if to is None:
            raise DeviceError(f"the filter wheel is on {names[int(cur) - 1]} (no light gets through) and there is no "
                              "plain filter to turn to: choose a filter first")
        self.set_slot(to)
        self.wait_for(to, timeout_s)
        msg = f"filter wheel turned from {names[int(cur) - 1]} to {names[to - 1]} for {why}"
        log.info("%s: %s", dev, msg)
        return msg

    def names(self, dev: str) -> list[str]:
        vals = self.hub.values(dev, "FILTER_NAME")
        keys = sorted(vals, key=lambda k: int(k.rsplit("_", 1)[-1]) if k.rsplit("_", 1)[-1].isdigit() else 0)
        return [str(vals[k]) for k in keys]

    def status(self) -> dict:
        dev = self.find()
        if dev is None:
            return {"device": None, "default_slot": self.default_slot}
        slot = self.hub.prop(dev, "FILTER_SLOT")
        cur = self._num(dev, "FILTER_SLOT", "FILTER_SLOT_VALUE")
        names = self.names(dev)
        return {"device": dev, "connected": bool(self.hub.values(dev, "CONNECTION").get("CONNECT")),
                "slot": int(cur) if cur is not None else None, "names": names, "default_slot": self.default_slot,
                "filter": names[int(cur) - 1] if cur is not None and 0 < cur <= len(names) else None,
                "moving": bool(slot and slot.state == "Busy"), "alert": bool(slot and slot.state == "Alert")}

    def rename(self, names: list[str]) -> dict:
        """Change the filter names (kept in the driver's saved configuration)."""
        dev = self.device()
        vals = self.hub.values(dev, "FILTER_NAME")
        keys = sorted(vals, key=lambda k: int(k.rsplit("_", 1)[-1]) if k.rsplit("_", 1)[-1].isdigit() else 0)
        if len(names) != len(keys):
            raise ConfigError(f"give {len(keys)} filter names (one per slot)")
        clean = [" ".join(str(n).split())[:32] for n in names]
        if any(not n for n in clean):
            raise ConfigError("filter names cannot be empty")
        to = self.cfg.devices.indi.timeout

        def apply(c) -> None:
            c.set(dev, "FILTER_NAME", dict(zip(keys, clean, strict=True)), timeout=to)
            if c.get(dev, "CONFIG_PROCESS"):
                c.set(dev, "CONFIG_PROCESS", {"CONFIG_SAVE": True}, timeout=to, expect=lambda p: True)

        self.hub.call(apply)
        log.info("%s filter names: %s", dev, ", ".join(clean))
        return {"device": dev, "names": clean}

    def set_slot(self, slot: int) -> dict:
        dev = self.device()
        n = len(self.names(dev))
        if not 1 <= slot <= max(n, 1):
            raise ConfigError(f"filter slot must be 1-{n}")
        old = self._num(dev, "FILTER_SLOT", "FILTER_SLOT_VALUE")
        self.hub.call(lambda c: c.send(dev, "FILTER_SLOT", {"FILTER_SLOT_VALUE": int(slot)}))
        log.info("%s -> slot %d", dev, slot)
        if self.after_change and old is not None and int(old) != slot:
            threading.Thread(target=self._after, args=(dev, int(old), int(slot)), daemon=True).start()
        return {"device": dev, "slot": int(slot)}

    def wait_for(self, slot: int, timeout_s: float = 60.0) -> None:
        """Wait until the wheel has arrived at ``slot``."""
        dev = self.device()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            p = self.hub.prop(dev, "FILTER_SLOT")
            if p and p.state not in ("Busy", "Alert") and p.values.get("FILTER_SLOT_VALUE") == slot:
                return
            time.sleep(0.2)
        raise DeviceError(f"the filter wheel did not reach slot {slot}")

    def _after(self, dev: str, old: int, new: int) -> None:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:  # wait for the wheel to arrive
            p = self.hub.prop(dev, "FILTER_SLOT")
            if p and p.state != "Busy" and p.values.get("FILTER_SLOT_VALUE") == new:
                break
            time.sleep(0.2)
        try:
            assert self.after_change is not None
            self.after_change(old, new)
        except Exception as exc:  # noqa: BLE001 - a hook must not break the wheel
            log.error("after filter change: %s", exc)
