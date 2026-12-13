"""Rig profiles: what belongs to an imaging train, kept per main camera.

Two rigs can take turns on one Pi (e.g. one rig's ASI585 train, then another rig's ASI2600
train). INDI cannot tell two ZWO filter wheels apart (no serial, both "ZWO EFW", both 5 slots), and the
focal length and focus offsets belong to the telescope, so AstroCave keys these on the main camera:

* the filter wheel's slot names (pushed to the wheel when that rig's camera is connected);
* autofocus focus offsets and exposures per filter;
* the main telescope's focal length and aperture (plate solving, FITS headers).

When the main camera changes, the outgoing rig's values are kept and the incoming rig's are applied. A
camera seen for the first time on a Pi with no profiles yet takes the values already there (a single rig
keeps its settings); a further new camera starts with an unknown focal length (plate solving measures
it) and no focus offsets. Park positions are kept per mount (mount.py), not here.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable

from .files import write_atomic

log = logging.getLogger(__name__)
AF_KEYS = ("use_filter_offsets", "offsets", "exposures_by_filter")
OPTICS_KEYS = ("main_focal_mm", "main_aperture_mm")


class RigProfiles:
    def __init__(self, cfg, camera, wheel, af, optics, period_s: float = 2.0) -> None:
        self.camera, self.wheel, self.af, self.optics, self.period_s = camera, wheel, af, optics, period_s
        self.file = cfg.state_dir / "rig-profiles.json"
        self.profiles: dict[str, dict] = {}
        self.current = ""
        self._names_for = ""  # "<camera>|<wheel>" the wheel names were last applied for
        self._lock = threading.Lock()
        self._stop = threading.Event()
        try:
            data = json.loads(self.file.read_text())
            self.profiles, self.current = dict(data.get("profiles", {})), str(data.get("current", ""))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            log.error("ignoring unreadable %s: %s", self.file, exc)
        self.on_change: Callable[[str], None] | None = None

    # ---------------------------------------------------------------- state
    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps({"current": self.current, "profiles": self.profiles}, indent=2) + "\n")

    def _snapshot(self) -> dict:
        s, o = self.af.settings, self.optics.optics
        out: dict = {"af": {k: getattr(s, k) for k in AF_KEYS}, "optics": {k: getattr(o, k) for k in OPTICS_KEYS}}
        dev = self.wheel.find()
        if dev:
            out["filter_names"] = self.wheel.names(dev)
        elif self.current in self.profiles and "filter_names" in self.profiles[self.current]:
            out["filter_names"] = self.profiles[self.current]["filter_names"]
        return out

    def remember(self) -> None:
        """Keep the current values in the connected rig's profile (after the user changes them)."""
        with self._lock:
            if self.current:
                self.profiles[self.current] = self._snapshot()
                self._save()

    def set_profile(self, camera: str, values: dict) -> dict:
        """Set (part of) a rig's profile by hand, e.g. a rig that is not connected now."""
        with self._lock:
            prof = {**self.profiles.get(camera, {}), **{k: v for k, v in values.items()
                                                         if k in ("filter_names", "af", "optics")}}
            self.profiles[camera] = prof
            self._save()
            if camera == self.current:
                self._names_for = ""
                self._apply(prof)
        if camera == self.current:
            self.check()  # gives the wheel its names now
        return prof

    # --------------------------------------------------------------- switch
    def check(self) -> None:
        """One pass: follow a change of main camera, and give the wheel its rig's names."""
        cam = self.camera.find()
        if not cam:
            return
        with self._lock:
            if cam != self.current:
                first = not self.profiles
                if self.current:
                    self.profiles[self.current] = self._snapshot()   # the outgoing rig keeps its values
                prof = self.profiles.get(cam)
                if prof is None:
                    prof = self._snapshot()
                    if not first:  # another rig's telescope and focus: not this one's
                        prof["optics"] = {k: 0.0 for k in OPTICS_KEYS}
                        prof["af"] = {"use_filter_offsets": False, "offsets": {}, "exposures_by_filter": {}}
                    self.profiles[cam] = prof
                log.info("rig profile: %s -> %s", self.current or "(none)", cam)
                self.current, self._names_for = cam, ""
                self._apply(prof)
                self._save()
                if self.on_change:
                    self.on_change(cam)
            prof = self.profiles.get(cam, {})
            wdev = self.wheel.find()
            names = prof.get("filter_names")
            if wdev and names and self._names_for != f"{cam}|{wdev}":
                cur = self.wheel.names(wdev)
                if cur and len(cur) == len(names) and cur != names:
                    try:
                        self.wheel.rename(list(names))
                        log.info("rig profile %s: filter names %s", cam, ", ".join(names))
                    except Exception as exc:  # noqa: BLE001 - tried again on the next connection
                        log.warning("could not set the filter names for %s: %s", cam, exc)
                        return
                self._names_for = f"{cam}|{wdev}"

    def _apply(self, prof: dict) -> None:
        if prof.get("optics"):
            self.optics.update({k: float(v or 0) for k, v in prof["optics"].items() if k in OPTICS_KEYS})
        if prof.get("af"):
            self.af.update_settings({k: v for k, v in prof["af"].items() if k in AF_KEYS})

    def status(self) -> dict:
        return {"current": self.current, "profiles": self.profiles}

    # ------------------------------------------------------------ lifecycle
    def start(self) -> RigProfiles:
        def run() -> None:
            while not self._stop.wait(self.period_s):
                try:
                    self.check()
                except Exception:  # noqa: BLE001 - a broken pass must not stop the watcher
                    log.exception("rig profile check failed")
        threading.Thread(target=run, name="rig-profiles", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()
