"""Keep PHD2 pointed at the rig's actual guide gear.

PHD2's profile names its INDI guide camera and mount exactly, with the guide camera's pixel size and the guide
scope's focal length. Written once at install from guiding.toml, it went stale whenever the gear differed (26 Oct
2026: a fresh package install named the author's ASI120MM-S, so any other guide camera would never have
connected). This compares the profile (``/var/lib/acave/.PHDGuidingV2``, the service user's own file) with
what AstroCave knows (the guide camera role, the mount, the camera's pixel size, Optics' guide focal length)
and, while PHD2 is not guiding, asks the root unit acave-phd2-apply (phase 3) to bring them into line. That
restarts PHD2, so it never happens mid-guide, and a request it refused is not repeated until the gear changes.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)
PROFILE = Path("/var/lib/acave/.PHDGuidingV2")
BUSY = ("Guiding", "Calibrating", "Selected", "Looping", "LostLock", "Paused", "Stopping")


def profile_values(text: str, profile: int = 1) -> dict:
    """camera, mount, pixel_size_um, focal_length_mm from PHD2's saved settings (None when absent)."""
    want = {(f"profile/{profile}/indi", "INDIcam"): "camera", (f"profile/{profile}/indi", "INDImount"): "mount",
            (f"profile/{profile}/camera", "pixelsize"): "pixel_size_um",
            (f"profile/{profile}/frame", "focalLength"): "focal_length_mm"}
    out: dict = dict.fromkeys(want.values())
    group = ""
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            group = s[1:-1].lstrip("/")
        elif "=" in s and (group, s.split("=", 1)[0].strip()) in want:
            out[want[(group, s.split("=", 1)[0].strip())]] = s.split("=", 1)[1].strip()
    for k in ("pixel_size_um", "focal_length_mm"):
        try:
            out[k] = float(out[k]) if out[k] not in (None, "") else None
        except ValueError:
            out[k] = None
    return out


class Phd2Gear:
    def __init__(self, state_dir: Path, wanted: Callable[[], dict], guide_state: Callable[[], str | None],
                 profile: Path = PROFILE, period_s: float = 30.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.wanted, self.guide_state, self.profile, self.period_s, self.clock = wanted, guide_state, profile, \
            period_s, clock
        self.proposed = Path(state_dir) / "phd2-gear.proposed"
        self.result = Path(state_dir) / "phd2-gear.json"
        self._asked: tuple | None = None   # the last request: not repeated (a refusal must not loop)
        self.note = ""
        self._stop = threading.Event()

    def start(self) -> Phd2Gear:
        threading.Thread(target=self._loop, name="phd2gear", daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()

    def current(self) -> dict:
        try:
            return profile_values(self.profile.read_text())
        except OSError:
            return {}

    def differences(self) -> dict:
        have, want = self.current(), self.wanted()
        if not have:
            return {}
        out = {}
        for k, v in want.items():
            if v in (None, "", 0):
                continue
            h = have.get(k)
            if k == "pixel_size_um":
                same = isinstance(h, float) and abs(h - float(v)) < 0.01
            elif k == "focal_length_mm":
                same = isinstance(h, float) and round(h) == round(float(v))
            else:
                same = h == v
            if not same:
                out[k] = v
        return out

    def step(self) -> None:
        diff = self.differences()
        if not diff:
            self.note = ""
            return
        if self.proposed.exists():
            self.note = "waiting for acave-phd2-apply"
            return
        key = tuple(sorted(diff.items()))
        if key == self._asked:
            return
        state = self.guide_state() or ""
        if state in BUSY:
            self.note = f"PHD2 is {state.lower()}: its gear is updated once it stops"
            return
        tmp = self.proposed.with_suffix(".tmp")
        tmp.write_text(json.dumps(diff) + "\n")
        tmp.replace(self.proposed)   # the root path unit picks it up
        self._asked = key
        self.note = "asked to update PHD2: " + ", ".join(f"{k} {v}" for k, v in diff.items())
        log.info("PHD2 profile differs from the rig, asked to update it: %s", diff)

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                self.step()
            except Exception:  # noqa: BLE001 - keep watching
                log.exception("phd2 gear")

    def status(self) -> dict:
        try:
            last = json.loads(self.result.read_text())
        except (OSError, ValueError):
            last = None
        return {"phd2": self.current(), "wanted": self.wanted(), "pending": self.proposed.exists(),
                "note": self.note, "last": last}
