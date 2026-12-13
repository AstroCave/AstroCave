"""AstroCave as a spectrakit host: the few things spectrakit asks of the telescope, done the way an
Autorun plan already does them (plate-solve centring through a star filter, the filter wheel, the camera).

spectrakit decides; this does. Nothing here moves the mount in a new way: every move is a centring on a J2000
position, with all its guards (horizon, Sun, meridian)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from acave_devices.errors import DeviceError

from spectrakit import engine

from .files import write_atomic

log = logging.getLogger(__name__)


class CentringFailed(DeviceError):
    pass


class AstroCaveHost:
    """``seq`` is the running SequenceService (its centring, filter wheel and stop flag); ``slot`` the grating's
    wheel slot; ``row`` the plan row whose gain, offset and binning the test frames use."""

    def __init__(self, seq, slot: int | None, target: str, gain=None, offset=None, binning: int = 1) -> None:
        self.seq, self.slot, self.target = seq, slot, target
        self.gain, self.offset, self.binning = gain, offset, binning
        self.file = Path(seq.cfg.state_dir) / "spectrakit.json"
        try:
            self._all = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self._all = {}
        try:   # what it learns (how the camera lies on the sky) belongs to this camera
            self.camera_key = str(seq.camera.find() or "camera")
        except Exception:  # noqa: BLE001
            self.camera_key = "camera"
        self.memory = dict(self._all.get(self.camera_key) or {})
        cs = getattr(seq.centerer, "settings", None)
        self.tolerance_arcsec = float(getattr(cs, "tolerance_arcmin", 1.0)) * 60.0

    # -------------------------------------------------------------------------------- what spectrakit asks for
    def centre(self, ra_hours: float, dec_deg: float, label: str) -> dict:
        self.seq.step = f"{self.target}: centring ({label})"
        run = self.seq.centerer.center(ra_hours, dec_deg, label, confirm=True, wait=True)
        self.seq._check_stop()
        if run.state != "done" and not run.tries:
            raise CentringFailed(f"{label}: {run.error or run.state}")
        last = run.result if run.state == "done" else run.tries[-1]
        return {"ra_hours": last["ra_hours"], "dec_deg": last["dec_deg"],
                "scale_arcsec_px": last.get("scale_arcsec_px"), "rotation_deg": last.get("rotation_deg")}

    def grating(self) -> None:
        if self.slot is not None:
            self.seq.step = f"{self.target}: grating (slot {self.slot})"
            self.seq._set_filter(int(self.slot))

    def test_frame(self, seconds: float) -> tuple:
        self.seq._check_stop()
        self.seq.step = f"{self.target}: test frame {seconds:g} s through the grating"
        cap = self.seq.camera.expose(seconds, "light", self.gain, self.offset, self.binning, save="preview",
                                     target=self.target + " spectrum test", wait=True, run_before=False)
        if cap.state != "done" or not cap.path:
            raise DeviceError(f"test frame: {cap.error or cap.state}")
        return engine.read(cap.path)

    def note(self, text: str, level: str = "info") -> None:
        self.seq._note(text, level)

    def stopped(self) -> bool:
        return self.seq._stop.is_set()

    def remember(self, memory: dict) -> None:
        self.memory = dict(memory)
        self._all[self.camera_key] = self.memory
        try:
            write_atomic(self.file, json.dumps(self._all, indent=2) + "\n")
        except OSError as exc:
            log.warning("spectrakit memory not saved: %s", exc)
