"""Which parts of AstroCave this rig uses.

Not everyone needs every option, and adding one later should be just turning it on. The first-run setup asks which feature groups the rig is
for; Settings -> Features turns one on or off later. Off hides that group on the page (its buttons, panels and chips)
and stops the background jobs that have one clean switch; its settings are kept, so turning it back on just shows it.

Stored in ``<state_dir>/features.json`` as ``{"features": {key: bool}, "utc": ...}``.

Migration: a rig with no file that is not in its first-run setup (every rig running before this release) gets every
group ON, so nothing disappears on an upgrade. A group added in a later release is ON for a file that does not name
it, for the same reason.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

from .files import write_atomic

log = logging.getLogger(__name__)

# (key, label, what it covers): the page hides elements marked data-feature="<key>" when a group is off
FEATURES: tuple[tuple[str, str, str], ...] = (
    ("deepsky", "Deep sky imaging", "Autorun, night plans, live stacking, mosaics"),
    ("solar", "Solar", "the Sun panel, the Sun watch and Sun logs (a solar-filtered telescope only)"),
    ("lunar", "Lunar", "the Moon panel, Moon pictures, the lunar flash watch"),
    ("spectroscopy", "Spectroscopy", "Star Analyser spectra"),
    ("science", "Transients & science", "transient searches, AAVSO follow-ups, TESS, science nights"),
    ("roof", "Roof control", "a roll-off roof with its own controller"),
    ("obscams", "Observatory cameras", "cameras looking at the scopes and the sky"),
    ("processing", "Processing companion", "PixInsight processing on a computer"),
    ("assistant", "Assistant", "the ✦ AI assistant"),
    ("alerts", "Alerts", "phone alerts (ntfy, Telegram)"),
    ("music", "Music & narration", "music and the Keep Looking Up narration"),
)
KEYS = tuple(k for k, _, _ in FEATURES)


class FeatureService:
    def __init__(self, state_dir: Path, setup_pending: Callable[[], bool], proposal: Callable[[], dict],
                 clock: Callable[[], float] = time.time) -> None:
        self.path = Path(state_dir) / "features.json"
        self.setup_pending, self.proposal, self.clock = setup_pending, proposal, clock

    def _file(self) -> dict | None:
        try:
            data = json.loads(self.path.read_text())
            return data if isinstance(data, dict) and isinstance(data.get("features"), dict) else None
        except (OSError, ValueError):
            return None

    def proposed(self) -> dict[str, bool]:
        """What the gear suggests (setup): everything on, except what the gear says is not there."""
        out = {k: True for k in KEYS}
        try:
            out.update({k: bool(v) for k, v in (self.proposal() or {}).items() if k in out})
        except Exception as exc:  # noqa: BLE001 - a proposal is only a suggestion
            log.warning("features: proposal: %s", exc)
        return out

    def current(self) -> dict[str, bool]:
        data = self._file()
        if data is None:
            # no choice made yet: a rig in its first setup gets the gear's proposal; any other (an existing rig
            # upgraded to this release) keeps everything it had: all on
            return self.proposed() if self.setup_pending() else {k: True for k in KEYS}
        saved = data["features"]
        return {k: bool(saved.get(k, True)) for k in KEYS}

    def on(self, key: str) -> bool:
        return self.current().get(key, True)

    def status(self) -> dict:
        cur = self.current()
        return {"features": cur, "off": [k for k in KEYS if not cur[k]], "chosen": self._file() is not None,
                "proposed": self.proposed(),
                "groups": [{"key": k, "label": lbl, "about": about} for k, lbl, about in FEATURES]}

    def save(self, changes: dict) -> dict:
        bad = [k for k in changes if k not in KEYS]
        if bad:
            raise ValueError(f"unknown feature(s): {', '.join(bad)} (known: {', '.join(KEYS)})")
        new = {**self.current(), **{k: bool(v) for k, v in changes.items()}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.path, json.dumps({"features": new, "utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))}, indent=2) + "\n")
        log.info("features: %s", ", ".join(f"{k} {'on' if v else 'off'}" for k, v in new.items()))
        return self.status()
