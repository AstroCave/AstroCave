"""What each object is for: Image, Transient or Both.

An object or plan row may be for transients, for a picture, or both (M 31 is both), since some transient targets also
make good stacked images. The flag belongs to the OBJECT (keyed by the target name, as
plans and the transient survey name it) and a plan row without a purpose of its own takes it. At the end of a target's
block / a plan, the flag decides where the frames go:

  Transient or Both  -> the transient search (the object joins the survey list if it is not on it: the list grows)
  Image or Both      -> the image processing hand-off (stack + finish)

An object flagged only Transient does not go to the image processing pool; promoting it to Both later only changes
the flag (its next plan's frames are stacked too). An object with no flag keeps the old behaviour (processed as a
picture; searched only if it is a survey target).

First start: the transient survey's targets are Transient and M 31 is Both; everything else is left to the user.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from acave_devices.errors import ConfigError

from .camera import safe_name
from .files import write_atomic

log = logging.getLogger(__name__)
FLAGS = ("Image", "Transient", "Both")
SEED_BOTH = ("M 31",)     # M 31 is both a survey target and a picture
MAX_OBJECTS = 2000


def searched(flag: str) -> bool:
    return flag in ("Transient", "Both")


def pictured(flag: str) -> bool:
    """Image processing: Image, Both, or not said (the old behaviour). Only Transient stays out."""
    return flag != "Transient"


class ObjectFlags:
    def __init__(self, state_dir: Path, survey_names=None) -> None:
        self.path = Path(state_dir) / "object-flags.json"
        self._lock = threading.Lock()
        self.flags: dict[str, str] = {}
        try:
            raw = json.loads(self.path.read_text())
            self.flags = {str(k): v for k, v in (raw.get("objects") or {}).items() if v in FLAGS}
        except FileNotFoundError:
            for n in (survey_names() if callable(survey_names) else survey_names) or []:
                self.flags[n] = "Transient"
            for n in SEED_BOTH:
                self.flags[n] = "Both"
            self._save()
        except (OSError, ValueError, TypeError, AttributeError):
            log.warning("object flags: %s unreadable; starting empty (the file is left as it is)", self.path)

    def _save(self) -> None:
        write_atomic(self.path, json.dumps({"objects": dict(sorted(self.flags.items()))}, indent=1))

    def get(self, name: str) -> str:
        with self._lock:
            return self.flags.get(str(name), "")

    def status(self) -> dict:
        with self._lock:
            return {"objects": dict(sorted(self.flags.items())), "flags": list(FLAGS)}

    def set(self, name: str, flag: str) -> dict:
        """Set an object's flag; "" removes it (back to the old behaviour)."""
        n = safe_name(str(name or ""))
        if not n:
            raise ConfigError("an object needs a name (the plan's target name)")
        flag = str(flag or "")
        if flag and flag not in FLAGS:
            raise ConfigError(f"{n}: the flag is one of {', '.join(FLAGS)} (or empty to clear it)")
        with self._lock:
            if flag:
                if n not in self.flags and len(self.flags) >= MAX_OBJECTS:
                    raise ConfigError(f"at most {MAX_OBJECTS} objects")
                self.flags[n] = flag
            else:
                self.flags.pop(n, None)
            self._save()
            return {"name": n, "flag": flag}

    def flag_for(self, name: str, row_purpose: str = "") -> str:
        """A plan row's own Image / Transient / Both wins; otherwise the object's flag ("" when neither says)."""
        return row_purpose if row_purpose in FLAGS else self.get(name)
