import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHASE4, PHASE2 = ROOT / "phase4", ROOT / "phase2"
for p in (PHASE4, PHASE2, ROOT / "phase3", ROOT / "tests" / "phase2", ROOT / "tests" / "phase3"):
    sys.path.insert(0, str(p))
EXAMPLE = PHASE4 / "config" / "api.toml.example"
DEVICES_EXAMPLE = PHASE2 / "config" / "devices.toml.example"

import os  # noqa: E402
# The mount link (mountlink.py) broadcasts to real mounts on the network: never from a test run
os.environ.setdefault("ACAVE_NO_MOUNTLINK", "1")

# The processing service's idle jobs (catalogue renewal, forecasts to the rigs, backup packing) never
# run in the tests: they would reach the real rigs and the backup computer
import os as _os
_os.environ.setdefault("ACAVE_NO_IDLE_JOBS", "1")
