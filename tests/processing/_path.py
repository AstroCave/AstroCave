import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHASE4, PHASE2 = ROOT / "phase4", ROOT / "phase2"
for p in (PHASE4, PHASE2, ROOT / "phase3", ROOT / "tests" / "phase2", ROOT / "tests" / "phase3"):
    sys.path.insert(0, str(p))
EXAMPLE = PHASE4 / "config" / "api.toml.example"
DEVICES_EXAMPLE = PHASE2 / "config" / "devices.toml.example"
