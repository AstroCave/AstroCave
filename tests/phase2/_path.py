import sys
from pathlib import Path

PHASE2 = Path(__file__).resolve().parents[2] / "phase2"
sys.path.insert(0, str(PHASE2))
EXAMPLE = PHASE2 / "config" / "devices.toml.example"
