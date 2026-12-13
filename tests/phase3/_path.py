import sys
from pathlib import Path

PHASE3 = Path(__file__).resolve().parents[2] / "phase3"
sys.path.insert(0, str(PHASE3))
EXAMPLE = PHASE3 / "config" / "guiding.toml.example"
