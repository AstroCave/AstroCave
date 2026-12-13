"""Where the companion keeps its settings and its work, per platform; the settings file holds the rig's key."""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path


def config_dir() -> Path:
    if os.environ.get("ACAVE_PROCESSING_HOME"):
        return Path(os.environ["ACAVE_PROCESSING_HOME"]).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "AstroCave Processing"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "astrocave-processing"


def default_work_dir() -> Path:
    return (Path.home() / "AstroCave Processing") if sys.platform == "darwin" else (Path.home() / "astrocave-processing")


def platform_name() -> str:
    if sys.platform == "darwin":
        # sw_vers, not platform.mac_ver(): Pythons built for older macOS report "10.16" (seen on macOS 12.7.6)
        import subprocess
        try:
            v = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            v = ""
        return f"macOS {v or platform.mac_ver()[0]} {platform.machine()}"
    try:
        info = dict(line.rstrip().split("=", 1) for line in open("/etc/os-release") if "=" in line)
        return f"{info.get('PRETTY_NAME', 'Linux').strip(chr(34))} {platform.machine()}"
    except OSError:
        return f"Linux {platform.machine()}"


def memory_gb() -> float:
    try:
        if sys.platform == "darwin":
            import subprocess
            return round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError):
        return 0.0


class Config:
    FIELDS = ("rig_url", "key", "computer_id", "name", "pixinsight", "gaia_dir", "nas_dir", "nas_work", "work_dir",
              # Sign for release (signing.py): the engine, its Python, the catalog, the artwork key
              "sign_engine", "sign_python", "sign_catalog", "sign_key", "sign_pubkey", "sign_out_dir",
              "advisor")   # the processing advisor (off unless {"enabled": true}; see advisor/)

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or config_dir() / "config.json"
        self.data: dict = {}
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {}

    def get(self, k: str, default=None):
        return self.data.get(k, default)

    def set(self, **kw) -> None:
        self.data.update({k: v for k, v in kw.items() if k in self.FIELDS})
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # it holds the rig's key: this user only
        with os.fdopen(fd, "w") as f:
            json.dump(self.data, f, indent=1)
        tmp.replace(self.path)

    @property
    def paired(self) -> bool:
        return bool(self.get("rig_url") and self.get("key"))

    @property
    def work(self) -> Path:
        return Path(self.get("work_dir") or default_work_dir()).expanduser()
