"""Shared fixtures: a config, a hub against the fake mount server, a mount service."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import _path
from acave_api import config
from acave_api.hub import DeviceHub
from acave_api.mount import MountService
from fake_mount import FakeMountServer


def make_config(tmp: Path, extra: str = "", **mount: object) -> config.ApiConfig:
    lines = [extra, "[mount]", "sun_avoid_deg = 0", "park_tolerance_deg = 0.2", "max_nudge_s = 2.0"]
    lines += [f"{k} = {v!r}".replace("'", '"').replace("True", "true").replace("False", "false")
              for k, v in mount.items()]
    lines += ["[paths]", f'state_dir = "{tmp}"']
    p = tmp / "api.toml"
    p.write_text("\n".join(lines) + "\n")
    return config.load(p, _path.DEVICES_EXAMPLE)


def wait(pred, timeout=5.0, what="condition"):
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.05)


class MountFixture:
    def __init__(self, server_kwargs: dict | None = None, extra: str = "", server_cls: type = FakeMountServer,
                 **mount: object) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.server = server_cls(**(server_kwargs or {}))
        self.cfg = make_config(self.tmp, extra, **mount)
        self.cfg.devices.indi.port = self.server.port
        self.cfg.devices.indi.timeout = 3.0
        self.hub = DeviceHub("127.0.0.1", self.server.port, 3.0, pump_s=0.05, snapshot_s=0.1)
        self.mount = MountService(self.hub, self.cfg)
        self.hub.start()
        wait(lambda: self.hub.values("ZWO AM5", "EQUATORIAL_EOD_COORD"), what="mount properties")
        wait(self.mount.time_synced, what="clock sync")

    def close(self) -> None:
        self.hub.stop()
        self.server.close()
        try:
            self.tmpdir.cleanup()
        except OSError:   # a service thread still finishing a file (seen once in a full run): try once more
            import shutil
            import time
            time.sleep(0.3)
            shutil.rmtree(self.tmpdir.name, ignore_errors=True)

    def sent(self, name: str) -> list[dict]:
        return [v for d, n, v in self.server.world.log if d == "ZWO AM5" and n == name]
