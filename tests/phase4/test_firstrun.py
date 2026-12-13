"""First-run setup: optional password, detected gear, proposed devices.toml, the mount's site."""

from __future__ import annotations

import os
import tempfile
import tomllib
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.auth import Auth
from acave_api.firstrun import SetupService
from acave_devices.config import parse
from acave_devices.errors import ConfigError, DeviceError
from acave_devices.identify import SerialDevice
from fake_indiserver import MOUNT
from helpers import MountFixture, wait

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


class AuthTests(unittest.TestCase):
    def test_optional_password(self):
        with tempfile.TemporaryDirectory() as d:
            a = Auth(Path(d))
            self.assertFalse(a.required)
            self.assertTrue(a.check(""))
            a.set_password("dark skies")
            self.assertEqual(os.stat(Path(d, "auth.json")).st_mode & 0o777, 0o600)
            self.assertNotIn("dark skies", Path(d, "auth.json").read_text())
            again = Auth(Path(d))   # kept across restarts
            self.assertTrue(again.check("dark skies"))
            self.assertFalse(again.check("dark") or again.check(""))
            with self.assertRaises(ConfigError):
                again.set_password("abc")
            again.set_password("")
            self.assertFalse(again.required)
            self.assertTrue(Auth(Path(d), token="t0ken").check("t0ken"))   # api.toml's token still works


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture()
        self.serial = [SerialDevice("/dev/ttyUSB0", "1a86", "7523", "1a86", "USB_Serial", "", "")]
        self.s = SetupService(self.f.hub, self.f.cfg, self.f.mount, catalog_dir=Path("/nonexistent"),
                              scan=lambda: self.serial)

    def tearDown(self):
        self.f.close()

    def proposed(self):
        return parse(tomllib.loads(self.s.proposed.read_text()))

    def test_fresh_pi_opens_setup_once(self):
        self.assertFalse(self.s.needed())   # a Pi set up by hand: never by itself
        (self.f.cfg.state_dir / "setup.json").write_text('{"pending": true}')   # first boot of an image
        self.assertTrue(self.s.needed())
        self.s.finish()
        self.assertFalse(self.s.needed())

    def test_detects_the_mount(self):
        self.assertIn({"device": MOUNT, "kind": "mount"},
                      [{k: d[k] for k in ("device", "kind")} for d in self.s.detected()])
        self.assertEqual(self.s.serial_adapters()[0]["usb_id"], "1a86:7523")

    def test_an_unconnected_camera_is_known_by_what_its_driver_says(self):
        """An ASI432MM nothing had connected had no kind, so the page never offered it."""
        from types import SimpleNamespace

        from acave_api.firstrun import interface_kind
        from acave_api.roles import CameraRoles
        self.assertEqual([interface_kind(v) for v in ("6", 8, "5", "294912", "4096", "", None)],
                         ["camera", "focuser", "mount", "power", "rotator", "", ""])
        snap = dict(self.f.hub.snapshot())
        snap[("ZWO CCD ASI432MM", "DRIVER_INFO")] = SimpleNamespace(
            values={"DRIVER_EXEC": "indi_asi_ccd", "DRIVER_INTERFACE": "6"}, state="Idle")
        old = self.f.hub.snapshot
        self.f.hub.snapshot = lambda: snap
        self.addCleanup(setattr, self.f.hub, "snapshot", old)
        found = {d["device"]: d for d in self.s.detected()}
        self.assertEqual((found["ZWO CCD ASI432MM"]["kind"], found["ZWO CCD ASI432MM"]["connected"]), ("camera", False))
        self.assertIn("ZWO CCD ASI432MM", CameraRoles(self.f.hub, self.f.cfg).cameras())

    def test_a_second_change_starts_from_the_file_not_the_start_up_copy(self):
        """The second change was once built from the copy read at start and put the old camera back."""
        from acave_devices.config import render
        now = parse(tomllib.loads(render(self.f.cfg.devices, "# now")))
        now.device("main_camera").prefixes = ["ZWO CCD ASI432MM"]
        path = self.f.cfg.state_dir / "devices-now.toml"
        path.write_text(render(now, "# the file as the first change left it"))
        self.f.cfg.devices_config = path
        self.s.propose({"roles": {"rotator": None}})
        self.assertEqual(self.proposed().device("main_camera").prefixes[0], "ZWO CCD ASI432MM")

    def test_propose_changes_a_camera_and_keeps_the_rest(self):
        out = self.s.propose({"roles": {"main_camera": {"driver": "indi_asi_ccd", "prefix": "ZWO CCD ASI2600MC Pro"},
                                        "rotator": None}})
        self.assertTrue(out["proposed"])
        cfg = self.proposed()
        main = cfg.device("main_camera")
        self.assertEqual(main.prefixes[0], "ZWO CCD ASI2600MC Pro")
        self.assertEqual(main.usb_group, 2)   # kept: same driver
        self.assertEqual(cfg.device("mount").baud, "9600")
        self.assertNotIn("rotator", [d.role for d in cfg.devices])
        self.assertEqual(self.s.apply_result()["state"], "waiting")

    def test_another_mount_driver_and_no_power_box(self):
        self.s.propose({"roles": {"mount": {"driver": "indi_eqmod_telescope", "prefix": "EQMod Mount",
                                            "usb_id": "067b:2303"}}, "powerbox": False})
        cfg = self.proposed()
        m = cfg.device("mount")
        self.assertEqual((m.driver, m.usb_ids, m.baud, m.dc), ("indi_eqmod_telescope", ["067b:2303"], "", []))
        self.assertFalse(cfg.powerbox.enabled)
        self.assertTrue(all(d.usb_group == 0 and not d.dc for d in cfg.devices))
        self.assertNotIn("indi_svbony_powerbox", cfg.drivers())

    def test_bad_choices_are_refused(self):
        for roles in ({"mount": {"driver": "rm -rf /", "prefix": "x"}}, {"mount": {"driver": "indi_x", "prefix": ""}},
                      {"mount": {"driver": "indi_x", "prefix": "a\"b"}}, {"warp_drive": {"driver": "indi_x", "prefix": "x"}},
                      {"mount": {"driver": "indi_x", "prefix": "x", "usb_id": "nope"}}):
            with self.subTest(roles=roles), self.assertRaises(ConfigError):
                self.s.propose({"roles": roles})
        self.assertFalse(self.s.proposed.exists())

    def test_site_is_a_setting(self):
        self.s.set_site(51.5, -0.12, 30)
        wait(lambda: self.f.hub.values(MOUNT, "GEOGRAPHIC_COORD").get("LAT") == 51.5, what="site")
        self.assertAlmostEqual(self.f.hub.values(MOUNT, "GEOGRAPHIC_COORD")["LONG"], 359.88)
        with self.assertRaises(ConfigError):
            self.s.set_site(95, 0)
        with self.assertRaises(DeviceError):
            self.s.set_site(None, None, from_gps=True)


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class SetupApiTests(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_password_from_the_page(self):
        (self.f.cfg.state_dir / "setup.json").write_text('{"pending": true}')
        self.assertTrue(self.client.get("/api/setup").json()["needed"])
        r = self.client.post("/api/setup/password", json={"password": "orion-nebula"})
        self.assertEqual(r.json(), {"password_set": True})
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        ok = {"Authorization": "Bearer orion-nebula"}
        self.assertEqual(self.client.get("/api/status", headers=ok).status_code, 200)
        self.client.post("/api/setup/password", json={"password": ""}, headers=ok)
        self.assertEqual(self.client.get("/api/status").status_code, 200)
        self.assertEqual(self.client.post("/api/setup/done").json(), {"done": True})
        self.assertFalse(self.client.get("/api/setup").json()["needed"])


if __name__ == "__main__":
    unittest.main()
