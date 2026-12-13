"""End-to-end: real IndiClient + Runner over TCP against the simulated indiserver."""

import tomllib
import unittest

from _path import EXAMPLE
from acave_devices import identify, plan
from acave_devices.config import parse
from acave_devices.errors import DeviceError
from acave_devices.indi import IndiClient
from acave_devices.runner import Runner
from fake_indiserver import MOUNT, PB, FakeIndiServer

PB_PORT, MOUNT_PORT = "/tmp/acave-test-svbony", "/tmp/acave-test-mount"


def config(**pb_overrides):
    data = tomllib.loads(EXAMPLE.read_text())
    data["indi"]["timeout"] = 3
    data["powerbox"].update({"port": PB_PORT, "enumerate_wait": 0, **pb_overrides})
    for d in data["device"]:
        if d["role"] == "mount":
            d["port"] = MOUNT_PORT
    return parse(data)


class E2E(unittest.TestCase):
    def setUp(self):
        self.srv = FakeIndiServer(PB_PORT, MOUNT_PORT)
        self.cfg = config()
        self.cfg.indi.port = self.srv.port
        self.client = IndiClient("127.0.0.1", self.srv.port, 3).connect()
        self.client.pump(0.3)
        self.runner = Runner(self.client, self.cfg, sleep=lambda s: None)

    def tearDown(self):
        self.client.close()
        self.srv.close()

    def cmds(self, device=None):
        return [(d, n, v) for d, n, v in self.srv.world.log if device is None or d == device]

    def test_bringup_connects_everything_in_order(self):
        out = self.runner.run(plan.bringup(self.cfg))
        self.assertTrue(out.success, out.failed)
        log = self.cmds()
        # power box: auto-search off and port set before it connects; config saved after
        names = [(d, n) for d, n, _ in log]
        self.assertLess(names.index((PB, "DEVICE_AUTO_SEARCH")), names.index((PB, "CONNECTION")))
        self.assertLess(names.index((PB, "DEVICE_PORT")), names.index((PB, "CONNECTION")))
        self.assertIn((PB, "CONFIG_PROCESS"), names)
        # outputs only after the box is connected; USB devices only after their group is on
        first_pb_connect = names.index((PB, "CONNECTION"))
        self.assertLess(first_pb_connect, names.index((PB, "POWER_CHANNELS")))
        usb_on = names.index((PB, "USB_PORTS"))
        for dev in ("ZWO CCD ASI585MC Pro", "ZWO CCD ASI120MM-S", "ZWO EAF", "ZWO EFW"):
            self.assertLess(usb_on, names.index((dev, "CONNECTION")), dev)
            self.assertTrue(self.client.get(dev, "CONNECTION").values["CONNECT"], dev)
        # mount: serial mode, pinned port, 9600 baud, connected
        m = self.srv.world.devices[MOUNT]
        self.assertTrue(m["CONNECTION_MODE"].values["CONNECTION_SERIAL"])
        self.assertEqual(m["DEVICE_PORT"].values["PORT"], MOUNT_PORT)
        self.assertTrue(m["CONNECTION"].values["CONNECT"])
        self.assertEqual(self.runner.names["main_camera"], "ZWO CCD ASI585MC Pro")
        self.assertTrue(all(self.srv.world.devices[PB]["POWER_CHANNELS"].values.values()))

    def test_status_names_two_zwo_cameras_like_bringup(self):
        # a new install's template says only "ZWO CCD" for both cameras (status once showed the
        # guide camera as the main camera too, while bring-up had chosen right)
        import contextlib, io, json
        from acave_devices.cli import cmd_status
        for d in self.cfg.devices:
            if d.role in ("main_camera", "guide_camera"):
                d.prefixes = ["ZWO CCD"]
        self.assertTrue(self.runner.run(plan.bringup(self.cfg)).success)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmd_status(self.cfg)
        devs = json.loads(out.getvalue())["devices"]
        self.assertEqual(devs["main_camera"]["device"], "ZWO CCD ASI585MC Pro")
        self.assertEqual(devs["guide_camera"]["device"], "ZWO CCD ASI120MM-S")

    def test_bringup_is_idempotent(self):
        self.assertTrue(self.runner.run(plan.bringup(self.cfg)).success)
        n_connects = sum(1 for d, n, v in self.cmds() if n == "CONNECTION" and v.get("CONNECT"))
        self.assertTrue(self.runner.run(plan.bringup(self.cfg)).success)
        n_connects_after = sum(1 for d, n, v in self.cmds() if n == "CONNECTION" and v.get("CONNECT"))
        self.assertEqual(n_connects, n_connects_after)  # already-connected devices are not reconnected

    def test_shutdown_disconnects_devices_then_powers_down(self):
        self.runner.run(plan.bringup(self.cfg))
        self.srv.world.log.clear()
        out = self.runner.run(plan.shutdown(self.cfg))
        self.assertTrue(out.success, out.failed)
        names = [(d, n, v) for d, n, v in self.cmds()]
        pb_off = next(i for i, (d, n, v) in enumerate(names) if n == "POWER_CHANNELS")
        last_dev_disc = max(i for i, (d, n, v) in enumerate(names) if d != PB and n == "CONNECTION")
        self.assertLess(last_dev_disc, pb_off)
        self.assertFalse(any(self.srv.world.devices[PB]["POWER_CHANNELS"].values.values()))
        self.assertTrue(self.srv.world.devices[PB]["CONNECTION"].values["CONNECT"])  # left connected

    def test_restart_does_not_reconnect_the_power_box(self):
        """Opening or closing the box's port reboots it: a service restart must do neither."""
        self.runner.run(plan.bringup(self.cfg))
        self.srv.world.log.clear()
        self.assertTrue(self.runner.run(plan.shutdown(self.cfg)).success)
        self.assertTrue(Runner(self.client, self.cfg, sleep=lambda s: None).run(plan.bringup(self.cfg)).success)
        self.assertNotIn((PB, "CONNECTION"), [(d, n) for d, n, _ in self.cmds()])

    def test_recover_power_cycles_the_group_and_reconnects(self):
        self.runner.run(plan.bringup(self.cfg))
        self.srv.world.log.clear()
        out = self.runner.run(plan.recover(self.cfg, "focuser"))
        self.assertTrue(out.success, out.failed)
        usb_cmds = [v for d, n, v in self.cmds() if n == "USB_PORTS"]
        self.assertEqual(usb_cmds, [{"USB_PORT_1": False, "USB_PORT_2": True}, {"USB_PORT_1": True, "USB_PORT_2": True}])  # full vectors; group 2 untouched
        self.client.pump(0.3)
        for dev in ("ZWO CCD ASI120MM-S", "ZWO EAF", "ZWO EFW"):
            self.assertTrue(self.client.get(dev, "CONNECTION").values["CONNECT"], dev)
        self.assertTrue(self.client.get("ZWO CCD ASI585MC Pro", "CONNECTION").values["CONNECT"])  # group 2 untouched

    def test_without_the_power_box_the_other_devices_still_come_up(self):
        # 2026-10-22: only the CAA plugged in; bring-up stopped at the box and never reached the rotator
        cfg = config(port="/tmp/not-the-box")
        cfg.indi.port = self.srv.port
        cfg.indi.timeout = 1
        for d in cfg.devices:
            if d.role != "mount":
                d.usb_group, d.dc = 1, []                            # everything else hangs off the box
        cfg.device("mount").usb_group, cfg.device("mount").dc = 0, []  # the mount has its own power and USB
        cfg.device("focuser").prefixes = ["ZWO EAF-UNPOWERED"]          # behind the box, so not there
        out = Runner(self.client, cfg, sleep=lambda s: None).run(plan.bringup(cfg))
        self.assertFalse(out.success)
        self.assertIn("powerbox_connect:SVBONY PowerBox", out.failed)
        self.assertIn("device_connect:focuser", out.failed)
        self.assertFalse([n for d, n, _ in self.cmds() if d == PB and n not in (
            "DEVICE_AUTO_SEARCH", "DEVICE_PORT", "CONNECTION")])          # only the connect attempt; no outputs
        self.assertTrue(self.client.get(MOUNT, "CONNECTION").values["CONNECT"])       # the mount came up

    def test_missing_optional_device_does_not_block_others(self):
        cfg = config()
        cfg.indi.port = self.srv.port
        cfg.indi.timeout = 1
        cfg.device("filter_wheel").prefixes = ["ZWO EFW-NOT-PLUGGED"]
        out = Runner(self.client, cfg, sleep=lambda s: None).run(plan.bringup(cfg))
        self.assertEqual(list(out.failed), ["device_connect:filter_wheel"])
        self.assertTrue(self.client.get(MOUNT, "CONNECTION").values["CONNECT"])

    def test_absent_optional_device_is_not_a_failure(self):
        cfg = config()
        cfg.indi.port = self.srv.port
        cfg.indi.timeout = 1
        self.assertTrue(cfg.device("rotator").optional)               # no ZWO CAA in this simulator
        out = Runner(self.client, cfg, sleep=lambda s: None).run(plan.bringup(cfg))
        self.assertTrue(out.success, out.failed)

    def test_alert_surfaces_as_device_error(self):
        with self.assertRaises(DeviceError):  # outputs are rejected while the box is disconnected
            self.client.set(PB, "POWER_CHANNELS", {"POWER_CHANNEL_1": True}, timeout=2)

    def test_readonly_property_cannot_be_set(self):
        with self.assertRaisesRegex(DeviceError, "read-only"):
            self.client.set(PB, "WEATHER_SV_SENSORS", {"SHT40_TEMP": 1.0}, timeout=2)


if __name__ == "__main__":
    unittest.main()


class AnySocket(E2E):
    """The power box is found by its USB id on whichever port it is plugged into."""

    def dev(self, node, vid="1a86", pid="7523"):
        return identify.SerialDevice(node, vid, pid, "", "", "", "")

    def test_box_found_on_another_port(self):
        self.cfg.powerbox.port = "/dev/acave-test-no-such-link"  # the udev name is missing
        self.runner.scan = lambda: [self.dev("/tmp/acave-test-other"), self.dev(PB_PORT), self.dev("/tmp/x", "0403")]
        out = self.runner.run(plan.bringup(self.cfg))
        self.assertTrue(out.success, out.failed)
        ports = [v["PORT"] for d, n, v in self.cmds(PB) if n == "DEVICE_PORT"]
        self.assertEqual(ports, ["/tmp/acave-test-other", PB_PORT])  # FTDI adapter never tried
        self.assertTrue(self.client.get(PB, "CONNECTION").values["CONNECT"])

    def test_ports_of_connected_devices_are_never_tried(self):
        self.assertTrue(self.runner.run(plan.bringup(self.cfg)).success)
        self.client.set(PB, "CONNECTION", {"DISCONNECT": True}, timeout=3)
        self.srv.world.log.clear()
        self.cfg.powerbox.port = "/dev/acave-test-no-such-link"
        self.runner.scan = lambda: [self.dev(MOUNT_PORT), self.dev(PB_PORT)]
        self.client.set(PB, "DEVICE_PORT", {"PORT": "/tmp/acave-test-old"}, timeout=3)
        self.assertTrue(self.runner.run(plan.bringup(self.cfg)[:1]).success)
        ports = [v["PORT"] for d, n, v in self.cmds(PB) if n == "DEVICE_PORT"]
        self.assertEqual(ports, ["/tmp/acave-test-old", PB_PORT])  # the mount's port was skipped

    def test_nothing_matching_is_a_clear_error(self):
        self.cfg.powerbox.port = "/dev/acave-test-no-such-link"
        self.runner.scan = lambda: [self.dev("/tmp/x", "0403")]
        out = self.runner.run(plan.bringup(self.cfg)[:1])
        self.assertIn("no free USB serial port with USB id 1a86:7523", " ".join(out.failed.values()))


class PartialVector(unittest.TestCase):
    """Switching one SV241 USB group must not touch the other (driver indexes values by position)."""

    def setUp(self):
        self.srv = FakeIndiServer(PB_PORT, MOUNT_PORT)
        self.cfg = config()
        self.cfg.indi.port = self.srv.port
        self.client = IndiClient("127.0.0.1", self.srv.port, 3).connect()
        self.client.pump(0.3)
        Runner(self.client, self.cfg, sleep=lambda s: None).run(plan.bringup(self.cfg))

    def tearDown(self):
        self.client.close()
        self.srv.close()

    def test_usb_2_off_leaves_usb_1_on(self):
        self.client.set(PB, "USB_PORTS", {"USB_PORT_2": False}, timeout=3)
        self.assertEqual(self.srv.world.usb_hw, {1: True, 2: False})
        self.client.set(PB, "USB_PORTS", {"USB_PORT_2": True}, timeout=3)
        self.assertEqual(self.srv.world.usb_hw, {1: True, 2: True})


class TrippedPort(E2E):
    """The SV241 drops a USB group by itself; INDI still caches it as On."""

    def test_on_is_a_no_op_but_cycle_restores_power(self):
        from acave_devices.cli import power_cycle
        self.assertTrue(self.runner.run(plan.bringup(self.cfg)).success)
        self.srv.trip_usb(1)
        self.client.pump(0.3)
        self.assertNotIn("ZWO EAF", self.client.devices())
        # "on" again: INDI sees no change, so the hardware is never told -> still dead
        self.client.set(PB, "USB_PORTS", {"USB_PORT_1": True}, timeout=3)
        self.client.pump(0.3)
        self.assertFalse(self.srv.world.usb_hw[1])
        # cycle: off then on reaches the hardware and the devices come back
        power_cycle(self.client, self.cfg, "usb", 1, sleep=lambda s: None)
        self.client.wait_for(lambda: "ZWO EAF" in self.client.devices(), 3, "EAF after cycle")
        self.assertTrue(self.srv.world.usb_hw[1])

