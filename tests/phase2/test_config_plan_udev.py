import tomllib
import unittest

from _path import EXAMPLE
from acave_devices import identify, plan, udev
from acave_devices.config import parse
from acave_devices.errors import ConfigError


def example() -> dict:
    return tomllib.loads(EXAMPLE.read_text())


class ConfigTests(unittest.TestCase):
    def test_example_matches_the_asiair_gear(self):
        cfg = parse(example())
        self.assertEqual([d.role for d in cfg.devices], ["main_camera", "guide_camera", "focuser", "filter_wheel", "mount", "rotator"])
        self.assertTrue(cfg.device("rotator").optional and not cfg.device("mount").optional)
        self.assertEqual(cfg.drivers(), ["indi_svbony_powerbox", "indi_asi_ccd", "indi_asi_focuser", "indi_asi_wheel",
                                         "indi_lx200am5", "indi_asi_rotator"])
        self.assertEqual(cfg.device("mount").port, "/dev/zwo-mount")

    def test_rejections(self):
        bad = [
            ({"powerbox": {"dc_on": [6]}}, "1..5"),
            ({"powerbox": {"usb_on": [3]}}, "1..2"),
            ({"powerbox": {"dew_percent": {"1": 120}}}, "0-100"),
            ({"powerbox": {"regulated_volts": 20}}, "15.3"),
            ({"powerbox": {"udev_id_path": 'x", RUN+="/bin/sh'}}, "udev"),
            ({"powerbox": {"colour": "red"}}, "unknown key"),
            ({"telescope": {}}, "unknown section"),
            ({"device": [{"role": "a", "driver": "indi_x", "prefixes": []}]}, "prefixes"),
            ({"device": [{"role": "a", "driver": "rm -rf", "prefixes": ["A"]}]}, "indi_"),
            ({"device": [{"role": "a", "driver": "indi_x", "prefixes": ["A"]},
                         {"role": "a", "driver": "indi_y", "prefixes": ["B"]}]}, "unique"),
            ({"powerbox": {"enabled": False}, "device": [{"role": "a", "driver": "indi_x", "prefixes": ["A"], "usb_group": 1}]},
             "power box"),
        ]
        for data, msg in bad:
            with self.subTest(data=data), self.assertRaisesRegex(ConfigError, msg):
                parse(data)

    def test_unknown_role(self):
        with self.assertRaises(ConfigError):
            parse(example()).device("dome")


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.cfg = parse(example())

    def test_bringup_powerbox_first_then_power_then_wait_then_devices(self):
        steps = plan.bringup(self.cfg)
        ops = [s.op for s in steps]
        self.assertEqual(ops[0], "powerbox_connect")
        dc_i = next(i for i, s in enumerate(steps) if s.prop == "POWER_CHANNELS")
        usb_i = next(i for i, s in enumerate(steps) if s.prop == "USB_PORTS")
        wait_i = ops.index("wait")
        first_dev = ops.index("device_connect")
        self.assertLess(dc_i, usb_i)
        self.assertLess(usb_i, wait_i)
        self.assertLess(wait_i, first_dev)
        self.assertEqual(steps[wait_i].seconds, 10)
        self.assertEqual([s.target for s in steps if s.op == "device_connect"],
                         ["main_camera", "guide_camera", "focuser", "filter_wheel", "mount", "rotator"])
        self.assertEqual(steps[dc_i].values, {f"POWER_CHANNEL_{n}": True for n in range(1, 6)})

    def test_bringup_enables_outputs_devices_depend_on(self):
        data = example()
        data["powerbox"]["dc_on"] = []
        data["powerbox"]["usb_on"] = []
        steps = plan.bringup(parse(data))
        by_prop = {s.prop: s.values for s in steps if s.op == "switch"}
        self.assertEqual(by_prop["POWER_CHANNELS"], {"POWER_CHANNEL_1": True, "POWER_CHANNEL_2": True})
        self.assertEqual(by_prop["USB_PORTS"], {"USB_PORT_1": True, "USB_PORT_2": True})

    def test_dew_and_regulated_output(self):
        data = example()
        data["powerbox"]["dew_percent"] = {"1": 40, "2": 0}
        data["powerbox"]["regulated_volts"] = 12.0
        steps = plan.bringup(parse(data))
        vals = {s.prop: s.values for s in steps}
        self.assertEqual(vals["DEW_DUTY_CYCLES"], {"DEW_CHANNEL_1": 40.0, "DEW_CHANNEL_2": 0.0})
        self.assertEqual(vals["DEW_CHANNELS"], {"DEW_CHANNEL_1": True, "DEW_CHANNEL_2": False})
        self.assertEqual(vals["VARIABLE_VOLTAGES"], {"VAR_CHANNEL_1": 12.0})

    def test_shutdown_devices_first_powerbox_last(self):
        steps = plan.shutdown(self.cfg)
        self.assertEqual([s.target for s in steps if s.op == "device_disconnect"],
                         ["rotator", "mount", "filter_wheel", "focuser", "guide_camera", "main_camera"])
        self.assertNotIn("powerbox_disconnect", [s.op for s in steps])  # closing its port reboots the box
        self.assertIn("POWER_CHANNELS", [s.prop for s in steps])
        self.assertNotIn("USB_PORTS", [s.prop for s in steps])  # shutdown_usb_off = [] by default

    def test_recover_cycles_only_the_affected_group(self):
        steps = plan.recover(self.cfg, "focuser")
        self.assertEqual([s.target for s in steps if s.op == "device_disconnect"], ["guide_camera", "focuser", "filter_wheel", "rotator"])
        switches = [s.values for s in steps if s.op == "switch"]
        self.assertEqual(switches, [{"USB_PORT_1": False}, {"USB_PORT_1": True}])
        self.assertEqual(steps[-1].op, "device_connect")

    def test_recover_rejects_devices_not_on_the_box(self):
        with self.assertRaisesRegex(ValueError, "not powered through"):
            plan.recover(self.cfg, "mount")

    def test_no_powerbox(self):
        data = example()
        data["powerbox"] = {"enabled": False}
        for d in data["device"]:
            d["usb_group"], d["dc"] = 0, []
        steps = plan.bringup(parse(data))
        self.assertTrue(all(s.op == "device_connect" for s in steps))
        self.assertNotIn("indi_svbony_powerbox", parse(data).drivers())


class UdevTests(unittest.TestCase):
    def test_powerbox_found_on_any_socket_by_usb_id(self):
        out = udev.render(parse(example()))
        self.assertIn('ATTRS{idVendor}=="03c3", SYMLINK+="zwo-mount"', out)
        self.assertIn('MODE="0660"', out)
        self.assertNotIn('MODE="0666"', out)
        self.assertIn('ENV{ID_VENDOR_ID}=="1a86", ENV{ID_MODEL_ID}=="7523", SYMLINK+="svbony-powerbox"', out)
        self.assertNotIn("ID_PATH", out)

    def test_bad_usb_id_rejected(self):
        data = example()
        data["powerbox"]["usb_ids"] = ['1a86", RUN+="/bin/sh']
        with self.assertRaises(ConfigError):
            parse(data)

    def test_pinned_by_path_or_serial(self):
        data = example()
        data["powerbox"]["udev_id_path"] = "platform-xhci-hcd.0-usb-0:1.4:1.0"
        out = udev.render(parse(data))
        self.assertIn('ENV{ID_PATH}=="platform-xhci-hcd.0-usb-0:1.4:1.0", SYMLINK+="svbony-powerbox"', out)
        data["powerbox"]["udev_id_path"], data["powerbox"]["udev_serial"] = "", "A50285BI"
        self.assertIn('ENV{ID_SERIAL_SHORT}=="A50285BI"', udev.render(parse(data)))


class IdentifyTests(unittest.TestCase):
    AM3 = "DEVNAME=/dev/ttyACM0\nID_VENDOR_ID=03c3\nID_MODEL_ID=4001\nID_VENDOR=ZWO_Systems\nID_MODEL=ZWO_Device\nID_PATH=platform-xhci-hcd.1-usb-0:1:1.0\nID_SERIAL_SHORT=XYZ\n"
    CH340 = "DEVNAME=/dev/ttyUSB0\nID_VENDOR_ID=1a86\nID_MODEL_ID=7523\nID_VENDOR=1a86\nID_MODEL=USB_Serial\nID_PATH=platform-xhci-hcd.0-usb-0:1.4:1.0\n"

    def test_parse_and_guess(self):
        am3 = identify.parse_udev_properties("/dev/ttyACM0", self.AM3)
        self.assertEqual((am3.vendor_id, am3.model_id, am3.serial), ("03c3", "4001", "XYZ"))
        self.assertIn("ZWO", am3.guess)
        ch = identify.parse_udev_properties("/dev/ttyUSB0", self.CH340)
        self.assertIn("SV241", ch.guess)
        self.assertEqual(ch.serial, "")

    def test_diff_finds_the_newly_plugged_device(self):
        am3 = identify.parse_udev_properties("/dev/ttyACM0", self.AM3)
        ch = identify.parse_udev_properties("/dev/ttyUSB0", self.CH340)
        self.assertEqual(identify.diff([am3], [am3, ch]), [ch])
        self.assertEqual(identify.diff([am3, ch], [am3, ch]), [])


if __name__ == "__main__":
    unittest.main()
