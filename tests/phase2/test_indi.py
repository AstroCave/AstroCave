import math
import unittest

from _path import PHASE2  # noqa: F401
from acave_devices.errors import IndiConnectionError
from acave_devices.indi import IndiStream, new_vector_xml, parse_number

DEF = b"""<defSwitchVector device="SVBONY PowerBox" name="CONNECTION" label="Connection" group="Main Control"
 state="Idle" perm="rw" rule="OneOfMany" timeout="60">
  <defSwitch name="CONNECT" label="Connect">Off</defSwitch>
  <defSwitch name="DISCONNECT" label="Disconnect">On</defSwitch>
</defSwitchVector>
<defNumberVector device="SVBONY PowerBox" name="WEATHER_SV_SENSORS" state="Ok" perm="ro">
  <defNumber name="SHT40_TEMP" label="Temperature(C)" format="%.2f" min="-50" max="80" step="0">7.25</defNumber>
  <defNumber name="SHT40_HUMI" format="%.1f" min="0" max="100" step="0">81.5</defNumber>
  <defNumber name="DEW_POINT" format="%.2f" min="-50" max="80" step="0">4.2</defNumber>
</defNumberVector>
<defTextVector device="ZWO AM5" name="DEVICE_PORT" state="Idle" perm="rw"><defText name="PORT">/dev/ttyACM0</defText></defTextVector>
"""


class StreamTests(unittest.TestCase):
    def test_definitions_build_cache(self):
        s = IndiStream()
        changed = s.feed(DEF)
        self.assertIn(("SVBONY PowerBox", "CONNECTION"), changed)
        conn = s.props[("SVBONY PowerBox", "CONNECTION")]
        self.assertEqual(conn.kind, "Switch")
        self.assertEqual(conn.on(), ["DISCONNECT"])
        self.assertEqual(conn.rule, "OneOfMany")
        self.assertEqual(conn.labels["CONNECT"], "Connect")
        w = s.props[("SVBONY PowerBox", "WEATHER_SV_SENSORS")].values
        self.assertAlmostEqual(w["SHT40_TEMP"], 7.25)
        self.assertEqual(s.props[("ZWO AM5", "DEVICE_PORT")].values["PORT"], "/dev/ttyACM0")
        self.assertEqual(s.devices(), {"SVBONY PowerBox", "ZWO AM5"})

    def test_set_updates_values_and_state(self):
        s = IndiStream()
        s.feed(DEF)
        s.feed(b'<setSwitchVector device="SVBONY PowerBox" name="CONNECTION" state="Ok" message="connected">'
               b'<oneSwitch name="CONNECT">On</oneSwitch><oneSwitch name="DISCONNECT">Off</oneSwitch></setSwitchVector>')
        conn = s.props[("SVBONY PowerBox", "CONNECTION")]
        self.assertEqual((conn.state, conn.on()), ("Ok", ["CONNECT"]))
        self.assertEqual(s.messages[-1].text, "connected")

    def test_chunks_split_anywhere(self):
        whole = IndiStream()
        whole.feed(DEF)
        parts = IndiStream()
        for i in range(0, len(DEF), 7):  # 7-byte chunks cut tags and attribute values in half
            parts.feed(DEF[i:i + 7])
        self.assertEqual({k: v.values for k, v in whole.props.items()}, {k: v.values for k, v in parts.props.items()})

    def test_delete_property_and_device(self):
        s = IndiStream()
        s.feed(DEF)
        s.feed(b'<delProperty device="SVBONY PowerBox" name="CONNECTION"/>')
        self.assertNotIn(("SVBONY PowerBox", "CONNECTION"), s.props)
        s.feed(b'<delProperty device="SVBONY PowerBox"/>')
        self.assertEqual(s.devices(), {"ZWO AM5"})

    def test_message_and_blob_are_handled(self):
        s = IndiStream()
        s.feed(b'<message device="ZWO AM5" timestamp="2026-10-19T10:00:00" message="Mount parked"/>')
        s.feed(b'<setBLOBVector device="ZWO CCD" name="CCD1" state="Ok"><oneBLOB name="CCD1" size="3" format=".fits">QUJD</oneBLOB></setBLOBVector>')
        self.assertEqual(s.messages[0].text, "Mount parked")
        self.assertEqual(s.props[("ZWO CCD", "CCD1")].values, {})  # blob payloads are not cached

    def test_garbage_bytes_from_a_driver_do_not_break_the_stream(self):
        # a power box rebooting mid-line: raw serial bytes (control characters, invalid UTF-8) in a message
        s = IndiStream()
        s.feed(DEF)
        s.feed(b'<message device="SVBONY PowerBox" timestamp="2026-10-22T13:35:39" message="read \x01\x1b\xff\xfe ok"/>')
        s.feed(b'<setNumberVector device="SVBONY PowerBox" name="WEATHER_SV_SENSORS" state="Ok">'
               b'<oneNumber name="SHT40_HUMI">72</oneNumber></setNumberVector>')
        self.assertTrue(s.messages[-1].text.startswith("read "))
        self.assertEqual(s.props[("SVBONY PowerBox", "WEATHER_SV_SENSORS")].values["SHT40_HUMI"], 72.0)
        deg = '<message device="ZWO AM5" message="8.9 \u00b0C"/>'.encode()   # a 2-byte character split in two
        cut = deg.index(b"\xc2") + 1
        s.feed(deg[:cut])
        s.feed(deg[cut:])
        self.assertEqual(s.messages[-1].text, "8.9 \u00b0C")

    def test_unreadable_stream_asks_for_a_reconnect(self):
        s = IndiStream()
        with self.assertRaises(IndiConnectionError):
            s.feed(b'<setNumberVector device="X" name="Y" <<>')

    def test_sexagesimal_numbers(self):
        self.assertAlmostEqual(parse_number("12:30:00"), 12.5)
        self.assertAlmostEqual(parse_number("-05 30 00"), -5.5)
        self.assertAlmostEqual(parse_number(" 3.25 "), 3.25)
        with self.assertRaises(ValueError):
            parse_number("abc")
        s = IndiStream()
        s.feed(b'<defNumberVector device="M" name="N" perm="ro"><defNumber name="X">garbage</defNumber></defNumberVector>')
        self.assertTrue(math.isnan(s.props[("M", "N")].values["X"]))

    def test_new_vector_xml_escapes(self):
        x = new_vector_xml("Text", 'Dev "1"', "DEVICE_PORT", {"PORT": "/dev/a&b<c>"})
        self.assertIn("device='Dev \"1\"'", x)
        self.assertIn("/dev/a&amp;b&lt;c&gt;", x)
        self.assertEqual(new_vector_xml("Switch", "D", "P", {"A": True, "B": False}),
                         '<newSwitchVector device="D" name="P"><oneSwitch name="A">On</oneSwitch>'
                         '<oneSwitch name="B">Off</oneSwitch></newSwitchVector>')
        self.assertIn(">12.5<", new_vector_xml("Number", "D", "P", {"V": 12.5}))
        with self.assertRaises(ValueError):
            new_vector_xml("Light", "D", "P", {"A": 1})


if __name__ == "__main__":
    unittest.main()


class FullVectorTests(unittest.TestCase):
    def test_partial_switch_becomes_full_in_defined_order(self):
        from acave_devices.indi import Property, full_vector
        p = Property("PB", "USB_PORTS", "Switch", rule="AnyOfMany", values={"USB_PORT_1": True, "USB_PORT_2": True})
        self.assertEqual(list(full_vector(p, {"USB_PORT_2": False}).items()),
                         [("USB_PORT_1", True), ("USB_PORT_2", False)])

    def test_one_of_many_turns_others_off(self):
        from acave_devices.indi import Property, full_vector
        p = Property("PB", "CONNECTION", "Switch", rule="OneOfMany", values={"CONNECT": False, "DISCONNECT": True})
        self.assertEqual(full_vector(p, {"CONNECT": True}), {"CONNECT": True, "DISCONNECT": False})

    def test_unknown_element_rejected(self):
        from acave_devices.errors import DeviceError
        from acave_devices.indi import Property, full_vector
        p = Property("PB", "USB_PORTS", "Switch", values={"USB_PORT_1": True})
        with self.assertRaises(DeviceError):
            full_vector(p, {"USB_PORT_9": True})

