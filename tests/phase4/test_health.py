"""Rig health: power-box link loss and recovery, input voltage alarms, device reconnects."""

from __future__ import annotations

import os
import threading
import unittest
from xml.sax.saxutils import quoteattr

import _path  # noqa: F401
from acave_api.health import HealthService
from fake_indiserver import MOUNT, PB, P, _vec
from helpers import MountFixture, wait

FAST = ("[health]\nperiod_s = 0.05\nlink_window_s = 1.0\nsettle_s = 0.3\nstartup_grace_s = 0\n"
        "retry_s = 0.5\nretry_max_s = 2.0\nconnect_timeout_s = 3\n")


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture(extra=FAST)
        self.srv, w = self.f.server, self.f.server.world
        w.pb_port_expected, w.mount_port_expected = "/tmp/acave-test-svbony", "/tmp/acave-test-mount"
        pbx = w.devices[PB]
        pbx["DEVICE_PORT"].values = {"PORT": w.pb_port_expected}
        pbx["CONNECTION"].values = {"CONNECT": True, "DISCONNECT": False}
        pbx["POWER_SENSORS"] = P("Number", {"SENSOR_VOLTAGE": 12.7, "SENSOR_CURRENT": 0.5, "SENSOR_POWER": 6.4},
                                 perm="ro")
        self.srv._broadcast(_vec("set", PB, "CONNECTION", pbx["CONNECTION"]))
        self.srv._broadcast(_vec("def", PB, "POWER_SENSORS", pbx["POWER_SENSORS"]))
        m = w.devices[MOUNT]  # what the fake requires for a mount connect to succeed
        m["CONNECTION_MODE"].values = {"CONNECTION_SERIAL": True, "CONNECTION_TCP": False}
        m["DEVICE_PORT"].values = {"PORT": w.mount_port_expected}
        m["DEVICE_BAUD_RATE"].values = {"9600": True, "115200": False}
        for dev, name in ((PB, "DEVICE_PORT"), (MOUNT, "DEVICE_PORT")):
            self.srv._broadcast(_vec("set", dev, name, w.devices[dev][name]))
        cfg = self.f.cfg
        cfg.devices.powerbox.port = w.pb_port_expected
        cfg.devices.powerbox.usb_ids = []  # no USB scan off the Pi
        cfg.devices.powerbox.enumerate_wait = 0.1
        cfg.devices.devices = [d for d in cfg.devices.devices if d.role == "mount"]
        cfg.devices.devices[0].port = w.mount_port_expected
        wait(lambda: self.f.hub.values(PB, "POWER_SENSORS"), what="power sensors")
        self.h = HealthService(self.f.hub, cfg)
        self.h.scan = lambda: []  # no serial devices off the Pi
        self.h.start()

    def tearDown(self):
        self.h.stop()
        self.f.close()

    def texts(self):
        return [a["text"] for a in self.h.alarms]

    def set_pb(self, name, values):
        p = self.srv.world.devices[PB][name]
        p.values.update(values)
        self.srv._broadcast(_vec("set", PB, name, p))

    def test_healthy_rig_has_no_problems(self):
        wait(lambda: self.h.pb.state == "ok" and self.h.devices.get("mount", None)
             and self.h.devices["mount"].state == "ok", what="all ok")
        self.assertEqual(self.h.problems, [])

    def test_serial_error_storm_reconnects_the_power_box(self):
        wait(lambda: self.h.pb.state == "ok", what="power box ok")
        msg = "[ERROR] Serial write error: Write Error: Input/output error"
        self.srv._broadcast("".join(f"<message device={quoteattr(PB)} timestamp=\"2026-10-20T22:00:00\" "
                                    f"message={quoteattr(msg)}/>" for _ in range(15)))
        wait(lambda: any("power box link lost" in t for t in self.texts()), what="link-lost alarm")
        wait(lambda: any("power box reconnected" in t for t in self.texts()), timeout=8, what="reconnect")
        log = [(n, v) for d, n, v in self.srv.world.log if d == PB]
        names = [n for n, _ in log]
        self.assertIn(("CONNECTION", {"CONNECT": False, "DISCONNECT": True}), log)
        i = names.index("CONNECTION")
        self.assertIn("POWER_CHANNELS", names[i:])   # outputs switched back on after the reconnect
        self.assertIn("USB_PORTS", names[i:])
        wait(lambda: self.h.pb.state == "ok", what="link restored")
        self.assertIn("power box link restored", self.texts())

    def test_power_box_is_found_on_a_new_port(self):
        """2026-10-23: the box moved to another USB socket; it is looked for by its USB id."""
        from acave_devices.identify import SerialDevice
        wait(lambda: self.h.pb.state == "ok", what="power box ok")
        w = self.srv.world
        self.h.cfg.devices.powerbox.port = "/dev/acave-test-no-such-link"
        self.h.cfg.devices.powerbox.usb_ids = ["1a86:7523"]
        self.h.scan = lambda: [SerialDevice(n, "1a86", "7523", "", "", "", "") for n in
                               ("/tmp/acave-test-other", w.mount_port_expected, w.pb_port_expected)]
        self.set_pb("DEVICE_PORT", {"PORT": "/tmp/acave-test-old"})
        self.set_pb("CONNECTION", {"CONNECT": False, "DISCONNECT": True})
        wait(lambda: any("power box reconnected" in t for t in self.texts()), timeout=10, what="reconnect")
        tried = [v["PORT"] for d, n, v in w.log if d == PB and n == "DEVICE_PORT"]
        self.assertEqual(tried, ["/tmp/acave-test-other", w.pb_port_expected])  # the mount's port is in use
        self.assertTrue(w.devices[PB]["CONNECTION"].values["CONNECT"])

    def test_missing_input_voltage_is_an_alarm(self):
        wait(lambda: self.h.pb.state == "ok", what="power box ok")
        self.set_pb("POWER_SENSORS", {"SENSOR_VOLTAGE": 1.56})
        wait(lambda: any(p["what"] == "power" for p in self.h.problems), what="voltage problem")
        self.assertIn("12 V supply is missing", self.h.problems[0]["text"])
        self.assertEqual(sum("1.56 V" in t for t in self.texts()), 1)  # raised once, not every pass
        self.set_pb("POWER_SENSORS", {"SENSOR_VOLTAGE": 12.6})
        wait(lambda: not self.h.problems, what="cleared")
        self.assertIn("power box input back to 12.60 V", self.texts())

    def test_stuck_sensor_pattern_is_named(self):
        wait(lambda: self.h.pb.state == "ok", what="power box ok")
        self.set_pb("POWER_SENSORS", {"SENSOR_VOLTAGE": 1.56, "SENSOR_CURRENT": 0.00156, "SENSOR_POWER": 0.00156})
        wait(lambda: any("sensors are stuck" in t for t in self.texts()), what="sensor alarm")
        self.assertFalse(any(p["what"] == "power" for p in self.h.problems))   # logged once, not a standing error

    def test_dropped_device_is_reconnected(self):
        wait(lambda: self.h.devices.get("mount") and self.h.devices["mount"].state == "ok", what="mount ok")
        conn = self.srv.world.devices[MOUNT]["CONNECTION"]
        conn.values = {"CONNECT": False, "DISCONNECT": True}
        self.srv._broadcast(_vec("set", MOUNT, "CONNECTION", conn))
        wait(lambda: any("reconnecting (attempt 1)" in t for t in self.texts()), what="reconnect attempt")
        wait(lambda: self.h.devices["mount"].state == "ok", what="mount reconnected")
        self.assertTrue(any("connected again" in t for t in self.texts()))
        self.assertIn((MOUNT, "CONNECTION", {"CONNECT": True, "DISCONNECT": False}), self.srv.world.log)

    def test_driver_error_storm_reconnects_a_device(self):
        wait(lambda: self.h.devices.get("mount") and self.h.devices["mount"].state == "ok", what="mount ok")
        msg = "[ERROR] Error reading RA/DEC."   # mount re-enumerated on USB; driver still on the dead tty
        self.srv._broadcast("".join(f"<message device={quoteattr(MOUNT)} timestamp=\"2026-10-21T16:12:50\" "
                                    f"message={quoteattr(msg)}/>" for _ in range(15)))
        wait(lambda: any("keeps failing to read" in t for t in self.texts()), what="storm alarm")
        wait(lambda: (MOUNT, "CONNECTION", {"CONNECT": True, "DISCONNECT": False}) in self.srv.world.log,
             timeout=8, what="reconnect")
        self.assertIn((MOUNT, "CONNECTION", {"CONNECT": False, "DISCONNECT": True}), self.srv.world.log)
        wait(lambda: self.h.devices["mount"].state == "ok", what="mount ok again")

    def test_no_reconnect_when_disabled(self):
        self.h.hcfg.reconnect_devices = False
        wait(lambda: self.h.devices.get("mount") and self.h.devices["mount"].state == "ok", what="mount ok")
        conn = self.srv.world.devices[MOUNT]["CONNECTION"]
        conn.values = {"CONNECT": False, "DISCONNECT": True}
        self.srv._broadcast(_vec("set", MOUNT, "CONNECTION", conn))
        wait(lambda: any(p["what"] == "mount" for p in self.h.problems), what="problem shown")
        self.assertNotIn((MOUNT, "CONNECTION", {"CONNECT": True, "DISCONNECT": False}), self.srv.world.log)


    def test_optional_device_that_is_not_plugged_in_is_not_a_problem(self):
        from acave_devices.config import DeviceConf
        self.f.cfg.devices.devices += [DeviceConf("rotator", "indi_asi_rotator", ["ZWO CAA"], optional=True),
                                       DeviceConf("focuser", "indi_asi_focuser", ["ZWO EAF"])]
        wait(lambda: any(p["what"] == "focuser" for p in self.h.problems), what="the missing focuser reported")
        self.assertFalse([p for p in self.h.problems if p["what"] == "rotator"])


class ReconnectHookTests(HealthTests):
    """The health watcher must not reconnect the mount by USB over a chosen network link."""

    def test_a_role_with_its_own_reconnect_is_left_to_it(self):
        calls = []
        self.h.reconnect_hooks["mount"] = lambda name: calls.append(name) or True
        sent_before = len(self.f.sent("CONNECTION")) if hasattr(self.f, "sent") else 0
        d = next(x for x in self.f.cfg.devices.devices if x.role == "mount")
        self.h._reconnect("ZWO AM5", d)
        self.assertEqual(calls, ["ZWO AM5"])
        if hasattr(self.f, "sent"):
            self.assertEqual(len(self.f.sent("CONNECTION")), sent_before)   # it did not touch the connection itself


class MuteTests(unittest.TestCase):
    """Warnings can be suppressed: a rig may have no power box, guide camera or
    filter wheel, and its Pi's supply may be a known PoE splitter."""

    def setUp(self):
        self.f = MountFixture(extra=FAST)
        self.addCleanup(self.f.close)
        self.h = HealthService(self.f.hub, self.f.cfg)
        self.h.checks.append(("pi_power", lambda: "the Pi's supply dipped"))

    def test_a_muted_warning_leaves_the_banner_stays_listed_and_survives_a_restart(self):
        self.h.check()
        self.assertIn("pi_power", [p["what"] for p in self.h.problems])
        st = self.h.mute("pi_power")
        self.assertNotIn("pi_power", [p["what"] for p in st["problems"]])
        self.assertEqual(st["muted"][0]["what"], "pi_power")
        self.h.check()
        self.assertNotIn("pi_power", [p["what"] for p in self.h.problems])
        self.assertTrue(self.h.status()["muted"][0]["active"])          # still true, just not shown
        again = HealthService(self.f.hub, self.f.cfg)                    # kept across restarts
        self.assertIn("pi_power", again.muted)
        again.mute("pi_power", False)
        again.checks.append(("pi_power", lambda: "the Pi's supply dipped"))
        again.check()
        self.assertIn("pi_power", [p["what"] for p in again.problems])
        with self.assertRaises(ValueError):
            again.mute("")

    def test_a_muted_warning_sounds_no_alarm(self):
        self.h.mute("pi_power")
        self.h.check()
        self.assertEqual([a["level"] for a in self.h.alarms if "dipped" in a["text"]], ["info"])


class LateUsbTests(unittest.TestCase):
    """2026-10-22: a CAA plugged in after start-up was never found; a frozen CAA link needed a replug."""

    CAA = "ZWO CAA CAA"

    def setUp(self):
        import os
        import tempfile
        from pathlib import Path

        from acave_api import health as hmod
        from acave_devices.config import DeviceConf
        self.f = MountFixture(extra=FAST)
        self.srv, cfg = self.f.server, self.f.cfg
        cfg.devices.powerbox.enabled = False
        cfg.devices.devices = [DeviceConf("rotator", "indi_asi_rotator", ["ZWO CAA"], optional=True)]
        self.tmp = Path(tempfile.mkdtemp())
        self.usb = self.tmp / "usb"
        self.usb.mkdir()
        self.plug("1-1", "05e3", "0610", 2)                        # a hub that was there at start-up
        cfg.devices.indi.control_fifo = str(self.tmp / "control")
        os.mkfifo(cfg.devices.indi.control_fifo)
        self.lines: list[str] = []
        self.done = False
        threading.Thread(target=self._read_fifo, daemon=True).start()
        self._old = hmod.USB_SETTLE_S
        hmod.USB_SETTLE_S = 0.2
        self.h = HealthService(self.f.hub, cfg)
        self.h.usb_root = str(self.usb)
        self.h.sleep = lambda s: None
        self.h.start()
        wait(lambda: self.h._usb is not None, what="usb baseline")  # noqa: SLF001

    def tearDown(self):
        import shutil

        from acave_api import health as hmod
        hmod.USB_SETTLE_S = self._old
        self.h.stop()
        self.f.close()
        self.done = True
        try:                                                       # release the reader thread if it waits
            os.close(os.open(self.f.cfg.devices.indi.control_fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _read_fifo(self):
        """Like indiserver: read until the writer leaves, then reopen (until the test ends)."""
        while not self.done:
            with open(self.f.cfg.devices.indi.control_fifo) as fifo:
                self.lines += fifo.read().splitlines()

    def plug(self, port, vid, pid, devnum):
        d = self.usb / port
        d.mkdir()
        for k, v in (("idVendor", vid), ("idProduct", pid), ("devnum", devnum)):
            (d / k).write_text(f"{v}\n")

    def define_caa(self):
        self.srv.world.devices[self.CAA] = {"CONNECTION": P("Switch", {"CONNECT": False, "DISCONNECT": True},
                                                            rule="OneOfMany")}
        self.srv._broadcast(_vec("def", self.CAA, "CONNECTION", self.srv.world.devices[self.CAA]["CONNECTION"]))

    def test_plugged_in_late_restarts_only_its_driver_then_connects_it(self):
        self.assertEqual(self.h.problems, [])                       # optional and absent: not a problem
        self.plug("1-1.1", "03c3", "1f20", 8)                      # the CAA
        wait(lambda: self.lines == ["stop indi_asi_rotator", "start indi_asi_rotator"], timeout=30, what="driver restart")   # 5 s and 15 s timed out under the parallel suite
        self.define_caa()                                          # the restarted driver finds it
        wait(lambda: (self.CAA, "CONNECTION", {"CONNECT": True, "DISCONNECT": False}) in self.srv.world.log,
             what="connected")
        self.assertTrue(any("restarting its driver (indi_asi_rotator)" in a["text"] for a in self.h.alarms))

    def test_a_driver_running_other_devices_is_left_alone(self):
        from acave_devices.config import DeviceConf
        self.f.cfg.devices.devices.append(DeviceConf("main_camera", "indi_asi_ccd", ["ZWO CCD ASI585"]))
        drv = P("Text", {"DRIVER_EXEC": "indi_asi_ccd"}, perm="ro")
        self.srv._broadcast(_vec("def", "ZWO CCD ASI120MM-S", "DRIVER_INFO", drv))   # the guide camera is in use
        wait(lambda: "ZWO CCD ASI120MM-S" in self.f.hub.devices(), what="guide camera")
        self.plug("1-1.2", "03c3", "260a", 9)
        wait(lambda: self.lines, what="a restart")
        import time as _t
        _t.sleep(0.5)
        self.assertNotIn("stop indi_asi_ccd", self.lines)          # never interrupts a camera driver at work
        self.assertIn("stop indi_asi_rotator", self.lines)

    def test_a_device_whose_driver_lost_its_properties_gets_a_fresh_driver(self):
        """After a USB fault the AM5's driver kept running with no CONNECTION: 32 reconnects failed."""
        drv = P("Text", {"DRIVER_EXEC": "indi_asi_rotator"}, perm="ro")
        self.srv._broadcast(_vec("def", self.CAA, "DRIVER_INFO", drv))       # the device, but no CONNECTION
        wait(lambda: self.lines == ["stop indi_asi_rotator", "start indi_asi_rotator"], timeout=30, what="driver restart")   # 5 s and 15 s timed out under the parallel suite
        self.assertTrue(any("its driver lost it; restarting its driver" in a["text"] for a in self.h.alarms))

    def test_a_driver_that_stops_answering_is_restarted(self):
        """The camera driver can hang after a stopped recording; INDI still showed it connected."""
        from acave_api import health as hmod
        old = hmod.SILENT_S, hmod.PING_ANSWER_S, hmod.FINAL_WAIT_S
        hmod.SILENT_S, hmod.PING_ANSWER_S, hmod.FINAL_WAIT_S = 0.3, 0.3, 0.5
        self.addCleanup(lambda: (setattr(hmod, "SILENT_S", old[0]), setattr(hmod, "PING_ANSWER_S", old[1]),
                                 setattr(hmod, "FINAL_WAIT_S", old[2])))
        self.srv.world.devices[self.CAA] = {"CONNECTION": P("Switch", {"CONNECT": True, "DISCONNECT": False},
                                                            rule="OneOfMany")}
        self.srv._broadcast(_vec("def", self.CAA, "CONNECTION", self.srv.world.devices[self.CAA]["CONNECTION"]))
        wait(lambda: self.h.devices.get("rotator") and self.h.devices["rotator"].state == "ok", what="connected")
        import time as _t
        _t.sleep(1.2)                                              # quiet, but it answers when asked: left alone
        self.assertNotIn("stop indi_asi_rotator", self.lines)
        self.srv.world.hung = {self.CAA}                           # now its driver hangs
        stop = threading.Event()

        def others_talk():   # other devices keep talking: the hub is reading, only this driver is silent
            while not stop.is_set():
                self.f.hub.heard["SVBONY PowerBox"] = _t.monotonic()
                _t.sleep(0.05)
        threading.Thread(target=others_talk, daemon=True).start()
        self.addCleanup(stop.set)
        wait(lambda: self.lines == ["stop indi_asi_rotator", "start indi_asi_rotator"], timeout=30, what="driver restart")   # 15 s timed out under the parallel suite
        self.assertTrue(any("its driver stopped answering; restarting its driver" in a["text"] for a in self.h.alarms))

    def test_a_silent_device_on_a_driver_another_camera_is_using_is_reconnected_alone(self):
        """When the ASI120 goes quiet, restarting indi_asi_ccd would drop the cooled ASI2600
        mid-plan. While the driver's other camera works, only the silent device is reconnected."""
        from acave_api import health as hmod
        old = hmod.SILENT_S, hmod.PING_ANSWER_S, hmod.FINAL_WAIT_S
        hmod.SILENT_S, hmod.PING_ANSWER_S, hmod.FINAL_WAIT_S = 0.3, 0.3, 0.5
        self.addCleanup(lambda: (setattr(hmod, "SILENT_S", old[0]), setattr(hmod, "PING_ANSWER_S", old[1]),
                                 setattr(hmod, "FINAL_WAIT_S", old[2])))
        self.h._shared_at_work = lambda drv, name: "ZWO CCD ASI2600MC Pro (cooled)"  # noqa: SLF001
        again = []
        self.h._reconnect = lambda name, d=None: again.append(name)  # noqa: SLF001
        self.srv.world.devices[self.CAA] = {"CONNECTION": P("Switch", {"CONNECT": True, "DISCONNECT": False},
                                                            rule="OneOfMany")}
        self.srv._broadcast(_vec("def", self.CAA, "CONNECTION", self.srv.world.devices[self.CAA]["CONNECTION"]))
        wait(lambda: self.h.devices.get("rotator") and self.h.devices["rotator"].state == "ok", what="connected")
        import time as _t
        self.srv.world.hung = {self.CAA}
        stop = threading.Event()

        def others_talk():
            while not stop.is_set():
                self.f.hub.heard["SVBONY PowerBox"] = _t.monotonic()
                _t.sleep(0.05)
        threading.Thread(target=others_talk, daemon=True).start()
        self.addCleanup(stop.set)
        wait(lambda: again, timeout=30, what="the device reconnected on its own")
        self.assertEqual(again[0], self.CAA)
        self.assertNotIn("stop indi_asi_rotator", self.lines)
        self.assertTrue(any("not restarting indi_asi_rotator" in a["text"] for a in self.h.alarms))

    def test_a_driver_that_answers_the_last_ask_late_is_left_running(self):
        """Idle accessory drivers were once restarted 144 times in 13 days; a slow driver is not restarted."""
        from acave_api import health as hmod
        old = hmod.SILENT_S, hmod.PING_ANSWER_S, hmod.FINAL_WAIT_S
        hmod.SILENT_S, hmod.PING_ANSWER_S, hmod.FINAL_WAIT_S = 0.3, 0.3, 3.0
        self.addCleanup(lambda: (setattr(hmod, "SILENT_S", old[0]), setattr(hmod, "PING_ANSWER_S", old[1]),
                                 setattr(hmod, "FINAL_WAIT_S", old[2])))
        self.srv.world.devices[self.CAA] = {"CONNECTION": P("Switch", {"CONNECT": True, "DISCONNECT": False},
                                                            rule="OneOfMany")}
        self.srv._broadcast(_vec("def", self.CAA, "CONNECTION", self.srv.world.devices[self.CAA]["CONNECTION"]))
        wait(lambda: self.h.devices.get("rotator") and self.h.devices["rotator"].state == "ok", what="connected")
        import time as _t
        self.srv.world.hung = {self.CAA}
        stop = threading.Event()

        def others_talk():
            while not stop.is_set():
                self.f.hub.heard["SVBONY PowerBox"] = _t.monotonic()
                _t.sleep(0.05)
        threading.Thread(target=others_talk, daemon=True).start()
        self.addCleanup(stop.set)
        tr = lambda: self.h.devices["rotator"]   # noqa: E731
        wait(lambda: tr().final_at > 0, timeout=10, what="the last ask")
        self.srv.world.hung = set()                                # it answers, late
        self.srv._broadcast(_vec("def", self.CAA, "CONNECTION", self.srv.world.devices[self.CAA]["CONNECTION"]))
        wait(lambda: tr().final_at == 0, timeout=5, what="answer noticed")
        _t.sleep(3.5)
        self.assertNotIn("stop indi_asi_rotator", self.lines)

    def test_driver_snapshot_reads_thread_states(self):
        import tempfile
        from pathlib import Path
        from acave_api.health import driver_snapshot
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "4242"
            (p / "task" / "4242").mkdir(parents=True); (p / "task" / "4243").mkdir()
            (p / "cmdline").write_bytes(b"/usr/bin/indi_asi_focuser\0")
            (p / "task" / "4242" / "stat").write_text("4242 (indi_asi_focuse) S 1 2 3")
            (p / "task" / "4242" / "wchan").write_text("do_select")
            (p / "task" / "4243" / "stat").write_text("4243 (indi_asi_focuse) D 1 2 3")
            (p / "task" / "4243" / "wchan").write_text("usb_kill_urb")
            self.assertEqual(driver_snapshot("indi_asi_focuser", Path(d)),
                             "pid 4242: S do_select, D usb_kill_urb")
            self.assertIn("no such process", driver_snapshot("indi_asi_wheel", Path(d)))

    def test_silence_while_the_hub_is_held_up_is_not_a_hang(self):
        """A call can hold the hub for seconds; the filter wheel's and the camera's drivers must not be restarted."""
        from acave_api import health as hmod
        old = hmod.SILENT_S, hmod.PING_ANSWER_S
        hmod.SILENT_S, hmod.PING_ANSWER_S = 0.3, 0.3
        self.addCleanup(lambda: (setattr(hmod, "SILENT_S", old[0]), setattr(hmod, "PING_ANSWER_S", old[1])))
        self.srv.world.devices[self.CAA] = {"CONNECTION": P("Switch", {"CONNECT": True, "DISCONNECT": False},
                                                            rule="OneOfMany")}
        self.srv._broadcast(_vec("def", self.CAA, "CONNECTION", self.srv.world.devices[self.CAA]["CONNECTION"]))
        wait(lambda: self.h.devices.get("rotator") and self.h.devices["rotator"].state == "ok", what="connected")
        import time as _t
        for _ in range(3):   # a call holds the hub (as a refused camera setting did): nothing is read meanwhile
            self.f.hub.call(lambda c: _t.sleep(1.5), timeout=5)
            _t.sleep(0.1)
        _t.sleep(0.5)
        self.assertNotIn("stop indi_asi_rotator", self.lines)      # a working driver, a busy hub: left alone

    def test_a_camera_at_work_is_not_asked(self):
        from acave_api import health as hmod
        self.srv.world.devices[self.CAA] = {"CONNECTION": P("Switch", {"CONNECT": True, "DISCONNECT": False},
                                                            rule="OneOfMany"),
                                            "CCD_VIDEO_STREAM": P("Switch", {"STREAM_ON": True, "STREAM_OFF": False})}
        for n in ("CONNECTION", "CCD_VIDEO_STREAM"):
            self.srv._broadcast(_vec("def", self.CAA, n, self.srv.world.devices[self.CAA][n]))
        wait(lambda: self.f.hub.values(self.CAA, "CCD_VIDEO_STREAM").get("STREAM_ON"), what="streaming")
        self.assertTrue(self.h._at_work(self.CAA))                 # noqa: SLF001
        self.assertIsNotNone(hmod.BUSY_PROPS)

    def test_frozen_usb_link_asks_for_a_replug_and_restarts_after_it(self):
        self.define_caa()
        msg = "Unknown transfer code: #1 LIBUSB_SUCCESS / LIBUSB_TRANSFER_COMPLETED"
        self.srv._broadcast("".join(f"<message device={quoteattr(self.CAA)} message={quoteattr(msg)}/>"
                                    for _ in range(40)))
        wait(lambda: any("USB link froze" in p["text"] for p in self.h.problems), what="frozen link reported")
        self.assertTrue(self.h.link_frozen(self.CAA))
        self.assertFalse([v for d, n, v in self.srv.world.log if d == self.CAA])  # no useless reconnects
        self.plug("1-1.1", "03c3", "1f20", 10)                     # unplugged and plugged back in
        wait(lambda: "stop indi_asi_rotator" in self.lines, what="driver restart after the replug")


class HubRecoveryTests(unittest.TestCase):
    """09:35 2026-10-22: a power box rebooting put bytes on the INDI stream that the XML parser rejected;
    the hub thread died and every value in AstroCave froze while it still said "connected"."""

    def setUp(self):
        self.f = MountFixture()

    def tearDown(self):
        self.f.close()

    def raw(self, data: bytes):
        for c in list(self.f.server.clients):
            c.sendall(data)

    def port(self, value):
        p = self.f.server.world.devices[PB]["DEVICE_PORT"]
        p.values["PORT"] = value
        self.f.server._broadcast(_vec("set", PB, "DEVICE_PORT", p))

    def seen(self, value):
        return lambda: self.f.hub.values(PB, "DEVICE_PORT").get("PORT") == value

    def test_garbage_is_cleaned_and_a_broken_stream_reconnects(self):
        self.raw(b'<message device="SVBONY PowerBox" message="\x00\x13\xff junk"/>')
        self.port("/dev/a")
        wait(self.seen("/dev/a"), what="update after junk")
        self.raw(b"<setNumberVector <<>")                         # unreadable: the stream is out of step
        self.port("/dev/b")
        wait(self.seen("/dev/b"), timeout=15, what="fresh values after reconnecting")
        self.assertTrue(self.f.hub.connected)
        self.assertTrue(self.f.hub._thread.is_alive())  # noqa: SLF001


class RepeatTests(unittest.TestCase):
    def test_repeated_driver_lines_are_collapsed_in_the_log(self):
        from acave_api.hub import DeviceHub
        from acave_devices.indi import Message
        hub = DeviceHub()
        seen = []
        hub.on_message(seen.append)
        with self.assertLogs("acave_api.hub", "INFO") as cm:
            for _ in range(50):
                hub._message(Message(PB, "[ERROR] Serial write error", "t"))
            hub._message(Message(PB, "[INFO] ok", "t"))
        self.assertEqual(len(seen), 51)          # listeners still see every line
        self.assertEqual(len(cm.output), 2)      # the journal gets each distinct line once a minute
        self.assertIn("Serial write error", cm.output[0])

if __name__ == "__main__":
    unittest.main()


class PiPowerTests(unittest.TestCase):
    def test_throttled_bits(self):
        from acave_api.health import pi_power_problem
        self.assertEqual(pi_power_problem(lambda: "throttled=0x0\n"), "")
        self.assertIn("too low right now", pi_power_problem(lambda: "throttled=0x50005\n"))
        self.assertIn("dipped since it started", pi_power_problem(lambda: "throttled=0x50000\n"))
        self.assertEqual(pi_power_problem(lambda: "error\n"), "")

    def test_past_dip_clears(self):
        from acave_api.health import PiPower
        t = [0.0]
        out = ["throttled=0x50000\n"]
        check = PiPower(lambda: out[0], clock=lambda: t[0], clear_after_s=600)
        self.assertIn("dipped", check())
        t[0] = 599
        self.assertIn("dipped", check())
        t[0] = 601
        self.assertEqual(check(), "")            # fine for 10 minutes: cleared until a new dip
        out[0] = "throttled=0x50005\n"
        self.assertIn("right now", check())
        out[0] = "throttled=0x50000\n"
        t[0] = 900
        self.assertIn("dipped", check())


class QuietDuringInstallTests(unittest.TestCase):
    """An install once paged "mount disconnected" while AstroCave restarted its devices."""

    def setUp(self):
        self.f = MountFixture(extra=FAST)
        self.addCleanup(self.f.close)
        self.h = HealthService(self.f.hub, self.f.cfg)
        self.sent = []
        self.h.on_alarm = self.sent.append

    def test_device_alarms_are_logged_not_sent_while_installing(self):
        self.h.quiet = lambda: "an install is running"
        self.assertFalse(self.h._alarm("mount disconnected: reconnecting (attempt 1)", "warn", what="mount"))
        self.assertEqual(self.sent, [])
        self.h.quiet = lambda: ""
        self.assertTrue(self.h._alarm("mount disconnected: reconnecting (attempt 2)", "warn", what="mount"))
        self.assertEqual(len(self.sent), 1)

    def test_quiet_for_a_while_after_start(self):
        t = [0.0]
        h = HealthService(self.f.hub, self.f.cfg, clock=lambda: t[0])
        h.hcfg.startup_grace_s = 90.0
        self.addCleanup(setattr, h.hcfg, "startup_grace_s", 0)
        h.on_alarm = self.sent.append
        t[0] = 108.0    # a mount came back 108 s after the restart
        self.assertFalse(h._alarm("mount disconnected", "warn", what="mount"))
        t[0] = 280.0
        self.assertTrue(h._alarm("mount disconnected", "warn", what="mount"))

    def test_other_alarms_are_never_quiet(self):
        self.h.quiet = lambda: "an install is running"
        self.assertTrue(self.h._alarm("the Pi's supply dipped"))          # no device role
        self.assertTrue(self.h._alarm("plan problem", "bad", what="nightwatch"))
        self.assertEqual(len(self.sent), 2)


class OneDriverCopyTests(unittest.TestCase):
    """A driver restart must leave exactly one copy of the driver running."""

    def _svc(self, counts):
        from types import SimpleNamespace
        from unittest import mock
        import acave_api.health as hmod
        h = object.__new__(HealthService)
        h.cfg = SimpleNamespace(devices=SimpleNamespace(indi=SimpleNamespace(control_fifo="/tmp/none")))
        h.sleep = lambda s: None
        h.said = []
        h._alarm = lambda text, level="error", **k: h.said.append(text)
        seq = iter(counts)
        h.driver_copies = lambda d: next(seq)
        self.lines = []
        p = mock.patch.object(hmod, "_fifo_write", lambda path, line, patience_s=3.0: self.lines.append(line.strip()))
        p.start(); self.addCleanup(p.stop)
        return h

    def test_stopped_until_none_then_one_started(self):
        h = self._svc([1, 0, 1])          # one copy left after the first stop, none after the second; one after start
        h._restart_driver("indi_asi_ccd", "main_camera")
        self.assertEqual(self.lines, ["stop indi_asi_ccd", "stop indi_asi_ccd", "start indi_asi_ccd"])
        self.assertFalse([t for t in h.said if "copies" in t])

    def test_two_copies_after_start_are_put_right(self):
        h = self._svc([0, 2, 1])          # the start left two: all stopped, one started, said
        h._restart_driver("indi_asi_ccd", "main_camera")
        self.assertEqual(self.lines, ["stop indi_asi_ccd", "start indi_asi_ccd", "stop indi_asi_ccd",
                                      "stop indi_asi_ccd", "start indi_asi_ccd"])
        self.assertTrue(any("2 copies" in t and "now 1" in t for t in h.said), h.said)


class MissingDeviceRestartTests(unittest.TestCase):
    """A device seen before and now gone from INDI gets its driver restarted, up to
    MISSING_RESTARTS times per outage (a mount once stayed gone 11 h with nothing tried)."""

    def test_restarts_then_stops(self):
        from types import SimpleNamespace as NS
        import acave_api.health as hmod
        h = object.__new__(HealthService)
        h.hcfg = NS(settle_s=1.0, reconnect_devices=True, startup_grace_s=0, retry_s=1.0, retry_max_s=1.0)
        h.hub = NS(devices=lambda: [])            # the mount is gone from INDI
        h.devices, h._driver_restarted, h.started = {}, {}, 0.0
        h.link_frozen = lambda name: False
        h._alarm = lambda *a, **k: True
        h._shared_at_work = lambda driver, name: ""
        restarted = []
        h._restart_driver = lambda driver, role, why="": restarted.append(why)
        real_thread = hmod.threading.Thread
        class Now:
            def __init__(self, target, args, **k): self.t, self.a = target, args
            def start(self): self.t(*self.a)
        hmod.threading.Thread = Now
        try:
            d = NS(role="mount", prefixes=["ZWO AM5"], driver="indi_lx200am5", optional=False)
            h.devices["mount"] = hmod.Tracker(seen_ok=True)
            t = 100.0
            for _ in range(12):                       # 12 passes, 70 s apart: three restarts, then no more
                h._check_device(d, t, [])
                t += 70.0
        finally:
            hmod.threading.Thread = real_thread
        self.assertEqual(len(restarted), hmod.MISSING_RESTARTS)
        self.assertIn("gone from INDI (try 1 of 3)", restarted[0])

    def test_never_seen_is_not_restarted(self):
        from types import SimpleNamespace as NS
        import acave_api.health as hmod
        h = object.__new__(HealthService)
        h.hcfg = NS(settle_s=1.0, reconnect_devices=True, startup_grace_s=0, retry_s=1.0, retry_max_s=1.0)
        h.hub = NS(devices=lambda: [])
        h.devices, h._driver_restarted, h.started = {}, {}, 0.0
        h.link_frozen = lambda name: False
        h._alarm = lambda *a, **k: True
        h._shared_at_work = lambda driver, name: ""
        restarted = []
        h._restart_driver = lambda *a, **k: restarted.append(a)
        d = NS(role="rotator", prefixes=["X"], driver="indi_x", optional=False)
        for t in (100.0, 200.0, 300.0):
            h._check_device(d, t, [])
        self.assertEqual(restarted, [])
