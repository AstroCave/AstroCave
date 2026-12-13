"""Calibration -> Flats: a FlatMaster panel procedure as an app job, on fakes.

The procedure is in the app so any owner can use it. It never sends the mount home or parks it: the owner does that,
and the panel just sits on the scope.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.flats import FlatsJob
from acave_api.lightpanel import LightPanel, match
from acave_devices.errors import ConfigError, DeviceError

# pier1: the panel's light (ADU above the pedestal per second) by filter and panel %, from the test frames:
# UV/IR 30 %/1 s -> 48659; LPro 30 %/1 s -> 18088; AntT 30 % -> 1611, 60 % -> 2826, 100 % -> 5074 (pedestal ~500)
RIG = {"UV/IR": {30: 48159.0}, "LPro": {30: 17588.0}, "AntT": {30: 1111.0, 60: 2326.0, 100: 4574.0}}
NAMES = ["LPro", "AntT", "UV/IR", "Dark", "Raw"]


class FakePanel:
    def __init__(self, log):
        self.log, self.level, self.lit = log, None, False

    def on(self, level):
        self.level, self.lit = level, True
        self.log.append(("panel_on", level))

    def off(self):
        self.lit = False
        self.log.append(("panel_off",))

    def close(self):
        self.lit = False
        self.log.append(("panel_close",))


class FakeRig:
    """Camera, wheel, focuser, panel and calibration library; no mount on purpose (the job must not need one)."""

    def __init__(self, light=RIG, width=6240, lights=True):
        self.calls: list[tuple] = []
        self.light, self.width = light, width
        self.names = list(NAMES)
        self.slot = 3
        self.temps = [10.8, 2.0, -12.0, -19.4]
        self.temp = 10.8
        self.cooler_on, self.cooler_target = False, None
        self.panel_obj = FakePanel(self.calls)
        self.during_expose = None     # called on every exposure (the tests check the mount lock there)
        self.saved_stats = None       # override the stats of saved flats (saturated / dark refusals)
        self.fix_frame = True         # set_frame puts the width right
        self.sky = 1.0                # sky mode: the light's scale, dimming each frame
        self.dim_per_frame = 1.0
        self.lights_info = {"width": 6240, "height": 4176, "gain": 100, "offset": 50, "binning": 1, "temp_c": -20.0} \
            if lights else None
        self.n = 0
        self.ang = 10.0

    # camera
    def camera(self):
        if self.cooler_on and self.temps:
            self.temp = self.temps.pop(0)
        return {"temperature_c": self.temp, "cooler_on": self.cooler_on, "cooler_target_c": self.cooler_target,
                "gain": 0, "offset": 10, "binning": 1}

    def set_cooler(self, target_c):
        self.calls.append(("cooler", target_c))
        self.cooler_on, self.cooler_target = True, target_c

    def lights(self):
        return self.lights_info

    def star_focus(self):
        return 35208

    def focus_to(self, position):
        self.calls.append(("focus", position))

    def wheel(self):
        return {"names": self.names, "slot": self.slot}

    def set_filter(self, slot):
        self.calls.append(("filter", slot))
        self.slot = slot

    def dark_slot(self):
        return 4

    def expose(self, seconds, kind, count, save, settings, progress):
        self.calls.append(("expose", kind, seconds, count, save, dict(settings)))
        if self.during_expose:
            self.during_expose()
        filt = self.names[self.slot - 1]
        if kind == "dark" or filt == "Dark" or not self.panel_obj.lit and self.sky == 1.0 and self._panel_mode:
            med = 500.0
        else:
            table = self.light.get(filt, {})
            per_s = table.get(self.panel_obj.level) if self.panel_obj.level in table else next(iter(table.values()))
            med = min(65535.0, 500.0 + per_s * seconds * self.sky)
            self.sky *= self.dim_per_frame
        st = {"median": round(med, 1), "width": self.width, "height": 4176,
              "saturated_pct": 50.0 if med >= 65535 else 0.0}
        if save and kind == "flat" and self.saved_stats:
            st.update(self.saved_stats)
        for i in range(1, count + 1):
            progress(i)
        self.n += 1
        return {"stats": st, "path": f"Autorun/{kind.capitalize()}/frame_{self.n}.fit" if save else ""}

    _panel_mode = True

    def abort(self):
        self.calls.append(("abort",))

    def set_frame(self, width, height):
        self.calls.append(("set_frame", width, height))
        if self.fix_frame:
            self.width = width

    def build_master(self, kind, path):
        self.calls.append(("master", kind, path))
        return {"state": "done", "master": f"Master{kind}_{path.rsplit('/', 1)[-1]}"}

    def discard(self, path):
        self.calls.append(("discard", path))

    def angle(self):
        return self.ang

    def panel(self):
        self.calls.append(("panel_open",))
        return self.panel_obj


def job_with(rig, tmp):
    return FlatsJob(Path(tmp), rig, sleep=lambda s: None, clock=_Clock())


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


class FlatsBase(unittest.TestCase):
    def setUp(self):
        self.tmpd = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpd.cleanup)
        self.tmp = self.tmpd.name
        self.rig = FakeRig()
        self.job = job_with(self.rig, self.tmp)

    def shots_on(self, filt_slot):
        """Test exposures (save False) taken while the wheel was on ``filt_slot``."""
        out, slot = [], None
        for c in self.rig.calls:
            if c[0] == "filter":
                slot = c[1]
            if c[0] == "expose" and not c[4] and slot == filt_slot:
                out.append(c)
        return out


class ExposureSolving(FlatsBase):
    def test_reproduces_ac1a_24_nov(self):
        """UV/IR 30 % -> 0.623 s; LPro 30 % -> 1.706 s; AntT 30 -> 60 -> 100 % then 6.559 s."""
        st = self.job.start({"source": "panel", "count": 25}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])
        got = {r["filter"]: (r["level"], r["seconds"]) for r in st["results"]}
        self.assertEqual(got, {"UV/IR": (30, 0.623), "LPro": (30, 1.706), "AntT": (100, 6.559)})
        levels = [c[1] for c in self.rig.calls if c[0] == "panel_on"]
        # AntT (slot 2): the panel doubled twice (30, 60, 100), then the exposure was solved at 100 %
        antt = self.shots_on(2)
        self.assertEqual([round(c[2], 3) for c in antt], [1.0, 1.0, 1.0, 6.559])
        self.assertIn(60, levels)
        # the lights' gain, offset and binning, not the camera's current ones
        self.assertTrue(all(c[5] == {"gain": 100, "offset": 50, "binning": 1}
                            for c in self.rig.calls if c[0] == "expose"))
        # 25 flats + 25 dark flats per filter, saved; dark flats at the flats' exposure
        saved = [(c[1], c[2], c[3]) for c in self.rig.calls if c[0] == "expose" and c[4]]
        self.assertEqual(saved, [("flat", 1.706, 25), ("dark", 1.706, 25), ("flat", 6.559, 25), ("dark", 6.559, 25),
                                 ("flat", 0.623, 25), ("dark", 0.623, 25)])

    def test_default_filters_skip_dark_and_raw(self):
        st = self.job.start({"source": "panel", "count": 5}, wait=True)["run"]
        self.assertEqual([r["filter"] for r in st["results"]], ["LPro", "AntT", "UV/IR"])

    def test_dark_flats_through_the_dark_slot_with_the_panel_off(self):
        self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)
        calls = self.rig.calls
        i_dark = next(i for i, c in enumerate(calls) if c[0] == "expose" and c[1] == "dark")
        before = calls[:i_dark]
        self.assertEqual(before[-1], ("filter", 4))        # the Dark slot
        self.assertIn(("panel_off",), before)

    def test_remembered_next_time_one_check_shot(self):
        self.job.start({"source": "panel", "count": 5}, wait=True)
        self.rig.calls.clear()
        job2 = job_with(self.rig, self.tmp)   # a later day (read back from disk)
        st = job2.start({"source": "panel", "count": 5}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])
        tests = [c for c in self.rig.calls if c[0] == "expose" and not c[4]]
        self.assertEqual(len(tests), 3)               # one check shot per filter
        self.assertIn((("panel_on", 100)), self.rig.calls)   # AntT straight at 100 %

    def test_cooler_to_the_lights_set_point_and_waits(self):
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertIn(("cooler", -20.0), self.rig.calls)
        self.assertLessEqual(self.rig.temp, -19.0)
        self.assertTrue(any("cooling" in e["text"] for e in st["log"]))
        # never off: the only cooler command is "on to the set point"
        self.assertEqual([c for c in self.rig.calls if c[0] == "cooler"], [("cooler", -20.0)])

    def test_focus_to_the_last_star_autofocus(self):
        self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)
        self.assertIn(("focus", 35208), self.rig.calls)

    def test_bad_options_refused(self):
        for body in ({"source": "laser"}, {"count": 1}, {"target_adu": 70000}, {"bogus": 1}):
            with self.assertRaises(ConfigError, msg=body):
                self.job.start(body)
        st = self.job.start({"filters": ["Ha"]}, wait=True)["run"]   # checked in the job: reported as failed
        self.assertEqual(st["state"], "failed")
        self.assertIn("no filter named Ha", st["error"])

    def test_camera_angle_change_is_warned(self):
        self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)
        self.rig.ang = 40.0
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertTrue(any("camera angle" in w for w in st["warnings"]), st["warnings"])


class SkyAndManual(FlatsBase):
    def test_sky_flats_resolve_the_exposure_after_every_frame(self):
        self.rig._panel_mode = False
        self.rig.dim_per_frame = 0.9    # twilight: 10 % less light each frame
        st = self.job.start({"source": "sky", "count": 6, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])
        flats = [c[2] for c in self.rig.calls if c[0] == "expose" and c[1] == "flat" and c[4]]
        self.assertGreaterEqual(len(flats), 6)
        self.assertEqual(flats, sorted(flats))          # longer as the sky dims
        self.assertGreater(flats[-1], flats[0])
        self.assertFalse([c for c in self.rig.calls if c[0] == "expose" and c[1] == "dark"])   # no dark flats
        self.assertNotIn(("panel_open",), self.rig.calls)

    def test_manual_light_solves_the_exposure_only(self):
        self.rig._panel_mode = False
        self.rig.panel_obj.level = 30          # the owner's own light, set by hand
        st = self.job.start({"source": "manual", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])
        self.assertEqual(st["results"][0]["seconds"], 1.706)
        self.assertNotIn(("panel_open",), self.rig.calls)
        self.assertTrue(st["panel_can_come_off"])


class Refusals(FlatsBase):
    def test_saturated_flats_refused(self):
        self.rig.saved_stats = {"saturated_pct": 40.0, "median": 65535}
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "failed")
        self.assertIn("saturated", st["error"])
        self.assertFalse([c for c in self.rig.calls if c[0] == "master"])

    def test_dark_flats_refused_panel_off_or_cap_on(self):
        self.rig.saved_stats = {"median": 900.0}
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "failed")
        self.assertIn("panel off or cap on", st["error"])

    def test_no_light_at_all_in_the_test_frame(self):
        self.rig.light = {"LPro": {30: 20.0}}
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "failed")
        self.assertIn("no light reaches the camera", st["error"])

    def test_whole_sensor_flat_for_slightly_narrower_lights(self):
        """Every still is the whole sensor (6248); older lights are 6240: such a flat calibrates them
        (its top-left part), so it is taken as it is: no frame change, no warning."""
        self.rig.width = 6248
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])
        self.assertNotIn(("set_frame", 6240, 4176), self.rig.calls)

    def test_frame_width_set_back_to_the_lights(self):
        """A frame that cannot calibrate the lights (here narrower) is set back once."""
        self.rig.width = 6232
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])
        self.assertIn(("set_frame", 6240, 4176), self.rig.calls)
        self.assertTrue(any("6232x4176" in w for w in st["warnings"]))

    def test_frame_width_mismatch_refused_when_it_stays(self):
        self.rig.width, self.rig.fix_frame = 6232, False
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "failed")
        self.assertIn("6232x4176 but the lights are 6240x4176", st["error"])
        self.assertFalse([c for c in self.rig.calls if c[0] == "expose" and c[4]])   # nothing saved
        self.assertIn(("panel_close",), self.rig.calls)   # light off, driver unloaded

    def test_no_lights_known_every_frame_matches_the_first(self):
        self.rig.lights_info = None
        st = self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])


class PanelAndMasters(FlatsBase):
    def test_panel_can_come_off_before_the_masters(self):
        st = self.job.start({"source": "panel", "count": 5}, wait=True)["run"]
        texts = [e["text"] for e in st["log"]]
        off = next(i for i, t in enumerate(texts) if t.startswith("PANEL CAN COME OFF NOW"))
        first_master = next(i for i, t in enumerate(texts) if t.startswith("building masters"))
        self.assertLess(off, first_master)
        self.assertTrue(st["panel_can_come_off"])
        calls = self.rig.calls
        i_close = calls.index(("panel_close",))
        i_master = next(i for i, c in enumerate(calls) if c[0] == "master")
        self.assertLess(i_close, i_master)
        # the panel is no longer needed once the last flat is in (the dark flats go through the Dark slot)
        i_last_flat = max(i for i, c in enumerate(calls) if c[0] == "expose" and c[1] == "flat")
        i_last_dark = max(i for i, c in enumerate(calls) if c[0] == "expose" and c[1] == "dark")
        self.assertLess(i_last_flat, i_close)
        self.assertLess(i_close, i_last_dark)

    def test_dark_flat_masters_then_flat_masters(self):
        st = self.job.start({"source": "panel", "count": 5}, wait=True)["run"]
        kinds = [c[1] for c in self.rig.calls if c[0] == "master"]
        self.assertEqual(kinds, ["dark", "dark", "dark", "flat", "flat", "flat"])
        self.assertEqual(len(st["masters"]), 6)

    def test_stop_turns_the_panel_off(self):
        def stop_now():
            if sum(1 for c in self.rig.calls if c[0] == "expose") == 2:
                self.job.stop()
        self.rig.during_expose = stop_now
        st = self.job.start({"source": "panel", "count": 5}, wait=True)["run"]
        self.assertEqual(st["state"], "stopped")
        self.assertIn(("panel_close",), self.rig.calls)
        self.assertIn(("abort",), self.rig.calls)


class MountLocked(FlatsBase):
    """The app never moves the mount while flats run, and never Homes or Parks it after them."""

    def test_the_job_has_no_mount_and_blocks_while_running(self):
        seen = []
        self.rig.during_expose = lambda: seen.append((self.job.mount_block(), self.job.holds_cooler()))
        self.assertEqual(self.job.mount_block(), "")
        st = self.job.start({"source": "panel", "count": 5}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])
        self.assertTrue(seen and all(why and "Home and Park it by hand" in why and cool for why, cool in seen))
        self.assertEqual(self.job.mount_block(), "")   # free again once done
        allowed = {"cooler", "focus", "filter", "expose", "panel_on", "panel_off", "panel_close", "panel_open",
                   "master", "set_frame", "discard", "abort"}
        self.assertEqual({c[0] for c in self.rig.calls} - allowed, set())   # nothing else was asked of the rig
        self.assertFalse(hasattr(FakeRig, "park") or hasattr(FakeRig, "home"))

    def test_real_mount_refuses_every_motion_and_is_not_homed_or_parked(self):
        from helpers import MountFixture
        f = MountFixture()
        self.addCleanup(f.close)
        f.mount.unpark()                     # unparked by hand (no motion) before the flats
        f.mount.motion_locks.append(self.job.mount_block)
        refused = {}

        def try_all():
            if refused:
                return
            for what, call in (("Go To", lambda: f.mount.goto(5.0, 20.0, confirm=True)),
                               ("Home", lambda: f.mount.home(confirm=True)),
                               ("Park", lambda: f.mount.park(roof_open=True)),
                               ("nudge", lambda: f.mount.nudge("north", 1.0)),
                               ("unpark", lambda: f.mount.unpark()),
                               ("tracking", lambda: f.mount.set_tracking(True))):
                try:
                    call()
                    refused[what] = ""
                except DeviceError as exc:
                    refused[what] = str(exc)
            refused["status"] = f.mount.status()["motion_locked"]
            f.mount.set_tracking(False)       # stopping is never refused
        self.rig.during_expose = try_all
        n_before = len(f.server.world.log)
        st = self.job.start({"source": "panel", "count": 5}, wait=True)["run"]
        self.assertEqual(st["state"], "done", st["error"])
        for what in ("Go To", "Home", "Park", "nudge", "unpark", "tracking"):
            self.assertIn("flats are being taken", refused[what], what)
        self.assertIn("flats are being taken", refused["status"])
        moved = [n for d, n, v in f.server.world.log[n_before:] if d == "ZWO AM5" and n in
                 ("EQUATORIAL_EOD_COORD", "TELESCOPE_PARK", "TELESCOPE_MOTION_NS", "TELESCOPE_MOTION_WE",
                  "TELESCOPE_HOME", "HOME")]
        self.assertEqual(moved, [])          # nothing moved, nothing homed or parked, during or after
        self.assertEqual(f.mount.locked_by(), "")


class CoolerHeld(FlatsBase):
    def test_park_care_keeps_the_cooler_on_while_flats_run(self):
        """The rule: the cooler is never turned off while calibration runs, parked included."""
        from acave_api.parkcare import ParkCare

        class Cam:
            cooler = True

            def status(self):
                return {"device": "cam", "cooler_on": self.cooler, "capture": {"id": "", "state": "idle"}}

            def set_cooler(self, on, target_c=None):
                self.cooler = on
        cam, now = Cam(), [0.0]
        pc = ParkCare(Path(self.tmp), lambda: True, [cam], clock=lambda: now[0], plan_running=self.job.holds_cooler)

        def an_hour_parked():
            for _ in range(7):
                now[0] += 600
                pc.step()
        self.rig.during_expose = an_hour_parked
        self.job.start({"source": "panel", "count": 5, "filters": ["LPro"]}, wait=True)
        self.assertTrue(cam.cooler)


class FlatsApi(unittest.TestCase):
    """The endpoints on the real app (fake indiserver): status, flat position, the guarded Go To, the mount lock."""

    def setUp(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi/httpx not installed")
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.addCleanup(self.f.close)
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def test_status_position_and_guarded_goto(self):
        j = self.client.get("/api/flats").json()
        self.assertEqual(j["run"]["state"], "idle")
        self.assertEqual(j["mount_locked"], "")
        self.assertIn("found", j["panel"])
        self.assertEqual(len(self.f.mount.motion_locks), 1)   # the flats job's lock is on the mount
        r = self.client.post("/api/flats/position/goto", json={"confirm": True})
        self.assertEqual(r.status_code, 409)
        self.assertIn("no flat position stored", r.json()["detail"])
        saved = self.client.post("/api/flats/position").json()
        self.assertIsInstance(saved["ha_hours"], float)
        self.assertEqual(self.client.get("/api/flats").json()["flat_position"]["dec_deg"], saved["dec_deg"])
        r = self.client.post("/api/flats/position/goto", json={})
        self.assertEqual(r.status_code, 409)
        self.assertIn("needs confirming", r.json()["detail"])
        self.assertEqual(self.client.post("/api/flats/start", json={"source": "laser"}).status_code, 400)


# ------------------------------------------------------------------ light panel (INDI LightBox)
class Prop:
    def __init__(self, values, state="Idle", perm="rw"):
        self.values, self.state, self.perm = dict(values), state, perm


class FakeHub:
    """AstroCave's indiserver as the panel code sees it; ``start <driver>`` on the FIFO adds the panel device."""
    DEV = "Pegasus FlatMaster WiFi"

    def __init__(self):
        self.props: dict = {("ZWO AM5", "DEVICE_PORT"): Prop({"PORT": "/dev/zwo-mount"}),
                            ("ZWO AM5", "CONNECTION"): Prop({"CONNECT": True, "DISCONNECT": False}, "Ok")}
        self.sets: list = []
        self.fifo: list = []

    def add_panel(self, driver):
        d = self.DEV
        self.props.update({
            (d, "DRIVER_INFO"): Prop({"DRIVER_EXEC": driver}, perm="ro"),
            (d, "CONNECTION"): Prop({"CONNECT": False, "DISCONNECT": True}),
            (d, "DEVICE_PORT"): Prop({"PORT": "/dev/ttyACM0"}),
            (d, "DEVICE_AUTO_SEARCH"): Prop({"INDI_ENABLED": True, "INDI_DISABLED": False}),
            (d, "DEVICE_BAUD_RATE"): Prop({"9600": True, "115200": False}),
        })

    def write(self, path, line):
        self.fifo.append((path, line))
        cmd, drv = line.split()
        if cmd == "start":
            self.add_panel(drv)
        else:
            for k in [k for k in self.props if k[0] == self.DEV]:
                del self.props[k]

    # hub API
    def snapshot(self):
        return dict(self.props)

    def prop(self, d, n):
        return self.props.get((d, n))

    def values(self, d, n):
        p = self.props.get((d, n))
        return dict(p.values) if p else {}

    def call(self, fn, timeout=None):
        return fn(self)

    # client API
    def get(self, d, n):
        return self.props.get((d, n))

    def set(self, d, n, values, timeout=15.0, expect=None):
        self.sets.append((n, dict(values)))
        p = self.props[(d, n)]
        if n in ("DEVICE_AUTO_SEARCH", "DEVICE_BAUD_RATE", "FLAT_LIGHT_CONTROL"):
            for k in p.values:
                p.values[k] = False
        p.values.update(values)
        p.state = "Ok"
        return p

    def send(self, d, n, values):
        self.sets.append((n, dict(values)))
        if n == "CONNECTION":
            on = bool(values.get("CONNECT"))
            self.props[(d, n)] = Prop({"CONNECT": on, "DISCONNECT": not on}, "Ok")
            if on:
                self.props[(d, "FLAT_LIGHT_CONTROL")] = Prop({"FLAT_LIGHT_ON": False, "FLAT_LIGHT_OFF": True})
                self.props[(d, "FLAT_LIGHT_INTENSITY")] = Prop({"FLAT_LIGHT_INTENSITY_VALUE": 0})


class Serial:
    def __init__(self, node, vid, mid, vendor, model):
        self.node, self.vendor_id, self.model_id, self.vendor, self.model = node, vid, mid, vendor, model


class _Indi:
    control_fifo = "/run/acave-indi/control"
    timeout = 3.0


class _Devices:
    indi = _Indi()


class _Cfg:
    devices = _Devices()


class LightPanelTests(unittest.TestCase):
    def setUp(self):
        self.tmpd = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpd.cleanup)
        self.root = Path(self.tmpd.name)
        (self.root / "by-id").mkdir()
        self.hub = FakeHub()
        self.installed = {"indi_pegasus_flatmaster_wifi"}

    def node(self, name, link=""):
        p = self.root / name
        p.write_text("")
        if link:
            os.symlink(p, self.root / "by-id" / link)
        return str(p)

    def panel(self, devices):
        return LightPanel(self.hub, _Cfg(), self.root, fifo=self.hub.write, scan=lambda: devices,
                          which=lambda d: f"/usr/bin/{d}" if d in self.installed else None,
                          by_id=self.root / "by-id", sleep=lambda s: None)

    def test_found_by_usb_id_on_any_port_and_started_through_the_fifo(self):
        """303a:9008 "PegasusAstro FlatMaster WiFi" -> indi_pegasus_flatmaster_wifi at 115200."""
        link = "usb-PegasusAstro_FlatMaster_WiFi_AA:BB-if00"
        for sock in ("ttyACM3", "ttyACM7"):          # whichever socket it is plugged into
            self.hub = FakeHub()
            gps = Serial(self.node("ttyACM0"), "1546", "01a8", "u-blox_AG", "u-blox_7")
            pan = Serial(self.node(sock, link if sock == "ttyACM3" else link.replace("AA", "CC")),
                         "303a", "9008", "PegasusAstro", "FlatMaster_WiFi")
            lp = self.panel([gps, pan])
            det = lp.detect()
            self.assertEqual([f["driver"] for f in det["found"]], ["indi_pegasus_flatmaster_wifi"])
            self.assertTrue(det["found"][0]["port"].startswith(str(self.root / "by-id")))
            name = lp.open()
            self.assertEqual(name, FakeHub.DEV)
            self.assertEqual(self.hub.fifo, [("/run/acave-indi/control", "start indi_pegasus_flatmaster_wifi\n")])
            order = [n for n, v in self.hub.sets]
            self.assertLess(order.index("DEVICE_AUTO_SEARCH"), order.index("CONNECTION"))   # auto-search off first
            self.assertIn(("DEVICE_AUTO_SEARCH", {"INDI_DISABLED": True}), self.hub.sets)
            port = dict(self.hub.sets)["DEVICE_PORT"]["PORT"]
            self.assertEqual(os.path.realpath(port), os.path.realpath(pan.node))
            self.assertIn("/by-id/", port)
            self.assertIn(("DEVICE_BAUD_RATE", {"115200": True}), self.hub.sets)
            lp.on(30)
            self.assertTrue(lp.light_on())
            self.assertEqual(lp.intensity(), 30)
            lp.close()
            self.assertFalse(lp.light_on())
            self.assertEqual(self.hub.fifo[-1], ("/run/acave-indi/control", "stop indi_pegasus_flatmaster_wifi\n"))

    def test_other_serial_devices_are_not_panels(self):
        ftdi = Serial(self.node("ttyUSB0"), "0403", "6015", "FTDI", "FT230X_Basic_UART")
        ch340 = Serial(self.node("ttyUSB1"), "1a86", "7523", "1a86", "USB_Serial")
        lp = self.panel([ftdi, ch340])
        self.assertEqual(lp.detect()["found"], [])
        with self.assertRaises(DeviceError) as cm:
            lp.open()
        self.assertIn("no flat panel found", str(cm.exception))
        self.assertEqual(self.hub.fifo, [])           # nothing started

    def test_pegasus_family_maps_to_its_driver(self):
        cases = [(Serial("/x", "303a", "9008", "PegasusAstro", "FlatMaster_WiFi"), "indi_pegasus_flatmaster_wifi"),
                 (Serial("/x", "0403", "6015", "Pegasus_Astro", "FlatMaster_Neo"), "indi_pegasus_flatmaster_neo"),
                 (Serial("/x", "0403", "6015", "Pegasus_Astro", "FlatMaster"), "indi_pegasus_flatmaster"),
                 (Serial("/x", "303a", "9008", "", ""), "indi_pegasus_flatmaster_wifi")]
        lp = self.panel([])
        for dev, drv in cases:
            self.assertEqual(match(dev, lp.rules())["driver"], drv, (dev.vendor, dev.model))

    def test_driver_not_installed(self):
        self.installed = set()
        pan = Serial(self.node("ttyACM2"), "303a", "9008", "PegasusAstro", "FlatMaster_WiFi")
        lp = self.panel([pan])
        with self.assertRaises(DeviceError) as cm:
            lp.open()
        self.assertIn("not installed", str(cm.exception))
        self.assertEqual(self.hub.fifo, [])

    def test_a_port_another_driver_holds_is_left_alone(self):
        pan = Serial(self.node("ttyACM5"), "303a", "9008", "PegasusAstro", "FlatMaster_WiFi")
        self.hub.props[("ZWO AM5", "DEVICE_PORT")] = Prop({"PORT": pan.node})
        with self.assertRaises(DeviceError):
            self.panel([pan]).open()

    def test_rig_own_panel_list(self):
        """Panels AstroCave does not know (FlipFlat, Gemini, ...) are added on the rig, by USB id and driver."""
        self.installed.add("indi_flipflat")
        lp = self.panel([Serial(self.node("ttyUSB4"), "2341", "0043", "Arduino", "Uno")])
        lp.set_panels([{"label": "FlipFlat", "usb_ids": ["2341:0043"], "model": "", "driver": "indi_flipflat"}])
        self.assertEqual(lp.detect()["found"][0]["driver"], "indi_flipflat")
        with self.assertRaises(ConfigError):
            lp.set_panels([{"usb_ids": ["zz"], "driver": "indi_x"}])
        with self.assertRaises(ConfigError):
            lp.set_panels([{"usb_ids": ["2341:0043"], "driver": "rm -rf"}])


if __name__ == "__main__":
    unittest.main()


class SlightlyLargerFlat(unittest.TestCase):
    """Stills come out at the whole sensor (6248) while older lights are 6240: a flat up to 16 px larger
    is taken, a smaller or much larger one is still refused."""

    def test_fits(self):
        from acave_api import flats
        self.assertTrue(flats._fits({"width": 6248, "height": 4176}, (6240, 4176)))
        self.assertFalse(flats._fits({"width": 6240, "height": 4176}, (6248, 4176)))
        self.assertFalse(flats._fits({"width": 3124, "height": 2088}, (6240, 4176)))
        self.assertFalse(flats._fits({"width": None, "height": 4176}, (6240, 4176)))
