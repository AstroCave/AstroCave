"""Autorun sequence: targets and rows, interleaving, dithering, stop/resume, skipping, ASIAIR-format plan import."""

from __future__ import annotations

import time
from datetime import datetime, timezone
import unittest

import _path  # noqa: F401
from acave_api import astro
from acave_api.accessories import FocuserService, WheelService
from acave_api.camera import CameraService
from acave_api.center import CenterService
from acave_api.sequence import SequenceService, import_asiair
from acave_devices.errors import ConfigError, DeviceError
from fake_rig import CAM, EFW, FakeRigServer
from helpers import MountFixture, wait


class FakeGuide:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._phase = "stopped"

    def phase(self) -> str:
        return self._phase

    def guide(self, on: bool, recalibrate: bool = False) -> None:
        self.calls.append("guide" if on else "stop")
        self._phase = "guiding" if on else "stopped"

    def dither(self, px: float, ra_only: bool = False) -> None:
        self.calls.append("dither")

    def loop(self, on: bool) -> None:
        self.calls.append("loop" if on else "loop off")
        self._phase = "looping" if on else "stopped"

    def guide_and_settle(self, timeout_s, cancelled, progress=None, recalibrate=False) -> str:
        self.guide(True, recalibrate=recalibrate)
        return self.wait_settled(timeout_s, cancelled, progress)

    def wait_settled(self, timeout_s, cancelled, progress=None) -> str:
        return ""


def row(filt, count, exp=0.05, **kw):
    return {"filter": filt, "count": count, "exposure_s": exp, **kw}


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"dec": 30.0}, server_cls=FakeRigServer)
        self.f.cfg.data_dir, self.f.cfg.camera.min_free_mb = self.f.tmp / "data", 0
        self.srv = self.f.server
        self.cam = CameraService(self.f.hub, self.f.cfg)
        self.wheel = WheelService(self.f.hub, self.f.cfg)
        self.centerer = CenterService(self.f.cfg, self.f.mount, self.cam, solver=self.solver)
        self.centerer.update_settings({"exposure_s": 0.05})
        self.guide = FakeGuide()
        self.seq = SequenceService(self.f.cfg, self.f.mount, self.cam, self.wheel, self.centerer, self.guide,
                                   FocuserService(self.f.hub, self.f.cfg))
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="camera")
        self.f.mount.unpark()

    def tearDown(self):
        self.seq.stop()
        self.f.close()

    def solver(self, path, ra_deg, dec_deg, radius):
        eod = self.srv.mount("EQUATORIAL_EOD_COORD").values
        ra, dec = astro.precess_to_j2000(eod["RA"], eod["DEC"], astro.now())
        return {"ra_deg": ra * 15, "dec_deg": dec}

    def coords(self, ha):
        ra = astro.ra_from_ha(astro.now(), 290.0, ha)
        return astro.precess_to_j2000(ra, 30.0, astro.now())

    def slots(self):
        return [int(v["FILTER_SLOT_VALUE"]) for d, n, v in self.srv.world.log if d == EFW and n == "FILTER_SLOT"]

    def gotos(self):
        return len(self.f.sent("EQUATORIAL_EOD_COORD"))

    def test_plan_end_leaves_a_held_cooler_on(self):
        """A cooler turned on in a session goes off only when a person turns it off."""
        from types import SimpleNamespace
        calls = []
        self.seq.camera = SimpleNamespace(set_cooler=lambda on, *a: calls.append(on))
        self.seq.plan = SimpleNamespace(options=SimpleNamespace(end_action="none", cooler_off_at_end=True))
        self.seq._guiding = False
        self.seq.cooler_held = lambda: True
        self.seq._end()
        self.assertEqual(calls, [])
        self.seq.cooler_held = lambda: False
        self.seq._end()
        self.assertEqual(calls, [False])

    def test_two_targets_with_filters_guiding_and_dither(self):
        a, b = self.coords(0.5), self.coords(1.0)
        self.seq.set_plan({"name": "night", "options": {"dither_every": 2},
                           "targets": [{"name": "A", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(2, 3), row(3, 2)]},
                                       {"name": "B", "ra_hours": b[0], "dec_deg": b[1], "center": False,
                                        "rows": [row(4, 2)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        p = self.seq.status()
        self.assertEqual(p["frames_left"], 0)
        self.assertEqual([r["done"] for t in p["plan"]["targets"] for r in t["rows"]], [3, 2, 2])
        self.assertEqual(self.slots(), [2, 3, 4])
        self.assertGreaterEqual(self.gotos(), 2)          # A (centred: may go twice) and B
        self.assertEqual(self.guide.calls.count("guide"), 2)   # guiding restarted after each Go To
        self.assertEqual(self.guide.calls.count("dither"), 2)  # A: before its frames 3 and 5 (every 2)
        lights = list((self.f.tmp / "data").rglob("Light_A_*.fit")) + list((self.f.tmp / "data").rglob("Light_B_*.fit"))
        self.assertEqual(len(lights), 7)

    def sky_plan(self, **opts):
        a, b, c = self.coords(0.5), self.coords(1.0), self.coords(1.5)
        self.seq.set_plan({"name": "night", "options": {"guide": False, **opts}, "targets": [
            {"name": n, "ra_hours": x[0], "dec_deg": x[1], "center": False, "rows": [row(2, 1)]}
            for n, x in (("A", a), ("B", b), ("C", c))]})

    def test_sky_readings_at_every_target_change(self):
        """Sky readings between targets: no stop and restart; near the zenith
        between targets, then on to the next one. The night's first target gets none."""
        alts = []
        def measure():
            alts.append(self.f.mount._position(self.f.mount.device())["alt_deg"])
            return {"sqm": 21.2, "error": 0.05, "bortle": 4, "stars": 120, "transparency": {"state": "clear"}}
        self.seq.sky_measure = measure
        self.sky_plan(sky_at_changes=True)
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(len(alts), 2)                       # before B and before C
        self.assertTrue(all(a > 80 for a in alts), alts)     # near the zenith
        p = self.seq.status()
        self.assertEqual(p["frames_left"], 0)
        self.assertEqual([x["sqm"] for x in p["sky_readings"]], [21.2, 21.2])
        self.assertTrue(any("sky reading: SQM 21.20" in x["text"] for x in p["log"]))

    def test_sky_readings_every_n_minutes_and_off(self):
        calls = []
        self.seq.sky_measure = lambda: calls.append(1) or {"sqm": 21.0, "error": 0.1, "bortle": 4, "stars": 50}
        self.sky_plan(sky_every_min=30)   # not due yet within a short test run
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(calls, [])
        from datetime import timedelta as _td
        self.seq._sky_last = None
        self.assertEqual(self.seq._sky_due(), "every 30 min")
        self.seq._sky_last = datetime.now(timezone.utc) - _td(minutes=31)
        self.assertTrue(self.seq._sky_due())
        self.seq._sky_last = datetime.now(timezone.utc) - _td(minutes=5)
        self.assertEqual(self.seq._sky_due(), "")

    def test_a_failed_sky_reading_never_stops_the_plan(self):
        def measure():
            raise RuntimeError("ASTAP did not finish within 120s")
        self.seq.sky_measure = measure
        self.sky_plan(sky_at_changes=True)
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(self.seq.status()["frames_left"], 0)
        self.assertEqual(len(self.seq.sky_readings), 2)
        self.assertTrue(all(x["sqm"] is None and "ASTAP" in x["problem"] for x in self.seq.sky_readings))

    def test_sky_options_are_checked(self):
        from acave_devices.errors import ConfigError
        with self.assertRaises(ConfigError):
            self.sky_plan(sky_every_min=-5)

    def test_the_plan_focuses_before_its_first_plate_solve(self):
        """Focus comes before the plate solve (a Moon focus can leave the stars bloated so
        every solve fails). Go To, autofocus on the target's stars, then the solve; later targets refocus first
        only when the focus no longer holds."""
        order = []
        real_solver = self.centerer.solver
        self.centerer.solver = lambda *a: (order.append("solve"), real_solver(*a))[1]
        due = {"why": ""}
        self.seq.focus_first = lambda name: (order.append(f"focus {name}"), "")[1]
        self.seq.refocus_due = lambda: due["why"]
        a, b, c = self.coords(0.5), self.coords(1.0), self.coords(1.2)
        self.seq.set_plan({"name": "night", "targets": [
            {"name": "A", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]},
            {"name": "B", "ra_hours": b[0], "dec_deg": b[1], "rows": [row(None, 1, 0.05)]},
            {"name": "C", "ra_hours": c[0], "dec_deg": c[1], "rows": [row(None, 1, 0.05)]}]})
        def at_b(name):   # the temperature drops before C: refocus first there
            order.append(f"focus {name}")
            return ""
        self.seq.focus_first = at_b
        self.seq.on_centred = lambda name, solved: (due.update(why="temperature 2.1 C colder") if name == "B" else None) or ""
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(order[0], "focus A")                    # focus first ...
        self.assertEqual(order[1], "solve")                      # ... then the plate solve
        self.assertNotIn("focus B", order)                       # still in focus: B is not refocused
        self.assertIn("focus C", order)                          # the temperature moved: refocus before C's solve
        self.assertLess(order.index("focus C"), len(order) - order[::-1].index("solve"))

    def test_no_first_focus_when_the_last_one_still_holds(self):
        """Focus first whenever the focus needs it."""
        tries = []
        self.seq.focus_first = lambda name: (tries.append(name), "")[1]
        self.seq.focus_holds = lambda: "focused 12 min ago at 35049, nothing moved since"
        a = self.coords(0.5)
        self.seq.set_plan({"targets": [{"name": "A", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(tries, [])
        self.assertTrue(any("no autofocus needed" in l["text"] for l in self.seq.log))

    def test_a_failed_first_focus_is_tried_again_at_the_next_target(self):
        tries = []
        self.seq.focus_first = lambda name: (tries.append(name), "no stars (cloud)" if name == "A" else "")[1]
        a, b = self.coords(0.5), self.coords(1.0)
        self.seq.set_plan({"targets": [{"name": "A", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]},
                                       {"name": "B", "ra_hours": b[0], "dec_deg": b[1], "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(tries, ["A", "B"])
        self.assertTrue(any("autofocus did not finish" in l["text"] for l in self.seq.log))

    def test_a_dead_camera_stops_the_plan_instead_of_skipping_every_target(self):
        """A camera that has lost power: every target used to be skipped with "reported an exposure error"."""
        from acave_api import sequence as seqmod
        tried = []

        def dead(ti, t):
            tried.append(t.name)
            raise seqmod._Skip("Go To failed: ZWO CCD ASI2600MC Pro reported an exposure error")
        self.seq._target = dead
        a = self.coords(0.5)
        self.seq.set_plan({"targets": [{"name": n, "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}
                                       for n in ("A", "B", "C", "D")]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "failed")
        self.assertEqual(tried, ["A", "B"])                              # C and D were never thrown away
        self.assertIn("main camera failed on 2 targets in a row (A, B)", self.seq.error)
        self.assertIn("power", self.seq.error)

    def test_target_problems_that_are_not_the_camera_still_just_skip(self):
        from acave_api import sequence as seqmod
        tried = []

        def low(ti, t):
            tried.append(t.name)
            raise seqmod._Skip("not now: below the horizon mask") if t.name != "B" else \
                seqmod._Skip("Go To failed: ZWO CCD ASI2600MC Pro reported an exposure error")
        self.seq._target = low
        a = self.coords(0.5)
        self.seq.set_plan({"targets": [{"name": n, "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}
                                       for n in ("A", "B", "C", "D")]})
        self.seq.start(wait=True)
        self.assertNotEqual(self.seq.state, "failed", self.seq.error)    # one camera skip between others: no stop
        self.assertEqual(tried[:4], ["A", "B", "C", "D"])
        self.assertTrue(seqmod.camera_failure("no image from ZWO CCD ASI2600MC Pro within 63 s"))
        self.assertFalse(seqmod.camera_failure("its end time has passed"))

    def test_a_target_whose_solve_never_works_is_imaged_where_the_go_to_put_it(self):
        """Mosaic panels are not skipped when no centring try solves; the mount is already on them."""
        from acave_devices.errors import DeviceError
        def never(*a):
            raise DeviceError("plate solve failed: no solution found")
        self.centerer.solver = never
        a = self.coords(0.5)
        self.seq.set_plan({"targets": [{"name": "R4C2", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(self.seq.status()["frames_left"], 0)          # imaged, not skipped
        self.assertTrue(any("imaging where the Go To put it" in l["text"] for l in self.seq.log))

    def test_a_parked_mount_is_unparked_before_the_first_target(self):
        """A plan started while parked used to fail at its first Go To; now it unparks (no motion) first."""
        real_status, calls = self.f.mount.status, []
        state = {"parked": True}
        def status():
            s = real_status()
            s["park"] = {**s.get("park", {}), "parked": state["parked"]}
            return s
        def unpark():
            calls.append("unpark")
            state["parked"] = False
        self.f.mount.status, self.f.mount.unpark = status, unpark
        a = self.coords(0.5)
        self.seq.set_plan({"targets": [{"name": "T", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(calls, ["unpark"])
        self.assertTrue(any("unparked it (no motion)" in l["text"] for l in self.seq.log))

    def test_a_lost_connection_goes_back_to_the_exact_position_and_carries_on(self):
        """After a lost connection the scope goes back to the exact position where it lost it
        (a guide camera driver restarted after USB resets used to stop the plan with "PHD2 is stopped")."""
        import acave_api.sequence as sq
        lost = {"n": 1}
        def settled(timeout_s, cancelled, progress=None):
            if lost["n"]:
                lost["n"] -= 1
                return "PHD2 is stopped"
            return ""
        self.guide.wait_settled = settled
        centres = []
        real = self.centerer.center
        def center(ra, dec, label="", **kw):
            centres.append((ra, dec, kw.get("tolerance_arcmin")))
            return real(ra, dec, label, **kw)
        self.centerer.center = center
        a = self.coords(0.5)
        self.seq.set_plan({"targets": [{"name": "Orion R1C2", "ra_hours": a[0], "dec_deg": a[1],
                                        "rows": [row(None, 2, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(self.seq.status()["frames_left"], 0)
        self.assertEqual(len(centres), 2)
        self.assertIsNone(centres[0][2])                                   # the first centring: the usual 1'
        framed = self.seq._framed  # noqa: SLF001
        self.assertEqual(centres[1][2], sq.RECOVER_TOL_ARCMIN)             # the way back: held to 0.25'
        self.assertEqual(centres[1][:2], next(iter(framed.values())))      # to where the frames were taken
        self.assertTrue(any("back to the same position" in l["text"] for l in self.seq.log))
        self.assertEqual(self.guide.calls.count("guide"), 2)               # guiding started again

    def test_recovery_gives_up_after_its_tries(self):
        # Guiding that never comes back after every recovery no longer fails the plan: unguided frames
        import acave_api.sequence as sq
        self.guide.wait_settled = lambda *a, **k: "PHD2 is stopped"
        a = self.coords(0.5)
        self.seq.set_plan({"targets": [{"name": "A", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 1)
        self.assertEqual(sum("recovering" in l["text"] for l in self.seq.log), sq.RECOVER_TRIES)
        self.assertTrue(any("PHD2 is stopped" in l["text"] and "runs unguided" in l["text"] for l in self.seq.log))


    def test_a_mount_fault_is_not_recovered(self):
        from acave_api.sequence import SequenceService, Target
        t = Target(name="A", ra_hours=1.0, dec_deg=2.0)
        self.assertFalse(SequenceService._recoverable(t, DeviceError("the mount hit its limit")))  # noqa: SLF001
        self.assertTrue(SequenceService._recoverable(t, DeviceError("A: exposure failed: camera disconnected")))  # noqa: SLF001

    def test_a_plan_without_guiding_keeps_the_guide_camera_looping(self):
        # Something crossing the field while PHD2 was stopped; the recorder needs guide frames
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "a", "rows": [row(None, 1, 0.05)]},
                                                                  {"name": "b", "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.guide.calls, ["loop"])   # once: already looping for the second target
        self.assertNotIn("guide", self.guide.calls)

    def test_a_finished_plan_reports_what_it_imaged(self):
        """The processing hand-off: the new light frames per target go to on_finished."""
        seen = []
        self.seq.on_finished = seen.append
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "here", "rows": [row(None, 3, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["here"]["frames"], 3)
        self.assertTrue(seen[0]["here"]["since_utc"].endswith("Z"))

    def test_each_target_is_handed_on_when_its_block_ends_and_one_can_be_added_while_running(self):
        """Live science nights: a search per target as soon as its block is done; a re-shoot is added
        at the end of the running plan."""
        done, added = [], []

        def target_done(imaged):
            done.append(imaged)
            if not added:   # while the plan runs: a re-shoot of the first target goes to the end
                added.append(self.seq.append_target({"name": "again", "rows": [row(None, 1, 0.05)]}))
        self.seq.on_target_done = target_done
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "first", "rows": [row(None, 2, 0.05)]},
                                                                    {"name": "second", "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual([list(d)[0] for d in done], ["first", "second", "again"])
        self.assertEqual(done[0]["first"]["frames"], 2)
        self.assertEqual([t.name for t in self.seq.plan.targets], ["first", "second", "again"])
        with self.assertRaises(Exception):
            self.seq.append_target({"name": "bad", "rows": [{"kind": "light", "count": -1, "exposure_s": 1}]})

    def test_a_centred_target_goes_to_the_overlap_check_and_its_warning_to_the_log(self):
        """A mosaic panel's overlap is checked from its centring solve, at the start of the panel."""
        seen = []

        def centred(name, solved):
            seen.append((name, solved))
            return "mosaic X: panel 1-1 ... only 3 % overlap left"
        self.seq.on_centred = centred
        a = self.coords(0.5)
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "X 1-1", "ra_hours": a[0], "dec_deg": a[1],
                                                                      "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(seen[0][0], "X 1-1")
        self.assertIn("ra_hours", seen[0][1])
        self.assertTrue(any("overlap left" in n["text"] and n["level"] == "warn" for n in self.seq.log))

    def turned_solver(self, rotation):
        def solver(path, ra_deg, dec_deg, radius):
            return {**self.solver(path, ra_deg, dec_deg, radius), "rotation_deg": rotation}
        self.centerer.solver = solver

    def test_a_mosaic_panel_shot_at_another_camera_angle_is_skipped(self):
        # A panel shot a quarter turn from its earlier frames spoils the mosaic
        a = self.coords(0.5)
        plan = {"options": {"guide": False}, "targets": [{"name": "IC 1805_1-1", "ra_hours": a[0], "dec_deg": a[1],
                                                         "rows": [row(None, 1, 0.05)]}]}
        self.turned_solver(181.0)
        self.seq.set_plan(plan)
        self.seq.start(wait=True)
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 1)        # the first night keeps its angle
        self.turned_solver(92.0)                                           # turned 89 deg
        self.seq.reset()
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 0)
        self.assertTrue(any("turned 89 deg" in n["text"] and n["level"] == "warn" for n in self.seq.log))
        self.turned_solver(3.0)                                            # upside down (a meridian flip): fine
        self.seq.reset()
        self.seq.start(wait=True)
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 1)
        from acave_api import fits
        light = sorted((self.f.cfg.data_dir / "Autorun" / "Light" / "IC 1805_1-1").glob("*.fit*"))[-1]
        self.assertEqual(fits.header(light)["CAMANGLE"], 3.0)   # the angle goes with the frame (for processing)

    def test_a_turned_panel_is_turned_back_with_a_rotator(self):
        """A rotator can read 85.8 deg while the camera sits 11 deg off, and the panel used to be skipped.
        With a rotator the camera goes back to the panel's own angle (by the sky), is centred again, and imaged."""
        a = self.coords(0.5)
        plan = {"options": {"guide": False}, "targets": [{"name": "Cygnus R3C1", "group": "Mosaic Cygnus",
                                                         "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}]}
        self.turned_solver(97.0)
        self.seq.set_plan(plan)
        self.seq.start(wait=True)
        self.turned_solver(108.0)   # 11 deg off on the next night
        test = self
        turns = []

        class Run:
            state, error = "done", ""

        class Rot:
            def find(self):
                return "CAA"

            def frame(self, angle, confirm=False, wait=False):
                turns.append(angle)
                test.turned_solver(angle)
                return Run()
        self.seq.rotator = Rot()
        self.seq.reset()
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(turns, [97.0])
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 1)
        self.assertTrue(any("turning the camera back to 97.0" in n["text"] for n in self.seq.log))

    def test_a_new_panel_is_held_to_the_mosaics_angle(self):
        """A panel never shot before had nothing to check it against, so it could be taken 20 deg off the other
        panels (105 against 85) and only the next panel noticed. A new panel is now held to the angle its mosaic's panels share,
        and a panel whose own remembered angle disagrees with them is set right."""
        import json
        self.seq.angles_file.write_text(json.dumps({
            "Mosaic Cygnus/Cygnus R3C1": {"rotation_deg": 85.1, "utc": "2026-11-16T22:33:35Z"},
            "Mosaic Cygnus/Cygnus R4C2": {"rotation_deg": 85.09, "utc": "2026-11-17T00:14:22Z"},
            "Mosaic Cygnus/Cygnus R1C1": {"rotation_deg": 265.12, "utc": "2026-11-17T01:24:22Z"},   # flipped: same sky
            "Mosaic Cygnus/Cygnus R2C2": {"rotation_deg": 105.37, "utc": "2026-11-19T22:38:20Z"}}))   # the bad one
        a = self.coords(0.5)
        plan = {"options": {"guide": False}, "targets": [
            {"name": "Cygnus R4C1", "group": "Mosaic Cygnus", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]},
            {"name": "Cygnus R2C2", "group": "Mosaic Cygnus", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}]}
        self.turned_solver(105.0)                      # no rotator: both skipped, never imaged at the wrong angle
        self.seq.set_plan(plan)
        self.seq.start(wait=True)
        self.assertEqual([t.rows[0].done for t in self.seq.plan.targets], [0, 0])
        self.assertTrue(any("from the mosaic's other panels (85 deg, now 105 deg)" in n["text"] for n in self.seq.log),
                        [n["text"] for n in self.seq.log])
        self.assertTrue(any(w["target"] == "Cygnus R4C1" for w in self.seq.angle_warnings()))   # named when planning
        self.turned_solver(85.5)                       # turned back: both shot, and R2C2's own angle set right
        self.seq.reset()
        self.seq.start(wait=True)
        self.assertEqual([t.rows[0].done for t in self.seq.plan.targets], [1, 1])
        kept = json.loads(self.seq.angles_file.read_text())
        self.assertAlmostEqual(kept["Mosaic Cygnus/Cygnus R4C1"]["rotation_deg"], 85.5)
        self.assertAlmostEqual(kept["Mosaic Cygnus/Cygnus R2C2"]["rotation_deg"], 85.5)

    def test_a_panel_with_its_own_angle_is_turned_before_the_angle_check(self):
        """A target at 210 deg followed by six mosaic panels set to 85.82 deg: each panel's centring solve, still at
        the earlier angle, tripped the mosaic angle guard and all six were skipped before their own turn could run. A target with its own angle is turned first, centred again, then checked; and the
        frames carry the angle after the turn (not the earlier solve's angle)."""
        import json
        self.seq.angles_file.write_text(json.dumps({
            "Mosaic Orion/Orion R6C6": {"rotation_deg": 265.81, "utc": "2026-11-28T01:00:00Z"},
            "Mosaic Orion/Orion R6C8": {"rotation_deg": 265.8, "utc": "2026-11-28T02:00:00Z"}}))
        a = self.coords(0.5)
        plan = {"options": {"guide": False}, "targets": [
            {"name": "California", "ra_hours": a[0], "dec_deg": a[1], "rotation_deg": 210,
             "rows": [row(None, 1, 0.05)]},
            {"name": "Orion R6C7", "group": "Mosaic Orion", "ra_hours": a[0], "dec_deg": a[1], "rotation_deg": 85.82,
             "rows": [row(None, 1, 0.05)]}]}
        self.turned_solver(-94.27)   # the camera where last night's Orion left it
        test = self
        turns = []

        class Run:
            state, error = "done", ""

            def __init__(self, angle):
                self.tries = [{"sky_deg": angle}]

        class Rot:
            def find(self):
                return "CAA"

            def frame(self, angle, confirm=False, wait=False):
                turns.append(angle)
                test.turned_solver(angle)
                return Run(angle)
        self.seq.rotator = Rot()
        self.seq.set_plan(plan)
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual([t.rows[0].done for t in self.seq.plan.targets], [1, 1], [n["text"] for n in self.seq.log])
        self.assertEqual(turns, [210.0, 85.82])
        self.assertFalse(any("would not stack evenly" in n["text"] for n in self.seq.log))
        from acave_api import fits
        light = sorted((self.f.cfg.data_dir / "Autorun" / "Light" / "California").glob("*.fit*"))[-1]
        self.assertEqual(fits.header(light)["CAMANGLE"], 210.0)   # after the turn, not the solve before it
        kept = json.loads(self.seq.angles_file.read_text())
        self.assertAlmostEqual(kept["Mosaic Orion/Orion R6C7"]["rotation_deg"], 85.82)   # never California's angle

    def test_a_panel_that_will_not_turn_back_is_still_skipped(self):
        a = self.coords(0.5)
        plan = {"options": {"guide": False}, "targets": [{"name": "Cygnus R3C1", "group": "Mosaic Cygnus",
                                                         "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}]}
        self.turned_solver(97.0)
        self.seq.set_plan(plan)
        self.seq.start(wait=True)
        self.turned_solver(108.0)

        class Run:
            state, error = "failed", "no stars"

        class Rot:
            def find(self):
                return "CAA"

            def frame(self, angle, confirm=False, wait=False):
                return Run()
        self.seq.rotator = Rot()
        self.seq.reset()
        self.seq.start(wait=True)
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 0)   # skipped, never imaged at the wrong angle

    def test_an_ordinary_target_at_another_angle_only_warns(self):
        a = self.coords(0.5)
        plan = {"options": {"guide": False}, "targets": [{"name": "M 33", "ra_hours": a[0], "dec_deg": a[1],
                                                         "rows": [row(None, 1, 0.05)]}]}
        self.turned_solver(10.0)
        self.seq.set_plan(plan)
        self.seq.start(wait=True)
        self.turned_solver(60.0)
        self.seq.reset()
        self.seq.start(wait=True)
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 1)
        self.assertTrue(any("turned 50 deg" in n["text"] for n in self.seq.log))

    def test_the_plan_warns_of_a_turned_camera_before_the_night(self):
        # Named when the plan is shown, not only when the panel's slot comes up
        a = self.coords(0.5)
        plan = {"options": {"guide": False}, "targets": [
            {"name": "IC 1805_1-1", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]},
            {"name": "M 33", "ra_hours": a[0], "dec_deg": a[1], "rows": [row(None, 1, 0.05)]}]}
        self.turned_solver(181.0)
        self.seq.set_plan(plan)
        self.seq.start(wait=True)
        self.seq.reset()
        self.assertEqual(self.seq.status()["angle_warnings"], [])      # same angle: nothing to say
        self.centerer.last_rotation = 2.0                                # a flip: still the same sky
        self.assertEqual(self.seq.status()["angle_warnings"], [])
        self.centerer.last_rotation = 92.0                               # a quarter turn
        w = {x["target"]: x for x in self.seq.status()["angle_warnings"]}
        self.assertTrue(w["IC 1805_1-1"]["panel"])
        self.assertIn("skipped", w["IC 1805_1-1"]["text"])
        self.assertFalse(w["M 33"]["panel"])
        self.assertEqual(w["M 33"]["off_deg"], 89.0)
        from acave_api.center import CenterService
        again = CenterService(self.f.cfg, self.f.mount, self.cam, solver=self.solver)   # kept across a restart
        self.assertAlmostEqual(again.last_rotation, 181.0)

    def test_a_panel_in_several_blocks_counts_every_block(self):
        """A mosaic night names one panel in several blocks; all their frames count."""
        seen = []
        self.seq.on_finished = seen.append
        self.seq.set_plan({"options": {"guide": False}, "targets": [
            {"name": "IC 1805 1-1", "rows": [row(None, 2, 0.05)]}, {"name": "IC 1805 1-2", "rows": [row(None, 1, 0.05)]},
            {"name": "IC 1805 1-1", "rows": [row(None, 3, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual({k: v["frames"] for k, v in seen[0].items()}, {"IC 1805 1-1": 5, "IC 1805 1-2": 1})

    def test_interleave(self):
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "here", "interleave": True,
                           "rows": [row(1, 2), row(2, 2), row(3, 1)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(self.slots(), [2, 3, 1, 2])   # starts on slot 1 already: 1, 2, 3, 1, 2
        self.assertEqual(self.gotos(), 0)              # no coordinates: shoots where it points

    def test_stop_keeps_progress_and_resumes(self):
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "here", "rows": [row(None, 40, 0.2)]}]})
        self.seq.start()
        wait(lambda: self.seq.plan.targets[0].rows[0].done >= 2, timeout=20, what="two frames")
        self.seq.stop()
        wait(lambda: self.seq.state == "stopped", what="stop")
        done = self.seq.plan.targets[0].rows[0].done
        self.assertGreaterEqual(done, 2)
        again = SequenceService(self.f.cfg, self.f.mount, self.cam, self.wheel)   # progress survives a restart
        self.assertEqual(again.plan.targets[0].rows[0].done, done)
        self.seq.reset()
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 0)

    def test_lost_guiding_is_started_again_before_the_next_frame(self):
        """A dither that never settles leaves PHD2 "lost" and the next frame unguided, though guiding restarted by
        hand locks in 30 s. Lost guiding is now started again before the frame (warn only)."""
        self.seq.LOST_GRACE_S = 0.0
        g = self.guide
        orig = g.dither

        def lose(px, ra_only=False):
            orig(px, ra_only)
            g._phase = "lost"   # the dither throws PHD2 off its star and it never finds it again
        g.dither = lose
        self.seq.set_plan({"options": {"dither_every": 1}, "targets": [{"name": "here", "rows": [row(None, 3, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 3)
        # each dither lost the star; each time guiding was started again before the frame
        self.assertEqual(g.calls.count("guide"), 1 + g.calls.count("dither"), g.calls)
        self.assertTrue(any("guiding was lost before a frame" in n["text"] and n["level"] == "warn"
                            for n in self.seq.log))

    def test_guiding_that_will_not_start_falls_back_to_unguided(self):
        """A guide camera reset by USB every 2 s ("PHD2 found no guide star" after 3 recoveries) used to fail the
        whole plan, though the main camera's frames were sharp. Now each target is imaged
        unguided with a warning, and after two failures the rest of the plan does not try guiding again."""
        g = self.guide
        tries = []

        def no_star(timeout_s, cancelled, progress=None, recalibrate=False):
            tries.append(1)
            raise DeviceError("PHD2 found no guide star")
        g.guide_and_settle = no_star
        a = self.coords(0.5)
        self.seq.set_plan({"options": {"dither_every": 1}, "targets": [
            {"name": n, "ra_hours": a[0], "dec_deg": a[1], "center": False, "rows": [row(None, 2, 0.05)]}
            for n in ("A", "B", "C")]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual([t.rows[0].done for t in self.seq.plan.targets], [2, 2, 2])
        import acave_api.sequence as sq
        self.assertEqual(len(tries), sq.RECOVER_TRIES + 1)   # A: first try + each recovery; then B and C unguided
        self.assertNotIn("dither", g.calls)              # no dithering without guiding
        self.assertTrue(any("the rest of the plan runs unguided" in n["text"] and n["level"] == "warn"
                            for n in self.seq.log))

    def test_a_plan_does_not_start_before_the_mount_is_homed_again(self):
        """Started after an INDI restart, a plan used to skip every target ("the mount reconnected
        since it was last homed") down to the darks. It now refuses to start and says why."""
        a = self.coords(0.5)
        self.seq.set_plan({"options": {"guide": False}, "targets": [
            {"name": "A", "ra_hours": a[0], "dec_deg": a[1], "center": False, "rows": [row(None, 1, 0.05)]}]})
        self.seq.mount.reconnected = {"utc": "2026-12-10T05:35:00Z"}
        with self.assertRaises(DeviceError) as cm:
            self.seq.start(wait=True)
        self.assertIn("home it first", str(cm.exception))
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 0)
        self.seq.mount.reconnected = None
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)

    def test_the_step_does_not_keep_saying_dithering(self):
        """After a dither the plan must not keep saying "dithering" through minutes of frames once PHD2 has settled;
        it looks stuck."""
        self.seq.set_plan({"options": {"dither_every": 1}, "targets": [{"name": "here", "rows": [row(None, 4, 0.5)]}]})
        self.seq.start()
        wait(lambda: self.guide.calls.count("dither") >= 1 and self.cam.capture.state == "exposing", timeout=20,
             what="a frame after a dither")
        self.assertNotIn("dithering", self.seq.step)
        self.seq.stop(now=True)

    def test_stop_lets_a_nearly_done_frame_save(self):
        """A Stop in the same second a 180 s frame is 99% done used to lose the frame. A frame close to its end
        now finishes and saves first; Stop with now (or a second Stop) stops at once."""
        import acave_api.sequence as sq
        old = sq.FINISH_SHARE
        sq.FINISH_SHARE = 1.0   # any part of this short test frame counts as "nearly done"
        try:
            self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "here", "rows": [row(None, 6, 1.5)]}]})
            self.seq.start()
            wait(lambda: self.seq.plan.targets[0].rows[0].done >= 1 and self.cam.capture.state == "exposing"
                 and isinstance(self.cam.capture.remaining_s, (int, float)), timeout=30, what="the second frame")
            before = self.seq.plan.targets[0].rows[0].done
            self.seq.stop()
            self.assertIn("after this frame", self.seq.step)
            wait(lambda: self.seq.state == "stopped", timeout=30, what="stop")
            self.assertEqual(self.seq.plan.targets[0].rows[0].done, before + 1)   # that frame was kept, no more
        finally:
            sq.FINISH_SHARE = old

    def test_stop_now_does_not_wait(self):
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "here", "rows": [row(None, 6, 1.5)]}]})
        self.seq.start()
        wait(lambda: self.seq.plan.targets[0].rows[0].done >= 1 and self.cam.capture.state == "exposing", timeout=30,
             what="the second frame")
        before = self.seq.plan.targets[0].rows[0].done
        self.seq.stop(now=True)
        wait(lambda: self.seq.state == "stopped", timeout=30, what="stop")
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, before)

    def test_a_rising_target_under_its_limit_is_imaged_after_the_others(self):
        """A target at 23 deg (limit 25), rising, is not skipped for good: the plan goes back to it."""
        a, b = self.coords(-2.0), self.coords(0.5)
        self.seq.set_plan({"name": "night", "targets": [
            {"name": "A", "ra_hours": a[0], "dec_deg": a[1], "center": False, "min_alt_deg": 25,
             "rows": [row(None, 1, 0.05)]},
            {"name": "B", "ra_hours": b[0], "dec_deg": b[1], "center": False, "rows": [row(None, 1, 0.05)]}]})
        looks = {"A": 0}
        real = self.seq._height  # noqa: SLF001
        def height(t):
            if t.name != "A":
                return real(t)
            looks["A"] += 1
            return (23.0 if looks["A"] <= 2 else 26.0), 25.0, -2.0   # under the limit twice, then above it
        self.seq._height = height  # noqa: SLF001
        self.seq.sleep = lambda s: time.sleep(0.01)
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        p = self.seq.status()
        self.assertEqual([r["done"] for t in p["plan"]["targets"] for r in t["rows"]], [1, 1])
        log_text = " ".join(str(x) for x in p.get("log", []))
        self.assertIn("still rising", log_text)
        self.assertIn("high enough now", log_text)

    def test_a_rising_target_behind_the_trees_is_waited_for(self):
        """Panels above their limit but behind the trees used to end the plan (parked). Rising and only the local horizon in the way: back to it once it clears."""
        a, b = self.coords(-2.0), self.coords(0.5)
        self.seq.set_plan({"name": "night", "targets": [
            {"name": "A", "ra_hours": a[0], "dec_deg": a[1], "center": False, "rows": [row(None, 1, 0.05)]},
            {"name": "B", "ra_hours": b[0], "dec_deg": b[1], "center": False, "rows": [row(None, 1, 0.05)]}]})
        real_h, real_d = self.seq._height, self.seq.mount.describe_target  # noqa: SLF001
        looks = {"A": 0}
        def height(t):
            return (40.0, 25.0, -2.0) if t.name == "A" else real_h(t)
        def describe(ra, dec, label="", *rest, **k):
            d = dict(real_d(ra, dec, label, *rest, **k))
            if label == "A" and k.get("check_horizon", rest[0] if rest else True):
                looks["A"] += 1
                if looks["A"] <= 2:   # behind the trees twice, then clear
                    d.update(problem="the target is behind the local horizon (altitude 40 deg; trees)", horizon_only=True)
                else:
                    d.update(problem="", horizon_only=False)
            return d
        self.seq._height = height  # noqa: SLF001
        self.seq.mount.describe_target = describe
        self.seq.sleep = lambda s: time.sleep(0.01)
        try:
            self.seq.start(wait=True)
        finally:
            self.seq.mount.describe_target = real_d
        self.assertEqual(self.seq.state, "done", self.seq.error)
        p = self.seq.status()
        self.assertEqual([r["done"] for t in p["plan"]["targets"] for r in t["rows"]], [1, 1])
        log_text = " ".join(str(x) for x in p.get("log", []))
        self.assertIn("back to it once it clears", log_text)
        self.assertIn("high enough now", log_text)

    def test_a_setting_target_under_its_limit_is_not_waited_for(self):
        a = self.coords(2.0)
        self.seq.set_plan({"name": "night", "targets": [
            {"name": "A", "ra_hours": a[0], "dec_deg": a[1], "center": False, "min_alt_deg": 25,
             "rows": [row(None, 1, 0.05)]}]})
        self.seq._height = lambda t: (23.0, 25.0, 2.0)  # noqa: SLF001
        self.seq.start(wait=True)
        p = self.seq.status()
        self.assertEqual(p["plan"]["targets"][0]["rows"][0]["done"], 0)
        self.assertIn("down to 23", " ".join(str(x) for x in p.get("log", [])))

    def test_projected_end_counts_frames_left_and_stops_at_end_times(self):
        """The plan's start and projected end on the dashboard."""
        from datetime import datetime, timedelta, timezone
        from acave_api import sequence as smod
        soon = (datetime.now(timezone.utc) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.seq.set_plan({"name": "night", "targets": [
            {"name": "A", "rows": [row(None, 10, 60)]},                    # 10 x (60 + 12) s = 12 min
            {"name": "B", "end_utc": soon, "rows": [row(None, 100, 60)]}]})  # stopped at its end time
        self.seq.state, self.seq.current = "running", (0, 0)
        pj = self.seq.projection()
        self.assertAlmostEqual(pj["seconds_left"], 1800, delta=5)
        self.assertIn("B stops at its end time", pj["capped_by"])
        self.assertEqual(pj["seconds_per_gap"], smod.PROJECT_GAP_S)
        self.seq.plan.targets[1].end_utc = ""
        self.assertAlmostEqual(self.seq.projection()["seconds_left"], 110 * 72, delta=5)
        self.seq.state = "idle"
        idle = self.seq.status()["projection"]   # An idle plan has its times too, object by object
        self.assertEqual([(t["name"], t["state"]) for t in idle["targets"]], [("A", "ahead"), ("B", "ahead")])
        self.assertEqual(idle["targets"][0]["end_utc"], idle["targets"][1]["start_utc"])   # one after the other

    def test_projection_overhead_from_frame_gaps_not_the_first_focus(self):
        """Plan times: a 9-min autofocus + Go To at the start of the run spread over 5 frames made each frame look
        2 min dearer; 30 x 60 s projected as 75+ min. The
        overhead now is the median gap between frames of one run."""
        from datetime import datetime, timedelta, timezone
        self.seq.set_plan({"name": "night", "targets": [{"name": "M 31", "rows": [row(None, 30, 60)]}]})
        self.seq.state, self.seq.current = "running", (0, 0)
        self.seq._run_t0 = datetime.now(timezone.utc) - timedelta(minutes=14)   # noqa: SLF001
        self.seq._shot_n, self.seq._shot_s = 5, 300.0                          # noqa: SLF001 (9 min of focus/solve)
        self.seq._gaps = [8.0, 9.0, 10.0, 9.5]                                 # noqa: SLF001 (between its frames)
        pj = self.seq.projection()
        self.assertAlmostEqual(pj["seconds_left"], 30 * (60 + 9.5), delta=40)   # ~35 min, not 90
        self.seq._gaps = []                                                    # noqa: SLF001 (no gaps yet)
        self.assertAlmostEqual(self.seq.projection()["seconds_left"], 30 * 72, delta=5)

    def test_no_autofocus_at_the_start_when_the_plan_says_so(self):
        """Resuming a stopped night without a refocus: focus_at_start False keeps the focus."""
        asked = []
        self.seq.focus_first = lambda name: asked.append(name) or ""
        a = self.coords(0.5)
        self.seq.set_plan({"name": "resume", "options": {"guide": False, "focus_at_start": False},
                           "targets": [{"name": "here", "ra_hours": a[0], "dec_deg": a[1],
                                        "rows": [row(None, 1, 0.05)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(asked, [])
        self.assertIn("no autofocus at the start", " ".join(str(x) for x in self.seq.status().get("log", [])))

    def test_a_plan_edited_while_it_runs_follows_the_new_order(self):
        """Drag an object before or after, skip one, delete one, and the plan resyncs."""
        self.seq.set_plan({"options": {"guide": False}, "targets": [
            {"name": "A", "rows": [row(None, 3, 0.4)]}, {"name": "B", "rows": [row(None, 1)]},
            {"name": "C", "rows": [row(None, 1)]}, {"name": "D", "rows": [row(None, 1)]}]})
        order, real = [], self.seq._target
        self.seq._target = lambda ti, t: (order.append(t.name), real(ti, t))[1]
        self.seq.start()
        wait(lambda: self.seq.current and self.seq.current[0] == 0 and self.seq.state == "running", what="A")
        with self.assertRaises(ConfigError):                       # the one being taken: skip it, not delete
            self.seq.edit([{"op": "delete", "index": 0}])
        self.seq.edit([{"op": "move", "index": 2, "to": 1}, {"op": "delete", "index": 3}])   # C before B; D out
        self.assertEqual([t.name for t in self.seq.plan.targets], ["A", "C", "B"])
        self.assertEqual(self.seq.current[0], 0)
        wait(lambda: self.seq.state == "done", 60, what="the plan")
        self.assertEqual(order, ["A", "C", "B"])                  # the new order, D never taken
        self.assertTrue(all(self.seq._times[id(t)]["start"] for t in self.seq.plan.targets))   # each one's times kept
        self.assertEqual([r["done"] for t in self.seq.status()["plan"]["targets"] for r in t["rows"]], [3, 1, 1])
        self.assertTrue(any("plan edited while running" in e["text"] for e in self.seq.log))

    def test_the_advisor_edits_add_frames_and_end(self):
        """Plan changes the advisor proposes: add a target, change frame counts, the plan's end time.
        A dry run shows the consequences and changes nothing; the real edit does what the dry run showed."""
        self.seq.set_plan({"options": {"guide": False}, "targets": [
            {"name": "A", "rows": [row(None, 150, 60)]}, {"name": "B", "rows": [row(None, 10, 60)]}]})
        ops = [{"op": "frames", "index": 0, "count": 30},
               {"op": "add", "target": {"name": "NGC 4565", "rows": [row(None, 10, 60)]}},
               {"op": "end", "end_utc": "2030-01-01T10:30:00Z"}]
        before = self.seq.status()["plan"]
        r = self.seq.edit(ops, dry_run=True)
        self.assertEqual([t["name"] for t in r["plan"]["targets"]], ["A", "B", "NGC 4565"])
        self.assertEqual(r["plan"]["targets"][0]["rows"][0]["count"], 30)
        self.assertEqual(r["plan"]["options"]["end_utc"], "2030-01-01T10:30:00Z")
        self.assertEqual(self.seq.status()["plan"], before)          # nothing changed
        self.seq.edit(ops)
        p = self.seq.status()["plan"]
        self.assertEqual([t["name"] for t in p["targets"]], ["A", "B", "NGC 4565"])
        self.assertEqual(p["targets"][0]["rows"][0]["count"], 30)
        self.assertEqual(p["options"]["end_utc"], "2030-01-01T10:30:00Z")
        with self.assertRaises(ConfigError):
            self.seq.edit([{"op": "end", "end_utc": "tonight"}])
        with self.assertRaises(ConfigError):
            self.seq.edit([{"op": "frames", "index": 0, "count": 0}])

    def test_item97_a_count_raised_on_the_target_in_hand_reaches_the_run(self):
        """A path run must not keep its starting count ("x 23"), or the replacement frames are never taken."""
        self.seq.set_plan({"options": {"guide": False}, "targets": [
            {"name": "A", "rows": [row(None, 3, 0.4)]}, {"name": "B", "rows": [row(None, 1)]}]})
        self.seq.start()
        wait(lambda: self.seq._live is not None and self.seq._live[0].name == "A", what="A's frames")  # noqa: SLF001
        r = self.seq.edit([{"op": "frames", "index": 0, "count": 5}])
        self.assertIn("A is being taken now: the change reaches the run in hand", r["notes"])
        self.assertTrue(any("more frame(s)" in n for n in r["notes"]), r["notes"])
        wait(lambda: self.seq.state == "done", 60, what="the plan")
        self.assertEqual([x.done for t in self.seq.plan.targets for x in t.rows], [5, 1])
        self.assertEqual(len(list((self.f.tmp / "data").rglob("Light_A_*.fit"))), 5)

    def test_item97_a_count_lowered_on_the_row_in_hand_ends_it_early(self):
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "A", "rows": [row(None, 8, 0.4)]}]})
        self.seq.start()
        wait(lambda: self.seq.plan.targets[0].rows[0].done >= 1, what="a first frame")
        self.seq.edit([{"op": "frames", "index": 0, "count": 2}])
        wait(lambda: self.seq.state == "done", 60, what="the plan")
        self.assertLessEqual(self.seq.plan.targets[0].rows[0].done, 3)   # the frame in hand finishes

    def test_item97_an_edit_to_a_target_already_taken_says_so(self):
        self.seq.set_plan({"options": {"guide": False}, "targets": [
            {"name": "A", "rows": [row(None, 1)]}, {"name": "B", "rows": [row(None, 4, 0.4)]}]})
        self.seq.start()
        wait(lambda: self.seq._live is not None and self.seq._live[0].name == "B", what="B's frames")  # noqa: SLF001
        r = self.seq.edit([{"op": "frames", "index": 0, "count": 3}])
        self.assertEqual(r["notes"], ["A was already taken in this run: the change applies the next time the plan "
                                      "runs, not tonight"])
        wait(lambda: self.seq.state == "done", 60, what="the plan")

    def test_item97_103_a_gain_change_on_the_row_in_hand_applies_to_the_rest(self):
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "A", "rows": [row(None, 4, 0.4)]}]})
        self.seq.start()
        wait(lambda: self.seq.plan.targets[0].rows[0].done >= 1, what="a first frame")
        r = self.seq.edit([{"op": "controls", "index": 0, "gain": 120}])
        self.assertTrue(any("rest of the row is taken at gain 120" in n for n in r["notes"]), r["notes"])
        wait(lambda: self.seq.state == "done", 60, what="the plan")
        from acave_api import fits
        gains = sorted(fits.header(p)["GAIN"] for p in (self.f.tmp / "data").rglob("Light_A_*.fit"))
        self.assertEqual(len(gains), 4)
        self.assertEqual(gains[-1], 120)
        self.assertIn(100, gains)

    def test_item103_a_light_row_without_gain_gets_the_rigs_default(self):
        """Rows with no gain must not be shot at whatever gain the camera was last left at (here 0)."""
        self.srv.dev(CAM, "CCD_CONTROLS").values.update({"Gain": 0.0, "Offset": 10.0})
        self.seq.set_plan({"options": {"guide": False}, "targets": [
            {"name": "A", "rows": [row(None, 1)]}, {"name": "B", "rows": [row(None, 1, gain=120, offset=30)]}]})
        st = self.seq.status()
        self.assertEqual(st["controls"], [[{"gain": 100, "offset": 50, "default": True}],
                                          [{"gain": 120, "offset": 30, "default": False}]])
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        from acave_api import fits
        heads = {p.name.split("_")[1]: fits.header(p) for p in (self.f.tmp / "data").rglob("Light_*.fit")}
        self.assertEqual((heads["A"]["GAIN"], heads["B"]["GAIN"]), (100, 120))
        self.assertTrue(any("rig's default, gain 100 / offset 50" in e["text"] for e in self.seq.log))
        self.assertIsNone(self.seq.plan.targets[0].rows[0].gain)    # the plan itself unchanged

    def test_item103_edit_sets_a_rows_gain_and_offset(self):
        self.seq.set_plan({"options": {"guide": False}, "targets": [{"name": "A", "rows": [row(None, 5), row(None, 5)]}]})
        self.seq.edit([{"op": "controls", "index": 0, "row": 1, "gain": 0, "offset": 50}])
        rows = self.seq.plan.targets[0].rows
        self.assertEqual([(r.gain, r.offset) for r in rows], [(None, None), (0, 50)])
        self.seq.edit([{"op": "controls", "index": 0, "gain": 100}])   # every light row; offset left as it is
        self.assertEqual([(r.gain, r.offset) for r in rows], [(100, None), (100, 50)])
        self.seq.edit([{"op": "controls", "index": 0, "row": 1, "gain": None}])   # back to the default
        self.assertEqual(self.seq.status()["controls"][0][1], {"gain": 100, "offset": 50, "default": True})
        for bad in ({"gain": 2000}, {"gain": "x"}, {}):
            with self.assertRaises(ConfigError):
                self.seq.edit([{"op": "controls", "index": 0, **bad}])

    def test_item103_night_report_warns_when_no_master_dark_matches(self):
        from acave_api import nightreport
        p = {"plan": {"targets": [
            {"name": "M 81", "rows": [{"kind": "light", "exposure_s": 60, "binning": 1, "done": 20, "gain": 0, "offset": 50}]},
            {"name": "M 31", "rows": [{"kind": "light", "exposure_s": 300, "binning": 1, "done": 10}]},
            {"name": "NGC 1", "rows": [{"kind": "light", "exposure_s": 60, "binning": 1, "done": 0}]}]},
             "controls": [[{"gain": 0, "offset": 50}], [{"gain": 100, "offset": 50}], [{"gain": 100, "offset": 50}]]}
        masters = [{"kind": "dark", "exposure_s": 300.0, "binning": 1, "gain": 100.0, "offset": 50.0},
                   {"kind": "bias", "exposure_s": 0.0, "binning": 1, "gain": 0.0, "offset": 50.0}]
        w = nightreport.dark_mismatches(p, masters)
        self.assertEqual(len(w), 1, w)
        self.assertIn("M 81: 60 s, bin1, gain 0 / offset 50 match no master dark (masters: 300 s g100/o50)", w[0])
        from zoneinfo import ZoneInfo
        r = nightreport.build({**p, "state": "done"}, [], [], ZoneInfo("UTC"), masters=masters)
        self.assertIn("match no master dark", r["summary"])
        self.assertIn("Master darks", nightreport.page(r, ZoneInfo("UTC")))
        self.assertEqual(nightreport.build({**p, "state": "done"}, [], [], ZoneInfo("UTC"))["dark_warnings"], [])

    def test_item84_end_later_sooner_dawn_and_targets_move_with_it(self):
        """An End control (+min/hrs or until dawn) applied live, no restart."""
        from datetime import datetime, timedelta, timezone
        f = "%Y-%m-%dT%H:%M:%SZ"
        end = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=1)
        e = end.strftime(f)
        self.seq.set_plan({"options": {"guide": False, "end_utc": e}, "targets": [
            {"name": "A", "end_utc": e, "rows": [row(None, 100, 60)]},
            {"name": "B", "end_utc": "2030-01-01T00:00:00Z", "rows": [row(None, 1, 60)]}]})
        r = self.seq.edit([{"op": "end", "add_min": 20}], dry_run=True)
        later = (end + timedelta(minutes=20)).strftime(f)
        self.assertEqual(r["plan"]["options"]["end_utc"], later)
        self.assertEqual(r["plan"]["targets"][0]["end_utc"], later)              # A stopped at the old end: moves
        self.assertEqual(r["plan"]["targets"][1]["end_utc"], "2030-01-01T00:00:00Z")   # its own end: kept
        self.assertEqual(self.seq.plan.options.end_utc, e)                         # dry run: nothing changed
        self.seq.edit([{"op": "end", "add_min": 20}])
        self.assertEqual(self.seq.plan.options.end_utc, later)
        self.assertEqual(self.seq.plan.targets[0].end_utc, later)
        self.seq.edit([{"op": "end", "add_min": -30}])
        self.assertEqual(self.seq.plan.options.end_utc, (end - timedelta(minutes=10)).strftime(f))
        with self.assertRaises(ConfigError):                                        # into the past
            self.seq.edit([{"op": "end", "add_min": -120}])
        with self.assertRaises(ConfigError):
            self.seq.edit([{"op": "end", "add_min": 20, "at": "dawn"}])
        dawn = end + timedelta(hours=8)
        self.seq.dawn_dusk = lambda tw="nautical": (end - timedelta(hours=3), dawn)
        self.seq.edit([{"op": "end", "at": "dawn"}])
        self.assertEqual(self.seq.plan.options.end_utc, dawn.strftime(f))
        with self.assertRaises(ConfigError):
            self.seq.edit([{"op": "end", "at": "noon"}])

    def test_item84_end_moved_while_running_keeps_the_run_going(self):
        """The run reads the new end at once: an end a few seconds away, extended, does not stop the plan."""
        from datetime import datetime, timedelta, timezone
        soon = (datetime.now(timezone.utc) + timedelta(seconds=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.seq.set_plan({"options": {"guide": False, "end_utc": soon}, "targets": [
            {"name": "A", "rows": [row(None, 30, 0.3)]}]})
        self.seq.start()
        wait(lambda: self.seq.state == "running" and self.seq.plan.targets[0].rows[0].done >= 1, what="A's first frame")
        self.seq.edit([{"op": "end", "add_min": 10}])
        wait(lambda: self.seq.state == "done", 60, what="the plan")
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 30)               # all frames: the old end did not stop it

    def test_item84_start_earlier_dusk_and_refused_once_running(self):
        from datetime import datetime, timedelta, timezone
        f = "%Y-%m-%dT%H:%M:%SZ"
        start = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=2)
        self.seq.set_plan({"options": {"guide": False, "start_utc": start.strftime(f)}, "targets": [
            {"name": "A", "rows": [row(None, 2, 0.2)]}]})
        self.seq.edit([{"op": "start", "earlier_min": 30}])
        self.assertEqual(self.seq.plan.options.start_utc, (start - timedelta(minutes=30)).strftime(f))
        dusk = start - timedelta(hours=1)
        self.seq.dawn_dusk = lambda tw="nautical": (dusk, dusk + timedelta(hours=10))
        self.seq.edit([{"op": "start", "at": "dusk"}])
        self.assertEqual(self.seq.plan.options.start_utc, dusk.strftime(f))
        self.seq.start()                                                           # waits for its start...
        wait(lambda: self.seq.state == "waiting", what="waiting")
        past = (datetime.now(timezone.utc) - timedelta(minutes=1)).strftime(f)
        self.seq.edit([{"op": "start", "start_utc": past}])                        # ...moved to now: starts at once
        wait(lambda: self.seq.state == "done", 60, what="the plan")
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 2)
        self.seq.state = "running"
        with self.assertRaises(ConfigError):
            self.seq.edit([{"op": "start", "earlier_min": 10}])
        self.seq.state = "done"

    def test_skipping_the_target_in_hand_ends_it_after_the_frame(self):
        self.seq.set_plan({"options": {"guide": False}, "targets": [
            {"name": "A", "rows": [row(None, 40, 0.3)]}, {"name": "B", "rows": [row(None, 1)]}]})
        self.seq.start()
        wait(lambda: self.seq.state == "running" and self.seq.plan.targets[0].rows[0].done >= 1, what="A's first frame")
        self.seq.edit([{"op": "enabled", "index": 0, "enabled": False}])
        wait(lambda: self.seq.state == "done", 60, what="the plan")
        a, b = self.seq.plan.targets
        self.assertLess(a.rows[0].done, 40)                        # stopped early, frames kept
        self.assertGreaterEqual(a.rows[0].done, 1)
        self.assertEqual(b.rows[0].done, 1)                        # and the plan went on
        self.assertTrue(any("skipped by you" in e["text"] for e in self.seq.log))

    def test_a_dry_run_shows_the_consequences_and_changes_nothing(self):
        up, low = self.coords(0.5), astro.precess_to_j2000(astro.ra_from_ha(astro.now(), 290.0, 6.0), -40.0, astro.now())
        self.seq.set_plan({"targets": [{"name": "up", "ra_hours": up[0], "dec_deg": up[1], "rows": [row(None, 10, 60)]},
                                       {"name": "low", "ra_hours": low[0], "dec_deg": low[1], "rows": [row(None, 1, 60)]}]})
        before = self.seq.status()["plan"]
        r = self.seq.edit([{"op": "move", "index": 1, "to": 0}], dry_run=True)
        self.assertEqual([t["name"] for t in r["plan"]["targets"]], ["low", "up"])
        self.assertEqual(self.seq.status()["plan"], before)        # nothing changed
        low_row = next(t for t in r["projection"]["targets"] if t["name"] == "low")
        self.assertTrue(any("below" in w for w in low_row["warnings"]), low_row)
        up_row = next(t for t in r["projection"]["targets"] if t["name"] == "up")
        self.assertEqual(up_row["start_utc"], low_row["end_utc"])  # its new turn: after "low"
        with self.assertRaises(ConfigError):
            self.seq.edit([{"op": "delete", "index": 0}, {"op": "delete", "index": 0}], dry_run=True)   # nothing left

    def test_skips_a_target_that_is_too_low(self):
        low = astro.precess_to_j2000(astro.ra_from_ha(astro.now(), 290.0, 6.0), -40.0, astro.now())
        self.seq.set_plan({"options": {"guide": False, "end_action": "tracking_off"},
                           "targets": [{"name": "low", "ra_hours": low[0], "dec_deg": low[1], "rows": [row(None, 1)]},
                                       {"name": "here", "rows": [row(None, 1)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual(self.seq.status()["frames_left"], 1)
        self.assertTrue(any("low: not now" in e["text"] for e in self.seq.log))
        self.assertTrue(self.srv.mount("TELESCOPE_TRACK_STATE").values["TRACK_OFF"])   # the end action ran

    def test_the_plans_end_time_mid_target_finishes_it_and_runs_the_end_action(self):
        # A plan reaching its end time between frames used to end "stopped by request" and
        # be left tracking instead of parking
        from datetime import datetime, timedelta, timezone
        end = (datetime.now(timezone.utc) + timedelta(seconds=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.seq.set_plan({"options": {"guide": False, "end_action": "tracking_off", "end_utc": end},
                           "targets": [{"name": "here", "rows": [row(None, 200, 0.2)]},
                                       {"name": "next", "rows": [row(None, 5)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertGreater(self.seq.plan.targets[0].rows[0].done, 0)
        self.assertGreater(self.seq.status()["frames_left"], 0)
        self.assertEqual(self.seq.plan.targets[1].rows[0].done, 0)
        self.assertTrue(self.srv.mount("TELESCOPE_TRACK_STATE").values["TRACK_OFF"])   # the end action ran

    def test_validation(self):
        with self.assertRaises(ConfigError):
            self.seq.set_plan({"targets": [{"name": "x", "ra_hours": 5.0, "rows": []}]})   # RA without Dec
        with self.assertRaises(ConfigError):
            self.seq.set_plan({"targets": [{"name": "x", "rows": [row(1, 0)]}]})
        self.seq.set_plan({"targets": [{"name": "x", "rows": [row(1, 1, done=1)]}]})
        with self.assertRaises(DeviceError):
            self.seq.start()   # nothing left

    def test_import_asiair_plan(self):
        data = [{"plan_name": "Old plan", "enable": True, "start_guide": True, "mount_go_home": True,
                 "close_cooler": True, "targets": [
                     {"target_name": "M 42", "target_coord": [5.588, -5.39], "enable": True, "group_by_slot": False,
                      "seqs": [{"type": "light", "filter": 0, "exp": 120.0, "gain": -10000, "bin": 1, "repeat": 30,
                                "lapsed": 12, "enable": True},
                               {"type": "light", "filter": 2, "exp": 300.0, "gain": 100, "bin": 2, "repeat": 10,
                                "lapsed": 0, "enable": True}]}]}]
        p = import_asiair(data)
        self.assertEqual(p.name, "Old plan")
        t = p.targets[0]
        self.assertEqual((t.name, t.ra_hours, t.dec_deg, t.interleave), ("M 42", 5.588, -5.39, True))
        self.assertEqual([(r.filter, r.exposure_s, r.count, r.done, r.gain, r.binning) for r in t.rows],
                         [(1, 120.0, 30, 12, None, 1), (3, 300.0, 10, 0, 100, 2)])
        self.assertEqual((p.options.end_action, p.options.cooler_off_at_end, p.options.guide), ("park", True, True))
        self.seq.import_plan(data)
        self.assertEqual(self.seq.status()["frames_left"], 28)


    def test_a_spectrum_target_through_spectrakit(self):
        """A spectrum target is prepared by spectrakit (centred, star to the edge, exposure from a test
        frame), the night's reference star goes first, there is no dithering and no guiding for short frames,
        each is stacked when done, and neither goes to picture processing."""
        from unittest import mock
        from spectrakit import host as skhost
        prepared, stacked, finished = [], [], []

        def prepare(h, name, ra, dec, seconds, **kw):
            prepared.append((name, round(ra, 3), seconds, h.slot))
            return skhost.Prepared(0.2 if "reference" in name else 0.07, [3700, 1100], [3700, 1100], -1, -0.08,
                                   0.6, [700, 2100], True, False)
        a = self.coords(0.5)
        ref = {"name": "Vega", "ra_hours": a[0], "dec_deg": a[1], "mag": 0.03, "type": "A0V", "alt_deg": 60, "az_deg": 280}
        self.seq.on_spectrum_done = lambda target, group: stacked.append((target, group))
        self.seq.on_finished = finished.append
        self.centerer.status = lambda: {"available": True}
        self.seq.set_plan({"options": {"dither_every": 1, "reference_frames": 2},
                           "targets": [{"name": "Betelgeuse", "ra_hours": a[0], "dec_deg": a[1], "spectrum": True,
                                        "rows": [row(3, 3, 1.0)]}]})
        with mock.patch("spectrakit.host.prepare", prepare), mock.patch("spectrakit.reference.choose", return_value=ref):
            self.seq.start(wait=True)
        self.assertEqual(self.seq.state, "done", self.seq.error)
        self.assertEqual([p[0] for p in prepared], ["Vega reference", "Betelgeuse"])
        self.assertEqual([p[3] for p in prepared], [3, 3])                 # the grating slot of the plan's row
        t = self.seq.plan.targets[0]
        self.assertEqual((t.rows[0].exposure_s, t.rows[0].done), (0.07, 3))  # the test frame set the exposure
        self.assertEqual(len(self.seq.plan.targets), 1)                    # the reference is not added to the plan
        self.assertEqual(stacked, [("Vega reference", "Spectra reference"), ("Betelgeuse", "")])
        self.assertNotIn("dither", self.guide.calls)
        self.assertNotIn("guide", self.guide.calls)                        # 0.07 s frames: no guiding
        self.assertEqual(finished, [])                                     # spectra are not pictures to process
        refs = list((self.f.tmp / "data").rglob("Light_Vega reference_*.fit"))
        self.assertEqual(len(refs), 2)
        self.assertIn("Spectra reference", str(refs[0]))
        self.assertTrue(any("reference star: Vega" in e["text"] for e in self.seq.log))

    def test_a_spectrum_target_without_coordinates_or_grating_is_refused_or_skipped(self):
        with self.assertRaises(ConfigError):
            self.seq.set_plan({"targets": [{"name": "x", "spectrum": True, "rows": [row(None, 1)]}]})
        a = self.coords(0.5)
        self.centerer.status = lambda: {"available": True}
        self.seq.set_plan({"options": {"guide": False, "spectrum_reference": False},
                           "targets": [{"name": "S", "ra_hours": a[0], "dec_deg": a[1], "spectrum": True,
                                        "rows": [row(None, 1)]}]})
        self.seq.start(wait=True)
        self.assertEqual(self.seq.plan.targets[0].rows[0].done, 0)
        self.assertTrue(any("no grating" in e["text"] for e in self.seq.log), self.seq.log)

    def test_redate_last_nights_plan_to_tonight(self):
        """Last night's approved plan, loaded again, ends at once with its old times; re-dated,
        every time moves by whole days and the frames still owed carry on (or the full counts, if asked)."""
        from datetime import datetime, timezone
        self.seq.set_plan({"name": "pier1 24 Nov", "options": {"start_utc": "2026-11-24T22:30:00Z",
                                                              "end_utc": "2026-11-25T10:35:00Z"},
                           "targets": [{"name": "A", "ra_hours": 1.0, "dec_deg": 40.0, "end_utc": "2026-11-25T01:00:00Z",
                                        "rows": [{"kind": "light", "count": 10, "exposure_s": 300, "done": 4}]}]})
        now = datetime(2026, 11, 25, 19, 0, tzinfo=timezone.utc)
        dry = self.seq.redate(dry_run=True, now=now)
        self.assertEqual(dry["days"], 1)
        self.assertEqual(self.seq.plan.options.end_utc, "2026-11-25T10:35:00Z")     # a dry run changes nothing
        out = self.seq.redate(now=now)
        self.assertEqual(self.seq.plan.options.start_utc, "2026-11-25T22:30:00Z")
        self.assertEqual(self.seq.plan.options.end_utc, "2026-11-26T10:35:00Z")
        self.assertEqual(self.seq.plan.targets[0].end_utc, "2026-11-26T01:00:00Z")
        self.assertEqual(out["after"]["frames_left"], 6)
        full = self.seq.redate(days=0, reset_counts=True, now=now)
        self.assertEqual(full["after"]["frames_left"], 10)
        with self.assertRaises(Exception):
            self.seq.redate(days=60, now=now)

if __name__ == "__main__":
    unittest.main()


class NightReportSkyTests(unittest.TestCase):
    """The night report lists the sky readings taken between targets."""

    def test_the_report_lists_sky_readings(self):
        from zoneinfo import ZoneInfo
        from acave_api import nightreport
        tz = ZoneInfo("America/New_York")
        p = {"state": "done", "started_utc": "2026-12-03T00:00:00Z", "finished_utc": "2026-12-03T05:00:00Z",
             "plan": {"name": "night", "targets": []},
             "sky_readings": [{"utc": "2026-12-03T01:00:00Z", "sqm": 21.31, "error": 0.04, "bortle": 4, "stars": 150,
                               "transparency": "clear"},
                              {"utc": "2026-12-03T02:00:00Z", "sqm": None, "problem": "the Go To was refused"}]}
        r = nightreport.build(p, [], [], tz, "pier1")
        self.assertEqual(len(r["sky"]), 2)
        html = nightreport.page(r, tz)
        self.assertIn("Sky readings", html)
        self.assertIn("SQM 21.31", html)
        self.assertIn("the Go To was refused", html)
