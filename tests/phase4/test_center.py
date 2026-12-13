"""Plate solve and centre: go, solve, sync, go again; solve-only; cancel; no-sync fallback."""

from __future__ import annotations

import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import astro
from acave_api.camera import CameraService
from acave_api.center import CenterService
from acave_devices.errors import DeviceError
from fake_rig import CAM, FakeRigServer
from helpers import MountFixture, wait


def to_j2000(ra_now: float, dec_now: float) -> tuple[float, float]:
    """Invert the precession numerically (the solver reports J2000)."""
    r, d = ra_now, dec_now
    for _ in range(4):
        pr, pd = astro.precess_from_j2000(r, d, astro.now())
        r, d = r - ((pr - ra_now + 12) % 24 - 12), d - (pd - dec_now)
    return r % 24, d


class CenterTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"pointing_error": (0.02, -0.4), "dec": 30.0}, server_cls=FakeRigServer)
        self.f.cfg.data_dir, self.f.cfg.camera.min_free_mb = self.f.tmp / "data", 0
        self.srv = self.f.server
        self.cam = CameraService(self.f.hub, self.f.cfg)
        self.solved: list[Path] = []
        self.c = CenterService(self.f.cfg, self.f.mount, self.cam, solver=self.solver)
        self.c.update_settings({"exposure_s": 0.05, "tolerance_arcmin": 1.0})
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="camera")
        self.f.mount.unpark()

    def tearDown(self):
        self.f.close()

    def solver(self, path, ra_deg, dec_deg, radius):
        self.assertTrue(path.exists())          # the frame is on disk while solving...
        self.solved.append(path)
        eod = self.srv.mount("EQUATORIAL_EOD_COORD").values
        ra, dec = to_j2000(eod["RA"] + self.srv.pointing_error[0], eod["DEC"] + self.srv.pointing_error[1])
        return {"ra_deg": ra * 15, "dec_deg": dec, "scale_arcsec_px": 1.1, "rotation_deg": 12.0,
                "ra_hms": "", "dec_dms": ""}

    def test_solve_for_alignment_times_the_frame(self):
        import time as _time

        from acave_api import fits
        seen = {}

        def solver(path, ra_deg, dec_deg, radius):
            seen["date"] = fits.header(path).get("DATE-OBS")
            return self.solver(path, ra_deg, dec_deg, radius)
        self.c.solver = solver
        before = _time.time()
        sol, t_mid = self.c.solve_for_alignment()
        self.assertIn("ra_deg", sol)
        self.assertLessEqual(before - 5, t_mid)
        self.assertLessEqual(t_mid, _time.time())
        self.assertFalse(self.solved[-1].exists())     # the frame is removed afterwards

    def target(self):
        t = self.f.mount.calibration_target()
        return to_j2000(t["ra_hours"], 20.0)

    def test_centres_with_a_sync(self):
        ra, dec = self.target()
        run = self.c.center(ra, dec, "test target", confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual(len(run.tries), 2)                  # 24' off, sync, then centred
        self.assertGreater(run.tries[0]["error_arcmin"], 20)
        self.assertLess(run.tries[-1]["error_arcmin"], 1.0)
        self.assertEqual(len(self.srv.syncs), 1)
        self.assertTrue(all(not p.exists() for p in self.solved))  # ...and deleted afterwards
        self.assertTrue(self.srv.mount("ON_COORD_SET").values["TRACK"])  # back to normal gotos

    def test_without_sync_aims_off(self):
        ra, dec = self.target()
        del self.srv.world.devices["ZWO AM5"]["ON_COORD_SET"]
        self.f.hub.call(lambda c: c.stream.props.pop(("ZWO AM5", "ON_COORD_SET"), None))
        run = self.c.center(ra, dec, "no sync", confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual(self.srv.syncs, [])

    def test_gives_up_after_max_tries(self):
        self.c.update_settings({"max_tries": 1})
        ra, dec = self.target()
        run = self.c.center(ra, dec, "x", confirm=True, wait=True)
        self.assertEqual(run.state, "failed")
        self.assertIn("after 1 tries", run.error)

    def test_needs_confirmation_and_solve_here(self):
        with self.assertRaises(DeviceError):
            self.c.center(1.0, 20.0)
        run = self.c.solve_here(wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertGreater(run.result["mount_error_arcmin"], 20)   # the mount's own idea is 24' off
        self.assertEqual(self.srv.syncs, [])                         # solving alone moves nothing


class FakeWheel:
    def __init__(self, names, slot):
        self.names, self.slot, self.moves = names, slot, []

    def status(self):
        return {"device": "EFW", "connected": True, "names": self.names, "slot": self.slot,
                "filter": self.names[self.slot - 1]}

    def set_slot(self, slot):
        self.moves.append(slot)
        self.slot = slot

    def wait_for(self, slot, timeout_s=60.0):
        assert self.slot == slot


class SolveFilter(unittest.TestCase):
    def test_picks_a_broadband_slot(self):
        from acave_api.center import solve_slot
        self.assertEqual(solve_slot(["LPro", "AntT", "Slot 3", "Slot 4", "Raw"], "auto"), 5)
        self.assertEqual(solve_slot(["Ha", "OIII", "L", "R"], "auto"), 3)
        self.assertEqual(solve_slot(["UV/IR Cut", "Ha"], "auto"), 1)
        self.assertIsNone(solve_slot(["Ha", "OIII", "SII"], "auto"))   # nothing broadband: leave it
        self.assertEqual(solve_slot(["LPro", "AntT", "Raw"], "lpro"), 1)
        self.assertIsNone(solve_slot(["Raw"], ""))
        wheel = ["LPro", "AntT", "UV/IR", "Dark", "Raw"]          # a five-slot wheel
        self.assertEqual(solve_slot(wheel, "auto", 5), 5)         # Raw is in and broadband: no swap (focus stays)
        self.assertEqual(solve_slot(wheel, "auto", 3), 3)         # UV/IR in: kept
        self.assertEqual(solve_slot(wheel, "auto", 1), 3)         # the LPro slot (narrowband-ish) in: the first broadband
        self.assertEqual(solve_slot(wheel, "auto", 4), 3)         # the dark slot: a broadband one


class CenterWithWheel(CenterTests):
    """Solve frames go through the broadband filter; the imaging filter is back afterwards."""

    def setUp(self):
        super().setUp()
        self.wheel = FakeWheel(["LPro", "AntT", "Slot 3", "Slot 4", "Raw"], 2)
        self.c.wheel = self.wheel
        self.seen_slots = []
        inner = self.solver

        def solver(path, ra_deg, dec_deg, radius):
            self.seen_slots.append(self.wheel.slot)
            return inner(path, ra_deg, dec_deg, radius)
        self.c.solver = solver

    def test_solve_here_uses_raw_then_puts_the_filter_back(self):
        run = self.c.solve_here(wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual(self.seen_slots, [5])
        self.assertEqual(self.wheel.slot, 2)
        self.assertEqual(self.wheel.moves, [5, 2])

    def test_solve_for_alignment_keeps_raw_until_restored(self):
        self.c.solve_for_alignment()
        self.c.solve_for_alignment()
        self.assertEqual(self.wheel.moves, [5])   # one switch for the whole run
        self.c.restore_filter()
        self.assertEqual(self.wheel.slot, 2)

    def test_off_leaves_the_filter(self):
        self.c.update_settings({"solve_filter": ""})
        self.c.solve_here(wait=True)
        self.assertEqual(self.wheel.moves, [])


if __name__ == "__main__":
    unittest.main()
