"""Sky brightness (acave_sqm and its AstroCave host): the ASTAP star database read directly, the photometry on
synthetic star fields of known brightness, and the host's refusals (daylight, a low telescope, no baseline)."""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_api import stars
from acave_api.sky import SiteQuality
from acave_api.sqm_host import SqmService, conditions
from acave_sqm import AstapCatalog, measure_frame, sqm_to_bortle
from acave_sqm.catalog import RING_COUNTS, read_tile, ring_dec, ring_of


def write_tile(path: Path, stars_: list[tuple[float, float, float]]) -> None:
    """A .1476 tile in ASTAP's format (stars brightest first), for the reader to read back."""
    out = bytearray(b"GAIA DR3 test tile. Magnitude is BP".ljust(110))
    last = None
    for ra, dec, mag in sorted(stars_, key=lambda s: s[2]):
        d = int(round((dec + 90.0) / 180.0 * 2 ** 24))
        hi, m = (d >> 16) & 255, int(round(mag * 10)) + 16
        if (hi, m) != last:
            out += bytes([255, 255, 255, hi, m])
            last = (hi, m)
        r = int(round(ra / 360.0 * 2 ** 24)) % 2 ** 24
        out += bytes([r & 255, (r >> 8) & 255, (r >> 16) & 255, d & 255, (d >> 8) & 255])
    path.write_bytes(bytes(out))


class CatalogTests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(sum(RING_COUNTS), 1476)
        self.assertEqual(ring_of(-90), 1)
        self.assertEqual(ring_of(90), 36)
        lo, hi = ring_dec(15)
        self.assertAlmostEqual((lo + hi) / 2, -18.0, places=1)   # checked on the real d50_1501 tile

    def test_round_trip_and_cone(self):
        with tempfile.TemporaryDirectory() as d:
            k = ring_of(43.0)
            n = RING_COUNTS[k - 1]
            j = int(120.0 // (360.0 / n)) + 1
            pts = [(120.0, 43.0, 9.3), (120.2, 43.1, 11.0), (121.5, 43.0, 12.5), (130.0, 43.0, 8.0)]
            write_tile(Path(d) / f"d50_{k:02d}{j:02d}.1476", pts)
            got = read_tile(Path(d) / f"d50_{k:02d}{j:02d}.1476")
            self.assertEqual(len(got), 4)
            self.assertAlmostEqual(got[0][2], 8.0)
            self.assertTrue(np.allclose(sorted(got[:, 2]), [8.0, 9.3, 11.0, 12.5]))
            self.assertEqual(AstapCatalog(d).prefix, "d50")   # the installed database is found by its files
            c = AstapCatalog(d, "d50").cone(120.0, 43.0, 0.5, 12.0)
            self.assertEqual(sorted(round(m, 1) for m in c[:, 2]), [9.3, 11.0])
            self.assertTrue(np.all(np.abs(c[:, 1] - 43.0) < 0.2))


def field(sqm_true=21.0, zp=20.0, t=30.0, scale=2.0, n=60, seed=3, flip=False, w=900, h=700):
    """A star field whose sky is ``sqm_true`` and whose stars follow ``zp``, with catalogue and solution."""
    rng = np.random.default_rng(seed)
    sky = 10 ** (-0.4 * (sqm_true - zp)) * t * scale ** 2
    img = rng.normal(sky, math.sqrt(sky) + 3, (h, w)).astype(np.float32)
    ra0, dec0 = 120.0, 43.0
    s = scale / 3600.0
    cd = np.array([[-s, 0.0], [0.0, s]])
    cat = []
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(n):
        x, y = rng.uniform(40, w - 40), rng.uniform(40, h - 40)
        mag = rng.uniform(9.0, 13.5)
        flux = 10 ** (-0.4 * (mag - zp)) * t
        sig = 1.6
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))
        img += (flux * g / g.sum()).astype(np.float32)
        dx, dy = x - (w - 1) / 2, y - (h - 1) / 2
        if flip:
            dy = -dy
        xi, eta = cd @ np.array([dx, dy])
        # inverse gnomonic about (ra0, dec0)
        a0, d0 = math.radians(ra0), math.radians(dec0)
        xr, er = math.radians(xi), math.radians(eta)
        rho = math.hypot(xr, er)
        c = math.atan(rho)
        dec = math.asin(math.cos(c) * math.sin(d0) + (er * math.sin(c) * math.cos(d0) / rho if rho else 0))
        ra = a0 + math.atan2(xr * math.sin(c), rho * math.cos(d0) * math.cos(c) - er * math.sin(d0) * math.sin(c))
        cat.append((math.degrees(ra) % 360, math.degrees(dec), mag))
    sol = {"ra_deg": ra0, "dec_deg": dec0, "scale_arcsec_px": scale, "rotation_deg": 0.0, "cd": cd.ravel().tolist()}
    return img, sol, np.array(cat)


class FakeCatalog:
    def __init__(self, cat):
        self.cat = cat

    def cone(self, ra, dec, radius, mag_max=16.0):
        return self.cat[self.cat[:, 2] <= mag_max]


DETECT = lambda a, full: stars.detect(a, full, max_stars=400, min_snr=10)   # noqa: E731


class MeasureTests(unittest.TestCase):
    def test_known_sky(self):
        img, sol, cat = field(sqm_true=21.0)
        r = measure_frame(img, 30.0, sol, FakeCatalog(cat), detect=DETECT)
        self.assertAlmostEqual(r["sqm"], 21.0, delta=0.05)
        self.assertAlmostEqual(r["zp"], 20.0, delta=0.05)
        self.assertEqual(r["bortle"], 4)
        self.assertGreaterEqual(r["stars"], 30)
        self.assertGreaterEqual(r["error"], 0.1)

    def test_rows_upside_down_and_pedestal(self):
        img, sol, cat = field(sqm_true=19.8, flip=True, seed=5)
        r = measure_frame(img + 500.0, 30.0, sol, FakeCatalog(cat), pedestal=500.0, detect=DETECT)
        self.assertAlmostEqual(r["sqm"], 19.8, delta=0.05)

    def test_without_cd_both_parities(self):
        img, sol, cat = field(sqm_true=20.5, seed=7)
        sol = {k: v for k, v in sol.items() if k != "cd"}
        r = measure_frame(img, 30.0, sol, FakeCatalog(cat), detect=DETECT)
        self.assertAlmostEqual(r["sqm"], 20.5, delta=0.05)

    def test_colour_frame(self):
        img, sol, cat = field(sqm_true=21.3, scale=2.0, seed=9)
        big = np.repeat(np.repeat(img / 4.0, 2, 0), 2, 1)   # each grey pixel spread over a 2x2 Bayer cell
        sol2 = dict(sol, scale_arcsec_px=1.0, cd=(np.array(sol["cd"]) / 2).tolist())
        r = measure_frame(big, 30.0, sol2, FakeCatalog(cat), bayer="RGGB", detect=DETECT)
        self.assertAlmostEqual(r["sqm"], 21.3, delta=0.06)
        self.assertIn("colour sensor", r["notes"][0])

    def test_refusals(self):
        img, sol, cat = field()
        with self.assertRaisesRegex(ValueError, "at or below zero"):
            measure_frame(img, 30.0, sol, FakeCatalog(cat), pedestal=1e6, detect=DETECT)
        with self.assertRaisesRegex(ValueError, "catalogue stars"):
            measure_frame(img, 30.0, sol, FakeCatalog(cat[:3]), detect=DETECT)
        wrong = dict(sol, ra_deg=sol["ra_deg"] + 1.0)
        with self.assertRaisesRegex(ValueError, "matched|catalogue stars"):
            measure_frame(img, 30.0, wrong, FakeCatalog(cat), detect=DETECT)

    def test_bortle(self):
        self.assertEqual([sqm_to_bortle(v) for v in (22.0, 21.9, 21.7, 21.6, 20.0, 19.0, 18.5, 18.0, 17.0)],
                         [1, 2, 3, 4, 5, 6, 7, 8, 9])


class Cfg:
    def __init__(self, d):
        self.state_dir = Path(d)


class Mount:
    def __init__(self, alt):
        self.alt = alt

    def status(self):
        return {"position": {"alt_deg": self.alt, "ra_hours": 8.0, "dec_deg": 43.0}}


class HostTests(unittest.TestCase):
    def test_conditions(self):
        noon = datetime(2026, 6, 21, 17, 0, tzinfo=timezone.utc)   # midday in the eastern US
        c = conditions(43.0, 360 - 75.0, noon, 80.0)
        self.assertTrue(any("Sun" in p for p in c["problems"]))
        night = datetime(2026, 1, 15, 6, 0, tzinfo=timezone.utc)   # 1 am local in January
        c = conditions(43.0, 360 - 75.0, night, 80.0)
        self.assertFalse(any("Sun" in p for p in c["problems"]))

    def test_refusals_and_use(self):
        with tempfile.TemporaryDirectory() as d:
            q = SiteQuality(Path(d))
            svc = SqmService(Cfg(d), Mount(35.0), None, None, None, q, lambda: (43.0, 285.0))
            with self.assertRaisesRegex(Exception, "points 35 deg up|Sun"):
                svc.measure(force=True)
            with self.assertRaisesRegex(Exception, "cap on"):
                svc.baseline(confirm_cap=False)
            with self.assertRaisesRegex(Exception, "no measurement"):
                svc.use_last()
            svc.last = {"sqm": 20.81, "error": 0.12, "stars": 120, "utc": "2026-11-15T03:00:00Z",
                        "conditions": {"scope_alt_deg": 82.0}}
            r = svc.use_last()
            self.assertEqual((r["sqm"], r["bortle"], r["source"]), (20.81, 4, "measured"))
            self.assertIn("120 stars", r["note"])
            svc.update_settings({"exposure_s": 20})
            self.assertEqual(SqmService(Cfg(d), Mount(80.0), None, None, None, q, lambda: (43.0, 285.0)).settings.exposure_s, 20)
            with self.assertRaises(Exception):
                svc.update_settings({"exposure_s": 0})


if __name__ == "__main__":
    unittest.main()


class Wheel:
    def __init__(self, names, slot=1):
        self.names, self.slot, self.moves = names, slot, []

    def status(self):
        return {"device": "EFW", "connected": True, "names": self.names, "slot": self.slot,
                "filter": self.names[self.slot - 1]}

    def set_slot(self, s):
        self.moves.append(s)
        self.slot = s

    def wait_for(self, s):
        pass


class Center:
    def __init__(self, wheel):
        self.wheel = wheel


class DarkSlotAndCloudTests(unittest.TestCase):
    def test_transparency(self):
        from acave_api.sqm_host import transparency
        self.assertEqual(transparency(19.9, [19.9])["state"], "unknown")
        hist = [19.84, 19.93, 19.93, 19.87, 19.84, 19.94, 19.95, 19.85]   # M 33, a clear night
        self.assertEqual(transparency(19.88, hist)["state"], "clear")
        low = transparency(17.34, hist)    # the 02:20 frame: a passing cloud
        self.assertEqual(low["state"], "low")
        self.assertGreater(low["drop_mag"], 2.5)

    def test_dark_slot_needs_no_cap(self):
        with tempfile.TemporaryDirectory() as d:
            w = Wheel(["L", "UV/IR", "Ha", "Dark", "Raw"], slot=3)
            svc = SqmService(Cfg(d), Mount(80.0), None, Center(w), None, SiteQuality(Path(d)), lambda: (43.0, 285.0))
            self.assertEqual(svc.dark_slot(), 4)
            run = svc.baseline(confirm_cap=False)   # no confirmation needed: the wheel closes the camera
            self.assertEqual(run["kind"], "baseline")
            for _ in range(100):
                if svc.run.state != "running":
                    break
                import time
                time.sleep(0.02)
            self.assertEqual(w.moves[:1], [4])        # to the dark slot first
            self.assertEqual(w.slot, 3)               # and back to the filter that was in
            self.assertEqual(svc.status()["dark_slot"], 4)
            self.assertIsNone(SqmService(Cfg(d), Mount(80.0), None, Center(Wheel(["L", "R", "G", "B"])), None,
                                         SiteQuality(Path(d)), lambda: (43.0, 285.0)).dark_slot())

    def test_use_refuses_cloudy(self):
        with tempfile.TemporaryDirectory() as d:
            svc = SqmService(Cfg(d), Mount(80.0), None, None, None, SiteQuality(Path(d)), lambda: (43.0, 285.0))
            svc.last = {"sqm": 18.27, "error": 0.1, "stars": 380, "utc": "2026-11-02T07:20:00Z",
                        "conditions": {"scope_alt_deg": 71.0}, "transparency": {"state": "low"}}
            with self.assertRaisesRegex(Exception, "cloud"):
                svc.use_last()


class EdgeTrimTests(unittest.TestCase):
    def test_slightly_wider_master_fits(self):
        from acave_api.calib import mismatch
        frame = {"camera": "ZWO ASI2600MC Pro", "width": 6240, "height": 4176, "binning": 1, "gain": 100.0,
                 "offset": 10.0, "bayer": "RGGB"}
        self.assertEqual(mismatch(dict(frame, width=6248), frame, "dark"), "")
        self.assertIn("width", mismatch(dict(frame, width=6280), frame, "dark"))
        self.assertIn("width", mismatch(dict(frame, width=6232), frame, "dark"))   # smaller never fits

    def test_apply_uses_the_top_left(self):
        from acave_api.calib import Calibration, Master
        with tempfile.TemporaryDirectory() as d:
            cal = Calibration(Path(d))
            dark = np.full((10, 18), 100.0, np.float32)
            dark[2, 3] = 900.0                                  # a hot pixel inside the frame's part
            m = Master(name="MasterDark_test.fit", kind="dark", frames=5, created_utc="2026-11-15T00:00:00Z",
                       info={"exposure_s": 180.0, "temp_c": -20.0, "width": 18, "height": 10})
            cal.choose = lambda frame, use=None: ({"dark": m}, [])
            cal._image = lambda name: dark
            raw = np.full((10, 12), 300.0, np.float32)
            hdr = {"NAXIS1": 12, "NAXIS2": 10, "EXPTIME": 180.0, "BAYERPAT": "RGGB"}
            img, info = cal.apply(raw, hdr)
            self.assertEqual(img.shape, (10, 12))
            self.assertAlmostEqual(float(np.median(img)), 200.0)
            self.assertTrue(any("top-left" in n for n in info["notes"]))


class BaselineFreshness(unittest.TestCase):
    """A scaled dark can make the sky read at or below zero, so a sky reading uses an exact-length
    dark only, else a baseline of the same settings that is recent (12 h) and within 3 C of the frame."""

    def test_old_or_warmer_baselines_are_retaken(self):
        import time as _t
        with tempfile.TemporaryDirectory() as d:
            svc = SqmService(Cfg(d), Mount(80.0), None, None, None, SiteQuality(Path(d)), lambda: (43.0, 285.0))
            now = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())
            old = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(_t.time() - 15 * 86400))
            hdr = {"CCD-TEMP": -20.0}
            self.assertTrue(svc._baseline_fresh({"utc": now, "temp_c": -19.0}, hdr))
            self.assertFalse(svc._baseline_fresh({"utc": old, "temp_c": -20.0}, hdr))    # a fortnight old
            self.assertFalse(svc._baseline_fresh({"utc": now, "temp_c": -10.0}, hdr))    # 10 C warmer
            self.assertFalse(svc._baseline_fresh({"utc": "", "temp_c": -20.0}, hdr))

    def test_the_measure_code_drops_a_scaled_dark(self):
        import inspect
        from acave_api import sqm_host
        src = inspect.getsource(sqm_host.SqmService._measure)
        self.assertIn('"dark scaled" in n', src)
        self.assertIn("_baseline_fresh", src)


class SolveRetryTests(unittest.TestCase):
    """A "plate solve failed: ASTAP did not finish within 120s" used to fail the
    reading. One retry on a 2x2-binned copy; its solution is turned back to the full frame's scale."""

    def svc(self, d, solver):
        from types import SimpleNamespace
        return SqmService(Cfg(d), Mount(80.0), None, SimpleNamespace(solver=solver), None, SiteQuality(Path(d)),
                          lambda: (43.0, 285.0))

    def test_a_timed_out_solve_is_tried_again_binned(self):
        from acave_api import fits
        from acave_api.sqm_host import SqmRun
        from acave_devices.errors import DeviceError
        seen = []
        def solver(path, ra, dec, r):
            hdr, img = fits.read_image(path)
            seen.append((img.shape, hdr.get("XPIXSZ"), hdr.get("FOCALLEN")))
            if len(seen) == 1:
                raise DeviceError("plate solve failed: ASTAP did not finish within 120s")
            return {"ra_deg": 10.0, "dec_deg": 43.0, "scale_arcsec_px": 2.4, "rotation_deg": 5.0, "cd": [2e-4, 0, 0, 2e-4]}
        with tempfile.TemporaryDirectory() as d:
            img = np.full((100, 120), 1000, np.uint16)
            path = Path(d) / "f.fits"
            fits.write_image(path, img)
            sol = self.svc(d, solver)._solve(SqmRun(), path, {"XPIXSZ": 3.76, "FOCALLEN": 250.0}, img, (150.0, 43.0))
            self.assertEqual(seen[0][0], (100, 120))
            self.assertEqual(seen[1][0], (50, 60))                 # the binned copy
            self.assertAlmostEqual(seen[1][1], 7.52)                # its pixels twice the size
            self.assertAlmostEqual(seen[1][2], 250.0)
            self.assertAlmostEqual(sol["scale_arcsec_px"], 1.2)     # back to the full frame's scale
            self.assertAlmostEqual(sol["cd"][0], 1e-4)
            self.assertEqual(sol["solved_binned"], 2)
            self.assertFalse(list(Path(d).glob("*-bin2.fits")))     # the copy is removed

    def test_both_failing_says_both(self):
        from acave_api.sqm_host import SqmRun
        from acave_devices.errors import DeviceError
        def solver(path, ra, dec, r):
            raise DeviceError("plate solve failed: no solution")
        with tempfile.TemporaryDirectory() as d:
            from acave_api import fits
            img = np.full((64, 64), 500, np.uint16)
            path = Path(d) / "f.fits"
            fits.write_image(path, img)
            with self.assertRaises(DeviceError) as e:
                self.svc(d, solver)._solve(SqmRun(), path, {}, img, (None, None))
            self.assertIn("binned 2x2 also", str(e.exception))

    def test_measure_now_waits_and_returns_the_result(self):
        from acave_api.sqm_host import SqmRun
        from acave_devices.errors import DeviceError
        with tempfile.TemporaryDirectory() as d:
            svc = self.svc(d, None)
            def fake_measure(force=False):
                svc.run = SqmRun(id="r1", kind="measure", state="done", result={"sqm": 21.3})
                return {"id": "r1"}
            svc.measure = fake_measure
            self.assertEqual(svc.measure_now(poll_s=0.01)["sqm"], 21.3)
            def failing(force=False):
                svc.run = SqmRun(id="r2", kind="measure", state="failed", error="the Sun is up")
                return {"id": "r2"}
            svc.measure = failing
            with self.assertRaises(DeviceError):
                svc.measure_now(poll_s=0.01)
