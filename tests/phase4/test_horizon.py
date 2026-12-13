"""Local horizon: profile maths, file import, Go To refusal, and the automatic scan."""

from __future__ import annotations

import json
import math
import unittest

import _path  # noqa: F401
from acave_api import astro
from acave_api.camera import CameraService
from acave_api.horizon import Horizon, HorizonScan, altitude_at, parse_horizon_text
from acave_devices.errors import ConfigError, DeviceError
from fake_rig import CAM, GCAM, FakeRigServer
from helpers import MountFixture, wait
from pathlib import Path

# the "trees" for the scan test: horizon altitude by azimuth
TREES = {0: 28.0, 90: 10.0, 180: 50.0, 270: 18.0}   # off the 5-degree steps


class TreeRig(FakeRigServer):
    """Frames show no stars where the mount points below the trees."""

    def _write_frame(self, d, path, secs):
        eod = self.mount("EQUATORIAL_EOD_COORD").values
        alt, az = astro.altaz(astro.hour_angle(astro.now(), 290.0, eod["RA"]), eod["DEC"], 40.0)
        near = min(TREES, key=lambda a: abs(((az - a + 540) % 360) - 180))
        self.no_stars = alt < TREES[near]
        super()._write_frame(d, path, secs)


class ProfileTests(unittest.TestCase):
    def test_smooth_curve_through_the_points_wrapping_north(self):
        pts = [[0, 25], [45, 30], [90, 18], [135, 12], [180, 15], [225, 22], [270, 35], [315, 28]]
        for az, alt in pts:
            self.assertAlmostEqual(altitude_at(pts, az), alt)                # passes through every point
        for a in range(0, 360, 1):                                             # never overshoots its neighbours
            prev = max(p for p in pts if p[0] <= a) if a >= pts[0][0] else pts[-1]
            nxt = next((p for p in pts if p[0] > a), pts[0])
            v = altitude_at(pts, a)
            self.assertGreaterEqual(v, min(prev[1], nxt[1]) - 1e-9)
            self.assertLessEqual(v, max(prev[1], nxt[1]) + 1e-9)
        self.assertAlmostEqual(altitude_at(pts, 359.999), altitude_at(pts, 0.001), places=2)   # no step at north
        # smooth: no corner at a point (the slopes either side of 45 deg agree)
        left = altitude_at(pts, 45) - altitude_at(pts, 44.9)
        right = altitude_at(pts, 45.1) - altitude_at(pts, 45)
        self.assertAlmostEqual(left, right, places=2)
        self.assertEqual(altitude_at([], 123), 0.0)
        self.assertEqual(altitude_at([[90, 12]], 300), 12)

    def test_parse_file(self):
        text = "# Stellarium style\nname = My site\n0 12.5\n90\t20\n180, 8\n270;15\n\n"
        self.assertEqual(parse_horizon_text(text), [[0.0, 12.5], [90.0, 20.0], [180.0, 8.0], [270.0, 15.0]])
        with self.assertRaises(ConfigError):
            parse_horizon_text("nothing here")


class HorizonTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"dec": 30.0}, server_cls=TreeRig)
        self.f.cfg.data_dir, self.f.cfg.camera.min_free_mb = self.f.tmp / "data", 0
        self.cam = CameraService(self.f.hub, self.f.cfg)
        self.h = Horizon(self.f.cfg)
        self.f.mount.horizon_alt = self.h.alt
        self.gcam = CameraService(self.f.hub, self.f.cfg, role="guide_camera")
        self.scan = HorizonScan(self.f.cfg, self.f.mount, self.cam, self.h, self.gcam)
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="camera")
        self.f.mount.unpark()

    def tearDown(self):
        self.f.close()

    def test_goto_behind_the_trees_is_refused(self):
        self.h.set([[0, 80], [359, 80]])   # a wall all around up to 80 deg
        ra, dec = astro.ra_from_ha(astro.now(), 290.0, 1.0), 30.0
        self.assertIn("local horizon", self.f.mount.describe_target(ra, dec)["problem"])
        with self.assertRaises(DeviceError):
            self.f.mount.goto(ra, dec, confirm=True)
        self.assertEqual(Horizon(self.f.cfg).points, [[0.0, 80.0], [359.0, 80.0]])   # kept on disk

    def test_measured_for_this_rig(self):
        """A drawn or borrowed line is not measured here; a scan is; the owner can say so."""
        self.assertFalse(self.h.measured_here())                          # no line
        self.h.set([[0, 20], [359, 20]], "drawn on the map")
        self.assertFalse(self.h.measured_here())
        self.assertFalse(self.h.status()["measured_here"])
        self.h.set_measured_here(True)
        self.assertTrue(Horizon(self.f.cfg).measured_here())           # kept on disk
        self.h.set_measured_here(None)
        self.assertFalse(self.h.measured_here())
        self.h.set([[0, 20], [359, 20]], "measured 2026-12-02T10:00:00Z")
        self.assertTrue(self.h.measured_here())

    def test_buffer_moves_the_line(self):
        """Polaris (alt 46) behind a hazy-night scan's 47.5 at az 0; a -15 % buffer clears it."""
        self.h.set([[0, 47.5], [180, 0.0], [359, 47.5]])
        ra, dec = astro.ra_from_ha(astro.now(), 290.0, 0.0), 89.0     # like Polaris: due north, alt 46 here (lat 45)
        self.assertIn("local horizon", self.f.mount.describe_target(ra, dec)["problem"] or "")
        self.h.set_buffer(-15)
        self.assertAlmostEqual(self.h.alt(0), 47.5 * 0.85)
        self.assertAlmostEqual(self.h.measured_alt(0), 47.5)
        self.assertEqual(self.h.alt(180), 0.0)                          # nothing there: stays 0
        self.assertNotIn("local horizon", self.f.mount.describe_target(ra, dec)["problem"] or "")
        self.h.set_buffer(15)
        self.assertAlmostEqual(self.h.alt(0), 47.5 * 1.15)
        for bad in (-15.1, 16, 100):
            with self.assertRaises(ConfigError):
                self.h.set_buffer(bad)
        self.h.set([[0, 40], [359, 40]], "edited")                       # a new line keeps the buffer
        self.assertEqual(Horizon(self.f.cfg).buffer_pct, 15.0)         # kept on disk
        self.assertAlmostEqual(self.h.to_measured(self.h.alt(0)), 40.0)

    def test_override_goes_anyway(self):
        self.h.set([[0, 80], [359, 80]])
        ra, dec = astro.ra_from_ha(astro.now(), 290.0, 1.0), 30.0
        d = self.f.mount.describe_target(ra, dec)
        self.assertTrue(d["horizon_only"])                 # only the trees: the page offers "Go To anyway"
        op = self.f.mount.goto(ra, dec, confirm=True, check_horizon=False, wait=True)
        self.assertEqual(op.state, "done", op.error)

    def test_not_while_an_autofocus_runs(self):
        self.scan.busy = lambda: "an autofocus is running"
        with self.assertRaises(DeviceError) as cm:
            self.scan.start({"az_step_deg": 90}, confirm=True)
        self.assertIn("autofocus", str(cm.exception))

    def test_under_the_pole_low_is_not_open_sky(self):
        """Due north measured at 50 deg (lower under the pole) must not be called open to 0."""
        self.fake_frames(5.0)                                       # clear everywhere it can look
        real_ha = self.scan._ha                                      # noqa: SLF001
        self.scan._ha = lambda alt, az: 11.0 if az == 0 and alt < 40 else real_ha(alt, az)   # noqa: SLF001
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 60, "alt_step_deg": 5, "camera": "main"},
                              confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertIn(0.0, run.skipped)                              # not measured: filled in from its neighbours
        self.assertNotIn(0.0, [a for a, _ in run.found])

    def test_scan_measures_the_trees(self):
        with self.assertRaises(DeviceError):
            self.scan.start({"az_step_deg": 90})   # needs confirming
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "exposure_s": 0.05,
                               "min_stars": 4}, confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        got = dict((int(a), h) for a, h in run.found)
        self.assertEqual((got[90], got[180]), (0.0, 40.0))        # open from the lowest Go To; trees above 40
        self.assertAlmostEqual(got[270], 18.0, delta=0.5)          # pinned between the 15 and 20 deg frames
        self.assertTrue(any(s[1] not in (15, 20) for s in run.samples if s[0] == 270))   # frames in the gap
        self.assertEqual(run.skipped, [0.0])   # due north, low: under the pole (awkward pose), not measured
        self.assertFalse(any(sample[0] == 0 for sample in run.samples))
        self.assertEqual(run.camera, "guide camera")                 # the wide field is preferred
        self.assertGreater(self.f.server.frames[GCAM], 0)
        self.assertEqual(self.f.server.frames[CAM], 0)
        self.scan.main_field_deg = lambda: 0.4                            # main camera: 0.4 deg tall
        self.assertEqual(self.scan.margin(), 0.2)                          # auto: half of it
        raw = dict((a, h) for a, h in run.found)
        self.scan.apply()
        self.assertEqual(len(self.h.points), 3)
        for az, alt in self.h.points:                                      # raised by the margin where blocked
            self.assertAlmostEqual(alt, raw[az] + 0.2 if raw[az] > 0 else raw[az])
        self.assertIn("+0.2 deg margin", self.h.source)
        self.assertFalse(self.f.server.mount("TELESCOPE_TRACK_STATE").values["TRACK_ON"])   # left not tracking
        # every frame kept under the site's name and the scan's time, with what it showed in its header
        kept = sorted(self.scan.folder.glob("*.fits"))
        self.assertEqual(self.scan.folder.parent.parent.name, "SkylineScan")
        self.assertEqual(len(kept), len(run.samples))
        from acave_api import fits
        h = fits.header(kept[-1])
        self.assertEqual((h["SCAN_AZ"], h["SKYKIND"]), (run.samples[-1][0], run.samples[-1][3]))
        self.assertIn("SUNALT", h)
        summary = json.loads((self.scan.folder / "scan.json").read_text())
        self.assertEqual(summary["run"]["found"], run.found)

    def fake_frames(self, tree_alt, hazy=False):
        """Frames 1 deg tall (960 px): no stars below ``tree_alt``, an edge where the frame straddles it."""
        at = {}
        real_point = self.scan._point                                   # noqa: SLF001

        def point(alt, az):
            at["alt"] = alt
            return real_point(alt, az)

        def look(run, exposure_s=None):
            alt, d = at["alt"], 1 / 960
            base = {"deg_px": d, "height_px": 960, "stars": 20 if hazy else 150}
            if alt + 0.5 <= tree_alt:
                return {**base, "kind": "dark", "stars": 0}
            if alt - 0.5 >= tree_alt:
                return {**base, "kind": "clear"}
            return {**base, "kind": "edge", "offset_px": (tree_alt - alt) / d}
        self.scan._point, self.scan._look = point, look                 # noqa: SLF001

    def test_an_edge_inside_a_frame_is_measured_there(self):
        self.fake_frames(23.3)
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "camera": "main"},
                              confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        for az, h in run.found:
            self.assertAlmostEqual(h, 23.3, delta=0.15, msg=f"az {az}")   # not 22.5 (the old half-step guess)
        self.assertTrue(any(s[3] == "edge" for s in run.samples))

    def glow_frames(self, tree_alt, haze_to, under_canopy=None):
        """Night frames with a pedestal of 1000 and open sky at 100 ADU/s: trees (20 ADU/s, no stars) below
        ``tree_alt``, hazy open sky (as bright, 5 stars) up to ``haze_to``, starry sky above; ``under_canopy``: an
        altitude where sky glow shows under the trees without stars."""
        at, looks = {}, []
        real_point = self.scan._point                                   # noqa: SLF001

        def point(alt, az):
            at["alt"] = alt
            return real_point(alt, az)

        def look(run, exposure_s=None):
            alt, e = at["alt"], exposure_s or self.scan.settings.exposure_s
            looks.append((round(alt, 2), e))
            base = {"deg_px": 1 / 960, "height_px": 960, "exposure_s": e, "rough": 0.008, "source": "stars"}
            if under_canopy is not None and abs(alt - under_canopy) < 0.1:
                return {**base, "kind": "dark", "stars": 5, "median": 1000 + 100 * e}
            if alt < tree_alt:
                return {**base, "kind": "dark", "stars": 0, "median": 1000 + 20 * e}
            if alt < haze_to:
                return {**base, "kind": "dark", "stars": 5, "median": 1000 + 100 * e}
            return {**base, "kind": "clear", "stars": 150, "median": 1000 + 100 * e}
        self.scan._point, self.scan._look = point, look                 # noqa: SLF001
        return looks

    def test_hazy_low_sky_is_judged_by_its_glow(self):
        # hazy open sky low in the south can show too few stars and be called blocked
        looks = self.glow_frames(tree_alt=22, haze_to=33)
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "exposure_s": 1,
                               "min_stars": 12, "camera": "main", "from_saved_line": False},
                              confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        for az, h in run.found:
            self.assertLessEqual(h, 25, msg=f"az {az}: haze above the trees is open sky")
            self.assertGreaterEqual(h, 20, msg=f"az {az}")
        long_looks = [l for l in looks if l[1] == 3]
        self.assertLessEqual(len(long_looks), 2)   # the open-sky reference; trees and haze are judged by their glow

    def test_glow_under_the_canopy_needs_the_sky_above(self):
        lo = self.scan.mount.mcfg.min_goto_alt_deg
        self.glow_frames(tree_alt=lo + 12, haze_to=lo + 12, under_canopy=lo)
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "exposure_s": 1,
                               "min_stars": 12, "camera": "main", "from_saved_line": False},
                              confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        for az, h in run.found:
            self.assertGreaterEqual(h, lo + 7, msg=f"az {az}: a starless bright frame low down is not the horizon")

    def test_scan_starts_below_the_saved_line(self):
        self.h.set([[0, 23], [90, 23], [180, 23], [270, 23]])
        self.fake_frames(23.3)
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "camera": "main"},
                              confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        for az, h in run.found:
            self.assertAlmostEqual(h, 23.3, delta=0.15, msg=f"az {az}")
        measured = [smp for smp in run.samples if smp[0] in (90, 180, 270)]
        self.assertGreaterEqual(min(smp[1] for smp in measured), 15)   # never climbed from the bottom

    def test_scan_steps_down_when_the_saved_line_is_too_high(self):
        self.h.set([[0, 38], [90, 38], [180, 38], [270, 38]])
        self.fake_frames(23.3)
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 45, "alt_step_deg": 5, "camera": "main"},
                              confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        for az, h in run.found:
            self.assertAlmostEqual(h, 23.3, delta=0.15, msg=f"az {az}")

    def test_due_south_is_looked_at_just_east_of_the_meridian(self):
        # at az 180 every altitude is on the meridian and the mount can flip between frames
        self.fake_frames(23.3)
        pointed = []
        point = self.scan._point                                        # noqa: SLF001

        def spy(alt, az):
            pointed.append(round(az, 2))
            return point(alt, az)
        self.scan._point = spy                                          # noqa: SLF001
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "camera": "main",
                               "from_saved_line": False}, confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        # every frame at az 180 was pointed at 178.5 (the 180s are the hour-angle checks)
        self.assertEqual(pointed.count(178.5), len({smp[1] for smp in run.samples if smp[0] == 180.0}))
        self.assertGreater(pointed.count(178.5), 0)
        self.assertAlmostEqual(dict(run.found)[180.0], 23.3, delta=0.15)

    def test_daytime_scan_keeps_away_from_the_sun(self):
        """By day: metered once on open sky, the silhouette alone, and nothing within 30 deg of the Sun (here at
        az 180, alt 20): that azimuth is left for a Resume, and the line there stays as it was."""
        self.h.set([[0, 10], [90, 10], [180, 33], [270, 10]], "drawn")
        at, looks = {}, []
        real_point = self.scan._point                                   # noqa: SLF001

        def point(alt, az):
            at["alt"], at["az"] = alt, az
            return real_point(alt, az)

        def sun_sep(ra, dec):
            a1, z1, a2, z2 = map(math.radians, (at["alt"], at["az"], 20.0, 180.0))
            c = math.sin(a1) * math.sin(a2) + math.cos(a1) * math.cos(a2) * math.cos(z1 - z2)
            return math.degrees(math.acos(max(-1.0, min(1.0, c))))

        def look(run, exposure_s=None):
            looks.append((at["az"], exposure_s))
            d, alt = 1 / 960, at["alt"]
            base = {"deg_px": d, "height_px": 960, "stars": 0, "source": "silhouette"}
            level = min(1.0, 300.0 * exposure_s)          # open sky: 300 x full scale per second
            if alt + 0.5 <= 23.3:
                return {**base, "kind": "dark", "level": round(level * 0.1, 3)}
            if alt - 0.5 >= 23.3:
                return {**base, "kind": "clear", "level": round(level, 3)}
            return {**base, "kind": "edge", "offset_px": (23.3 - alt) / d, "level": round(level * 0.6, 3)}
        self.scan._point, self.scan._look = point, look                 # noqa: SLF001
        self.scan._sun_sep, self.scan._sun_az = sun_sep, lambda: 180.0  # noqa: SLF001
        self.scan._sun_altaz = lambda: (5.0, 180.0)                       # noqa: SLF001 - low: a daytime scan works
        self.scan.solar_active = lambda: True
        with self.assertRaisesRegex(DeviceError, "solar mode"):
            self.scan.start({"daytime": True, "az_step_deg": 90}, confirm=True)
        self.scan.solar_active = lambda: False
        run = self.scan.start({"daytime": True, "az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5,
                               "camera": "main"}, confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual(run.sun_skipped, [180.0])
        self.assertIn("near the Sun", run.step)
        self.assertFalse(any(a == 180.0 for a, _ in looks))             # never looked near the Sun
        order = [a for a, _ in looks[1:]]
        self.assertEqual(order[0], 270.0)                               # started just past the Sun
        self.assertTrue(all(0.2 <= 300 * e <= 0.7 for _, e in looks[1:]))   # the metered exposure: sky mid-grey
        for az, h in run.found:
            self.assertAlmostEqual(h, 23.3, delta=0.15, msg=f"az {az}")
        self.assertEqual(self.scan.status()["resumable"]["total"], 4)     # a Resume measures az 180 later
        self.scan.settings.margin_deg = 0
        self.scan.apply()
        self.assertIn([180, 33], self.h.points)                            # kept where nothing was measured

    def test_daytime_metering_looks_at_open_sky_not_the_trees(self):
        """Metered opposite the Sun at 45 deg, behind trees up to 61 there: open sky came out at
        85 % of full. Metering now looks above the saved line, or round to where the trees are lower."""
        self.h.set([[0, 75], [60, 70], [90, 15], [180, 15], [270, 15], [300, 70]], "drawn")
        at, looks = {}, []
        real_point = self.scan._point                                   # noqa: SLF001

        def point(alt, az):
            at["alt"], at["az"] = alt, az
            return real_point(alt, az)

        def look(run, exposure_s=None):
            looks.append((at["az"], at["alt"], exposure_s))
            trees = altitude_at(self.h.points, at["az"])
            level = min(1.0, 300.0 * exposure_s)
            kind = "dark" if at["alt"] < trees else "clear"
            return {"deg_px": 1 / 960, "height_px": 960, "stars": 0, "source": "silhouette", "kind": kind,
                    "level": round(level * (0.1 if kind == "dark" else 1.0), 3)}
        self.scan._point, self.scan._look = point, look                 # noqa: SLF001
        self.scan._sun_sep = lambda ra, dec: 120.0                      # noqa: SLF001
        self.scan._sun_az = lambda: 180.0                               # noqa: SLF001
        self.scan.solar_active = lambda: False
        self.scan._sun_altaz = lambda: (25.0, 180.0)                    # noqa: SLF001
        with self.assertRaisesRegex(DeviceError, "Sun is 25 deg up"):   # sunlit trees can pass for sky
            self.scan.start({"daytime": True}, confirm=True)
        self.scan._sun_altaz = lambda: (8.0, 180.0)                     # noqa: SLF001
        self.scan.start({"daytime": True, "az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5,
                         "camera": "main"}, confirm=True, wait=True)
        az, alt, e = looks[0]
        self.assertGreater(alt, altitude_at(self.h.points, az))         # above the trees
        self.assertNotEqual(az, 0.0)                                    # 75 deg trees opposite the Sun: round
        self.assertTrue(0.3 <= 300 * e <= 0.55, e)                      # open sky mid-grey

    def test_daytime_scan_follows_the_dusk_then_stops_when_too_dark(self):
        """The sky faded while the scan was in the trees; at 2 s and gain 0 nothing looked like sky
        any more and three azimuths came out at the top of the scan (60 deg)."""
        from acave_api import horizon as hz
        at, looks, sky = {}, [], [300.0]     # open sky: full scale per second at gain 0, fading
        real_point = self.scan._point                                   # noqa: SLF001

        def point(alt, az):
            at["alt"], at["az"] = alt, az
            return real_point(alt, az)

        def look(run, exposure_s=None):
            sky[0] *= 0.7                                               # dusk: every frame 30 % darker
            g = hz.gain_factor(self.scan._day_gain)                     # noqa: SLF001
            looks.append((exposure_s, self.scan._day_gain))             # noqa: SLF001
            lvl = min(1.0, sky[0] * exposure_s * g)
            d, alt = 1 / 960, at["alt"]
            base = {"deg_px": d, "height_px": 960, "stars": 0, "source": "daylight", "roughness": 0.01}
            if lvl < 0.02:                                              # too dim to see anything
                return {**base, "kind": "dark", "level": round(lvl, 4)}
            if alt + 0.5 <= 23.3:
                return {**base, "kind": "dark", "level": round(lvl * 0.1, 4), "roughness": 0.4}
            if alt - 0.5 >= 23.3:
                return {**base, "kind": "clear", "level": round(lvl, 4)}
            return {**base, "kind": "edge", "offset_px": (23.3 - alt) / d, "level": round(lvl * 0.6, 4)}
        self.scan._point, self.scan._look = point, look                 # noqa: SLF001
        self.scan._sun_sep, self.scan._sun_az = (lambda ra, dec: 90.0), (lambda: None)   # noqa: SLF001
        self.scan._sun_altaz = lambda: (-2.0, 250.0)                    # noqa: SLF001 - dusk
        run = self.scan.start({"daytime": True, "az_step_deg": 30, "alt_to_deg": 40, "alt_step_deg": 5,
                               "camera": "main"}, confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertIn("too dark", run.step)
        self.assertTrue(run.found)                                      # what was measured is kept
        for az, h in run.found:
            self.assertAlmostEqual(h, 23.3, delta=0.15, msg=f"az {az}")   # never the top of the scan
        self.assertGreater(max(g for _, g in looks), 0)                 # the gain went up at dusk
        self.assertLessEqual(max(e for e, _ in looks), hz.DAY_MAX_EXPOSURE)

    def test_the_mounts_sun_limit_skips_an_azimuth_after_sunset(self):
        """Just after sunset the mount can refuse a frame 15 deg from the Sun; that must not fail the scan."""
        self.fake_frames(23.3)
        self.h.set([[0, 10], [90, 10], [180, 33], [270, 10]], "drawn")
        at = {}
        real_point = self.scan._point                                   # noqa: SLF001

        def point(alt, az):
            at["az"] = az
            return real_point(alt, az)
        look = self.scan._look                                          # noqa: SLF001
        self.scan._point = point                                        # noqa: SLF001
        self.scan._look = lambda run, e=None: look(run, e)              # noqa: SLF001
        self.scan._sun_az = lambda: None                                # the Sun has set  # noqa: SLF001
        self.scan._sun_sep = lambda ra, dec: 15.0 if abs(at["az"] - 180.0) < 2 else 90.0   # noqa: SLF001
        self.f.mount.mcfg.sun_avoid_deg = 20.0
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "camera": "main"},
                              confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual(run.sun_skipped, [180.0])
        self.scan.settings.margin_deg = 0
        self.scan.apply()
        self.assertIn([180, 33], self.h.points)                         # the line there is kept

    def test_interrupted_scan_resumes(self):
        settings = {"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "exposure_s": 0.05, "min_stars": 4,
                    "camera": "main"}
        # as if the Pi had reset after two azimuths: progress on disk, nothing running
        self.scan.settings.__dict__.update(settings)
        from acave_api.horizon import ScanRun
        self.scan._save_progress(ScanRun(found=[[0.0, 27.5], [90.0, 0.0]], started_utc="earlier"))  # noqa: SLF001
        self.assertEqual(self.scan.status()["resumable"], {"done": 2, "total": 4})
        run = self.scan.start(confirm=True, resume=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual([a for a, _ in run.found], [0.0, 90.0, 180.0, 270.0])
        self.assertTrue(all(sample[0] >= 180 for sample in run.samples))   # only the missing azimuths were measured
        self.assertIsNone(self.scan.status()["resumable"])

    def test_a_daytime_scan_resumes_with_the_stars(self):
        """A daytime scan left 3 azimuths near the Sun; twilight ended before they cleared it, and the
        resume kept the daylight setting (the sky too dark to see the trees), so they could not be measured."""
        settings = {"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "exposure_s": 0.05, "min_stars": 4,
                    "camera": "main", "daytime": True}
        self.scan.settings.__dict__.update(settings)
        from acave_api.horizon import ScanRun
        self.scan._save_progress(ScanRun(found=[[0.0, 27.5], [90.0, 0.0]], started_utc="earlier"))  # noqa: SLF001
        with self.assertRaises(ConfigError):
            self.scan.start({"az_step_deg": 45}, confirm=True, resume=True)   # where it measures stays
        run = self.scan.start({"daytime": False}, confirm=True, resume=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertFalse(self.scan.settings.daytime)
        self.assertEqual(self.scan.settings.az_step_deg, 90)
        self.assertEqual([a for a, _ in run.found], [0.0, 90.0, 180.0, 270.0])

    def test_a_finished_scan_can_be_applied_after_a_restart(self):
        self.fake_frames(23.3)
        run = self.scan.start({"az_step_deg": 90, "alt_to_deg": 40, "alt_step_deg": 5, "camera": "main"},
                              confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        again = HorizonScan(self.f.cfg, self.f.mount, self.cam, self.h, self.gcam)   # AstroCave restarted
        self.assertEqual((again.run.state, again.run.found), ("done", run.found))
        again.settings.margin_deg = 0
        again.apply()
        self.assertEqual(sorted(a for a, _ in self.h.points), sorted(a for a, _ in run.found))

    def test_start_over_forgets_an_interrupted_scan(self):
        from acave_api.horizon import ScanRun
        self.scan._save_progress(ScanRun(found=[[0.0, 27.5]], started_utc="earlier"))  # noqa: SLF001
        self.assertIsNotNone(self.scan.status()["resumable"])
        self.scan.discard()
        self.assertIsNone(self.scan.status()["resumable"])
        with self.assertRaises(DeviceError):
            self.scan.start(confirm=True, resume=True)


if __name__ == "__main__":
    unittest.main()


class ScanWindowTests(unittest.TestCase):
    """When a Skyline Scan works: by day with the Sun low (dusk, dawn), the star scan once it is dark."""

    def test_windows_for_an_october_day(self):
        from datetime import datetime, timezone

        from acave_api import astro
        from acave_api.horizon import DAY_DARK_ALT, DAY_SUNNY_ALT, NIGHT_SUN_ALT, scan_windows
        t0 = datetime(2026, 10, 28, 15, 40, tzinfo=timezone.utc)
        ws = scan_windows(40.0, -70.0, t0)
        self.assertEqual([w["kind"] for w in ws], ["dusk", "night", "dawn"])

        def alt(u):
            t = datetime.strptime(u, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            ra, dec = astro.sun_radec(t)
            return astro.altaz(astro.hour_angle(t, -70.0, ra), dec, 40.0)[0]
        dusk, night, dawn = ws
        self.assertAlmostEqual(alt(dusk["start"]), DAY_SUNNY_ALT, delta=0.6)
        self.assertAlmostEqual(alt(dusk["end"]), DAY_DARK_ALT, delta=0.6)
        self.assertAlmostEqual(alt(dusk["sunset"]), 0.0, delta=0.6)
        self.assertAlmostEqual(alt(night["start"]), NIGHT_SUN_ALT, delta=0.6)
        self.assertAlmostEqual(alt(dawn["end"]), DAY_SUNNY_ALT, delta=0.6)
        self.assertLess(dusk["ready_by"], dusk["start"])
        self.assertLess(dusk["latest_start"], dusk["end"])            # the scan's length and spare time fit
        self.assertFalse(dusk["now"] or dusk["too_late"])

    def test_a_window_under_way(self):
        from datetime import datetime, timezone

        from acave_api.horizon import scan_windows
        ws = scan_windows(40.0, -70.0, datetime(2026, 10, 28, 21, 50, tzinfo=timezone.utc))   # 17:50 EDT
        dusk = next(w for w in ws if w["kind"] == "dusk")
        self.assertTrue(dusk["now"] and dusk["too_late"])               # open, but a full scan would not finish


class SiteTests(unittest.TestCase):
    """One horizon per site, picked by where the telescope is."""

    def setUp(self):
        self.f = MountFixture()
        self.here = [40.0, -105.0]
        self.h = Horizon(self.f.cfg, site=lambda: tuple(self.here))

    def tearDown(self):
        self.f.close()

    def move(self, lat, lon):
        self.here[:] = [lat, lon]
        self.h._cache = (0.0, None)  # noqa: SLF001 - skip the 10 s cache

    def test_each_site_keeps_its_own_horizon(self):
        self.assertEqual(self.h.points, [])                              # new place: flat
        self.h.set([[0, 20], [180, 10]], "Skyline Scan")
        home = self.h.status()["site"]
        self.assertEqual((home["lat"], home["lon"], home["points"]), (40.0, -105.0, 2))
        self.move(40.0003, -104.9994)                                     # 50 m away: the same site
        self.assertEqual(self.h.alt(0), 20.0)
        self.move(38.5, -105.5)                                           # a dark site: nothing yet
        self.assertEqual(self.h.points, [])
        self.assertIsNone(self.h.status()["site"])
        self.h.set([[90, 5]], "drawn on the map")
        self.assertEqual(len(self.h.status()["sites"]), 2)
        self.move(40.0, -105.0)                                     # home again
        self.assertEqual(self.h.alt(180), 10.0)
        again = Horizon(self.f.cfg, site=lambda: (38.5, -105.5))         # kept on disk
        self.assertEqual(again.points, [[90.0, 5.0]])

    def test_rename_reset_delete_export(self):
        self.h.set([[0, 20], [90, 15], [180, 10]], "Skyline Scan")
        sid = self.h.status()["site"]["id"]
        self.assertEqual(self.h.rename(sid, "AstroCave")["site"]["name"], "AstroCave")
        text, name = self.h.export(None, "hrz")
        self.assertEqual(name, "AstroCave.hrz")
        self.assertIn("\n90 15\n", text)
        self.assertEqual(parse_horizon_text(text), [[0.0, 20.0], [90.0, 15.0], [180.0, 10.0]])   # reads back
        self.assertTrue(self.h.export(sid, "csv")[0].startswith("azimuth_deg,altitude_deg"))
        self.assertTrue(self.h.export(sid, "stellarium")[1].endswith("_horizon.txt"))
        with self.assertRaises(ConfigError):
            self.h.export(sid, "pdf")
        self.assertEqual(self.h.reset(sid)["points"], [])               # flat again, site kept
        self.assertEqual(len(self.h.status()["sites"]), 1)
        self.assertEqual(self.h.delete(sid)["sites"], [])
        with self.assertRaises(ConfigError):
            self.h.rename("nope", "x")

    def test_older_single_horizon_becomes_the_first_site(self):
        import json
        (self.f.cfg.state_dir / "horizon.json").write_text(json.dumps({"points": [[0, 12], [180, 8]], "source": "old"}))
        h = Horizon(self.f.cfg, site=lambda: (40.0, -105.0))
        self.assertEqual(h.alt(0), 12.0)                                 # placed where the telescope is
        site = h.status()["site"]
        self.assertEqual((site["lat"], site["lon"]), (40.0, -105.0))

    def test_api(self):
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        c = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))
        r = c.post("/api/sky/horizon", json={"points": [[0, 20], [180, 10]], "source": "drawn"})
        self.assertEqual(r.status_code, 200, r.text)
        h = c.get("/api/sky/horizon").json()
        sid = h["site"]["id"]
        self.assertEqual(c.post(f"/api/sky/horizon/sites/{sid}/rename", json={"name": "Home"}).json()["site"]["name"], "Home")
        r = c.get("/api/sky/horizon/export", params={"format": "hrz"})
        self.assertEqual(r.status_code, 200)
        self.assertIn('filename="Home.hrz"', r.headers["content-disposition"])
        self.assertEqual(c.get("/api/sky/horizon/export", params={"format": "x"}).status_code, 400)
        r = c.post("/api/sky/horizon/buffer", json={"pct": -10})
        self.assertEqual(r.json()["buffer_pct"], -10.0)
        self.assertEqual(c.post("/api/sky/horizon/buffer", json={"pct": 20}).status_code, 400)
        self.assertEqual(c.post("/api/sky/horizon/buffer", json={"pct": "x"}).status_code, 400)
        self.assertEqual(c.post(f"/api/sky/horizon/sites/{sid}/reset").json()["points"], [])
        self.assertEqual(c.delete(f"/api/sky/horizon/sites/{sid}").json()["sites"], [])


class LearnTests(unittest.TestCase):
    """Suggestions from Autorun frames: a target sinking behind something solid, not passing cloud."""

    class Mount:
        def __init__(self):
            self.alt, self.az = 30.0, 250.0

        def status(self):
            return {"position": {"alt_deg": self.alt, "az_deg": self.az}}

    class Cam:
        def __init__(self):
            self.after_frame = []

    def setUp(self):
        from acave_api.camera import Capture
        from acave_api.horizon import HorizonLearner
        self.Capture = Capture
        self.f = MountFixture()
        self.h = Horizon(self.f.cfg, site=lambda: (40.0, -105.0))
        self.h.set([[0, 10], [120, 10], [240, 12]], "Skyline Scan")
        self.m, self.cam = self.Mount(), self.Cam()
        self.learn = HorizonLearner(self.f.cfg, self.m, self.cam, self.h)
        self.assertEqual(self.cam.after_frame, [self.learn.after_frame])

    def tearDown(self):
        self.f.close()

    def frame(self, stars, alt, target="M 15"):
        self.m.alt = alt
        cap = self.Capture(target=target, stats={"stars": stars})
        self.learn.after_frame("cam", cap)

    def test_sinking_behind_trees_is_suggested_then_applied(self):
        for k in range(6):
            self.frame(200, 30 - k * 0.5)                  # usual: ~200 stars
        self.frame(20, 27.0)
        self.frame(15, 26.5)
        self.frame(5, 26.0)                                 # three frames in a row, sinking
        open_ = self.learn.open()
        self.assertEqual(len(open_), 1)
        g = open_[0]
        self.assertEqual((g["az"], g["alt"], g["usual"]), (250.0, 28.0, 200))   # where it began + 1 deg
        self.h._cache = (0.0, None)  # noqa: SLF001
        self.learn.apply(g["id"])
        self.assertAlmostEqual(self.h.alt(250), 28.0)
        self.assertIn("learned from imaging", self.h.source)
        self.assertEqual(self.learn.open(), [])
        self.assertIsNone(self.learn.suggest(250, 20))      # already covered: no new suggestion

    def test_cloud_or_high_targets_are_not_suggested(self):
        for _ in range(6):
            self.frame(200, 30)
        for alt in (30.5, 31.0, 31.5):                      # rising through a cloud: not sinking
            self.frame(10, alt)
        for _ in range(6):
            self.frame(200, 60, target="M 31")
        for _ in range(3):
            self.frame(5, 59, target="M 31")                # high in the sky: cloud
        self.assertEqual(self.learn.open(), [])

    def test_good_frames_below_the_horizon_suggest_lowering_it(self):
        """The Horsehead imaged well at alt 40.5, az 195, where a hazy-night scan put the trees at 42.5."""
        self.h.set([[180, 27.5], [195, 42.5], [210, 57.5]], "measured")
        self.h._cache = (0.0, None)  # noqa: SLF001
        self.m.az = 194.6
        for k in range(2):
            self.frame(400, 41.0 - k * 0.2, target="Horsehead")
        self.assertEqual(self.learn.open(), [])                  # two are not enough
        self.frame(380, 40.5, target="Horsehead")
        g = self.learn.open()[0]
        self.assertEqual((g["way"], g["alt"], g["current"], g["frames"]), ("lower", 40.5, 42.1, 3))
        self.frame(390, 40.1, target="Horsehead")                 # good lower still: the suggestion follows
        self.assertEqual(len(self.learn.open()), 1)
        self.assertEqual(self.learn.open()[0]["alt"], 40.1)
        self.h.set_buffer(-5)                                      # applied with a buffer: still lands at 40.1
        self.learn.apply(g["id"])
        self.h._cache = (0.0, None)  # noqa: SLF001
        self.assertAlmostEqual(self.h.alt(194.6), 40.1, places=1)
        self.assertAlmostEqual(self.h.measured_alt(180), 27.5)    # elsewhere unchanged

    def test_guide_frames_below_the_horizon_suggest_lowering_it(self):
        """Guiding below the line: every guide frame with a normal star count is clear sky there."""
        self.h.set([[180, 27.5], [195, 42.5], [210, 57.5]], "measured")
        self.h._cache = (0.0, None)  # noqa: SLF001
        self.m.az, self.m.alt = 194.6, 40.5
        for _ in range(5):
            self.learn.guide_frame(None, {"state": "Guiding", "stars": 40, "settling": True})   # settling: no
            self.learn.guide_frame(None, {"state": "Stopped", "stars": 40})
            self.learn.guide_frame(None, {"state": "Guiding", "stars": 4})                    # too few
        self.assertEqual(self.learn.open(), [])
        for _ in range(9):
            self.learn.guide_frame(None, {"state": "Guiding", "stars": 40})
        self.assertEqual(self.learn.open(), [])                                               # 9 of 10
        self.learn.guide_frame(None, {"state": "Guiding", "stars": 38})
        g = self.learn.open()[0]
        self.assertEqual((g["way"], g["alt"], g["frames"]), ("lower", 40.5, 10))

    def test_each_suggestion_keeps_the_picture_it_rests_on(self):
        """Each suggestion comes with a link to the picture that proves it or not, in the same message."""
        pic = Path(self.f.cfg.state_dir) / "preview.jpg"
        self.cam.preview_file = pic

        def frame(stars, alt, target="Horsehead"):
            pic.write_bytes(f"frame at {alt}".encode())          # the camera's preview of this frame
            self.frame(stars, alt, target)
        self.h.set([[180, 27.5], [195, 42.5], [210, 57.5]], "measured")
        self.h._cache = (0.0, None)  # noqa: SLF001
        self.m.az = 194.6
        frame(400, 40.5)                                         # the lowest good frame of the three
        frame(400, 41.0)
        frame(380, 40.8)
        g = self.learn.open()[0]
        self.assertTrue(g["picture"])
        self.assertIn("alt 40.5", g["picture_note"])
        self.assertEqual(self.learn.picture_file(g["id"]).read_bytes(), b"frame at 40.5")
        frame(390, 40.1)                                         # lower still: the picture follows it down
        self.assertEqual(self.learn.picture_file(g["id"]).read_bytes(), b"frame at 40.1")
        s = self.learn.suggest(300, 70, "the Sun went behind trees here", picture=b"sun jpeg",
                               picture_note="the Sun's live video")
        self.assertEqual(self.learn.picture_file(s["id"]).read_bytes(), b"sun jpeg")
        self.assertEqual(s["picture_note"], "the Sun's live video")
        n = self.learn.suggest(60, 70, "no picture")
        self.assertFalse(n["picture"])
        self.assertIsNone(self.learn.picture_file(n["id"]))

    def test_poor_frames_or_frames_above_do_not_lower_it(self):
        self.m.az = 250.0                                        # horizon ~12 here
        for _ in range(6):
            self.frame(400, 11.5)                                # within 1 deg of it: not evidence
            self.frame(10, 5.0)                                  # few stars: not clear
            self.frame(500, 20.0)                                # above it
        self.assertEqual([g for g in self.learn.open() if g["way"] == "lower"], [])
        for _ in range(3):
            self.frame(150, 5.0)                                 # usual ~400-500: not enough for this target
        self.assertEqual([g for g in self.learn.open() if g["way"] == "lower"], [])

    def test_a_suggestion_the_line_has_since_made_moot_is_set_aside(self):
        """Suggestions made while the SW line was lowered for an afternoon stayed after it was put
        back; one "raise" would have lowered it 3 deg."""
        up = self.learn.suggest(200, 16.6, "the Sun went behind trees here")
        down = self.learn.suggest(205, 9.0, lower=True, frames=3)
        self.assertEqual(len(self.learn.open()), 2)
        self.h.set([[0, 10], [120, 10], [200, 19.4], [240, 12]], "restored")   # the line put back higher
        self.h._cache = (0.0, None)  # noqa: SLF001
        left = self.learn.open()
        self.assertEqual([g["id"] for g in left], [down["id"]])       # the raise is now below the line: moot
        self.assertEqual(next(g for g in self.learn.suggestions if g["id"] == up["id"])["state"], "outdated")
        self.assertGreater(left[0]["current"], 9.0)                    # shown against the line as it is now

    def test_dismissed_stays_dismissed(self):
        g = self.learn.suggest(100, 25, "M 2", 10, 150)
        self.learn.dismiss(g["id"])
        self.assertIsNone(self.learn.suggest(102, 26))      # same direction: not asked again
        self.assertEqual(self.learn.open(), [])
