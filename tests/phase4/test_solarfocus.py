import threading
import time
import unittest
from types import SimpleNamespace

import _path  # noqa: F401
import numpy as np
from acave_api.livevideo import full_res, zoom_frame
from acave_api.solarfocus import SolarFocus, find_spot, limb_width, sharpness, spot_sharpness


def blur(a, k):
    """Box blur, k pixels each way (k=0: none)."""
    if k <= 0:
        return a
    c = np.cumsum(np.pad(a, ((0, 0), (k + 1, k)), mode="edge"), axis=1)
    a = (c[:, 2 * k + 1:] - c[:, :-2 * k - 1]) / (2 * k + 1)
    c = np.cumsum(np.pad(a, ((k + 1, k), (0, 0)), mode="edge"), axis=0)
    return (c[2 * k + 1:, :] - c[:-2 * k - 1, :]) / (2 * k + 1)


def sun(k, level=180.0, spot=True, darkening=0.0):
    yy, xx = np.mgrid[0:240, 0:320]
    a = np.full((240, 320), 10.0)
    rr = np.hypot(xx - 160, yy - 120) / 70
    disk = rr <= 1
    # limb darkening: brightness falls towards the edge (mu = cos of the angle from the disk's middle)
    a[disk] = level * (1 - darkening * (1 - np.sqrt(1 - rr[disk] ** 2)))
    if spot:
        a[(xx - 140) ** 2 + (yy - 110) ** 2 <= 6 ** 2] = 60.0   # a sunspot
    return blur(a, k)


class SharpnessTests(unittest.TestCase):
    def test_sharper_scores_higher_and_brightness_does_not_matter(self):
        s = [sharpness(sun(k)) for k in (0, 2, 5, 10)]
        self.assertEqual(s, sorted(s, reverse=True))
        self.assertAlmostEqual(sharpness(sun(2, 90.0)) / sharpness(sun(2, 180.0)), 1.0, delta=0.15)
        self.assertIsNone(sharpness(np.full((240, 320), 10.0)))


class LimbAndSpotTests(unittest.TestCase):
    """The 10-90 % edge width is mostly limb darkening (35 px at focus, 1.5 px change over 1000 steps);
    the limb's steepest slope and a sunspot's edges follow focus."""

    def test_limb_darkening_swamps_the_width_but_not_the_slope(self):
        w = [limb_width(sun(k, darkening=0.6))[0] for k in (1, 3)]
        sl = [sharpness(sun(k, darkening=0.6)) for k in (1, 3)]
        self.assertLess(w[1] / w[0], 1.6)                     # the width barely sees the blur
        self.assertGreater(sl[0] / sl[1], 1.8)                # the slope does
        self.assertGreater(sl[0], sharpness(sun(2, darkening=0.6)))

    def test_finds_the_spot_and_scores_its_edges(self):
        sp = find_spot(sun(1))
        self.assertLessEqual(abs(sp["x"] - 140) + abs(sp["y"] - 110), 2)
        self.assertIsNone(find_spot(sun(1, spot=False)))
        s = [spot_sharpness(sun(k), find_spot(sun(k), least=0.03)) for k in (0, 1, 2, 4)]
        self.assertEqual(s, sorted(s, reverse=True))

    def test_in_a_zoom_the_spot_is_found_without_a_limb_and_followed(self):
        zoom = sun(1)[72:168, 112:208]                        # all disk, the spot in it
        sp = find_spot(zoom)
        self.assertLessEqual(abs(sp["x"] - 28) + abs(sp["y"] - 38), 2)
        self.assertIsNotNone(find_spot(zoom, near=(35, 45)))
        self.assertIsNone(find_spot(zoom, near=(85, 85)))     # only near where it was

    def test_every_sensor_pixel_of_a_one_colour_subject(self):
        """An orange Sun on an RGGB sensor: the phases balanced, blue filled from its neighbours."""
        grey = sun(1, spot=True)
        big = np.kron(grey, np.ones((2, 2)))
        raw = big.copy()
        raw[0::2, 0::2] *= 1.0; raw[0::2, 1::2] *= 0.6; raw[1::2, 0::2] *= 0.6; raw[1::2, 1::2] *= 0.25
        out, lv = full_res(raw)
        self.assertEqual(out.shape, big.shape)
        self.assertEqual(int(np.argmin(lv)), 3)               # the blue phase is the dimmest
        disk = big > 150
        self.assertLess(float(np.std(out[disk] / out[disk].mean())), 0.03)   # no mosaic pattern left on the disk

    def test_the_zoom_stays_on_the_sensor_and_on_the_bayer_phase(self):
        self.assertEqual(zoom_frame(6248, 4176, (0.5, 0.5)), (2964, 1968, 320, 240))
        x, y, w, h = zoom_frame(6248, 4176, (1.0, 1.0))
        self.assertTrue(x % 2 == 0 and y % 2 == 0 and w % 8 == 0 and x + w <= 6248 and y + h <= 4176)
        self.assertEqual(zoom_frame(640, 480, (0.0, 0.0))[:2], (0, 0))


class DetailTests(unittest.TestCase):
    def test_detail_sharpness_follows_focus_on_a_spot_or_the_limb_alone(self):
        from acave_api.solarfocus import detail_sharpness, limb_point
        for crop in ((slice(72, 168), slice(112, 208)),      # a sunspot in the patch
                     (slice(90, 150), slice(60, 140))):      # the limb only
            s = [detail_sharpness(np.kron(sun(k, spot=crop[1].start != 60)[crop], np.ones((2, 2))))[0] for k in (0, 1, 2, 4)]
            self.assertEqual(s, sorted(s, reverse=True))
        # a sunspot beside the limb: with the limb masked out, the spot's own sharpness (and none without a spot)
        near = (slice(40, 140), slice(110, 210))
        s = [detail_sharpness(np.kron(sun(k)[near], np.ones((2, 2))), interior=True)[0] for k in (0, 1, 2, 4)]
        self.assertEqual(s, sorted(s, reverse=True))
        flat = detail_sharpness(np.kron(sun(1, spot=False)[near], np.ones((2, 2))), interior=True)[0]
        self.assertLess(flat, 0.2 * s[1])
        x, y = limb_point(sun(1))
        self.assertTrue(0.12 <= x <= 0.88 and 0.12 <= y <= 0.88)


class FitTests(unittest.TestCase):
    def test_real_scan_of_28_oct_2026(self):
        """The edge widths measured on the Sun (Raw, 71 mm refractor): the old fit chose 34911, the data say ~35190."""
        from acave_api.solarfocus import SolarFocusRun
        pts = [(32190, 35.7), (33190, 34.5), (34190, 29.0), (34432, 23.5), (34763, 19.7), (34832, 20.7),
               (34963, 17.4), (35163, 17.2), (35190, 18.5), (35232, 18.4), (35363, 19.0), (35563, 20.0),
               (35632, 21.0), (36032, 23.0), (36190, 26.0), (37190, 34.5), (38190, 39.0)]
        run = SolarFocusRun(points=[{"position": x, "score": 1 / w, "spread": 0.0} for x, w in pts])
        sf = SolarFocus.__new__(SolarFocus)
        self.assertAlmostEqual(sf._fit(run, near=35163, within=500)["best"], 35190, delta=80)
        wide = SolarFocusRun(points=[p for p in run.points if p["position"] % 1000 == 190])
        self.assertAlmostEqual(sf._fit(wide)["best"], 35190, delta=150)


class LiveMeterTests(unittest.TestCase):
    """Focusing by hand with the scroll wheel needs the edge width now, and the positions tried."""

    def test_measures_the_edge_at_each_position_while_asked(self):
        import acave_api.solarfocus as mod
        pos = {"position": 35000, "moving": False}
        af = SimpleNamespace(focuser=SimpleNamespace(status=lambda: dict(pos)), run_state=SimpleNamespace(state="idle"))
        sf = SolarFocus(SimpleNamespace(state={"on": True}), af, SimpleNamespace(keep=True), lambda: True)
        old = mod.LIVE_EVERY_S
        mod.LIVE_EVERY_S = 0.0
        self.addCleanup(setattr, mod, "LIVE_EVERY_S", old)

        def frames(k, n):
            raw = np.repeat(np.repeat(sun(k).astype(np.uint8), 2, axis=0), 2, axis=1)
            for _ in range(n):
                sf.video_frame(raw.tobytes(), raw.shape[1], raw.shape[0], 1, "centre")
        frames(2, 10)
        self.assertEqual(sf.status()["live"], {})             # nobody watching: no work
        self.assertEqual(sf.status()["manual"], [])
        sf.status(live=True)
        frames(2, 10)
        sharp = sf.status(live=True)["live"]
        self.assertEqual(sharp["position"], 35000)
        self.assertIsNotNone(sharp["edge_px"])
        pos["position"] = 35500                               # the wheel moved the focuser: a blurrier edge there
        frames(6, 10)
        st = sf.status(live=True)
        self.assertGreater(st["live"]["edge_px"], sharp["edge_px"])
        self.assertEqual([m["position"] for m in st["manual"]], [35000, 35500])
        pos["moving"] = True
        frames(6, 2)
        self.assertTrue(sf.status(live=True)["live"]["moving"])


class RunTests(unittest.TestCase):
    BEST = 34900

    def setUp(self):
        self.pos = 34600
        self.moves = []
        self.blur_per = 60   # focuser steps per pixel of blur
        rng = np.random.default_rng(5)

        def move(p, approach=False):
            self.moves.append(p)
            self.pos = p
        foc = SimpleNamespace(status=lambda: {"position": self.pos, "max": 100000})
        self.af = SimpleNamespace(settings=SimpleNamespace(step=100, points=4), focuser=foc, _move=move,
                                  run_state=SimpleNamespace(state="idle"))
        self.video = SimpleNamespace(state={"on": False, "exposure_ms": 1.0, "gain": 0, "settled": False, "auto": True,
                                            "field": "whole"}, watching=lambda: None)

        def start(ms, gain, field, auto=False, at=None):
            self.video.state.update({"on": True, "exposure_ms": ms, "auto": auto, "field": field, "settled": True,
                                     "at": at})
        self.video.start = start
        self.centre = SimpleNamespace(keep=True)
        self.sf = SolarFocus(self.video, self.af, self.centre, lambda: True, sleep=time.sleep)
        self.stop = threading.Event()
        self.spot = True

        def feed():   # live video: blur grows with the distance from best focus, plus seeing on some frames
            while not self.stop.is_set():
                if self.video.state["on"]:
                    # defocus + seeing, over a seeing floor: the real Sun's edge was never under ~17 px
                    kf = 4 + abs(self.pos - self.BEST) / self.blur_per + float(rng.integers(0, 3))
                    k, f = int(kf), kf - int(kf)
                    img = (1 - f) * sun(k, spot=self.spot) + f * sun(k + 1, spot=self.spot)   # as through a lens
                    raw = np.repeat(np.repeat(img.astype(np.uint8), 2, axis=0), 2, axis=1)   # a Bayer-size frame
                    fld = self.video.state["field"]
                    if fld == "zoom":   # a patch of the sensor round the place asked for
                        ax, ay = self.video.state["at"]
                        cx, cy = int(ax * raw.shape[1]), int(ay * raw.shape[0])
                        raw = np.ascontiguousarray(raw[max(0, cy - 60): cy + 60, max(0, cx - 80): cx + 80])
                    self.sf.video_frame(raw.tobytes(), raw.shape[1], raw.shape[0], 1, fld)
                time.sleep(0.005)
        threading.Thread(target=feed, daemon=True).start()
        self.addCleanup(self.stop.set)
        import acave_api.solarfocus as mod
        old = mod.SETTLE_S
        mod.SETTLE_S = 0.05   # frames from before a move arrives are dropped, as on the real rig
        self.addCleanup(setattr, mod, "SETTLE_S", old)

    def test_finds_the_sharpest_position(self):
        self.sf.start(confirm=True)
        end = time.time() + 60
        while self.sf.run.state == "running" and time.time() < end:
            time.sleep(0.05)
        self.assertEqual(self.sf.run.state, "done", self.sf.run.error)
        self.assertLessEqual(abs(self.sf.run.result["position"] - self.BEST), 60)
        self.assertEqual(self.pos, self.sf.run.result["position"])
        self.assertTrue(self.centre.keep)                     # keep-centred back on afterwards
        # the fine passes zoomed in; the simulated seeing (random, its order set by thread timing) sometimes leaves the
        # zoom's curve unclear, and then the limb's answer stands by design (1 run in 3 once failed here)
        r = self.sf.run.result
        self.assertTrue(r["measure"] == "zoom" or r.get("spot_unclear"), r)
        self.assertIn("sunspot", r["zoom"]["what"])
        if r["measure"] == "zoom":                            # the fine passes were lucky: out and back, with a +/-
            self.assertGreaterEqual(r["lucky"]["looks"], 2)
        self.assertEqual(self.video.state["field"], "whole")  # and the video back as it was

    def test_started_from_the_sunspot_zoom_it_comes_back_to_the_same_zoom(self):
        """A run started while zoomed must not come back zoomed on the sensor's middle."""
        self.video.state.update({"on": True, "field": "zoom", "at": (0.44, 0.46)})
        self.sf.start(confirm=True)
        end = time.time() + 60
        while self.sf.run.state == "running" and time.time() < end:
            time.sleep(0.05)
        self.assertEqual((self.video.state["field"], tuple(self.video.state["at"])), ("zoom", (0.44, 0.46)))

    def test_without_a_sunspot_it_zooms_onto_the_limb(self):
        """There is not always a sunspot, but the focus still has to be spot on."""
        self.spot = False
        self.sf.start(confirm=True)
        end = time.time() + 60
        while self.sf.run.state == "running" and time.time() < end:
            time.sleep(0.05)
        self.assertEqual(self.sf.run.state, "done", self.sf.run.error)
        self.assertEqual(self.sf.run.result["measure"], "zoom")
        self.assertIn("limb", self.sf.run.result["zoom"]["what"])
        self.assertLessEqual(abs(self.sf.run.result["position"] - self.BEST), 60)

    def test_rig_settings_keep_the_scan_close_and_the_video_off_while_moving(self):
        """1000-step points went far past focus and moves during video dropped USB."""
        self.pos, self.BEST = 700, 900
        stopped_during = []
        def stop(wait=False):
            self.video.state["on"] = False
        self.video.stop = stop
        real = self.af._move
        def move(p, approach=False):
            stopped_during.append(not self.video.state["on"])
            real(p, approach)
        self.af._move = move
        self.sf.update_settings({"coarse_step": 100, "span": 400, "quiet_moves": "true"})
        self.sf.start(confirm=True)
        end = time.time() + 60
        while self.sf.run.state == "running" and time.time() < end:
            time.sleep(0.05)
        self.assertEqual(self.sf.run.state, "done", self.sf.run.error)
        self.assertTrue(all(300 <= p <= 1100 for p in self.moves), self.moves)
        self.assertTrue(stopped_during and all(stopped_during), stopped_during)
        self.assertLessEqual(abs(self.sf.run.result["position"] - self.BEST), 60)
        self.assertTrue(self.video.state["on"])

    def test_settings_are_kept_and_checked(self):
        import tempfile
        from pathlib import Path
        from acave_devices.errors import ConfigError
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        f = Path(d.name) / "solarfocus.json"
        sf = SolarFocus(self.video, self.af, self.centre, lambda: True, settings_path=f)
        sf.update_settings({"coarse_step": "100", "span": 600, "quiet_moves": True})
        again = SolarFocus(self.video, self.af, self.centre, lambda: True, settings_path=f)
        self.assertEqual((again.settings.coarse_step, again.settings.span, again.settings.quiet_moves), (100, 600, True))
        self.assertEqual(again.status()["settings"]["span"], 600)
        self.assertTrue(again.settings.lucky)              # lucky focus on unless turned off
        sf.update_settings({"lucky": "off"})
        self.assertFalse(SolarFocus(self.video, self.af, self.centre, lambda: True, settings_path=f).settings.lucky)
        with self.assertRaises(ConfigError):
            sf.update_settings({"span": 50})        # less than one coarse step
        with self.assertRaises(ConfigError):
            sf.update_settings({"step": 5})

    def test_without_a_night_autofocus_the_scan_widens_until_focus_shows(self):
        """No night autofocus to go by, and a focuser where a small step changes nothing visible."""
        self.af.history = []
        self.BEST, self.blur_per = 37000, 1500
        self.af.focuser.status = lambda: {"position": self.pos, "max": 50000}   # first step: 0.2 % of 50000 = 100
        self.sf.start(confirm=True)
        end = time.time() + 90
        while self.sf.run.state == "running" and time.time() < end:
            time.sleep(0.05)
        self.assertEqual(self.sf.run.state, "done", self.sf.run.error)
        self.assertGreater(self.sf.run.result["step"], 100)          # it doubled the step
        self.assertLessEqual(abs(self.sf.run.result["position"] - self.BEST), 1500)

    def test_stop_cuts_a_long_move_short_and_goes_back(self):
        """Stop must not wait out the focuser's move (up to 20 s) and look ignored."""
        cancel, aborted = threading.Event(), []
        start = self.pos

        def slow_move(p, approach=False):   # a long move, given up when the autofocus's cancel is set
            end = time.time() + 5
            while time.time() < end:
                if cancel.is_set():
                    raise RuntimeError("cancelled")
                time.sleep(0.02)
            self.pos = p
        self.af._cancel, self.af._move = cancel, slow_move
        self.af.focuser.abort = lambda: aborted.append(1)
        cancel.set()                                         # left set by an earlier stop: must not end this run
        self.sf.start(confirm=True)
        time.sleep(0.5)
        self.assertEqual(self.sf.run.state, "running")
        t0 = time.time()
        self.sf.stop()
        while self.sf.run.state == "running" and time.time() < t0 + 10:
            time.sleep(0.02)
        self.assertEqual(self.sf.run.state, "cancelled")
        self.assertTrue(aborted)
        self.assertEqual(self.pos, start)                    # back where focusing started
        self.assertLess(time.time() - t0, 6.5)               # the move under way was not waited out (5 s back)

    def test_needs_solar_mode_and_confirming(self):
        with self.assertRaisesRegex(Exception, "confirming"):
            self.sf.start(confirm=False)
        sf = SolarFocus(self.video, self.af, self.centre, lambda: False)
        with self.assertRaisesRegex(Exception, "solar mode"):
            sf.start(confirm=True)


if __name__ == "__main__":
    unittest.main()


class ScanPoints(unittest.TestCase):
    def test_points_outside_the_range_are_left_out_not_moved_to_0(self):
        """A scan round 702 clamped its low points to 0 and the EAF ran 702 steps (USB dropped)."""
        from acave_api.solarfocus import scan_points
        self.assertEqual(scan_points(702, 300, 3, 100000), [102, 402, 702, 1002, 1302, 1602])
        self.assertNotIn(0, scan_points(702, 300, 3, 100000))
        self.assertEqual(scan_points(5000, 100, 2, 5100), [4800, 4900, 5000, 5100])


class LuckyTests(unittest.TestCase):
    """Sunspot focus that holds up when the curves are flat in the seeing."""

    def _walker(self, lucky, drift, noise=0.15, slope=20.0):
        """A run whose looks are faked: sharpness peaks at 1000 and the seeing worsens steadily as the pass goes on."""
        from acave_api.solarfocus import FocusSettings, SolarFocus, SolarFocusRun
        sf = SolarFocus.__new__(SolarFocus)
        sf.settings, sf._looks, sf._cancel = FocusSettings(lucky=lucky), {}, threading.Event()
        sf.video = SimpleNamespace(watching=lambda: None)
        sf.moves, sf.t, sf.pos = [], 0, None
        sf._clock = lambda: sf.t * 12.0   # a look every 12 s
        rng = np.random.default_rng(3)

        def move(p, approach):
            sf.moves.append((p, approach))
            sf.pos = p

        def score(frames=20, lucky=False):
            sf.t += 1
            width = np.hypot(5.0, (sf.pos - 1000) / slope) * (1 + drift * sf.t)   # px; seeing grows with time
            got = 1.0 / (width * (1 + rng.exponential(noise, frames)))          # some frames blurred more
            sf._kept, sf._spread = list(got), float(np.ptp(got))
            return float(np.percentile(got, 90))
        sf._move, sf._score = move, score
        return sf, SolarFocusRun()

    def test_out_and_back_cancels_seeing_that_worsens_through_the_pass(self):
        from acave_api.solarfocus import fit_points
        pos = [800, 900, 1000, 1100, 1200]
        sf, run = self._walker(lucky=False, drift=0.12)
        sf._scan(run, pos)
        one_way = fit_points(run.points, near=1000, within=250)["best"]
        sf, run = self._walker(lucky=True, drift=0.12)
        sf._fine(run, pos)
        lucky = sf._fit(run, near=1000, within=250, lucky=True)["best"]
        self.assertGreater(abs(one_way - 1000), 30)           # the one-way pass is pulled towards its start
        self.assertLess(abs(lucky - 1000), 0.25 * abs(one_way - 1000))
        self.assertLess(sf._trend, 0)                         # the worsening seeing was measured
        self.assertEqual([p for p, _ in sf.moves], pos + pos[::-1])   # out, then back
        self.assertTrue(all(a for _, a in sf.moves))          # every move from below (backlash), the way back too
        self.assertTrue(all(p["looks"] == 2 and p["lucky"] for p in run.points))

    def test_a_plus_minus_and_one_more_walk_when_it_is_wide(self):
        import acave_api.solarfocus as mod
        sf, run = self._walker(lucky=True, drift=0.0)
        sf._fine(run, [800, 900, 1000, 1100, 1200])
        fit = sf._steady(run, sf._fit(run, near=1000, within=250, lucky=True), 1000, 100)
        self.assertIsNotNone(fit["lucky"]["plus_minus"])
        self.assertLess(fit["lucky"]["plus_minus"], 100)
        self.assertEqual(fit["lucky"]["looks"], 2)            # sure enough: no extra walk
        sf, run = self._walker(lucky=True, drift=0.0, noise=1.0, slope=400.0)   # a flat curve in bad seeing
        sf._fine(run, [800, 900, 1000, 1100, 1200])
        fit = sf._steady(run, sf._fit(run, near=1000, within=250, lucky=True), 1000, 100)
        self.assertEqual(fit["lucky"]["looks"], 2 + 2 * mod.LUCKY_MORE)   # walked out and back again
        self.assertGreater(fit["lucky"]["plus_minus"] or 1e9, 0)

    def test_lucky_score_is_the_sharpest_fifth(self):
        from acave_api.solarfocus import lucky_score
        self.assertAlmostEqual(lucky_score(list(range(1, 31))), np.mean([25, 26, 27, 28, 29, 30]))
        self.assertAlmostEqual(lucky_score([1, 2, 3, 4]), 3.0)   # at least 3 frames
