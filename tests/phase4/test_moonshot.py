"""The Moon button: the stack (moonstack.py) and the job (moonshot.py) on a fake rig."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_api import fits, gallery, moonshot, moonstack
from helpers import wait

H, W = 240, 320
BEST = 1000   # the fake focuser's sharpest position


def moon_scene(seed: int = 0) -> np.ndarray:
    """A half-lit disc with craters (fine detail), 0-1."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cy, cx, r = H / 2, W / 2, 80.0
    disc = (np.hypot(yy - cy, xx - cx) < r) & (xx > cx - 30)
    img = np.where(disc, 0.8, 0.0).astype(np.float32)
    for _ in range(60):
        y, x, s = rng.uniform(cy - r, cy + r), rng.uniform(cx - 30, cx + r), rng.uniform(1.5, 5)
        img -= 0.35 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s * s)) * disc
    return np.clip(img, 0, 1)


SCENE = moon_scene()


def frame(blur: float, shift=(0.0, 0.0), level: float = 0.6, seed: int = 0, noise: float = 0.004) -> np.ndarray:
    from scipy.ndimage import gaussian_filter, shift as nd_shift
    a = nd_shift(SCENE, shift, order=1, mode="nearest")
    if blur > 0:
        a = gaussian_filter(a, blur)
    a = a * level / 0.8 + np.random.default_rng(seed).normal(0, noise, a.shape)
    return (np.clip(a, 0, 1) * 65535).astype(np.uint16)


class Stack(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_a_dawn_sky_is_not_the_moon(self):
        """Sun -4 deg: a bright sloped sky can take half the frame for "the Moon": box, edge warning,
        exposure and crop would all see sky. The sky is fitted and taken away first."""
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sky = 0.25 + 0.25 * xx / W + 0.1 * (yy / H) ** 2
        img = ((SCENE * 0.6 + sky) * 40000).astype(np.float32)
        box = moonstack.find_moon(img)
        self.assertIsNotNone(box)
        self.assertLess(box[1].stop - box[1].start, W)          # not the whole frame across (the sky slopes that way)
        self.assertFalse(moonstack.touches_edge(img))
        lit = moonstack.lit_mask(img)
        self.assertGreater(lit[SCENE > 0.5].mean(), 0.8)     # the lit Moon is found
        self.assertLess(lit[SCENE == 0].mean(), 0.02)         # and the sky is not
        c = moonstack.moon_centre(img)
        self.assertLess(abs(c[0] - (W / 2 + 25)), 15)
        flat = moonstack.sky_removed(img)
        self.assertLess(abs(float(np.median(flat[SCENE == 0]))), 0.01 * 40000)

    def test_a_dawn_sky_frame_stacks_on_the_moon_only(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sky = 0.3 + 0.3 * xx / W
        paths = []
        for i in range(5):
            a = (np.clip(SCENE * 0.6 + sky + np.random.default_rng(i).normal(0, 0.004, SCENE.shape), 0, 1)
                 * 65535).astype(np.uint16)
            p = self.tmp / f"d{i}.fit"
            fits.write_image(p, a, {"IMAGETYP": ("Light", "")})
            paths.append(p)
        r = moonstack.stack(paths)
        b = r["box"]
        self.assertLess(b[3] - b[2], W)
        corner = r["stack"][:5, :5]
        self.assertLess(float(np.mean(corner)), 0.05 * 65535)   # the sky taken away in the stack too

    def test_a_bird_crossing_is_set_apart(self):
        """Two frames with birds; found by neighbour difference away from the Moon, kept apart"""
        yy, xx = np.mgrid[0:H * 4, 0:W * 4].astype(np.float32)
        paths = []
        for i in range(8):
            a = np.full((H * 4, W * 4), 0.3, np.float32) + np.random.default_rng(i).normal(0, 0.003, yy.shape)
            if i == 4:   # a bird: a dark blob well away from the Moon's box
                a[100:300, 100:350] -= 0.15   # ~190 thinned blocks (real birds: ~60-200)
            p = self.tmp / f"b{i}.fit"
            fits.write_image(p, (a * 65535).astype(np.uint16), {"IMAGETYP": ("Light", "")})
            paths.append(p)
        self.assertEqual(moonstack.crossings(paths, (slice(600, 900), slice(900, 1200))), [4])
        got = moonstack.write_crossing(paths[4], self.tmp / "crossings")
        for n in got:
            self.assertTrue((self.tmp / "crossings" / n).exists(), n)
        self.assertTrue(paths[4].exists())   # never deleted

    def test_cloud_changing_every_frame_sets_none_apart(self):
        paths = []
        for i in range(8):
            a = np.full((H * 4, W * 4), 0.3, np.float32)
            a[:, : (i + 1) * 100] *= 0.8 if i % 2 else 1.2      # the sky itself changes in most frames
            p = self.tmp / f"c{i}.fit"
            fits.write_image(p, (a * 65535).astype(np.uint16), {"IMAGETYP": ("Light", "")})
            paths.append(p)
        self.assertEqual(moonstack.crossings(paths), [])

    def test_detail_version_is_neutral_16_bit(self):
        rgb = np.stack([SCENE * 0.6, SCENE * 0.7, SCENE * 0.9 + 0.1], -1).astype(np.float32) * 60000
        d = moonstack.detail(rgb)
        self.assertEqual(d.dtype, np.uint16)
        self.assertEqual(d.ndim, 2)
        self.assertLess(int(np.median(d[SCENE == 0])), 500)      # the background to black
        self.assertGreater(int(d.max()), 60000)

    def test_no_moon_is_said_plainly(self):
        self.assertIsNone(moonstack.find_moon(np.zeros((100, 100), np.float32)))

    def test_shifted_wobbly_frames_stack_sharper_than_one_frame(self):
        paths = []
        rng = np.random.default_rng(3)
        for i in range(10):
            p = self.tmp / f"m{i}.fit"
            fits.write_image(p, frame(0.6 + 0.5 * (i % 3), tuple(rng.uniform(-4, 4, 2)), seed=i), {"IMAGETYP": ("Light", "")})
            paths.append(p)
        r = moonstack.stack(paths, keep=0.7)
        self.assertEqual(r["frames"], 10)
        self.assertEqual(r["used"], 7)
        one = frame(0.6 + 0.5, seed=99).astype(np.float32)[slice(*r["box"][:2]), slice(*r["box"][2:])]
        self.assertGreater(moonstack.grade(r["sharp"]), moonstack.grade(one))
        files = moonstack.write(self.tmp / "Moon_test", r["stack"], r["sharp"], "test")
        self.assertEqual(files, ["Moon_test_stack.tif", "Moon_test_sharp.tif", "Moon_test_sharp.png"])

    def test_the_tiff_is_plain_16_bit_and_readable(self):
        a = (np.random.default_rng(1).random((31, 17, 3)) * 65535).astype(np.uint16)
        p = self.tmp / "c.tif"
        moonstack.write_tiff16(p, a, "AstroCave: test")
        lay = gallery._tiff_layout(p)   # noqa: SLF001
        self.assertEqual((lay["w"], lay["h"], lay["bits"], lay["spp"]), (17, 31, 16, 3))
        raw = np.frombuffer(p.read_bytes()[lay["offsets"][0]:lay["offsets"][0] + a.nbytes], "<u2").reshape(a.shape)
        self.assertTrue(np.array_equal(raw, a))
        g = self.tmp / "g.tif"
        moonstack.write_tiff16(g, a[..., 0])
        self.assertEqual(gallery._tiff_layout(g)["spp"], 1)   # noqa: SLF001

    def test_colour_frames_debayer_at_full_size(self):
        raw = np.full((8, 8), 1000, np.uint16)
        rgb = moonstack.debayer_full(raw, "RGGB")
        self.assertEqual(rgb.shape, (8, 8, 3))
        self.assertTrue(np.allclose(rgb[2:-2, 2:-2], 1000))


class FakeRig:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.pos, self.slot, self.names = 900, 5, ["LPro", "AntT", "UV/IR", "Dark", "Raw"]
        self.on, self.gotos, self.moves, self.shots, self.why = False, 0, [], 0, ""
        self.sensitivity = 150.0   # the level a 1 s frame would reach (share of full), gain as set
        self.n = 0
        self.taken_burst = False

    def busy(self):
        return self.why

    def on_moon(self):
        return self.on

    def goto_moon(self):
        self.gotos += 1
        self.on = True

    def centre(self, exposure_s, gain):
        self.centred = getattr(self, "centred", 0) + 1
        return True, "centred: 0.8 arcmin from the middle"

    def _img(self, exposure_s: float):
        blur = 0.5 + abs(self.pos - BEST) / getattr(self, "steps_per_px", 40.0)
        level = min(self.sensitivity * exposure_s, 1.0)
        self.n += 1
        off = getattr(self, "offset", (0.0, 0.0))
        f = frame(blur, (off[0] + 0.3 * (self.n % 3), off[1] - 0.2 * (self.n % 2)), level=level, seed=self.n)
        sky = getattr(self, "sky", 0.0) * min(exposure_s / 0.004, 1.0)   # a twilight sky (share of full at 4 ms)
        return np.clip(f.astype(np.float32) + sky * 65535, 0, 65535).astype(np.uint16) if sky else f

    def shot(self, exposure_s, gain):
        self.shots += 1
        return {"IMAGETYP": "Light"}, self._img(exposure_s)

    def burst(self, n, exposure_s, gain, stop, note):
        self.taken_burst = True
        d = self.tmp / "Moon" / "2026-11-18"
        d.mkdir(parents=True, exist_ok=True)
        out = []
        for i in range(n):
            if stop.is_set():
                break
            p = d / f"Light_Moon_{i:04d}.fit"
            fits.write_image(p, self._img(exposure_s), {"IMAGETYP": ("Light", "")})
            out.append(p)
            note(len(out))
        return out

    def focuser(self):
        return {"position": self.pos, "temperature_c": 1.0, "step": 200, "backlash": 0}

    def focus_to(self, position):
        if getattr(self, "fail_back", False) and self.taken_burst:
            raise RuntimeError("Failed to set position. Error: 5")
        self.moves.append(int(position))
        self.pos = int(position)

    def wheel(self):
        return {"slot": self.slot, "names": self.names}

    def set_filter(self, slot):
        self.slot = slot

    def abort(self):
        pass


class Job(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rig = FakeRig(self.tmp)
        self.done = []
        self.m = moonshot.MoonPicture(self.rig, self.tmp, self.tmp / "state", on_done=self.done.append)
        (self.tmp / "state").mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_job(self, **kw):
        self.m.start(**kw)
        wait(lambda: self.m.job.state != "running", timeout=120, what="the Moon picture")
        return self.m.status()

    def test_refused_off_the_moon_without_go_to_and_while_busy(self):
        with self.assertRaisesRegex(ValueError, "not on the Moon"):
            self.m.start(goto=False)
        self.rig.why = "the plan M 31 is running"
        with self.assertRaisesRegex(ValueError, "M 31"):
            self.m.start(goto=True)
        self.assertEqual(self.rig.gotos, 0)

    def test_a_moon_off_the_edge_is_centred(self):
        self.rig.offset = (0.0, 130.0)      # pushed off the right-hand edge
        st = self.run_job(goto=True, frames=8, filter_slot=3, focus=False)
        self.assertEqual(self.rig.centred, 1)
        self.assertIn("centred", st["centred"])

    def test_focus_not_put_back_still_stacks(self):
        """EAF "Error: 5" putting focus back must not fail the job with frames saved and none stacked"""
        self.rig.fail_back = True
        st = self.run_job(goto=True, frames=8, filter_slot=3)
        self.assertEqual(st["state"], "done", st)
        self.assertTrue(st["files"])
        self.assertTrue(any("not put back" in w and "stacked anyway" in w for w in st["warnings"]), st["warnings"])

    def test_a_bright_sky_takes_60_frames_and_a_neutral_detail_version(self):
        """Dawn crescent: 60 frames in twilight, and the neutral detail version"""
        self.rig.sky = 0.05
        st = self.run_job(goto=True, frames=30, filter_slot=3, focus=False)
        self.assertEqual(st["state"], "done", st)
        self.assertTrue(st["bright_sky"])
        self.assertEqual(st["taken"], 60)
        self.assertTrue(any(f.endswith("_detail.tif") for f in st["files"]), st["files"])
        self.assertTrue(any("earthshine" in w for w in st["warnings"]))

    def test_a_dark_sky_keeps_the_frames_asked_for(self):
        st = self.run_job(goto=True, frames=30, filter_slot=3, focus=False)
        self.assertFalse(st["bright_sky"])
        self.assertEqual(st["taken"], 30)
        self.assertFalse(any(f.endswith("_detail.tif") for f in st["files"]))

    def test_the_whole_press(self):
        st = self.run_job(goto=True, frames=8, filter_slot=3)
        self.assertEqual(st["state"], "done", st)
        self.assertEqual(self.rig.gotos, 1)
        # The Go To has the whole Moon in the frame: not moved (the limb centring walked a dawn crescent away)
        self.assertEqual(getattr(self.rig, "centred", 0), 0)
        self.assertIn("not moved", st["centred"])
        self.assertEqual(st["filter"], "UV/IR")
        # exposure: brought into the band from 4 ms (150 x 0.004 = 0.6 of full: already fine)
        self.assertTrue(moonshot.LEVEL_OK[0] <= st["level"] <= moonshot.LEVEL_OK[1])
        # focus: 60-step sweep (0.3 x 200) round 900, widened up to the best at 1000
        self.assertEqual(st["focus"]["step"], 60)
        self.assertLessEqual(abs(st["focus"]["best"] - BEST), 60)
        # focus and filter put back as they were (a Moon focus is no star focus)
        self.assertEqual(self.rig.pos, 900)
        self.assertEqual(self.rig.slot, 5)
        # the sweep came up to its first position from below
        first = st["focus"]["curve"][0][0]
        self.assertLess(self.rig.moves[0], first)
        self.assertEqual(st["taken"], 8)
        self.assertTrue(any(f.endswith("_sharp.tif") for f in st["files"]))
        self.assertTrue((self.tmp / st["files"][0]).is_file())
        self.assertEqual(self.m.picture().suffix, ".png")
        self.assertEqual(self.done[-1]["state"], "done")
        # remembered for next time: the exposure and this filter's Moon focus
        m2 = moonshot.MoonPicture(self.rig, self.tmp, self.tmp / "state")
        self.assertEqual(m2.memory["focus"]["UV/IR"]["position"], st["focus"]["best"])

    def test_a_focus_far_from_the_start_is_still_reached(self):
        """A sweep started at the star focus, 800 steps from the Moon's, gave up 3 steps past
        its end and remembered that end as the Moon focus. It now walks on until the curve turns over."""
        self.rig.pos = BEST + 450   # past what the old sweep could reach (3 + 3 steps of 60)
        self.rig.steps_per_px = 150.0   # a gentler curve, as measured on a real rig (0.55 -> 6.1 over 540 steps)
        st = self.run_job(goto=True, frames=5, filter_slot=3)
        self.assertEqual(st["state"], "done", st)
        self.assertLessEqual(abs(st["focus"]["best"] - BEST), 60, st["focus"])
        self.assertFalse(any("at its end" in w for w in st["warnings"]), st["warnings"])
        self.assertFalse(self.m.memory["focus"]["UV/IR"]["at_end"])

    def test_a_remembered_focus_starts_the_sweep_at_any_temperature_but_not_an_end_one(self):
        self.m.memory = {"focus": {"UV/IR": {"position": BEST + 20, "temperature_c": 12.0}}}   # 11 degrees away
        st = self.run_job(goto=True, frames=5, filter_slot=3)
        self.assertEqual(st["focus"]["centre"], BEST + 20)
        self.assertIn("another temperature", st["focus"]["from"])
        self.m.memory = {"focus": {"UV/IR": {"position": BEST + 900, "temperature_c": 1.0, "at_end": True}}}
        st = self.run_job(goto=True, frames=5, filter_slot=3)
        self.assertEqual(st["focus"]["centre"], 900)                 # the focuser's position, not the bad end
        self.assertEqual(st["focus"]["from"], "the focuser's position")

    def test_a_stale_moon_focus_gives_way_to_a_newer_star_focus_through_the_same_filter(self):
        """A remembered Moon focus (35100) was 3600 steps from the night's star focus
        (31464) after an EAF slip; the Moon's own focus was 31424. The newer star focus is the sweep's centre."""
        self.m.memory = {"focus": {"UV/IR": {"position": BEST + 3600, "temperature_c": 1.0,
                                             "utc": "2026-11-19T06:00:00Z"}}}
        star = {"position": BEST + 40, "filter": "UV-IR", "utc": "2026-12-04T10:31:48Z", "temperature_c": -5.0}
        self.rig.focuser = lambda: {"position": self.rig.pos, "temperature_c": 1.0, "step": 200, "backlash": 0,
                                    "star_focus": star}
        st = self.run_job(goto=True, frames=5, filter_slot=3)
        self.assertEqual(st["state"], "done", st)
        self.assertEqual(st["focus"]["centre"], BEST + 40)
        self.assertIn("newest star focus", st["focus"]["from"])
        self.assertLessEqual(abs(st["focus"]["best"] - BEST), 60, st["focus"])

    def test_a_newer_or_close_moon_focus_is_kept_and_another_filters_star_focus_is_not_used(self):
        star = {"position": BEST + 3000, "filter": "UV-IR", "utc": "2026-11-01T00:00:00Z"}   # older than the Moon's
        self.rig.focuser = lambda: {"position": self.rig.pos, "temperature_c": 1.0, "step": 200, "backlash": 0,
                                    "star_focus": star}
        self.m.memory = {"focus": {"UV/IR": {"position": BEST + 20, "temperature_c": 1.0, "utc": "2026-11-19T06:00:00Z"}}}
        st = self.run_job(goto=True, frames=5, filter_slot=3)
        self.assertEqual(st["focus"]["centre"], BEST + 20)
        star.update(filter="LPro", utc="2026-12-04T00:00:00Z")                               # newer, other filter
        self.m.memory = {"focus": {"UV/IR": {"position": BEST + 20, "temperature_c": 1.0, "utc": "2026-11-19T06:00:00Z"}}}
        st = self.run_job(goto=True, frames=5, filter_slot=3)
        self.assertEqual(st["focus"]["centre"], BEST + 20)

    def test_the_focus_score_looks_inside_the_moon_not_at_its_bright_limb(self):
        """Focus is judged on the craters, not the bright limb. A frame with a crisp limb and soft craters must score
        below one with soft limb glare and crisp craters."""
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[:400, :400]
        disk = ((yy - 200) ** 2 + (xx - 200) ** 2 < 150 ** 2).astype(np.float32)
        craters = 1.0 + 0.15 * gaussian_filter(rng.standard_normal((400, 400)), 1.0)
        crisp_limb = disk * 3000 * gaussian_filter(craters, 4.0)                  # sharp edge, soft craters
        crisp_craters = gaussian_filter(disk, 6.0) * 3000 * craters               # soft edge, sharp craters
        self.assertGreater(moonstack.focus_grade(crisp_craters), moonstack.focus_grade(crisp_limb))

    def test_a_dim_frame_lengthens_the_exposure(self):
        self.rig.sensitivity = 30.0   # 4 ms -> 12 % of full
        st = self.run_job(goto=True, frames=5, focus=False)
        self.assertEqual(st["state"], "done", st)
        self.assertGreater(st["exposure_ms"], 10.0)
        self.assertTrue(moonshot.LEVEL_OK[0] <= st["level"] <= moonshot.LEVEL_OK[1])

    def test_as_now_on_the_dark_slot_takes_a_plain_filter(self):
        self.rig.slot = 4                                   # left on Dark from the darks
        st = self.run_job(goto=True, frames=5, focus=False)
        self.assertEqual(st["state"], "done", st)
        self.assertEqual(st["filter"], "UV/IR")
        self.assertTrue(any("Dark" in w for w in st["warnings"]))
        self.assertEqual(self.rig.slot, 4)                  # put back as it was

    def test_the_dark_slot_is_refused(self):
        st = self.run_job(goto=True, frames=5, filter_slot=4)
        self.assertEqual(st["state"], "failed")
        self.assertIn("dark", st["error"])

    def test_stop_still_puts_focus_and_filter_back(self):
        slow = self.rig.shot

        def slow_shot(e, g):
            time.sleep(0.05)
            return slow(e, g)
        self.rig.shot = slow_shot
        self.m.start(goto=True, frames=5, filter_slot=3)
        wait(lambda: self.m.job.focus.get("curve"), timeout=30, what="the sweep")
        self.m.stop()
        wait(lambda: self.m.job.state != "running", timeout=30, what="stopped")
        self.assertEqual(self.m.job.state, "stopped")
        self.assertEqual(self.rig.pos, 900)
        self.assertEqual(self.rig.slot, 5)


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class Api(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.c = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_status_and_refusal_off_the_moon(self):
        self.assertEqual(self.c.get("/api/moon/picture").json()["state"], "idle")
        r = self.c.post("/api/moon/picture", json={"goto": False})
        self.assertEqual(r.status_code, 409)
        self.assertIn("not on the Moon", r.json()["detail"])
        self.assertEqual(self.c.get("/api/moon/picture/view").status_code, 404)


class RenamedFilter(unittest.TestCase):
    def test_moon_focus_found_after_a_filter_rename(self):
        """A filter "UV/IR" renamed "UV-IR": the last Moon focus (35280) must still be found."""
        from acave_api.moonshot import remembered_focus
        mem = {"UV/IR": {"position": 35280, "utc": "2026-11-20T01:00:00Z"},
               "uvir": {"position": 35100, "utc": "2026-11-01T01:00:00Z"},
               "Raw": {"position": 34408, "utc": "2026-11-23T01:00:00Z"}}
        self.assertEqual(remembered_focus(mem, "UV-IR")["position"], 35280)   # the newest of the matching names
        self.assertEqual(remembered_focus(mem, "Raw")["position"], 34408)
        self.assertIsNone(remembered_focus(mem, "AntT"))


if __name__ == "__main__":
    unittest.main()
