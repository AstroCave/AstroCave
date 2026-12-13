import math
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401
import numpy as np
from acave_api import suncentre
from acave_api.suncentre import SunCentre, find_disk


def disk_image(x, y, r=40, w=320, h=240, level=40000):
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.full((h, w), 300.0)
    a[(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = level
    return a.astype(np.uint16)


class FindDiskTests(unittest.TestCase):
    def test_finds_the_disk_and_ignores_an_empty_frame(self):
        d = find_disk(disk_image(100, 150))
        self.assertAlmostEqual(d["x"], 100, delta=1)
        self.assertAlmostEqual(d["y"], 150, delta=1)
        self.assertIsNone(find_disk(np.random.default_rng(1).normal(300, 5, (240, 320))))


class Sky:
    """A disk that moves on the sensor as the mount moves: the camera turned 30 deg and mirrored (as on a pier side)."""

    def __init__(self, x0, y0):
        self.pos = np.array([x0, y0], float)
        a = math.radians(30)
        self.west = np.array([math.cos(a), math.sin(a)]) * 12.0      # px per second of a move west
        self.north = np.array([math.sin(a), -math.cos(a)]) * -12.0   # mirrored
        self.moves = []
        self.dec_slack, self._slack_left, self._dec_way = 0.0, 0.0, None   # Dec backlash, seconds of move
        self.north_skew = None   # every north move goes this way instead (a bad axis)

    def nudge(self, direction, seconds, rate):
        v = {"west": self.west, "east": -self.west, "north": self.north, "south": -self.north}[direction]
        moved = seconds
        if direction in ("north", "south"):
            if direction != self._dec_way:            # turning round: the gears' slack first
                self._dec_way, self._slack_left = direction, self.dec_slack
            eaten = min(self._slack_left, seconds)
            self._slack_left -= eaten
            moved = seconds - eaten
            if self.north_skew is not None:
                v = self.north_skew if direction == "north" else -self.north_skew
        self.pos += v * moved * (float(str(rate).rstrip("x")) / 20.0 if rate else 1.0)   # 12 px/s is at 20x
        self.moves.append((direction, round(seconds, 2)))
        return {}


class SkyTests(unittest.TestCase):
    """Clouds and trees both dim the Sun; centring must tell them apart."""

    def sc(self, above_line):
        sc = SunCentre(None, SimpleNamespace(), lambda: 2.23)
        sc.where = lambda: (20.0, 224.0, 20.0 - above_line)
        return sc

    def feed(self, sc, levels, step):
        t0 = time.monotonic()
        for i, v in enumerate(levels):   # brightness readings, ``step`` seconds apart, ending now
            sc._seen.append((t0 - (len(levels) - 1 - i) * step, v, ""))
        sc._clear_level = max(v for _, v, _k in sc._seen)

    def test_clear_cloud_and_trees(self):
        sc = self.sc(10.0)
        self.feed(sc, [1.0, 1.0, 0.98], 2)
        self.assertEqual(sc.sky()["state"], "clear")
        sc = self.sc(10.0)                                   # well above the line, dimmed for a long time: cloud
        self.feed(sc, [1.0] + [0.2] * 50, 2)
        self.assertEqual(sc.sky()["state"], "cloud")
        sc = self.sc(0.8)                                    # near the line, just dimmed: could be a cloud yet
        self.feed(sc, [1.0, 1.0, 0.3, 0.25], 2)
        self.assertEqual(sc.sky()["state"], "cloud")
        sc = self.sc(0.8)                                    # near the line and dim for over a minute: trees
        self.feed(sc, [1.0] + [0.2] * 40, 2)
        s = sc.sky()
        self.assertEqual(s["state"], "trees", s)
        self.assertIn("horizon line", s["why"])
        sc = self.sc(-1.5)                                   # under the line: trees straight away
        self.feed(sc, [1.0, 0.1], 2)
        self.assertEqual(sc.sky()["state"], "trees")

    def test_branches_across_a_bright_disk_are_trees(self):
        """Branches across half the disk once read "clear" (its brightest pixels were as bright as ever)."""
        clear = disk_image(160, 120, r=60)
        self.assertLess(find_disk(clear)["covered"], suncentre.COVERED)
        branches = clear.copy()
        branches[60:180:20, :] = 300                       # dark bands across it, 5 px each
        for k in range(1, 5):
            branches[60 + k:180 + k:20, :] = 300
        twig = find_disk(branches)
        self.assertGreater(twig["covered"], suncentre.COVERED, twig)
        sc = self.sc(3.0)
        self.feed(sc, [1.0, 1.0, 1.0], 2)
        sc.note_cover(twig)
        s = sc.sky()
        self.assertEqual(s["state"], "trees", s)
        self.assertIn("partly behind trees", s["why"])
        # Mottled cloud across 32 % of the disk, 16 deg above the line, read "trees"
        sc = self.sc(16.0)
        self.feed(sc, [1.0, 1.0, 1.0], 2)
        sc.note_cover(twig)
        s = sc.sky()
        self.assertEqual(s["state"], "cloud", s)
        self.assertIn("cloud across", s["why"])
        sc.note_cover(find_disk(clear))
        self.assertEqual(sc.sky()["state"], "clear")
        self.assertIsNone(find_disk(disk_image(20, 120, r=60))["covered"])   # off the frame's edge: unknown

    def test_one_odd_bright_frame_does_not_make_a_clear_sky_cloud(self):
        """A frame from a video's start can read 3x too bright; the sky said "cloud" for 5 minutes."""
        sc = self.sc(18.0)
        sc.note_level(1.0)
        sc.note_level(3.0)                                   # the odd one
        for _ in range(10):
            sc.note_level(1.0)
        self.assertEqual(sc.sky()["state"], "clear")
        for _ in range(10):
            sc.note_level(0.3)                               # a real cloud still shows
        self.assertEqual(sc.sky()["state"], "cloud")

    def test_says_trees_or_cloud_when_the_sun_cannot_be_seen(self):
        """Behind the trees, Focus the Sun once said "cloud, or off the centre field"."""
        sc = self.sc(-1.7)                                   # under the line and dim: trees
        self.feed(sc, [1.0, 0.08], 2)
        self.assertIn("behind the trees", sc.why_no_sun("x"))
        sc = self.sc(15.0)
        self.feed(sc, [1.0] + [0.2] * 5, 2)
        self.assertIn("cloud in front of the Sun", sc.why_no_sun("x"))
        sc = self.sc(15.0)
        self.assertEqual(sc.why_no_sun("x"), "x")            # nothing known: the plain reason

    def test_binned_stills_and_full_resolution_video_are_not_compared(self):
        """Centring's 2x2 stills read 3x brighter a pixel than centre-field video: a clear Sun was "cloud"."""
        sc = self.sc(17.0)
        for _ in range(6):
            sc.note_level(3.0, "still2")                     # centring
        for _ in range(6):
            sc.note_level(1.0, "video1")                     # then video, the same clear Sun
        self.assertEqual(sc.sky()["state"], "clear")
        for _ in range(6):
            sc.note_level(0.3, "video1")                     # a cloud on the video still shows
        self.assertEqual(sc.sky()["state"], "cloud")

    def test_an_exposure_change_is_not_a_cloud(self):
        """Video went from 1 to 2.94 ms; a frame still at 1 ms, labelled 2.94, read as cloud."""
        sc = self.sc(10.0)
        sc.keep, sc.active = False, lambda: True
        frame = np.full(1000, 100, np.uint8).tobytes()      # the same Sun, 1 ms frames
        sc.video_frame(frame, 40, 25, 1, "centre", exposure_ms=1.0, gain=0)
        sc._watched_at = 0.0
        sc.video_frame(frame, 40, 25, 1, "centre", exposure_ms=2.94, gain=0)   # labelled with the new exposure
        self.assertEqual(len(sc._seen), 0)                  # waited for frames at the new exposure
        self.assertNotEqual(sc.sky()["state"], "cloud")
        sc._watch_quiet = 0.0                               # settled: frames are read again
        sc.video_frame(np.full(1000, 250, np.uint8).tobytes(), 40, 25, 1, "centre", exposure_ms=2.94, gain=0)
        self.assertEqual(len(sc._seen), 1)


class ReadingTests(unittest.TestCase):
    """The Sun watch's reading: fresh only with both a cover and a brightness just measured."""

    def test_fresh_and_stale(self):
        sc = SunCentre(None, SimpleNamespace(), lambda: 2.23)
        self.assertFalse(sc.reading()["fresh"])
        sc.note_level(0.12, "video2")
        self.assertFalse(sc.reading()["fresh"])                     # no cover yet
        sc.note_cover({"covered": -0.05})
        r = sc.reading()
        self.assertTrue(r["fresh"])
        self.assertEqual((r["covered"], r["level"], r["kind"], r["brightness"]), (-0.05, 0.12, "video2", 1.0))
        sc._cover = (sc._cover[0] - 60, -0.05)                      # noqa: SLF001 - a minute old
        self.assertFalse(sc.reading()["fresh"])
        self.assertIsNone(sc.reading()["covered"])


class SunMeasuresTheTreesTests(unittest.TestCase):
    def test_sightings_reach_the_horizon_learner(self):
        """The Sun can go behind trees above the drawn line (at 17.6 deg where the line said 11.5)."""
        told = []
        sc = SunCentre(None, SimpleNamespace(), lambda: 2.23)
        sc.where = lambda: (20.0, 224.0, 21.5)              # the Sun 1.5 deg under the drawn line
        sc.on_sky = lambda *a: told.append(a)
        sc.note_cover({"covered": 0.0})                      # the whole disk seen just now
        sc.note_level(1.0)                                   # bright, under the line: in view lower than the line
        sc._cover = None
        sc.note_level(0.1)                                   # dimmed under the line: behind the trees
        self.assertEqual([a[0] for a in told], ["clear", "trees"])
        self.assertEqual(told[0][1:], (20.0, 224.0, 21.5))
        sc.note_level(0.1)
        self.assertEqual(len(told), 2)                       # the same again: not repeated (5 min)


    def test_bright_only_beside_older_tree_frames_teaches_nothing(self):
        """After 5 minutes in the trees, the brightest recent frame was itself one through them; a dim Sun read
        "bright" (2.0x) and the line was to be lowered where the disk was 40-67 % covered."""
        told = []
        sc = SunCentre(None, SimpleNamespace(), lambda: 2.23)
        sc.where = lambda: (15.7, 228.5, 16.1)
        sc.on_sky = lambda *a: told.append(a)
        sc.note_level(0.05)
        sc.note_level(0.1)                                   # twice the dim reference: "bright", but no disk seen
        self.assertEqual([a[0] for a in told if a[0] == "clear"], [])
        sc.note_cover({"covered": 0.4})                      # 40 % covered just now: not in view either
        sc.note_level(0.1)
        self.assertEqual([a[0] for a in told if a[0] == "clear"], [])


class SunThroughBranchesTests(unittest.TestCase):
    def test_a_round_patch_through_a_gap_at_80_percent_does_not_lower_the_line(self):
        """The Sun through a gap in the branches read 0.8 of clear and its visible part looked whole;
        the line was to be lowered at az 228 where the camera saw the disk 60 % covered."""
        told = []
        sc = SunCentre(None, SimpleNamespace(), lambda: 2.23)
        sc.where = lambda: (15.9, 228.0, 16.5)
        sc.on_sky = lambda *a: told.append(a)
        sc.note_level(1.0)                                   # the clear Sun, earlier
        sc.note_cover({"covered": 0.05})                     # "whole" just now ...
        sc.note_level(0.8)                                   # ... but only 80 % as bright
        self.assertEqual([a[0] for a in told if a[0] == "clear"], [])
        sc.note_cover({"covered": 0.05})
        sc.note_level(0.97)                                  # truly clear: it may teach
        self.assertEqual([a[0] for a in told if a[0] == "clear"], ["clear"])


class PictureTests(unittest.TestCase):
    """Which way north and east point in the picture, from the centring's test moves."""

    def picture(self, west, north):
        sc = SunCentre(None, SimpleNamespace(), lambda: 2.23)
        sc.m, sc._m_pier = np.column_stack([np.array(west, float), np.array(north, float)]), "PIER_EAST"
        return sc.picture()

    def test_north_up_east_left(self):
        # a nudge west moves the disk east (left), a nudge north moves it south (down)
        p = self.picture(west=(-3, 0), north=(0, 3))
        self.assertEqual({k: p[k] for k in ("north_deg", "east_deg", "mirrored", "pier")},
                         {"north_deg": 0.0, "east_deg": 270.0, "mirrored": False, "pier": "PIER_EAST"})

    def test_turned_and_mirrored(self):
        p = self.picture(west=(0, -3), north=(-3, 0))      # north to the right, east up
        self.assertEqual((p["north_deg"], p["east_deg"], p["mirrored"]), (90.0, 0.0, False))
        p = self.picture(west=(3, 0), north=(0, 3))        # north up, east right: seen in a mirror
        self.assertEqual((p["north_deg"], p["east_deg"], p["mirrored"]), (0.0, 90.0, True))

    def test_a_reversed_north_nudge_is_turned_back(self):
        """A rig with a diagonal (mirrored picture): on pier west the "north" nudge moved the scope
        south, the measure read north half round and unmirrored, and the pictures were turned wrong."""
        sc = SunCentre(None, SimpleNamespace(), lambda: 2.23)
        sc._mirror = True                                   # the rig's picture is mirrored (diagonal)
        sc.m, sc._m_pier = np.column_stack([np.array((3, 0), float), np.array((0, -3), float)]), "PIER_WEST"
        p = sc.picture()   # read as is: north down, east right, not mirrored; really north up, east right: mirrored
        self.assertEqual((p["north_deg"], p["east_deg"], p["mirrored"]), (0.0, 90.0, True))
        self.assertTrue(p["north_nudge_reversed"])
        sc._mirror = False
        self.assertNotIn("north_nudge_reversed", sc.picture())   # agrees with the rig: as measured

    def test_nothing_before_learning(self):
        self.assertIsNone(SunCentre(None, SimpleNamespace(), lambda: 2.23).picture())


class CentreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.sky = Sky(120, 160)
        sky, tmp = self.sky, self.tmp

        @contextmanager
        def exclusive(timeout=0):
            yield "Cam"

        def frame(dev, cap, index, keep=False):
            p = tmp / f"f{time.monotonic_ns()}.fit"
            p.write_bytes(b"x")
            cap.path = str(p)
            frame.images[str(p)] = disk_image(*sky.pos)
            return {}
        frame.images = {}
        self.cam = SimpleNamespace(exclusive=exclusive, configure=lambda *a: None, frame=frame, capture=None)
        self.mount = SimpleNamespace(device=lambda: "Mount", nudge=sky.nudge,
                                     mcfg=SimpleNamespace(max_nudge_s=10.0))
        old = suncentre.fitsio.read_image
        suncentre.fitsio.read_image = lambda p: ({}, frame.images.pop(str(p)))
        self.addCleanup(setattr, suncentre.fitsio, "read_image", old)

    def test_a_half_written_frame_is_read_again_not_the_end_of_the_search(self):
        # A "not a FITS file (no END card)" read in the second the
        # camera saved it ended the whole search. Now the read waits for the file to complete
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        good = suncentre.fitsio.read_image
        tries = []

        def flaky(p):
            tries.append(p)
            if len(tries) <= 2:
                raise ValueError(f"{p}: not a FITS file (no END card)")
            return good(p)
        suncentre.fitsio.read_image = flaky
        img = sc._raw(0.01)
        self.assertEqual(len(tries), 3)                 # read again until whole, same frame
        self.assertGreater(float(img.max()), 0.0)

    def test_a_frame_that_never_completes_is_taken_again_then_the_look_fails_cleanly(self):
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        old_wait, suncentre.READ_WAIT_S = suncentre.READ_WAIT_S, 0.3
        self.addCleanup(setattr, suncentre, "READ_WAIT_S", old_wait)
        shots = []
        frame = self.cam.frame

        def counting(dev, cap, index, keep=False):
            shots.append(1)
            return frame(dev, cap, index, keep)
        self.cam.frame = counting

        def broken(p):
            raise ValueError("no END card")
        suncentre.fitsio.read_image = broken
        with self.assertRaises(suncentre.DeviceError) as e:
            sc._raw(0.01)
        self.assertEqual(len(shots), 2)                 # taken once more before giving up
        self.assertIn("could not be read", str(e.exception))

    def wait(self, sc):
        end = time.time() + 20
        while sc.run.state == "running" and time.time() < end:
            time.sleep(0.02)

    def test_learns_the_directions_then_centres(self):
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        synced = []
        self.mount.sync = lambda ra, dec: synced.append((ra, dec))
        sc.sun_radec = lambda: (14.2, -13.3)
        sc.start(confirm=True)
        self.wait(sc)
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertEqual(synced, [(14.2, -13.3)])        # the mount told where the Sun really is (sky map, Go Tos)
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])), 3.0)      # in the middle of the 320x240 frame
        self.assertEqual([d for d, _ in self.sky.moves[:2]], ["west", "north"])   # the two test moves first

    def test_centres_a_half_moon_on_its_limb(self):
        """Centring a half Moon on its bright part hung waiting for "the whole disk"; on the limb's
        circle it centres the whole Moon (and syncs the mount to the Moon)."""
        import test_suncentre as me
        old = me.disk_image
        me.disk_image = half_moon_image
        self.addCleanup(setattr, me, "disk_image", old)
        sc = SunCentre(self.cam, self.mount, lambda: 12.0)   # the Moon 40 px in radius in these frames
        sc.lit = lambda: 0.5
        synced = []
        self.mount.sync = lambda ra, dec: synced.append((ra, dec))
        sc.sun_radec = lambda: (3.1, 18.0)
        sc.start(confirm=True)
        self.wait(sc)
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])), 3.0)   # the whole Moon in the middle
        self.assertEqual(synced, [(3.1, 18.0)])

    def test_keeps_the_sun_centred_in_live_video(self):
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.start(confirm=True)
        self.wait(sc)
        self.assertTrue(sc.status()["learned"])
        n = len(self.sky.moves)
        from acave_api import suncentre as mod
        mod.KEEP_EVERY_S = 0.0
        self.addCleanup(setattr, mod, "KEEP_EVERY_S", 2.0)
        self.sky.pos += [40, -25]                       # the mount's tracking drifts: the disk wanders off

        def video():   # a whole-field frame of this (mono) camera, binned 2x2 as centring's frames
            raw = (disk_image(*self.sky.pos) / 256).astype(np.uint8)
            return raw.tobytes(), raw.shape[1], raw.shape[0]
        for _ in range(12):
            data, w, h = video()
            sc.video_frame(data, w, h, 2, "whole")
            time.sleep(0.05)
        self.assertGreater(len(self.sky.moves), n)      # it corrected
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])), 12.0)
        self.assertGreaterEqual(sc.status()["kept"]["corrections"], 1)
        sc.settings(keep=False)
        self.sky.pos += [60, 60]
        n = len(self.sky.moves)
        for _ in range(5):
            sc.video_frame(*video(), 2, "whole")
        self.assertEqual(len(self.sky.moves), n)        # switched off: no moves

    def test_keep_centred_never_moves_on_unsafe_ground(self):
        """Keep-centred once moved the mount 8 s and 6 s on its own, reading a part disk as "39.7 arcmin
        off" with directions learned on the other side of the pier. None of these may move it now."""
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.start(confirm=True)
        self.wait(sc)
        from acave_api import suncentre as mod
        mod.KEEP_EVERY_S = 0.0
        self.addCleanup(setattr, mod, "KEEP_EVERY_S", 2.0)

        def feed(n=8):
            for _ in range(n):
                raw = (disk_image(*self.sky.pos) / 256).astype(np.uint8)
                sc.video_frame(raw.tobytes(), raw.shape[1], raw.shape[0], 2, "whole")
                time.sleep(0.03)
        start = self.sky.pos.copy()
        # 1. the other side of the pier
        sc._pier = lambda: "PIER_EAST" if sc._m_pier != "PIER_EAST" else "PIER_WEST"
        self.sky.pos = start + [30, -20]; n = len(self.sky.moves); feed()
        self.assertEqual(len(self.sky.moves), n, "moved with directions from the other pier side")
        sc._pier = lambda: sc._m_pier
        # 2. after a reconnection of the mount
        self.mount.reconnected = {"utc": "now"}; n = len(self.sky.moves); feed()
        self.assertEqual(len(self.sky.moves), n, "moved after a reconnection")
        self.mount.reconnected = None
        # 3. too far off to trust
        self.sky.pos = start + [140, 0]; n = len(self.sky.moves); feed()
        self.assertEqual(len(self.sky.moves), n, "moved on a huge offset")
        # 4. the disk partly out of the frame
        self.sky.pos = np.array([300.0, 120.0]); n = len(self.sky.moves); feed()
        self.assertEqual(len(self.sky.moves), n, "moved on a part disk")

    def test_a_measure_that_flips_the_mirroring_has_its_north_reversed(self):
        """One measure read the picture not mirrored, a later one mirrored. The optics cannot
        change that: the mount's north nudge is reversed on one pier side (checked against SDO). The
        rig keeps its mirror; a contradicting measure is kept for moving, its north turned back for pictures."""
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.mirror_file = self.tmp / "mirror.json"
        sc.start(confirm=True)
        self.wait(sc)
        first = sc.picture()["mirrored"]
        self.assertTrue(sc.mirror_file.exists())
        sc.m = None                       # measure again
        self.sky.north = -self.sky.north  # this time the picture reads the other way round
        sc.start(confirm=True)
        self.wait(sc)
        self.assertIsNotNone(sc.status()["mirror_conflict"])
        self.assertIsNotNone(sc.m)        # kept: its directions are right for moving
        p = sc.picture()
        self.assertEqual(p["mirrored"], first)                 # the rig's mirror, not the measure's
        self.assertTrue(p["north_nudge_reversed"])
        sc2 = SunCentre(self.cam, self.mount, lambda: 2.23)   # after a restart the rig still knows
        sc2.mirror_file = sc.mirror_file
        self.assertEqual(sc2._mirror_ref(), first)

    def test_the_mirror_can_be_set_by_hand_and_the_next_centring_measures_again(self):
        """The mirror kept from the first measure was wrong (SDO): set by hand, kept over restarts."""
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.mirror_file = self.tmp / "mirror.json"
        sc.start(confirm=True)
        self.wait(sc)
        was = sc.picture()["mirrored"]
        self.assertEqual(sc.set_mirror(not was), {"mirrored": not was})
        self.assertIsNone(sc.m)                                  # measured again at the next centring
        sc.start(confirm=True)
        self.wait(sc)
        self.assertEqual(sc.picture()["mirrored"], not was)
        self.assertTrue(sc.picture().get("north_nudge_reversed"))
        sc2 = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc2.mirror_file = sc.mirror_file
        self.assertEqual(sc2._mirror_ref(), not was)

    def test_slack_in_the_north_move_is_measured_again(self):
        """A measure read north 95 deg off (SDO). A 1 s north test move that loses most of itself
        to Dec backlash is too short: measured again, each move after one the same way, it reads right."""
        self.sky.dec_slack = 0.7
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        with self.assertLogs("acave_api.suncentre", "INFO") as logs:
            sc.start(confirm=True)
            self.wait(sc)
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertIn("do not agree", "\n".join(logs.output))
        self.assertIn("px/s", "\n".join(logs.output))          # the vectors are in the log
        self.assertIsNone(sc.status()["orientation_unsure"])
        p = sc.picture()
        self.assertIsNotNone(p)
        truth = (math.degrees(math.atan2(-self.sky.north[0], self.sky.north[1])) + 360) % 360   # -north, clockwise
        self.assertLess(abs((p["north_deg"] - truth + 180) % 360 - 180), 3.0, p)
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])), 3.0)

    def test_test_moves_that_never_agree_centre_without_an_orientation(self):
        """A north move that goes 40 deg the wrong way each time: centred, but no picture orientation kept (a
        wrong one turns every picture), and the next centring measures again."""
        a = math.radians(30 + 40)
        self.sky.north_skew = np.array([math.sin(a), -math.cos(a)]) * -12.0
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.mirror_file = self.tmp / "mirror.json"
        sc.start(confirm=True)
        self.wait(sc)
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertIn("orientation was not measured", sc.run.step)
        self.assertIsNotNone(sc.status()["orientation_unsure"])
        self.assertIsNone(sc.picture())
        self.assertIsNone(sc.m)
        self.assertFalse(sc.mirror_file.exists())                # no mirror learned from it either
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])), 3.0)

    def test_square_test_moves_are_not_measured_twice(self):
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.start(confirm=True)
        self.wait(sc)
        self.assertEqual([d for d, _ in self.sky.moves[:3]][:2], ["west", "north"])
        self.assertNotIn(("east", 1.0), self.sky.moves[:4])    # no going back for a second measure
        self.assertIsNone(sc.status()["orientation_unsure"])

    def test_keeps_it_centred_in_the_centre_field_too(self):
        """Keep-centred used to read only whole-field video; the centre field (full detail) is the usual view."""
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.start(confirm=True)
        self.wait(sc)
        from acave_api import suncentre as mod
        mod.KEEP_EVERY_S = 0.0
        self.addCleanup(setattr, mod, "KEEP_EVERY_S", 2.0)
        self.sky.pos += [-35, 30]
        n = len(self.sky.moves)
        for _ in range(12):   # the centre field: the same middle of the sensor at twice the resolution (binning 1)
            raw = np.repeat(np.repeat((disk_image(*self.sky.pos) / 256).astype(np.uint8), 2, axis=0), 2, axis=1)
            sc.video_frame(raw.tobytes(), raw.shape[1], raw.shape[0], 1, "centre")
            time.sleep(0.05)
        self.assertGreater(len(self.sky.moves), n)
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])), 12.0)

    def test_centres_by_itself_after_a_go_to(self):
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        op = SimpleNamespace(state="running")
        sc.centre_after(op)
        time.sleep(0.2)
        self.assertEqual(self.sky.moves, [])            # not while the Go To runs
        op.state = "done"
        end = time.time() + 20
        while (sc.run.state != "done") and time.time() < end:
            time.sleep(0.05)
        self.assertEqual(sc.run.state, "done", sc.run.error)

    def test_second_centring_reuses_the_directions_on_the_same_pier_side(self):
        self.mount.status = lambda: {"position": {"pier_side": "PIER_WEST"}}
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.start(confirm=True)
        self.wait(sc)
        self.sky.pos += [30, 20]
        n = len(self.sky.moves)
        sc.start(confirm=True)
        self.wait(sc)
        self.assertEqual(sc.run.state, "done", sc.run.error)
        second = self.sky.moves[n:]
        self.assertLessEqual(len(second), 2)                 # straight to the middle: no west/north test moves
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])), 3.0)

    def test_a_new_solar_session_or_a_rotator_turn_measures_again(self):
        # A CAA not where it said turned every Sun picture; north is measured on the Sun each session
        self.mount.status = lambda: {"position": {"pier_side": "PIER_WEST"}}
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        session, rot = [time.time() - 10], [97.0]
        sc.session_start, sc.rotator_angle = (lambda: session[0]), (lambda: rot[0])

        def centre_and_count_test_moves():
            self.sky.pos += [30, 20]
            n = len(self.sky.moves)
            sc.start(confirm=True)
            self.wait(sc)
            self.assertEqual(sc.run.state, "done", sc.run.error)
            return [d for d, _ in self.sky.moves[n:n + 2]] == ["west", "north"]

        self.assertTrue(centre_and_count_test_moves())
        pic = sc.picture()
        self.assertTrue(pic["this_session"])
        self.assertEqual(pic["rotator_deg"], 97.0)
        self.assertTrue(pic["measured_utc"].endswith("Z"))
        self.assertFalse(centre_and_count_test_moves())        # same session, same rotator: reused
        rot[0] = 127.0                                          # the rotator turned
        self.assertFalse(sc.picture()["this_session"])
        self.assertTrue(centre_and_count_test_moves())
        session[0] = time.time() + 1                            # a new solar session
        self.assertFalse(sc.picture()["this_session"])
        time.sleep(1.1)
        self.assertTrue(centre_and_count_test_moves())
        self.assertTrue(sc.picture()["this_session"])

    def test_a_centring_that_fails_keeps_no_direction_measure(self):
        # The measure was once kept from a centring that then failed (trees), and turned the day's recordings
        from acave_api import suncentre as mod
        mod.CLOUD_RETRY_S, mod.CLOUD_WAIT_S = 0.02, 0.2
        self.addCleanup(setattr, mod, "CLOUD_RETRY_S", 5.0)
        self.addCleanup(setattr, mod, "CLOUD_WAIT_S", 120.0)
        frame, n = self.cam.frame, {"k": 0}

        def sun_goes(dev, cap, index, keep=False):   # after the reference and the two test moves: no Sun
            out = frame(dev, cap, index, keep)
            n["k"] += 1
            if n["k"] > 3:
                frame.images[cap.path] = frame.images[cap.path] * 0
            return out
        self.cam.frame = sun_goes
        self.sky.pos += [30, 20]
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.start(confirm=True)
        self.wait(sc)
        self.assertEqual(sc.run.state, "failed")
        self.assertIsNone(sc.picture())

    def test_waits_for_a_passing_cloud(self):
        """Thin cloud came and went; centring gave up at the first dim frame."""
        from acave_api import suncentre as mod
        mod.CLOUD_RETRY_S = 0.05
        self.addCleanup(setattr, mod, "CLOUD_RETRY_S", 5.0)
        frame = self.cam.frame
        dim = {"n": 0}

        def cloudy(dev, cap, index, keep=False):   # the 2nd and 3rd frames: the Sun at a tenth (a cloud)
            out = frame(dev, cap, index, keep)
            dim["n"] += 1
            if dim["n"] in (2, 3):
                img = frame.images[cap.path]
                frame.images[cap.path] = (img / 10).astype(img.dtype)
            return out
        cloudy.images = frame.images
        self.cam.frame = cloudy
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.start(confirm=True)
        self.wait(sc)
        self.assertEqual(sc.run.state, "done", sc.run.error)

    def test_centres_in_broken_cloud_on_a_whole_disk(self):
        """In broken cloud the Sun's brightness changed from frame to frame faster than the exposure
        followed; centring sat "waiting for it to clear" through the breaks. A disk seen whole is good to centre
        on, however bright; one whose coverage is unknown (off the frame's edge) still has to match."""
        from acave_api import suncentre as mod
        mod.CLOUD_RETRY_S, mod.CLOUD_WAIT_S = 0.01, 0.2
        self.addCleanup(setattr, mod, "CLOUD_RETRY_S", 5.0)
        self.addCleanup(setattr, mod, "CLOUD_WAIT_S", 120.0)
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        peaks = iter([20000.0, 9000.0, 31000.0] * 20)
        sc._shot = lambda: ({"x": 100.0, "y": 80.0, "px": 5000, "peak": next(peaks), "covered": -0.09}, (320, 240))
        disk, _ = sc._clear_shot(like={"peak": 40000.0})                # whole: taken at once
        self.assertEqual(disk["peak"], 20000.0)
        sc._shot = lambda: ({"x": 5.0, "y": 80.0, "px": 5000, "peak": next(peaks), "covered": None}, (320, 240))
        with self.assertRaisesRegex(Exception, "brightness changed"):
            sc._clear_shot(like={"peak": 90000.0})                        # coverage unknown: must match

    def test_needs_confirming_and_a_sun_in_view(self):
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        with self.assertRaisesRegex(Exception, "confirming"):
            sc.start(confirm=False)
        self.sky.pos = np.array([-5000.0, -5000.0])                        # far out of the frame
        from unittest import mock
        with mock.patch.object(suncentre, "RASTER_MAX_DEG", 0.5):         # it rasters first
            sc.start(confirm=True)
            self.wait(sc)
        self.assertEqual(sc.run.state, "failed")
        self.assertIn("Sun not in the field", sc.run.error)
        self.assertIn("Sun not in the field within", sc.run.error)
        self.assertLess(np.hypot(*(self.sky.pos - [-5000.0, -5000.0])), 1.0)   # back where it started



def half_moon_image(x, y, r=40, w=320, h=240):
    """A half Moon: only the disk's right half lit, darker towards the terminator (its middle 0.42 r off)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    a = np.full((h, w), 300.0)
    lit = ((xx - x) ** 2 + (yy - y) ** 2 <= r * r) & (xx > x)
    a[lit] = 8000 + 32000 * np.clip((xx[lit] - x) / (0.3 * r), 0, 1) ** 0.5
    return a.astype(np.uint16)


class MoonLimbTests(unittest.TestCase):
    """Moon centring: a partly lit Moon is centred on its limb's circle."""

    def test_the_limb_fit_finds_the_whole_moons_centre(self):
        img = half_moon_image(150, 110)
        d = suncentre.moon_disk(img, radius_px=40)
        self.assertLess(math.hypot(d["x"] - 150, d["y"] - 110), 1.5)
        self.assertAlmostEqual(d["r"], 40, delta=2)
        self.assertEqual(d["covered"], 0.0)
        f = find_disk(img)
        self.assertGreater(f["x"] - 150, 10)          # the bright part's middle: well off (why it hung)

    def test_off_the_frame_the_centre_is_still_given_but_not_whole(self):
        d = suncentre.moon_disk(half_moon_image(300, 110), radius_px=40)
        self.assertIsNone(d["covered"])
        self.assertLess(abs(d["x"] - 300), 3)

    def test_nothing_on_an_empty_frame(self):
        self.assertIsNone(suncentre.moon_disk(np.random.default_rng(2).normal(300, 5, (240, 320))))


def sky_image(x, y, r=40, w=320, h=240):
    """The disk where it is (maybe off the frame) and its glow: scattered light falling off around it."""
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - x, yy - y)
    a = 300.0 + 9000.0 * np.exp(-((np.maximum(d - r, 0)) / 160.0) ** 2)
    a[d <= r] = 40000.0
    return np.clip(a, 0, 65535).astype(np.uint16)


class SearchTests(unittest.TestCase):
    """After a Go To the Sun can be outside the frame (only its glow in a corner). Centring then does what a
    person would do by hand: follow the glow with the directions measured on the spot."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        sky, tmp = None, self.tmp

        @contextmanager
        def exclusive(timeout=0):
            yield "Cam"

        def frame(dev, cap, index, keep=False):
            p = tmp / f"f{time.monotonic_ns()}.fit"
            p.write_bytes(b"x")
            cap.path = str(p)
            frame.images[str(p)] = (sky_image if frame.glow else lambda x, y: disk_image(x, y))(*self.sky.pos)
            return {}
        frame.images, frame.glow = {}, True
        self.frame = frame
        from unittest import mock
        # the simulated Sun is 40 px across in radius at 2.23 arcsec a pixel, binned 2: its size for the disk check
        p = mock.patch.object(suncentre, "DISK_RADIUS_ARCMIN", 40 * 2.23 * suncentre.BINNING / 60.0)
        p.start()
        self.addCleanup(p.stop)
        self.cam = SimpleNamespace(exclusive=exclusive, configure=lambda *a: None, frame=frame, capture=None)
        old = suncentre.fitsio.read_image
        suncentre.fitsio.read_image = lambda p: ({}, frame.images.pop(str(p)))
        self.addCleanup(setattr, suncentre.fitsio, "read_image", old)

    def run_centre(self, x0, y0):
        # the simulated sky moves 12 px a second (a real one ~80): its degrees are worth fewer pixels, so the cap on
        # how far the search may wander is scaled to match
        from unittest import mock
        p = mock.patch.object(suncentre, "SEARCH_MAX_DEG", 12.0)
        p.start()
        self.addCleanup(p.stop)
        self.sky = Sky(x0, y0)
        self.mount = SimpleNamespace(device=lambda: "Mount", nudge=self.sky.nudge, mcfg=SimpleNamespace(max_nudge_s=10.0))
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.sun_radec = lambda: (14.2, -13.3)
        self.mount.sync = lambda ra, dec: None
        sc.start(confirm=True)
        end = time.time() + 30
        while sc.run.state == "running" and time.time() < end:
            time.sleep(0.02)
        return sc

    def test_finds_a_sun_outside_the_frame_by_its_glow_and_centres_it(self):
        sc = self.run_centre(-150, 330)   # beyond the lower-left corner of the 320x240 frame
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])) * 2.23 * suncentre.BINNING / 60, suncentre.DONE_ARCMIN)   # centring's own tolerance
        self.assertEqual([d for d, _ in self.sky.moves[:2]], ["west", "north"])   # the test moves first

    def test_a_disk_running_off_the_edge_is_brought_in(self):
        sc = self.run_centre(300, 20)   # most of it in the top-right corner, part off the frame
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])) * 2.23 * suncentre.BINNING / 60, suncentre.DONE_ARCMIN)   # centring's own tolerance

    def test_no_glow_under_cloud_no_wandering(self):
        """Cloud (the sky watch says so): an evenly lit or dark frame has nothing to follow: no moves at all."""
        self.frame.glow = False
        from unittest import mock
        with mock.patch.object(SunCentre, "sky", lambda self: {"state": "cloud", "why": "dimmed"}):
            sc = self.run_centre(5000, 5000)
        self.assertNotEqual(sc.run.state, "done")
        self.assertEqual(self.sky.moves, [])

    def test_no_glow_rasters_out_and_finds_the_sun(self):
        """When the Sun is far off (4 deg west, say), no glow in the frame is not the end: a serpentine
        raster in field-sized steps (west first unless the last offset says east) until the disc shows; then it is
        followed and centred."""
        from unittest import mock
        def frame_far(x, y):   # the glow only reaches ~a frame out: nothing at all further away
            return sky_image(x, y) if np.hypot(x - 160, y - 120) < 330 else disk_image(-9999, -9999)
        self.sky = Sky(160 - 520, 120 + 60)   # ~3.6 deg off in this sky (2.4 px an arcmin)
        old = self.frame.images
        def frame(dev, cap, index, keep=False):
            p = self.tmp / f"f{time.monotonic_ns()}.fit"
            p.write_bytes(b"x")
            cap.path = str(p)
            old[str(p)] = frame_far(*self.sky.pos)
            return {}
        self.cam.frame = frame
        # this sky's scale: 12 px/s at 5 arcmin/s = 12.5 arcsec a binned-2 pixel's half: the field is 1.67 deg
        scale = 12.5
        with mock.patch.object(suncentre, "RASTER_MAX_DEG", 8.0), \
                mock.patch.object(suncentre, "DISK_RADIUS_ARCMIN", 40 * scale * suncentre.BINNING / 60.0):
            self.mount = SimpleNamespace(device=lambda: "Mount", nudge=self.sky.nudge,
                                         mcfg=SimpleNamespace(max_nudge_s=10.0))
            sc = SunCentre(self.cam, self.mount, lambda: scale)
            sc.sun_radec = lambda: (14.2, -13.3)
            self.mount.sync = lambda ra, dec: None
            sc.start(confirm=True)
            end = time.time() + 60
            while sc.run.state == "running" and time.time() < end:
                time.sleep(0.02)
        self.assertEqual(sc.run.state, "done", sc.run.error)
        self.assertIn(self.sky.moves[0][0], ("north", "south", "west"))   # the raster, west side first
        self.assertLess(np.hypot(*(self.sky.pos - [160, 120])) * scale * suncentre.BINNING / 60, suncentre.DONE_ARCMIN)

    def test_a_partial_disk_is_followed_by_its_limb(self):
        """The limb of a disk running off the frame gives the whole disk's centre."""
        sc = SunCentre(self.cam, SimpleNamespace(), lambda: 2.23)
        img = disk_image(330, 60).astype(float)   # 40 px radius, centre 10 px beyond the right edge
        d = suncentre.find_disk(img)
        self.assertIsNotNone(d)
        self.assertIsNone(d["covered"])
        c = sc._partial_centre(img, d)
        self.assertIsNotNone(c)
        self.assertAlmostEqual(c[0], 330 - 160, delta=4)
        self.assertAlmostEqual(c[1], 60 - 120, delta=4)

    def run_after_a_clear_centring(self, x0, y0, max_deg):
        """The rig has centred the Sun earlier (a clear exposure known), then the Sun
        is well off the frame."""
        from unittest import mock
        p = mock.patch.object(suncentre, "SEARCH_MAX_DEG", max_deg)
        p.start()
        self.addCleanup(p.stop)
        self.sky = Sky(x0, y0)
        self.mount = SimpleNamespace(device=lambda: "Mount", nudge=self.sky.nudge, mcfg=SimpleNamespace(max_nudge_s=10.0))
        sc = SunCentre(self.cam, self.mount, lambda: 2.23)
        sc.good_exposure = sc.exposure_s = 0.00002   # a clear Sun's exposure: a glow needs far more ("dimmer")
        t0 = time.time()
        sc.start(confirm=True)
        while sc.run.state == "running" and time.time() < t0 + 60:
            time.sleep(0.02)
        return sc, time.time() - t0

    def test_off_the_frame_is_not_cloud(self):
        """Clear sky: the search once gave up and centring waited 120 s, then said "the Sun is behind
        cloud". Off the frame is not cloud: say so at once."""
        self.frame.glow = False
        from unittest import mock
        p = mock.patch.object(suncentre, "RASTER_MAX_DEG", 0.5)   # it rasters first (a short range)
        p.start()
        self.addCleanup(p.stop)
        sc, took = self.run_after_a_clear_centring(5000, 5000, 12.0)
        self.assertEqual(sc.run.state, "failed")
        self.assertIn("Sun not in the field", sc.run.error)
        self.assertNotIn("behind cloud", sc.run.error)
        self.assertNotIn("cloud in front", sc.run.error)
        self.assertLess(took, 30)   # no 120 s cloud wait
        self.assertLess(np.hypot(*(self.sky.pos - [5000, 5000])), 1.0)   # back where it started

    def test_a_search_that_does_not_find_it_goes_back_where_it_started(self):
        """A failed search once left the mount 2.7 deg off. Not found: back to the Go To's pointing."""
        sc, took = self.run_after_a_clear_centring(-150, 330, 1.0)   # a glow to follow, but the limit is close
        self.assertEqual(sc.run.state, "failed")
        self.assertIn("did not find it", sc.run.error)
        self.assertIn("back where it started", sc.run.error)
        self.assertNotIn("behind cloud", sc.run.error)
        self.assertNotIn("cloud in front", sc.run.error)
        self.assertGreater(len(self.sky.moves), 2)                      # it searched...
        self.assertLess(np.hypot(*(self.sky.pos - [-150, 330])), 1.0)   # ...and went back

    def test_the_search_sees_the_disk_on_its_own_frames(self):
        """The search's frames are 0-1, find_disk's noise floor is in camera units: it never saw a
        disk, so a search never stopped when the Sun came into view."""
        img = disk_image(160, 120).astype(float) / 65535
        vec, grad, disk, _ = self.glow_shot_of(img)
        self.assertIsNotNone(disk)
        self.assertTrue(SunCentre(self.cam, SimpleNamespace(), lambda: None)._inside(disk))

    def test_a_round_glow_patch_is_not_the_disk(self):
        """At 1 s a round patch of glow passed as "the whole disk in view" 3.8 deg from the Sun.
        A disk must be the Sun's size at this scale."""
        sc = SunCentre(self.cam, SimpleNamespace(), lambda: 2.23)
        want = suncentre.DISK_RADIUS_ARCMIN * 60 / (2.23 * suncentre.BINNING)   # ~215 px
        self.assertTrue(sc._inside({"covered": -0.05, "px": math.pi * want ** 2}))
        self.assertFalse(sc._inside({"covered": -0.05, "px": math.pi * (0.4 * want) ** 2}))   # a small round glow
        self.assertFalse(sc._inside({"covered": -0.05, "px": math.pi * (1.6 * want) ** 2}))

    def glow_shot_of(self, img):
        sc = SunCentre(self.cam, SimpleNamespace(), lambda: 2.23)
        sc._raw = lambda e: img
        return sc._glow_shot()

    def test_glow_points_towards_the_sun(self):
        vec, grad, peak = SunCentre.glow(sky_image(-150, 330).astype(float) / 65535)
        self.assertLess(vec[0], 0)   # left
        self.assertGreater(vec[1], 0)   # down
        self.assertGreater(grad, suncentre.SEARCH_MIN_GRADIENT)


class Items43to49Tests(unittest.TestCase):
    """Who started a centring, a stop by hand, the pointing offset after a Home, trees only on a line
    measured for this rig."""

    def sc(self):
        return SunCentre(SimpleNamespace(), SimpleNamespace(device=lambda: "Mount"), lambda: None)

    def test_a_stop_by_hand_says_why_and_auto_is_known(self):
        sc = self.sc()
        sc.run = suncentre.CentreRun("x", "running", "searching", started_by="after Go To")
        self.assertTrue(sc.auto)
        sc.stop("you nudged west by hand")
        self.assertEqual(sc._stop_why, "you nudged west by hand")
        sc.run.started_by = "page"
        self.assertFalse(sc.auto)

    def test_the_offset_is_kept_and_applied_only_after_a_home(self):
        sc = self.sc()
        d = Path(tempfile.mkdtemp())
        sc.offset_file = d / "off.json"
        told = []
        sc.on_offset = told.append
        sc._pier = lambda: "PIER_EAST"
        note = sc._keep_offset((16.60, -21.0), (16.5844, -22.0))   # the mount said 1 deg N and 0.23 h E of the Sun
        self.assertIn("off", note)
        self.assertTrue(told and "pointing offset measured on the Sun" in told[0])
        off = sc.last_offset()
        sc.home_utc = lambda: ""
        self.assertIsNone(sc.goto_correction())                        # never homed: the mount knows
        sc.home_utc = lambda: "2099-01-01T00:00:00Z"
        c = sc.goto_correction()
        self.assertAlmostEqual(c["d_dec_deg"], 1.0, places=3)
        self.assertAlmostEqual(c["d_ra_hours"], 16.60 - 16.5844, places=4)
        self.assertIn("lost since the Home", c["note"])
        self.assertEqual(off["pier"], "PIER_EAST")

    def test_no_trees_on_a_line_not_measured_here(self):
        sc = self.sc()
        sc.where = lambda: (12.9, 142.0, 12.7)   # 0.2 deg above the line
        now = time.monotonic()
        sc._clear_level = 1.0
        sc._seen = [(now - 400, 1.0, "video1"), (now - 366, 0.2, "video1"), (now, 0.2, "video1")]
        sc.line_measured = lambda: True
        self.assertEqual(sc.sky()["state"], "trees")
        sc.line_measured = lambda: False
        out = sc.sky()
        self.assertEqual(out["state"], "cloud")
        self.assertIn("not measured for this rig", out["why"])


if __name__ == "__main__":
    unittest.main()


class KeepDrift(unittest.TestCase):
    """Keep-centred once moved 1 s west every 21 s for two minutes while the mount had stopped
    tracking; now three corrections the same way say so."""

    def test_three_the_same_way_say_drift(self):
        from acave_api.suncentre import SunCentre
        c = SunCentre.__new__(SunCentre)
        c._keep_hist, said = [], []   # noqa: SLF001
        c.on_drift = said.append
        c._drift_check(0.0, 1.0, 3.9)    # noqa: SLF001
        c._drift_check(21.0, 1.1, 4.1)   # noqa: SLF001
        self.assertEqual(said, [])
        c._drift_check(42.0, 1.0, 4.0)   # noqa: SLF001
        self.assertEqual(len(said), 1)
        self.assertIn("drifting west", said[0])

    def test_back_and_forth_or_slow_is_not_drift(self):
        from acave_api.suncentre import SunCentre
        c = SunCentre.__new__(SunCentre)
        c._keep_hist, said = [], []   # noqa: SLF001
        c.on_drift = said.append
        for t, w in ((0, 1.0), (20, -1.0), (40, 1.0), (300, 1.0), (600, 1.0), (900, 1.0)):
            c._drift_check(float(t), w, 3.5)   # noqa: SLF001
        self.assertEqual(said, [])


class GhostBesideTheDisk(unittest.TestCase):
    """A clean, centred disk once read "something is across 20-31 % of the disk ... partly
    behind trees": a bright piece off to one side widened the disk's extent."""

    def disk(self, h=400, w=600, cx=350, cy=200, r=55):
        yy, xx = np.mgrid[:h, :w]
        a = np.full((h, w), 10.0)
        a[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 240.0
        return a, xx, yy

    def test_a_bright_piece_away_from_the_disk_does_not_count_as_covered(self):
        a, xx, yy = self.disk()
        a[(xx - 200) ** 2 + (yy - 230) ** 2 <= 10 * 10] = 230.0      # a ghost two radii and more to the left
        d = suncentre.find_disk(a)
        self.assertLess(d["covered"], 0.03)
        self.assertAlmostEqual(d["x"], 350, delta=2)

    def test_a_branch_across_the_disk_still_counts(self):
        a, xx, yy = self.disk()
        a[(abs(yy - 215) <= 4) & ((xx - 350) ** 2 + (yy - 200) ** 2 <= 55 * 55)] = 10.0   # splits it in two
        a[(xx - 330) ** 2 + (yy - 170) ** 2 <= 30 * 30] = 10.0       # and a clump of leaves
        d = suncentre.find_disk(a)
        self.assertGreater(d["covered"], 0.2)

    def test_a_clear_disk_is_clear(self):
        a, _xx, _yy = self.disk()
        self.assertLess(suncentre.find_disk(a)["covered"], 0.03)
