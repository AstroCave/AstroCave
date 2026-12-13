"""Path follow-ups (predictive path capture on other nights, to check the orbit): a moving object's predicted path in the plan, its best slot, its frames checked; the processing computer's
path for a known minor planet and for an unknown mover."""

from __future__ import annotations

import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import _path  # noqa: F401

from acave_api import sequence
from acave_api.transientjobs import ConfigError
from acave_api.pathfollow import PathFollow, short_name
from acave_api.transientjobs import TransientJobs

T0 = datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc)


def _path(hours=30, ra0=23.9, dra=0.01, dec0=20.0, ddec=0.02):
    t0 = T0.timestamp() - 6 * 3600
    return [[t0 + k * 600, (ra0 + dra * k) % 24.0, dec0 + ddec * k] for k in range(hours * 6)]


class EphemInPlan(unittest.TestCase):
    def test_ephem_at_and_ra_wrap(self):
        e = [[0.0, 23.95, 10.0], [100.0, 0.05, 12.0]]
        ra, dec = sequence.ephem_at(e, 50.0)
        self.assertAlmostEqual(ra, 0.0, places=6)
        self.assertAlmostEqual(dec, 11.0)
        self.assertIsNone(sequence.ephem_at(e, 101.0))
        self.assertIsNone(sequence.ephem_at(e, -1.0))

    def test_plan_check_fills_position_and_refuses_bad_paths(self):
        plan = sequence.plan_from_dict({"name": "p", "targets": [
            {"name": "5222 Ioffe path", "ephem": [[1, 1.5, 14.0], [2, 1.6, 14.1], [3, 1.7, 14.2]],
             "rows": [{"kind": "light", "exposure_s": 60, "count": 20}]}], "options": {}})
        t = plan.targets[0]
        self.assertEqual((t.ra_hours, t.dec_deg), (1.6, 14.1))
        with self.assertRaises(ConfigError):
            sequence.plan_from_dict({"name": "p", "targets": [{"name": "x", "ephem": [[1, 2, 95]] * 3}], "options": {}})
        with self.assertRaises(ConfigError):
            sequence.plan_from_dict({"name": "p", "targets": [{"name": "x", "ephem": [[1, 2, 3]]}], "options": {}})


class Flow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs, self.added, self.alarms = [], [], []

        def create(kind, ft, obj, ra=None, dec=None, *a, since=None, motion=None):
            j = {"id": f"j{len(self.jobs)}", "kind": kind, "frames_target": ft, "object": obj, "since": since,
                 "motion": motion}
            self.jobs.append(j)
            return j
        # the dark from 23:00 to 11:00 UTC; the object highest at 04:00 UTC
        alt = lambda ra, dec, t: 70.0 - abs((t - T0.replace(hour=4)).total_seconds()) / 3600 * 8
        win = lambda t: (t.replace(hour=23, minute=0, second=0, microsecond=0) - timedelta(days=1 if t.hour < 12 else 0),
                         t.replace(hour=11, minute=0, second=0, microsecond=0) + timedelta(days=0 if t.hour < 12 else 1))
        self.pf = PathFollow(Path(self.tmp.name), create, lambda d: self.added.append(d) or {}, alt, win,
                             floor=lambda ra, dec, t: 30.0, alarm=self.alarms.append, clock=lambda: T0.timestamp())

    def tearDown(self):
        self.tmp.cleanup()

    def test_slot_is_highest_dark_time(self):
        s = self.pf.slot(_path(), now=T0)
        self.assertIsNotNone(s)
        mid = s["start"] + (s["end"] - s["start"]) / 2
        self.assertLess(abs((mid - T0.replace(hour=4)).total_seconds()), 15 * 60)

    def test_request_path_plan_and_check(self):
        e = self.pf.request("(5222) Ioffe", "M 74", night="2026-11-17")
        self.assertEqual(e["target"], "5222 Ioffe path")
        self.assertEqual(self.jobs[-1]["kind"], "path")
        again = self.pf.request("(5222) Ioffe", "M 74")
        self.assertEqual(len(self.jobs), 1, "the same follow-up is not asked for twice")
        self.assertEqual(again["path_job"], e["path_job"])
        self.pf.slot = lambda ephem, now=None, after=None: {"start": T0.replace(hour=3, minute=40), "end": T0.replace(hour=4, minute=20),
                                                "alt": 69.0, "ra_h": 1.6, "dec": 14.0}
        self.pf.on_job({"id": "j0", "kind": "path", "state": "done"}, {"ephem": _path(), "vmag": 16.3})
        self.assertEqual(len(self.added), 1)
        t = self.added[0]
        self.assertEqual(t["name"], "5222 Ioffe path")
        self.assertTrue(t["ephem"] and t["purpose"] == "Transient" and t["rows"][0]["count"] == 20)
        sequence.check(sequence.plan_from_dict({"name": "p", "targets": [t], "options": {}}))   # a valid plan target
        self.assertIn("added to the end of the plan", self.alarms[-1])
        q = self.pf.on_target_done({"5222 Ioffe path": {"frames": 20}})
        self.assertEqual(len(q), 1)
        self.assertEqual(self.jobs[-1]["kind"], "pathcheck")
        self.assertEqual(self.jobs[-1]["frames_target"], "5222 Ioffe path")
        self.assertEqual(self.pf.on_target_done({"5222 Ioffe path": {"frames": 20}}), [])   # once a night
        self.pf.on_job({"id": q[0], "kind": "pathcheck", "state": "done"},
                       {"seen": True, "verdict": "seen on its path", "o_minus_c_arcsec": 6.0, "across_arcsec": 2.0})
        self.assertEqual(self.pf.list()[0]["state"], "confirmed on its path")
        self.assertIn("Path check of (5222) Ioffe", self.alarms[-1])
        # kept across a restart
        pf2 = PathFollow(Path(self.tmp.name), None, None, None, None)
        self.assertEqual(pf2.list()[0]["checks"][0]["seen"], True)

    def test_check_again_after_a_fix(self):
        """(3392 Setouchi) A verdict from the old path check is looked at again; the old one kept"""
        e = self.pf.request("(5222) Ioffe", "M 74", night="2026-11-17")
        self.pf.slot = lambda ephem, now=None, after=None: {"start": T0.replace(hour=3, minute=40), "end": T0.replace(hour=4, minute=20),
                                                "alt": 69.0, "ra_h": 1.6, "dec": 14.0}
        self.pf.on_job({"id": "j0", "kind": "path", "state": "done"}, {"ephem": _path(), "vmag": 16.3})
        q = self.pf.on_target_done({"5222 Ioffe path": {"frames": 20}})
        self.pf.on_job({"id": q[0], "kind": "pathcheck", "state": "done"},
                       {"seen": True, "verdict": "seen on its path, 270\" off", "o_minus_c_arcsec": 270.0})
        self.pf.recheck("5222 Ioffe path")
        self.assertEqual(self.jobs[-1]["kind"], "pathcheck")
        with self.assertRaises(ValueError):          # not twice while it runs
            self.pf.recheck("5222 Ioffe path")
        self.pf.on_job({"id": self.jobs[-1]["id"], "kind": "pathcheck", "state": "done"},
                       {"seen": True, "verdict": "seen on its path, 4\" off", "o_minus_c_arcsec": 4.4})
        c = self.pf.list()[0]["checks"]
        self.assertEqual(len(c), 2)
        self.assertEqual(c[0]["replaced_by"], self.jobs[-1]["id"])
        self.assertTrue(c[1]["again"])
        self.assertEqual(c[1]["o_minus_c"], 4.4)
        with self.assertRaises(KeyError):
            self.pf.recheck("no such path")

    def test_item105_close_keeps_it_with_the_reason_and_reopen(self):
        """Closing a follow-up: closed with the reason, kept, hidden from the open list."""
        self.pf.request("M 106 F3-F2 line", "M 106")
        self.pf.request("(5222) Ioffe", "M 74")
        with self.assertRaises(ValueError):
            self.pf.close("M 106 F3-F2 line path", "  ")                # a reason is needed
        e = self.pf.close("M 106 F3-F2 line path", "not seen on two nights: closed by the user", "pier1")
        self.assertEqual(e["state"], "closed")
        self.assertEqual(e["closed"]["reason"], "not seen on two nights: closed by the user")
        self.assertEqual((e["closed"]["who"], e["closed"]["state_before"]), ("pier1", "predicting"))
        self.assertEqual([x["target"] for x in self.pf.list("open")], ["5222 Ioffe path"])
        self.assertEqual([x["target"] for x in self.pf.list("closed")], ["M 106 F3-F2 line path"])
        self.assertEqual(len(self.pf.list()), 2)                         # all: the processing computer reads every one
        with self.assertRaises(KeyError):
            self.pf.close("M 106 F3-F2 line path", "again")             # no open one by that name
        # its path coming back after the close never puts it in a plan
        self.pf.slot = lambda ephem, now=None, after=None: {"start": T0.replace(hour=3, minute=40),
                                                            "end": T0.replace(hour=4, minute=20), "alt": 69.0}
        self.pf.on_job({"id": "j0", "kind": "path", "state": "done"}, {"ephem": _path()})
        self.assertEqual(self.added, [])
        # kept across a restart
        pf2 = PathFollow(Path(self.tmp.name), None, None, None, None)
        self.assertEqual(pf2.list("closed")[0]["closed"]["reason"], "not seen on two nights: closed by the user")
        e = self.pf.reopen("M 106 F3-F2 line path", "the user")
        self.assertEqual(e["state"], "predicting")
        self.assertEqual(e["close_history"][0]["reason"], "not seen on two nights: closed by the user")
        self.assertEqual(self.pf.list("closed"), [])
        with self.assertRaises(KeyError):
            self.pf.reopen("M 106 F3-F2 line path")

    def test_not_up_is_said_and_not_added(self):
        self.pf.request("2000 XF18", "M 33")
        self.pf.slot = lambda ephem, now=None, after=None: None
        self.pf.on_job({"id": "j0", "kind": "path", "state": "done"}, {"ephem": _path()})
        self.assertEqual(self.added, [])
        self.assertIn("not up", self.alarms[-1])

    def test_short_name(self):
        self.assertEqual(short_name("(32497) 2000 XF18"), "32497 2000 XF18 path")


class Jobs(unittest.TestCase):
    def test_path_jobs_take_a_motion(self):
        with tempfile.TemporaryDirectory() as d:
            tj = TransientJobs(Path(d))
            mo = {"jd": 2461346.5, "ra_deg": 23.5, "dec_deg": 32.1, "dra_arcsec_min": 0.3, "ddec_arcsec_min": 0.5}
            j = tj.create("path", "M 33", "mover M33-1", motion=mo)
            self.assertEqual(j["motion"]["dra_arcsec_min"], 0.3)
            with self.assertRaises(ConfigError):
                tj.create("path", "M 33", "mover M33-2", motion={"jd": 1})
            with self.assertRaises(ConfigError):
                tj.create("pathcheck", "x path", "x")          # needs its night
            self.assertEqual(TransientJobs(Path(d)).jobs[0].motion["ddec_arcsec_min"], 0.5)

    def test_path_jobs_keep_every_position(self):
        """The measured positions go with the motion, so the path is fitted to them all."""
        with tempfile.TemporaryDirectory() as d:
            tj = TransientJobs(Path(d))
            pos = [{"jd": 2461380.5 + k, "ra_deg": 24.0 - 0.1 * k, "dec_deg": 15.0} for k in range(3)]
            mo = {"jd": 2461382.5, "ra_deg": 23.8, "dec_deg": 15.0, "dra_arcsec_min": -0.25, "ddec_arcsec_min": 0.0,
                  "positions": pos, "baseline_days": 2}
            j = tj.create("path", "M 74", "mover M74-1", motion=mo)
            self.assertEqual(len(j["motion"]["positions"]), 3)
            self.assertEqual(j["motion"]["baseline_days"], 2.0)
            with self.assertRaises(ConfigError):
                tj.create("path", "M 74", "mover M74-2", motion=dict(mo, positions=[{"jd": 1}]))


try:
    from acave_transients import mpcorblocal, pathfollow as mac
    HAVE_ENGINE = True
except ImportError:  # pragma: no cover
    HAVE_ENGINE = False


@unittest.skipUnless(HAVE_ENGINE, "engine libraries not installed here")
class Predict(unittest.TestCase):
    def test_straight_on_motion(self):
        mo = {"jd": 2461346.5, "ra_deg": 10.0, "dec_deg": 60.0, "dra_arcsec_min": 60.0, "ddec_arcsec_min": -30.0}
        start = (2461346.5 - 2440587.5) * 86400
        r = mac.predict("mover", motion=mo, start_ts=start, days=1)
        self.assertEqual(r["how"], "motion")
        t1, ra1, dec1 = r["ephem"][6]            # one hour on
        import math
        # the motion is a line on the tangent plane (a great circle), 67" a minute on the sky
        r0, d0 = r["ephem"][0][1] * 15, r["ephem"][0][2]
        c = (math.sin(math.radians(d0)) * math.sin(math.radians(dec1)) + math.cos(math.radians(d0)) * math.cos(math.radians(dec1))
             * math.cos(math.radians(ra1 * 15 - r0)))
        self.assertAlmostEqual(math.degrees(math.acos(c)) * 3600, math.hypot(60, 30) * 60, delta=3)
        self.assertAlmostEqual(dec1, 60.0 - 0.5, delta=0.02)
        self.assertAlmostEqual((ra1 * 15 - 10.0) * math.cos(math.radians(dec1)), 1.0, delta=0.02)
        self.assertAlmostEqual(mac.at(r["ephem"], t1)[1], dec1)
        self.assertEqual(len(r["radius_arcsec"]), len(r["ephem"]))
        self.assertLess(r["trust"]["after_days"], 1.5)

    @unittest.skipUnless(mpcorblocal.ARRAYS.exists() if HAVE_ENGINE else False, "no MPCORB copy here")
    def test_known_minor_planet(self):
        r = mac.predict("5222", start_ts=(2461362.522 - 2440587.5) * 86400, days=0.1, use_horizons=False)
        self.assertEqual(r["how"], "orbit")
        self.assertEqual(r["source"], "MPCORB copy (two-body)")
        self.assertIn("Ioffe", r["name"])
        self.assertAlmostEqual(r["ephem"][0][1] * 15, 25.158, delta=0.01)   # where it was on M 74's frames that night
        self.assertAlmostEqual(r["ephem"][0][2], 14.415, delta=0.01)


    HZ = {"result": "header\n$$SOE\n 2026-Dec-06 08:00, , ,   112.04620,   17.85750,   15.690,   n.a.,\n"
                    " 2026-Dec-06 08:10, , ,   112.04516,   17.85429,   15.690,   n.a.,\n$$EOE\nfooter"}

    @unittest.skipUnless(mpcorblocal.ARRAYS.exists() if HAVE_ENGINE else False, "no MPCORB copy here")
    def test_known_minor_planet_from_horizons_geocentric(self):
        """JPL's path first (the MPCORB two-body one was 19" off for 3392 Setouchi); seen from the
        Earth's centre, so no site position is sent"""
        import json as _j
        from unittest import mock
        seen = {}

        class R:
            def __init__(self, req, timeout=None):
                seen["url"] = req.full_url

            def read(self):
                return _j.dumps(self.__class__.body).encode()
        R.body = self.HZ
        with mock.patch("urllib.request.urlopen", R):
            r = mac.predict("3392", start_ts=1796544000, days=0.01, step_min=10)
        self.assertEqual(r["source"], "JPL Horizons (geocentric)")
        self.assertEqual(r["vmag"], 15.69)
        self.assertEqual(r["ephem"][0], [1796544000.0, round(112.0462 / 15, 7), 17.8575])
        self.assertIn("500%40399", seen["url"])
        for leak in ("SITE_COORD", "coord", "LAT", "LON"):
            self.assertNotIn(leak, seen["url"])

    @unittest.skipUnless(mpcorblocal.ARRAYS.exists() if HAVE_ENGINE else False, "no MPCORB copy here")
    def test_horizons_unreachable_falls_back_to_the_local_copy(self):
        from unittest import mock
        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")), mock.patch("time.sleep"):
            r = mac.predict("5222", start_ts=(2461362.522 - 2440587.5) * 86400, days=0.1)
        self.assertTrue(r["source"].startswith("MPCORB copy (two-body)"))
        self.assertIn("could not be reached (OSError: offline)", r["source"])   # never a silent fallback
        self.assertAlmostEqual(r["ephem"][0][1] * 15, 25.158, delta=0.01)


class Frames(unittest.TestCase):
    def test_block_long_enough_to_see_it_move(self):
        from acave_api.pathfollow import FRAMES, MAX_FRAMES, PathFollow as PF
        when = T0
        # 0.01 h of RA per 10 min at Dec 20: 9 arcmin/h x cos 20 ... a fast rock: the minimum block
        n, rate = PF.frames_for(_path(), when)
        self.assertEqual(n, FRAMES)
        self.assertGreater(rate, 1.0)
        # a slow one (1"/min): 40" needs 40 min = 34 frames of 60 s + 12 s
        slow = _path(dra=1.0 / 15 / 3600 * 10 / 0.9397, ddec=0.0)
        n, rate = PF.frames_for(slow, when)
        self.assertAlmostEqual(rate, 1.0, delta=0.02)
        self.assertEqual(n, 34)
        # a very slow one: capped
        n, _ = PF.frames_for(_path(dra=0.00001, ddec=0.0), when)
        self.assertEqual(n, MAX_FRAMES)


class CalibrationPlan(unittest.TestCase):
    def test_held_back_from_a_plan_with_no_light_frames(self):
        with tempfile.TemporaryDirectory() as d:
            added, alarms, lights = [], [], [False]
            jobs = []

            def create(kind, ft, obj, ra=None, dec=None, *a, since=None, motion=None):
                jobs.append({"id": f"j{len(jobs)}"})
                return jobs[-1]
            pf = PathFollow(Path(d), create, added.append, None, None, alarm=alarms.append,
                            night_plan=lambda: lights[0])
            pf.slot = lambda ephem, now=None, after=None: {"start": T0, "end": T0 + timedelta(minutes=40), "alt": 60.0,
                                               "ra_h": 1.0, "dec": 10.0}
            pf.request("(5222) Ioffe")
            pf.on_job({"id": "j0", "kind": "path", "state": "done"}, {"ephem": _path()})
            self.assertEqual(added, [])
            self.assertEqual(pf.list()[0]["state"], "waiting for a night plan")
            self.assertIn("takes no light frames", alarms[-1])
            with self.assertRaises(ValueError):
                pf.add_pending("5222 Ioffe path")
            lights[0] = True
            pf.add_pending("5222 Ioffe path")
            self.assertEqual(len(added), 1)
            self.assertEqual(pf.list()[0]["state"], "in plan")



class NotBefore(unittest.TestCase):
    def test_slot_waits_for_the_clearing(self):
        with tempfile.TemporaryDirectory() as d:
            alt = lambda ra, dec, t: 70.0 - abs((t - T0.replace(hour=4)).total_seconds()) / 3600 * 8
            win = lambda t: (T0.replace(hour=0) - timedelta(hours=1), T0.replace(hour=11))
            pf = PathFollow(Path(d), None, None, alt, win, floor=lambda *a: 30.0)
            s = pf.slot(_path(), now=T0.replace(hour=0), after=T0.replace(hour=7, minute=30))
            self.assertGreaterEqual(s["start"], T0.replace(hour=7, minute=30))
            self.assertLess(s["start"], T0.replace(hour=8))     # the highest it gets once the clearing comes

    def test_request_keeps_its_not_before(self):
        with tempfile.TemporaryDirectory() as d:
            pf = PathFollow(Path(d), lambda *a, **k: {"id": "j0"}, None, None, None)
            e = pf.request("3392", after_utc="2026-12-06T07:25:00Z")
            self.assertEqual(e["after_utc"], "2026-12-06T07:25:00Z")
            with self.assertRaises(ValueError):
                pf.request("3393", after_utc="tonight")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_ENGINE, "engine libraries not installed here")
class FittedPath(unittest.TestCase):
    """An unknown's path fitted to all its positions, with an uncertainty radius."""

    @staticmethod
    def curved(jd):
        # a path bending at 30"/day^2 (a main-belt rock near opposition), 0.25 deg/day
        import math
        x = 900.0 * jd + 15.0 * jd * jd          # arcsec along RA (x cos Dec)
        y = -300.0 * jd + 0.0
        dec = 15.0 + y / 3600
        return {"jd": 2461380.5 + jd, "ra_deg": 30.0 + x / 3600 / math.cos(math.radians(dec)), "dec_deg": dec}

    def err(self, fit, p):
        import math
        ra, dec, rad = mac.path_at(fit, p["jd"])
        e = math.hypot((ra - p["ra_deg"]) * math.cos(math.radians(dec)), dec - p["dec_deg"]) * 3600
        return e, rad

    def test_two_positions_line_trusted_about_a_day(self):
        fit = mac.fit_path([self.curved(0), self.curved(1)])
        self.assertEqual(fit["model"], "line")
        tr = mac.trust_days(fit)
        self.assertTrue(0.4 < tr["after_days"] < 1.5, tr)
        for d in (2, 5, 9):    # the line misses by the bend, inside its radius
            e, rad = self.err(fit, self.curved(d))
            self.assertGreater(e, 20)
            self.assertLess(e, rad)

    def test_three_nights_fit_the_bend(self):
        fit = mac.fit_path([self.curved(0), self.curved(2), self.curved(4)])
        self.assertEqual(fit["model"], "curve")
        self.assertAlmostEqual(fit["accel_arcsec_day2"], 30.0, delta=3.0)
        e, rad = self.err(fit, self.curved(9))
        line = mac.fit_path([self.curved(2), self.curved(4)])
        e_line, _ = self.err(line, self.curved(9))
        self.assertLess(e, 20)       # the acceleration prior shrinks the bend by ~1 %
        self.assertGreater(e_line, 300)
        self.assertLess(e, rad)
        self.assertGreater(mac.trust_days(fit)["after_days"], 1.5)

    def test_radius_grows_away_from_the_positions(self):
        fit = mac.fit_path([self.curved(0), self.curved(1), self.curved(2)])
        r = [mac.path_at(fit, 2461380.5 + d)[2] for d in (1, 3, 6, 12)]
        self.assertEqual(r, sorted(r))
        self.assertLess(r[0], 10)

    def test_predict_uses_every_position(self):
        mo = {"jd": 2461384.5, "ra_deg": 0, "dec_deg": 0, "dra_arcsec_min": 0, "ddec_arcsec_min": 0,
              "positions": [self.curved(0), self.curved(2), self.curved(4)]}
        start = (2461380.5 + 9 - 2440587.5) * 86400
        r = mac.predict("mover", motion=mo, start_ts=start, days=0.01)
        p = self.curved(9)
        import math
        self.assertLess(math.hypot((r["ephem"][0][1] * 15 - p["ra_deg"]) * math.cos(math.radians(p["dec_deg"])),
                                   r["ephem"][0][2] - p["dec_deg"]) * 3600, 20)
        self.assertIn("acceleration fitted", r["source"])

    def test_needs_two_times(self):
        with self.assertRaises(ValueError):
            mac.fit_path([self.curved(0)])
