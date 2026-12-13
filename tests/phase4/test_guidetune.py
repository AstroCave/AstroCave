"""Guide tuning: rules from the numbers, the AI tools, and live auto-tune kept per rig."""

from __future__ import annotations

import math
import random
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.guidetune import AiAdvisor, AutoTuner, against_live, analyse, parse_proposal
from acave_devices.errors import DeviceError


def steps(n=200, ra=lambda i: 0.0, dec=lambda i: 0.0, dt=2.0, dec_ms=lambda i: 0, snr=30.0):
    return [[1000.0 + i * dt, ra(i), dec(i), 100 if abs(ra(i)) > 0.2 else 0, dec_ms(i), snr, 0, 0] for i in range(n)]


PARAMS = {"ra": {"algorithmName": "Hysteresis", "minMove": 0.2, "hysteresis": 0.1, "aggression": 0.7},
          "dec": {"algorithmName": "ResistSwitch", "minMove": 0.2, "aggression": 1.0, "fastSwitch": 1}, "dec_mode": "Auto"}


class AnalyseTests(unittest.TestCase):
    def test_overcorrecting_ra_and_one_way_dec(self):
        m = analyse(steps(ra=lambda i: 0.5 * (-1) ** i, dec=lambda i: 0.3, dec_ms=lambda i: 120), 2.0, PARAMS, 2.23)
        ids = {s["id"]: s for s in m["suggestions"]}
        self.assertLess(m["ra_ac1"], -0.9)
        self.assertEqual(ids["ra.aggression"]["value"], 0.56)                 # 70 % -> 56 %
        self.assertEqual(ids["dec.mode"]["value"], "North")
        self.assertEqual(m["ra_rms"], 1.0)                                    # 0.5 px x 2"/px
        self.assertEqual(m["ratio"], round(math.hypot(1.0, 0.6) / 2.23, 2))

    def test_slow_ra_with_high_hysteresis(self):
        # AM5 after recalibrating: RA lagging (ac1 0.62) with hysteresis raised to 35 %
        p = {**PARAMS, "ra": {**PARAMS["ra"], "hysteresis": 0.35, "aggression": 0.65}}
        rnd = random.Random(3)
        walk = [0.0]
        for _ in range(199):
            walk.append(0.85 * walk[-1] + rnd.gauss(0, 0.1))
        m = analyse(steps(ra=lambda i: walk[i]), 1.0, p)
        ids = {s["id"]: s for s in m["suggestions"]}
        self.assertEqual(ids["ra.hysteresis"]["value"], 0.1)
        self.assertNotIn("ra.aggression", ids)                       # one change for the lag, not two

    def test_periodic_error_found(self):
        rnd = random.Random(1)
        m = analyse(steps(400, ra=lambda i: 0.6 * math.sin(2 * math.pi * i * 2 / 288) + rnd.gauss(0, 0.05)), 1.0, PARAMS)
        self.assertAlmostEqual(m["ra_period"]["period_s"], 288, delta=15)
        self.assertIn("info.pec", [s["id"] for s in m["suggestions"]])

    def test_settling_left_out_and_too_few(self):
        s = steps(40)
        for r in s[:20]:
            r[6] = 1
        self.assertFalse(analyse(s, 1.0)["enough"])

    def test_proposal_parsing(self):
        self.assertEqual(parse_proposal('Sure!\n{"axis": "ra", "param": "aggression", "value": 0.6, "why": "x"}')["value"], 0.6)
        self.assertTrue(parse_proposal('```json\n{"done": true, "why": "fine"}\n```')["done"])
        self.assertIsNone(parse_proposal("no json here"))


class VerdictTests(unittest.TestCase):
    def test_apply_keep_or_check(self):
        slow = steps(ra=lambda i: 0.8 * math.sin(i / 6.0), dec=lambda i: 0.05 * (-1) ** i)
        params = {**PARAMS, "ra": {**PARAMS["ra"], "hysteresis": 0.35}}
        m = against_live(analyse(slow, 1.0, params, 2.23), params)
        self.assertEqual(m["verdict"]["action"], "apply")
        self.assertIn("ra.hysteresis", m["verdict"]["ids"])
        # an earlier session analysed after the change was already made in PHD2: nothing left to apply
        live = {**params, "ra": {**params["ra"], "hysteresis": 0.1}}
        m = against_live(analyse(slow, 1.0, params, 2.23), live)
        self.assertTrue(next(s for s in m["suggestions"] if s["id"] == "ra.hysteresis")["already"])
        self.assertNotIn("ra.hysteresis", m["verdict"].get("ids", []))
        calm = steps(ra=lambda i: 0.1 * (-1) ** (i // 3), dec=lambda i: 0.1 * (-1) ** (i // 4))
        self.assertEqual(against_live(analyse(calm, 1.0, PARAMS, 2.23), PARAMS)["verdict"]["action"], "keep")
        self.assertEqual(against_live(analyse(calm[:5], 1.0, PARAMS), PARAMS)["verdict"]["action"], "wait")


class AiTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_order_fallback_and_empty_folder(self):
        def run(args, cwd, **kw):
            self.calls.append((Path(args[0]).name, list(Path(cwd).iterdir())))
            if Path(args[0]).name == "claude":
                return subprocess.CompletedProcess(args, 1, "", "Please run /login")
            return subprocess.CompletedProcess(args, 0, "\x1b[1mGuiding is good.\x1b[0m\n", "")
        ai = AiAdvisor(self.d, run=run)
        ai.find = staticmethod(lambda name: f"/usr/bin/{ {'claude': 'claude', 'chatgpt': 'codex', 'gemini': 'gemini'}[name] }")
        who, text = ai.ask("numbers")
        self.assertEqual((who, text), ("chatgpt", "Guiding is good."))     # Claude not signed in: the next one
        self.assertEqual([c[0] for c in self.calls], ["claude", "codex"])
        self.assertTrue(all(files == [] for _, files in self.calls))      # nothing for the tool to read
        ai.set(fallback=False)
        with self.assertRaisesRegex(DeviceError, "login"):
            ai.ask("numbers")
        ai.set(provider="off")
        self.assertEqual(ai.order(), [])
        self.assertEqual(AiAdvisor(self.d).settings["provider"], "off")    # remembered


class FakeGuide:
    """Guides while the test runs: RA error grows with |aggression - 0.5| (overcorrecting above it)."""
    connected = True
    pixel_scale = 1.0
    durations = [1000, 2000]
    exposure_ms = 2000

    def __init__(self):
        self.params = {"ra": {"minMove": 0.2, "hysteresis": 0.1, "aggression": 0.9},
                       "dec": {"minMove": 0.2, "aggression": 1.0}, "dec_mode": "Auto"}
        self.hist: list[list] = []
        self.t = 1000.0
        self.state = "guiding"
        self.rnd = random.Random(2)
        self.lock = threading.Lock()
        self.marks: list[list] = []

    def phase(self):
        return self.state

    def guide_params(self):
        return {"ra": dict(self.params["ra"]), "dec": dict(self.params["dec"]), "dec_mode": self.params["dec_mode"]}

    def set_guide_param(self, axis, name, value):
        was = self.params[axis][name]
        self.params[axis][name] = value
        return {"was": was}

    def set_dec_mode(self, mode):
        was = self.params["dec_mode"]
        self.params["dec_mode"] = mode
        return {"was": was}

    def tick(self, n=10):
        with self.lock:
            for _ in range(n):
                a = self.params["ra"]["aggression"]
                amp = 0.15 + abs(a - 0.5)
                i = len(self.hist)
                self.t += 2
                self.hist.append([self.t, amp * (-1) ** i + self.rnd.gauss(0, 0.02), self.rnd.gauss(0, 0.1),
                                  100, 0, 30.0, 0, 0])

    def history_since(self, since):
        with self.lock:
            return {"steps": [s for s in self.hist if s[0] > since], "now": self.t,
                    "marks": [m for m in self.marks if m[0] > since]}


class AutoTuneTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.g = FakeGuide()
        self.rig = {"key": "ZWO CCD ASI2600MC Pro", "label": "ZWO CCD ASI2600MC Pro @ 348 mm"}
        ai = AiAdvisor(self.d)
        ai.set(provider="off")
        self.t = AutoTuner(self.g, ai, self.d, lambda: self.rig, lambda: 0.6)  # 0.6"/px: hard to call excellent
        self.t.window_steps, self.t.skip_steps = 40, 2
        self.feeding = True
        threading.Thread(target=self.feed, daemon=True).start()

    def tearDown(self):
        self.feeding = False
        self.t.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def feed(self):
        while self.feeding:
            self.g.tick()
            time.sleep(0.01)

    def wait_done(self):
        for _ in range(3000):
            if self.t.run["state"] != "running":
                return
            time.sleep(0.01)
        self.fail("auto-tune did not finish")

    def test_tunes_keeps_what_helps_and_remembers_per_rig(self):
        with self.assertRaises(DeviceError):
            self.t.start(False)
        self.t.start(True, use_ai=False)
        self.wait_done()
        run = self.t.run
        self.assertEqual(run["state"], "done", run)
        self.assertTrue(any(t["kept"] for t in run["trials"]))
        self.assertLess(self.g.params["ra"]["aggression"], 0.9)              # lowered: it overcorrected
        self.assertLess(run["best"]["total_rms"], run["baseline"]["total_rms"])
        last = self.t.status()["last_run"]   # kept across restarts (a restart must not lose the run)
        self.assertEqual((last["state"], last["trials"]), ("done", len(run["trials"])))
        best = self.t.rig_status()["best"]
        self.assertEqual(best["params"]["ra"]["aggression"], self.g.params["ra"]["aggression"])
        # another day, the same rig: its tuned settings go back into PHD2
        self.g.params["ra"]["aggression"] = 0.9
        t2 = AutoTuner(self.g, self.t.ai, self.d, lambda: self.rig, lambda: 0.6)
        t2.apply_saved()
        self.assertEqual(self.g.params["ra"]["aggression"], best["params"]["ra"]["aggression"])
        self.assertTrue(t2.rig_status()["log"])                                # the trials are logged

    def test_stop_mid_trial_puts_the_setting_back(self):
        self.t.window_steps = 400
        self.t.start(True, use_ai=False)
        for _ in range(3000):
            if self.t.run.get("step", "").startswith("trial 1"):
                break
            time.sleep(0.01)
        changed = self.g.params["ra"]["aggression"]
        self.assertNotEqual(changed, 0.9)
        self.t.stop()
        self.wait_done()
        self.assertEqual(self.t.run["state"], "stopped")
        self.assertEqual(self.g.params["ra"]["aggression"], 0.9)

    def test_camera_dropouts_restart_the_window_then_give_up(self):
        def dropouts():
            while self.feeding:
                with self.g.lock:
                    self.g.marks.append([self.g.t + 0.5, "camera problem", ""])
                time.sleep(0.05)
        threading.Thread(target=dropouts, daemon=True).start()
        self.t.start(True, use_ai=False)
        self.wait_done()
        self.assertEqual(self.t.run["state"], "failed")
        self.assertIn("kept dropping out", self.t.run["error"])
        self.assertEqual(self.g.params["ra"]["aggression"], 0.9)              # nothing was changed

    def wait_for(self, cond, what):
        for _ in range(4000):
            if cond():
                return
            time.sleep(0.01)
        self.fail(f"timed out waiting for {what}: {self.t.run}")

    def test_keep_tuning_holds_then_tunes_again_when_worse(self):
        self.t.retune_gap_s, self.t.watch_steps = 0.0, 40
        self.t.start(True, use_ai=False, keep=True)
        self.wait_for(lambda: self.t.run.get("phase") == "watching" and len(self.t.run.get("checks", [])) >= 2, "holding")
        tuned = self.g.params["ra"]["aggression"]
        self.assertLess(tuned, 0.9)
        self.assertEqual(self.t.run["state"], "running")                         # still on: holding the best settings
        rounds = self.t.run["rounds"]
        self.g.params["ra"]["aggression"] = 1.6                                   # something made guiding much worse
        self.wait_for(lambda: self.t.run["rounds"] > rounds, "a second round")
        self.assertLess(self.g.params["ra"]["aggression"], 1.6)                   # tuned again
        self.t.stop()
        self.wait_done()
        self.assertFalse(self.t.saved["keep"]["on"])

    def test_keep_tuning_waits_for_guiding_and_carries_on_after_a_restart(self):
        self.t.watch_steps = 40
        self.t.start(True, use_ai=False, keep=True)
        self.wait_for(lambda: self.t.run.get("phase") == "watching", "holding")
        self.g.state = "stopped"                                                  # a slew to the next target
        self.wait_for(lambda: (self.t.run.get("activity") or {}).get("kind") == "waiting", "waiting")
        self.g.state = "guiding"
        n = len(self.t.run["checks"])
        self.wait_for(lambda: len(self.t.run["checks"]) > n, "a check after guiding resumed")
        # the service restarts (an update): keep tuning was on, so it carries on by itself, before guiding starts
        self.t._stop.set()                                                        # the old process ends (not a Stop)
        self.wait_done()
        self.g.state = "looping"
        t2 = AutoTuner(self.g, self.t.ai, self.d, lambda: self.rig, lambda: 0.6)
        t2.window_steps, t2.skip_steps = 40, 2
        self.assertIsNotNone(t2.resume())
        self.wait_for(lambda: (t2.run.get("activity") or {}).get("kind") == "waiting", "the resumed run waiting")
        t2.stop()
        self.assertIsNone(AutoTuner(self.g, self.t.ai, self.d, lambda: self.rig, lambda: 0.6).resume())

    def test_settings_saved_per_camera_move_to_its_mount(self):
        self.t.saved["rigs"]["CAM"] = {"label": "CAM", "log": [], "best": {"params": {"ra": {"aggression": 0.5}}}}
        rig = {"key": "ZWO AM5 | CAM", "legacy": "CAM", "label": "ZWO AM5 · CAM", "mount": "ZWO AM5"}
        t2 = AutoTuner(self.g, self.t.ai, self.d, lambda: rig, lambda: 0.6)
        t2.saved = self.t.saved
        self.assertEqual(t2.rig_status()["best"]["params"]["ra"]["aggression"], 0.5)
        self.assertIn("ZWO AM5 | CAM", t2.saved["rigs"])
        self.assertNotIn("CAM", t2.saved["rigs"])
        other = {"key": "ZWO AM3 | CAM", "legacy": "CAM", "label": "ZWO AM3 · CAM"}  # another mount: nothing saved
        t3 = AutoTuner(self.g, self.t.ai, self.d, lambda: other, lambda: 0.6)
        t3.saved = t2.saved
        self.assertIsNone(t3.rig_status()["best"])

    def test_needs_guiding(self):
        self.g.state = "looping"
        with self.assertRaisesRegex(DeviceError, "start guiding"):
            self.t.start(True)


if __name__ == "__main__":
    unittest.main()
