"""The processing advisor on the processing computer: the lessons of an ASIAIR-format batch, held in tests.
Made-up folders and frames only; no PixInsight, no NAS, no rig."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2] / "processing")]
from acave_processing.advisor import inventory, runner, watch  # noqa: E402


def light(d: Path, obj: str, exp: str, filt: str, gain: int, stamp: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"Light_{obj}_{exp}s_Bin1_2600MC_{filt + '_' if filt else ''}gain{gain}_{stamp}_217deg_-3.3F_0001.fit"
    f.write_bytes(b"x")
    return f


def header(_p):
    return {"OFFSET": 50, "NAXIS1": 6240}


class Inventory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ASIAIR"

    def tearDown(self):
        self.tmp.cleanup()

    def frames(self, aliases=None):
        return inventory.scan([self.root], aliases, header=header)

    def test_one_copy_per_time_stamp_and_names_matched(self):
        for i in range(12):   # an ASIAIR-format folder keeps Live/ and Autorun/ copies of the same exposure
            for top in ("Autorun", "Live"):
                light(self.root / top / "Light" / "M 31", "M 31", "300.0", "", 100, f"20251001-2{i:05d}")
        for i in range(10):   # the same object under another spelling
            light(self.root / "Plan" / "Light" / "Markarian's Chain", "MC", "300.0", "RAW", 100, f"20250301-2{i:05d}")
            light(self.root / "Autorun" / "Light" / "Markarians Chain", "MC", "300.0", "RAW", 100, f"20250302-2{i:05d}")
        fs = self.frames({"Markarian's Chain": "Markarians Chain"})
        m31 = [f for f in fs if f.obj == "M 31"]
        self.assertEqual(len(m31), 12)                       # not 24
        self.assertEqual({f.filter for f in m31}, {"none"})   # a full name without a filter word: no filter
        self.assertEqual(len([f for f in fs if f.obj == "Markarians Chain"]), 20)

    def test_proposals_keep_antt_apart_and_say_what_is_left_out(self):
        for i in range(40):
            light(self.root / "Autorun" / "Light" / "NGC 6910", "N", "300.0", "RAW", 100, f"20260901-0{i:05d}")
        for i in range(15):
            light(self.root / "Autorun" / "Light" / "NGC 6910", "N", "300.0", "LPro", 100, f"20260902-0{i:05d}")
        for i in range(20):
            light(self.root / "Autorun" / "Light" / "NGC 6910", "N", "300.0", "AntT", 100, f"20260903-0{i:05d}")
        for i in range(24):   # another gain: no matching calibration
            light(self.root / "Autorun" / "Light" / "NGC 6910", "N", "300.0", "AntT", -25, f"20260826-0{i:05d}")
        for i in range(3):    # too few to help
            light(self.root / "Autorun" / "Light" / "NGC 6910", "N", "180.0", "RAW", 100, f"20260904-0{i:05d}")
        done = {(inventory.onorm("NGC 6910"), "broadband"): {"hours": 3.3}}
        props = inventory.propose(self.frames(), done, min_frames=8)
        bb = next(p for p in props if p["family"] == "broadband")
        db = next(p for p in props if p["family"] == "dualband")
        self.assertEqual(sorted(bb["filters"]), ["lpro", "raw"])       # L-Pro with the broadband...
        self.assertEqual(db["filters"], ["antt"])                      # ...never with AntT
        self.assertAlmostEqual(bb["hours_total"], 4.6, places=1)
        self.assertAlmostEqual(bb["hours_add"], 1.3, places=1)
        self.assertTrue(any("too few" in x for x in bb["left_out"]))
        self.assertTrue(any("another gain" in x for x in db["left_out"]))
        self.assertEqual(len(bb["lights"]), 55)

    def test_nothing_proposed_when_little_would_be_added(self):
        for i in range(20):
            light(self.root / "Autorun" / "Light" / "Sadr", "S", "300.0", "RAW", 100, f"20260801-0{i:05d}")
        done = {(inventory.onorm("Sadr"), "broadband"): {"hours": 1.5}}
        self.assertEqual(inventory.propose(self.frames(), done), [])   # 1.7 h vs 1.5 h: not worth a stack

    def test_what_is_stacked_comes_from_the_provenance(self):
        nas = Path(self.tmp.name) / "AstroCave"
        p = nas / "M_31-20261128" / "pixinsight" / "process"
        p.mkdir(parents=True)
        (p / "M_31_79x_standard.provenance.json").write_text(json.dumps(
            {"target": "M 31", "integration_s": 4740, "filter": "UVIR", "final_tif": "M_31_79x_standard.tif",
             "frames_used": 79}))
        done = inventory.stacked(nas)
        self.assertEqual(done[("m31", "broadband")]["hours"], 1.32)
        self.assertTrue(done[("m31", "broadband")]["picture"].endswith("M_31_79x_standard.tif"))


class Watch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name) / "work"
        self.nas = Path(self.tmp.name) / "nas"
        self.state = Path(self.tmp.name) / "watch.json"
        self.work.mkdir()
        self.nas.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def look(self, now, **kw):
        return watch.look(self.work, self.nas, self.state, floor_gb=0, now=now, **kw)

    def test_a_quiet_status_is_a_stall_but_done_is_not(self):
        st = self.work / "IC_59-20261129" / "pixinsight"
        st.mkdir(parents=True)
        (st / "status.json").write_text(json.dumps({"step": "debayer"}))
        t = time.time()
        os.utime(st / "status.json", (t - 3600, t - 3600))
        self.assertEqual([f["kind"] for f in self.look(t)], ["stall"])
        (st / "status.json").write_text(json.dumps({"step": "done"}))
        os.utime(st / "status.json", (t - 3600, t - 3600))
        self.assertEqual(self.look(t), [])

    def test_a_nas_save_is_stuck_only_when_its_files_stop_growing(self):
        (self.work / "Sadr-20261129").mkdir()
        dest = self.nas / "Sadr-20261129"
        dest.mkdir()
        (dest / "a.xisf").write_bytes(b"x" * 100)
        t = 1_000_000.0
        self.assertEqual(self.look(t), [])                                   # first look: noted
        (dest / "b.xisf").write_bytes(b"x" * 100)
        self.assertEqual([f["kind"] for f in self.look(t + 600)], ["saving"])  # growing: fine
        self.assertEqual(self.look(t + 900), [])                             # quiet, but not long yet
        self.assertEqual([f["kind"] for f in self.look(t + 600 + 25 * 60)], ["save_stuck"])

    def test_a_false_failure_is_named(self):
        dest = self.nas / "NGC_2335-20261129" / "pixinsight" / "process"
        dest.mkdir(parents=True)
        (dest / "NGC_2335_55x.provenance.json").write_text("{}")
        out = self.look(time.time(), failed=["NGC_2335-20261129", "SH2_131-20261129"])
        self.assertEqual([(f["kind"], f["target"]) for f in out], [("false_failed", "NGC_2335-20261129")])

    def test_space_under_the_floor(self):
        out = watch.look(self.work, None, None, floor_gb=10 ** 9)
        self.assertEqual([f["kind"] for f in out], ["space"])
        self.assertIn("only you empty", out[0]["text"])


class Runner(unittest.TestCase):
    def test_a_stack_folder_is_links_only_and_antt_never_meets_lpro(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = [light(tmp / "src", "M 31", "300.0", "RAW", 100, f"20251001-2{i:05d}") for i in range(3)]
            (tmp / "darks").mkdir()
            (tmp / "darks" / "Dark_300s.fit").write_bytes(b"d")
            prop = {"id": "p1", "object": "M 31", "family": "broadband", "filters": ["raw"], "hours_total": 0.3,
                    "lights": [str(p) for p in src], "ra_deg": 10.68, "dec_deg": 41.27}
            out = runner.run_proposal(prop, {}, tmp / "work", {"Dark": [str(tmp / "darks")]}, dry_run=True)
            stack = Path(out["stack"])
            links = list((stack / "data" / "Autorun" / "Light" / "M 31").iterdir())
            self.assertEqual(len(links), 3)
            self.assertTrue(all(p.is_symlink() for p in links))
            self.assertTrue((stack / "data" / "Autorun" / "Dark" / "Dark_300s.fit").is_symlink())
            self.assertIn("--filters", out["cmd"])
            self.assertEqual(out["cmd"][out["cmd"].index("--filters") + 1], "raw")
            with self.assertRaises(ValueError):
                runner.run_proposal({**prop, "family": "dualband", "filters": ["antt", "lpro"]}, {}, tmp / "w", {},
                                    dry_run=True)
            with self.assertRaises(ValueError):
                runner.run_proposal({**prop, "ra_deg": None}, {}, tmp / "w2", {}, dry_run=True)


class CompanionLoop(unittest.TestCase):
    """The companion's advisor tick against a fake rig: off by default; on, it sends the report, takes one approved
    request, runs it, and reports back; a request the computer cannot match fails plainly."""

    def test_tick(self):
        import threading
        from unittest import mock
        from acave_processing import config, service
        from acave_processing.advisor import report as adv_report, runner as adv_runner

        class FakeRig:
            def __init__(self):
                self.calls, self.waiting = [], []

            def api(self, path, body=None, timeout=30):
                self.calls.append((path, body))
                if path == "/api/advisor/report":
                    return {"ok": True, "waiting": self.waiting}
                return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            svc = object.__new__(service.Service)
            svc.cfg = config.Config(tmp / "config.json")
            svc.rig, svc._stop = FakeRig(), threading.Event()
            self.assertIsNone(svc.advisor_tick())          # off unless enabled
            self.assertEqual(svc.rig.calls, [])
            svc.cfg.data["advisor"] = {"enabled": True, "light_roots": [], "check_pictures": False}
            prop = {"id": "p1", "object": "M 31", "family": "broadband", "filters": ["raw"], "lights": ["a"],
                    "hours_total": 18.4, "hours_add": 17.1}
            full = {"kind": "astrocave-advisor-report", "proposals": [prop], "findings": [], "pictures": []}
            svc.rig.waiting = [{"id": "a1", "kind": "run_proposal", "ref": "p1"},
                               {"id": "a2", "kind": "run_proposal", "ref": "p1"}]
            ran = []
            with mock.patch.object(config, "config_dir", return_value=tmp), \
                    mock.patch.object(service.Service, "pipeline_env", return_value=({}, tmp / "work", None)), \
                    mock.patch.object(adv_report, "build", return_value=full), \
                    mock.patch.object(adv_runner, "run_proposal",
                                      side_effect=lambda p, *a, **k: ran.append(p["id"]) or {"ok": True}):
                svc.advisor_tick()
                paths = [c[0] for c in svc.rig.calls]
                self.assertEqual(paths, ["/api/advisor/report", "/api/advisor/requests/a1/take",
                                         "/api/advisor/requests/a1/done"])   # one request per tick
                self.assertEqual(ran, ["p1"])
                self.assertTrue((tmp / "advisor-report.json").exists())   # the file lists stay here
                svc.rig.calls.clear()
                svc.rig.waiting = [{"id": "a3", "kind": "run_proposal", "ref": "gone"}]
                svc.advisor_tick()
                done = svc.rig.calls[-1]
                self.assertEqual(done[0], "/api/advisor/requests/a3/done")
                self.assertFalse(done[1]["ok"])
                self.assertIn("no longer", done[1]["result"]["error"])


class Quality(unittest.TestCase):
    def test_a_washed_out_core_and_fat_stars_compare_worse(self):
        try:
            import numpy as np
            import tifffile
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("numpy, scipy and tifffile are needed for the picture check")
        from acave_processing.advisor import quality
        rng = np.random.default_rng(1)

        def picture(core, star_r):
            a = np.full((512, 768, 3), 0.07, np.float32) + rng.normal(0, 0.003, (512, 768, 3)).astype(np.float32)
            yy, xx = np.mgrid[:512, :768]
            a += (core * np.exp(-(((yy - 256) ** 2 + (xx - 384) ** 2) / (2 * 60.0 ** 2))))[..., None]
            for y, x in rng.integers(20, 490, (150, 2)):
                x = x * 3 // 2
                a[..., 0] += 0.9 * np.exp(-(((yy - y) ** 2 + (xx - x) ** 2) / (2 * star_r ** 2)))
                a[..., 1:] += 0.7 * np.exp(-(((yy - y) ** 2 + (xx - x) ** 2) / (2 * star_r ** 2)))[..., None]
            return (np.clip(a, 0, 1) * 65535).astype(np.uint16)

        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old.tif", Path(tmp) / "new.tif"
            tifffile.imwrite(old, picture(1.2, 2.2))
            tifffile.imwrite(new, picture(0.75, 1.4))
            c = quality.compare(new, old)
            got = {x["what"]: x["verdict"] for x in c["changes"]}
            self.assertEqual(got["core blown to white (%)"], "better")
            self.assertEqual(got["star size (px)"], "better")
            self.assertIn("better", c["summary"])


if __name__ == "__main__":
    unittest.main()
