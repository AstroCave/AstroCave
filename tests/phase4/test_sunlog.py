"""The Sun log built on the rig (acave_api/sunlog.py): synthetic Sun recordings written as real SER
files, a fake app (info, events, AAVSO) and a fake web (SDO)."""
import io
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_api import sunlog
import test_sunreport as ts
from test_sunreport import write_ser

DAY = "2026-11-09"
N = 400


def disk(depth: float, seed: int = 0) -> np.ndarray:
    """A small Sun (radius 150 px) with two spot groups; ``depth``: how dark their cores are."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((N, N)).astype(np.float32)
    rho = np.hypot(xx - 200, yy - 200) / 150
    img = np.where(rho < 1, 3000.0 * (0.4 + 0.6 * np.sqrt(np.clip(1 - rho ** 2, 0, 1))), 30.0)
    for x, y in ((260, 140), (150, 250)):
        img *= 1 - depth * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 4.0 ** 2))
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 65535).astype(np.uint16)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.day_dir = self.data / "Sun" / DAY
        self.day_dir.mkdir(parents=True)
        self.focus_log = []
        self.events = []
        self.fetched = []

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, hms: str, depth: float, frames: int = 8) -> Path:
        p = self.day_dir / f"sun_{DAY}@{hms.replace(':', '-')}.ser"
        h, m, s = (int(v) for v in hms.split(":"))
        old = ts.W, ts.H
        ts.W = ts.H = N   # write_ser writes the module's frame size into the header
        try:
            write_ser(p, [disk(depth, seed=i) for i in range(frames)], datetime(2026, 11, 9, h, m, s, tzinfo=timezone.utc))
        finally:
            ts.W, ts.H = old
        return p

    def info(self):
        return {"version": "0.13.300", "rig": "pier1",
                "solar": {"telescope": "71 mm refractor", "focal_mm": 350, "camera": "ZWO ASI585MC",
                          "mount_model": "AM5", "defaults": {"gain": 0, "exposure_ms": 4.37},
                          "latitude": 44.1234, "longitude": -110.5678},
                "rotator_angle": 12.5, "focuser": {"position": 34627, "temperature_c": -2.0},
                "sunwatch": {"settings": {"video_exposure_ms": 4.37}, "focus_log": self.focus_log,
                             "log": [{"utc": f"{DAY}T13:05:00Z", "text": "on the Sun: watching", "level": "info"}]}}

    def offline(self, url, timeout):
        self.fetched.append((url, timeout))
        raise OSError("network is unreachable")

    def log(self, fetch=None, aavso=None):
        return sunlog.SunLog(self.data, self.info, events=lambda day: list(self.events), aavso=aavso,
                             fetch=fetch or self.offline)


class Page(Fixture):
    def test_page_written_with_the_mark_and_atomically(self):
        self.record("13:10:00", 0.6)
        out = self.log().build(DAY)
        self.assertEqual(out, self.data / "Sun" / "SunLogs" / f"SunLog-{DAY}.html")
        text = out.read_text()
        self.assertIn(sunlog.MARK, text)
        self.assertIn("Sun Log 9 Nov 2026", text)
        self.assertIn("data:image/jpeg;base64,", text)       # the best recording, embedded
        self.assertIn("Not submittable", text)                # no eyepiece count
        self.assertIn("13:10:00", text)
        self.assertIn("pier1", text)
        self.assertEqual([p.name for p in out.parent.iterdir() if p.suffix == ".part"], [])
        # a rebuild replaces its own log (it carries the mark)
        self.assertEqual(self.log().build(DAY), out)

    def test_hand_written_log_is_never_overwritten(self):
        self.record("13:10:00", 0.6)
        logs = self.data / "Sun" / "SunLogs"
        logs.mkdir(parents=True)
        mine = logs / f"SunLog-{DAY}.html"
        mine.write_text("<h1>My own notes</h1>")
        out = self.log().build(DAY, sdo=False)
        self.assertEqual(out.name, f"SunLog-{DAY}-auto.html")
        self.assertEqual(mine.read_text(), "<h1>My own notes</h1>")
        self.assertIn(sunlog.MARK, out.read_text())
        self.assertIn("SDO comparison turned off", out.read_text())

    def test_offline_sdo_degrades_to_a_note(self):
        self.record("13:10:00", 0.6)
        out = self.log().build(DAY, sdo=True)
        text = out.read_text()
        self.assertTrue(self.fetched)
        self.assertTrue(all(t <= sunlog.SDO_TIMEOUT_S for _u, t in self.fetched))
        self.assertIn("SDO could not be reached", text)
        self.assertIn("no comparison this time", text)
        self.assertNotIn("SDO/HMI continuum", text)

    def test_sdo_online_then_reused_offline(self):
        self.record("13:10:00", 0.6)
        from PIL import Image
        a = disk(0.6).astype(np.float32)
        buf = io.BytesIO()
        Image.fromarray(np.clip(a / a.max() * 255, 0, 255).astype(np.uint8)).save(buf, "JPEG")
        name = "20261109_131500_1024_HMIIC.jpg"

        def online(url, timeout):
            return buf.getvalue() if url.endswith(".jpg") else f'<a href="{name}">{name}</a>'.encode()
        text = self.log(fetch=online).build(DAY).read_text()
        self.assertIn("SDO/HMI continuum, 13:15 UT", text)
        self.assertIn("Orientation agrees with SDO", text)
        self.assertTrue((self.data / "Sun" / "SunLogs" / ".sdo" / DAY / name).is_file())
        text = self.log().build(DAY).read_text()             # offline now: the picture fetched earlier
        self.assertIn("the picture fetched earlier is used", text)
        self.assertIn("SDO/HMI continuum, 13:15 UT", text)

    def test_best_is_picked_after_the_last_focus(self):
        self.record("13:10:00", 0.8)   # the deepest spots, but before the refocus
        self.record("14:10:00", 0.5)
        self.focus_log.append({"utc": f"{DAY}T13:40:00Z", "kind": "refocus", "position": 34650, "temperature_f": 50.0})
        text = self.log().build(DAY, sdo=False).read_text()
        self.assertIn("after the focus at 13:40:00 UT", text)
        self.assertIn("<td>14:10:00</td>", text)
        best_row = [ln for ln in text.splitlines() if "<b>best</b>" in ln]
        self.assertEqual(len(best_row), 1)
        self.assertIn("14:10:00", best_row[0])

    def test_no_focus_after_falls_back_to_all_clear(self):
        self.record("13:10:00", 0.8)
        self.record("14:10:00", 0.5)
        self.events.append(("15:00:00", "focus: done at 34700"))     # after every recording
        text = self.log().build(DAY, sdo=False).read_text()
        self.assertIn("no clear recording after a good focus; picked among all clear recordings", text)
        best_row = [ln for ln in text.splitlines() if "<b>best</b>" in ln]
        self.assertIn("13:10:00", best_row[0])
        self.focus_log.clear()
        self.events.clear()
        text = self.log().build(DAY, sdo=False).read_text()
        self.assertIn("no good focus recorded today", text)

    def test_no_site_position_address_or_host(self):
        self.record("13:10:00", 0.6)
        self.events += [("13:00:00", "site lat 44.1234 lon -110.5678 from pier2.home.arpa at 192.168.1.229"),
                        (f"{DAY}T13:01:00Z", "latitude: 44.1234, longitude=-110.5678")]
        text = self.log().build(DAY, sdo=False).read_text()
        for bad in ("44.1234", "110.5678", "192.168.1.229", "home.arpa", "pier2"):
            self.assertNotIn(bad, text)
        self.assertIn("site lat [hidden]", text)

    def test_aavso_eyepiece_count_and_csv(self):
        self.record("13:10:00", 0.6)
        av = {"eyepiece": [{"time_utc": f"{DAY} 13:20:00", "groups": [{"kept": True}, {"kept": False}],
                            "seeing": "G", "confirmed": True}],
              "csv": [f"{DAY} 13:20:00,1,4,1,4,0,0,0,0,G"], "error": ""}
        text = self.log(aavso=lambda day: av).build(DAY, sdo=False).read_text()
        self.assertIn("Eyepiece count recorded", text)
        self.assertIn("1 groups typed", text)
        self.assertIn(f"{DAY} 13:20:00,1,4,1,4,0,0,0,0,G", text)

    def test_no_recordings_still_makes_a_page(self):
        text = self.log().build(DAY).read_text()
        self.assertIn("No recordings were found on the rig for this day.", text)
        self.assertIn(sunlog.MARK, text)
        self.assertFalse(self.fetched)   # no picture: no SDO fetch

    def test_background_job(self):
        self.record("13:10:00", 0.6)
        s = self.log()
        st = s.start(DAY, sdo=False)
        self.assertEqual(st["state"], "working")
        with self.assertRaises(ValueError):
            s.start(DAY)
        for _ in range(600):
            if s.status()["state"] != "working":
                break
            time.sleep(0.05)
        st = s.status()
        self.assertEqual(st["state"], "done", st)
        self.assertEqual(st["file"], f"Sun/SunLogs/SunLog-{DAY}.html")
        with self.assertRaises(ValueError):
            s.start("yesterday")


if __name__ == "__main__":
    unittest.main()


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class EveryDay(Fixture):
    """A report after every completed session, no exceptions: days without one are found and built."""

    def test_days_without_a_log_are_found_and_built(self):
        self.record("13:10:00", 0.6)
        lg = self.log()
        self.assertEqual(lg.missing("2026-11-11"), [])                  # before CATCHUP_FROM: built by hand
        sunlog.CATCHUP_FROM = DAY
        self.addCleanup(setattr, sunlog, "CATCHUP_FROM", "2026-11-24")
        lg = self.log()
        self.assertEqual(lg.missing("2026-11-11", since=DAY), [DAY])
        self.assertEqual(lg.missing("2026-11-20", since=DAY), [])   # older than a week: left alone
        lg.build(DAY, sdo=False)
        self.assertEqual(lg.missing("2026-11-11", since=DAY), [])

    def test_prominence_recording_paired_with_its_disk(self):
        self.record("13:10:00", 0.6)
        prom = self.record("13:11:00", 0.6)
        prom.rename(prom.with_name(prom.name.replace("sun_", "prom_")))
        text = self.log().build(DAY, sdo=False).read_text()
        self.assertIn("1 prominence", text)
        self.assertIn("prominences (limb overexposed), with the disk at 13:10:00 UT", text)
        self.assertIn("prominences at 13:11:00 UT", text)
        best_row = [ln for ln in text.splitlines() if "<b>best</b>" in ln]
        self.assertIn("13:10:00", best_row[0])                    # never the overexposed one
        # The prominences have their own picture in the log, captioned, nothing drawn on it
        self.assertIn('alt="Prominences at the limb"', text)
        self.assertIn("13:11:00 UT: prominences", text)


class SunLogApi(unittest.TestCase):
    """The app builds the Sun log on the rig; a day with no recordings still makes a page."""

    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.c = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_build_from_the_api(self):
        from helpers import wait
        self.assertEqual(self.c.get("/api/sunlog").json()["state"], "idle")
        r = self.c.post("/api/sunlog", json={"day": "2026-11-09", "sdo": False})
        self.assertEqual(r.status_code, 200, r.text)
        wait(lambda: self.c.get("/api/sunlog").json()["state"] != "working", timeout=60, what="the Sun log")
        st = self.c.get("/api/sunlog").json()
        self.assertEqual(st["state"], "done", st)
        self.assertTrue((self.f.cfg.data_dir / st["file"]).is_file())
        self.assertEqual(self.c.post("/api/sunlog", json={"day": "not a day"}).status_code, 409)


class TextureAgainstSdo(unittest.TestCase):
    """The AIA 304 check: the whole disk laid on SDO's, with clear margins (a ring at the limb once scored
    0.6-0.8 alike at every turn)."""

    def setUp(self):
        from scipy import ndimage as nd
        from PIL import Image
        rng = np.random.default_rng(1)
        yy, xx = np.indices((N, N))
        rho = np.hypot(xx - 200, yy - 200) / 150
        ld = 0.4 + 0.6 * np.sqrt(np.clip(1 - rho ** 2, 0, 1))
        self.img = np.where(rho < 1, (3000 + nd.gaussian_filter(rng.normal(0, 1, (N, N)), 6) * 400) * ld, 30)
        self.tmp = tempfile.TemporaryDirectory()
        self.sdo = Path(self.tmp.name) / "20261109_130000_1024_0304.jpg"
        self.pil = lambda a: Image.fromarray(np.clip(a / a.max() * 255, 0, 255).astype(np.uint8))
        self.pil(self.img).save(self.sdo, quality=85)

    def tearDown(self):
        self.tmp.cleanup()

    def test_right_way_up_agrees_with_a_clear_margin(self):
        t = sunlog.texture_check(self.pil(self.img), self.sdo)
        self.assertEqual((t["turn_deg"], t["mirrored"]), (0.0, False))
        self.assertGreater(t["margin"], 3)
        self.assertEqual(sunlog.texture_verdict(t), "agrees")

    def test_mirrored_and_turned_are_caught(self):
        t = sunlog.texture_check(self.pil(self.img[:, ::-1]), self.sdo)
        self.assertTrue(t["mirrored"])
        self.assertEqual(sunlog.texture_verdict(t), "wrong")
        t = sunlog.texture_check(self.pil(np.rot90(self.img)), self.sdo)
        self.assertAlmostEqual(abs(t["turn_deg"]), 90, delta=2)
        self.assertEqual(sunlog.texture_verdict(t), "wrong")

    def test_a_close_call_is_unclear_not_wrong(self):
        self.assertEqual(sunlog.texture_verdict({"turn_deg": 177, "mirrored": True, "as_is_below": 3.2,
                                                 "margin": 0.8}), "unclear")
