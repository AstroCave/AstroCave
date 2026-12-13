"""Pre-flight check: each item from the status, and a night with a wrong clock and filter caught."""

from __future__ import annotations

import json
import unittest

import _path  # noqa: F401
from acave_api import preflight


def status(**over) -> dict:
    st = {
        "mount": {"connected": True, "tracking": True, "time_synced": True, "park": {"parked": False}, "alarms": [],
                  "sun": {"alt_deg": -20.0}},
        "camera": {"connected": True, "temperature_c": -19.8, "cooler_on": True, "cooler_target_c": -20.0,
                   "cooler_power_pct": 40.0},
        "wheel": {"device": "EFW", "connected": True, "slot": 2, "filter": "AntT",
                  "names": ["LPro", "AntT", "Slot 3", "Slot 4", "Raw"]},
        "center": {"available": True},
        "optics": {"main_focal_mm": 348.0},
        "focuser": {"device": "EAF", "connected": True, "position": 35452, "temperature_c": 8.1},
        "guide": {"enabled": True, "connected": True, "equipment_connected": True, "frame": {"stats": {"stars": 43}}},
        "powerbox": {"POWER_SENSORS": {"SENSOR_VOLTAGE": 12.2}},
        "dew": {"heater": "pwm:1", "mode": "auto", "percent": 38.0, "output_on": True},
        "health": {"problems": []},
        "weather": {"tonight": {"dark_hours": 11, "clear_hours": 11, "best_seeing": "1.5-2\""}},
    }
    for k, v in over.items():
        st[k] = {**st[k], **v}
    return st


def run(st, **kw):
    args = {"mount_time": {"UTC": "2026-10-24T23:09:14", "OFFSET": "-4.00"}, "pi_offset_h": -4.0, "free_mb": 50000.0,
            "min_free_mb": 1000.0, "polar_latest": {"enough": True, "total_arcmin": 2.0, "night": "2026-10-22"},
            "solve_filter": "auto", "sun_alt_deg": -20.0}
    args.update(kw)
    out = preflight.check(st, **args)
    json.dumps(out)
    return out, {i["key"]: i for i in out["items"]}


class Preflight(unittest.TestCase):
    def test_a_ready_rig_is_all_ok(self):
        out, items = run(status())
        self.assertEqual(out["state"], "ok", [i for i in out["items"] if i["state"] != "ok"])
        self.assertIn("Raw", items["solve_filter"]["detail"])
        self.assertEqual(out["counts"]["fail"], 0)

    def test_the_night_of_24_october(self):
        """The ZWO app set the mount's zone to -5 h; the cooler was off; gotos had failed."""
        st = status(camera={"cooler_on": False, "temperature_c": 13.1},
                    mount={"alarms": [{"text": "goto failed: the mount stopped 84.0 deg from the target"}]})
        out, items = run(st, mount_time={"UTC": "2026-10-25T00:08:03", "OFFSET": "-5.00"})
        self.assertEqual(out["state"], "fail")
        self.assertEqual(items["mount_clock"]["state"], "fail")
        self.assertEqual(items["mount_clock"]["action"], "mount_clock")
        self.assertIn("another app", items["mount_clock"]["detail"])
        self.assertEqual(items["cooler"]["state"], "warn")
        self.assertEqual(items["cooler"]["action"], "cooler")
        self.assertEqual(items["mount_alarms"]["state"], "warn")

    def test_narrowband_without_a_broadband_slot(self):
        st = status(wheel={"names": ["Ha", "OIII", "SII"], "filter": "Ha", "slot": 1})
        _, items = run(st)
        self.assertEqual(items["solve_filter"]["state"], "warn")

    def test_failures(self):
        st = status(mount={"connected": False}, camera={"connected": False},
                    guide={"connected": False}, powerbox={"POWER_SENSORS": {"SENSOR_VOLTAGE": 11.0}})
        out, items = run(st, free_mb=500.0)
        for k in ("mount", "camera", "guide", "power", "disk"):
            self.assertEqual(items[k]["state"], "fail", k)
        self.assertEqual(out["counts"]["fail"], 5)

    def test_remote_storage(self):
        st = status()
        st["remote"] = {"settings": {"enabled": True, "kind": "folder", "path": "/mnt/astro"}, "mounted": False,
                        "state": {"state": "error", "last_error": "not mounted"}}
        _, items = run(st)
        self.assertEqual(items["remote"]["state"], "fail")
        st["remote"] = {"settings": {"enabled": True, "kind": "ssh"}, "state": {"state": "idle", "copied_total": 40,
                                                                              "pending": 1}}
        _, items = run(st)
        self.assertEqual(items["remote"]["state"], "ok")
        self.assertIn("40 files", items["remote"]["detail"])
        st["remote"] = {"settings": {"enabled": False}}
        _, items = run(st)
        self.assertNotIn("remote", items)

    def test_cooling_and_parked_and_cloud(self):
        st = status(camera={"temperature_c": -8.0}, mount={"park": {"parked": True}},
                    weather={"tonight": {"dark_hours": 10, "clear_hours": 2}})
        _, items = run(st)
        self.assertEqual(items["cooler"]["state"], "warn")
        self.assertIn("-8.0", items["cooler"]["detail"])
        self.assertEqual(items["mount"]["state"], "warn")
        self.assertEqual(items["weather"]["state"], "warn")


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class StartModes(unittest.TestCase):
    """The start checks as the page's own Sun and night checks."""

    def test_before_the_sun(self):
        st = status(wheel={"filter": "Dark", "slot": 3, "names": ["LPro", "AntT", "Dark", "Slot 4", "Raw"]})
        st["sequence"] = {"state": "running"}
        st["roof"] = {"state": "open", "source": "declared"}
        st["data_drive"] = {"state": "drive", "drive": "/srv/acave"}
        solar = {"bodies": {"sun": {"alt_deg": 8.0}}, "problems": [], "telescope": "60 mm H-alpha"}
        sw = {"state": "off", "settings": {"max_recordings": 0}, "last_focus": {"position": 35200, "utc": "2026-12-01T15:00Z"}}
        out, items = run(st, mode="sun", solar=solar, sunwatch=sw)
        self.assertEqual(items["plan"]["state"], "fail")
        self.assertEqual((items["wheel_mode"]["state"], items["wheel_mode"]["action"]), ("fail", "wheel_sun"))
        self.assertEqual(items["sun_alt"]["state"], "warn")
        self.assertEqual(items["sun_focus"]["state"], "warn")            # 252 steps from the last Sun focus
        self.assertEqual(items["roof"]["state"], "ok")
        self.assertEqual(out["state"], "fail")

    def test_before_the_night(self):
        st = status(wheel={"filter": "Dark", "slot": 3, "names": ["LPro", "AntT", "Dark", "Slot 4", "Raw"]},
                    camera={"cooler_on": False})
        st["sequence"] = {"state": "idle"}
        out, items = run(st, mode="night", sunwatch={"state": "watching"})
        self.assertEqual(items["sunwatch"]["state"], "fail")
        self.assertEqual(items["wheel_mode"]["action"], "wheel_night")
        self.assertEqual(items["cooler_mode"]["action"], "cooler")
        self.assertEqual(items["roof"]["state"], "warn", "no roof on this rig: look yourself")

    def test_a_camera_without_a_cooler_is_not_asked_for_one(self):   # e.g. an ASI432MM
        st = status(camera={"cooler_on": None, "cooling_state": "off"})
        st["sequence"] = {"state": "idle"}
        _, items = run(st, mode="night", sunwatch={"state": "off"})
        self.assertNotIn("cooler_mode", items)

    def test_no_mode_no_start_items(self):
        _, items = run(status())
        self.assertNotIn("wheel_mode", items)


class PreflightApi(unittest.TestCase):
    def test_routes(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        f = MountFixture()
        try:
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            j = c.get("/api/preflight").json()
            self.assertIn(j["state"], ("ok", "warn", "fail"))
            self.assertTrue(any(i["key"] == "mount" for i in j["items"]), j)
            self.assertTrue(c.post("/api/preflight/fix/mount_clock").json()["ok"])
            self.assertGreaterEqual(c.post("/api/preflight/fix/nonsense").status_code, 400)
        finally:
            f.close()



class PlanFilters(unittest.TestCase):
    """A survey block that names no filter would shoot through Raw."""

    def test_blank_filters_on_raw_fail_and_named_pass(self):
        from acave_api import preflight as pf
        wheel = {"names": ["LPro", "AntT", "UV-IR", "Dark", "Raw"], "filter": "Raw", "slot": 5}
        plan = {"targets": [{"name": "M 101", "rows": [{"kind": "light", "filter": None}]},
                            {"name": "M 108", "rows": [{"kind": "light", "filter": 3}]}]}
        it = pf.plan_filter_item(plan, wheel)
        self.assertEqual(it.state, "fail")
        self.assertIn("M 101", it.detail)
        self.assertNotIn("M 108", it.detail)
        plan["targets"][0]["rows"][0]["filter"] = 3
        self.assertEqual(pf.plan_filter_item(plan, wheel).state, "ok")
        self.assertIsNone(pf.plan_filter_item(plan, {"names": []}))   # no wheel
        dark = {"targets": [{"name": "Darks", "rows": [{"kind": "dark", "filter": None}]}]}
        self.assertEqual(pf.plan_filter_item(dark, wheel).state, "ok")   # calibration rows need no filter


if __name__ == "__main__":
    unittest.main()
