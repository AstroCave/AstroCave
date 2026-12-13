"""The Sun master: sometimes one rig has the Sun and sometimes the other, so the master can change."""
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.sunmaster import MAX_AGE_H, SunMaster, _utc


class Clock:
    def __init__(self): self.t = time.time()
    def __call__(self): return self.t


class SunMasterTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp()); self.c = Clock()
        self.m = {"home_utc": _utc(self.c.t - 3600), "sync_lost_utc": "", "park": {"parked": False}, "tracking": True}
        self.peers = {}
        self.sm = SunMaster(self.d, lambda: "pier1", lambda: self.m, self.c, fetch=self.fetch)

    def fetch(self, url, timeout):
        if url not in self.peers:
            raise OSError("no answer")
        return self.peers[url]

    def test_a_sync_makes_this_rig_master_until_home_park_or_age(self):
        self.assertFalse(self.sm.status()["master"])
        self.sm.record_sync(82.4, "by hand")
        st = self.sm.status()
        self.assertTrue(st["master"]); self.assertEqual((st["rig"], st["before_arcmin"]), ("pier1", 82.4))
        self.m["park"]["parked"] = True
        self.assertEqual(self.sm.status()["why"], "parked")
        self.m["park"]["parked"] = False
        self.c.t += 60; self.m["home_utc"] = _utc(self.c.t)          # a Home drops the sync
        self.assertIn("homed", self.sm.status()["why"])
        self.c.t += 60; self.sm.record_sync(0.5, "Centre")
        self.assertTrue(self.sm.status()["master"])
        self.c.t += MAX_AGE_H * 3600 + 60
        self.assertIn("more than", self.sm.status()["why"])
        self.assertTrue(SunMaster(self.d, lambda: "w", lambda: self.m, self.c).status()["synced_utc"])   # kept

    def test_the_master_is_whichever_peer_is_synced_now(self):
        self.sm.set_peers(["http://east:8080/", "http://gone:8080"])
        self.assertIsNone(self.sm.peer_master())
        self.assertEqual(self.sm.advice(), "")
        self.peers["http://east:8080/api/sun/master"] = {"rig": "pier2", "master": False, "why": "parked"}
        self.assertIsNone(self.sm.peer_master())
        self.peers["http://east:8080/api/sun/master"] = {"rig": "pier2", "master": True, "age_min": 3.0,
                                                         "synced_utc": _utc()}
        self.assertEqual(self.sm.peer_master()["rig"], "pier2")
        self.assertIn("this mount's own pointing", self.sm.advice())
        with self.assertRaises(ValueError):
            self.sm.set_peers(["east:8080"])


try:
    from fastapi.testclient import TestClient
    from helpers import MountFixture
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi not installed")
class ApiTests(unittest.TestCase):
    def test_sync_on_the_sun_needs_confirming_and_reports(self):
        from acave_api.app import create_app
        f = MountFixture()
        try:
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            self.assertFalse(c.get("/api/sun/master").json()["master"])
            self.assertEqual(c.post("/api/mount/sync_sun", json={}).status_code, 409)   # a refused device action
            r = c.post("/api/sun/master/settings", json={"peers": ["http://10.0.0.9:8080"]})
            self.assertEqual(r.json()["peers"], ["http://10.0.0.9:8080"])
            self.assertEqual(c.post("/api/sun/master/settings", json={"peers": ["nope"]}).status_code, 400)
            self.assertIsNone(c.get("/api/sun/master/peer").json()["peer"])   # nobody answers there
        finally:
            f.close()


if __name__ == "__main__":
    unittest.main()
