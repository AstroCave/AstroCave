"""The feature groups a rig uses (features.py, /api/features).

Not every owner needs every option: setup picks the groups a rig uses, and adding one later is just turning it
on."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.features import KEYS, FeatureService
from helpers import MountFixture

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


class FeatureServiceTests(unittest.TestCase):
    def make(self, pending=False, proposal=None):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        return FeatureService(Path(self.d.name), lambda: pending, lambda: proposal or {})

    def test_an_upgraded_rig_keeps_everything(self):
        """Rigs set up before feature groups existed: no features.json, setup long done: every group stays on."""
        f = self.make(pending=False, proposal={"solar": False, "roof": False})
        self.assertTrue(all(f.current().values()))
        self.assertEqual(f.status()["off"], [])
        self.assertFalse(f.status()["chosen"])

    def test_a_first_setup_gets_the_gears_proposal(self):
        f = self.make(pending=True, proposal={"solar": False, "roof": False})
        cur = f.current()
        self.assertFalse(cur["solar"])
        self.assertFalse(cur["roof"])
        self.assertTrue(cur["deepsky"])

    def test_turning_off_and_on_again(self):
        f = self.make()
        st = f.save({"music": False, "spectroscopy": False})
        self.assertEqual(sorted(st["off"]), ["music", "spectroscopy"])
        self.assertFalse(f.on("music"))
        self.assertTrue(f.on("solar"))
        st = f.save({"music": True})   # only the named group changes
        self.assertEqual(st["off"], ["spectroscopy"])
        self.assertTrue(st["chosen"])

    def test_a_group_added_later_starts_on(self):
        f = self.make()
        f.path.write_text(json.dumps({"features": {"solar": False}}))
        cur = f.current()
        self.assertFalse(cur["solar"])
        self.assertTrue(all(v for k, v in cur.items() if k != "solar"))

    def test_unknown_groups_are_refused(self):
        with self.assertRaises(ValueError):
            self.make().save({"warp_drive": True})

    def test_every_group_is_marked_on_the_page(self):
        """Each group has a CSS rule and at least one element marked with it (a switch that hides nothing is a lie)."""
        page = (Path(_path.__file__).resolve().parents[2] / "phase4" / "acave_api" / "static" / "index.html").read_text()
        for k in KEYS:
            self.assertIn(f'body[data-off~="{k}"]', page, k)
            self.assertRegex(page, rf'data-feature="{re.escape(k)}"', k)


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class FeatureApiTests(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_get_and_set(self):
        st = self.client.get("/api/features").json()
        self.assertEqual(set(st["features"]), set(KEYS))
        self.assertEqual(st["off"], [])
        r = self.client.post("/api/features", json={"features": {"lunar": False}})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["off"], ["lunar"])
        self.assertEqual(self.client.get("/api/features").json()["off"], ["lunar"])
        self.assertEqual(self.client.post("/api/features", json={"bogus": True}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
