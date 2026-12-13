"""Publishing (if it is signed, it is published): the
queue, the tiers, the publishing computer's fenced key, and the rig keeping nights to itself."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import publish
from acave_api.publish import Publishing

try:
    from fastapi.testclient import TestClient
    from helpers import MountFixture
except ImportError:  # pragma: no cover
    TestClient = None


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp()); self.c = Clock(); self.busy = ""; self.log = []
        self.p = Publishing(self.d, self.c, busy=lambda: self.busy, record=self.log.append)
        code = self.p.start_pairing()["code"]
        self.key = self.p.pair(code, {"name": "processor", "version": "0.1.0"})["key"]
        self.comp = self.p.who(self.key)

    def test_tiers_private_is_kept_public_and_members_queue(self):
        priv = self.p.add("Objects/M 31/a.tif", "private", "ASO-2026-0010")
        self.assertEqual(priv["state"], "private")
        pub = self.p.add("Objects/M 31/b.tif", "public", "ASO-2026-0011")
        mem = self.p.add("Objects/M 33/c.tif", "members", "ASO-2026-0012")
        self.assertEqual((pub["state"], mem["state"]), ("queued", "queued"))
        self.assertEqual(self.p.add("Objects/M 31/b.tif", "public")["id"], pub["id"])   # signed again: one entry
        with self.assertRaises(ValueError):
            self.p.add("Objects/M 31/d.tif", "everyone")
        with self.assertRaises(ValueError):
            self.p.add("Autorun/Light/M 31/x.fit", "public")
        got = self.p.claim(self.comp)["item"]
        self.assertEqual(got["id"], pub["id"])                    # private is never handed out
        self.assertIn("b.tif signed ASO-2026-0011 -> public", " ".join(self.log))   # in the daily audit record

    def test_nothing_is_handed_out_while_the_rig_is_busy(self):
        self.p.add("Objects/M 31/b.tif", "public")
        self.busy = "the plan Night is running"
        r = self.p.claim(self.comp)
        self.assertIsNone(r["item"]); self.assertIn("busy", r["note"])
        self.busy = ""
        self.assertIsNotNone(self.p.claim(self.comp)["item"])

    def test_progress_needs_the_claim_and_withdraw_asks_for_a_takedown(self):
        it = self.p.add("Objects/M 31/b.tif", "public", "ASO-2026-0011")
        c = self.p.claim(self.comp)["item"]
        with self.assertRaises(PermissionError):
            self.p.progress(self.comp, it["id"], {"state": "published", "token": "wrong"})
        d = self.p.progress(self.comp, it["id"], {"state": "published", "token": c["token"],
                                                 "links": ["https://example.org/m31"]})
        self.assertEqual((d["state"], d["links"]), ("published", ["https://example.org/m31"]))
        self.assertNotIn("token", d)
        self.p.withdraw(it["id"])
        td = self.p.claim(self.comp)["takedown"]
        self.assertEqual([t["id"] for t in td], [it["id"]])
        self.p.progress(self.comp, it["id"], {"state": "removed"})
        self.assertEqual(self.p.claim(self.comp)["takedown"], [])
        self.assertEqual(Publishing(self.d, self.c).status()["items"][0]["state"], "removed")   # kept across restarts

    def test_another_computer_cannot_touch_or_fetch_a_picture(self):
        it = self.p.add("Objects/M 31/b.tif", "public")
        self.p.claim(self.comp)
        code = self.p.start_pairing()["code"]
        other = self.p.who(self.p.pair(code, {"name": "other"})["key"])
        with self.assertRaises(PermissionError):
            self.p.file_of(other, it["id"])
        with self.assertRaises(PermissionError):
            self.p.progress(other, it["id"], {"state": "published"})
        self.assertEqual(self.p.file_of(self.comp, it["id"]), "Objects/M 31/b.tif")

    def test_a_silent_computer_gives_the_picture_back_and_removal_ends_its_key(self):
        it = self.p.add("Objects/M 31/b.tif", "public")
        self.p.claim(self.comp)
        self.c.t += publish.STALE_S + 1
        self.assertEqual(self.p.status()["items"][0]["state"], "queued")
        self.p.claim(self.comp)
        self.p.remove_computer(self.comp["id"])
        self.assertIsNone(self.p.who(self.key))
        self.assertEqual(self.p.status()["items"][0]["state"], "queued")
        self.assertEqual(it["path"], "Objects/M 31/b.tif")

    def test_scope_is_only_the_queue(self):
        ok = [("POST", "/api/publish/claim"), ("POST", "/api/publish/heartbeat"),
              ("POST", "/api/publish/items/0123456789ab/progress"), ("GET", "/api/publish/items/0123456789ab/file")]
        no = [("GET", "/api/status"), ("POST", "/api/mount/goto"), ("POST", "/api/roof/open"), ("GET", "/api/publish"),
              ("POST", "/api/publish/items/0123456789ab/withdraw"), ("POST", "/api/publish/pairing"),
              ("GET", "/api/gallery/file"), ("POST", "/api/update/install"), ("POST", "/api/sign/claim")]
        self.assertTrue(all(publish.allowed(m, p) for m, p in ok))
        self.assertFalse([x for x in no if publish.allowed(*x)])


@unittest.skipIf(TestClient is None, "fastapi not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.f.cfg.server.token = "s3cret"
        self.f.cfg.data_dir = self.f.tmp / "data"
        o = self.f.cfg.data_dir / "Objects" / "M 31"
        o.mkdir(parents=True)
        (o / "M_31_v8.tif").write_bytes(b"II*\x00picture")
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))
        self.rig = {"Authorization": "Bearer s3cret"}

    def tearDown(self):
        self.f.close()

    def test_signed_is_published_and_the_key_opens_only_its_queue(self):
        c = self.client
        r = c.post("/api/sign/requests", json={"path": "Objects/M 31/M_31_v8.tif", "tier": "public"}, headers=self.rig)
        self.assertEqual((r.status_code, r.json()["tier"]), (200, "public"), r.text)
        self.assertEqual(c.post("/api/sign/requests", json={"path": "Objects/M 31/M_31_v8.tif", "tier": "all"},
                                headers=self.rig).status_code, 400)
        sid = c.post("/api/sign/claim", json={}, headers=self.rig).json()["request"]["id"]
        done = c.post(f"/api/sign/requests/{sid}/finish", json={"ok": True, "serial": "ASO-2026-0013"}, headers=self.rig).json()
        self.assertEqual(done["publish"]["state"], "queued")
        # pairing: no code open, then the code from the page
        self.assertEqual(c.post("/api/publish/pair", json={"code": "000000"}).status_code, 400)
        code = c.post("/api/publish/pairing", json={}, headers=self.rig).json()["code"]
        key = c.post("/api/publish/pair", json={"code": code, "name": "processor"}).json()["key"]
        pub = {"Authorization": "Bearer " + key}
        for m, p in (("GET", "/api/status"), ("POST", "/api/mount/park"), ("GET", "/api/publish"),
                     ("GET", "/api/gallery/file?path=Objects/M 31/M_31_v8.tif"), ("POST", "/api/processing/claim"),
                     ("POST", "/api/publish/pairing")):
            self.assertEqual(c.request(m, p, json={} if m == "POST" else None, headers=pub).status_code, 403, p)
        item = c.post("/api/publish/claim", headers=pub).json()["item"]
        self.assertEqual((item["path"], item["serial"], item["tier"]), ("Objects/M 31/M_31_v8.tif", "ASO-2026-0013", "public"))
        f = c.get(f"/api/publish/items/{item['id']}/file", headers=pub)
        self.assertEqual((f.status_code, f.content), (200, b"II*\x00picture"))
        d = c.post(f"/api/publish/items/{item['id']}/progress", headers=pub,
                   json={"state": "published", "token": item["token"], "links": ["https://example.org/x"]}).json()
        self.assertEqual(d["state"], "published")
        st = c.get("/api/publish", headers=self.rig).json()
        self.assertEqual(st["items"][0]["links"], ["https://example.org/x"])
        self.assertNotIn("key_sha256", st["computers"][0])
        self.assertEqual(c.post(f"/api/publish/items/{item['id']}/withdraw", headers=self.rig).json()["state"], "withdrawn")
        self.assertEqual(c.delete(f"/api/publish/computers/{st['computers'][0]['id']}", headers=self.rig).status_code, 200)
        self.assertEqual(c.post("/api/publish/claim", headers=pub).status_code, 401)   # key ended

    def test_the_signed_copy_comes_back_and_is_what_goes_out(self):
        """The web copies once had no signature line because the queue handed out the unsigned picture."""
        c = self.client
        c.post("/api/sign/requests", json={"path": "Objects/M 31/M_31_v8.tif", "tier": "public"}, headers=self.rig)
        sid = c.post("/api/sign/claim", json={}, headers=self.rig).json()["request"]["id"]
        code = c.post("/api/publish/pairing", json={}, headers=self.rig).json()["code"]
        pub = {"Authorization": "Bearer " + c.post("/api/publish/pair", json={"code": code, "name": "processor"}).json()["key"]}
        # only the picture's own signed names are taken, never the picture itself
        for bad in ("M_31_v8.tif", "other_signed.tif", "../M_31_v8_signed.tif"):
            self.assertEqual(c.post(f"/api/sign/requests/{sid}/file?name={bad}", content=b"x", headers=self.rig).status_code,
                             409, bad)
        r = c.post(f"/api/sign/requests/{sid}/file?name=M_31_v8_signed.tif", content=b"II*\x00signed", headers=self.rig)
        self.assertEqual(r.json()["file"], "Objects/M 31/RELEASE_ASO/M_31_v8_signed.tif", r.text)
        c.post(f"/api/sign/requests/{sid}/file?name=M_31_v8_signed.provenance.json", content=b'{"serial":1}', headers=self.rig)
        self.assertEqual(c.post(f"/api/sign/requests/{sid}/attach", json={"signed": "Objects/M 31/RELEASE_ASO/M_31_v8_signed.tif"},
                                headers=self.rig).status_code, 409)   # not signed yet
        c.post(f"/api/sign/requests/{sid}/finish", json={"ok": True, "serial": "ASO-2026-0013"}, headers=self.rig)
        # published before the copy arrived (the 0015-0024 case): out with the unsigned picture
        item = c.post("/api/publish/claim", headers=pub).json()["item"]
        self.assertEqual(c.get(f"/api/publish/items/{item['id']}/file", headers=pub).content, b"II*\x00picture")
        c.post(f"/api/publish/items/{item['id']}/progress", headers=pub, json={"state": "published", "token": item["token"]})
        a = c.post(f"/api/sign/requests/{sid}/attach", json={"signed": "Objects/M 31/RELEASE_ASO/M_31_v8_signed.tif"},
                   headers=self.rig).json()
        self.assertEqual((a["publish"][0]["state"], a["publish"][0]["refresh"]), ("queued", True))
        again = c.post("/api/publish/claim", headers=pub).json()["item"]
        self.assertEqual((again["id"], again["file"], again["refresh"]),
                         (item["id"], "Objects/M 31/RELEASE_ASO/M_31_v8_signed.tif", True))
        self.assertEqual(c.get(f"/api/publish/items/{again['id']}/file", headers=pub).content, b"II*\x00signed")
        self.assertEqual(c.get(f"/api/publish/items/{again['id']}/sidecar", headers=pub).content, b'{"serial":1}')
        d = c.post(f"/api/publish/items/{again['id']}/progress", headers=pub,
                   json={"state": "published", "token": again["token"]}).json()
        self.assertNotIn("refresh", d)
        self.assertTrue((self.f.cfg.data_dir / "Objects/M 31/M_31_v8.tif").read_bytes() == b"II*\x00picture")   # master untouched
        # the publishing computer's key cannot send or attach signed copies
        self.assertEqual(c.post(f"/api/sign/requests/{sid}/file?name=M_31_v8_signed.tif", content=b"x", headers=pub).status_code, 403)


if __name__ == "__main__":
    unittest.main()
