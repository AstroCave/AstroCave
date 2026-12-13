"""AstroCave's own accounts, API tokens, roles and the scripts' /api/v1 reads ."""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from helpers import MountFixture

try:
    from fastapi.testclient import TestClient
except ImportError:  # FastAPI comes from Debian packages on the Pi; off-device it is optional
    TestClient = None

LAN = ("192.168.1.20", 50000)
PW = "correct horse battery"


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class StoreTests(unittest.TestCase):
    def setUp(self):
        from acave_api.accounts import Accounts
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.a = Accounts(Path(self.tmp.name), clock=self.clock)

    def tearDown(self):
        self.tmp.cleanup()

    def test_hashing_is_salted_scrypt_and_checked(self):
        from acave_api.accounts import SCRYPT, check_password, hash_password
        h1, h2 = hash_password("abcdefghij"), hash_password("abcdefghij")
        self.assertNotEqual(h1["salt"], h2["salt"])
        self.assertNotEqual(h1["hash"], h2["hash"])
        self.assertEqual((h1["n"], h1["r"], h1["p"]), (SCRYPT["n"], SCRYPT["r"], SCRYPT["p"]))
        self.assertTrue(check_password("abcdefghij", h1))
        self.assertFalse(check_password("abcdefghiJ", h1))
        self.assertFalse(check_password("x", {"salt": "zz"}))   # a damaged record never passes

    def test_off_until_the_first_admin_and_the_file_is_private(self):
        from acave_devices.errors import ConfigError
        self.assertFalse(self.a.enabled)
        with self.assertRaises(ConfigError):
            self.a.create("bob", PW, "viewer")          # the first account is an admin, made as such
        with self.assertRaises(ConfigError):
            self.a.create("alice", "short", first=True)  # 10 characters at least
        with self.assertRaises(ConfigError):
            self.a.create("me", PW, first=True)          # reserved (the /me paths)
        u = self.a.create("Alice", PW, first=True)
        self.assertEqual((u["username"], u["role"]), ("alice", "admin"))
        self.assertTrue(self.a.enabled)
        mode = stat.S_IMODE(os.stat(self.a.file).st_mode)
        self.assertEqual(mode, 0o600)
        text = self.a.file.read_text()
        self.assertNotIn(PW, text)
        with self.assertRaises(ConfigError):
            self.a.create("carol", PW, first=True)       # only while none exists
        self.assertEqual(self.a.verify("ALICE", PW), "alice")
        self.assertIsNone(self.a.verify("alice", PW + "x"))
        self.assertIsNone(self.a.verify("nobody", PW))

    def test_the_last_admin_stays(self):
        from acave_devices.errors import ConfigError
        self.a.create("alice", PW, first=True)
        self.a.create("bob", PW, "operator")
        with self.assertRaises(ConfigError):
            self.a.delete("alice")
        with self.assertRaises(ConfigError):
            self.a.set_role("alice", "viewer")
        self.a.set_role("bob", "admin")
        self.a.set_role("alice", "viewer")
        self.a.delete("alice")
        self.assertEqual([u["username"] for u in self.a.list()], ["bob"])

    def test_tokens_hashed_once_shown_narrowed_expiring_revoked(self):
        from acave_devices.errors import ConfigError
        self.a.create("alice", PW, first=True)
        self.a.create("bob", PW, "operator")
        t = self.a.new_token("bob", "stats", expires_days=1, role="viewer")
        self.assertTrue(t["token"].startswith("acv_"))
        self.assertNotIn(t["token"], self.a.file.read_text())   # only its SHA-256 is kept
        self.assertNotIn("token", self.a.tokens("bob")[0])
        self.assertEqual(self.a.by_token(t["token"]), ("bob", "viewer", "stats"))
        with self.assertRaises(ConfigError):
            self.a.new_token("bob", "wider", role="admin")     # never more than the user's own role
        full = self.a.new_token("bob", "all")
        self.assertEqual(self.a.by_token(full["token"])[1], "operator")
        self.a.set_role("bob", "viewer")                         # the user's role goes down: the token's too
        self.assertEqual(self.a.by_token(full["token"])[1], "viewer")
        self.clock.t += 86400 + 1
        self.assertIsNone(self.a.by_token(t["token"]))           # expired
        self.a.revoke_token("bob", full["id"])
        self.assertIsNone(self.a.by_token(full["token"]))
        self.assertIsNone(self.a.by_token("acv_made-up"))
        with self.assertRaises(KeyError):
            self.a.revoke_token("bob", "nope")

    def test_sessions_expire_end_and_survive_a_restart(self):
        from acave_api.accounts import SESSION_S, Accounts
        self.a.create("alice", PW, first=True)
        sid = self.a.new_session("alice", "192.168.1.5")
        self.assertEqual(self.a.by_session(sid), ("alice", "admin"))
        again = Accounts(Path(self.tmp.name), clock=self.clock)     # an install restarts the service
        self.assertEqual(again.by_session(sid), ("alice", "admin"))
        self.assertNotIn(sid, self.a.file.read_text())
        self.clock.t += SESSION_S + 1
        self.assertIsNone(self.a.by_session(sid))
        sid2 = self.a.new_session("alice")
        self.a.end_session(sid2)
        self.assertIsNone(self.a.by_session(sid2))
        s1, s2 = self.a.new_session("alice"), self.a.new_session("alice")
        self.a.set_password("alice", "another long one", keep_session=s1)   # the others end
        self.assertIsNotNone(self.a.by_session(s1))
        self.assertIsNone(self.a.by_session(s2))

    def test_an_unreadable_file_never_opens_the_rig(self):
        from acave_api.accounts import Accounts
        (Path(self.tmp.name) / "accounts.json").write_text("{not json")
        a = Accounts(Path(self.tmp.name), clock=self.clock)
        self.assertTrue(a.enabled)
        self.assertIsNone(a.verify("alice", PW))
        from acave_devices.errors import ConfigError
        with self.assertRaises(ConfigError):
            a.create("alice", PW, first=True)                         # nor is it written over
        self.assertEqual((Path(self.tmp.name) / "accounts.json").read_text(), "{not json")

    def test_rate_limit_locks_then_backs_off(self):
        from acave_api.accounts import LoginLimiter
        c = Clock()
        lim = LoginLimiter(clock=c)
        for _ in range(4):
            lim.fail("alice", "10.0.0.2")
        self.assertEqual(lim.wait_s("alice", "10.0.0.2"), 0)
        lim.fail("alice", "10.0.0.2")
        self.assertAlmostEqual(lim.wait_s("alice", "10.0.0.2"), 60)
        self.assertEqual(lim.wait_s("alice", "10.0.0.3"), 0)     # another address is not held
        c.t += 61
        for _ in range(5):
            lim.fail("alice", "10.0.0.2")
        self.assertAlmostEqual(lim.wait_s("alice", "10.0.0.2"), 120)   # twice as long the second time
        lim.success("alice", "10.0.0.2")
        self.assertEqual(lim.wait_s("alice", "10.0.0.2"), 0)
        for n in range(20):                                         # many names from one address
            lim.fail(f"u{n}", "10.0.0.9")
        self.assertGreater(lim.wait_s("anyone", "10.0.0.9"), 0)

    def test_role_table(self):
        from acave_api.accounts import allowed
        for role in ("viewer", "operator", "admin"):
            self.assertTrue(allowed(role, "GET", "/api/v1/status"))
            self.assertTrue(allowed(role, "POST", "/api/accounts/me/tokens"))
            self.assertTrue(allowed(role, "POST", "/api/auth/logout"))
        self.assertFalse(allowed("viewer", "POST", "/api/sequence/plan"))
        self.assertFalse(allowed("viewer", "GET", "/api/notify"))
        self.assertFalse(allowed("viewer", "GET", "/api/settings/export"))
        self.assertFalse(allowed("viewer", "GET", "/api/accounts"))
        self.assertTrue(allowed("operator", "POST", "/api/sequence/plan"))
        self.assertTrue(allowed("operator", "POST", "/api/transients/jobs"))
        for m, p in (("GET", "/api/accounts"), ("POST", "/api/accounts"), ("POST", "/api/update/install"),
                     ("POST", "/api/setup/password"), ("POST", "/api/notify/settings"), ("GET", "/api/notify"),
                     ("POST", "/api/roof/remote/settings"), ("POST", "/api/roof/settings"),
                     ("POST", "/api/settings/import"), ("POST", "/api/ai/signin")):
            self.assertFalse(allowed("operator", m, p), (m, p))
            self.assertTrue(allowed("admin", m, p), (m, p))
        self.assertFalse(allowed("nobody", "GET", "/api/status"))

    def test_lan_address(self):
        from acave_api.accounts import lan_address
        for ok in ("192.168.1.2", "192.168.1.5", "127.0.0.1", "::1", "fe80::1", "::ffff:192.168.0.4"):
            self.assertTrue(lan_address(ok), ok)
        for bad in ("8.8.8.8", "100.101.1.2", "testclient", "", "2001:4860::1"):
            self.assertFalse(lan_address(bad), bad)


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class AppAccountTests(unittest.TestCase):
    token = ""

    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"   # the day record is read back below
        self.f.cfg.data_dir.mkdir()
        if self.token:
            self.f.cfg.server.token = self.token
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.client = TestClient(self.app, client=LAN)

    def tearDown(self):
        self.f.close()

    def other(self):
        """A second browser / script: no cookies of its own."""
        return TestClient(self.app, client=LAN)

    def first_admin(self):
        r = self.client.post("/api/accounts/first", json={"username": "alice", "password": PW},
                             headers={"Authorization": f"Bearer {self.token}"} if self.token else {})
        self.assertEqual(r.status_code, 200, r.text)

    def login(self, client, user="alice", pw=PW):
        return client.post("/api/auth/login", json={"username": user, "password": pw})

    def test_accounts_off_is_open_as_today(self):
        self.assertEqual(self.client.get("/api/status").status_code, 200)
        self.assertNotIn(self.client.post("/api/prefs", json={}).status_code, (401, 403))   # reaches the endpoint
        me = self.client.get("/api/auth/me").json()
        self.assertEqual((me["accounts"], me["via"]), (False, "open"))
        with self.client.websocket_connect("/api/events") as ws:
            self.assertIn("mount", ws.receive_json())
        self.assertEqual(self.client.post("/api/auth/login", json={"username": "a", "password": "b"}).status_code, 400)
        # the first account is the first admin, from the observatory's network only
        self.assertEqual(self.client.post("/api/accounts", json={"username": "bob", "password": PW}).status_code, 400)
        far = TestClient(self.app, client=("8.8.8.8", 4000))
        self.assertEqual(far.post("/api/accounts/first", json={"username": "eve", "password": PW}).status_code, 403)
        self.assertEqual(TestClient(self.app).post("/api/accounts/first", json={"username": "eve", "password": PW})
                         .status_code, 403)   # a name, not an address
        self.first_admin()
        self.assertEqual(self.client.post("/api/accounts/first", json={"username": "x2", "password": PW}).status_code, 401)

    def test_login_cookie_logout_and_activity(self):
        self.first_admin()
        c = self.other()
        self.assertEqual(c.get("/api/status").status_code, 401)
        self.assertEqual(c.get("/api/auth/me").status_code, 200)              # open: the page asks it first
        self.assertEqual(c.get("/api/docs").status_code, 200)
        self.assertEqual(self.login(c, pw="wrong password").status_code, 401)
        r = self.login(c)
        self.assertEqual(r.status_code, 200, r.text)
        cookie = r.headers["set-cookie"]
        for part in ("acave_session=", "HttpOnly", "SameSite=strict", "Path=/", "Max-Age=1209600"):
            self.assertIn(part.lower(), cookie.lower())
        self.assertEqual(c.get("/api/status").status_code, 200)
        self.assertEqual(c.get("/api/auth/me").json()["username"], "alice")
        with c.websocket_connect("/api/events") as ws:
            self.assertIn("mount", ws.receive_json())
        sid = c.cookies.get("acave_session")
        c.post("/api/prefs", json={})
        self.assertEqual(c.post("/api/auth/logout").status_code, 200)
        stale = self.other()
        stale.cookies.set("acave_session", sid)
        self.assertEqual(stale.get("/api/status").status_code, 401)           # the session ended on the rig
        text = "".join(p.read_text() for p in Path(self.f.cfg.data_dir).rglob("*.jsonl"))
        self.assertIn("alice signed in", text)
        self.assertIn("sign-in refused for alice", text)
        self.assertNotIn(PW, text)
        self.assertNotIn("wrong password", text.replace("wrong username or password", ""))

    def test_login_rate_limited(self):
        self.first_admin()
        c = self.other()
        for _ in range(5):
            self.assertEqual(self.login(c, pw="not the password").status_code, 401)
        r = self.login(c)                                   # even the right password waits
        self.assertEqual(r.status_code, 429)
        self.assertIn("retry-after", {k.lower() for k in r.headers})

    def test_tokens_and_roles(self):
        self.first_admin()
        self.login(self.client)
        for name, role in (("vic", "viewer"), ("otto", "operator")):
            r = self.client.post("/api/accounts", json={"username": name, "password": PW, "role": role})
            self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual([u["username"] for u in self.client.get("/api/accounts").json()], ["alice", "otto", "vic"])

        def token_for(user, **body):
            c = self.other()
            self.login(c, user)
            t = c.post("/api/accounts/me/tokens", json={"name": "script", **body})
            self.assertEqual(t.status_code, 200, t.text)
            return {"Authorization": "Bearer " + t.json()["token"]}, t.json()["id"], c

        viewer, _, vc = token_for("vic")
        script = self.other()
        self.assertEqual(script.get("/api/v1/status", headers=viewer).status_code, 200)
        self.assertEqual(script.get("/api/status", headers=viewer).status_code, 200)
        self.assertEqual(script.post("/api/sequence/plan", json={}, headers=viewer).status_code, 403)
        self.assertEqual(script.get("/api/notify", headers=viewer).status_code, 403)
        self.assertEqual(script.get(f"/api/status?token={viewer['Authorization'][7:]}").status_code, 401)  # header only
        self.assertEqual(vc.post("/api/prefs", json={}).status_code, 403)          # the viewer's page too

        oper, oid, oc = token_for("otto")
        self.assertNotEqual(script.post("/api/transients/jobs/nope/cancel", headers=oper).status_code, 403)
        for m, p in (("get", "/api/accounts"), ("post", "/api/accounts"), ("post", "/api/update/install"),
                     ("post", "/api/setup/password"), ("post", "/api/notify/settings"), ("post", "/api/roof/remote/settings")):
            r = getattr(script, m)(p, headers=oper, **({"json": {}} if m == "post" else {}))
            self.assertEqual(r.status_code, 403, p)
        narrowed, _, _ = token_for("otto", role="viewer")
        self.assertEqual(script.post("/api/transients/jobs/nope/cancel", headers=narrowed).status_code, 403)
        self.assertEqual(oc.post("/api/accounts/me/tokens", json={"name": "x", "role": "admin"}).status_code, 400)
        # revoked: stops at once
        self.assertEqual(oc.delete(f"/api/accounts/me/tokens/{oid}").status_code, 200)
        self.assertEqual(script.get("/api/v1/status", headers=oper).status_code, 401)
        # expired
        exp, _, _ = token_for("vic", expires_days=1)
        acc = self.app.state.accounts
        real = acc.clock
        acc.clock = lambda: real() + 2 * 86400
        try:
            self.assertEqual(script.get("/api/v1/status", headers=exp).status_code, 401)
        finally:
            acc.clock = real
        # the user removed: their tokens end
        self.assertEqual(self.client.delete("/api/accounts/vic").status_code, 200)
        self.assertEqual(script.get("/api/v1/status", headers=viewer).status_code, 401)
        self.assertEqual(self.client.delete("/api/accounts/nobody").status_code, 404)
        # an admin's change is recorded under their name
        text = "".join(p.read_text() for p in Path(self.f.cfg.data_dir).rglob("*.jsonl"))
        self.assertIn('"who": "alice"', text)
        self.assertIn("account vic removed", text)
        self.assertIn("refused (viewer)", text)

    def test_my_password(self):
        self.first_admin()
        c = self.other()
        self.login(c)
        other = self.other()
        self.login(other)
        self.assertEqual(c.post("/api/accounts/me/password", json={"old": "nope nope nope", "new": "x" * 12}).status_code, 403)
        self.assertEqual(c.post("/api/accounts/me/password", json={"old": PW, "new": "short"}).status_code, 400)
        self.assertEqual(c.post("/api/accounts/me/password", json={"old": PW, "new": "a new long password"}).status_code, 200)
        self.assertEqual(c.get("/api/status").status_code, 200)        # this sign-in stays
        self.assertEqual(other.get("/api/status").status_code, 401)    # the others end
        self.assertEqual(self.login(self.other(), pw="a new long password").status_code, 200)

    def test_legacy_credentials_unchanged_with_accounts_on(self):
        """The assistant's key, a processing computer's key: the same as before accounts."""
        self.first_admin()
        self.login(self.client)
        ak = {"Authorization": f"Bearer {self.app.state.assistant_key}"}
        bare = self.other()
        self.assertEqual(bare.get("/api/status", headers=ak).status_code, 200)
        self.assertEqual(bare.get("/api/v1/status", headers=ak).status_code, 200)   # the advisor reads v1 too
        self.assertEqual(bare.post("/api/roof/open", json={}, headers=ak).status_code, 403)
        self.assertEqual(bare.get("/api/accounts", headers=ak).status_code, 403)
        tk = {"Authorization": f"Bearer {self.app.state.assistant_tool_token}"}
        self.assertEqual(bare.get("/api/status", headers=tk).status_code, 403)
        code = self.client.post("/api/processing/computers/pairing", json={}).json()["code"]
        p = bare.post("/api/processing/pair", json={"code": code, "name": "Studio PC"})
        self.assertEqual(p.status_code, 200, p.text)
        key = {"Authorization": "Bearer " + p.json()["key"]}
        self.assertEqual(bare.post("/api/processing/heartbeat", json={"state": "idle"}, headers=key).status_code, 200)
        self.assertEqual(bare.get("/api/status", headers=key).status_code, 403)

    def test_openapi_shows_auth_and_v1_models(self):
        s = self.client.get("/api/openapi.json").json()
        self.assertEqual(set(s["components"]["securitySchemes"]), {"bearerAuth", "cookieAuth"})
        self.assertEqual(s["components"]["securitySchemes"]["cookieAuth"]["name"], "acave_session")
        for m in ("StatusV1", "PlanV1", "NightsV1", "FramesV1", "WeatherV1", "TransientsV1"):
            self.assertIn(m, s["components"]["schemas"])
        self.assertIn("busy_why", s["components"]["schemas"]["StatusV1"]["properties"])
        self.assertIn("v1", [t["name"] for t in s["tags"]])
        self.assertEqual(s["paths"]["/api/v1/status"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
                         ["$ref"], "#/components/schemas/StatusV1")


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class SharedPasswordTests(AppAccountTests):
    """The same with the old shared password set: it keeps working (as an admin), before and after accounts."""
    token = "s3cret"

    def test_accounts_off_is_open_as_today(self):
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        self.assertEqual(self.client.get("/api/status?token=s3cret").status_code, 200)
        self.assertEqual(self.client.get("/api/status", headers={"Authorization": "Bearer s3cret"}).status_code, 200)
        self.assertEqual(self.client.post("/api/accounts/first", json={"username": "eve", "password": PW}).status_code, 401)
        self.first_admin()
        bare = self.other()
        self.assertEqual(bare.get("/api/status", headers={"Authorization": "Bearer s3cret"}).status_code, 200)
        self.assertEqual(bare.get("/api/accounts", headers={"Authorization": "Bearer s3cret"}).status_code, 200)
        self.assertEqual(bare.get("/api/status", headers={"Authorization": "Bearer nope"}).status_code, 401)
        self.assertEqual(bare.get("/api/accounts/me/tokens", headers={"Authorization": "Bearer s3cret"}).status_code, 400)


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class V1Tests(unittest.TestCase):
    """The scripts' reads validate against their own models, on the fake rig (cameras, focuser, wheel)."""

    def setUp(self):
        from acave_api.app import create_app
        from fake_rig import FakeRigServer
        self.f = MountFixture(server_cls=FakeRigServer)
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.f.cfg.data_dir.mkdir()
        nights = self.f.cfg.data_dir / "Reports" / "Nights"
        nights.mkdir(parents=True)
        for date, taken in (("2026-12-06", 20), ("2026-12-07", 30)):
            (nights / f"Night-{date}.json").write_text(json.dumps({
                "date": date, "plan": "pier1", "state": "done", "frames_taken": taken + 5, "frames_planned": 40,
                "hours": 6.5, "targets": [{"name": "M 31", "taken": taken, "planned": 30},
                                          {"name": "M 33", "taken": 5, "planned": 10}]}))
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))
        self.client.post("/api/weather/settings", json={"enabled": False})   # no internet in a test

    def tearDown(self):
        self.f.close()

    def test_every_v1_read_matches_its_model(self):
        from acave_api import apiv1
        r = self.client.post("/api/sequence/plan", json={"name": "Test", "targets": [
            {"name": "M 31", "ra_hours": 0.712, "dec_deg": 41.27, "rows": [{"count": 3, "exposure_s": 1, "done": 3},
                                                                          {"count": 2, "exposure_s": 1}]},
            {"name": "M 33", "ra_hours": 1.56, "dec_deg": 30.66, "rows": [{"count": 4, "exposure_s": 2}]}]})
        self.assertEqual(r.status_code, 200, r.text)
        for path, model in (("/api/v1/status", apiv1.StatusV1), ("/api/v1/plan", apiv1.PlanV1),
                            ("/api/v1/nights", apiv1.NightsV1), ("/api/v1/frames", apiv1.FramesV1),
                            ("/api/v1/weather", apiv1.WeatherV1), ("/api/v1/transients", apiv1.TransientsV1)):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, (path, r.text))
            model.model_validate(r.json())
        st = self.client.get("/api/v1/status").json()
        self.assertTrue(st["mount"]["connected"])
        self.assertTrue(st["camera"]["connected"])
        if st["camera"]["temperature_c"] is not None:
            self.assertAlmostEqual(st["camera"]["temperature_f"], st["camera"]["temperature_c"] * 9 / 5 + 32, places=1)
        self.assertEqual(st["plan"]["name"], "Test")
        p = self.client.get("/api/v1/plan").json()
        self.assertEqual((p["frames_total"], p["frames_done"], p["rows_total"], p["rows_done"]), (9, 3, 3, 1))
        self.assertEqual([t["frames_done"] for t in p["targets"]], [3, 0])
        n = self.client.get("/api/v1/nights?limit=1").json()["nights"]
        self.assertEqual(len(n), 1)
        fr = self.client.get("/api/v1/frames").json()
        self.assertEqual(fr["nights_read"], 2)
        m31 = fr["targets"][0]
        self.assertEqual((m31["target"], m31["frames_taken"], m31["nights"], m31["first"], m31["last"]),
                         ("M 31", 50, 2, "2026-12-06", "2026-12-07"))
        self.assertEqual(self.client.get("/api/sequence/history").json()["runs"][0]["targets"][0]["name"], "M 31")
        tr = self.client.get("/api/v1/transients").json()
        self.assertTrue(all("due_in_days" in t for t in tr["survey"]))
        self.assertEqual(self.client.get("/api/v1/nights?limit=0").status_code, 422)

    def test_the_advisor_may_read_v1(self):
        from acave_api.assistant import actions
        self.assertTrue(actions.allowed("GET", "/api/v1/status"))
        self.assertFalse(actions.allowed("GET", "/api/accounts"))
        self.assertFalse(actions.allowed("POST", "/api/auth/login"))


if __name__ == "__main__":
    unittest.main()
