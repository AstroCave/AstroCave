"""Sign for release: the companion runs a signing engine (advent-sign) as a separate
program and reads its --json result. These tests never run the engine: a stand-in answers as it would, so no real
catalog, key or picture is touched. Files are empty stand-ins in a temporary folder."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "processing"))

from acave_processing import config, signing  # noqa: E402
from acave_processing.sign_page import SignApp, make_handler  # noqa: E402

PREVIEW_CHECKS = [
    {"check": "input is not already watermarked", "passed": True, "detail": "best 50.10% (v2)"},
    {"check": "input has no ASO identifier", "passed": True, "detail": ""},
    {"check": "sky position and observation date present", "passed": True, "detail": "RA 100.2 Dec +9.9"},
    {"check": "no output file already exists", "passed": True, "detail": ""},
    {"check": "stage A: star marks", "passed": True, "detail": "10 stars in upper_right"},
    {"check": "stage C: watermark verifies on written file", "passed": True, "detail": "100.00%"},
]


def result(**kw) -> str:
    base = {"ok": True, "dry_run": False, "serial": "ASO-2026-0010", "full_serial": "ASO-2026-0010-SD20261120-GL2029+021",
            "serial_reused": False, "outputs": {}, "checks": PREVIEW_CHECKS, "error": None, "code": 0}
    base.update(kw)
    return json.dumps(base)


class FakeEngine:
    """Answers like advent-sign: one queued (exit code, stdout, stderr) per call; records every command."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, cmd, **kw):
        self.calls.append((list(cmd), kw))
        a = self.answers.pop(0)
        if isinstance(a, BaseException):
            raise a
        code, out, err = a
        return subprocess.CompletedProcess(cmd, code, out, err)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "engine").mkdir()
        self.engine = self.tmp / "engine" / "advent-sign"
        self.engine.write_text(f"#!{sys.executable} -I\n")
        self.catalog = self.tmp / "catalog.json"
        self.catalog.write_text('{"2026": 9}')
        self.image = self.tmp / "NGC2264.tif"
        self.image.write_bytes(b"stand-in")
        self.xisf = self.tmp / "NGC2264.xisf"
        self.xisf.write_bytes(b"stand-in")
        self.s = signing.SignSettings(engine=str(self.engine), catalog=str(self.catalog))
        self.req = signing.SignRequest(str(self.image), "Cone Nebula", str(self.xisf))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


class SettingsTests(Base):
    def test_no_catalog_means_no_run(self):
        eng = FakeEngine()
        s = signing.SignSettings(engine=str(self.engine))
        out = signing.Signer(s, eng).preview(self.req)
        self.assertFalse(out.ok)
        self.assertIn("No catalog file is chosen", out.message)
        self.assertEqual(eng.calls, [])

    def test_catalog_must_exist(self):
        s = signing.SignSettings(engine=str(self.engine), catalog=str(self.tmp / "nope.json"))
        self.assertTrue(any("does not exist" in p for p in s.problems()))

    def test_update_signing_key_is_refused(self):
        cfg = config.Config(self.tmp / "cfg.json")
        with self.assertRaises(signing.SignSetupError):
            signing.save_settings(cfg, key=str(self.tmp / "release-signing" / "key"))
        self.assertFalse(cfg.get("sign_key"))
        s = signing.SignSettings(engine=str(self.engine), catalog=str(self.catalog),
                                 key=str(self.tmp / "release-signing" / "id_ed25519"))
        self.assertTrue(any("signs AstroCave updates" in p for p in s.problems()))

    def test_settings_saved_and_read(self):
        cfg = config.Config(self.tmp / "cfg.json")
        key = self.tmp / "artwork_ed25519"; key.write_text("k"); Path(str(key) + ".pub").write_text("ssh-ed25519 AAA x")
        signing.save_settings(cfg, engine=str(self.engine), catalog=str(self.catalog), key=str(key))
        s = signing.SignSettings.from_config(config.Config(self.tmp / "cfg.json"))
        self.assertEqual((s.engine, s.catalog, s.key, s.pubkey), (str(self.engine), str(self.catalog), str(key), str(key) + ".pub"))
        self.assertEqual(s.problems(), [])
        self.assertEqual(oct((self.tmp / "cfg.json").stat().st_mode & 0o777), "0o600")
        signing.save_settings(cfg, key="")
        self.assertEqual(signing.SignSettings.from_config(cfg).key, "")

    def test_engine_python_from_its_first_line(self):
        self.assertEqual(signing.engine_python(str(self.engine)), sys.executable)
        self.assertEqual(self.s.interpreter(), sys.executable)

    def test_engine_gets_no_rig_secrets(self):
        env = signing.engine_env({"PATH": "/usr/bin", "ACAVE_TOKEN": "x", "HOME": "/h"})
        self.assertNotIn("ACAVE_TOKEN", env)
        self.assertIn("/opt/homebrew/bin", env["PATH"].split(os.pathsep))


class CommandTests(Base):
    def test_dry_run_command(self):
        req = signing.SignRequest(str(self.image), "Cone Nebula", str(self.xisf), "100.24", "+9.9", "2026-11-20T03:12:00")
        s = signing.SignSettings(engine=str(self.engine), catalog=str(self.catalog), key="/k/artwork", out_dir="/o")
        cmd = signing.sign_command(s, req, dry_run=True)
        self.assertEqual(cmd[:6], [sys.executable, "-I", str(self.engine), "sign", str(self.image), "Cone Nebula"])
        for pair in (["--catalog", str(self.catalog)], ["--xisf", str(self.xisf)], ["--ra", "100.24"], ["--dec", "+9.9"],
                     ["--date-obs", "2026-11-20T03:12:00"], ["--out-dir", "/o"], ["--sign-key", "/k/artwork"]):
            i = cmd.index(pair[0]); self.assertEqual(cmd[i:i + 2], pair)
        self.assertEqual(cmd[-2:], ["--dry-run", "--json"])
        self.assertNotIn("--dry-run", signing.sign_command(s, req, dry_run=False))

    def test_corners_reach_the_engine_and_are_checked(self):
        req = signing.SignRequest.from_dict({"image": str(self.image), "title": "T", "title_pos": "upper_right",
                                             "artist_pos": "upper_right"})
        cmd = signing.sign_command(self.s, req, dry_run=True)
        for pair in (["--title-position", "upper_right"], ["--artist-position", "upper_right"]):
            i = cmd.index(pair[0]); self.assertEqual(cmd[i:i + 2], pair)
        d = signing.SignRequest.from_dict({"image": str(self.image), "title": "T"})
        self.assertEqual((d.title_pos, d.artist_pos), ("lower_left", "lower_right"))   # the engine's defaults
        bad = signing.SignRequest.from_dict({"image": str(self.image), "title": "T", "title_pos": "middle"})
        self.assertTrue(any("corner" in p for p in signing.request_problems(bad)))

    def test_optional_parts_left_out(self):
        cmd = signing.sign_command(self.s, signing.SignRequest(str(self.image), "T"), dry_run=True)
        for flag in ("--xisf", "--ra", "--dec", "--date-obs", "--out-dir", "--sign-key"):
            self.assertNotIn(flag, cmd)

    def test_request_checked_before_the_engine(self):
        eng = FakeEngine()
        signer = signing.Signer(self.s, eng)
        for req, words in ((signing.SignRequest("", "T"), "Choose the finished TIFF"),
                           (signing.SignRequest(str(self.xisf), "T"), "never the XISF master"),
                           (signing.SignRequest(str(self.image), ""), "title"),
                           (signing.SignRequest(str(self.image), "T", ra="10"), "both RA and Dec")):
            out = signer.preview(req)
            self.assertFalse(out.ok); self.assertIn(words, out.message)
        self.assertEqual(eng.calls, [])


class FlowTests(Base):
    def test_dry_run_then_sign(self):
        outs = {"tif": "/r/NGC2264_signed.tif", "provenance": "/r/NGC2264_signed_provenance.json"}
        eng = FakeEngine((0, result(dry_run=True), "[DRY-RUN] would allocate"), (0, result(outputs=outs), "[DONE]"))
        signer = signing.Signer(self.s, eng)
        pre = signer.preview(self.req)
        self.assertTrue(pre.ok, pre.message)
        self.assertIn("--dry-run", eng.calls[0][0])
        self.assertIn("ASO-2026-0010-SD20261120-GL2029+021", pre.message)
        self.assertIn("Nothing has been written", pre.message)
        self.assertEqual(len(pre.checks), len(PREVIEW_CHECKS))
        self.assertTrue(pre.preview_id)
        self.assertRegex(pre.when, r"(EST|EDT)$")
        out = signer.sign(self.req, pre.preview_id)
        self.assertTrue(out.ok, out.message)
        self.assertNotIn("--dry-run", eng.calls[1][0])
        self.assertEqual(out.full_serial, "ASO-2026-0010-SD20261120-GL2029+021")
        self.assertEqual(out.outputs, outs)
        self.assertNotIn("Note:", out.message)
        # one dry run, one signing
        again = signer.sign(self.req, pre.preview_id)
        self.assertFalse(again.ok); self.assertIn("dry run first", again.message)
        self.assertEqual(len(eng.calls), 2)

    def test_no_sign_without_a_dry_run(self):
        eng = FakeEngine()
        out = signing.Signer(self.s, eng).sign(self.req, "made-up")
        self.assertFalse(out.ok); self.assertIn("dry run first", out.message)
        self.assertEqual(eng.calls, [])

    def test_failed_dry_run_offers_no_signing(self):
        eng = FakeEngine((5, result(ok=False, code=5, error="staged artwork failed verification; no serial allocated",
                                    serial=None, full_serial=None), ""))
        pre = signing.Signer(self.s, eng).preview(self.req)
        self.assertFalse(pre.ok); self.assertEqual(pre.preview_id, "")

    def _changed_refused(self, change):
        eng = FakeEngine((0, result(dry_run=True), ""))
        signer = signing.Signer(self.s, eng)
        pre = signer.preview(self.req)
        r = change()
        req = r if isinstance(r, signing.SignRequest) else self.req
        out = signer.sign(req, pre.preview_id)
        self.assertFalse(out.ok); self.assertIn("changed since the dry run", out.message)
        self.assertEqual(len(eng.calls), 1)

    def test_changed_picture_refused(self):
        def change():
            self.image.write_bytes(b"re-exported"); os.utime(self.image, (time.time() + 5, time.time() + 5))
        self._changed_refused(change)

    def test_changed_title_refused(self):
        self._changed_refused(lambda: signing.SignRequest(str(self.image), "Another title", str(self.xisf)))

    def test_catalog_moved_on_refused(self):
        self._changed_refused(lambda: self.catalog.write_text('{"2026": 10}'))

    def test_registry_change_refused(self):
        self._changed_refused(lambda: (self.tmp / "catalog.registry.json").write_text("{}"))

    def test_serial_differs_from_preview_is_said(self):
        eng = FakeEngine((0, result(dry_run=True), ""),
                         (0, result(serial="ASO-2026-0011", full_serial="ASO-2026-0011-SD20261120-GL2029+021"), ""))
        signer = signing.Signer(self.s, eng)
        out = signer.sign(self.req, signer.preview(self.req).preview_id)
        self.assertTrue(out.ok); self.assertIn("the dry run said ASO-2026-0010", out.message)

    def test_old_dry_run_expires(self):
        eng = FakeEngine((0, result(dry_run=True), ""))
        signer = signing.Signer(self.s, eng)
        pre = signer.preview(self.req)
        t, fp, ser = signer._previews[pre.preview_id]
        signer._previews[pre.preview_id] = (t - signing.PREVIEW_TTL_S - 1, fp, ser)
        self.assertIn("more than an hour old", signer.sign(self.req, pre.preview_id).message)


class MeaningTests(Base):
    def run_one(self, code, out="", err="", dry=True):
        return signing.Signer(self.s, FakeEngine((code, out, err))).preview(self.req) if dry else \
            signing.parse_result(code, out, err, dry_run=False)

    def test_missing_metadata_says_which(self):
        err = ("missing RA/Dec, DATE-OBS (XISF /x/NGC2264.xisf); supply --ra/--dec/--date-obs. "
               "Placeholders are never written.")
        out = self.run_one(3, result(ok=False, code=3, error=err, serial=None, full_serial=None,
                                     checks=[{"check": "sky position and observation date present", "passed": False,
                                              "detail": err}]))
        self.assertEqual(out.code, 3)
        self.assertEqual(out.missing, ["RA/Dec", "DATE-OBS"])
        self.assertIn("the sky position (RA and Dec) and the observation date (DATE-OBS)", out.message)
        self.assertIn("The XISF master does not say it", out.message)
        self.assertIn("by hand", out.message)

    def test_missing_date_only_without_xisf(self):
        err = "missing DATE-OBS (no matching XISF (use --xisf)); supply --ra/--dec/--date-obs. Placeholders are never written."
        out = self.run_one(3, result(ok=False, code=3, error=err))
        self.assertEqual(out.missing, ["DATE-OBS"])
        self.assertIn("Missing the observation date (DATE-OBS)", out.message)
        self.assertIn("No XISF master was found", out.message)

    def test_each_code_in_plain_words(self):
        for code, err, words in ((4, "input already catalogued as ASO-2026-0009-X", "Already signed"),
                                 (5, "watermark lost on final file", "verification check failed"),
                                 (6, "exiftool exited 1", "ExifTool"),
                                 (7, "CatalogError: catalog is locked by another signing run", "catalog could not be read"),
                                 (1, "RuntimeError: font not found", "failed (code 1)")):
            out = self.run_one(code, result(ok=False, code=code, error=err))
            self.assertFalse(out.ok)
            self.assertIn(words, out.message, code)
            self.assertIn(err, out.message)

    def test_verify_failure_after_serial_keeps_it_reserved(self):
        out = self.run_one(5, result(ok=False, code=5, error="watermark lost on final file",
                                     checks=PREVIEW_CHECKS + [{"check": "watermark verifies on final file", "passed": False,
                                                               "detail": "61.00%"}]), dry=False)
        self.assertIn("watermark verifies on final file (61.00%)", out.message)
        self.assertIn("stays reserved", out.message)

    def test_usage_error_from_stderr(self):
        out = self.run_one(2, "", "usage: advent-sign sign ...\nadvent-sign sign: error: the following arguments are required: --catalog")
        self.assertEqual(out.code, 2)
        self.assertIn("the following arguments are required", out.message)

    def test_exit_zero_without_result_is_not_signed(self):
        for stdout in ("", "not json", "[1, 2]", json.dumps({"ok": False, "code": 0})):
            out = self.run_one(0, stdout, dry=False)
            self.assertFalse(out.ok, stdout)
        self.assertFalse(self.run_one(0, result(full_serial=None), dry=False).ok)

    def test_engine_missing_or_stuck(self):
        out = signing.Signer(self.s, FakeEngine(FileNotFoundError("no such file"))).preview(self.req)
        self.assertEqual(out.code, signing.NOT_STARTED); self.assertIn("could not be started", out.message)
        out = signing.Signer(self.s, FakeEngine(subprocess.TimeoutExpired("x", 1))).preview(self.req)
        self.assertEqual(out.code, signing.TIMED_OUT); self.assertIn("took too long", out.message)


class CheckTests(Base):
    def test_release_check(self):
        signed = self.tmp / "NGC2264_signed.tif"; signed.write_bytes(b"x")
        s = signing.SignSettings(engine=str(self.engine), pubkey="/k/artwork.pub")
        err = ("[PASS] file SHA-256 matches record: abc\n[PASS] watermark: 100.00%\n"
               "[FAIL] XMP Identifier is the full serial: ASO-2026-0009\n[RESULT] release FAILED checks\n")
        eng = FakeEngine((5, "", err))
        out = signing.Signer(s, eng).check(str(signed))
        self.assertEqual(eng.calls[0][0][2:], [str(self.engine), "check", str(signed), "--pubkey", "/k/artwork.pub"])
        self.assertFalse(out.ok)
        self.assertEqual([c["passed"] for c in out.checks], [True, True, False])
        self.assertEqual(out.checks[1], {"check": "watermark", "passed": True, "detail": "100.00%"})
        self.assertIn("XMP Identifier is the full serial", out.message)
        ok = signing.Signer(s, FakeEngine((0, "", "[PASS] watermark: 100.00%\n"))).check(str(signed))
        self.assertTrue(ok.ok); self.assertIn("checks out", ok.message)
        no_record = signing.Signer(s, FakeEngine((1, "", "[ERROR] FileNotFoundError: [Errno 2] No such file: x_provenance.json"))
                                   ).check(str(signed))
        self.assertIn("provenance record", no_record.message)


class PageTests(Base):
    def setUp(self):
        super().setUp()
        from http.server import ThreadingHTTPServer
        self.eng = FakeEngine((0, result(dry_run=True), ""), (0, result(outputs={"tif": "/r/a_signed.tif"}), ""))
        self.app = SignApp(signing.Signer(self.s, self.eng), self.s, token="tok123", chooser=lambda kind: f"/picked.{kind}")
        port = [0]
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.app, port))
        port[0] = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{port[0]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown(); self.srv.server_close()
        super().tearDown()

    def post(self, path, body, token="tok123"):
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "X-Sign-Token": token})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            e.close()
            return e.code, None

    def test_page_needs_its_code(self):
        with urllib.request.urlopen(self.base + "/?t=tok123", timeout=10) as r:
            body = r.read().decode()
            self.assertIn("Sign for release", body); self.assertIn('"tok123"', body)
            self.assertEqual(r.headers["X-Frame-Options"], "DENY")
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(self.base + "/?t=wrong", timeout=10)
        e.exception.close()
        self.assertEqual(self.post("/api/preview", {}, token="wrong")[0], 403)
        self.assertEqual(self.eng.calls, [])

    def test_other_host_name_refused(self):
        req = urllib.request.Request(self.base + "/api/settings", b"{}", method="POST",
                                     headers={"X-Sign-Token": "tok123", "Host": "evil.example:80"})
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(e.exception.code, 403)
        e.exception.close()

    def test_dry_run_then_sign_through_the_page(self):
        code, st = self.post("/api/settings", {})
        self.assertEqual((code, st["problems"], st["catalog"]), (200, [], str(self.catalog)))
        self.assertEqual(self.post("/api/choose", {"kind": "tiff"})[1]["path"], "/picked.tiff")
        form = {"image": str(self.image), "title": "Cone Nebula", "xisf": str(self.xisf)}
        self.assertIn("dry run first", self.post("/api/sign", {**form, "preview_id": "x"})[1]["message"])
        _, pre = self.post("/api/preview", form)
        self.assertTrue(pre["ok"]); self.assertTrue(pre["preview_id"])
        _, out = self.post("/api/sign", {**form, "preview_id": pre["preview_id"]})
        self.assertTrue(out["ok"]); self.assertEqual(out["outputs"]["tif"], "/r/a_signed.tif")
        self.assertEqual(len(self.eng.calls), 2)

    def test_one_run_at_a_time(self):
        self.app.busy.acquire()
        try:
            code, out = self.app.handle("/api/preview", {})
            self.assertEqual(code, 409)
        finally:
            self.app.busy.release()


class PlaceAndRigCopyTests(Base):
    """Titles never name a place; the signed copy (signature line, star marks) goes back to the rig."""

    def test_a_title_naming_a_place_is_refused_whole_words_only(self):
        words = self.tmp / "place_words.txt"
        words.write_text("# private\nSomewheresville\nOld Town\n")
        self.assertEqual(signing.place_words_in("M 31 — Above Somewheresville", words), ["Somewheresville"])
        self.assertEqual(signing.place_words_in("M 31 over OLD TOWN", words), ["Old Town"])
        self.assertEqual(signing.place_words_in("M 31 Oldtownish", words), [])
        self.assertEqual(signing.place_words_in("anything", self.tmp / "missing.txt"), [])
        orig = signing.PLACE_WORDS
        signing.PLACE_WORDS = words
        try:
            req = signing.SignRequest(str(self.image), "Cone Nebula above Somewheresville", str(self.xisf))
            self.assertTrue(any("names a place" in p for p in signing.request_problems(req)))
        finally:
            signing.PLACE_WORDS = orig

    def test_the_signed_copy_and_its_provenance_go_to_the_rig(self):
        from acave_processing import signstage
        root = self.tmp / "stage"
        (root / "abc123" / "RELEASE_ASO").mkdir(parents=True)
        local = root / "abc123" / "M_31_v8.tif"
        local.write_bytes(b"pic")
        (root / "abc123" / "request.json").write_text(json.dumps(
            {"id": "abc123", "path": "Objects/M 31/M_31_v8.tif", "image": str(local), "state": "signed",
             "serial": "ASO-2026-0015-X", "rig_url": "http://rig", "config_home": str(self.tmp)}))
        tif = root / "abc123" / "RELEASE_ASO" / "M_31_v8_signed.tif"
        tif.write_bytes(b"signed")
        (root / "abc123" / "RELEASE_ASO" / "M_31_v8_signed_provenance.json").write_text("{}")
        sent = []

        class Rig:
            def put_sign_file(self, rid, name, data):
                sent.append((rid, name, data))
                return {"file": "Objects/M 31/RELEASE_ASO/" + name}

            def api(self, path, body=None, **kw):
                sent.append((path, body))
                return {"signed": body["signed"], "publish": []}

        self.assertEqual([e["id"] for e in signstage.signed_entries(root=root)], ["abc123"])
        signstage.send_signed("abc123", tif, root=root, rig_factory=lambda e: Rig())
        self.assertEqual(sent[0], ("abc123", "M_31_v8_signed.provenance.json", b"{}"))
        self.assertEqual(sent[1], ("abc123", "M_31_v8_signed.tif", b"signed"))
        self.assertEqual(sent[2], ("/api/sign/requests/abc123/attach", {"signed": "Objects/M 31/RELEASE_ASO/M_31_v8_signed.tif"}))
        with self.assertRaises(ValueError):   # never the unsigned picture
            signstage.send_signed("abc123", local, root=root, rig_factory=lambda e: Rig())


class ResignTests(Base):
    def test_a_resign_is_flagged_and_marked_signed_after(self):
        from acave_processing import signstage
        root = self.tmp / "stage"; (root / "p1").mkdir(parents=True)
        (root / "p1" / "request.json").write_text(json.dumps({"id": "p1", "state": "staged", "resign": True,
                                                              "serial": "ASO-2026-0022-OLD"}))
        self.assertTrue(signstage.is_resign("p1", root))
        self.assertEqual([e["id"] for e in signstage.pending(root)], ["p1"])
        signstage.mark_resigned("p1", "ASO-2026-0022-NEW", root)
        e = json.loads((root / "p1" / "request.json").read_text())
        self.assertEqual((e["state"], e["serial"], e["resign"]), ("signed", "ASO-2026-0022-NEW", False))
        self.assertFalse(signstage.is_resign("missing", root))


class ProgressTests(unittest.TestCase):
    """A progress bar for signing: the engine's own lines move the bar as they come."""

    def test_engine_lines_become_steps(self):
        self.assertEqual(signing.progress_of("[INFO] input x.tif: 8426x4738, uint16, ICC yes")[0], 8)
        self.assertEqual(signing.progress_of("[PASS] stage A: star marks: 10 stars in upper_right"),
                         (45, "Signature and marks drawn"))
        self.assertTrue(signing.progress_of("[FAIL] input file unchanged")[1].startswith("Failed"))
        self.assertIsNone(signing.progress_of("[INFO] something else"))
        pcts = [p for _, p, _ in signing.PROGRESS_STEPS if p < 100]
        self.assertEqual(pcts, sorted(pcts))          # the bar only goes forward

    def test_lines_arrive_while_the_engine_runs(self):
        seen, when = [], []
        code = ("import sys,time\n"
                "for l in ['[INFO] input a.tif: 1x1', '[PASS] stage A: star marks']:\n"
                "    print(l, file=sys.stderr, flush=True); time.sleep(0.4)\n"
                "print('{\"ok\": true}')\n")
        t0 = time.time()
        rc, out, err = signing.run_engine([sys.executable, "-c", code], on_line=lambda l: (seen.append(l), when.append(time.time() - t0)))
        self.assertEqual((rc, out.strip()), (0, '{"ok": true}'))
        self.assertEqual(seen, ["[INFO] input a.tif: 1x1", "[PASS] stage A: star marks"])
        self.assertLess(when[0], 0.35)                 # the first line came before the engine finished
        self.assertIn("star marks", err)

    def test_a_run_too_long_is_stopped(self):
        rc, _, err = signing.run_engine([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.5,
                                        on_line=lambda l: None)
        self.assertEqual(rc, signing.TIMED_OUT)


if __name__ == "__main__":
    unittest.main()
