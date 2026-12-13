"""Touch-up in the Gallery: simple touch-up tools on a recipe, a NEW 16-bit picture beside
the original (never changed), its recipe beside it, the AI tools to a processing computer."""
import json
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np

from acave_api import gallery, touchup
from acave_api.processing import ProcessingQueue
from acave_devices.errors import ConfigError

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None


def tif(path: Path, a: np.ndarray, rows: int = 37) -> Path:
    w = touchup.TiffWriter(path, a.shape[1], a.shape[0], rows=rows)
    w.write(a)
    w.close()
    return path


def recipe(**kw) -> dict:
    r = touchup.default_recipe()
    r.update(kw)
    return r


class RecipeTests(unittest.TestCase):
    def test_values_are_checked(self):
        for bad in ({"angle": 60}, {"brightness": 101}, {"crop": [0.5, 0, 0.6, 1]}, {"crop": [0, 0, 1]},
                    {"ratio": "5:4"}, {"rot90": 4}, {"denoise": -1},
                    {"curves": {"rgb": [[0, 0], [0.001, 0.5], [1, 1]]}}, {"curves": {"r": [[0, 0]]}}):
            with self.assertRaises(ValueError, msg=bad):
                touchup.clean_recipe(recipe(**bad))
        with self.assertRaises(ValueError):
            touchup.clean_recipe(None)
        r = touchup.clean_recipe({"brightness": 12.4, "unknown": 1})
        self.assertEqual(r["brightness"], 12)
        self.assertNotIn("unknown", r)

    def test_what_runs_where_and_the_description(self):
        self.assertTrue(touchup.is_identity(touchup.clean_recipe({})))
        self.assertFalse(touchup.needs_ai(touchup.clean_recipe({"brightness": 10, "angle": 3})))
        for k, v in (("denoise", 40), ("sharpen", 10), ("star_reduction", 25), ("remove_stars", True), ("hdr", True)):
            self.assertTrue(touchup.needs_ai(touchup.clean_recipe({k: v})), k)
        d = touchup.describe(touchup.clean_recipe({"rot90": 1, "angle": -2.5, "crop": [0.1, 0.1, 0.5, 0.5],
                                                   "ratio": "1:1", "saturation": 20, "denoise": 60}))
        for part in ("turned 90°", "straightened -2.5°", "cropped to 50% x 50% (1:1)", "saturation +20", "denoise 60"):
            self.assertIn(part, d)

    def test_names_never_overwrite(self):
        d = Path(tempfile.mkdtemp())
        (d / "2026-11-30 M 31.tif").write_bytes(b"x")
        self.assertEqual(touchup.next_name(d, "2026-11-30 M 31.tif"), "2026-11-30 M 31_touch1.tif")
        (d / "2026-11-30 M 31_touch1.tif").write_bytes(b"x")
        self.assertEqual(touchup.next_name(d, "2026-11-30 M 31.tif"), "2026-11-30 M 31_touch2.tif")
        # going on from a touched picture still numbers after the original; one only on the network drive counts
        self.assertEqual(touchup.next_name(d, "2026-11-30 M 31_touch1.tif", {"2026-11-30 M 31_touch4.tif"}),
                         "2026-11-30 M 31_touch5.tif")
        self.assertEqual(touchup.sidecar_of("a_touch2.tif"), "a_touch2.touch.json")


class PictureTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.a = (np.random.default_rng(1).random((61, 97, 3)) * 65535).astype(np.uint16)
        self.src = tif(self.d / "src.tif", self.a)

    def made(self, **kw) -> np.ndarray:
        touchup.apply(self.src, self.d / "out.tif", recipe(**kw))
        return np.asarray(touchup.open_source(self.d / "out.tif")[0])

    def test_the_writer_reads_back_and_the_original_is_untouched(self):
        before = self.src.read_bytes()
        self.assertTrue((self.made() == self.a).all())
        self.assertEqual(self.src.read_bytes(), before)
        from PIL import Image
        with Image.open(self.d / "out.tif") as im:
            self.assertEqual(im.size, (97, 61))
        self.assertFalse((self.d / "out.tif.part").exists())

    def test_turns_flips_and_crops_copy_pixels_exactly(self):
        a = self.a
        self.assertTrue((self.made(rot90=1) == np.rot90(a, -1)).all())
        self.assertTrue((self.made(rot90=2) == np.rot90(a, 2)).all())
        self.assertTrue((self.made(rot90=3) == np.rot90(a, 1)).all())
        self.assertTrue((self.made(flip_h=True) == a[:, ::-1]).all())
        self.assertTrue((self.made(flip_v=True, rot90=1) == np.rot90(a, -1)[::-1]).all())
        c = self.made(crop=[0.2, 0.25, 0.5, 0.5])
        h, w = c.shape[:2]
        self.assertEqual((w, h), (round(0.5 * 97), round(0.5 * 61)))
        self.assertTrue((c == a[round(0.25 * 61):round(0.25 * 61) + h, round(0.2 * 97):round(0.2 * 97) + w]).all())

    def test_straighten_turns_about_the_centre(self):
        a = np.zeros((101, 101, 3), np.uint16)
        a[50, 50:95] = 60000   # a line from the centre to the right
        src = tif(self.d / "line.tif", a)
        touchup.apply(src, self.d / "o.tif", recipe(angle=30))
        o = np.asarray(touchup.open_source(self.d / "o.tif")[0])[..., 0]
        ys, xs = np.nonzero(o > 20000)
        ang = np.degrees(np.arctan2(ys - 50, xs - 50)).mean()   # y down: clockwise on the screen is positive
        self.assertAlmostEqual(ang, 30, delta=3)

    def test_tone_matches_the_formulas(self):
        flat = np.full((8, 8, 3), 0.25 * 65535, np.uint16)
        src = tif(self.d / "flat.tif", flat)
        touchup.apply(src, self.d / "o.tif", recipe(brightness=100))
        o = np.asarray(touchup.open_source(self.d / "o.tif")[0]) / 65535
        self.assertAlmostEqual(float(o.mean()), 0.5, places=3)   # 0.25 ** 0.5
        touchup.apply(src, self.d / "o.tif", recipe(contrast=50, pivot=0.2))
        o = np.asarray(touchup.open_source(self.d / "o.tif")[0]) / 65535
        self.assertAlmostEqual(float(o.mean()), 0.2 + 0.05 * 1.75, places=3)
        lut = touchup.curve_lut([[0, 0], [0.5, 0.7], [1, 1]])
        self.assertAlmostEqual(float(lut[len(lut) // 2]), 0.7, places=2)
        self.assertTrue(np.all(np.diff(lut) >= -1e-6))   # monotone: no wiggles below zero

    def test_8bit_pictures_become_16bit(self):
        from PIL import Image
        Image.fromarray((self.a >> 8).astype(np.uint8)).save(self.d / "p.png")
        touchup.apply(self.d / "p.png", self.d / "o.tif", recipe(saturation=10))
        o, full = touchup.open_source(self.d / "o.tif")
        self.assertEqual(full, 65535.0)
        self.assertEqual(o.dtype, np.uint16)


class JobTests(unittest.TestCase):
    def test_the_rig_makes_it_in_its_own_process_with_its_record(self):
        d = Path(tempfile.mkdtemp())
        a = (np.random.default_rng(2).random((40, 50, 3)) * 65535).astype(np.uint16)
        src = tif(d / "pic.tif", a)
        done = []
        jobs = touchup.Jobs(d / "state", on_done=done.append)
        r = touchup.clean_recipe({"rot90": 1})
        j = jobs.start(src, d / "pic_touch1.tif", r, {"path": "Objects/X/pic_touch1.tif", "recipe": r})
        with self.assertRaises(RuntimeError):   # one at a time
            jobs.start(src, d / "pic_touch2.tif", r, {"path": "Objects/X/pic_touch2.tif", "recipe": r})
        for _ in range(300):
            if jobs.get(j["id"])["state"] in ("done", "failed"):
                break
            time.sleep(0.1)
        st = jobs.get(j["id"])
        self.assertEqual(st["state"], "done", st)
        self.assertTrue((np.asarray(touchup.open_source(d / "pic_touch1.tif")[0]) == np.rot90(a, -1)).all())
        rec = json.loads((d / "pic_touch1.touch.json").read_text())
        self.assertEqual(rec["where"], "rig")
        self.assertEqual((rec["width"], rec["height"]), (40, 50))
        self.assertEqual(done[0]["path"], "Objects/X/pic_touch1.tif")

    def test_a_failure_leaves_nothing_behind(self):
        d = Path(tempfile.mkdtemp())
        (d / "bad.tif").write_bytes(b"not a picture")
        jobs = touchup.Jobs(d / "state")
        r = touchup.clean_recipe({"rot90": 1})
        j = jobs.start(d / "bad.tif", d / "bad_touch1.tif", r, {"path": "x", "recipe": r})
        for _ in range(300):
            if jobs.get(j["id"])["state"] in ("done", "failed"):
                break
            time.sleep(0.1)
        self.assertEqual(jobs.get(j["id"])["state"], "failed")
        self.assertEqual(sorted(p.name for p in d.iterdir()), ["bad.tif", "state"])


class GalleryTests(unittest.TestCase):
    def test_touched_copies_are_marked_never_latest_and_their_recipe_is_hidden(self):
        d = Path(tempfile.mkdtemp())
        obj = d / "data" / "Objects" / "M 31"
        obj.mkdir(parents=True)
        tif(obj / "2026-11-30 M 31.tif", np.zeros((4, 4, 3), np.uint16))
        tif(obj / "2026-11-30 M 31_touch1.tif", np.zeros((4, 4, 3), np.uint16))
        (obj / "2026-11-30 M 31_touch1.touch.json").write_text(json.dumps({"describe": "saturation +20",
                                                                          "source": "Objects/M 31/2026-11-30 M 31.tif"}))
        lst = gallery.listing(d / "data", d / "state", {"Objects/M 31/2026-11-30 M 31_touch1.touch.json": {}}, "Objects/M 31")
        names = {f["name"]: f for f in lst["files"]}
        self.assertEqual(set(names), {"2026-11-30 M 31.tif", "2026-11-30 M 31_touch1.tif"})
        self.assertTrue(names["2026-11-30 M 31.tif"].get("latest"))
        self.assertFalse(names["2026-11-30 M 31_touch1.tif"].get("latest"))
        self.assertTrue(names["2026-11-30 M 31_touch1.tif"].get("touched"))
        info = gallery.info(d / "data", d / "state", "Objects/M 31/2026-11-30 M 31_touch1.tif")
        self.assertEqual(info["touchup"]["describe"], "saturation +20")


class QueueTests(unittest.TestCase):
    def test_an_ai_touchup_goes_only_to_a_computer_that_can_and_writes_only_its_names(self):
        d = Path(tempfile.mkdtemp())
        q = ProcessingQueue(d)
        j = q.create_stack("touchup", ["Objects/M 31/a.tif"], {"out_name": "a_touch1.tif", "stem": "a_touch1"})
        self.assertIsNone(q.claim("processor", ["galaxy"], ["sun", "halpha", "moon"]))   # no deconvolution tools there
        c = q.claim("processor", ["galaxy"], ["sun", "touchup"])   # taken whatever job kinds it is set to take
        self.assertEqual(c["id"], j["id"])
        for bad in ("a_stack.tif", "b_touch1.tif", "../a_touch1.tif"):
            with self.assertRaises(ConfigError):
                q.result_path(j["id"], bad, c["token"], d / "data")
        self.assertEqual(q.result_path(j["id"], "a_touch1.tif", c["token"], d / "data").resolve(),
                         (d / "data" / "Objects" / "M 31" / "a_touch1.tif").resolve())
        self.assertTrue(str(q.result_path(j["id"], "a_touch1.touch.json", c["token"], d / "data")).endswith("a_touch1.touch.json"))


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.obj = self.f.cfg.data_dir / "Objects" / "M 33"
        self.obj.mkdir(parents=True)
        self.a = (np.random.default_rng(5).random((30, 40, 3)) * 65535).astype(np.uint16)
        tif(self.obj / "2026-12-01 M 33.tif", self.a)
        self.c = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_on_the_rig_and_for_the_processing_computer(self):
        p = "Objects/M 33/2026-12-01 M 33.tif"
        self.assertEqual(self.c.post("/api/gallery/touchup", json={"path": p, "recipe": {}}).status_code, 400)  # no change
        self.assertEqual(self.c.post("/api/gallery/touchup", json={"path": "Objects/M 33/none.tif",
                                                                   "recipe": {"rot90": 1}}).status_code, 404)
        self.assertEqual(self.c.post("/api/gallery/touchup", json={"path": p, "recipe": {"angle": 90}}).status_code, 400)
        r = self.c.post("/api/gallery/touchup", json={"path": p, "recipe": {"flip_h": True}}).json()
        self.assertEqual((r["where"], r["out"]), ("rig", "Objects/M 33/2026-12-01 M 33_touch1.tif"))
        for _ in range(300):
            st = self.c.get(f"/api/gallery/touchup/{r['id']}").json()
            if st["state"] in ("done", "failed"):
                break
            time.sleep(0.1)
        self.assertEqual(st["state"], "done", st)
        out = np.asarray(touchup.open_source(self.obj / "2026-12-01 M 33_touch1.tif")[0])
        self.assertTrue((out == self.a[:, ::-1]).all())
        info = self.c.get("/api/gallery/info", params={"path": r["out"]}).json()
        self.assertEqual(info["touchup"]["source"], p)
        r2 = self.c.post("/api/gallery/touchup", json={"path": p, "recipe": {"denoise": 50}}).json()
        self.assertEqual((r2["where"], r2["out"]), ("computer", "Objects/M 33/2026-12-01 M 33_touch2.tif"))
        st = self.c.get(f"/api/gallery/touchup/{r2['id']}").json()
        self.assertEqual(st["state"], "queued")
        self.assertIn("AI tools", st["step"])


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class EditElsewhereTests(ApiTests):
    def test_open_in_the_computers_editor_and_add_an_edited_version(self):
        p = "Objects/M 33/2026-12-01 M 33.tif"
        r = self.c.post("/api/gallery/edit/computer", json={"path": p}).json()
        self.assertEqual((r["where"], r["out"]), ("computer", "Objects/M 33/2026-12-01 M 33_touch1.tif"))
        self.assertIn("editor", self.c.get(f"/api/gallery/touchup/{r['id']}").json()["step"])
        # an edited version from this page: a PNG from any editor, beside the original, with its record
        data = b"\x89PNG fake edited picture"
        st = self.c.post("/api/gallery/edit/upload", json={"path": p, "name": "my edit.png", "size": len(data),
                                                           "editor": "GIMP <b>"}).json()
        self.assertEqual(st["name"], "2026-12-01 M 33_touch1.png")
        self.c.post(f"/api/gallery/event/upload/{st['id']}?offset=0", content=data)
        fin = self.c.post(f"/api/gallery/event/upload/{st['id']}/finish").json()
        self.assertEqual(fin["saved"], ["Objects/M 33/2026-12-01 M 33_touch1.png"])
        rec = json.loads((self.obj / "2026-12-01 M 33_touch1.touch.json").read_text())
        self.assertEqual((rec["edited_in"], rec["source"], rec["bytes"]), ("GIMP b", p, len(data)))
        self.assertEqual(self.c.post("/api/gallery/edit/upload", json={"path": p, "name": "x.psd", "size": 5}).status_code, 400)
        self.assertEqual(self.c.post("/api/gallery/edit/upload", json={"path": "Objects/M 33/no.tif", "name": "x.tif",
                                                                       "size": 5}).status_code, 404)

    def test_on_the_rig_and_for_the_processing_computer(self):
        pass   # (ApiTests' own, run once there)


class LinkedFolderTests(unittest.TestCase):
    def test_a_result_goes_into_a_folder_that_is_a_link_to_the_stick(self):
        """With Objects linked to the USB stick (-> /mnt/astrocave-usb), every touch-up result was once refused as
        "outside the data folder" and the processing computer saw only "Broken pipe"."""
        import os
        d = Path(tempfile.mkdtemp())
        (d / "usb" / "Objects" / "Chi Orionis").mkdir(parents=True)
        (d / "data").mkdir()
        os.symlink(d / "usb" / "Objects", d / "data" / "Objects")
        os.symlink(d / "elsewhere", d / "data" / "Sneaky")
        q = ProcessingQueue(d / "state")
        j = q.create_stack("touchup", ["Objects/Chi Orionis/a.tif"], {"out_name": "a_touch1.tif"})
        c = q.claim("processor", [], ["touchup"])
        p = q.result_path(j["id"], "a_touch1.tif", c["token"], d / "data")
        self.assertEqual(os.path.realpath(p), os.path.realpath(d / "usb" / "Objects" / "Chi Orionis" / "a_touch1.tif"))
        (d / "elsewhere").mkdir()
        os.symlink(d / "elsewhere", d / "usb" / "Objects" / "Out")   # a link inside the stick out of it: refused
        j2 = q.create_stack("touchup", ["Objects/Out/b.tif"], {"out_name": "b_touch1.tif"})
        c2 = q.claim("processor", [], ["touchup"])
        with self.assertRaises(ConfigError):
            q.result_path(j2["id"], "b_touch1.tif", c2["token"], d / "data")


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class RefusedUploadTests(ApiTests):
    def test_a_refused_result_says_why(self):
        r = self.c.post("/api/processing/jobs/nope/file?name=x.tif&token=t", content=b"x" * 100000)
        self.assertEqual(r.status_code, 404)
        self.assertIn("no such job", r.json()["detail"])

    def test_on_the_rig_and_for_the_processing_computer(self):
        pass


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class ComputerResultIntoLinkedFolderTests(unittest.TestCase):
    """Objects is a link to the USB stick. An older release refused the result ("Broken pipe"); the next
    saved it but then failed (500) while noting it, so its record never came. The whole flow, through the app."""

    def test_pair_claim_send_the_picture_and_its_record(self):
        import os
        from acave_api.app import create_app
        from helpers import MountFixture
        f = MountFixture()
        try:
            f.cfg.data_dir = f.tmp / "data"
            f.cfg.data_dir.mkdir()
            stick = f.tmp / "usb" / "Objects" / "Chi Orionis"
            stick.mkdir(parents=True)
            os.symlink(f.tmp / "usb" / "Objects", f.cfg.data_dir / "Objects")
            tif(stick / "2026-11-29 Chi.tif", np.zeros((8, 8, 3), np.uint16))
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            job = c.post("/api/gallery/touchup", json={"path": "Objects/Chi Orionis/2026-11-29 Chi.tif",
                                                       "recipe": {"sharpen": 4, "angle": -2.8}}).json()
            code = c.post("/api/processing/computers/pairing", json={}).json()["code"]
            key = c.post("/api/processing/pair", json={"code": code, "name": "processor"}).json()["key"]
            h = {"Authorization": "Bearer " + key}
            claimed = c.post("/api/processing/claim", json={"can": ["touchup"]}, headers=h).json()["job"]
            self.assertEqual(claimed["id"], job["id"])
            tok = claimed["token"]
            for name, data in (("2026-11-29 Chi_touch1.tif", b"II*\x00picture"),
                               ("2026-11-29 Chi_touch1.touch.json", b'{"describe": "sharpen 4"}')):
                r = c.post(f"/api/processing/jobs/{job['id']}/file", params={"name": name, "token": tok}, content=data, headers=h)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["file"], f"Objects/Chi Orionis/{name}")
            self.assertEqual((stick / "2026-11-29 Chi_touch1.tif").read_bytes(), b"II*\x00picture")
            self.assertTrue((stick / "2026-11-29 Chi_touch1.touch.json").is_file())
            r = c.post(f"/api/processing/jobs/{job['id']}/file", params={"name": "other.tif", "token": tok},
                       content=b"x" * 50000, headers=h)
            self.assertEqual(r.status_code, 400)
            self.assertIn("refused other.tif", r.json()["detail"])
        finally:
            f.close()


class EditQueueTests(unittest.TestCase):
    def test_an_edit_sends_back_only_its_own_names(self):
        d = Path(tempfile.mkdtemp())
        q = ProcessingQueue(d)
        j = q.create_stack("edit", ["Objects/M 31/a.tif"], {"out_stem": "a_touch2", "stem": "a_touch2"})
        c = q.claim("processor", [], ["edit"])
        self.assertEqual(c["id"], j["id"])
        for ok in ("a_touch2.tif", "a_touch2.png", "a_touch2.jpg", "a_touch2.touch.json"):
            q.result_path(j["id"], ok, c["token"], d / "data")
        for bad in ("a_touch3.tif", "a_touch2.psd", "x/a_touch2.tif", "a.tif"):
            with self.assertRaises(ConfigError, msg=bad):
                q.result_path(j["id"], bad, c["token"], d / "data")


if __name__ == "__main__":
    unittest.main()
