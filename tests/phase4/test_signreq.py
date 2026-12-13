"""The provenance sidecar and the Gallery sign action. The rig keeps Sign for release
requests for approved pictures in Objects/<object>/; the processing computer claims them, stages them on its own
Sign for release page and reports the serial. Nothing on the rig signs."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401

from acave_api import gallery
from acave_api.signreq import SignRequests, sidecar_for, sidecar_name


def put(p: Path, data: bytes = b"x") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


class Requests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.o = self.d / "Objects" / "M 31"
        put(self.o / "2026-11-24 M_31_86x_standard.tif")
        put(self.o / "2026-11-28 M_31_86x_standard.tif")
        put(self.o / "2026-11-28 M_31_86x_standard.jpg")
        put(self.o / "2026-11-28 M_31_86x_standard.provenance.json", json.dumps({"target": "M 31"}).encode())
        put(self.o / "2026-11-29 M31 retouched.tif")   # a retouch from an image editor, dropped into the folder
        self.s = SignRequests(self.d / "state", self.d)

    def test_names(self):
        self.assertEqual(sidecar_name("2026-11-28 M_31_86x_standard.tif"), "2026-11-28 M_31_86x_standard.provenance.json")
        self.assertEqual(gallery.sidecar_name("a.tiff"), "a.provenance.json")

    def test_own_sidecar_or_the_newest_stack_lends_its_own(self):
        own, inh = sidecar_for(self.d, "Objects/M 31/2026-11-28 M_31_86x_standard.tif")
        self.assertEqual((own, inh), ("Objects/M 31/2026-11-28 M_31_86x_standard.provenance.json", False))
        lent, inh = sidecar_for(self.d, "Objects/M 31/2026-11-29 M31 retouched.tif")
        self.assertEqual((lent, inh), ("Objects/M 31/2026-11-28 M_31_86x_standard.provenance.json", True))

    def test_only_a_tif_in_an_object_folder(self):
        for bad in ("Events/2026-11-02 ISS pass/iss.tif", "Objects/M 31/2026-11-28 M_31_86x_standard.jpg",
                    "Objects/M 31/missing.tif", "Objects/../etc/passwd", "Objects/M 31"):
            with self.assertRaises(ValueError, msg=bad):
                self.s.create(bad)

    def test_ask_claim_finish(self):
        r = self.s.create("Objects/M 31/2026-11-28 M_31_86x_standard.tif")
        self.assertEqual(r["state"], "requested")
        self.assertEqual(self.s.create(r["path"])["id"], r["id"])   # asked twice: the same request
        c = self.s.claim("processing computer")
        self.assertEqual((c["id"], c["state"], c["worker"]), (r["id"], "staged", "processing computer"))
        self.assertIsNone(self.s.claim("processing computer"))
        with self.assertRaises(ValueError):           # signed needs its ASO serial
            self.s.finish(r["id"], True, "")
        f = self.s.finish(r["id"], True, "ASO-2026-0010-SD26332.45-GL1213-021", ["a_signed.tif"])
        self.assertEqual((f["state"], f["serial"]), ("signed", "ASO-2026-0010-SD26332.45-GL1213-021"))
        self.assertEqual(self.s.signed_paths(), {r["path"]: f["serial"]})
        with self.assertRaises(ValueError):           # finished once only
            self.s.cancel(r["id"])
        again = SignRequests(self.d / "state", self.d)   # kept across a restart (auditable)
        self.assertEqual(again.signed_paths(), {r["path"]: f["serial"]})

    def test_the_computer_s_sign_page_reaches_the_gallery(self):
        # the sign page's address comes back to the Gallery, so a click on the picture opens it
        r = self.s.create("Objects/M 31/2026-11-28 M_31_86x_standard.tif", tier="public")
        url = "http://127.0.0.1:59983/?t=abcdefgh12345678"
        self.assertEqual(self.s.claim("processing computer", url)["sign_url"], url)
        self.assertEqual(self.s.urls_of(), {r["path"]: url})
        self.s.finish(r["id"], True, "ASO-2026-0020")
        self.assertEqual(self.s.urls_of(), {})            # signed: no more "Sign it now"

    def test_not_signed_and_cancel(self):
        r = self.s.create("Objects/M 31/2026-11-29 M31 retouched.tif")
        self.assertTrue(r["sidecar_inherited"])
        self.assertEqual(self.s.cancel(r["id"])["state"], "cancelled")
        r2 = self.s.create(r["path"])                 # a cancelled one may be asked again
        self.assertNotEqual(r2["id"], r["id"])
        self.s.claim("mac")
        self.assertEqual(self.s.finish(r2["id"], False, message="dismissed")["state"], "failed")


class GalleryShowsIt(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.o = self.d / "Objects" / "M 31"
        put(self.o / "2026-11-28 M_31_86x_standard.tif")
        put(self.o / "2026-11-28 M_31_86x_standard.provenance.json",
            json.dumps({"target": "M 31", "first_frame_utc": "2026-11-17T02:07:07Z"}).encode())

    def test_sidecar_hidden_flagged_and_read(self):
        signs = {"Objects/M 31/2026-11-28 M_31_86x_standard.tif": {"state": "signed", "serial": "ASO-2026-0010-X"}}
        j = gallery.listing(self.d, self.d / "state", {}, "Objects/M 31", signs=signs)
        self.assertEqual([f["name"] for f in j["files"]], ["2026-11-28 M_31_86x_standard.tif"])
        f = j["files"][0]
        self.assertTrue(f["provenance"])
        self.assertEqual(f["sign"]["serial"], "ASO-2026-0010-X")
        info = gallery.info(self.d, self.d / "state", "Objects/M 31/2026-11-28 M_31_86x_standard.tif")
        self.assertEqual(info["provenance"]["first_frame_utc"], "2026-11-17T02:07:07Z")

    def test_sidecar_upload_only_into_an_object_folder(self):
        rel = gallery.save_event_file(self.d, "Objects/M 33", "2026-11-28 M_33.provenance.json", b"{}")
        self.assertEqual(rel, "Objects/M 33/2026-11-28 M_33.provenance.json")
        with self.assertRaises(ValueError):
            gallery.save_event_file(self.d, "2026-11-02 ISS pass", "x.provenance.json", b"{}")
        with self.assertRaises(ValueError):           # any other JSON is still refused
            gallery.save_event_file(self.d, "Objects/M 33", "notes.json", b"{}")
        with self.assertRaises(ValueError):
            gallery.EventUploads(self.d).start("Events/x", "x.provenance.json", 2)



class ComputerKeyScope(unittest.TestCase):
    def test_the_companion_key_opens_claim_and_finish_only(self):
        from acave_api import workers
        allowed = lambda m, p: any(m == mm and __import__("re").fullmatch(pp, p) for mm, pp in workers.SCOPE)
        self.assertTrue(allowed("POST", "/api/sign/claim"))
        self.assertTrue(allowed("POST", "/api/sign/requests/0a1b2c3d4e5f/finish"))
        self.assertFalse(allowed("POST", "/api/sign/requests"))            # asking is the user's, on the page
        self.assertFalse(allowed("POST", "/api/sign/requests/0a1b2c3d4e5f/cancel"))
        self.assertFalse(allowed("GET", "/api/sign/requests"))


if __name__ == "__main__":
    unittest.main()
