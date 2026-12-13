"""The provenance sidecar and the Gallery sign action. Processing writes what it stacked
beside the final TIF; the companion stages a picture the owner approved on the Gallery, prefilled from it, on the Sign
for release page; the owner's confirm there signs (the signing engine) and the serial goes back to the rig."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "processing"))
sys.path.insert(0, str(HERE.parents[1] / "processing" / "acave_processing" / "pipeline"))

import provenance  # noqa: E402
from acave_processing import signstage  # noqa: E402
from acave_processing.sign_page import SignApp  # noqa: E402


def light(p: Path, date: str | None, exp: float = 60.0, **kw) -> Path:
    h = fits.Header()
    if date:
        h["DATE-OBS"] = date
    h["EXPTIME"] = exp
    for k, v in {"FILTER": "UV/IR", "GAIN": 100, "OFFSET": 50, "INSTRUME": "ZWO ASI2600MC Pro",
                 "TELESCOP": "ZWO AM5", "FOCALLEN": 250.0, **kw}.items():
        h[k] = v
    p.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.zeros((4, 4), np.uint16), h).writeto(p)
    return p


class Sidecar(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_what_was_stacked(self):
        ls = [light(self.d / "b.fit", "2026-11-17T02:07:07.123456"), light(self.d / "a.fit", "2026-11-16T21:17:08"),
              light(self.d / "c.fit", "2026-11-21T04:00:00")]
        final = self.d / "process" / "M_31_86x_standard.tif"; final.parent.mkdir(); final.write_bytes(b"t")
        p = provenance.write(final, provenance.build("M 31", [str(x) for x in ls], 10.6847, 41.2691,
                                                      master_xisf="result/M_31_86x.xisf", final_tif=final.name,
                                                      finish="finish_standard.js", preset="galaxy", companion="0.1.19"))
        self.assertEqual(p.name, "M_31_86x_standard.provenance.json")
        d = json.loads(p.read_text())
        self.assertEqual((d["first_frame_utc"], d["first_frame_file"]), ("2026-11-16T21:17:08Z", "a.fit"))
        self.assertEqual((d["last_frame_utc"], d["last_frame_file"]), ("2026-11-21T04:00:00Z", "c.fit"))
        self.assertEqual((d["frames_used"], d["integration_s"], d["exposure_s"]), (3, 180.0, 60.0))
        self.assertEqual((d["filter"], d["gain"], d["offset"], d["focal_mm"]), ("UV/IR", 100, 50, 250.0))
        self.assertEqual((d["ra_deg"], d["dec_deg"]), (10.6847, 41.2691))
        self.assertEqual(d["missing"], [])

    def test_nothing_made_up(self):
        ls = [light(self.d / "a.fit", None), light(self.d / "b.fit", None, FILTER="AntT")]
        d = provenance.build("NGC 281", [str(x) for x in ls])
        self.assertNotIn("first_frame_utc", d)
        self.assertNotIn("ra_deg", d)
        self.assertNotIn("filter", d)                    # the frames disagree: no single filter is claimed
        missing = {m["field"] for m in d["missing"]}
        self.assertTrue({"first_frame_utc", "ra_deg", "master_xisf", "final_tif"} <= missing)
        self.assertTrue(all(m["why"] for m in d["missing"]))


class FakeRig:
    url = "http://rig:8080"

    def __init__(self, files: dict):
        self.files, self.calls = files, []

    def get_file(self, rel, dest, timeout=600):
        Path(dest).write_bytes(self.files[rel])
        return len(self.files[rel])

    def api(self, path, body=None, timeout=60, method=None):
        self.calls.append((path, body))
        return {"ok": True}


class FakeSigner:
    def __init__(self):
        self.signed = []

    def sign(self, req, preview_id):
        self.signed.append((req, preview_id))

        class O:
            def to_dict(self_inner):
                return {"ok": True, "full_serial": "ASO-2026-0010-SD26320.88-GL1213-021", "message": "signed",
                        "outputs": {"tif": "/r/M31_signed.tif", "star_overlay": "/r/x_overlay.png"}}
        return O()


class Staging(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.nas = Path(tempfile.mkdtemp())
        (self.nas / "M_31-20261128" / "pixinsight" / "result").mkdir(parents=True)
        (self.nas / "M_31-20261128" / "pixinsight" / "result" / "M_31_86x.xisf").write_bytes(b"x")
        prov = {"target": "M 31", "ra_deg": 10.6847, "dec_deg": 41.2691, "first_frame_utc": "2026-11-16T21:17:08Z",
                "nas_folder": str(self.nas / "M_31-20261128"), "master_xisf": "pixinsight/result/M_31_86x.xisf"}
        self.rig = FakeRig({"Objects/M 31/2026-11-28 M_31.tif": b"TIF",
                            "Objects/M 31/2026-11-28 M_31.provenance.json": json.dumps(prov).encode()})
        self.req = {"id": "0a1b2c3d4e5f", "path": "Objects/M 31/2026-11-28 M_31.tif", "object": "M 31",
                    "sidecar": "Objects/M 31/2026-11-28 M_31.provenance.json", "sidecar_inherited": False}

    def test_staged_prefilled_from_the_provenance(self):
        e = signstage.stage(self.rig, self.req, "/cfg/home", root=self.root)
        self.assertTrue(Path(e["image"]).is_file())
        self.assertEqual((e["ra"], e["dec"], e["date_obs"]), ("10.684700", "+41.269100", "2026-11-16T21:17:08Z"))
        self.assertTrue(e["xisf"].endswith("M_31_86x.xisf"))   # the NAS copy is reachable: the master is filled in
        self.assertEqual([x["id"] for x in signstage.pending(self.root)], ["0a1b2c3d4e5f"])

    def test_the_users_confirm_signs_and_the_serial_goes_back(self):
        signstage.stage(self.rig, self.req, "/cfg/home", root=self.root)
        signer = FakeSigner()
        app = SignApp(signer, settings=None, token="t", stage_root=self.root, rig_factory=lambda e: self.rig)
        code, pend = app.handle("/api/pending", {})
        self.assertEqual(len(pend["pending"]), 1)
        e = pend["pending"][0]
        code, out = app.handle("/api/sign", {"image": e["image"], "title": "M 31 Andromeda Galaxy", "xisf": e["xisf"],
                                             "ra": e["ra"], "dec": e["dec"], "date_obs": e["date_obs"],
                                             "preview_id": "p1", "pending_id": e["id"]})
        self.assertEqual(code, 200)
        self.assertEqual(signer.signed[0][0].title, "M 31 Andromeda Galaxy")
        path, body = self.rig.calls[-1]
        self.assertEqual(path, "/api/sign/requests/0a1b2c3d4e5f/finish")
        self.assertTrue(body["ok"])
        self.assertEqual(body["serial"], "ASO-2026-0010-SD26320.88-GL1213-021")
        self.assertEqual(body["files"], ["/r/M31_signed.tif"])   # private overlays are not reported
        self.assertEqual(signstage.pending(self.root), [])

    def test_dismissed_is_reported_as_not_signed(self):
        signstage.stage(self.rig, self.req, "/cfg/home", root=self.root)
        app = SignApp(FakeSigner(), settings=None, token="t", stage_root=self.root, rig_factory=lambda e: self.rig)
        code, out = app.handle("/api/pending/dismiss", {"pending_id": "0a1b2c3d4e5f"})
        self.assertTrue(out["ok"])
        self.assertFalse(self.rig.calls[-1][1]["ok"])
        self.assertEqual(signstage.pending(self.root), [])

    def test_processing_never_signs(self):
        for f in ("pi_stack.py", "mosaic.py", "finalize.py", "gallery_upload.py", "provenance.py"):
            src = (HERE.parents[1] / "processing" / "acave_processing" / "pipeline" / f).read_text()
            self.assertNotIn("advent-sign", src, f)
            self.assertNotIn("Signer(", src, f)


if __name__ == "__main__":
    unittest.main()
