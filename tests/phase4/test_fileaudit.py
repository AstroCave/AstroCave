"""Every file created is auditable: a blank in the data needs a valid reason, otherwise no exceptions.
Lights once had no FOCPOS, and a SER file said "Unknown Observer"."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import fileaudit, fits


def make_fits(path: Path, cards: dict) -> Path:
    body = [fits.card("SIMPLE", True), fits.card("BITPIX", 16), fits.card("NAXIS", 0)]
    body += [fits.card(k, v) for k, v in cards.items()]
    body.append("END".ljust(80))
    path.write_bytes("".join(body).encode().ljust(2880 * 2, b" "))
    return path


LIGHT = {"IMAGETYP": "Light Frame", "DATE-OBS": "2026-11-26T09:55:22", "EXPTIME": 300.0,
         "INSTRUME": "ZWO CCD ASI2600MC Pro", "XPIXSZ": 3.76, "YPIXSZ": 3.76, "XBINNING": 1, "YBINNING": 1,
         "GAIN": 100.0, "OFFSET": 50.0, "CCD-TEMP": -19.6, "SWCREATE": "AstroCave", "OBJECT": "Orion R1C7",
         "TELESCOP": "ZWO AM5", "FOCALLEN": 346.8, "FILTER": "AntT", "RA": 90.14, "DEC": 9.8, "OBJCTRA": "6 00 34",
         "OBJCTDEC": "9 47 56", "SITELAT": 1.0, "SITELONG": 1.0, "PIERSIDE": "EAST", "BAYERPAT": "RGGB"}


class Fits(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_missing_focuser_is_filled_from_what_astrocave_knows(self):
        p = make_fits(self.d / "l.fit", LIGHT)
        r = fileaudit.finish_fits(p, {"FOCPOS": 31721, "FOCTEMP": -4.1, "OBSERVER": "the owner"})
        self.assertTrue(r["ok"], r)
        h = fits.header(p)
        self.assertEqual(h["FOCPOS"], 31721)
        self.assertEqual(h["AUDIT"], "ok")
        self.assertTrue(fileaudit.audit(p)["ok"])

    def test_a_blank_without_a_reason_is_a_fault_and_says_what_did_not_answer(self):
        p = make_fits(self.d / "l.fit", LIGHT)
        r = fileaudit.finish_fits(p, {"OBSERVER": "x", "FOCTEMP": 1.0, "_why": {"FOCPOS": "the focuser did not answer"}})
        self.assertFalse(r["ok"])
        a = fileaudit.audit(p)
        self.assertEqual(a["faults"], {"FOCPOS": "the focuser did not answer"})
        self.assertIn("FAULTS: FOCPOS", fits.header(p)["AUDIT"])

    def test_a_valid_reason_is_not_a_fault(self):
        p = make_fits(self.d / "l.fit", LIGHT)
        r = fileaudit.finish_fits(p, {"OBSERVER": "x", "_why": {"FOCPOS": "no focuser on this rig",
                                                               "FOCTEMP": "no focuser on this rig"}})
        self.assertTrue(r["ok"], r)
        self.assertEqual(fileaudit.audit(p)["reasons"]["FOCPOS"], "no focuser on this rig")

    def test_darks_need_no_sky_fields_and_flats_no_object(self):
        dark = {k: v for k, v in LIGHT.items() if k not in ("OBJECT", "RA", "DEC", "OBJCTRA", "OBJCTDEC", "FILTER",
                                                            "PIERSIDE", "TELESCOP", "FOCALLEN", "SITELAT", "SITELONG")}
        dark["IMAGETYP"] = "Dark Frame"
        self.assertTrue(fileaudit.finish_fits(make_fits(self.d / "d.fit", dark), {"OBSERVER": "x"})["ok"])
        flat = dict(dark, IMAGETYP="Flat Field", TELESCOP="Refractor", FOCALLEN=250, FILTER="L", FOCPOS=1)
        self.assertTrue(fileaudit.finish_fits(make_fits(self.d / "f.fit", flat), {"OBSERVER": "x"})["ok"])

    def test_unknown_text_counts_as_blank_and_old_files_show_as_unaudited(self):
        p = make_fits(self.d / "old.fit", dict(LIGHT, TELESCOP="Unknown Telescope"))
        a = fileaudit.audit(p)
        self.assertFalse(a["ok"])
        self.assertFalse(a["recorded"])
        self.assertIn("TELESCOP", a["faults"])


class Ser(unittest.TestCase):
    def test_names_filled_and_sidecar_holds_what_ser_cannot(self):
        d = Path(tempfile.mkdtemp())
        head = bytearray(b"INDI-RECORDER\0".ljust(14, b"\0") + bytes(164))
        for a, b, text in ((42, 82, b"Unknown Observer"), (82, 122, b"Unknown Instrument"), (122, 162, b"Unknown Telescope")):
            head[a:b] = text.ljust(b - a, b"\0")
        head[38:42] = struct.pack("<i", 300)
        p = d / "prom.ser"
        p.write_bytes(bytes(head) + bytes(64))
        r = fileaudit.finish_ser(p, {"OBSERVER": "the owner", "INSTRUME": "ZWO ASI432MM", "TELESCOP": "Solar 60 mm",
                                     "EXPTIME": 0.004, "GAIN": 100, "OFFSET": 10, "CCD-TEMP": 7.6,
                                     "FILTER": "H-alpha (etalon)", "FOCALLEN": 500, "XPIXSZ": 9.0,
                                     "FOCPOS": 633, "SITELAT": 1.0, "SITELONG": 1.0,
                                     "DATE-OBS": "2026-11-26T17:29:18", "OBJECT": "Sun (prominences)"})
        self.assertTrue(r["ok"], r)
        self.assertEqual(p.read_bytes()[122:133], b"Solar 60 mm")
        side = json.loads((d / "prom.ser.json").read_text())
        self.assertEqual(side["fields"]["FOCPOS"], 633)
        self.assertEqual(side["frames"], 300)
        self.assertTrue(fileaudit.audit(p)["ok"])
        self.assertEqual(fileaudit.audit_folder(d)["files"], 1)


if __name__ == "__main__":
    unittest.main()
