"""The web page's proposed device configuration: validated, installed, INDI restarted only when needed."""

import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from _path import EXAMPLE
from acave_devices import catalog
from acave_devices.apply import apply_proposed
from acave_devices.config import parse, render


class ApplyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.proposed, self.target, self.result = d / "devices.toml.proposed", d / "etc/devices.toml", d / "apply.json"
        self.rules, self.env = d / "udev/99-zz-acave.rules", d / "etc/indi.env"
        self.cmds = []

    def tearDown(self):
        self.tmp.cleanup()

    def apply(self):
        return apply_proposed(self.proposed, self.target, self.result, self.rules, self.env,
                              run=lambda cmd, check: self.cmds.append(" ".join(cmd)))

    def test_installs_and_restarts_indi_only_when_drivers_change(self):
        self.proposed.write_text(EXAMPLE.read_text())
        out = self.apply()
        self.assertTrue(out["ok"], out)
        self.assertEqual(self.target.read_text(), EXAMPLE.read_text())
        self.assertIn("indi_svbony_powerbox indi_asi_ccd", self.env.read_text())
        self.assertIn('SYMLINK+="zwo-mount"', self.rules.read_text())
        self.assertIn("systemctl restart acave-indi.service", self.cmds)
        self.assertIn("systemctl --no-block restart acave-api.service", self.cmds)   # the web app reads it again
        self.assertTrue(out["api_restarted"])
        self.assertFalse(self.proposed.exists())
        self.assertTrue(json.loads(self.result.read_text())["ok"])
        # the same drivers again (another camera prefix): no INDI restart, the old file kept as .bak
        cfg = parse(tomllib.loads(EXAMPLE.read_text()))
        cfg.devices[0].prefixes = ["ZWO CCD ASI2600"]
        self.proposed.write_text(render(cfg))
        self.cmds.clear()
        self.assertFalse(self.apply()["indi_restarted"])
        self.assertNotIn("systemctl restart acave-indi.service", self.cmds)
        self.assertIn("systemctl restart acave-devices.service", self.cmds)
        self.assertIn("ZWO CCD ASI2600", self.target.read_text())
        self.assertEqual((self.target.parent / "devices.toml.bak").read_text(), EXAMPLE.read_text())

    def test_a_bad_proposal_changes_nothing(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_text("keep me\n")
        self.proposed.write_text('[[device]]\nrole = "mount"\ndriver = "rm -rf /"\nprefixes = ["x"]\n')
        out = self.apply()
        self.assertFalse(out["ok"])
        self.assertIn("driver must be an indi_* executable", out["error"])
        self.assertEqual(self.target.read_text(), "keep me\n")
        self.assertEqual(self.cmds, [])
        self.assertFalse(self.proposed.exists())


class CatalogTests(unittest.TestCase):
    def test_installed_drivers_by_group(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "drivers.xml").write_text(
                '<driversList><devGroup group="Telescopes"><device label="ZWO AM5" manufacturer="ZWO">'
                '<driver name="ZWO AM5">indi_lx200am5</driver></device>'
                '<device label="Gone" manufacturer="X"><driver name="Gone">indi_gone</driver></device></devGroup>'
                '<devGroup group="CCDs"><device label="ZWO CCD" manufacturer="ZWO"><driver name="ZWO CCD">'
                'indi_asi_ccd</driver></device></devGroup></driversList>')
            Path(d, "broken.xml").write_text("<driversList>")
            got = catalog.load(Path(d), installed=lambda exe: exe != "indi_gone")
        self.assertEqual([(g["group"], g["label"], g["driver"]) for g in got],
                         [("CCDs", "ZWO CCD", "indi_asi_ccd"), ("Telescopes", "ZWO AM5", "indi_lx200am5")])
        self.assertEqual(got[0]["roles"], ["main_camera", "guide_camera"])


if __name__ == "__main__":
    unittest.main()
