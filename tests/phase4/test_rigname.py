"""The rig's own name: set on the page, kept, and covered by the HTTPS certificate (acave-tls)."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.rigname import RigName

ACAVE_TLS = Path(__file__).resolve().parents[2] / "phase4" / "tls" / "acave-tls"


class Names(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = RigName(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_name_and_domain_are_kept_and_listed_for_the_certificate(self):
        self.assertEqual(self.r.get(), {"alias": "", "domain": "", "names": []})
        got = self.r.set("Pier1", "home.arpa.")
        self.assertEqual(got["names"], ["pier1", "pier1.home.arpa"])
        self.assertEqual(self.r.names_file.read_text(), "pier1\npier1.home.arpa\n")
        self.assertEqual(RigName(Path(self.tmp.name)).get()["alias"], "pier1")   # kept

    def test_the_certificate_list_is_rewritten_only_on_a_change(self):
        self.r.set("pier2", "home.arpa")
        t = self.r.names_file.stat().st_mtime_ns
        self.r.set("pier2", "home.arpa")
        self.assertEqual(self.r.names_file.stat().st_mtime_ns, t)   # no new certificate, no page restart

    def test_bad_names_are_refused(self):
        for alias, domain in (("west obs", ""), ("-west", ""), ("a" * 40, ""), ("pier1", "home..arpa"),
                              ("", "home.arpa"), ("west;rm", ""), ("pier1", "home.arpa\nevil")):
            with self.assertRaises(ValueError, msg=(alias, domain)):
                self.r.set(alias, domain)

    def test_no_name_clears_it(self):
        self.r.set("roof1", "home.arpa")
        self.assertEqual(self.r.set("", "")["names"], [])
        self.assertEqual(self.r.names_file.read_text(), "")


@unittest.skipIf(shutil.which("openssl") is None, "no openssl")
class Certificate(unittest.TestCase):
    """acave-tls takes the names file's plain host names only (the page's user writes it, root reads it)."""

    def run_tls(self, names: str) -> str:
        with tempfile.TemporaryDirectory() as d:
            nf = Path(d) / "tls-names"
            nf.write_text(names)
            env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin", "ACAVE_TLS_DIR": str(Path(d) / "tls"),
                   "ACAVE_TLS_NAMES": str(nf), "ACAVE_TLS_GROUP": __import__("grp").getgrgid(__import__("os").getgid()).gr_name}
            r = subprocess.run(["bash", str(ACAVE_TLS), "ensure"], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            return (Path(d) / "tls" / "server.names").read_text()

    def test_the_name_joins_the_certificate(self):
        covers = self.run_tls("pier1\npier1.home.arpa\n").split()
        self.assertIn("DNS:pier1", covers)
        self.assertIn("DNS:pier1.home.arpa", covers)

    def test_anything_but_a_host_name_is_left_out(self):
        covers = self.run_tls("ok-name\nIP:1.2.3.4\nbad name\n*.wild\nx,DNS:evil\n").split()
        self.assertIn("DNS:ok-name", covers)
        self.assertFalse([c for c in covers if "evil" in c or "wild" in c or c == "IP:1.2.3.4" or "bad" in c])


if __name__ == "__main__":
    unittest.main()
