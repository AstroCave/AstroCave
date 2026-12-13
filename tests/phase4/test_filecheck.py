"""A reset mid-install can leave zero-filled files and acave-api crash-looping on
"source code string cannot contain null bytes". phase4/update/acave-filecheck catches them before and after the copy."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "phase4" / "update" / "acave-filecheck"


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


class FileCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.pkg = self.tmp / "acave_api"
        (self.pkg / "static").mkdir(parents=True)
        (self.pkg / "__init__.py").write_text("")
        (self.pkg / "app.py").write_text("VERSION = '1'\n")
        (self.pkg / "static" / "index.html").write_text("<p>hi</p>")
        (self.pkg / "data.bin").write_bytes(b"\x00\x01")      # binary data is not checked

    def test_a_clean_package_passes(self):
        r = run("bad", str(self.pkg))
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_zero_filled_python_is_found(self):
        (self.pkg / "app.py").write_bytes(b"\x00" * 4096)
        r = run("bad", str(self.pkg))
        self.assertEqual(r.returncode, 1)
        self.assertIn("app.py: NUL bytes", r.stdout)

    def test_zero_filled_page_is_found(self):
        (self.pkg / "static" / "index.html").write_bytes(b"<p>" + b"\x00" * 10)
        self.assertIn("index.html: NUL bytes", run("bad", str(self.pkg)).stdout)

    def test_an_empty_module_is_found_but_not_an_empty_init(self):
        (self.pkg / "weather.py").write_text("")
        r = run("bad", str(self.pkg))
        self.assertIn("weather.py: empty", r.stdout)
        self.assertNotIn("__init__.py", r.stdout)

    def test_the_installed_copy_must_match_the_package(self):
        dst = self.tmp / "installed"
        import shutil
        shutil.copytree(self.pkg, dst)
        (dst / "__pycache__").mkdir()
        (dst / "__pycache__" / "x.pyc").write_bytes(b"\x00")   # caches are not compared
        self.assertEqual(run("same", str(self.pkg), str(dst)).returncode, 0)
        (dst / "app.py").write_bytes(b"\x00" * 14)
        os.remove(dst / "static" / "index.html")
        r = run("same", str(self.pkg), str(dst))
        self.assertEqual(r.returncode, 1)
        self.assertIn("app.py: differs", r.stdout)
        self.assertIn("index.html: missing", r.stdout)

    def test_usage(self):
        self.assertEqual(run().returncode, 2)


if __name__ == "__main__":
    unittest.main()
