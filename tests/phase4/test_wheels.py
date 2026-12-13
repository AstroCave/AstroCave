"""The compiled sgp4 wheels shipped for the satellite worker (phase4/wheels)."""
import hashlib
import unittest
import zipfile
from pathlib import Path

WHEELS = Path(__file__).resolve().parents[2] / "phase4" / "wheels"


class Wheels(unittest.TestCase):
    def test_hashes_match_and_both_machines_are_covered(self):
        sums = dict(reversed(line.split()) for line in (WHEELS / "SHA256SUMS").read_text().splitlines() if line)
        wheels = sorted(p.name for p in WHEELS.glob("*.whl"))
        self.assertEqual(sorted(sums), wheels)
        self.assertTrue(any("x86_64" in w for w in wheels) and any("aarch64" in w for w in wheels))
        for w in wheels:
            self.assertEqual(hashlib.sha256((WHEELS / w).read_bytes()).hexdigest(), sums[w], w)

    def test_each_holds_the_compiled_library_and_its_licence(self):
        for w in WHEELS.glob("*.whl"):
            names = zipfile.ZipFile(w).namelist()
            self.assertTrue(any(n.startswith("sgp4/vallado_cpp") and n.endswith(".so") for n in names), w.name)
            self.assertTrue(any(n.endswith("licenses/LICENSE") for n in names), w.name)


if __name__ == "__main__":
    unittest.main()
