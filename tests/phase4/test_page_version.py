"""The page and the server carry the same version (a release once went out with the page still saying the old version,
and every page reloaded itself forever: "AstroCave was updated: reloading the page...")."""
import re
import unittest
from pathlib import Path

import _path  # noqa: F401

ROOT = Path(__file__).resolve().parents[2] / "phase4" / "acave_api"


class PageVersionTests(unittest.TestCase):
    def test_page_and_server_versions_match(self):
        server = re.search(r'^VERSION = "([^"]+)"', (ROOT / "app.py").read_text(), re.M).group(1)
        page = re.search(r"^const PAGE_VERSION = '([^']+)';", (ROOT / "static" / "index.html").read_text(), re.M).group(1)
        self.assertEqual(page, server, "bump PAGE_VERSION in static/index.html with VERSION in app.py")


if __name__ == "__main__":
    unittest.main()
