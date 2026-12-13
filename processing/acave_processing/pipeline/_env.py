"""What the companion hands every pipeline step: the rig, this computer's key, PixInsight, the rendered
PixInsight scripts, the working folder, and the optional Gaia catalogue and NAS folder. The steps read these
instead of fixed paths, so they run on any processing computer."""
import os
import urllib.request
from pathlib import Path

RIG_URL = os.environ.get("ACAVE_URL", "").rstrip("/")
TOKEN = os.environ.get("ACAVE_TOKEN", "")
PI = os.environ.get("ACAVE_PI", "")
SCRIPTS = Path(os.environ.get("ACAVE_PI_SCRIPTS", "."))
WORK = Path(os.environ.get("ACAVE_WORK", ".")).expanduser()
GAIA = os.environ.get("ACAVE_GAIA", "")
NAS_DIR = os.environ.get("ACAVE_NAS_DIR", "")           # the NAS share here (holds Autorun/): frames
NAS_WORK = os.environ.get("ACAVE_NAS_WORK", "")         # where working files go when the computer is set to NAS
DESTINATION = os.environ.get("ACAVE_DESTINATION", "gallery")     # gallery | nas | both
KEEP_WORK = os.environ.get("ACAVE_KEEP_WORK", "") == "1"


def headers() -> dict:
    return {"Authorization": "Bearer " + TOKEN} if TOKEN else {}


def urlopen(url, timeout=60):
    """urllib's urlopen with this computer's key (a Request keeps its own headers and gets the key added)."""
    req = url if isinstance(url, urllib.request.Request) else urllib.request.Request(url)
    for k, v in headers().items():
        req.add_header(k, v)
    return urllib.request.urlopen(req, timeout=timeout)
