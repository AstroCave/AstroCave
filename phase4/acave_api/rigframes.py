"""The rig's own frames for the processing computer, read-only.

When the archive storage is unavailable, the rig's copies to it stop, so new nights are only on the rig's data drive.
The Transients search on the processing computer fetches a target's frames from here (list, then each file) into a
cache of its own, with the darks that match them. Only <data>/Autorun/Light and <data>/Autorun/Dark are served,
only .fit/.fits files, every path checked to stay inside them (no "..", no link leading out). Nothing is changed.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

TOPS = ("Light", "Dark")
EXTS = (".fit", ".fits")
# rig files may be kept losslessly compressed (squeeze.py, built beside this): a frame is then listed
# under its original name and read back through squeeze.open_original; a plain file is read as it is
PACKED = (".zst", ".fz", ".gz", ".xz")


def original_name(name: str) -> str:
    """Light_x.fit.zst -> Light_x.fit (a plain name is its own)."""
    for ext in PACKED:
        if name.lower().endswith(ext) and name[: -len(ext)].lower().endswith(EXTS):
            return name[: -len(ext)]
    return name


def _squeeze():
    try:
        from . import squeeze  # noqa: PLC0415
        return squeeze if hasattr(squeeze, "open_original") else None
    except ImportError:
        return None


def open_original(p: Path):
    """A readable binary file of the frame's original bytes: through squeeze when it is there (it knows compressed
    files and its manifest), else the plain file. Never writes."""
    sq = _squeeze()
    if sq is not None:
        got = sq.open_original(p)
        if isinstance(got, (bytes, bytearray, memoryview)):
            import io  # noqa: PLC0415
            return io.BytesIO(bytes(got))
        return got
    if p.name != original_name(p.name):
        raise FileNotFoundError(f"{p.name}: compressed, and this rig cannot unpack it (no squeeze module)")
    return open(p, "rb")


def original_size(p: Path) -> int:
    """The original byte count (what the processing computer checks a copy against)."""
    if p.name == original_name(p.name) and _squeeze() is None:
        return p.stat().st_size
    sq = _squeeze()
    if sq is not None and hasattr(sq, "original_size"):
        try:
            return int(sq.original_size(p))
        except Exception:  # noqa: BLE001 - counted instead
            pass
    if p.name == original_name(p.name):
        return p.stat().st_size
    n = 0
    with open_original(p) as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                return n
            n += len(b)
_SETUP = re.compile(r"_(\d+(?:\.\d+)?)s_Bin(\d+)_(?:.*_)?([A-Za-z0-9]+)_gain(\d+)_")


def name_variants(target: str) -> set[str]:
    """As acave_transients.frames.name_variants: "M 106" and "M106" are one object (kept here: no numpy on this side)."""
    t = target.strip()
    m = re.match(r"^(M|NGC|IC|Sh2-|SH2-|C|B|Abell|LDN|LBN|vdB|UGC|PGC)\s*(\d.*)$", t, re.I)
    return {t, f"{m.group(1)}{m.group(2)}", f"{m.group(1)} {m.group(2)}"} if m else {t}


def setup_of(name: str) -> tuple | None:
    """(exposure s, binning, camera, gain) from a frame's file name, for matching darks to lights; None if not named so.
    Light_M 74_60s_Bin1_UVIR_2600MC_gain100_... and Dark_Calibration_60s_Bin1_2600MC_gain100_... give one setup."""
    m = _SETUP.search(name)
    return (float(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))) if m else None


def is_target_frame(name: str, target: str) -> bool:
    name = original_name(name)
    return name.lower().endswith(EXTS) and any(name.startswith(f"{k}_{n}_") for k in ("Light", "Preview")
                                               for n in name_variants(target))


def listing(data_dir: Path, target: str) -> dict:
    """The target's frames under Autorun/Light (any folder below it) and the darks of the same setups."""
    target = str(target or "").strip()
    if not target or len(target) > 120 or "/" in target or "\0" in target:
        raise ValueError("needs a target name (as in the frame files, e.g. M 74)")
    root = Path(data_dir) / "Autorun"
    files, setups = [], set()
    light = root / "Light"
    if light.is_dir():
        for dp, _, fn in os.walk(light):
            for f in fn:
                if is_target_frame(f, target):
                    p = Path(dp) / f
                    try:
                        st, size = p.stat(), original_size(p)
                    except OSError:
                        continue
                    rel = p.relative_to(root).parent / original_name(f)
                    files.append({"path": rel.as_posix(), "size": size, "mtime": int(st.st_mtime)})
                    s = setup_of(f)
                    if s:
                        setups.add(s)
    darks = []
    dark = root / "Dark"
    if setups and dark.is_dir():
        for p in sorted(dark.iterdir()):
            if p.is_file() and original_name(p.name).lower().endswith(EXTS) and setup_of(p.name) in setups:
                try:
                    st, size = p.stat(), original_size(p)
                except OSError:
                    continue
                darks.append({"path": "Dark/" + original_name(p.name), "size": size, "mtime": int(st.st_mtime)})
    # a frame kept both plain and compressed is listed once
    files = list({f["path"]: f for f in files}.values())
    darks = list({d["path"]: d for d in darks}.values())
    return {"target": target, "files": sorted(files, key=lambda x: x["path"]), "darks": darks}


def resolve(data_dir: Path, rel: str) -> Path:
    """The file a listed path names, checked: under Autorun/Light or Autorun/Dark, a FITS file, there. ValueError if
    the path is not allowed, FileNotFoundError if it is not there."""
    rel = str(rel or "")
    parts = rel.split("/")
    if not rel or "\0" in rel or "\\" in rel or rel.startswith("/") or parts[0] not in TOPS \
            or any(p in ("", ".", "..") for p in parts) or not rel.lower().endswith(EXTS):
        raise ValueError("only frames under Autorun/Light or Autorun/Dark")
    root = (Path(data_dir) / "Autorun").resolve()
    p = (root / rel).resolve()
    top = (root / parts[0]).resolve()
    if not p.is_relative_to(top):
        raise ValueError("only frames under Autorun/Light or Autorun/Dark")
    if p.is_file():
        return p
    for ext in PACKED:   # listed under its original name, kept compressed
        q = p.with_name(p.name + ext)
        if q.is_file() and q.resolve().is_relative_to(top):
            return q.resolve()
    raise FileNotFoundError(rel)
