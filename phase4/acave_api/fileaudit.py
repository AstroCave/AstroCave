"""Every file AstroCave makes is auditable: a blank field in the data needs a valid reason, no exceptions.

Typical gaps: light frames with no FOCPOS (the camera driver is not linked to the focuser); Sun videos
(SER, written by INDI's recorder) said "Unknown Observer / Unknown Instrument / Unknown Telescope", and the SER format
has no place at all for exposure, gain, temperature, filter or site.

For each file kind there is a list of the standard fields. When a file is finished AstroCave
  1. fills every missing field it knows (``known``: the focuser, the site, the rig's names ...);
  2. writes, for each field still empty, its REASON: either a valid one ("not applicable: a dark frame does not
     point at the sky", "the SER format has no field for it: see the sidecar") or the plain fact of what did not
     answer ("the focuser did not answer"), which the audit counts as a fault to fix;
  3. leaves a record that can be read back: FITS cards (``AUDIT`` = ok / faults, one ``AUDITn`` per reason), and for
     a SER its header names plus a sidecar ``<file>.json`` with everything SER cannot hold.
``audit(path)`` reads any of them back: {"ok", "faults": {field: reason}, "reasons": {field: reason}}.

No host imports (fits.py only): usable by any program that writes these files.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

from . import fits

# The standard fields, per kind of frame (FITS keywords as common processing and AAVSO tools read them)
COMMON = ("IMAGETYP", "DATE-OBS", "EXPTIME", "INSTRUME", "XPIXSZ", "YPIXSZ", "XBINNING", "YBINNING", "GAIN",
          "OFFSET", "CCD-TEMP", "SWCREATE")
SKY = ("OBJECT", "TELESCOP", "FOCALLEN", "FILTER", "RA", "DEC", "OBJCTRA", "OBJCTDEC", "SITELAT", "SITELONG",
       "PIERSIDE", "FOCPOS", "FOCTEMP", "OBSERVER")
REQUIRED = {
    "light": COMMON + SKY,
    "flat": COMMON + ("TELESCOP", "FOCALLEN", "FILTER", "FOCPOS", "OBSERVER"),
    "dark": COMMON + ("OBSERVER",),
    "bias": COMMON + ("OBSERVER",),
}
# Valid reasons that need no fault: a field that does not apply to this kind of frame
NOT_APPLICABLE = {
    ("flat", "OBJECT"): "a flat frame is of a light panel or the twilight sky, not an object",
}
COLOUR_ONLY = ("BAYERPAT",)


def kind_of(imagetyp: object) -> str:
    t = str(imagetyp or "").lower()
    for k in ("light", "flat", "dark", "bias"):
        if k in t:
            return k
    return "light"


def _present(v: object) -> bool:
    if v is None:
        return False
    if isinstance(v, str):
        s = v.strip()
        return bool(s) and not s.lower().startswith("unknown")
    return True


def plan_fits(header: dict, known: dict, colour: bool | None = None) -> tuple[dict, dict, dict]:
    """(updates {key: (value, comment)}, valid reasons {key: why}, faults {key: why}) for a FITS header.
    ``known``: {key: value} AstroCave can fill, and {"_why": {key: reason}} for what it knows it cannot."""
    kind = kind_of(header.get("IMAGETYP") or known.get("IMAGETYP"))
    need = list(REQUIRED[kind])
    if colour or _present(header.get("BAYERPAT")):
        need += list(COLOUR_ONLY)
    why = dict(known.get("_why") or {})
    updates, reasons, faults = {}, {}, {}
    for key in need:
        if _present(header.get(key)):
            continue
        if _present(known.get(key)):
            updates[key] = (known[key], "filled by AstroCave (file audit)")
            continue
        if (kind, key) in NOT_APPLICABLE:
            reasons[key] = NOT_APPLICABLE[(kind, key)]
        elif key in why and why[key].startswith(("not applicable", "no ", "none ")):
            reasons[key] = why[key]
        else:
            faults[key] = why.get(key) or "AstroCave did not know it when the file was written"
    return updates, reasons, faults


def audit_cards(reasons: dict, faults: dict) -> dict:
    """The record written into the FITS header itself."""
    out = {"AUDIT": ("ok" if not faults else "FAULTS: " + ",".join(sorted(faults))[:58],
                     "file audit: every standard field filled or explained")}
    for i, (k, v) in enumerate(sorted({**reasons, **faults}.items()), 1):
        if i > 30:
            break
        tag = "FAULT" if k in faults else "N/A"
        out[f"AUDIT{i}"] = (f"{tag} {k}: {v}"[:68], "")
    return out


def finish_fits(path: Path, known: dict, colour: bool | None = None, extra: dict | None = None) -> dict:
    """Fill, explain and record, in place. ``extra``: other cards being written at the same time (one rewrite)."""
    head = fits.header(path)
    updates, reasons, faults = plan_fits(head, known, colour)
    fits.set_cards(path, {**(extra or {}), **updates, **audit_cards(reasons, faults)})
    return {"ok": not faults, "filled": sorted(updates), "reasons": reasons, "faults": faults}


# ------------------------------------------------------------------ SER (video)
SER_FIELDS = ("EXPTIME", "GAIN", "OFFSET", "CCD-TEMP", "FILTER", "TELESCOP", "FOCALLEN", "XPIXSZ", "FOCPOS",
              "INSTRUME", "OBSERVER", "SITELAT", "SITELONG", "DATE-OBS", "OBJECT")
_SER_TEXT = {"OBSERVER": (42, 82), "INSTRUME": (82, 122), "TELESCOP": (122, 162)}


def finish_ser(path: Path, known: dict) -> dict:
    """A SER: its three header names filled, and a sidecar <file>.json with every standard field SER cannot hold,
    each with its value or its reason."""
    path = Path(path)
    with open(path, "r+b") as f:
        head = bytearray(f.read(178))
        for key, (a, b) in _SER_TEXT.items():
            cur = head[a:b].rstrip(b"\0 ").decode("latin-1", "replace")
            if not _present(cur) and _present(known.get(key)):
                head[a:b] = str(known[key]).encode("latin-1", "replace")[: b - a].ljust(b - a, b"\0")
        f.seek(0)
        f.write(bytes(head))
    names = {k: head[a:b].rstrip(b"\0 ").decode("latin-1", "replace") for k, (a, b) in _SER_TEXT.items()}
    why = dict(known.get("_why") or {})
    fields, reasons, faults = {}, {}, {}
    for key in SER_FIELDS:
        v = names.get(key) if key in names and _present(names.get(key)) else known.get(key)
        if _present(v):
            fields[key] = v
        elif key in why and why[key].startswith(("not applicable", "no ", "none ")):
            reasons[key] = why[key]
        else:
            faults[key] = why.get(key) or "AstroCave did not know it when the file was written"
    frames = struct.unpack("<i", bytes(head[38:42]))[0]
    side = {"file": path.name, "format": "SER", "frames": frames,
            "note": "SER has no fields for these: they are kept here, written by AstroCave when the recording ended",
            "fields": fields, "reasons": reasons, "faults": faults,
            "audit": "ok" if not faults else "FAULTS: " + ", ".join(sorted(faults)),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    sidecar = path.with_name(path.name + ".json")
    old = {}
    try:
        old = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        pass
    sidecar.write_text(json.dumps({**old, **side}, indent=1, default=str) + "\n")
    return {"ok": not faults, "fields": sorted(fields), "reasons": reasons, "faults": faults}


# ------------------------------------------------------------------ reading back
def audit(path: Path) -> dict:
    """Any file: what its audit record says (and, for a FITS without one, what is missing now)."""
    path = Path(path)
    from .squeeze import original_name  # noqa: PLC0415 - a file kept compressed is audited as itself
    orig = path.with_name(original_name(path.name))
    if orig.suffix.lower() in (".fit", ".fits", ".fts"):
        h = fits.header(path)
        if "AUDIT" in h:
            notes = [str(v) for k, v in h.items() if k.startswith("AUDIT") and k != "AUDIT"]
            faults = {n.split(":", 1)[0].split(" ", 1)[1]: n.split(":", 1)[1].strip() for n in notes
                      if n.startswith("FAULT ")}
            reasons = {n.split(":", 1)[0].split(" ", 1)[1]: n.split(":", 1)[1].strip() for n in notes
                       if n.startswith("N/A ")}
            return {"file": orig.name, "recorded": True, "ok": not faults, "faults": faults, "reasons": reasons}
        _, reasons, faults = plan_fits(h, {})
        return {"file": orig.name, "recorded": False, "ok": False,
                "faults": faults or {"AUDIT": "no audit record (written before the file audit)"}, "reasons": reasons}
    if orig.suffix.lower() == ".ser":
        try:
            side = json.loads(orig.with_name(orig.name + ".json").read_text())
        except (OSError, ValueError):
            return {"file": orig.name, "recorded": False, "ok": False,
                    "faults": {"sidecar": "no audit sidecar (written before the file audit)"}, "reasons": {}}
        return {"file": orig.name, "recorded": True, "ok": not side.get("faults"), "faults": side.get("faults") or {},
                "reasons": side.get("reasons") or {}}
    return {"file": orig.name, "recorded": False, "ok": False, "faults": {"kind": "no audit rules for this kind of file"},
            "reasons": {}}


def audit_folder(folder: Path, since: float = 0.0, limit: int = 5000) -> dict:
    """Every FITS and SER under ``folder`` (newer than ``since``): counts, and each file with a fault."""
    out = {"files": 0, "ok": 0, "unrecorded": 0, "faults": {}}
    seen = 0
    from .squeeze import original_name  # noqa: PLC0415
    for p in sorted(Path(folder).rglob("*")):
        if Path(original_name(p.name)).suffix.lower() not in (".fit", ".fits", ".fts", ".ser") or not p.is_file():
            continue
        try:
            if p.stat().st_mtime < since:
                continue
            a = audit(p)
        except (OSError, ValueError) as exc:
            a = {"ok": False, "recorded": False, "faults": {"read": str(exc)[:120]}}
        out["files"] += 1
        seen += 1
        if a["ok"]:
            out["ok"] += 1
        else:
            if not a.get("recorded"):
                out["unrecorded"] += 1
            out["faults"][str(p.relative_to(folder))] = a["faults"]
        if seen >= limit:
            break
    return out
