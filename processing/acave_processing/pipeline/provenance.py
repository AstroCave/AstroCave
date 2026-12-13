"""A finished picture's provenance sidecar.

Written next to the final TIF as <final name>.provenance.json, uploaded to the Gallery beside it and kept on the NAS
with the working files, so "Sign for release" (a separate module, run only after the user approves the picture) is
filled in from what processing actually did: the user types only the title.

What it holds: the target and its position (RA/Dec, degrees, as used for the plate solve); the first and the last
light actually stacked (after grading), with their DATE-OBS in UTC and their file names (the first frame's moment is
the serial's stardate); frames, exposure and total integration; filter, gain, offset, camera, telescope; the XISF
master and the final TIF; the NAS folder they are kept in; the finish used. A value that is not known is left out and
named, with why, in "missing" (a design rule: every file auditable, no placeholders). No host imports."""
from __future__ import annotations

import json
import time
from pathlib import Path

SIDECAR = ".provenance.json"


def sidecar_path(final_tif: Path) -> Path:
    final_tif = Path(final_tif)
    return final_tif.with_name(final_tif.stem + SIDECAR)


def _utc(v) -> str:
    """A FITS DATE-OBS as ISO UTC ('2026-02-09T02:56:56Z'), or '' when it cannot be read."""
    s = str(v or "").strip()
    if not s:
        return ""
    s = s.replace(" ", "T").rstrip("Z")
    try:
        from datetime import datetime  # noqa: PLC0415
        t = datetime.fromisoformat(s)
    except ValueError:
        return ""
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def frames_span(lights: list) -> dict:
    """First and last DATE-OBS of the stacked lights, the files they came from, and what the headers agree on."""
    from astropy.io import fits  # noqa: PLC0415
    rows = []
    for p in lights:
        try:
            h = fits.getheader(p)
        except OSError:
            continue
        t = _utc(h.get("DATE-OBS"))
        if t:
            rows.append((t, Path(p).name, h))
    out: dict = {"frames_used": len(lights)}
    if not rows:
        return out
    rows.sort(key=lambda r: r[0])
    out.update(first_frame_utc=rows[0][0], first_frame_file=rows[0][1],
               last_frame_utc=rows[-1][0], last_frame_file=rows[-1][1])
    h0 = rows[0][2]
    exps = [float(r[2]["EXPTIME"]) for r in rows if r[2].get("EXPTIME") is not None]
    if exps:
        out["integration_s"] = round(sum(exps), 1)
        if len(set(exps)) == 1:
            out["exposure_s"] = exps[0]
    for key, name in (("FILTER", "filter"), ("GAIN", "gain"), ("OFFSET", "offset"), ("INSTRUME", "camera"),
                      ("TELESCOP", "telescope"), ("FOCALLEN", "focal_mm")):
        vals = {str(r[2].get(key)) for r in rows if r[2].get(key) is not None}
        if len(vals) == 1:
            v = h0.get(key)
            out[name] = v if isinstance(v, (int, float)) else str(v)
    return out


WANTED = ("target", "ra_deg", "dec_deg", "first_frame_utc", "last_frame_utc", "frames_used", "integration_s",
          "master_xisf", "final_tif")


def build(target: str, lights: list, ra_deg=None, dec_deg=None, master_xisf: str = "", final_tif: str = "",
          nas_folder: str = "", finish: str = "", preset: str = "", palette: str = "", companion: str = "",
          extra: dict | None = None) -> dict:
    d: dict = {"kind": "astrocave-provenance", "version": 1, "target": target,
               "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if ra_deg is not None and dec_deg is not None:
        d["ra_deg"], d["dec_deg"] = round(float(ra_deg), 6), round(float(dec_deg), 6)
    d.update(frames_span(lights))
    for k, v in (("master_xisf", master_xisf), ("final_tif", final_tif), ("nas_folder", nas_folder),
                 ("finish", finish), ("preset", preset), ("palette", palette), ("companion", companion)):
        if v:
            d[k] = v
    d.update(extra or {})
    why = {"ra_deg": "no position was given to the plate solve", "dec_deg": "no position was given to the plate solve",
           "first_frame_utc": "the stacked lights carry no readable DATE-OBS",
           "last_frame_utc": "the stacked lights carry no readable DATE-OBS",
           "integration_s": "the stacked lights carry no EXPTIME", "master_xisf": "no stacked master was found",
           "final_tif": "no final picture"}
    d["missing"] = [{"field": k, "why": why.get(k, "not known")} for k in WANTED if k not in d or d[k] in ("", None)]
    return d


def write(final_tif: Path, data: dict) -> Path:
    p = sidecar_path(final_tif)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(p)
    return p
