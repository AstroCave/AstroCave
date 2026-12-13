"""Sign for release, asked from the rig's Gallery (signing is a plug-in module run only after the user approves the
picture).

The service claims a request the user made on the Gallery (POST /api/sign/claim), downloads the approved TIF and its
provenance sidecar, and stages them here as a prefilled request: the picture, the XISF master (when the NAS copy is
reachable), RA/Dec and the first frame's DATE-OBS (the serial's stardate) from the provenance. The Sign for release
page (sign_page.py) lists the staged requests; the user types the title, checks the dry run and confirms there. Its
outcome (the serial, or "not signed") is reported back to the rig, which shows it in the Gallery.

Nothing here signs, allocates a serial or touches the catalog: only signing.Signer does that, on the user's confirm.
"""
from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath

from . import config

STAGE_DIR = "Sign for release"


def stage_root() -> Path:
    return config.default_work_dir() / STAGE_DIR


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# nothing to fill in by hand: the title is filled in
# from the object's name and, when it has one, its common name (editable on the page); never a place name
COMMON_NAMES = {
    "M 1": "Crab Nebula", "M 8": "Lagoon Nebula", "M 13": "Great Hercules Cluster", "M 16": "Eagle Nebula",
    "M 17": "Omega Nebula", "M 20": "Trifid Nebula", "M 27": "Dumbbell Nebula", "M 31": "Andromeda Galaxy",
    "M 33": "Triangulum Galaxy", "M 42": "Orion Nebula", "M 45": "Pleiades", "M 51": "Whirlpool Galaxy",
    "M 57": "Ring Nebula", "M 63": "Sunflower Galaxy", "M 64": "Black Eye Galaxy", "M 81": "Bode's Galaxy",
    "M 82": "Cigar Galaxy", "M 94": "Croc's Eye Galaxy", "M 97": "Owl Nebula", "M 101": "Pinwheel Galaxy",
    "M 104": "Sombrero Galaxy", "M 106": "Spiral Galaxy M 106", "NGC 281": "Pacman Nebula",
    "NGC 891": "Edge-on Galaxy NGC 891", "NGC 2244": "Rosette Nebula", "NGC 2264": "Cone and Christmas Tree",
    "NGC 6960": "Western Veil Nebula", "NGC 6992": "Eastern Veil Nebula", "NGC 7000": "North America Nebula",
    "NGC 7293": "Helix Nebula", "NGC 7331": "Deer Lick Galaxy", "NGC 7635": "Bubble Nebula",
    "IC 1396": "Elephant's Trunk Nebula", "IC 1805": "Heart Nebula", "IC 1848": "Soul Nebula",
    "IC 405": "Flaming Star Nebula", "IC 434": "Horsehead Nebula", "SH2-229": "Flaming Star Nebula",
}


def auto_title(obj: str) -> str:
    """"M 31" -> "M 31 Andromeda Galaxy"; an unknown object keeps its own name."""
    import re  # noqa: PLC0415
    o = re.sub(r"\s+", " ", str(obj or "")).strip()
    m = re.match(r"^(M|NGC|IC|SH2-)\s*(\d+)", o, re.I)
    key = f"{m.group(1).upper()} {m.group(2)}".replace("SH2- ", "SH2-") if m else o
    name = COMMON_NAMES.get(key, "")
    return f"{key} {name}".strip() if name and name not in o else o


def stage(rig, req: dict, config_home: str, root: Path | None = None) -> dict:
    """Download the request's TIF and sidecar into <root>/<id>/ and write its request.json (the prefilled request)."""
    d = (root or stage_root()) / req["id"]
    d.mkdir(parents=True, exist_ok=True)
    name = PurePosixPath(req["path"]).name
    image = d / name
    if not image.is_file():
        rig.get_file(req["path"], image)
    prov: dict = {}
    if req.get("sidecar"):
        side = d / PurePosixPath(req["sidecar"]).name
        try:
            if not side.is_file():
                rig.get_file(req["sidecar"], side)
            prov = json.loads(side.read_text())
        except Exception as exc:  # noqa: BLE001 - the page then asks for what is missing
            prov = {"error": f"the provenance could not be read: {exc}"}
    xisf = ""
    if prov.get("nas_folder") and prov.get("master_xisf"):
        cand = Path(prov["nas_folder"]) / prov["master_xisf"]
        if cand.is_file():
            xisf = str(cand)
    entry = {"id": req["id"], "rig_url": rig.url, "config_home": config_home, "path": req["path"],
             "object": req.get("object", ""), "title": str(prov.get("title") or auto_title(req.get("object", "")))[:120],
             "image": str(image), "xisf": xisf,
             "ra": "" if prov.get("ra_deg") is None else f"{prov['ra_deg']:.6f}",
             "dec": "" if prov.get("dec_deg") is None else f"{prov['dec_deg']:+.6f}",
             "date_obs": prov.get("first_frame_utc", ""), "provenance": prov,
             "inherited": bool(req.get("sidecar_inherited")), "note": req.get("note", ""),
             "state": "staged", "staged_utc": _utc()}
    (d / "request.json").write_text(json.dumps(entry, indent=1))
    return entry


def pending(root: Path | None = None) -> list[dict]:
    out = []
    for f in sorted((root or stage_root()).glob("*/request.json")):
        try:
            e = json.loads(f.read_text())
        except ValueError:
            continue
        if e.get("state") == "staged":
            e.setdefault("title", auto_title(e.get("object", "")))   # staged before titles were filled in
            out.append(e)
    return out


def _entry(pid: str, root: Path | None = None) -> tuple[dict, Path]:
    f = (root or stage_root()) / pid / "request.json"
    return json.loads(f.read_text()), f


def _rig_of(e: dict, rig_factory=None):
    if rig_factory is not None:
        return rig_factory(e)
    from .rig import Rig  # noqa: PLC0415
    home = Path(e["config_home"])
    cfg = json.loads((home / "config.json").read_text()) if (home / "config.json").is_file() else {}
    return Rig(e["rig_url"], cfg.get("key", ""))


def signed_entries(ids: list[str] | None = None, root: Path | None = None) -> list[dict]:
    """The staged requests that were signed (all, or the ids given), oldest first."""
    out = []
    for f in sorted((root or stage_root()).glob("*/request.json")):
        try:
            e = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if e.get("state") == "signed" and (not ids or e.get("id") in ids):
            out.append(e)
    return sorted(out, key=lambda e: e.get("finished_utc", ""))


def send_signed(pid: str, signed_tif: str | Path, root: Path | None = None, rig_factory=None) -> dict:
    """The signed release copy, with its drawn signature line and
    star marks, goes back to the rig (Objects/<object>/RELEASE_ASO/) with its provenance, and becomes the copy the
    publish queue hands out. The rig's picture is never written."""
    e, f = _entry(pid, root)
    tif = Path(signed_tif)
    if not tif.is_file() or not tif.name.endswith("_signed.tif"):
        raise ValueError(f"not a signed release copy: {tif}")
    rig_stem = PurePosixPath(e["path"]).stem
    if tif.name != Path(e["image"]).stem + "_signed.tif":
        raise ValueError(f"{tif.name} is not the signed copy of {Path(e['local']).name}")
    rig = _rig_of(e, rig_factory)
    prov = tif.with_name(tif.stem + "_provenance.json")
    if prov.is_file():   # the rig's sidecar naming, so the Gallery and the publish queue find it
        rig.put_sign_file(pid, rig_stem + "_signed.provenance.json", prov.read_bytes())
    sent = rig.put_sign_file(pid, rig_stem + "_signed.tif", tif.read_bytes())
    res = rig.api(f"/api/sign/requests/{pid}/attach", {"signed": sent["file"]})
    e.update(signed_on_rig=sent["file"], signed_sent_utc=_utc())
    f.write_text(json.dumps(e, indent=1))
    return res


def is_resign(pid: str, root: Path | None = None) -> bool:
    """A picture signed before and staged again (its old release moved aside): same serial, and the rig
    already has it as signed, so only the new signed copy goes back, not a second finish."""
    try:
        return bool(_entry(pid, root)[0].get("resign"))
    except (OSError, ValueError, KeyError):
        return False


def mark_resigned(pid: str, serial: str, root: Path | None = None) -> None:
    e, f = _entry(pid, root)
    e.update(state="signed", serial=serial or e.get("serial", ""), finished_utc=_utc(), resign=False,
             resigned_utc=_utc())
    f.write_text(json.dumps(e, indent=1))


def report(pid: str, ok: bool, serial: str = "", files: list | None = None, message: str = "",
           root: Path | None = None, rig_factory=None) -> dict:
    """The outcome back to the rig (with the key of the companion that staged it) and in the request's own file."""
    e, f = _entry(pid, root)
    rig = _rig_of(e, rig_factory)
    res = rig.api(f"/api/sign/requests/{pid}/finish",
                  {"ok": bool(ok), "serial": serial, "files": files or [], "message": message})
    e.update(state="signed" if ok else "dismissed", finished_utc=_utc(), serial=serial)
    f.write_text(json.dumps(e, indent=1))
    return res
