"""One report for the rig: proposals, findings and the newest pictures, each picture with its full path
on this computer, its NAS folder and its Gallery event, so a reviewer never has to guess where a picture is.

The rig keeps the latest report (/api/advisor); the assistant reads it there and explains it, and asks the user to
approve a proposal on a card. Paths are this computer's; the page shows them as file links.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import inventory, quality, watch


def _position(path: str) -> tuple:
    try:
        from astropy.io import fits  # noqa: PLC0415
        h = fits.getheader(path)
    except Exception:  # noqa: BLE001
        return None, None
    for kr, kd in (("RA", "DEC"), ("OBJCTRA", "OBJCTDEC")):
        if kr in h and kd in h:
            try:
                return float(h[kr]), float(h[kd])
            except (TypeError, ValueError):
                try:
                    from astropy.coordinates import SkyCoord  # noqa: PLC0415
                    import astropy.units as u  # noqa: PLC0415
                    c = SkyCoord(h[kr], h[kd], unit=(u.hourangle, u.deg))
                    return round(c.ra.deg, 5), round(c.dec.deg, 5)
                except Exception:  # noqa: BLE001
                    pass
    return None, None


def _link(p: str) -> dict:
    return {"path": p, "url": "file://" + p.replace(" ", "%20")}


def pictures(nas_work, days: float = 3, state: dict | None = None, check: bool = True, limit: int = 6) -> list[dict]:
    """The newest finished pictures (from their provenance), each with links and, where an older version of the same
    object exists, a measured comparison with it (cached by file and time, so a picture is measured once)."""
    if not nas_work or not Path(nas_work).is_dir():
        return []
    cache = (state or {}).setdefault("quality", {})
    now = time.time()
    found = []
    for p in Path(nas_work).glob("*/pixinsight/process/*.provenance.json"):
        if p.name.startswith("._"):
            continue
        try:
            d = json.loads(p.read_text())
            mt = p.stat().st_mtime
        except (OSError, ValueError):
            continue
        tif = p.with_name(str(d.get("final_tif") or ""))
        found.append((mt, d, tif, p))
    found.sort(key=lambda x: -x[0])
    out = []
    for mt, d, tif, p in found:
        if now - mt > days * 86400 or len(out) >= limit:
            break
        older = [x for x in found if inventory.onorm(x[1].get("target", "")) == inventory.onorm(d.get("target", ""))
                 and x[0] < mt and x[2].exists()]
        item = {"target": d.get("target"), "finish": d.get("finish"), "hours": round(float(d.get("integration_s") or 0) / 3600, 1),
                "frames": d.get("frames_used"), "picture": _link(str(tif)),
                "starless": _link(str(tif.with_name(tif.stem + "_starless.tif"))) if tif.with_name(tif.stem + "_starless.tif").exists() else None,
                "nas_folder": _link(str(p.parents[2])), "gallery_event": f"Objects/{d.get('target')}",
                "written_utc": d.get("written_utc")}
        if older and check and tif.exists():
            prev = older[0][2]
            key = f"{tif}|{int(mt)}|{prev}"
            if key not in cache:
                cache[key] = quality.compare(tif, prev)
            item["previous"] = _link(str(prev))
            item["compared"] = cache[key]
        out.append(item)
    return out


def build(cfg: dict, state_file: Path, failed: list | None = None, check_pictures: bool = True) -> dict:
    """cfg: {light_roots: [...], aliases: {}, nas_work, work_root, gains: [100], min_frames, floor_gb, stall_min}"""
    state_file = Path(state_file)
    state = {}
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text())
        except ValueError:
            state = {}
    frames = inventory.scan(cfg.get("light_roots") or [], cfg.get("aliases") or {})
    done = inventory.stacked(cfg.get("nas_work"))
    props = inventory.propose(frames, done, gains=tuple(cfg.get("gains") or (100,)),
                              min_frames=int(cfg.get("min_frames") or 8))
    for pr in props:   # the sky position for the plate solve, from the lights themselves
        pr["ra_deg"], pr["dec_deg"] = _position(pr["lights"][0]) if pr["lights"] else (None, None)
        pr["n_lights"] = len(pr["lights"])
    findings = watch.look(cfg.get("work_root") or Path.home(), cfg.get("nas_work"),
                          state_file.with_name("advisor-watch.json"), floor_gb=float(cfg.get("floor_gb") or 1300),
                          stall_min=float(cfg.get("stall_min") or 45), failed=failed)
    pics = pictures(cfg.get("nas_work"), state=state, check=check_pictures)
    state_file.write_text(json.dumps(state))
    return {"kind": "astrocave-advisor-report", "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "proposals": props, "findings": findings, "pictures": pics,
            "counts": {"frames": len(frames), "objects": len({inventory.onorm(f.obj) for f in frames})}}
