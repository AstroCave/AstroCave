"""The rig's own Sun / H-alpha / Moon stacks, made here when the rig chose this computer (the rig's
wherestack.py decides: better detail here, or clearly quicker).

The code is the rig's own (acave_api's mpstack, solarsharp, moonstack, shipped with this companion), so the picture is
the one the rig would have made, with the same names: the inputs are fetched from the rig, stacked here, and the
result files sent back next to the recording (``<stem>_stack.tif``, ``_sharp.tif``, ``_sharp.png``, and the
H-alpha finish). The difference here: more memory, so a long recording keeps every frame the stack wants; and OpenCV,
when installed, for the Moon's fine alignment.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def _import_rig():
    """acave_api from beside this companion (the package from the rig), or the repository's phase4 in a checkout."""
    for p in (HERE, HERE.parent / "phase4"):
        if (p / "acave_api" / "mpstack.py").exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from acave_api import moonstack, mpstack, solarsharp  # noqa: PLC0415
    return mpstack, solarsharp, moonstack


def capabilities() -> tuple[list[str], bool, str]:
    """(the stack kinds this computer can run, OpenCV here, why not when it cannot)."""
    try:
        _import_rig()
    except Exception as exc:  # noqa: BLE001 - e.g. Python 3.10 vs datetime.UTC: name the real cause
        return [], False, (f"the rig's stacks: the rig's stacking code does not load here ({exc}); "
                           f"this Python is {sys.version.split()[0]}")
    try:
        import PIL  # noqa: F401, PLC0415
    except Exception:  # noqa: BLE001
        return [], False, ("the rig's stacks: not here (no Pillow); install with: "
                           f"{sys.executable} -m pip install pillow opencv-python-headless")
    try:
        import cv2  # noqa: F401, PLC0415
        cv = True
    except Exception:  # noqa: BLE001
        cv = False
    return ["sun", "halpha", "moon"], cv, ""


def _stack_with_noise(fn, ser, patches: bool, **kw):
    """(stack, used, frames, noise image or None): the stack's own noise when the rig's
    code can give it (an older acave_api cannot: then no noise image, and the sharpening estimates it).
    ``patches``: mpstack.stack (img, used, n[, noise]); else sunreport.stack (img, t0, used, n[, noise])."""
    try:
        r = fn(ser, with_noise=True, **kw)
    except TypeError:
        r = fn(ser, **kw)
    if patches:
        return r[0], r[1], r[2], (r[3] if len(r) > 3 else None)
    return r[0], r[2], r[3], (r[4] if len(r) > 4 else None)


def _sharpen(solarsharp, img, strength, noise, used, auto):
    """The rig's own sharpening: measured when the rig's code has it, else the fixed strength."""
    if hasattr(solarsharp, "sharpen"):
        sharp, info = solarsharp.sharpen(img, strength, noise=noise, frames=used, auto=auto)
        return sharp, solarsharp.describe(info)
    sigma, rounds = solarsharp.STRENGTHS[strength]
    return solarsharp.deconvolve(img, sigma, rounds), ""


def run(job: dict, rig, work: Path, report) -> str:
    """Make the stack; send the files back; the job's result (JSON: files, frames, compute seconds)."""
    mpstack, solarsharp, moonstack = _import_rig()
    import numpy as np  # noqa: PLC0415
    kind, files, params = job["preset"], list(job.get("files") or []), dict(job.get("params") or {})
    d = Path(work) / f"stack-{job['id']}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        report("fetching from the rig", 0.02)
        local = []
        for i, rel in enumerate(files):
            dest = d / Path(rel).name
            rig.get_file(rel, dest)
            local.append(dest)
            report(f"fetched {i + 1} of {len(files)}", 0.02 + 0.28 * (i + 1) / len(files))
        t0 = time.time()
        out: list[Path] = []
        if kind in ("sun", "halpha"):
            ser = local[0]
            strength = params.get("strength") or solarsharp.DEFAULT
            report("stacking patch by patch", 0.35)
            if ser.name.startswith("sun_"):
                # all the frames the stack wants (10 %): this computer's memory is not the rig's budget
                frame_mb = 1.0
                try:
                    import struct  # noqa: PLC0415
                    h = ser.read_bytes()[:178]
                    w, ht = struct.unpack("<ii", h[26:34])
                    n = struct.unpack("<i", h[38:42])[0]
                    frame_mb = w * ht * 2 / 1e6
                    budget = max(mpstack.BUDGET_MB, n * mpstack.KEEP * frame_mb * 1.1)
                except Exception:  # noqa: BLE001
                    budget = mpstack.BUDGET_MB
                img, used, n, noise = _stack_with_noise(mpstack.stack, ser, True, budget_mb=budget)
            else:
                img, used, n, noise = _stack_with_noise(solarsharp.sunreport.stack, ser, False)
            if solarsharp.ser_is_colour(ser):   # a mono camera has no colour grid to take out
                img = solarsharp.no_grid(img)
                noise = solarsharp.no_grid(noise) if noise is not None else None
            report(f"sharpening ({used} of {n} frames)", 0.7)
            sharp, sharpened = _sharpen(solarsharp, img, strength, noise, used, params.get("auto"))
            top = float(np.percentile(img, 99.9))
            orient = solarsharp.orientation_of(ser)
            if orient:
                img, sharp = solarsharp.north_up(img, orient), solarsharp.north_up(sharp, orient)
            how = (f"solar north up (turned {orient['rotate_deg']:.1f} deg"
                   f"{', mirrored' if orient.get('mirrored') else ''})" if orient
                   else "not turned: the recording has no orientation")
            names = (solarsharp.SolarSharpen.write(ser, img, sharp, top, how, sharpened) if sharpened
                     else solarsharp.SolarSharpen.write(ser, img, sharp, top, how))
            if kind == "halpha" and ser.name.startswith("sun_"):
                names += solarsharp.SolarSharpen.write_halpha(ser, img, how)
            out = [ser.with_name(nm) for nm in names]
            frames = {"used": used, "of": n}
        elif kind == "moon":
            report("stacking the Moon", 0.35)
            r = moonstack.stack(local, step=lambda s: report(s, None))
            stem = d / (params.get("stem") or "Moon")
            how = (f"{r['used']} of {r['frames']} frames, {params.get('exposure_ms')} ms gain {params.get('gain')}"
                   + (f", {params['filter']}" if params.get("filter") else ""))
            names = moonstack.write(stem, r["stack"], r["sharp"], how)
            out = [d / Path(nm).name for nm in names]
            frames = {"used": int(r["used"]), "of": int(r["frames"])}
        else:
            raise RuntimeError(f"not a stack kind: {kind}")
        compute_s = round(time.time() - t0, 1)
        sent = []
        for i, p in enumerate(out):
            report(f"sending {p.name} back", 0.9 + 0.1 * i / max(1, len(out)))
            rig.put_result(job["id"], p.name, job.get("token", ""), p.read_bytes())
            sent.append(p.name)
        # compute_s first: the rig keeps 300 characters of a result and reads it for its timings
        return json.dumps({"compute_s": compute_s, **frames, "files": sent})
    finally:
        shutil.rmtree(d, ignore_errors=True)
