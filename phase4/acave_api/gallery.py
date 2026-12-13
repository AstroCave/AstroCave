"""The gallery: every picture and video AstroCave keeps, to look through on the page: the frames
and videos taken, in one place.

Where things are. The data folders (Autorun, Preview, Stacked, Live, Sun, Moon, Other recordings, GuideVideo, SkylineScan) on the Pi, and
the network drive (remote.py), which takes most frames off the Pi once copied ("after copy"). So a frame is listed
from either place, or both, and every saved frame leaves a small thumbnail on the Pi when it is saved
(state_dir/thumbs/<its path>.jpg, from the preview the camera makes anyway): the grid shows frames that are only on
the network drive too, at no cost. The full picture is made on request (FITS: the same preview as the camera's,
kept) and a SER solar recording becomes a short MP4 on request (kept): the Pi's one busy core decides the order.

Paths. Every path asked for is a path inside one of the data folders, checked against it after resolving (no
"..", no links out), and the network drive is only ever asked for paths under its own folder.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import time
from pathlib import Path, PurePosixPath

from .squeeze import MANIFEST, original_name, packed_of, read_manifest

log = logging.getLogger(__name__)

ROOTS = ("Objects", "Events", "Autorun", "Preview", "Stacked", "Live", "Sun", "Moon", "Other recordings", "solar", "GuideVideo", "SkylineScan")
EVENT_TYPES = (".jpg", ".jpeg", ".png", ".mp4", ".fit", ".fits", ".ser", ".tif", ".tiff")
EVENT_MAX_BYTES = 60_000_000      # one upload in a single request (held in memory while it is saved)
STREAM_MAX_BYTES = 2_000_000_000  # in pieces (finished 16-bit TIFs can be 145 MB or more)
STREAM_CHUNK_BYTES = 8_000_000    # one piece: all a 2 GB Pi holds in memory for an upload at a time
STREAM_FREE_MARGIN = 1_000_000_000  # an upload never leaves the disk with less than this free
STREAM_STALE_S = 24 * 3600        # an upload not finished in a day is dropped
THUMB_W = 360                       # px: a grid tile, sharp on a phone too
KINDS = {".fit": "fits", ".fits": "fits", ".fts": "fits", ".jpg": "image", ".jpeg": "image", ".png": "image",
         ".mp4": "video", ".ser": "ser", ".tif": "image", ".tiff": "image",
         ".html": "page", ".htm": "page"}   # Sun logs (Sun/SunLogs) read in the gallery

# A page shown in the gallery runs no scripts and reaches nothing but its own embedded pictures (Sun
# logs; no web fonts either, the allowed-sites rule). The browser enforces it from this header.
PAGE_CSP = "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'; font-src data:"


def _manifest(folder: Path) -> dict:
    try:
        return read_manifest(folder)
    except OSError:
        return {}


def kind_of(name: str) -> str:
    return KINDS.get(PurePosixPath(name).suffix.lower(), "other")


def clean_rel(rel: str) -> str:
    """A path the page asked for, as a clean relative path inside one of ROOTS; ValueError otherwise."""
    rel = str(rel or "").strip().strip("/")
    parts = PurePosixPath(rel).parts
    if not parts or parts[0] not in ROOTS or any(p in ("..", ".", "") or p.startswith(".") for p in parts):
        raise ValueError(f"not a gallery path: {rel!r}")
    return "/".join(parts)


def local_path(data_dir: Path, rel: str) -> Path:
    """The file or folder on the Pi for a gallery path, refusing anything that leads outside its data folder."""
    rel = clean_rel(rel)
    root = Path(data_dir) / rel.split("/", 1)[0]
    p = Path(data_dir) / rel
    real_root = Path(os.path.realpath(root))   # a root may be a link (solar -> the USB stick): its target counts
    real = Path(os.path.realpath(p))
    if real != real_root and real_root not in real.parents:
        raise ValueError(f"not a gallery path: {rel!r}")
    return p


def thumb_path(state_dir: Path, rel: str) -> Path:
    return Path(state_dir) / "thumbs" / (clean_rel(rel) + ".jpg")


def keep_thumb(preview: Path, rel: str, state_dir: Path, stats: dict | None = None) -> Path | None:
    """The camera's preview of a frame just saved as ``rel``, kept small as its gallery thumbnail (with the frame's
    numbers beside it). Never raises: a frame is never lost over its thumbnail."""
    try:
        from PIL import Image
        out = thumb_path(state_dir, rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(preview) as im:
            im.thumbnail((THUMB_W, THUMB_W))
            tmp = out.with_suffix(".tmp.jpg")
            im.convert("RGB").save(tmp, "JPEG", quality=80)
        os.replace(tmp, out)
        if stats:
            keep = {k: stats.get(k) for k in ("width", "height", "median", "stars", "hfr", "saturated_pct")}
            out.with_suffix(".json").write_text(json.dumps({**keep, **(stats.get("used") or {})}))
        return out
    except Exception as exc:  # noqa: BLE001
        log.info("gallery thumbnail for %s: %s", rel, exc)
        return None


def is_tiff(rel: str) -> bool:
    return PurePosixPath(str(rel)).suffix.lower() in (".tif", ".tiff")


def _tiff_layout(src: Path) -> dict | None:
    """The first image of a plain TIFF (uncompressed, interleaved, 8 or 16 bits): where its rows are. None for any
    other kind (compressed, tiled, planar), which Pillow then reads."""
    import struct  # noqa: PLC0415
    with open(src, "rb") as fh:
        head = fh.read(8)
        if head[:2] not in (b"II", b"MM"):
            return None
        e = "<" if head[:2] == b"II" else ">"
        if struct.unpack(e + "H", head[2:4])[0] != 42:
            return None   # BigTIFF and others: Pillow
        fh.seek(struct.unpack(e + "I", head[4:8])[0])
        n = struct.unpack(e + "H", fh.read(2))[0]
        tags: dict[int, list[int]] = {}
        sizes = {3: ("H", 2), 4: ("I", 4)}
        for _ in range(n):
            tag, typ, count, val = struct.unpack(e + "HHI4s", fh.read(12))
            if typ not in sizes:
                continue
            f, size = sizes[typ]
            if count * size <= 4:
                tags[tag] = list(struct.unpack(e + f * count, val[:count * size]))
            else:
                here = fh.tell()
                fh.seek(struct.unpack(e + "I", val)[0])
                tags[tag] = list(struct.unpack(e + f * count, fh.read(count * size)))
                fh.seek(here)
    w, h = tags.get(256, [0])[0], tags.get(257, [0])[0]
    bits, spp = tags.get(258, [8])[0], tags.get(277, [1])[0]
    if tags.get(259, [1])[0] != 1 or tags.get(284, [1])[0] != 1 or bits not in (8, 16) or 322 in tags or not w:
        return None
    return {"e": e, "w": w, "h": h, "bits": bits, "spp": spp, "offsets": tags[273],
            "rows": tags.get(278, [h])[0]}


def tiff_preview(src: Path, out: Path, max_w: int) -> Path:
    """A JPEG of a finished TIF (16-bit TIFs of 145 MB or more; browsers cannot show them and Pillow
    cannot read 16-bit colour). Only every n-th row is read, from the file mapped into memory, so a 2 GB Pi never
    holds the whole picture."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.jpg")
    lay = _tiff_layout(src)
    if lay is None:   # anything else: Pillow (8-bit, compressed)
        with Image.open(src) as im:
            im.thumbnail((max_w, max_w))
            im.convert("RGB").save(tmp, "JPEG", quality=88)
        os.replace(tmp, out)
        return out
    step = max(1, -(-lay["w"] // max_w))
    dt = np.dtype(lay["e"] + ("u2" if lay["bits"] == 16 else "u1"))
    row_bytes = lay["w"] * lay["spp"] * dt.itemsize
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    rows = []
    for y in range(0, lay["h"], step):
        strip, within = divmod(y, lay["rows"])
        start = lay["offsets"][strip] + within * row_bytes
        row = np.frombuffer(mm[start:start + row_bytes], dtype=dt).reshape(lay["w"], lay["spp"])
        rows.append(row[::step, :3] if lay["spp"] >= 3 else np.repeat(row[::step, :1], 3, axis=1))
    a = np.stack(rows)
    if lay["bits"] == 16:
        a = (a >> 8).astype(np.uint8)
    del mm
    Image.fromarray(np.ascontiguousarray(a), "RGB").save(tmp, "JPEG", quality=88)
    os.replace(tmp, out)
    return out


def drop_thumb(state_dir: Path, rel: str) -> None:
    for p in (thumb_path(state_dir, rel), thumb_path(state_dir, rel).with_suffix(".json")):
        p.unlink(missing_ok=True)


def free_space(path: Path) -> int:
    return shutil.disk_usage(path).free


# ------------------------------------------------------------------ listing
def listing(data_dir: Path, state_dir: Path, copied: dict[str, dict], folder: str = "", offset: int = 0,
            limit: int = 200, signs: dict[str, dict] | None = None) -> dict:
    """One folder of the gallery: its sub-folders and files, from the Pi and the network drive (``copied``: the
    offload's ledger, {path: {size, mtime}}), newest files first. No folder: the top folders with their counts."""
    data_dir, state_dir = Path(data_dir), Path(state_dir)
    if not folder:
        tops = []
        for r in ROOTS:
            on_pi = (data_dir / r).is_dir()
            on_nas = sum(1 for k in copied if k.startswith(r + "/"))
            if on_pi or on_nas:
                tops.append({"name": r, "path": r, "kind": "dir"})
        return {"folder": "", "dirs": tops, "files": [], "total": 0}
    folder = clean_rel(folder)
    dirs: dict[str, dict] = {}
    files: dict[str, dict] = {}
    base = local_path(data_dir, folder)
    packed_names: dict = {}
    if base.is_dir():
        with os.scandir(base) as it:
            for e in it:
                if e.name.startswith(".") or e.name.endswith((".tmp", ".part", SIDECAR, TOUCH_SIDECAR, MANIFEST)):
                    continue   # a picture's provenance sidecar is shown with the picture, not as a tile
                rel = f"{folder}/{e.name}"
                if e.is_dir():
                    dirs[e.name] = {"name": e.name, "path": rel, "kind": "dir"}
                elif e.is_file():
                    st = e.stat()
                    name = original_name(e.name)   # a file kept compressed (squeeze.py), by its own name
                    f = {"name": name, "path": f"{folder}/{name}", "kind": kind_of(name), "size": st.st_size,
                         "mtime": int(st.st_mtime), "where": "pi"}
                    if name != e.name:
                        f.update(packed=e.name[len(name):].lstrip("."), packed_size=st.st_size)
                        man = packed_names.setdefault("m", _manifest(base))
                        f["size"] = int(((man.get(name) or {}).get("pack") or {}).get("size") or st.st_size)
                    if name not in files or name != e.name:
                        files[name] = f
    prefix = folder + "/"
    for rel, meta in copied.items():
        if not rel.startswith(prefix):
            continue
        rest = rel[len(prefix):]
        if "/" in rest:
            name = rest.split("/", 1)[0]
            dirs.setdefault(name, {"name": name, "path": prefix + name, "kind": "dir"})
            continue
        if rest.endswith((SIDECAR, TOUCH_SIDECAR, MANIFEST)):
            continue
        rest = original_name(rest)
        rel = prefix + rest
        if rest in files:
            files[rest]["where"] = "both"
        else:
            files[rest] = {"name": rest, "path": rel, "kind": kind_of(rest), "size": meta.get("size"),
                           "mtime": meta.get("mtime"), "where": "nas"}
    ordered = sorted(files.values(), key=lambda f: (-(f.get("mtime") or 0), f["name"]))
    if folder.startswith(OBJECTS + "/") and folder.count("/") == 1:
        # an object's folder: newest stack first by its date (a re-upload's file time is not the stack's date)
        ordered.sort(key=lambda f: (f["name"][:10] if _DATE.match(f["name"]) else "",
                                    f["name"].lower().endswith((".tif", ".tiff")), f.get("mtime") or 0), reverse=True)
        # a touched-up copy is never "the latest stack": it is shown with its "touched" mark
        first = next((f for f in ordered if f["kind"] == "image" and not _TOUCHED.match(PurePosixPath(f["name"]).stem)), None)
        if first:
            first["latest"] = True
    page = ordered[offset:offset + limit]
    if folder.startswith(OBJECTS + "/"):   # provenance and Sign for release on an object's pictures
        for f in page:
            if f["name"].lower().endswith((".tif", ".tiff")):
                f["provenance"] = (base / sidecar_name(f["name"])).is_file()
                st = (signs or {}).get(f["path"])
                if st:
                    f["sign"] = st
    for f in page:
        if _TOUCHED.match(PurePosixPath(f["name"]).stem):
            f["touched"] = True
        f["thumb"] = thumb_path(state_dir, f["path"]).exists() or f["kind"] in ("image",) and f["where"] != "nas"
    return {"folder": folder, "dirs": sorted(dirs.values(), key=lambda d: d["name"], reverse=folder.count("/") > 0),
            "files": page, "total": len(ordered), "offset": offset}


def info(data_dir: Path, state_dir: Path, rel: str) -> dict:
    """What is known about one file: the thumbnail's numbers (always kept), and the FITS header when it is on the Pi."""
    out: dict = {"path": clean_rel(rel), "kind": kind_of(rel)}
    j = thumb_path(state_dir, rel).with_suffix(".json")
    if j.exists():
        try:
            out["frame"] = json.loads(j.read_text())
        except ValueError:
            pass
    p = local_path(data_dir, rel)
    if rel.startswith(OBJECTS + "/") and p.suffix.lower() in (".tif", ".tiff"):
        side = p.with_name(sidecar_name(p.name))   # what processing recorded about this picture
        if side.is_file():
            try:
                out["provenance"] = json.loads(side.read_text())
            except ValueError:
                out["provenance_error"] = "the provenance file could not be read"
    if out["kind"] == "image":   # a touched-up picture's recipe, to show and to go on from
        side = p.with_name(PurePosixPath(p.name).stem + TOUCH_SIDECAR)
        if side.is_file():
            try:
                out["touchup"] = json.loads(side.read_text())
            except ValueError:
                out["touchup_error"] = "the touch-up record could not be read"
    if out["kind"] == "fits" and (p.is_file() or packed_of(p) is not None):   # kept compressed too
        from . import fits
        h = fits.header(p)
        keep = ("DATE-OBS", "EXPTIME", "GAIN", "OFFSET", "XBINNING", "FILTER", "CCD-TEMP", "SET-TEMP", "OBJECT",
                "IMAGETYP", "FOCALLEN", "GUIDRMS", "GVEVENTS", "MNTRAIL", "MNTRAILP")
        out["header"] = {k: h[k] for k in keep if k in h}
        out["header"].update({k: v for k, v in h.items() if k.startswith(("GVEVENT", "SUBQ", "QUAL"))})
    return out


# ------------------------------------------------------------------ cache (full views, videos, fetched files)
CACHE_MAX = 1_500_000_000           # bytes kept for full views, videos and files fetched from the network drive
KEEP_FREE = 9_000_000_000           # never let the cache take the card under this (the installer wants 8 GB)


def cache_dir(state_dir: Path) -> Path:
    return Path(state_dir) / "gallery-cache"


def cache_trim(state_dir: Path, need: int = 0) -> None:
    """Oldest-used first, until the cache is under CACHE_MAX (and ``need`` more fits)."""
    d = cache_dir(state_dir)
    if not d.is_dir():
        return
    entries = sorted((p for p in d.rglob("*") if p.is_file()), key=lambda p: p.stat().st_atime)
    total = sum(p.stat().st_size for p in entries)
    while entries and (total + need > CACHE_MAX or free_space(d) - need < KEEP_FREE):
        p = entries.pop(0)
        total -= p.stat().st_size
        p.unlink(missing_ok=True)


def cached(state_dir: Path, rel: str, suffix: str) -> Path:
    return cache_dir(state_dir) / (clean_rel(rel) + suffix)


def ser_to_mp4(ser: Path, out: Path, max_frames: int = 300, fps: int = 15) -> Path:
    """A SER recording as a short MP4 for the browser: up to ``max_frames`` frames (evenly picked), colour from the
    Bayer pattern when the camera wrote one, 8-bit. Frames go to ffmpeg one at a time: never the whole recording in
    memory (a 300-frame solar recording is 355 MB)."""
    import struct
    import subprocess

    import numpy as np
    with open(ser, "rb") as f:
        head = f.read(178)
    color_id, _little, w, h, depth, n = struct.unpack("<iiiiii", head[18:42])
    n = min(n or 10**9, (ser.stat().st_size - 178) // (w * h * (1 if depth <= 8 else 2)))
    if n <= 0:
        raise ValueError("no frames in this recording")
    dtype = np.uint8 if depth <= 8 else np.dtype("<u2")
    frames = np.memmap(ser, dtype=dtype, mode="r", offset=178, shape=(n, h, w))
    pick = np.unique(np.linspace(0, n - 1, min(n, max_frames)).astype(int))
    bayer = {8: "bayer_rggb8", 9: "bayer_grbg8", 10: "bayer_gbrg8", 11: "bayer_bggr8"}.get(color_id)
    pix = bayer or "gray"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "pipe:0", "-vf", "scale='min(1280,iw)':-2", "-c:v", "libx264", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in pick:
            fr = np.asarray(frames[i])
            if depth > 8:   # the top 8 bits that are in use
                fr = (fr >> max(0, depth - 8)).astype(np.uint8)
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        proc.stderr.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg: {err[-300:]}")
    except BaseException:
        proc.kill()
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, out)
    return out


def event_folder(name: str) -> str:
    """An event's folder in the gallery: Events/<name> (special events such as an ISS pass, or
    the Moon and Mars), its name kept to letters, digits and - _ ( ) . +.
    "Objects/<object>": a finished picture of a sky object, in that object's own folder."""
    raw, root = str(name), "Events"
    if raw.startswith(OBJECTS + "/"):
        raw, root = raw[len(OBJECTS) + 1:], OBJECTS
    clean = re.sub(r"[^A-Za-z0-9 _\-+.()]", "", raw).strip().strip(".")
    clean = re.sub(r"\s+", " ", clean)[:80]
    if not clean:
        raise ValueError("an event needs a name")
    return f"{root}/{clean}"


# One folder per object, not pictures scattered over dates: an M31 folder holds the stacks of M31 from each
# stack date, and the latest is the combination of the stacks. Finished pictures of a sky object live in Objects/<object>/, each named "<YYYY-MM-DD> ..." (the newest is
# shown as the latest: each processing job stacks every night of the object, so the newest holds them all). Events/
# keeps one-off events (an ISS pass, the Moon and Mars); tests go to Events/Tests/.
OBJECTS = "Objects"
SIDECAR = ".provenance.json"   # what processing recorded about a finished picture, beside its TIF
TOUCH_SIDECAR = ".touch.json"   # how a touched-up picture was made (touchup.py)
_TOUCHED = re.compile(r"^.*_touch\d+$")


def sidecar_name(tif_name: str) -> str:
    """'2026-11-28 M_31_86x_standard.tif' -> '2026-11-28 M_31_86x_standard.provenance.json'"""
    suf = PurePosixPath(tif_name).suffix
    return (tif_name[: -len(suf)] if suf else tif_name) + SIDECAR


_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+(.*)$")
_CATALOG = re.compile(r"^(M|NGC|IC|SH2|Sh2|Sh 2|B|C|Abell|LDN|LBN|vdB|Mel|Cr|Caldwell|Barnard|Arp|UGC|PGC|Hickson)"
                      r"[ -]?\d", re.I)


def object_of_event(event: str) -> str | None:
    """The sky object an Events/ folder holds (its name without the date and " mosaic"), or None for an event."""
    m = _DATE.match(event)
    rest = m.group(2) if m else event
    if re.search(r"\btest\b", rest, re.I):
        return None
    mosaic = re.search(r"\s+mosaic$", rest, re.I)
    obj = re.sub(r"\s+mosaic$", "", rest, flags=re.I).strip()
    return obj if obj and (mosaic or _CATALOG.match(obj)) else None


def dated_name(name: str, day: str) -> str:
    """A finished picture's name with its date in front (kept when it has one)."""
    return name if re.match(r"^\d{4}-\d{2}-\d{2}", name) else f"{day} {name}"


def _free(target: Path) -> Path:
    k = 2
    while target.exists():
        target, k = target.with_name(f"{target.stem} ({k}){target.suffix}"), k + 1
    return target


def organize_objects(data_dir: Path) -> list[dict]:
    """Once (storage.sort_once): each object's finished pictures from Events/<date> <object>[ mosaic]/ into
    Objects/<object>/ with the date in front of the name; test folders into Events/Tests/. The moves, for the log."""
    data_dir = Path(data_dir)
    ev, moves = data_dir / "Events", []
    if not ev.is_dir():
        return moves
    for d in sorted(p for p in ev.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != "Tests"):
        if re.search(r"\btest\b", d.name, re.I):
            dst = _free(ev / "Tests" / d.name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dst))
            moves.append({"from": f"Events/{d.name}", "to": f"Events/Tests/{dst.name}"})
            continue
        obj = object_of_event(d.name)
        if not obj:
            continue
        m = _DATE.match(d.name)
        for f in sorted(x for x in d.iterdir() if x.is_file() and not x.name.startswith(".")):
            day = m.group(1) if m else time.strftime("%Y-%m-%d", time.localtime(f.stat().st_mtime))
            dst = _free(data_dir / OBJECTS / obj / dated_name(f.name, day))
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dst))
            moves.append({"from": f"Events/{d.name}/{f.name}", "to": f"{OBJECTS}/{obj}/{dst.name}"})
        if not any(d.iterdir()):
            d.rmdir()
    return moves


def save_event_file(data_dir: Path, event: str, name: str, data: bytes) -> str:
    """One finished picture, video or frame into an event's folder; its gallery path."""
    folder = event_folder(event)
    fname = _event_file_name(name)
    if fname.lower().endswith(SIDECAR) and not folder.startswith(OBJECTS + "/"):
        raise ValueError("a provenance file belongs beside a finished picture in Objects/<object>/")
    if len(data) > EVENT_MAX_BYTES:
        raise ValueError(f"up to {EVENT_MAX_BYTES // 1_000_000} MB in one request; larger files go in pieces "
                         f"(/api/gallery/event/upload)")
    out = Path(data_dir) / folder / fname
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    return f"{folder}/{fname}"


def _event_file_name(name: str) -> str:
    fname = re.sub(r"[^A-Za-z0-9 _\-+.()]", "", Path(str(name)).name).strip().strip(".")
    if fname.lower().endswith(SIDECAR):   # a finished picture's provenance (Objects/ only: checked by the caller)
        return fname
    if not fname or not fname.lower().endswith(EVENT_TYPES):
        raise ValueError(f"a file name ending {', '.join(EVENT_TYPES)}")
    return fname


class EventUploads:
    """A large finished file (a 16-bit TIF, a long video) sent to an event in pieces and written straight to disk,
    so nothing larger than one piece is ever in the Pi memory. start -> piece by piece (each at the offset already
    received, so a broken transfer resumes) -> finish moves the whole file into Events/<event>."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.dir = self.data_dir / ".incoming" / "event-uploads"

    def _meta(self, uid: str) -> tuple[dict, Path]:
        if not re.fullmatch(r"[0-9a-f]{16}", uid or ""):
            raise KeyError(uid)
        meta = json.loads((self.dir / f"{uid}.json").read_text())
        return meta, self.dir / f"{uid}.part"

    def _sweep(self) -> None:
        now = time.time()
        for f in self.dir.glob("*.json"):
            try:
                if now - f.stat().st_mtime > STREAM_STALE_S:
                    f.with_suffix(".part").unlink(missing_ok=True)
                    f.unlink(missing_ok=True)
            except OSError:
                pass

    def start(self, event: str, name: str, size: int) -> dict:
        folder = event_folder(event)
        fname = _event_file_name(name)
        if fname.lower().endswith(SIDECAR) and not folder.startswith(OBJECTS + "/"):
            raise ValueError("a provenance file belongs beside a finished picture in Objects/<object>/")
        return self.start_at(folder, fname, size)

    def start_at(self, folder: str, fname: str, size: int, touch: dict | None = None) -> dict:
        """Into a gallery folder as it is (checked by the caller). ``touch``: an edited version of a picture;
        its .touch.json is written beside it when the upload is finished."""
        size = int(size)
        if not 0 < size <= STREAM_MAX_BYTES:
            raise ValueError(f"a file of 1 byte to {STREAM_MAX_BYTES // 1_000_000} MB")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._sweep()
        free = min(shutil.disk_usage(self.dir).free, shutil.disk_usage(self.data_dir).free)
        if free - size < STREAM_FREE_MARGIN:
            raise ValueError(f"not enough room: {free // 1_000_000} MB free, the file is {size // 1_000_000} MB "
                             f"and {STREAM_FREE_MARGIN // 1_000_000} MB must stay free")
        uid = secrets.token_hex(8)
        (self.dir / f"{uid}.part").write_bytes(b"")
        (self.dir / f"{uid}.json").write_text(json.dumps({"folder": folder, "name": fname, "size": size,
                                                          "started": time.time(), "touch": touch}))
        return {"id": uid, "chunk_bytes": STREAM_CHUNK_BYTES, "size": size, "folder": folder, "name": fname}

    def received(self, uid: str) -> int:
        _, part = self._meta(uid)
        return part.stat().st_size

    def piece(self, uid: str, offset: int, data: bytes) -> dict:
        meta, part = self._meta(uid)
        have = part.stat().st_size
        if int(offset) != have:
            raise ValueError(f"expected the piece at {have}, got {offset}")
        if len(data) > STREAM_CHUNK_BYTES:
            raise ValueError(f"a piece is at most {STREAM_CHUNK_BYTES // 1_000_000} MB")
        if have + len(data) > meta["size"]:
            raise ValueError("more than the size given at the start")
        with part.open("ab") as fh:
            fh.write(data)
        os.utime(self.dir / f"{uid}.json")
        return {"received": have + len(data), "size": meta["size"]}

    def finish(self, uid: str) -> str:
        meta, part = self._meta(uid)
        have = part.stat().st_size
        if have != meta["size"]:
            raise ValueError(f"only {have} of {meta['size']} bytes arrived")
        out = self.data_dir / meta["folder"] / meta["name"]
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(part, out)
        except OSError:   # the event folder on another drive (the USB stick): copied, then the piece file dropped
            tmp = out.with_name(out.name + ".part")
            shutil.copyfile(part, tmp)
            os.replace(tmp, out)
            part.unlink(missing_ok=True)
        if meta.get("touch"):   # an edited version: how it was made, beside it
            rec = dict(meta["touch"], made_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), bytes=have)
            side = out.with_name(PurePosixPath(out.name).stem + TOUCH_SIDECAR)
            side.with_name(side.name + ".part").write_text(json.dumps(rec, indent=1))
            os.replace(side.with_name(side.name + ".part"), side)
        (self.dir / f"{uid}.json").unlink(missing_ok=True)
        log.info("event upload: %s/%s (%d MB)", meta["folder"], meta["name"], have // 1_000_000)
        return f"{meta['folder']}/{meta['name']}"

    def abort(self, uid: str) -> None:
        _, part = self._meta(uid)
        part.unlink(missing_ok=True)
        (self.dir / f"{uid}.json").unlink(missing_ok=True)


def copy_into_event(data_dir: Path, event: str, rel: str) -> str:
    """A file already on the Pi (a frame, a clip) copied into an event's folder; its gallery path there."""
    src = local_path(Path(data_dir), clean_rel(rel))
    if not src.is_file():
        raise ValueError(f"not on the Pi: {rel}")
    if src.stat().st_size > STREAM_MAX_BYTES:
        raise ValueError("too large to copy into an event")
    folder = event_folder(event)
    out = Path(data_dir) / folder / src.name
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        shutil.copy2(src, out)
    return f"{folder}/{src.name}"
