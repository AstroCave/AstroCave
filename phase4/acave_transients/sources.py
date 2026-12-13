"""Where a search's frames come from, and the local cache of fetched ones.

Network storage can fail, and then nothing may read it. The
"NAS paused" switch lives on the rig (acave_api/naspause.py); the service reads it before each look for jobs.
Sources, in order; a frame file found in an earlier one is never fetched from a later one:

  nas      ACAVE_FRAME_ROOTS (the NAS share), read in place; never while the switch is on
  backup   a read-only copy over ssh, ``user@host:path`` of an Autorun folder (Light/, Light/Transients/, Dark/); from
           the switch's settings on the rig, then ~/ACave-dev/rig.json "frame_backups" (no address in the code)
  rig      the rig's own Autorun/Light over its API (GET /api/transients/frames, .../frames/file), for nights taken
           while the NAS is paused (the rig's copies to it are off)

A backup or the rig: only the target's frames and the darks of the same setups are copied, into
~/ACave-dev/transients/frame-cache/<source>/Autorun/{Light/...,Dark} (a file already there with the same size is not
copied again: rsync --size-only over ssh, a size check over HTTP); the search then runs on those local folders as it
does on the NAS (calib finds the darks beside Light, as on the NAS). After the job the target's lights are dropped
(unless the switch says keep_cache); the darks are kept up to DARK_CACHE_GB, the least recently used dropped first.

Nothing here writes anywhere but the cache, and nothing here imports numpy (the service starts without it).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

def original_name(name: str) -> str:
    """Light_x.fit.fz -> Light_x.fit: a frame kept compressed (acave_api/squeeze.py) under its own name (as
    packed.original_name; kept here: this module imports no numpy or astropy)."""
    for ext in (".fz", ".zst"):
        if name.endswith(ext) and name[: -len(ext)].lower().endswith((".fit", ".fits", ".fts")):
            return name[: -len(ext)]
    return name


def is_frame_name(name: str) -> bool:
    return original_name(name).lower().endswith((".fit", ".fits"))


CACHE = Path.home() / "ACave-dev" / "transients" / "frame-cache"
DARK_CACHE_GB = float(os.environ.get("ACAVE_DARK_CACHE_GB", "12"))
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30"]
LIST_TIMEOUT_S = 120
COPY_TIMEOUT_S = 4 * 3600


def is_local(host: str) -> bool:
    """When the computer that holds the backup copy is also a search computer, ``user@host`` is this
    computer when its address can be bound here. Then the copy is read in place (no ssh to itself) and "copied" into
    the cache as hard links on the same disk (no space used)."""
    import socket  # noqa: PLC0415
    addr = host.rsplit("@", 1)[-1]
    if addr in ("localhost", "127.0.0.1"):
        return True
    try:
        fam = socket.AF_INET6 if ":" in addr else socket.AF_INET
        with socket.socket(fam, socket.SOCK_DGRAM) as so:
            so.bind((addr, 0))
        return True
    except OSError:
        return False
_SETUP = re.compile(r"_(\d+(?:\.\d+)?)s_Bin(\d+)_(?:.*_)?([A-Za-z0-9]+)_gain(\d+)_")
_TIME = re.compile(r"_(20\d{6}-\d{6})_")

# read-only, on the backup computer: the target's frames under Light (any depth) and every dark, with sizes; argv:
# the Autorun folder, then the name variants. Python, not find -printf: any Linux or Mac, names with spaces
_REMOTE_LIST = r"""
import json, os, sys
root, names = sys.argv[1], sys.argv[2:]
def orig(f):   # frames kept compressed (x.fit.fz, x.fit.zst) count under their own names
    for x in (".fz", ".zst"):
        if f.endswith(x) and f[:-len(x)].lower().endswith((".fit", ".fits")):
            return f[:-len(x)]
    return f
out = {"files": [], "darks": []}
light = os.path.join(root, "Light")
if not os.path.isdir(root):
    print(json.dumps({"error": "no folder " + root})); sys.exit(0)
for dp, dn, fn in os.walk(light):
    for f in fn:
        if orig(f).lower().endswith((".fit", ".fits")) and any(f.startswith(k + "_" + n + "_") for k in ("Light", "Preview") for n in names):
            p = os.path.join(dp, f)
            out["files"].append({"path": os.path.relpath(p, root), "size": os.path.getsize(p)})
dark = os.path.join(root, "Dark")
if os.path.isdir(dark):
    for f in sorted(os.listdir(dark)):
        p = os.path.join(dark, f)
        if orig(f).lower().endswith((".fit", ".fits")) and os.path.isfile(p):
            out["darks"].append({"path": "Dark/" + f, "size": os.path.getsize(p)})
print(json.dumps(out))
"""


def name_variants(target: str) -> set[str]:
    t = target.strip()
    m = re.match(r"^(M|NGC|IC|Sh2-|SH2-|C|B|Abell|LDN|LBN|vdB|UGC|PGC)\s*(\d.*)$", t, re.I)
    return {t, f"{m.group(1)}{m.group(2)}", f"{m.group(1)} {m.group(2)}"} if m else {t}


def setup_of(name: str) -> tuple | None:
    """(exposure, binning, camera, gain) from a file name (as the rig's rigframes.setup_of)."""
    m = _SETUP.search(name)
    return (float(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))) if m else None


def night_of(name: str) -> str | None:
    """The evening a frame belongs to (noon to noon local, from the time in its name): as frames.night_of."""
    from datetime import datetime, timedelta   # noqa: PLC0415
    m = _TIME.search(name)
    if not m:
        return None
    return str((datetime.strptime(m.group(1), "%Y%m%d-%H%M%S") - timedelta(hours=12)).date())


def safe_dir(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "source"


@dataclass
class Source:
    name: str
    kind: str            # nas | backup | rig
    where: str           # roots, user@host:path, or the rig's address

    def cache_root(self) -> Path:
        return CACHE / safe_dir(self.name) / "Autorun"


@dataclass
class Gathered:
    """What gather() found: the folders to search and where each night came from."""
    folders: list[Path] = field(default_factory=list)
    by_night: dict = field(default_factory=dict)       # night -> {source name: frames}
    used: list[dict] = field(default_factory=list)     # [{name, kind, where, frames, nights, copied, copied_mb}]
    unreachable: list[dict] = field(default_factory=list)   # [{name, kind, where, why}]
    paused: bool = False
    cached: list[Path] = field(default_factory=list)   # local target folders made here (dropped after the job)

    def summary(self) -> dict:
        return {"nas_paused": self.paused, "by_night": {n: sorted(v) for n, v in sorted(self.by_night.items())},
                "frames_by_night": {n: v for n, v in sorted(self.by_night.items())},
                "sources": self.used, "unreachable": self.unreachable,
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def text(self) -> str:
        """One line for a progress line or an error."""
        parts = [f"{u['name']}: {u['frames']} frames, {len(u['nights'])} night(s)" for u in self.used if u["frames"]]
        miss = [f"{u['name']} ({u['why']})" for u in self.unreachable]
        return ("; ".join(parts) or "no frames") + (("; not reached: " + ", ".join(miss)) if miss else "") \
            + ("; the NAS is paused" if self.paused else "")


def from_settings(pause: dict | None, conf_path: Path | None = None, rig_url: str = "") -> list[Source]:
    """The backup and rig sources: the switch's settings first, then rig.json's "frame_backups" (a list of
    user@host:path, or of {"name", "ssh"}); ACAVE_FRAME_BACKUPS (comma separated) overrides both."""
    pause = pause or {}
    items: list = []
    env = os.environ.get("ACAVE_FRAME_BACKUPS", "")
    if env:
        items = [x.strip() for x in env.split(",") if x.strip()]
    else:
        items = list(pause.get("backups") or [])
        conf_path = conf_path or Path(os.environ.get("ACAVE_RIG_CONF", str(Path.home() / "ACave-dev" / "rig.json")))
        try:
            items += list(json.loads(conf_path.read_text()).get("frame_backups") or [])
        except (OSError, ValueError, AttributeError):
            pass
    out, seen = [], set()
    for x in items:
        name, where = (str(x.get("name") or ""), str(x.get("ssh") or "")) if isinstance(x, dict) else ("", str(x))
        where = where.strip()
        if not where or where in seen or ":" not in where or where.startswith("-"):
            continue
        seen.add(where)
        if not name:   # "backup@192.0.2.10:NAS-rescue/Autorun" -> "backup backup@192.0.2.10"
            name = "backup " + where.split(":", 1)[0]
        out.append(Source(name, "backup", where))
    if rig_url and pause.get("rig_frames", True):
        out.append(Source("rig", "rig", rig_url))
    return out


# ------------------------------------------------------------------ listing
def list_backup(src: Source, target: str, run=subprocess.run) -> dict:
    host, path = src.where.split(":", 1)
    if is_local(host):   # this computer holds the copy: listed here, from the home folder as ssh would
        p = run(["python3", "-", path, *sorted(name_variants(target))], input=_REMOTE_LIST, capture_output=True,
                text=True, timeout=LIST_TIMEOUT_S, cwd=str(Path.home()))
    else:
        cmd = ["ssh", *SSH_OPTS, host, "python3 - " + " ".join(shlex.quote(a) for a in [path, *sorted(name_variants(target))])]
        p = run(cmd, input=_REMOTE_LIST, capture_output=True, text=True, timeout=LIST_TIMEOUT_S)
    if p.returncode != 0:
        raise OSError((p.stderr or p.stdout or f"ssh stopped with code {p.returncode}").strip().splitlines()[-1][:200])
    d = json.loads(p.stdout.strip().splitlines()[-1])
    if d.get("error"):
        raise OSError(d["error"])
    return d


def list_rig(src: Source, target: str, get) -> dict:
    return get("/api/transients/frames?target=" + urllib.parse.quote(target))


def clean_listing(rows) -> list[dict]:
    """Only Light/... and Dark/... FITS paths with a size: a listing never makes the cache write outside itself."""
    out = []
    for f in rows or []:
        try:
            p, size = str(f["path"]), int(f["size"])
        except (KeyError, TypeError, ValueError):
            continue
        parts = p.split("/")
        if parts[0] in ("Light", "Dark") and len(parts) > 1 and size >= 0 and "\\" not in p and "\0" not in p \
                and not any(x in ("", ".", "..") for x in parts) and is_frame_name(p):
            out.append({"path": p, "size": size})
    return out


def matching_darks(lights: list[dict], darks: list[dict]) -> list[dict]:
    setups = {setup_of(Path(f["path"]).name) for f in lights} - {None}
    return [d for d in darks if setup_of(Path(d["path"]).name) in setups]


# ------------------------------------------------------------------ copying
def _have(local: Path, size: int) -> bool:
    try:
        return local.stat().st_size == int(size)
    except OSError:
        return False


def copy_backup(src: Source, files: list[dict], run=subprocess.run) -> int:
    """rsync over ssh, only what is not cached at the same size; returns bytes asked for."""
    root = src.cache_root()
    need = [f for f in files if not _have(root / f["path"], f["size"])]
    if not need:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    host, path = src.where.split(":", 1)
    if is_local(host):   # hard links on the same disk (a copy when the disk differs); the copy itself is never changed
        base = Path(path) if Path(path).is_absolute() else Path.home() / path
        for f in need:
            dst = root / f["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            try:
                os.link(base / f["path"], dst)
            except FileNotFoundError:
                raise OSError(f"No such file: {f['path']}") from None
            except OSError:
                shutil.copy2(base / f["path"], dst)
        short = [f["path"] for f in need if not _have(root / f["path"], f["size"])]
        if short:
            raise OSError(f"{len(short)} file(s) did not arrive whole, e.g. {short[0]}")
        return 0
    lst = root.parent / f".files-{os.getpid()}.txt"
    lst.write_text("".join(f["path"] + "\n" for f in need))
    try:
        # the remote path quoted for the far shell (folder names hold spaces); the list goes over rsync itself
        p = run(["rsync", "-t", "--size-only", "--partial", f"--files-from={lst}", "-e", "ssh " + " ".join(SSH_OPTS),
                 f"{host}:{shlex.quote(path.rstrip('/') + '/')}", str(root) + "/"],
                capture_output=True, text=True, timeout=COPY_TIMEOUT_S)
    finally:
        lst.unlink(missing_ok=True)
    if p.returncode != 0:
        raise OSError((p.stderr or p.stdout or f"rsync stopped with code {p.returncode}").strip().splitlines()[-1][:200])
    short = [f["path"] for f in need if not _have(root / f["path"], f["size"])]
    if short:
        raise OSError(f"{len(short)} file(s) did not arrive whole, e.g. {short[0]}")
    return sum(int(f["size"]) for f in need)


COPY_TRIES = 3
MOVED_WORDS = ("vanished", "did not arrive whole", "No such file")


def drop_stale_twins(root: Path, files: list[dict]) -> int:
    """A frame the source has since packed (x.fit -> x.fit.fz) or unpacked may sit in the cache under its old name
    too; only the name the source lists now is kept, so no frame is searched twice. Cache copies only."""
    n = 0
    for f in files:
        here = root / f["path"]
        base = here.with_name(original_name(here.name))
        for twin in {base, base.with_name(base.name + ".fz"), base.with_name(base.name + ".zst")} - {here}:
            if twin.is_file():
                twin.unlink(missing_ok=True)
                n += 1
    return n


def copy_rig(src: Source, files: list[dict], fetch) -> int:
    """Each file over the rig API (``fetch(rel) -> a readable response``) to a .part, renamed when whole."""
    root = src.cache_root()
    n = 0
    for f in files:
        dest = root / f["path"]
        if _have(dest, f["size"]):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with fetch(f["path"]) as r, open(part, "wb") as out:
            shutil.copyfileobj(r, out, 1 << 20)
        got = part.stat().st_size
        if got != int(f["size"]):
            part.unlink(missing_ok=True)
            raise OSError(f"{f['path']}: arrived {got} bytes, not {f['size']}")
        os.replace(part, dest)
        n += int(f["size"])
    return n


# ------------------------------------------------------------------ the whole gather
def gather(target: str, paused: bool, nas_folders, others: list[Source], *, get=None, fetch=None,
           run=subprocess.run, say=lambda line: None) -> Gathered:
    """The folders to search for ``target``. ``nas_folders()``: the NAS folders (called only when not paused; may raise
    OSError when the NAS cannot be read: then the NAS is listed as not reached). Backups are asked only when the NAS
    is paused or gave nothing; the rig always (its newest nights are on no NAS)."""
    g = Gathered(paused=paused)
    taken: set[str] = set()   # file names already provided by an earlier source

    def note(name: str, kind: str, where: str, names: list[str], copied: int = 0) -> None:
        nights: dict = {}
        for f in names:
            n = night_of(f)
            if n:
                nights[n] = nights.get(n, 0) + 1
                g.by_night.setdefault(n, {})
                g.by_night[n][name] = g.by_night[n].get(name, 0) + 1
        g.used.append({"name": name, "kind": kind, "where": where, "frames": len(names), "nights": sorted(nights),
                       "copied_mb": round(copied / 1e6, 1)})

    if not paused and nas_folders is not None:
        try:
            dirs = list(nas_folders())
            names = [f.name for d in dirs for f in Path(d).iterdir()
                     if f.is_file() and any(f.name.startswith(f"{k}_{n}_") for k in ("Light", "Preview")
                                            for n in name_variants(target)) and original_name(f.name).endswith(".fit")]
            g.folders += dirs
            taken |= {original_name(n) for n in names}
            note("NAS", "nas", ", ".join(map(str, dirs[:3])) + (" …" if len(dirs) > 3 else ""), names)
        except OSError as e:
            g.unreachable.append({"name": "NAS", "kind": "nas", "where": "", "why": str(e)[:200]})
    for src in others:
        if src.kind == "backup" and not paused and any(u["frames"] for u in g.used if u["kind"] == "nas"):
            continue   # the NAS answered: its backup copy holds nothing it does not
        try:
            for attempt in range(1, COPY_TRIES + 1):
                say(f"{src.name}: listing {target}'s frames")
                d = list_backup(src, target, run) if src.kind == "backup" else list_rig(src, target, get)
                lights = [f for f in clean_listing(d.get("files")) if original_name(Path(f["path"]).name) not in taken
                          and Path(f["path"]).parts[0] == "Light"]
                darks = matching_darks(lights, [x for x in clean_listing(d.get("darks")) if x["path"].startswith("Dark/")])
                try:
                    if lights:
                        mb = sum(int(f["size"]) for f in lights + darks) / 1e6
                        say(f"{src.name}: {len(lights)} frames and {len(darks)} darks ({mb:.0f} MB, cached ones skipped)")
                        copied = (copy_backup(src, lights + darks, run) if src.kind == "backup"
                                  else copy_rig(src, lights + darks, fetch))
                    else:
                        copied = 0
                    break
                except OSError as e:
                    # M 31 once lost 8 nights when the backup's own packing (squeeze) renamed x.fit to
                    # x.fit.fz between the listing and the copy. A file that moved on is listed again and fetched
                    # under its new name; anything else, or the last try, is said in the report as before.
                    if attempt == COPY_TRIES or not any(w in str(e) for w in MOVED_WORDS):
                        raise
                    say(f"{src.name}: a file moved during the copy ({str(e)[:80]}); listing again ({attempt + 1}/{COPY_TRIES})")
            drop_stale_twins(src.cache_root(), lights + darks)
            now = time.time()
            for f in darks:   # used now: the last darks the size trim drops (atime is not kept on every disk)
                try:
                    os.utime(src.cache_root() / f["path"], (now, now))
                except OSError:
                    pass
            dirs = sorted({src.cache_root() / Path(f["path"]).parent for f in lights})
            g.folders += dirs
            g.cached += dirs
            taken |= {original_name(Path(f["path"]).name) for f in lights}
            note(src.name, src.kind, src.where, [Path(f["path"]).name for f in lights], copied)
        except Exception as e:  # noqa: BLE001 - a source away is said in the report, the others still used
            g.unreachable.append({"name": src.name, "kind": src.kind, "where": src.where, "why": str(e)[:200]})
    share_darks(g)
    return g


def share_darks(g: Gathered) -> int:
    """A rig may keep no Dark folder: darks fetched from one source serve another source's
    lights of the same setup: linked (not copied) into that source's own Dark folder, where calib looks for them.
    Returns files linked."""
    roots = {}
    for d in g.cached:
        for p in Path(d).parents:
            if p.name == "Autorun" and p.parent.parent == CACHE:
                roots[p] = None
                break
    n = 0
    for root in roots:
        want = {setup_of(f.name) for d in g.cached if Path(d).is_relative_to(root) for f in Path(d).glob("*.fit*")} - {None}
        have = {f.name for f in (root / "Dark").glob("*")} if (root / "Dark").is_dir() else set()
        for other in roots:
            if other == root or not (other / "Dark").is_dir():
                continue
            for f in (other / "Dark").glob("*.fit*"):
                if f.name in have or setup_of(f.name) not in want or f.name.endswith(".part"):
                    continue
                (root / "Dark").mkdir(parents=True, exist_ok=True)
                try:
                    os.link(f, root / "Dark" / f.name)
                except OSError:
                    shutil.copy2(f, root / "Dark" / f.name)
                have.add(f.name)
                n += 1
    return n


def drop(g: Gathered, target: str, keep: bool = False) -> int:
    """After a job: the target's fetched lights out of the cache (keep=True: left); darks trimmed to DARK_CACHE_GB.
    Returns files removed. Only files under CACHE are ever touched."""
    n = 0
    if not keep:
        names = name_variants(target)
        for d in g.cached:
            d = Path(d)
            if not d.resolve().is_relative_to(CACHE.resolve()):
                continue
            for f in list(d.glob("*")):
                if f.is_file() and any(f.name.startswith(f"{k}_{x}_") for k in ("Light", "Preview") for x in names):
                    f.unlink(missing_ok=True)
                    n += 1
            try:
                while d != CACHE and not any(d.iterdir()) and d.resolve().is_relative_to(CACHE.resolve()):
                    d.rmdir()
                    d = d.parent
            except OSError:
                pass
    n += trim_darks()
    return n


def trim_darks(limit_gb: float | None = None) -> int:
    limit = (DARK_CACHE_GB if limit_gb is None else limit_gb) * 1e9
    files = sorted((f for f in CACHE.glob("*/Autorun/Dark/*") if f.is_file()), key=lambda f: f.stat().st_mtime)
    total, n = sum(f.stat().st_size for f in files), 0
    for f in files:
        if total <= limit:
            break
        total -= f.stat().st_size
        f.unlink(missing_ok=True)
        n += 1
    return n
