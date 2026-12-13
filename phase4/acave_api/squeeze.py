"""The science copy: every frame and recording fingerprinted when it is written, then kept losslessly compressed
on the rig.

Any recording that can be compressed is compressed, as long as data quality is not affected and no corruption of
the data can occur in the process. And (audit integrity, science repeatability): each file's SHA-256 is taken as soon as the rig has finished writing it, before any copy or
compression; everything later is checked against that capture fingerprint.

Forms (all lossless; nothing is ever quantized, nothing is encrypted)
  x.ser.zst   recordings (SER, AVI, raw, uncompressed TIF) and FITS without astropy: zstd of the original bytes.
              Byte-identical: `zstd -d` anywhere gives the original back, checked against the capture SHA-256.
  x.fit.fz    the FITS working copy: the standard FITS tiled-image compression (fpack / astropy CompImageHDU),
              GZIP_2 by default (measured best on a 2600MC frame), integer images only, with CHECKSUM/DATASUM.
              astropy, CFITSIO, DS9 and Siril open it in place. Every pixel and every header card is checked to
              round-trip, and the original header block is kept (zlib, in the manifest), so the rig rebuilds the
              byte-identical original from it: that rebuild is checked against the capture SHA-256 before the
              original is ever removed. The NAS keeps the original bytes (the plain file or the .zst); which form
              the NAS holds is recorded per file (``nas_form``).

The manifest: ``squeeze-manifest.jsonl`` in each folder (append-only, fsync'd; copied to the NAS with the files):
``fp`` the capture fingerprint {name, size, mtime, sha256, when: capture|later}, ``pack`` how the file is kept now,
``skip`` a file that gains under 10 %, ``note`` anything else. A later line about a name replaces an earlier one.

Never touching files in use: only files older than the minimum age, not open by any process (/proc/*/fd), with a size
and time unchanged from fingerprint to removal; compression runs only while the rig is idle (no plan, recording, Sun
watch, calibration, motion) at low CPU and disk priority, stops at once when the rig gets busy, and keeps the install
reserve (gallery.KEEP_FREE) free. Every failure keeps the original and is logged and journaled.

Reading: ``open_original(p)`` (a stream of the original bytes), ``plain_path(p)`` (a plain file: the original, or an
unpacked copy in the cache, deleted some hours after its last use), ``fits.read_header``/``read_image`` read .fz in
place. ``p`` may be the original name (x.fit) of a file kept packed.

Exact restore of a .fz: the original header block (every 2880-byte header block of the primary HDU, zlib +
base64, ``hdr_zb64``) is kept in the folder's manifest; ``unpack`` rebuilds header + stored pixels + zero padding and
checks the SHA-256. A FITS whose rebuild is not byte-identical (extra HDUs, non-zero padding, scaled floats) is packed
as .zst instead. Keep each folder's manifest with its files: without it a .fz is only pixel-identical (``unpack``
says so plainly and writes nothing unless ``--pixel-copy``).

Command line (a Mac with the NAS copy, the backup computer, any Linux/macOS box with python3, numpy, astropy for .fz,
and the zstd tool):
  python -m acave_api.squeeze unpack <file|folder> [--out DIR] [--remove-packed] [--pixel-copy]
  python -m acave_api.squeeze verify <file|folder>
  python -m acave_api.squeeze pack-archive <root> [--dry-run] [--only SUBDIR] [--keep-free-gb 50] [--fits-zst]
      a NAS-layout archive packed in place (only AstroFits, Autorun, Sun, Moon, Live, Other recordings, solar, Allsky;
      never Documents, git or anything else), oldest first, resumable, log in <root>/.squeeze/log;
      one manifest per folder, as on the rig
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

log = logging.getLogger(__name__)

ZST, FZ = ".zst", ".fz"
PACKED = (ZST, FZ)
MANIFEST = "squeeze-manifest.jsonl"
FITS_EXT = (".fit", ".fits", ".fts")
RAW_EXT = (".ser", ".avi", ".raw", ".bin", ".tif", ".tiff")
SCIENCE_EXT = FITS_EXT + RAW_EXT
MIN_BYTES = 1_000_000          # sidecars and small files stay as they are
MIN_GAIN = 0.10                # a file that gains under 10 % is left as it is (and not tried again)
SETTLE_S = 30.0                # a file this new may still be being written: no fingerprint yet
CAPTURE_WINDOW_S = 3600.0      # fingerprinted within this of its last write: "capture", else "later" (back-filled)
CHUNK = 4 << 20
TMP_TAG = ".squeeze-part"
KEEP_FREE = 9_000_000_000      # gallery.KEEP_FREE: the install reserve
STRUCTURAL = ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "EXTEND", "BZERO", "BSCALE")

# the folders the page switches (key: label, folders under the data folder)
FOLDERS = {
    "sun": ("Sun", ["Sun"]),
    "moon": ("Moon", ["Moon"]),
    "light": ("Autorun/Light", ["Autorun/Light"]),
    "calibration": ("Autorun/Dark, Flat, Bias", ["Autorun/Dark", "Autorun/Flat", "Autorun/Bias"]),
    "other": ("Other recordings", ["Other recordings"]),
    "preview": ("Preview", ["Preview"]),
}
FINGERPRINT_ROOTS = ("Sun", "Moon", "Autorun", "Other recordings", "Preview")

DEFAULTS = {
    "enabled": False,                 # compression: off until the user turns it on
    "fingerprint": True,              # capture fingerprints: read-only, always on unless turned off
    "folders": {"sun": True, "moon": True, "light": True, "calibration": False, "other": True, "preview": False},
    "level_recordings": 9,            # zstd: SER 2.94x (L9) vs 2.52x (L3) on a 442 MB spot recording, same opening time
    "level_fits": 6,                  # zstd form of FITS (byte-identical): 1.87x on a 2600MC light
    "fits_form": "fz",                # "fz" (tiled, read in place) or "zst"
    "fz_type": "GZIP_2",              # GZIP_2 2.17x / RICE_1 1.73x on a 2600MC light
    # .fz at once (its rebuild is checked byte-identical against the capture SHA-256, so it is a file of record);
    # False: FITS stay .zst until the NAS holds their original bytes, then become .fz
    "fz_without_nas_original": True,
    "min_age_min": 60,
    "cache_gb": 20.0,
    "cache_idle_h": 6.0,
    "scrub_days": 7,
    "scrub_sample": 20,
    "threads": 2,
}

_lock = threading.RLock()
_cfg = {"cache_dir": None, "cache_max": int(DEFAULTS["cache_gb"] * 1e9), "keep_free": KEEP_FREE, "opens": []}
_key_locks: dict[str, threading.Lock] = {}


# ------------------------------------------------------------------------------------------------ names
def original_name(name: str) -> str:
    """Light_x.fit.fz -> Light_x.fit, sun_x.ser.zst -> sun_x.ser (any other name is its own)."""
    for ext in PACKED:
        if name.endswith(ext) and name[: -len(ext)].lower().endswith(SCIENCE_EXT):
            return name[: -len(ext)]
    return name


def is_packed_name(name: str) -> bool:
    return original_name(name) != name


def form_of(p: Path) -> str:
    return "fz" if str(p).endswith(FZ) else "zst" if str(p).endswith(ZST) else "plain"


def packed_of(p: Path | str) -> Path | None:
    """The packed file for ``p``: ``p`` itself when it is one, else the .fz/.zst beside a missing original."""
    p = Path(p)
    if is_packed_name(p.name):
        return p if p.is_file() else None
    if p.is_file():
        return None
    for ext in (FZ, ZST):
        q = p.with_name(p.name + ext)
        if q.is_file():
            return q
    return None


def locate(p: Path | str) -> Path:
    """The file on disk for ``p`` (its packed form when only that is there)."""
    p = Path(p)
    return packed_of(p) or p


def exists(p: Path | str) -> bool:
    return Path(p).is_file() or packed_of(p) is not None


def stat(p: Path | str) -> os.stat_result:
    """The file's stat (of its packed form: its time is the original's)."""
    return os.stat(locate(p))


def originals(folder: Path, pattern: str) -> list[Path]:
    """``folder.glob(pattern)`` that also finds files kept packed, each under its original name (once)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    import fnmatch  # noqa: PLC0415
    out: dict[str, Path] = {}
    leaf = pattern.rsplit("/", 1)[-1]
    for q in folder.glob(pattern if pattern.endswith("*") else pattern + "*"):
        n = original_name(q.name)
        if fnmatch.fnmatch(n, leaf) and q.is_file() and not q.name.startswith("."):
            o = q.with_name(n)
            out.setdefault(str(o), o)
    return sorted(out.values())


# --------------------------------------------------------------------------------------------- manifest
_mcache: dict[str, tuple[tuple, dict]] = {}


def manifest_path(folder: Path) -> Path:
    return Path(folder) / MANIFEST


def read_manifest(folder: Path) -> dict[str, dict]:
    """{original name: {"fp": entry, "pack": entry, "skip": entry, ...}}: the latest line of each kind per name."""
    m = manifest_path(folder)
    try:
        st = m.stat()
    except FileNotFoundError:
        return {}
    key = (st.st_size, st.st_mtime_ns)
    with _lock:
        hit = _mcache.get(str(m))
        if hit and hit[0] == key:
            return hit[1]
    out: dict[str, dict] = {}
    with open(m, encoding="utf-8") as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except ValueError:
                continue   # a line cut by a power loss: the lines before and after it stand
            if not isinstance(e, dict) or "name" not in e or "ev" not in e:
                continue
            rec = out.setdefault(e["name"], {})
            if e["ev"] == "unpack":
                rec.pop("pack", None)
            rec[e["ev"]] = e
    with _lock:
        _mcache[str(m)] = (key, out)
    return out


def entry(p: Path | str) -> dict:
    p = Path(p)
    return read_manifest(p.parent).get(original_name(p.name), {})


def append(folder: Path, e: dict) -> dict:
    e = {"utc": _utc(), **e}
    m = manifest_path(folder)
    line = json.dumps(e, separators=(",", ":")) + "\n"
    with _lock:
        fd = os.open(m, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)
    return e


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t if t is not None else time.time()))


def _fsync_dir(d: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def sha256_file(p: Path, busy=None) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(p, "rb") as fh:
        while True:
            b = fh.read(CHUNK)
            if not b:
                return h.hexdigest(), n
            h.update(b)
            n += len(b)
            if busy and busy():
                raise Paused(busy())


class Paused(Exception):
    """The rig got busy: the file is left as it was."""


class Failed(Exception):
    """A check failed: the original is kept."""


# ------------------------------------------------------------------------------------------- the tools
def zstd_bin() -> str | None:
    return shutil.which("zstd")


def _low(cmd: list[str]) -> list[str]:
    """CPU and disk at the lowest priority."""
    pre = []
    if shutil.which("ionice"):
        pre += ["ionice", "-c3"]
    if shutil.which("nice"):
        pre += ["nice", "-n", "19"]
    return pre + cmd


def have_astropy() -> bool:
    try:
        import astropy.io.fits  # noqa: F401,PLC0415
        return True
    except Exception:  # noqa: BLE001
        return False


class Unpacker(io.RawIOBase):
    """The original bytes of a .zst, streamed (zstd -dc); at the end the SHA-256 and size are checked against the
    manifest when known: a mismatch raises OSError instead of ending quietly (a download is never cut short silently)."""

    def __init__(self, packed: Path, sha256: str = "", size: int | None = None) -> None:
        z = zstd_bin()
        if not z:
            raise FileNotFoundError("zstd is not installed: cannot open a compressed file")
        self.packed, self.want, self.size = Path(packed), sha256, size
        self.proc = subprocess.Popen([z, "-q", "-dc", "--", str(packed)], stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
        self.h, self.n, self.done = hashlib.sha256(), 0, False

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        if self.done:
            return 0
        k = self.proc.stdout.readinto(b)
        if k:
            self.h.update(memoryview(b)[:k])
            self.n += k
            return k
        self.done = True
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise OSError(f"{self.packed.name}: zstd could not decode it: {err.strip()[:200]}")
        if self.size is not None and self.n != self.size:
            raise OSError(f"{self.packed.name}: {self.n} bytes decoded, the original had {self.size}")
        if self.want and self.h.hexdigest() != self.want:
            raise OSError(f"{self.packed.name}: decoded bytes differ from the original's SHA-256")
        return 0

    def close(self) -> None:
        if not self.closed:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            for f in (self.proc.stdout, self.proc.stderr):
                with contextlib.suppress(Exception):
                    f.close()
        super().close()


def _zstd_compress(src: Path, dst: Path, level: int, threads: int, busy=None) -> tuple[str, int]:
    """src -> dst (zstd, content checksum on); the SHA-256 and size of what was read from src."""
    z = zstd_bin()
    if not z:
        raise Failed("zstd is not installed")
    cmd = _low([z, "-q", f"-{int(level)}", f"-T{max(1, int(threads))}", "--check", "-c", "-"])
    h, n = hashlib.sha256(), 0
    with open(dst, "wb") as out, open(src, "rb") as fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.PIPE)
        try:
            last = time.monotonic()
            while True:
                b = fh.read(CHUNK)
                if not b:
                    break
                h.update(b)
                n += len(b)
                proc.stdin.write(b)
                if busy and time.monotonic() - last > 1.0:
                    last = time.monotonic()
                    why = busy()
                    if why:
                        raise Paused(why)
            proc.stdin.close()
            err = proc.stderr.read().decode(errors="replace")
            proc.stderr.close()
            if proc.wait() != 0:
                raise Failed(f"zstd: {err.strip()[:200]}")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise
        out.flush()
        os.fsync(out.fileno())
    return h.hexdigest(), n


def _written(tmp: Path) -> None:
    """Called with each compressed temporary file before it is checked (tests corrupt it here)."""


# ----------------------------------------------------------------------------------------- FITS (.fz)
def header_block(p: Path) -> bytes:
    """The primary header as written (cards to END, padded to 2880)."""
    out = b""
    with open(p, "rb") as fh:
        while True:
            b = fh.read(2880)
            if len(b) < 2880:
                raise Failed(f"{p.name}: not a FITS file (no END card)")
            out += b
            for i in range(0, 2880, 80):
                c = b[i:i + 80]
                if c[:3] == b"END" and not c[3:].strip():
                    return out


def _cards(block: bytes) -> list[str]:
    out = []
    for i in range(0, len(block), 80):
        c = block[i:i + 80].decode("ascii", "replace")
        if c.startswith("END") and not c[3:].strip():
            break
        out.append(c)
    return out


def fits_kind(p: Path) -> str:
    """"int" (an integer image fit for .fz), "float", or "other" (several HDUs, no image, ...)."""
    try:
        cards = _cards(header_block(p))
    except (Failed, OSError):
        return "other"
    from .fits import parse_value  # noqa: PLC0415
    h = {c[:8].strip(): parse_value(c) for c in cards if c[8:10] == "= "}
    bitpix, naxis = h.get("BITPIX"), h.get("NAXIS")
    if naxis not in (2, 3) or h.get("EXTEND") is True and _has_extension(p, cards, h):
        return "other"
    return "int" if bitpix in (8, 16, 32) else "float" if bitpix in (-32, -64) else "other"


def _has_extension(p: Path, cards: list[str], h: dict) -> bool:
    n = abs(int(h["BITPIX"])) // 8
    for k in range(1, int(h["NAXIS"]) + 1):
        n *= int(h.get(f"NAXIS{k}") or 0)
    end = len(header_block(p)) + -(-n // 2880) * 2880
    return p.stat().st_size > end


def _fz_write(src: Path, dst: Path, ctype: str) -> None:
    import warnings  # noqa: PLC0415

    from astropy.io import fits as afits  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # read scaled: astropy then stores unsigned 16/32-bit pixels with their BZERO itself (given the raw signed
        # pixels and the header, astropy 8 drops BZERO from the .fz; the check below catches it)
        with afits.open(src, memmap=False, uint=True) as hd:
            hdr, data = hd[0].header.copy(), hd[0].data
            if data is None or data.dtype.kind not in "iu":
                raise Failed("not an integer image (or scaled by BZERO/BSCALE to non-integers)")
            for k in ("BZERO", "BSCALE"):
                hdr.remove(k, ignore_missing=True)
            comp = afits.CompImageHDU(data=data, header=hdr, compression_type=ctype)
            afits.HDUList([afits.PrimaryHDU(), comp]).writeto(dst, checksum=True, overwrite=True)
    with open(dst, "rb+") as fh:
        os.fsync(fh.fileno())


def _fz_raw(p: Path):
    """The stored integer pixels of a .fz (no BZERO applied), and its image header."""
    import warnings  # noqa: PLC0415

    from astropy.io import fits as afits  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with afits.open(p, do_not_scale_image_data=True, memmap=False) as hd:
            return hd[1].data.copy(), hd[1].header.copy()


def _rebuild(block: bytes, raw) -> bytes:
    """The original FITS bytes from its header block and its stored pixels (big-endian, padded with zeros)."""
    body = raw.astype(raw.dtype.newbyteorder(">"), copy=False).tobytes()
    return block + body + b"\0" * (-len(body) % 2880)


def _fz_verify(src_block: bytes, fz: Path, capture_sha: str) -> dict:
    """Every pixel, every card, CHECKSUM/DATASUM, and the byte-identical rebuild. Failed on any difference."""
    import warnings  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    from astropy.io import fits as afits  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("error", afits.verify.VerifyWarning)
        try:
            with afits.open(fz, checksum=True, do_not_scale_image_data=True, memmap=False) as hd:
                raw, h = hd[1].data.copy(), hd[1].header
                cards = [c.image for c in h.cards]
        except Exception as exc:  # noqa: BLE001 - a CHECKSUM/DATASUM warning is a failure here
            raise Failed(f".fz did not read back cleanly: {exc}") from None
    from .fits import parse_value  # noqa: PLC0415
    orig = _cards(src_block)
    oh = {c[:8].strip(): parse_value(c) for c in orig if c[8:10] == "= "}
    bitpix = int(oh["BITPIX"])
    if raw.dtype.kind not in "iu" or raw.dtype.itemsize != abs(bitpix) // 8:
        raise Failed(f"pixel type {raw.dtype} for BITPIX {bitpix}")
    shape = tuple(int(oh[f"NAXIS{k}"]) for k in range(int(oh["NAXIS"]), 0, -1))
    if raw.shape != shape:
        raise Failed(f"shape {raw.shape} != {shape}")
    missing = [c for c in orig if c[:8].strip() not in STRUCTURAL and c not in cards]
    if missing:
        raise Failed(f"{len(missing)} header card(s) changed, e.g. {missing[0].strip()[:60]}")
    # the physical values (BZERO/BSCALE applied, as every reader shows them) must be the original's too
    bzero, bscale = float(oh.get("BZERO", 0) or 0), float(oh.get("BSCALE", 1) or 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with afits.open(fz, memmap=False) as hs:
            scaled = hs[1].data
            step = max(1, (1 << 22) // max(1, int(np.prod(raw.shape[1:]))))
            for i in range(0, raw.shape[0], step):
                want_v = raw[i:i + step].astype(np.float64) * bscale + bzero
                if not np.array_equal(np.asarray(scaled[i:i + step], dtype=np.float64), want_v):
                    raise Failed("the scaled pixel values (BZERO/BSCALE) changed")
    # every pixel: the rebuild from the stored pixels must be the original byte for byte (capture SHA-256), which
    # also proves each pixel value; without a capture SHA, the pixels are compared with the original file directly
    rebuilt = hashlib.sha256(_rebuild(src_block, raw)).hexdigest()
    return {"pixels": int(np.prod(raw.shape)), "cards": len(orig), "byte_identical": rebuilt == capture_sha,
            "rebuilt_sha256": rebuilt}


# ------------------------------------------------------------------------------------- fingerprinting
def fingerprint(p: Path, when: str | None = None, busy=None, now: float | None = None) -> dict:
    """The file's SHA-256, size and time into its folder's manifest (``when``: capture | later)."""
    p = Path(p)
    st0 = p.stat()
    sha, n = sha256_file(p, busy)
    st1 = p.stat()
    if (st0.st_size, st0.st_mtime_ns) != (st1.st_size, st1.st_mtime_ns) or n != st1.st_size:
        raise Failed(f"{p.name} changed while it was read")
    now = time.time() if now is None else now
    if when is None:
        when = "capture" if now - st1.st_mtime < CAPTURE_WINDOW_S else "later"
    e = {"ev": "fp", "name": p.name, "size": n, "mtime": st1.st_mtime, "mtime_utc": _utc(st1.st_mtime),
         "sha256": sha, "when": when}
    if when == "later":
        e["note"] = f"fingerprinted later, {time.strftime('%Y-%m-%d', time.gmtime(now))}"
    return append(p.parent, e)


def _fp_current(p: Path, st: os.stat_result, rec: dict) -> dict | None:
    fp = rec.get("fp")
    if fp and fp.get("size") == st.st_size and abs(float(fp.get("mtime", 0)) - st.st_mtime) < 1e-3:
        return fp
    return None


# ------------------------------------------------------------------------------------------- packing
def pack(p: Path, form: str, level: int = 9, threads: int = 2, ctype: str = "GZIP_2", busy=None,
         keep_free: int = KEEP_FREE, nas_form: str = "pending", min_gain: float = MIN_GAIN) -> dict:
    """One plain file into its packed form, checked; the original removed only after every check passed.
    Returns the manifest entry (ev pack or skip). Raises Paused (rig busy) or Failed (original kept)."""
    p = Path(p)
    if p.is_symlink() or not p.is_file():
        raise Failed(f"{p.name}: not a plain file")
    folder = p.parent
    st0 = p.stat()
    rec = read_manifest(folder).get(p.name, {})
    fp = _fp_current(p, st0, rec)
    if fp is None:   # no capture fingerprint for this version of the file: taken now (marked "later")
        fp = fingerprint(p, busy=busy)
    if shutil.disk_usage(folder).free - st0.st_size < keep_free:
        raise Failed(f"not enough room to pack {p.name} and keep {keep_free // 1_000_000_000} GB free")
    final = p.with_name(p.name + (FZ if form == "fz" else ZST))
    if final.exists():
        raise Failed(f"{final.name} is already there")
    tmp = p.with_name(f".{p.name}{TMP_TAG}{os.getpid()}")
    t0 = time.monotonic()
    out: dict = {"ev": "pack", "name": p.name, "file": final.name, "form": form, "size": st0.st_size,
                 "mtime": st0.st_mtime, "sha256": fp["sha256"], "fp_when": fp.get("when")}
    try:
        if form == "fz":
            block = header_block(p)
            sha, n = sha256_file(p, busy)   # the original still is what was captured
            if sha != fp["sha256"]:
                raise Failed(f"{p.name} differs from its capture fingerprint: left as it is")
            try:
                _fz_write(p, tmp, ctype)
            except Failed:
                raise
            except Exception as exc:  # noqa: BLE001 - astropy could not write it: the original stays
                raise Failed(f".fz could not be written: {exc}") from None
            out.update(method=f"fz-{ctype}", hdr_zb64=base64.b64encode(zlib.compress(block, 9)).decode())
        else:
            sha, n = _zstd_compress(p, tmp, level, threads, busy)
            if sha != fp["sha256"]:
                raise Failed(f"{p.name} differs from its capture fingerprint: left as it is")
            out.update(method=f"zstd-{int(level)}")
            if p.name.lower().endswith(FITS_EXT):
                out["fits_kind"] = fits_kind(p)   # an integer image may become the .fz working copy later
        out["secs"] = round(time.monotonic() - t0, 2)
        _written(tmp)
        psize = tmp.stat().st_size
        if psize > st0.st_size * (1 - min_gain):
            tmp.unlink(missing_ok=True)
            return append(folder, {"ev": "skip", "name": p.name, "size": st0.st_size, "mtime": st0.st_mtime,
                                   "why": f"gains {100 * (1 - psize / st0.st_size):.0f} % (under {min_gain:.0%})"})
        # the checks, on the bytes now on disk
        t1 = time.monotonic()
        psha, _ = sha256_file(tmp)
        if form == "fz":
            v = _fz_verify(block, tmp, fp["sha256"])
            if not v["byte_identical"]:   # every pixel and card, but not the file of record: zstd for this one
                tmp.unlink(missing_ok=True)
                log.info("science copy: %s: .fz rebuild not byte-identical: zstd instead", p.name)
                return pack(p, "zst", level, threads, ctype, busy, keep_free, nas_form, min_gain)
            out.update(pixels=v["pixels"], cards=v["cards"], byte_identical=True)
        else:
            with Unpacker(tmp, fp["sha256"], st0.st_size) as u:
                while u.read(CHUNK):
                    pass
            out["byte_identical"] = True
        out["verify_secs"] = round(time.monotonic() - t1, 2)
        st1 = p.stat()
        if (st0.st_size, st0.st_mtime_ns) != (st1.st_size, st1.st_mtime_ns):
            raise Failed(f"{p.name} changed while it was packed")
        os.chmod(tmp, st0.st_mode & 0o777)
        os.utime(tmp, ns=(st0.st_atime_ns, st0.st_mtime_ns))   # the packed file carries the original's time
        out.update(packed_size=psize, packed_sha256=psha, ratio=round(st0.st_size / psize, 3), nas_form=nas_form)
        os.rename(tmp, final)
        _fsync_dir(folder)
        e = append(folder, out)
        st2 = p.stat()
        if (st0.st_size, st0.st_mtime_ns) != (st2.st_size, st2.st_mtime_ns):   # written to at the last moment
            final.unlink(missing_ok=True)
            append(folder, {"ev": "unpack", "name": p.name, "why": "the original changed: packed copy dropped"})
            raise Failed(f"{p.name} changed while it was packed")
        p.unlink()
        _fsync_dir(folder)
        return e
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def zst_to_fz(z: Path, ctype: str = "GZIP_2", busy=None, keep_free: int = KEEP_FREE, nas_form: str = "zst") -> dict:
    """A FITS kept as .zst (whose original bytes are now safe on the NAS) into the .fz working copy; the .zst is
    removed only after the .fz is checked against the capture fingerprint."""
    z = Path(z)
    name = original_name(z.name)
    folder = z.parent
    rec = read_manifest(folder).get(name, {})
    pk = rec.get("pack") or {}
    if pk.get("form") != "zst" or not pk.get("sha256"):
        raise Failed(f"{z.name}: no manifest record")
    plain = folder / f".{name}{TMP_TAG}plain{os.getpid()}"
    try:
        with Unpacker(z, pk["sha256"], pk["size"]) as u, open(plain, "wb") as out:
            while True:
                b = u.read(CHUNK)
                if not b:
                    break
                out.write(b)
                if busy and busy():
                    raise Paused(busy())
        os.utime(plain, (pk["mtime"], pk["mtime"]))
        # pack() reads the fingerprint of the plain name; give it this file under its own manifest name
        fz = folder / (name + FZ)
        if fz.exists():
            raise Failed(f"{fz.name} is already there")
        tmp = folder / f".{name}{TMP_TAG}{os.getpid()}"
        block = header_block(plain)
        t0 = time.monotonic()
        try:
            _fz_write(plain, tmp, ctype)
            _written(tmp)
            v = _fz_verify(block, tmp, pk["sha256"])
            if not v["byte_identical"]:
                raise Failed(f"{name}: the .fz rebuild is not byte-identical: kept as .zst")
            psize = tmp.stat().st_size
            psha, _ = sha256_file(tmp)
            os.chmod(tmp, z.stat().st_mode & 0o777)
            os.utime(tmp, (pk["mtime"], pk["mtime"]))
            e = {k: pk[k] for k in ("size", "mtime", "sha256", "fp_when") if k in pk}
            e.update(ev="pack", name=name, file=fz.name, form="fz", method=f"fz-{ctype}",
                     hdr_zb64=base64.b64encode(zlib.compress(block, 9)).decode(), pixels=v["pixels"], cards=v["cards"],
                     byte_identical=True, packed_size=psize, packed_sha256=psha, ratio=round(pk["size"] / psize, 3),
                     secs=round(time.monotonic() - t0, 2), nas_form=nas_form, was=z.name)
            os.rename(tmp, fz)
            _fsync_dir(folder)
            e = append(folder, e)
            z.unlink()
            _fsync_dir(folder)
            return e
        finally:
            tmp.unlink(missing_ok=True)
    finally:
        plain.unlink(missing_ok=True)


def recover(folder: Path) -> list[str]:
    """After a reset mid-pack: our own temporary files go; an original with a packed copy beside it is finished only
    when the packed copy is recorded and decodes to the original's fingerprint, else the packed copy goes (the
    original is never the one removed)."""
    folder, notes = Path(folder), []
    for q in list(folder.iterdir()) if folder.is_dir() else []:
        if q.name.startswith(".") and TMP_TAG in q.name:
            q.unlink(missing_ok=True)
            notes.append(f"removed the unfinished {q.name}")
    man = read_manifest(folder)
    for q in list(folder.iterdir()):
        if not is_packed_name(q.name):
            continue
        orig = q.with_name(original_name(q.name))
        if not orig.is_file():
            continue
        pk = (man.get(orig.name) or {}).get("pack") or {}
        ok = False
        try:
            sha, n = sha256_file(orig)
            if pk.get("file") == q.name and pk.get("sha256") == sha and n == pk.get("size"):
                ok = verify_packed(q, pk)["ok"]
        except OSError:
            ok = False
        if ok:
            orig.unlink()
            notes.append(f"finished {q.name} (the original was removed after the check)")
        else:
            q.unlink()
            append(folder, {"ev": "unpack", "name": orig.name, "why": "unfinished packed copy removed; original kept"})
            notes.append(f"removed the unchecked {q.name}; {orig.name} kept")
    _fsync_dir(folder)
    return notes


# ------------------------------------------------------------------------------------- checking (scrub)
def verify_packed(q: Path, pk: dict | None = None) -> dict:
    """Decode a packed file and check it against its manifest: packed SHA-256, then the original's SHA-256 (zst: the
    decoded bytes; fz: the rebuild from the stored header and pixels). Never changes anything."""
    q = Path(q)
    pk = pk if pk is not None else (entry(q).get("pack") or {})
    if not pk:
        return {"ok": False, "file": q.name, "why": "no manifest record"}
    t0 = time.monotonic()
    try:
        psha, _ = sha256_file(q)
        if pk.get("packed_sha256") and psha != pk["packed_sha256"]:
            return {"ok": False, "file": q.name, "why": "the packed file's SHA-256 changed (bit rot or an edit)"}
        if form_of(q) == "zst":
            with Unpacker(q, pk["sha256"], pk["size"]) as u:
                while u.read(CHUNK):
                    pass
        else:
            block = zlib.decompress(base64.b64decode(pk["hdr_zb64"]))
            raw, _h = _fz_raw(q)
            if hashlib.sha256(_rebuild(block, raw)).hexdigest() != pk["sha256"]:
                return {"ok": False, "file": q.name, "why": "the rebuild differs from the capture SHA-256"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "file": q.name, "why": str(exc)[:200]}
    return {"ok": True, "file": q.name, "secs": round(time.monotonic() - t0, 2)}


# ---------------------------------------------------------------------------------- reading (transparent)
def configure(cache_dir: Path, cache_max: int | None = None, keep_free: int | None = None) -> None:
    with _lock:
        _cfg["cache_dir"] = Path(cache_dir)
        if cache_max is not None:
            _cfg["cache_max"] = int(cache_max)
        if keep_free is not None:
            _cfg["keep_free"] = int(keep_free)


def cache_dir() -> Path:
    d = _cfg["cache_dir"] or Path(tempfile.gettempdir()) / "acave-squeeze-cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _note_open(kind: str, size: int, secs: float, cached: bool) -> None:
    with _lock:
        _cfg["opens"] = (_cfg["opens"] + [{"utc": _utc(), "form": kind, "mb": round(size / 1e6, 1),
                                           "secs": round(secs, 2), "cached": cached}])[-30:]


def recent_opens() -> list[dict]:
    with _lock:
        return list(_cfg["opens"])


def plain_path(p: Path | str) -> Path:
    """A plain file with the original bytes: ``p`` itself when it is plain, else a checked copy in the cache
    (read-only; deleted some hours after its last use; the packed file is never changed)."""
    p = Path(p)
    q = packed_of(p)
    if q is None:
        return p
    pk = entry(q).get("pack") or {}
    sha = pk.get("sha256") or ""
    key = (sha[:20] if sha else hashlib.sha256(str(q.resolve()).encode()).hexdigest()[:20])
    dst = cache_dir() / f"{key}_{original_name(q.name)}"
    with _lock:
        kl = _key_locks.setdefault(str(dst), threading.Lock())
    with kl:
        if dst.is_file() and (not pk.get("size") or dst.stat().st_size == pk["size"]):
            os.utime(dst)   # last use: the idle expiry counts from here
            _note_open(form_of(q), dst.stat().st_size, 0.0, True)
            return dst
        size = int(pk.get("size") or q.stat().st_size * 4)
        trim_cache(need=size)
        if shutil.disk_usage(cache_dir()).free - size < _cfg["keep_free"]:
            raise OSError("not enough room to open this compressed file and keep the install reserve free")
        t0 = time.monotonic()
        tmp = dst.with_name(f".{dst.name}{TMP_TAG}{threading.get_ident()}")
        try:
            if form_of(q) == "zst":
                with Unpacker(q, sha, pk.get("size")) as u, open(tmp, "wb") as out:
                    shutil.copyfileobj(u, out, CHUNK)
            else:
                if not pk.get("hdr_zb64"):
                    raise FileNotFoundError(f"{q.name}: only the pixel-identical .fz is here (no stored header); "
                                            f"the byte-identical original is on the NAS")
                block = zlib.decompress(base64.b64decode(pk["hdr_zb64"]))
                raw, _h = _fz_raw(q)
                data = _rebuild(block, raw)
                if sha and hashlib.sha256(data).hexdigest() != sha:
                    raise OSError(f"{q.name}: the rebuild differs from the original's SHA-256")
                tmp.write_bytes(data)
                del data
            os.chmod(tmp, 0o444)
            if pk.get("mtime"):
                os.utime(tmp, (time.time(), pk["mtime"]))
            os.replace(tmp, dst)
            os.utime(dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        _note_open(form_of(q), dst.stat().st_size, time.monotonic() - t0, False)
        return dst


def open_original(p: Path | str):
    """A binary stream of the original bytes (plain file, cached copy, or a .zst decoded on the fly and checked
    against its SHA-256 at the end). ``p``: the plain, the packed or the original name."""
    p = Path(p)
    q = packed_of(p)
    if q is None:
        return open(p, "rb")
    pk = entry(q).get("pack") or {}
    if form_of(q) == "zst":
        dst = cache_dir() / f"{(pk.get('sha256') or '')[:20]}_{original_name(q.name)}"
        if pk.get("sha256") and dst.is_file() and dst.stat().st_size == pk.get("size"):
            os.utime(dst)
            return open(dst, "rb")
        return io.BufferedReader(Unpacker(q, pk.get("sha256", ""), pk.get("size")), CHUNK)
    return open(plain_path(q), "rb")


def original_size(p: Path | str) -> int:
    p = Path(p)
    q = packed_of(p)
    if q is None:
        return p.stat().st_size
    pk = entry(q).get("pack") or {}
    if pk.get("size"):
        return int(pk["size"])
    with open_original(q) as f:
        n = 0
        while True:
            b = f.read(CHUNK)
            if not b:
                return n
            n += len(b)


def header_block_of(p: Path | str) -> bytes | None:
    """The original primary header of a packed FITS (None for a plain file)."""
    q = packed_of(p)
    if q is None:
        return None
    pk = entry(q).get("pack") or {}
    if pk.get("hdr_zb64"):
        return zlib.decompress(base64.b64decode(pk["hdr_zb64"]))
    if form_of(q) == "zst":
        out = b""
        with Unpacker(q) as u:
            while True:
                b = u.read(2880)
                if len(b) < 2880:
                    raise ValueError(f"{q}: not a FITS file (no END card)")
                out += b
                if any(b[i:i + 3] == b"END" and not b[i + 3:i + 80].strip() for i in range(0, 2880, 80)):
                    return out
    from astropy.io import fits as afits  # noqa: PLC0415
    h = afits.getheader(q, 1)
    raw = ("".join(c.image for c in h.cards) + "END".ljust(80)).encode("ascii", "replace")
    return raw + b" " * (-len(raw) % 2880)


def fz_pixels(p: Path | str):
    """The stored pixels of a packed .fz FITS, read in place (no BZERO applied, native byte order)."""
    raw, _ = _fz_raw(packed_of(p))
    return raw


def trim_cache(need: int = 0, idle_s: float | None = None) -> int:
    """Expired copies (unused for ``idle_s``) out, then oldest-used first until under the size limit with ``need``
    more and the install reserve free. Returns bytes freed."""
    d = cache_dir()
    now, freed = time.time(), 0
    files = []
    for q in d.iterdir():
        try:
            st = q.stat()
        except OSError:
            continue
        if q.name.startswith(".") and now - st.st_mtime < 3600:
            continue   # being written
        files.append((st.st_mtime, st.st_size, q))
    files.sort()
    total = sum(f[1] for f in files)
    for mt, size, q in list(files):
        expired = idle_s is not None and now - mt > idle_s
        over = total + need > _cfg["cache_max"] or shutil.disk_usage(d).free - need < _cfg["keep_free"]
        if not (expired or over or q.name.startswith(".")):
            continue
        with contextlib.suppress(OSError):
            q.unlink()
            total -= size
            freed += size
    return freed


def cache_status() -> dict:
    d = cache_dir()
    files = [q.stat().st_size for q in d.iterdir() if q.is_file()]
    return {"files": len(files), "bytes": sum(files), "max_bytes": _cfg["cache_max"], "dir": str(d)}


def clear_cache() -> int:
    return trim_cache(need=1 << 62)


def remote_skip(p: Path) -> bool:
    """remote.py: a .fz working copy is not sent when the NAS already holds the original bytes (plain or .zst)."""
    p = Path(p)
    if not p.name.endswith(FZ) or not is_packed_name(p.name):
        return False
    try:
        return (entry(p).get("pack") or {}).get("nas_form") in ("plain", "zst")
    except OSError:
        return False


# ------------------------------------------------------------------------------------------ open files
def open_files() -> set[str] | None:
    """Every file open by a process this service can see (/proc/*/fd); None where there is no /proc."""
    proc = Path("/proc")
    if not (proc / "self" / "fd").is_dir():
        return None
    out: set[str] = set()
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        with contextlib.suppress(OSError):
            for fd in os.scandir(d / "fd"):
                with contextlib.suppress(OSError):
                    out.add(os.readlink(fd.path))
    return out


def _lower_priority() -> None:
    """This worker thread at the lowest CPU and disk priority (Linux: per thread)."""
    with contextlib.suppress(Exception):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
    with contextlib.suppress(Exception):
        import ctypes  # noqa: PLC0415
        import platform  # noqa: PLC0415
        nr = {"x86_64": 251, "aarch64": 30, "armv7l": 314, "armv6l": 314}.get(platform.machine())
        if nr and sys.platform.startswith("linux"):
            ctypes.CDLL(None, use_errno=True).syscall(nr, 1, threading.get_native_id(), 3 << 13)   # IOPRIO_CLASS_IDLE


# --------------------------------------------------------------------------------------------- service
class Squeezer:
    """The background worker: capture fingerprints (always, as files settle), back-fill and compression (only while
    the rig is idle), the weekly scrub, the cache expiry. ``busy()`` -> "" or why the rig is busy; ``journal(kind,
    text, **details)`` the daily audit record; ``alert(title, text, level)`` the phone; ``nas_has(rel)`` True when the
    NAS holds that path's current bytes (remote.py's checked ledger)."""

    IDLE_NEEDED_S = 120.0
    INTERVAL_S = 30.0

    def __init__(self, data_dir: Path, state_dir: Path, busy=lambda: "", journal=None, alert=None, nas_has=None,
                 clock=time.time) -> None:
        self.data_dir, self.dir = Path(data_dir), Path(state_dir) / "squeeze"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file, self.state_file = self.dir / "settings.json", self.dir / "state.json"
        self.busy, self.clock = busy, clock
        self.journal = journal or (lambda *a, **k: None)
        self.alert = alert or (lambda *a, **k: None)
        self.nas_has = nas_has or (lambda rel: False)
        self.settings = json.loads(json.dumps(DEFAULTS))
        with contextlib.suppress(OSError, ValueError):
            d = json.loads(self.file.read_text())
            for k, v in d.items():
                if k in DEFAULTS:
                    self.settings[k] = {**DEFAULTS["folders"], **v} if k == "folders" else v
        self.st = {"done": 0, "skipped": 0, "failed": 0, "bytes_in": 0, "bytes_out": 0, "fingerprinted": 0,
                   "backfilled": 0, "last_batch": None, "last_scrub": None, "last_scrub_utc": "", "failures": [],
                   "state": "off", "note": ""}
        with contextlib.suppress(OSError, ValueError):
            self.st.update(json.loads(self.state_file.read_text()))
        self.counts: dict = {}
        self._idle_since: float | None = None
        self._wake, self._stop = threading.Event(), threading.Event()
        self._work = threading.Lock()
        self._thread: threading.Thread | None = None
        self._apply_cache()

    # ---------------------------------------------------------------- settings
    def _apply_cache(self) -> None:
        configure(self.data_dir / ".squeeze-cache", int(float(self.settings["cache_gb"]) * 1e9), KEEP_FREE)

    def update_settings(self, changes: dict) -> dict:
        """Checked and saved; returns {changed: {key: [old, new]}} for the daily audit record."""
        if not isinstance(changes, dict):
            raise ValueError("needs a JSON object")
        new = json.loads(json.dumps(self.settings))
        for k, v in changes.items():
            if k not in DEFAULTS:
                raise ValueError(f"unknown setting: {k}")
            if k == "folders":
                if not isinstance(v, dict) or set(v) - set(FOLDERS):
                    raise ValueError(f"folders: on/off for {', '.join(FOLDERS)}")
                new["folders"].update({f: bool(x) for f, x in v.items()})
            elif k in ("enabled", "fingerprint", "fz_without_nas_original"):  # noqa: SIM114
                new[k] = bool(v)
            elif k == "fits_form":
                if v not in ("fz", "zst"):
                    raise ValueError("fits_form: fz or zst")
                new[k] = v
            elif k == "fz_type":
                if v not in ("GZIP_2", "RICE_1"):
                    raise ValueError("fz_type: GZIP_2 or RICE_1 (lossless for integer pixels)")
                new[k] = v
            else:
                lim = {"level_recordings": (1, 19), "level_fits": (1, 19), "min_age_min": (5, 10080),
                       "cache_gb": (0.5, 500), "cache_idle_h": (0.25, 168), "scrub_days": (1, 90),
                       "scrub_sample": (1, 10000), "threads": (1, 4)}[k]
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f"{k}: a number") from None
                if not lim[0] <= x <= lim[1]:
                    raise ValueError(f"{k}: {lim[0]} to {lim[1]}")
                new[k] = x if k == "cache_gb" or k == "cache_idle_h" else int(x)
        changed = {}
        for k in DEFAULTS:
            if new[k] != self.settings[k]:
                changed[k] = [self.settings[k], new[k]]
        self.settings = new
        from .files import write_atomic  # noqa: PLC0415
        write_atomic(self.file, json.dumps(new, indent=2) + "\n")
        self._apply_cache()
        self._wake.set()
        return {"changed": changed, **self.status()}

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        s = dict(self.st)
        s["failures"] = list(self.st.get("failures") or [])[-20:]
        s["saved_bytes"] = max(0, int(s.get("bytes_in", 0)) - int(s.get("bytes_out", 0)))
        return {"settings": self.settings, "state": s, "counts": self.counts, "cache": cache_status(),
                "opens": recent_opens(), "tools": {"zstd": bool(zstd_bin()), "astropy": have_astropy()},
                "folders": {k: v[0] for k, v in FOLDERS.items()}}

    def _save(self) -> None:
        from .files import write_atomic  # noqa: PLC0415
        with contextlib.suppress(OSError):
            write_atomic(self.state_file, json.dumps(self.st, indent=1))

    def _fail(self, rel: str, why: str) -> None:
        log.warning("science copy: %s: %s", rel, why)
        self.st["failed"] = int(self.st.get("failed", 0)) + 1
        self.st["failures"] = (list(self.st.get("failures") or []) + [{"utc": _utc(), "file": rel, "why": why}])[-50:]
        self.journal("file", f"science copy: {rel} kept as it is: {why}", path=rel, why=why)

    # -------------------------------------------------------------------- loop
    def start(self) -> Squeezer:
        self._thread = threading.Thread(target=self._loop, name="science-copy", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._wake.set()

    def wake(self, *_a, **_k) -> None:
        """A frame or recording was saved: fingerprint it soon."""
        self._wake.set()

    def _loop(self) -> None:
        _lower_priority()
        for top in self._all_dirs():
            with contextlib.suppress(OSError):
                for n in recover(top):
                    self.journal("file", f"science copy: {n}", folder=str(top.relative_to(self.data_dir)))
        while not self._stop.is_set():
            self._wake.wait(self.INTERVAL_S)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - the worker never stops
                log.exception("science copy pass failed")
                self.st["note"] = f"pass failed: {exc}"[:300]

    def _why_busy(self) -> str:
        try:
            return self.busy() or ""
        except Exception as exc:  # noqa: BLE001 - unknown counts as busy
            return f"rig state unknown ({exc})"

    def tick(self) -> None:
        """One pass: capture fingerprints; then, idle long enough, back-fill, compress, scrub; the cache expiry."""
        with self._work:
            trim_cache(idle_s=float(self.settings["cache_idle_h"]) * 3600)
            if self.settings["fingerprint"]:
                self.fingerprint_new()
            why = self._why_busy()
            now = self.clock()
            if why:
                self._idle_since = None
                self.st["state"], self.st["note"] = "waiting", f"waiting: {why}"
                self._save()
                return
            if self._idle_since is None:
                self._idle_since = now
            if now - self._idle_since < self.IDLE_NEEDED_S:
                return
            if self.settings["fingerprint"]:
                self.fingerprint_new(backfill=True)
            if self.settings["enabled"]:
                self.batch()
                last = self.st.get("last_scrub_t") or 0
                if now - last > float(self.settings["scrub_days"]) * 86400:
                    self.scrub(all_files=False)
            self.st["state"] = "idle" if self.settings["enabled"] else "off"
            self._save()

    # ------------------------------------------------------------- the files
    def _all_dirs(self) -> list[Path]:
        out = []
        for top in FINGERPRINT_ROOTS:
            base = self.data_dir / top
            if base.is_dir():
                out += [Path(dp) for dp, _dn, _fn in os.walk(base)]
        return out

    def _dirs(self, keys: list[str]) -> list[Path]:
        out = []
        for k in keys:
            for rel in FOLDERS[k][1]:
                base = self.data_dir / rel
                if base.is_dir():
                    out += [Path(dp) for dp, _dn, _fn in os.walk(base)
                            if not any(part.startswith(".") for part in Path(dp).relative_to(self.data_dir).parts)]
        return out

    def _plain_files(self, d: Path):
        with contextlib.suppress(OSError):
            for e in os.scandir(d):
                n = e.name
                if n.startswith(".") or not e.is_file(follow_symlinks=False) or is_packed_name(n):
                    continue
                if n.lower().endswith(SCIENCE_EXT):
                    yield Path(e.path), e.stat()

    def unfingerprinted(self) -> list[tuple[float, Path, os.stat_result]]:
        """Settled files without a fingerprint of their current version, oldest first."""
        now, out = self.clock(), []
        for d in self._all_dirs():
            man = None
            for p, st in self._plain_files(d):
                if now - st.st_mtime < SETTLE_S:
                    continue
                if man is None:
                    man = read_manifest(d)
                if not _fp_current(p, st, man.get(p.name, {})):
                    out.append((st.st_mtime, p, st))
        return sorted(out, key=lambda x: (x[0], str(x[1])))

    def fingerprint_new(self, backfill: bool = False) -> int:
        """New files (fingerprinted within the capture window of their last write) at once, any time; older ones
        (the back-fill, marked "fingerprinted later") only while idle, oldest first, stopping when the rig gets busy.
        Resumable: what is done is in the manifests."""
        now, n, late_n, opened = self.clock(), 0, 0, None
        for _mt, p, st in self.unfingerprinted():
            late = now - st.st_mtime >= CAPTURE_WINDOW_S
            if late and not backfill:
                continue
            if opened is None:
                opened = open_files() or set()
            if str(p) in opened or os.path.realpath(p) in opened:
                continue
            if late and (self._why_busy() or self._stop.is_set() or not self.settings["fingerprint"]):
                break
            try:
                e = fingerprint(p, "later" if late else "capture", now=now)
            except (Failed, OSError) as exc:
                log.info("science copy: no fingerprint for %s yet: %s", p, exc)
                continue
            n += 1
            rel = str(p.relative_to(self.data_dir))
            if late:
                late_n += 1
                self.st["backfilled"] = int(self.st.get("backfilled", 0)) + 1
                self._rate("fp", e["size"], None)
                if late_n % 200 == 0:
                    self.journal("file", f"science copy: {late_n} older file(s) fingerprinted later so far", count=late_n)
                    self._save()
            else:
                self.st["fingerprinted"] = int(self.st.get("fingerprinted", 0)) + 1
                self.journal("file", f"fingerprint {rel}", path=rel, sha256=e["sha256"], size=e["size"],
                             mtime_utc=e["mtime_utc"], when="capture")
        if late_n:
            self.journal("file", f"science copy: {late_n} older file(s) fingerprinted later (back-fill)", count=late_n)
            self._backlog_t = 0.0
        return n

    # J4125 (pier1) speeds, bytes of original per second, measured (zstd on pier1; the .fz and SHA-256 figures
    # scaled from the processing computer by its measured speed ratio to the J4125 of ~2.6x compress, ~3.5x
    # Python/zlib)
    J4125_RATE = {"fp": 150e6, "zst": 16e6, "zst-fits": 20e6, "fz": 4.7e6, "zst->fz": 4.0e6}
    EXPECT_RATIO = {"zst": 2.9, "zst-fits": 1.85, "fz": 2.15, "zst->fz": 1.15}

    def _rate(self, what: str, size: int, secs: float | None) -> None:
        if secs:
            r = self.st.setdefault("rates", {})
            old = r.get(what)
            now = size / max(secs, 1e-3)
            r[what] = round(now if old is None else 0.8 * old + 0.2 * now)

    def backlog(self, fresh: bool = False) -> dict:
        """What is left: fingerprints to back-fill and files to pack (files, GB), the GB they should save, and the
        time it takes on a J4125 (and at this rig's own measured speed). Kept for a minute (the page polls)."""
        if not fresh and time.time() - getattr(self, "_backlog_t", 0.0) < 60 and getattr(self, "_backlog", None):
            return self._backlog
        fps = self.unfingerprinted()
        fp_bytes = sum(st.st_size for _m, _p, st in fps)
        todo = self.pending()
        by: dict[str, list[int]] = {}
        for q, what in todo:
            with contextlib.suppress(OSError):
                b = by.setdefault(what, [0, 0])
                b[0] += 1
                b[1] += q.stat().st_size if what != "zst->fz" else int((entry(q).get("pack") or {}).get("size", 0))
        mine = self.st.get("rates") or {}
        eta = fp_bytes / self.J4125_RATE["fp"] + sum(v[1] / self.J4125_RATE[k] for k, v in by.items())
        eta_here = fp_bytes / mine.get("fp", self.J4125_RATE["fp"]) + \
            sum(v[1] / mine.get(k, self.J4125_RATE[k]) for k, v in by.items())
        save = sum(v[1] * (1 - 1 / self.EXPECT_RATIO[k]) for k, v in by.items() if k != "zst->fz")
        out = {"fingerprints_left": len(fps), "fingerprint_gb_left": round(fp_bytes / 1e9, 2),
               "files_left": sum(v[0] for v in by.values()), "gb_left": round(sum(v[1] for v in by.values()) / 1e9, 2),
               "by_kind": {k: {"files": v[0], "gb": round(v[1] / 1e9, 2)} for k, v in by.items()},
               "gb_to_save_est": round(save / 1e9, 1), "eta_s_j4125": int(eta), "eta_s_measured": int(eta_here),
               "oldest_first": True, "utc": _utc()}
        self._backlog, self._backlog_t = out, time.time()
        return out

    def pending(self) -> list[tuple[Path, str]]:
        """(file, what to do) in the folders switched on: plain files old enough and closed, and .zst FITS whose
        bytes are now on the NAS (to become .fz)."""
        keys = [k for k, on in self.settings["folders"].items() if on]
        now, age = self.clock(), float(self.settings["min_age_min"]) * 60
        out = []
        opened = open_files()
        astro = have_astropy()
        for d in self._dirs(keys):
            man = read_manifest(d)
            for p, st in self._plain_files(d):
                if st.st_size < MIN_BYTES or now - st.st_mtime < age:
                    continue
                if opened is not None and (str(p) in opened or os.path.realpath(p) in opened):
                    continue
                sk = (man.get(p.name) or {}).get("skip")
                if sk and sk.get("size") == st.st_size and abs(float(sk.get("mtime", 0)) - st.st_mtime) < 1e-3:
                    continue
                low = p.name.lower()
                if low.endswith((".tif", ".tiff")) and _tiff_compressed(p):
                    continue
                if low.endswith(FITS_EXT):
                    kind = fits_kind(p)
                    if kind == "other":
                        continue
                    if kind == "int" and astro and self.settings["fits_form"] == "fz" and (
                            self.settings["fz_without_nas_original"] or self._nas(p)):
                        out.append((p, "fz"))
                    else:
                        out.append((p, "zst-fits"))
                else:
                    out.append((p, "zst"))
            if astro and self.settings["fits_form"] == "fz":
                with contextlib.suppress(OSError):
                    for e in os.scandir(d):
                        if e.name.endswith(ZST) and original_name(e.name).lower().endswith(FITS_EXT):
                            pk = (man.get(original_name(e.name)) or {}).get("pack") or {}
                            if pk.get("form") == "zst" and (self.settings["fz_without_nas_original"] or
                                                            self._nas(Path(e.path))) and \
                                    fits_kind_packed(pk) == "int":
                                out.append((Path(e.path), "zst->fz"))

        def age(item):
            with contextlib.suppress(OSError):
                return item[0].stat().st_mtime
            return 0.0
        return sorted(out, key=lambda it: (age(it), str(it[0])))   # the backlog: oldest first

    def _nas(self, p: Path) -> bool:
        try:
            return bool(self.nas_has(str(p.relative_to(self.data_dir))))
        except Exception:  # noqa: BLE001
            return False

    def batch(self) -> dict:
        """Compress what is pending, one file at a time, stopping at once when the rig gets busy."""
        todo = self.pending()
        self.counts["pending"] = len(todo)
        res = {"done": 0, "skipped": 0, "failed": 0, "bytes_in": 0, "bytes_out": 0, "paused": "", "secs": 0.0}
        if not todo:
            return res
        t0 = time.monotonic()
        self.st["state"] = "packing"
        s = self.settings
        left_b = sum(q.stat().st_size for q, _w in todo if q.exists())
        for i, (p, what) in enumerate(todo):
            why = self._why_busy()
            if why:
                res["paused"] = why
                break
            if not self.settings["enabled"] or self._stop.is_set():
                res["paused"] = "turned off"
                break
            rel = str(p.relative_to(self.data_dir))
            size_now = 0
            with contextlib.suppress(OSError):
                size_now = p.stat().st_size
            self.st["progress"] = {"file": rel, "n": i + 1, "of": len(todo), "gb_left": round(left_b / 1e9, 2),
                                   "utc": _utc()}
            t_file = time.monotonic()
            try:
                if what == "zst->fz":
                    e = zst_to_fz(p, s["fz_type"], busy=self._why_busy, nas_form="zst")
                else:
                    form = "fz" if what == "fz" else "zst"
                    nas = "plain" if self._nas(p) else ("fz (byte-restorable)" if form == "fz" else "pending")
                    e = pack(p, form, s["level_fits"] if what == "zst-fits" else s["level_recordings"], s["threads"],
                             s["fz_type"], busy=self._why_busy, nas_form=nas)
            except Paused as exc:
                res["paused"] = str(exc)
                break
            except (Failed, OSError, ValueError, KeyError) as exc:
                res["failed"] += 1
                self._fail(rel, str(exc)[:300])
                continue
            except Exception as exc:  # noqa: BLE001 - one bad file never stops the rest
                res["failed"] += 1
                self._fail(rel, f"{type(exc).__name__}: {exc}"[:300])
                continue
            with contextlib.suppress(Exception):
                left_b -= size_now
                self._rate(what, int(e.get("size") or size_now), time.monotonic() - t_file)
            if (res["done"] + res["skipped"]) % 25 == 0:
                self._save()
            if e["ev"] == "skip":
                res["skipped"] += 1
            else:
                res["done"] += 1
                res["bytes_in"] += int(e["size"]) if what != "zst->fz" else 0
                res["bytes_out"] += int(e["packed_size"]) if what != "zst->fz" else 0
        res["secs"] = round(time.monotonic() - t0, 1)
        self.st.pop("progress", None)
        self._backlog_t = 0.0
        for k in ("done", "skipped", "bytes_in", "bytes_out"):
            self.st[k] = int(self.st.get(k, 0)) + res[k]
        self.st["last_batch"] = {"utc": _utc(), **res}
        self.counts["pending"] = max(0, len(todo) - res["done"] - res["skipped"] - res["failed"])
        if res["done"] or res["failed"] or res["skipped"]:
            gb = lambda b: f"{b / 1e9:.2f} GB"  # noqa: E731
            text = (f"science copy: {res['done']} file(s) packed ({gb(res['bytes_in'])} -> {gb(res['bytes_out'])}), "
                    f"{res['skipped']} left as they are, {res['failed']} kept after a failed check"
                    + (f"; paused: {res['paused']}" if res["paused"] else ""))
            self.journal("file", text, **res)
        self._save()
        return res

    def scrub(self, all_files: bool = False) -> dict:
        """Decode a sample of the packed files (``all_files``: every one) and check them against the manifest. A
        mismatch alerts and is journaled; nothing is ever deleted or changed."""
        files = []
        for d in self._all_dirs():
            man = read_manifest(d)
            for name, rec in man.items():
                pk = rec.get("pack")
                if pk:
                    files.append((d / pk["file"], pk))
        present = [(q, pk) for q, pk in files if q.is_file()]
        gone = len(files) - len(present)
        pick = present if all_files else random.sample(present, min(len(present), int(self.settings["scrub_sample"])))
        bad, ok = [], 0
        t0 = time.monotonic()
        for q, pk in pick:
            if not all_files and self._why_busy():
                break
            r = verify_packed(q, pk)
            if r["ok"]:
                ok += 1
            else:
                rel = str(q.relative_to(self.data_dir))
                bad.append({"file": rel, "why": r["why"]})
                self.alert("Science copy check failed", f"{rel}: {r['why']} (nothing was deleted)", "bad")
                self.journal("alarm", f"science copy check failed: {rel}: {r['why']}", path=rel, why=r["why"])
        res = {"utc": _utc(), "checked": ok + len(bad), "ok": ok, "bad": bad, "of": len(present),
               "left_the_rig": gone, "all": all_files, "secs": round(time.monotonic() - t0, 1)}
        self.st["last_scrub"], self.st["last_scrub_t"] = res, self.clock()
        self.journal("file", f"science copy check: {res['checked']} of {len(present)} packed file(s) decoded, "
                             f"{len(bad)} mismatch(es)", checked=res["checked"], bad=len(bad), all=all_files)
        self._save()
        return res

    def count(self) -> dict:
        """Totals over the manifests (the status line): fingerprinted, packed and their sizes now on the rig."""
        fp = pk = before = after = 0
        for d in self._all_dirs():
            for name, rec in read_manifest(d).items():
                fp += 1 if rec.get("fp") else 0
                e = rec.get("pack")
                if e and (d / e["file"]).is_file():
                    pk += 1
                    before += int(e.get("size", 0))
                    after += int(e.get("packed_size", 0))
        self.counts.update(fingerprinted=fp, packed=pk, packed_original_bytes=before, packed_bytes=after,
                           saved_bytes=before - after, backlog=self.backlog())
        return self.counts


def fits_kind_packed(pk: dict) -> str:
    """Recorded when the FITS was packed as .zst: only integer images become .fz."""
    return pk.get("fits_kind") or "other"


def _tiff_compressed(p: Path) -> bool:
    try:
        from .gallery import _tiff_layout  # noqa: PLC0415
        return _tiff_layout(p) is None
    except Exception:  # noqa: BLE001
        return True


# ------------------------------------------------------------------------------------------------- CLI
def _cli_unpack(target: Path, out_dir: Path | None, remove_packed: bool, pixel_copy: bool) -> int:
    """Originals back (on a Mac from the NAS copy, or anywhere): each .zst decoded and checked against the manifest's
    capture SHA-256; each .fz rebuilt from its stored header when the manifest has it (checked the same way)."""
    files = [target] if target.is_file() else sorted(q for q in target.rglob("*") if is_packed_name(q.name))
    bad = 0
    for q in files:
        if not is_packed_name(q.name):
            continue
        name = original_name(q.name)
        dst = (out_dir or q.parent) / name
        pk = (read_manifest(q.parent).get(name) or {}).get("pack") or {}
        if dst.exists():
            print(f"skip   {dst} (already there)")
            continue
        tmp = dst.with_name(f".{name}{TMP_TAG}cli")
        try:
            if form_of(q) == "zst":
                with Unpacker(q, pk.get("sha256", ""), pk.get("size")) as u, open(tmp, "wb") as out:
                    shutil.copyfileobj(u, out, CHUNK)
                how = "byte-identical (SHA-256 = its recorded fingerprint)" if pk.get("sha256") else \
                    "decoded (zstd checksum only: no manifest beside it)"
            elif pk.get("hdr_zb64"):
                block = zlib.decompress(base64.b64decode(pk["hdr_zb64"]))
                data = _rebuild(block, fz_pixels(q))
                if hashlib.sha256(data).hexdigest() != pk.get("sha256"):
                    raise OSError("the rebuild differs from the capture SHA-256")
                tmp.write_bytes(data)
                how = "byte-identical (rebuilt from the .fz; SHA-256 = its recorded fingerprint)"
            else:
                msg = (f"ONLY THE PIXEL-IDENTICAL .fz EXISTS here for {name}: no stored header, so the byte-identical "
                       f"original cannot be rebuilt from it")
                if not pixel_copy:
                    print(f"note   {q}: {msg} (--pixel-copy writes a pixel-identical FITS)")
                    continue
                from astropy.io import fits as afits  # noqa: PLC0415
                with afits.open(q) as hd:
                    afits.PrimaryHDU(hd[1].data, hd[1].header).writeto(tmp, overwrite=True)
                dst = dst.with_name(dst.stem + "_pixel-identical" + dst.suffix)
                how = "PIXEL-IDENTICAL ONLY (not the original bytes)"
            if pk.get("mtime"):
                os.utime(tmp, (pk["mtime"], pk["mtime"]))
            os.replace(tmp, dst)
            print(f"ok     {dst}: {how}")
            if remove_packed and "byte-identical" in how:
                q.unlink()
        except Exception as exc:  # noqa: BLE001
            bad += 1
            tmp.unlink(missing_ok=True)
            print(f"FAILED {q}: {exc} (nothing removed)")
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------- archive mode
# pack an archive copy (a NAS-layout folder on any computer) into the final format in place, so the archive is
# already in it when it moves to new storage. Only AstroCave's science folders are ever entered; anything else under
# the root (Documents, git, ...) is never touched.
ARCHIVE_TOPS = ("AstroFits", "Autorun", "Sun", "Moon", "Live", "Other recordings", "solar", "Allsky")
NEVER = ("Documents", "git", ".git", "MyAdventures")


def archive_plan(root: Path, only: str | None = None, fits_zst: bool = False, min_age_s: float = 600.0,
                 now: float | None = None) -> tuple[list[tuple[float, Path, str]], list[str]]:
    """[(mtime, file, what)] oldest first, and notes (folders left out and why)."""
    root, now = Path(root), time.time() if now is None else now
    astro = have_astropy()
    tops = [t for t in ARCHIVE_TOPS if (root / t).is_dir()]
    if only:
        first = Path(only).parts[0]
        if first not in ARCHIVE_TOPS:
            raise SystemExit(f"--only must be inside one of {', '.join(ARCHIVE_TOPS)}")
        tops = [only]
    notes = [f"left alone (not AstroCave science data): {d.name}" for d in sorted(root.iterdir())
             if d.is_dir() and d.name not in ARCHIVE_TOPS and not d.name.startswith(".")] if root.is_dir() else []
    if not astro:
        notes.append("astropy is not installed: FITS frames are " + ("packed as .zst (byte-identical)" if fits_zst
                     else "left as they are (install astropy for the .fz form, or pass --fits-zst)"))
    out = []
    for top in tops:
        for dp, dn, fn in os.walk(root / top):
            dn[:] = [d for d in dn if not d.startswith(".") and d not in NEVER]
            d = Path(dp)
            man = None
            for n in fn:
                if n.startswith(".") or not n.lower().endswith(SCIENCE_EXT + PACKED):
                    continue
                q = d / n
                try:
                    st = q.lstat()
                except OSError:
                    continue
                if not os.path.isfile(q) or os.path.islink(q) or now - st.st_mtime < min_age_s:
                    continue
                if man is None:
                    man = read_manifest(d)
                if is_packed_name(n):
                    pk = (man.get(original_name(n)) or {}).get("pack") or {}
                    if n.endswith(ZST) and astro and original_name(n).lower().endswith(FITS_EXT) and \
                            pk.get("form") == "zst" and fits_kind_packed(pk) == "int":
                        out.append((st.st_mtime, q, "zst->fz"))
                    continue
                if st.st_size < MIN_BYTES or any((d / (n + x)).exists() for x in PACKED):
                    continue
                sk = (man.get(n) or {}).get("skip")
                if sk and sk.get("size") == st.st_size and abs(float(sk.get("mtime", 0)) - st.st_mtime) < 1e-3:
                    continue
                low = n.lower()
                if low.endswith((".tif", ".tiff")) and _tiff_compressed(q):
                    continue
                if low.endswith(FITS_EXT):
                    kind = fits_kind(q)
                    if kind == "int" and astro:
                        out.append((st.st_mtime, q, "fz"))
                    elif kind == "int" and not fits_zst:
                        continue
                    else:
                        out.append((st.st_mtime, q, "zst-fits"))
                else:
                    out.append((st.st_mtime, q, "zst"))
    return sorted(out, key=lambda x: (x[0], str(x[1]))), notes


def pack_archive(root: Path, dry_run: bool = False, only: str | None = None, keep_free_gb: float = 50.0,
                 level_recordings: int = 9, level_fits: int = 6, ctype: str = "GZIP_2", fits_zst: bool = False,
                 threads: int = 2, out=print) -> dict:
    """Pack a NAS-layout archive in place (see ARCHIVE_TOPS), oldest first, each file checked before its original
    goes; resumable (the manifests say what is done); stops when free space falls under ``keep_free_gb``."""
    root = Path(root).resolve()
    plan, notes = archive_plan(root, only, fits_zst)
    for n in notes:
        out(f"note   {n}")
    by: dict[str, list[int]] = {}
    for _m, q, what in plan:
        b = by.setdefault(what, [0, 0])
        b[0] += 1
        b[1] += q.stat().st_size
    eta = sum(v[1] / Squeezer.J4125_RATE[k] for k, v in by.items())
    save = sum(v[1] * (1 - 1 / Squeezer.EXPECT_RATIO[k]) for k, v in by.items() if k != "zst->fz")
    for k, v in sorted(by.items()):
        out(f"plan   {k:8} {v[0]:6d} files {v[1] / 1e9:8.2f} GB")
    out(f"plan   total {len(plan)} files {sum(v[1] for v in by.values()) / 1e9:.2f} GB; about "
        f"{save / 1e9:.1f} GB to save; about {eta / 3600:.1f} h on a J4125 (faster on most PCs)")
    res = {"files": len(plan), "done": 0, "skipped": 0, "failed": 0, "bytes_in": 0, "bytes_out": 0, "stopped": ""}
    if dry_run:
        return res
    logdir = root / ".squeeze"
    logdir.mkdir(exist_ok=True)
    logf = open(logdir / "log", "a", encoding="utf-8")  # noqa: SIM115

    def say(line: str) -> None:
        out(line)
        logf.write(f"{_utc()} {line}\n")
        logf.flush()
    say(f"start  pack-archive {root} only={only or '-'} files={len(plan)}")
    keep = int(keep_free_gb * 1e9)
    seen_dirs: set[Path] = set()
    try:
        for _m, q, what in plan:
            if q.parent not in seen_dirs:
                seen_dirs.add(q.parent)
                for n in recover(q.parent):
                    say(f"recover {q.parent}: {n}")
            if not q.exists():
                continue
            if shutil.disk_usage(q.parent).free - q.stat().st_size < keep:
                res["stopped"] = f"free space under {keep_free_gb:g} GB"
                say(f"stop   {res['stopped']}")
                break
            rel = q.relative_to(root)
            try:
                if what == "zst->fz":
                    e = zst_to_fz(q, ctype, keep_free=keep, nas_form="archive")
                else:
                    e = pack(q, "fz" if what == "fz" else "zst", level_fits if what == "zst-fits" else level_recordings,
                             threads, ctype, keep_free=keep, nas_form="archive")
            except (Failed, OSError, ValueError, KeyError) as exc:
                res["failed"] += 1
                say(f"FAILED {rel}: {exc} (original kept)")
                continue
            if e["ev"] == "skip":
                res["skipped"] += 1
                say(f"skip   {rel}: {e['why']}")
            else:
                res["done"] += 1
                res["bytes_in"] += int(e["size"]) if what != "zst->fz" else 0
                res["bytes_out"] += int(e["packed_size"]) if what != "zst->fz" else 0
                say(f"ok     {rel} -> {e['file']} {e['method']} x{e['ratio']} ({e.get('secs', 0)} s)")
    except KeyboardInterrupt:
        res["stopped"] = "interrupted (resumable: run it again)"
        say(f"stop   {res['stopped']}")
    finally:
        say(f"end    done={res['done']} skipped={res['skipped']} failed={res['failed']} "
            f"{res['bytes_in'] / 1e9:.2f} GB -> {res['bytes_out'] / 1e9:.2f} GB")
        logf.close()
    return res


def _cli_verify(target: Path) -> int:
    files = [target] if target.is_file() else sorted(q for q in target.rglob("*") if is_packed_name(q.name))
    bad = 0
    for q in files:
        r = verify_packed(q)
        print(("ok     " if r["ok"] else "FAILED ") + f"{q}" + ("" if r["ok"] else f": {r['why']}"))
        bad += 0 if r["ok"] else 1
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(prog="python -m acave_api.squeeze", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("unpack", help="originals back from .zst / .fz files (a file or a folder)")
    u.add_argument("path", type=Path)
    u.add_argument("--out", type=Path, default=None, help="write the originals here (default: beside each file)")
    u.add_argument("--remove-packed", action="store_true", help="delete each packed file once its original is back "
                                                                "and checked byte-identical")
    u.add_argument("--pixel-copy", action="store_true", help="for a .fz without a stored header: write a "
                                                             "pixel-identical FITS (named *_pixel-identical)")
    v = sub.add_parser("verify", help="decode and check packed files against their manifest; changes nothing")
    v.add_argument("path", type=Path)
    pa = sub.add_parser("pack-archive", help="pack a NAS-layout archive in place (AstroCave's science folders only)")
    pa.add_argument("root", type=Path)
    pa.add_argument("--dry-run", action="store_true", help="say what would be done; change nothing")
    pa.add_argument("--only", default=None, help="one folder under the root, e.g. Sun or 'Autorun/Light/M 74'")
    pa.add_argument("--keep-free-gb", type=float, default=50.0, help="stop when the disk has less free (default 50)")
    pa.add_argument("--fits-zst", action="store_true", help="without astropy: pack FITS as .zst (else left alone)")
    pa.add_argument("--fz-type", default="GZIP_2", choices=("GZIP_2", "RICE_1"))
    pa.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == "pack-archive":
        r = pack_archive(a.root, a.dry_run, a.only, a.keep_free_gb, ctype=a.fz_type, fits_zst=a.fits_zst,
                         threads=a.threads)
        return 1 if r["failed"] else 0
    if a.cmd == "unpack":
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
        return _cli_unpack(a.path, a.out, a.remove_packed, a.pixel_copy)
    return _cli_verify(a.path)


if __name__ == "__main__":
    sys.exit(main())
