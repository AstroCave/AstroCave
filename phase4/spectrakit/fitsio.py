"""Just enough FITS for spectrakit (a copy of AstroCave's reader, so the package stands alone): read a header and
image, add or replace header cards.

The camera driver writes complete FITS files (one 2-D image, BITPIX 8 or 16); AstroCave only adds a
few keywords (OBJECT, FOCALLEN, ...) and reads the pixels for previews, so a small reader avoids
pulling in Astropy on a 2 GB Pi.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

BLOCK = 2880
CARD = 80


def _cards(raw: bytes) -> list[str]:
    return [raw[i:i + CARD].decode("ascii", "replace") for i in range(0, len(raw), CARD)]


def read_header(path: Path) -> tuple[list[str], int]:
    """(cards up to and excluding END, header length in bytes)."""
    cards: list[str] = []
    with open(path, "rb") as f:
        while True:
            block = f.read(BLOCK)
            if len(block) < BLOCK:
                raise ValueError(f"{path}: not a FITS file (no END card)")
            for card in _cards(block):
                if card.startswith("END") and card[3:].strip() == "":
                    return cards, f.tell()
                cards.append(card)


def parse_value(card: str) -> object:
    if card[8:10] != "= ":
        return None
    v = card[10:]
    if v.lstrip().startswith("'"):
        s = v.lstrip()[1:]
        out, i = [], 0
        while i < len(s):
            if s[i] == "'":
                if s[i + 1:i + 2] == "'":
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(s[i])
            i += 1
        return "".join(out).rstrip()
    v = v.split("/", 1)[0].strip()
    if v in ("T", "F"):
        return v == "T"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def header(path: Path) -> dict[str, object]:
    cards, _ = read_header(path)
    return {c[:8].strip(): parse_value(c) for c in cards if c[:8].strip() and c[8:10] == "= "}


def card(key: str, value: object, comment: str = "") -> str:
    if isinstance(value, bool):
        v = f"{'T' if value else 'F':>20}"
    elif isinstance(value, (int, float)):
        v = f"{value:>20}" if isinstance(value, int) else f"{value:>20.10G}"
    else:
        s = str(value).replace("'", "''")
        v = f"'{s:<8}'"
    text = f"{key.upper():<8}= {v}" + (f" / {comment}" if comment else "")
    return text[:CARD].ljust(CARD)


def set_cards(path: Path, updates: dict[str, tuple[object, str]]) -> None:
    """Add or replace keywords; the image data is left untouched."""
    cards, hlen = read_header(path)
    keys = {c[:8].strip(): i for i, c in enumerate(cards)}
    for k, (value, comment) in updates.items():
        new = card(k, value, comment)
        if k.upper() in keys:
            cards[keys[k.upper()]] = new
        else:
            cards.append(new)
    raw = ("".join(cards) + "END".ljust(CARD)).encode("ascii", "replace")
    raw += b" " * (-len(raw) % BLOCK)
    if len(raw) == hlen:
        with open(path, "r+b") as f:
            f.write(raw)
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(raw)
        src.seek(hlen)
        shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(tmp, path)


def read_image(path: Path) -> tuple[dict[str, object], np.ndarray]:
    """Header and the 2-D image as uint8/uint16 (BZERO applied)."""
    cards, hlen = read_header(path)
    h = {c[:8].strip(): parse_value(c) for c in cards if c[8:10] == "= "}
    bitpix, naxis = h.get("BITPIX"), h.get("NAXIS")
    if naxis != 2:
        raise ValueError(f"{path}: expected a 2-D image (NAXIS = {naxis})")
    w, ht = int(h["NAXIS1"]), int(h["NAXIS2"])  # type: ignore[arg-type]
    dtype = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4"}.get(bitpix)  # type: ignore[arg-type]
    if dtype is None:
        raise ValueError(f"{path}: unsupported BITPIX {bitpix}")
    data = np.fromfile(path, dtype=dtype, count=w * ht, offset=hlen).reshape(ht, w)
    bzero = float(h.get("BZERO", 0) or 0)  # type: ignore[arg-type]
    bscale = float(h.get("BSCALE", 1) or 1)  # type: ignore[arg-type]
    if bitpix == 16 and bzero == 32768 and bscale == 1:
        # +32768 on a signed 16-bit value is a flip of its top bit: done in place, no 32-bit copy (a 26 MP
        # frame's conversion peaked at 260 MB that way, on a 2 GB Pi)
        out = data.astype(np.uint16)          # native byte order, same bits
        out ^= np.uint16(0x8000)
        return h, out
    if bitpix == 8:
        return h, data.astype(np.uint8)
    return h, (data.astype(np.float64) * bscale + bzero).astype(np.float32)


def write_image(path: Path, data: np.ndarray, extra: dict[str, tuple[object, str]] | None = None) -> None:
    """Write a uint16 2-D image (for tests and synthetic frames)."""
    cards = [card("SIMPLE", True), card("BITPIX", 16), card("NAXIS", 2), card("NAXIS1", int(data.shape[1])),
             card("NAXIS2", int(data.shape[0])), card("BZERO", 32768), card("BSCALE", 1)]
    cards += [card(k, v, c) for k, (v, c) in (extra or {}).items()]
    raw = ("".join(cards) + "END".ljust(CARD)).encode()
    raw += b" " * (-len(raw) % BLOCK)
    body = (data.astype(np.int32) - 32768).astype(">i2").tobytes()
    body += b"\0" * (-len(body) % BLOCK)
    path.write_bytes(raw + body)


def write_float(path: Path, data: np.ndarray, extra: dict[str, tuple[object, str]] | None = None) -> None:
    """Write a float32 image: 2-D (mono) or (H, W, 3) colour as three planes (NAXIS3 = 3, R G B)."""
    planes = data[None, ...] if data.ndim == 2 else np.moveaxis(data, -1, 0)
    cards = [card("SIMPLE", True), card("BITPIX", -32), card("NAXIS", 3 if data.ndim == 3 else 2),
             card("NAXIS1", int(planes.shape[2])), card("NAXIS2", int(planes.shape[1]))]
    if data.ndim == 3:
        cards.append(card("NAXIS3", int(planes.shape[0])))
    cards += [card(k, v, c) for k, (v, c) in (extra or {}).items()]
    raw = ("".join(cards) + "END".ljust(CARD)).encode()
    raw += b" " * (-len(raw) % BLOCK)
    body = np.ascontiguousarray(planes, dtype=">f4").tobytes()
    body += b"\0" * (-len(body) % BLOCK)
    path.write_bytes(raw + body)
