"""Sign for release, asked from the Gallery (signing happens after a picture is approved, as a plug-in module;
processing supplies the provenance so only the title is typed).

A finished picture in Objects/<object>/ (a TIF) gets an "Approve & sign for release" request here. The processing
computer (the companion, where the signing engine, the catalog and the key live) claims it, downloads the TIF and
its provenance sidecar, and stages it on its local Sign for release page; the user types the title, reviews the dry
run and confirms there. The companion then reports the serial back, and the Gallery shows it.

Nothing here signs or allocates a serial: the rig only keeps the requests and their outcome (state_dir), auditable.
States: requested -> staged (a computer took it) -> signed | failed; requested/staged -> cancelled.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
import time
from pathlib import Path, PurePosixPath

from .files import write_atomic

OBJECTS = "Objects"
SIDECAR = ".provenance.json"
TIF = (".tif", ".tiff")
ACTIVE = ("requested", "staged")
STAGED_STALE_S = 7 * 24 * 3600   # a staged request nobody finished in a week goes back to "requested"
RELEASE_DIR = "RELEASE_ASO"      # the signed copy comes back beside the picture (the master untouched)
SIGNED_SUFFIXES = ("_signed.tif", "_signed" + SIDECAR)


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sidecar_name(tif_name: str) -> str:
    """The provenance sidecar's name for a picture: the same name, '.provenance.json' in place of '.tif'."""
    stem = tif_name[: -len(PurePosixPath(tif_name).suffix)] if PurePosixPath(tif_name).suffix else tif_name
    return stem + SIDECAR


def sidecar_for(data_dir: Path, rel: str) -> tuple[str, bool]:
    """(gallery path of the sidecar that describes this picture, inherited?). Its own sidecar when there is one;
    otherwise (a retouched picture dropped into the object's folder) the newest stack's sidecar in the same folder.
    ("", False) when the folder has none."""
    p = PurePosixPath(rel)
    own = p.parent / sidecar_name(p.name)
    if (Path(data_dir) / own).is_file():
        return str(own), False
    folder = Path(data_dir) / p.parent
    cands = sorted((f for f in folder.glob("*" + SIDECAR) if f.is_file()), key=lambda f: f.name, reverse=True)
    return (str(p.parent / cands[0].name), True) if cands else ("", False)


class SignRequests:
    def __init__(self, state_dir: Path, data_dir: Path, clock=time.time) -> None:
        self.file = Path(state_dir) / "sign-requests.json"
        self.data_dir, self.clock = Path(data_dir), clock
        self.lock = threading.Lock()
        try:
            self.items: list[dict] = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self.items = []

    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(self.items, indent=1))

    def _get(self, rid: str) -> dict:
        for r in self.items:
            if r["id"] == rid:
                return r
        raise KeyError(rid)

    def list(self) -> list[dict]:
        with self.lock:
            now = self.clock()
            for r in self.items:   # a staged request forgotten for a week can be taken again
                if r["state"] == "staged" and now - r.get("staged_at", now) > STAGED_STALE_S:
                    r.update(state="requested", note="taken back: not finished within a week")
            return [dict(r) for r in self.items]

    def create(self, rel: str, who: str = "", tier: str = "private") -> dict:
        """``tier`` (if it is signed, it is published): where the signed picture goes once
        the user confirms: public, members (members only) or private (kept, not published)."""
        if tier not in ("public", "members", "private"):
            raise ValueError("tier: public, members or private")
        rel = str(rel or "").strip().strip("/")
        p = PurePosixPath(rel)
        if not rel or p.parts[0] != OBJECTS or len(p.parts) != 3 or any(x in ("..", ".") for x in p.parts):
            raise ValueError("only a finished picture in an object's folder (Objects/<object>/...) can be signed")
        if p.suffix.lower() not in TIF:
            raise ValueError("only the TIF is signed (the 16-bit picture), not a preview")
        if not (self.data_dir / rel).is_file():
            raise ValueError(f"not on the Pi: {rel}")
        side, inherited = sidecar_for(self.data_dir, rel)
        with self.lock:
            for r in self.items:
                if r["path"] == rel and r["state"] in ACTIVE:
                    if r.get("tier") != tier:   # asked again with another tier: the newer choice counts
                        r["tier"] = tier
                        self._save()
                    return dict(r)   # asked already: the same request, not a second one
            r = {"id": secrets.token_hex(6), "path": rel, "object": p.parts[1], "sidecar": side,
                 "sidecar_inherited": inherited, "state": "requested", "created": _utc(), "who": who,
                 "worker": "", "serial": "", "files": [], "note": "", "tier": tier}
            if not side:
                r["note"] = "no provenance in this folder: the sign page will ask for the position and date"
            self.items.append(r)
            self._save()
            return dict(r)

    def claim(self, worker: str, sign_url: str = "") -> dict | None:
        """``sign_url``: the computer's own Sign for release page, shown in the Gallery as "Sign it now"."""
        with self.lock:
            for r in self.items:
                if r["state"] == "requested":
                    r.update(state="staged", worker=worker, staged=_utc(), staged_at=self.clock(), sign_url=sign_url)
                    self._save()
                    return dict(r)
        return None

    def release_path(self, rid: str, name: str) -> Path:
        """Where the signed copy (or its provenance) of this request's picture is kept on the rig:
        Objects/<object>/RELEASE_ASO/<stem>_signed.tif | <stem>_signed.provenance.json.
        Only for a request a computer staged or signed; the picture itself is never written."""
        with self.lock:
            r = dict(self._get(rid))
        if r["state"] not in ("staged", "signed"):
            raise ValueError(f"this request is {r['state']}: no signed copy is taken for it")
        p = PurePosixPath(r["path"])
        stem = p.name[: -len(p.suffix)]
        if name not in tuple(stem + s for s in SIGNED_SUFFIXES):
            raise ValueError(f"only {stem}_signed.tif or its provenance is taken")
        dest = self.data_dir / p.parent / RELEASE_DIR / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest

    def attach(self, rid: str, signed: str) -> dict:
        """Record the signed copy already sent with release_path (an older release signed elsewhere, or a re-sign)."""
        signed = str(signed or "").strip().strip("/")
        with self.lock:
            r = self._get(rid)
            if r["state"] != "signed":
                raise ValueError(f"this request is {r['state']}, not signed")
            p = PurePosixPath(r["path"])
            want = str(p.parent / RELEASE_DIR / (p.name[: -len(p.suffix)] + "_signed.tif"))
            if signed != want or not (self.data_dir / signed).is_file():
                raise ValueError(f"send the signed copy first ({want})")
            r.update(signed=signed, signed_at=_utc())
            self._save()
            return dict(r)

    def finish(self, rid: str, ok: bool, serial: str = "", files: list | None = None, message: str = "") -> dict:
        serial = str(serial or "").strip()
        if ok and not re.fullmatch(r"ASO-\d{4}-\d{4}\S*", serial):
            raise ValueError("a signed release needs its ASO serial")
        with self.lock:
            r = self._get(rid)
            if r["state"] not in ACTIVE:
                raise ValueError(f"this request is already {r['state']}")
            r.update(state="signed" if ok else "failed", finished=_utc(), serial=serial if ok else "",
                     files=[str(f) for f in (files or [])][:20], note=str(message or "")[:500])
            self._save()
            return dict(r)

    def cancel(self, rid: str) -> dict:
        with self.lock:
            r = self._get(rid)
            if r["state"] not in ACTIVE:
                raise ValueError(f"this request is already {r['state']}")
            r.update(state="cancelled", finished=_utc())
            self._save()
            return dict(r)

    def signed_paths(self) -> dict[str, str]:
        """{gallery path: serial} of the pictures signed for release (the Gallery's badge)."""
        with self.lock:
            return {r["path"]: r["serial"] for r in self.items if r["state"] == "signed"}

    def urls_of(self) -> dict[str, str]:
        """{gallery path: Sign for release page} of the pictures staged now."""
        with self.lock:
            return {r["path"]: r.get("sign_url", "") for r in self.items if r["state"] == "staged" and r.get("sign_url")}

    def state_of(self) -> dict[str, str]:
        """{gallery path: state} of the newest request of each picture (the Gallery shows it)."""
        with self.lock:
            out: dict[str, str] = {}
            for r in self.items:
                out[r["path"]] = r["state"]
            return out
