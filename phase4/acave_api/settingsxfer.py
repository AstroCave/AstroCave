"""Settings export and import between rigs (moving to a new rig by hand would mean sudo scripts and sorting a large
archive that also holds sign-in files).

Export: one ``.tar.gz`` with ``manifest.json``, the settings in the state folder (an allowlist: never "everything"),
the PHD2 profile and dark library, and the configuration files from /etc/acave for reference. Never in it:
passwords, keys and tokens (auth.json, ai.json, spacetrack.json, klu-voice.key, remote/ secrets and ssh key), job
lists, caches, logs, or frames. A second guard skips any JSON file holding a password/token/secret/key field.

Import: refused while anything runs. The current settings are saved first (``backups/``); each file is checked
against the allowlist and written; the park position goes in as an *unclaimed* reference that the new rig adopts
only when its parked mount stands on it (mount.py); remote storage arrives switched off (its password stays on the old
rig); the /etc/acave files only when asked, through the root helper (``acave-settings.path``), which keeps the old
ones and restarts AstroCave and PHD2.
"""
from __future__ import annotations

import io
import json
import os
import re
import tarfile
import time
from pathlib import Path

FORMAT = 1
STATE_FILES = (
    "autofocus.json", "autofocus-history.json", "camera-heaters.json", "camera-noise.json", "camera-settings.json",
    "camera_field.json", "cameras.json", "cooler-main_camera.json", "cooler-guide_camera.json", "crossguard.json",
    "dew.json", "flip.json", "guide-tuning.json", "guide-video.json", "horizon.json", "horizon-scan.json",
    "horizon-suggestions.json", "mosaics.json", "mount-options.json", "nightplan.json", "optics.json",
    "parkcare.json", "picture-north.json", "polar.json", "processing.json", "rig-profiles.json", "rotator.json",
    "sequence.json", "sky-site.json", "survey.json", "ui-prefs.json", "update-settings.json", "wheel.json",
    "remote/settings.json", ".PHDGuidingV2", ".PHDGuidingV2-instance2",
)
STATE_DIRS = ("horizons", "roof", ".phd2")   # whole folders (the PHD2 dark library is in .phd2)
PARK = "mount-park.json"
PHD2_FILES = (".PHDGuidingV2", ".PHDGuidingV2-instance2")   # PHD2 rewrites them when it stops: put in place while
                                                           # it is stopped, by the root helper
ETC_FILES = ("api.toml", "devices.toml", "guiding.toml")
SECRET_KEY = re.compile(r'"[^"]*(pass(word)?|secret|token|api[_-]?key|private[_-]?key)[^"]*"\s*:\s*"[^"]+"', re.I)
MAX_BYTES = 200_000_000


SECRET_NAME = re.compile(r"(password|passwd|secret|token|\.key$|key\.pem$)", re.I)   # a plain-text secret by its name


def _secret(name: str, data: bytes) -> bool:
    """A password, token or key: by a JSON field, or by the file's own name: the roof folder's plain
    "password" and "stop-password" files would otherwise have gone into the export."""
    if SECRET_NAME.search(Path(name).name):
        return True
    return name.endswith(".json") and bool(SECRET_KEY.search(data.decode("utf-8", "replace")))


def _add(tar: tarfile.TarFile, arc: str, data: bytes) -> None:
    info = tarfile.TarInfo(arc)
    info.size, info.mtime, info.mode = len(data), int(time.time()), 0o644
    tar.addfile(info, io.BytesIO(data))


def export(state_dir: Path, etc_dir: Path = Path("/etc/acave"), version: str = "", host: str = "") -> tuple[bytes, dict]:
    state_dir, etc_dir = Path(state_dir), Path(etc_dir)
    man: dict = {"format": FORMAT, "astrocave": version, "host": host,
                 "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "state": [], "etc": [],
                 "skipped": []}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        names = list(STATE_FILES) + [PARK]
        for d in STATE_DIRS:
            root = state_dir / d
            if root.is_dir():
                names += [str(p.relative_to(state_dir)) for p in sorted(root.rglob("*")) if p.is_file()]
        for n in names:
            p = state_dir / n
            if not p.is_file():
                continue
            data = p.read_bytes()
            if _secret(n, data):
                man["skipped"].append(f"{n} (holds a password, token or key)")
                continue
            _add(tar, "state/" + n, data)
            man["state"].append(n)
        for n in ETC_FILES:
            p = etc_dir / n
            try:
                data = p.read_bytes()
            except OSError:
                continue
            _add(tar, "etc/" + n, data)
            man["etc"].append(n)
        _add(tar, "manifest.json", json.dumps(man, indent=1).encode())
    return buf.getvalue(), man


def _allowed(n: str) -> bool:
    if ".." in Path(n).parts or n.startswith("/"):
        return False
    return n in STATE_FILES or n == PARK or any(n.startswith(d + "/") for d in STATE_DIRS)


def read_bundle(data: bytes) -> tuple[dict, dict[str, bytes], dict[str, bytes]]:
    """manifest, state files, etc files from an export; ValueError when it is not one."""
    if len(data) > MAX_BYTES:
        raise ValueError("the file is too large to be AstroCave settings")
    try:
        tar = tarfile.open(fileobj=io.BytesIO(data), mode="r:gz")
    except (tarfile.TarError, OSError) as exc:
        raise ValueError(f"not an AstroCave settings file ({exc})") from None
    state, etc, man = {}, {}, None
    with tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            f = tar.extractfile(m)
            blob = f.read() if f else b""
            if m.name == "manifest.json":
                man = json.loads(blob)
            elif m.name.startswith("state/") and _allowed(m.name[6:]):
                state[m.name[6:]] = blob
            elif m.name.startswith("etc/") and m.name[4:] in ETC_FILES:
                etc[m.name[4:]] = blob
    if not man or man.get("format") != FORMAT:
        raise ValueError("not an AstroCave settings file (no manifest)")
    return man, state, etc


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def import_bundle(state_dir: Path, data: bytes, include_etc: bool = False) -> dict:
    """Write an export's settings into ``state_dir`` (the web service's own folder); /etc files are staged for the
    root helper. Returns what was done."""
    state_dir = Path(state_dir)
    man, state, etc = read_bundle(data)
    backup, _ = export(state_dir, Path("/nonexistent"))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    _write(state_dir / "backups" / f"settings-before-import-{stamp}.tar.gz", backup)
    done, notes = [], []
    for n, blob in state.items():
        if n == PARK:
            notes.append(_park(state_dir, blob))
            continue
        if _secret(n, blob):
            notes.append(f"{n} skipped: it holds a password, token or key")
            continue
        if n == "remote/settings.json":
            try:
                s = json.loads(blob)
                if s.get("enabled"):
                    s["enabled"] = False
                    notes.append("remote storage imported switched off: enter its password here, then switch it on")
                blob = (json.dumps(s, indent=2) + "\n").encode()
            except ValueError:
                continue
        if n in PHD2_FILES:
            _write(state_dir / "settings-etc.proposed" / "phd2" / n, blob)
        else:
            _write(state_dir / n, blob)
        done.append(n)
    staged = []
    if include_etc and etc:
        for n, blob in etc.items():
            _write(state_dir / "settings-etc.proposed" / n, blob)
            staged.append(n)
    _write(state_dir / "settings.proposed", json.dumps({"etc": staged, "from": man.get("host", ""),
                                                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}).encode())
    return {"ok": True, "from": man.get("host", ""), "made_utc": man.get("made_utc", ""),
            "astrocave": man.get("astrocave", ""), "imported": sorted(done), "etc": staged, "notes": notes,
            "backup": f"backups/settings-before-import-{stamp}.tar.gz"}


def _park(state_dir: Path, blob: bytes) -> str:
    """The exported park position becomes an unclaimed reference: the rig adopts it only when its parked mount
    stands on it. A rig that already has its own park position keeps it."""
    try:
        src = json.loads(blob)
        refs = src.get("mounts") or {}
        ref = refs.get(src.get("current", "")) or next(iter(refs.values()), None) or \
            ({"position": src["position"], "parked": src.get("parked")} if src.get("position") else None)
    except (ValueError, AttributeError, KeyError):
        return "park position not readable: not imported"
    if not ref or not ref.get("position"):
        return "no park position in the file"
    here = state_dir / PARK
    try:
        cur = json.loads(here.read_text())
    except (OSError, ValueError):
        cur = {"current": "", "mounts": {}, "unclaimed": None}
    if cur.get("mounts"):
        return "park position not imported: this rig has its own (Set park here to change it)"
    cur["unclaimed"] = {"position": ref["position"], "parked": bool(ref.get("parked"))}
    _write(here, (json.dumps(cur, indent=2) + "\n").encode())
    return "park position imported: adopted once the parked mount is confirmed standing on it"


def apply_etc(state_dir: Path, etc_dir: Path = Path("/etc/acave")) -> dict:
    """Root: put staged /etc/acave files in place (the old ones kept as *.before-import-*); then AstroCave and PHD2
    are restarted by the caller."""
    req, stage = Path(state_dir) / "settings.proposed", Path(state_dir) / "settings-etc.proposed"
    if not req.exists():
        return {"ok": True, "message": "nothing to do", "etc": []}
    stamp, put = time.strftime("%Y%m%d-%H%M%S"), []
    try:
        for n in ETC_FILES:
            src = stage / n
            if not src.is_file():
                continue
            dst = Path(etc_dir) / n
            if dst.exists():
                os.replace(dst, dst.with_name(f"{n}.before-import-{stamp}"))
            data = src.read_bytes()
            mode = 0o640 if n == "api.toml" else 0o644
            dst.write_bytes(data)
            os.chmod(dst, mode)
            put.append(n)
            src.unlink()
        for n in PHD2_FILES:
            src = stage / "phd2" / n
            if src.is_file():
                dst = Path(state_dir) / n
                os.replace(src, dst)
                st = Path(state_dir).stat()
                os.chown(dst, st.st_uid, st.st_gid)   # the service user's, like its folder
                put.append(n)
    finally:
        req.unlink(missing_ok=True)
    return {"ok": True, "message": f"settings imported; put in place: {', '.join(put)}" if put else "settings imported",
            "etc": put}


def main(argv: list[str]) -> int:
    import shutil
    import subprocess
    import sys
    if argv[1:2] != ["apply"] or os.geteuid() != 0:
        print("usage (root): acave-settings apply", file=sys.stderr)
        return 2
    state = Path(os.environ.get("ACAVE_STATE_DIR", "/var/lib/acave"))
    subprocess.run(["systemctl", "stop", "acave-phd2"], check=False)   # it would write its old profile back
    r = apply_etc(state)
    if "api.toml" in r["etc"] and shutil.which("chgrp"):
        subprocess.run(["chgrp", "acave", "/etc/acave/api.toml"], check=False)
    (state / "settings-import.json").write_text(json.dumps({**r, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                      time.gmtime())}) + "\n")
    subprocess.run(["systemctl", "restart", "acave-phd2", "acave-api"], check=False)
    print(r["message"])
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv))
