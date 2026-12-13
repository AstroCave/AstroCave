"""Choose a disk as the data drive from the page. By hand this takes a format, an fstab line and a chown before
AstroCave can write to it (otherwise: "cannot be written to (mounted read-only?)").

The web service (not root) lists the disks and leaves a request in ``<state_dir>/storage.proposed``; the root
helper (``acave-storage apply``, started by acave-storage.path) checks it again and does the work:

* never the system disk (the one holding /, /boot or /boot/efi), never a partition, a request under 2 minutes old;
* ``erase``: one ext4 partition labelled ``astrocave-data`` (everything on the disk is lost); otherwise the disk's
  existing ext4 partition is used as it is (nothing erased);
* an fstab line by UUID on the data-drive folder (``nofail``: a missing drive never stops the boot), any older line
  for that folder commented out; mounted; its top folder and ``data/`` owned by the AstroCave service user;
* the web service restarted, so it picks the drive up (the page refuses the request while anything is recording).

The result goes to ``<state_dir>/storage.json``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

LABEL = "astrocave-data"
MOUNT = Path("/mnt/astrocave-usb")   # the data-drive folder AstroCave already uses (config [paths] data_drive)
REQUEST_MAX_AGE_S = 120
SYSTEM_MOUNTS = ("/", "/boot", "/boot/efi", "/boot/firmware", "/usr", "/var")
FSTAB_NOTE = "# AstroCave data drive (chosen on the page)"


MOUNT_WAITS = "x-systemd.device-timeout=60,x-systemd.mount-timeout=20min"


def lsblk() -> dict:
    out = subprocess.run(["lsblk", "-J", "-b", "-o", "NAME,PATH,TYPE,SIZE,MODEL,TRAN,FSTYPE,LABEL,UUID,MOUNTPOINTS,RM"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def _mounts(dev: dict) -> list[str]:
    mp = dev.get("mountpoints") or []
    return [m for m in mp if m]


def _all_mounts(dev: dict) -> list[str]:
    out = _mounts(dev)
    for ch in dev.get("children") or []:
        out += _all_mounts(ch)
    return out


def disks(tree: dict, mount: Path = MOUNT) -> list[dict]:
    """The disks the page may offer: whole disks that are not the system disk, with what is on them."""
    out = []
    for d in tree.get("blockdevices", []):
        if d.get("type") != "disk" or str(d.get("name", "")).startswith(("loop", "zram", "ram", "mmcblk0boot")):
            continue
        mps = _all_mounts(d)
        system = any(m in SYSTEM_MOUNTS or m.startswith("[SWAP]") for m in mps)
        parts = [{"path": c.get("path"), "size": c.get("size"), "fstype": c.get("fstype"), "label": c.get("label"),
                  "uuid": c.get("uuid"), "mounts": _mounts(c)}
                 for c in d.get("children") or [] if c.get("type") == "part"]
        # LVM / crypt layers under a partition: their mounts count for the system check (done above)
        out.append({"path": d.get("path"), "size": d.get("size"), "model": (d.get("model") or "").strip(),
                    "tran": d.get("tran") or "", "removable": bool(d.get("rm")), "system": system,
                    "in_use": str(mount) in mps, "partitions": parts,
                    "ext4": next((p["path"] for p in parts if p["fstype"] == "ext4"), None)})
    return out


def check_request(req: dict, tree: dict, now: float, made: float) -> dict:
    """The disk the request names, if it may be used; else ValueError with the reason."""
    if not 0 <= now - made <= REQUEST_MAX_AGE_S:
        raise ValueError("the request is too old: choose the disk again")
    path = str(req.get("disk", ""))
    disk = next((d for d in disks(tree) if d["path"] == path), None)
    if disk is None:
        raise ValueError(f"{path or 'no disk'} is not a whole disk this computer has")
    if disk["system"]:
        raise ValueError(f"{path} holds the system: it is never used as the data drive")
    if not req.get("erase") and not disk["ext4"]:
        raise ValueError(f"{path} has no ext4 partition to use as it is: choose Erase to prepare it")
    if req.get("erase") and str(req.get("confirm", "")).strip() != path:
        raise ValueError(f"to erase it, type the disk's name ({path}) to confirm")
    return disk


def fstab_with(text: str, uuid: str, mount: Path = MOUNT) -> str:
    """fstab with the data-drive line for ``uuid`` (older lines for the same folder commented out)."""
    lines = []
    for ln in text.splitlines():
        f = ln.split()
        if f and not ln.lstrip().startswith("#") and len(f) >= 2 and f[1] == str(mount):
            lines.append("# " + ln + "   # replaced by the AstroCave data drive chosen on the page")
        elif ln.strip() == FSTAB_NOTE:
            continue
        else:
            lines.append(ln)
    while lines and not lines[-1].strip():
        lines.pop()
    # after an unclean shutdown the drive's file-system check can outlast a 10 s device wait and be stopped,
    # leaving the drive unmounted: room for the check to finish (nofail: the boot never waits for it)
    lines += [FSTAB_NOTE, f"UUID={uuid} {mount} ext4 defaults,noatime,nofail,{MOUNT_WAITS} 0 2"]
    return "\n".join(lines) + "\n"


def _run(*cmd: str) -> str:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=True).stdout


def apply(state_dir: Path, user: str = "acave") -> dict:
    """Root: carry out ``storage.proposed``."""
    req_file, result = state_dir / "storage.proposed", state_dir / "storage.json"

    def done(ok: bool, message: str) -> dict:
        r = {"ok": ok, "message": message, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(r) + "\n")
        os.replace(tmp, result)
        req_file.unlink(missing_ok=True)
        return r

    if not req_file.exists():
        return {"ok": True, "message": "nothing to do"}
    try:
        req = json.loads(req_file.read_text())
        disk = check_request(req, lsblk(), time.time(), req_file.stat().st_mtime)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        return done(False, str(exc))
    path = disk["path"]
    try:
        if subprocess.run(["mountpoint", "-q", str(MOUNT)]).returncode == 0:
            _run("umount", str(MOUNT))
        if req.get("erase"):
            for p in disk["partitions"]:
                for m in p["mounts"]:
                    if m != str(MOUNT):   # already unmounted above; a second umount would fail the run
                        _run("umount", m)
            _run("wipefs", "-a", *[p["path"] for p in disk["partitions"]], path)
            _run("parted", "-s", path, "mklabel", "gpt", "mkpart", LABEL, "ext4", "1MiB", "100%")
            _run("udevadm", "settle")
            part = json.loads(_run("lsblk", "-J", "-o", "PATH,TYPE", path))["blockdevices"][0]["children"][0]["path"]
            _run("mkfs.ext4", "-q", "-F", "-L", LABEL, "-m", "1", part)
        else:
            part = disk["ext4"]
            for p in disk["partitions"]:
                if p["path"] == part:
                    for m in p["mounts"]:
                        if m != str(MOUNT):   # already unmounted above (a second umount says "not mounted" and fails the run)
                            _run("umount", m)
        uuid = _run("blkid", "-s", "UUID", "-o", "value", part).strip()
        fstab = Path("/etc/fstab")
        new = fstab_with(fstab.read_text(), uuid)
        tmp = fstab.with_suffix(".acave-tmp")
        tmp.write_text(new)
        os.replace(tmp, fstab)
        _run("systemctl", "daemon-reload")
        MOUNT.mkdir(parents=True, exist_ok=True)
        _run("mount", str(MOUNT))
        _run("chown", f"{user}:{user}", str(MOUNT))
        os.chmod(MOUNT, 0o2775)
        (MOUNT / "data").mkdir(exist_ok=True)
        _run("chown", f"{user}:{user}", str(MOUNT / "data"))
        os.chmod(MOUNT / "data", 0o2775)
    except (subprocess.CalledProcessError, OSError, KeyError, IndexError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        return done(False, f"could not prepare {path}: {detail.strip()[:300]}")
    free = os.statvfs(MOUNT)
    r = done(True, f"{path} ({disk['model'] or 'disk'}) is the data drive: "
                   f"{free.f_bavail * free.f_frsize / 1e9:.0f} GB free" + (", freshly erased" if req.get("erase") else ""))
    subprocess.run(["systemctl", "restart", "acave-api"], check=False)   # it picks the drive up on start
    return r


def main(argv: list[str]) -> int:
    if argv[1:2] != ["apply"]:
        print("usage: acave-storage apply", file=sys.stderr)
        return 2
    if os.geteuid() != 0:
        print("acave-storage: run as root", file=sys.stderr)
        return 2
    r = apply(Path(os.environ.get("ACAVE_STATE_DIR", "/var/lib/acave")))
    print(r["message"])
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
