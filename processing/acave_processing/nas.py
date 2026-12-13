"""The NAS on this computer: the rig copies its frames there and clears them from itself after a while,
so a job for an older night reads them from the NAS. The share is the one this computer has mounted: the folder set
in the companion's settings, or found from the rig's own NAS settings (its host and share) among this computer's
SMB / NFS mounts (macOS smbfs, Linux cifs). An AFP mount is never used: it returned wrong data for large files."""
from __future__ import annotations

import subprocess
import urllib.parse
from pathlib import Path

OK_KINDS = ("smbfs", "cifs", "smb3", "nfs", "nfs4")


def mounts() -> list[tuple[str, str, str]]:
    """(source, mount point, kind) for every mount, macOS and Linux formats."""
    out = []
    # /sbin/mount by its full path: a login item's PATH has no /sbin (without it the companion stops)
    prog = "/sbin/mount" if Path("/sbin/mount").exists() else "/bin/mount" if Path("/bin/mount").exists() else "mount"
    for line in subprocess.run([prog], capture_output=True, text=True).stdout.splitlines():
        if " on " not in line:
            continue
        src, rest = line.split(" on ", 1)
        if " type " in rest:                                   # Linux: <src> on <mp> type <kind> (<opts>)
            mp, kind = rest.split(" type ", 1)
            kind = kind.split(" ", 1)[0]
        elif " (" in rest:                                     # macOS: <src> on <mp> (<kind>, <opts>)
            mp, kind = rest.rsplit(" (", 1)
            kind = kind.split(",", 1)[0].rstrip(")")
        else:
            continue
        out.append((src, mp, kind))
    return out


def share_root(rig_remote: dict, configured: str = "") -> Path | None:
    """The NAS share's folder here (the one holding Autorun/), or None."""
    if configured:
        p = Path(configured).expanduser()
        return p if (p / "Autorun").is_dir() else None
    if not rig_remote.get("enabled") or not rig_remote.get("host"):
        return None
    host = str(rig_remote["host"])
    share = Path(str(rig_remote.get("path") or "").rstrip("/")).name
    for src, mp, kind in mounts():
        if kind not in OK_KINDS or host not in src:
            continue
        name = urllib.parse.unquote(src.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1])
        if (not share or name == share) and (Path(mp) / "Autorun").is_dir():
            return Path(mp)
    return None


def work_dest(root: Path | None, configured: str = "") -> str:
    """Where a computer set to "NAS" or "both" puts its working files: as set, else AstroFits/AstroCave on the share
    when it is there (AstroCave's own folder), else "AstroCave Processing" on the share."""
    if configured:
        return configured
    if root is None:
        return ""
    for p in (root / "AstroFits" / "AstroCave", root / "AstroCave Processing"):
        if p.is_dir():
            return str(p)
    return str(root / "AstroCave Processing")
