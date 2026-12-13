"""Data folders on a drive that has gone away.

A folder of the data volume can link to a USB stick (a solar folder, for example). When the stick
drops off the USB, Linux unmounts it and does not mount it again by itself: the link then lands in an empty folder
of the Pi's own card, owned by root, and every recording there fails. A USB hub reset alone can unmount the
stick and make the solar folder look empty. This finds such folders, so the page can say so (with the command that
mounts it again: that needs root) and the recordings can go to the card meanwhile.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

DRIVE_ROOTS = ("mnt", "media")  # where removable drives are mounted


def missing_drive(folder: Path, ismount: Callable[[str], bool] = os.path.ismount) -> str | None:
    """The mount point ``folder`` should be on but is not (the drive is gone), else None."""
    try:
        real = Path(os.path.realpath(folder))
    except OSError:
        return None
    parts = real.parts
    if len(parts) < 3 or parts[1] not in DRIVE_ROOTS:
        return None
    mount_point = str(Path(parts[0], parts[1], parts[2]))
    return None if ismount(mount_point) else mount_point


def missing_drives(data_dir: Path, ismount: Callable[[str], bool] = os.path.ismount) -> dict[str, str]:
    """{folder name: mount point} for the data folders whose drive is not mounted."""
    out: dict[str, str] = {}
    try:
        entries = list(Path(data_dir).iterdir())
    except OSError:
        return out
    for p in entries:
        if p.is_symlink():
            mp = missing_drive(p, ismount)
            if mp:
                out[p.name.removesuffix(".on-drive")] = mp
    return out


def problem(data_dir: Path, ismount: Callable[[str], bool] = os.path.ismount) -> str:
    """For the health watch: what is wrong and how to put it right, or ""."""
    gone = missing_drives(data_dir, ismount)
    if not gone:
        return ""
    points = sorted(set(gone.values()))
    aside = any(p.name.endswith(".on-drive") for p in Path(data_dir).iterdir()) if Path(data_dir).is_dir() else False
    meanwhile = " Frames are being saved on the card meanwhile, and move onto the drive when it is back." if aside else ""
    return (f"the drive for {', '.join(sorted(gone))} is not mounted ({', '.join(points)}): unplugged, or it "
            f"dropped off the USB. Plug it in and run on the Pi: sudo mount {points[0]}.{meanwhile}")


# ---------------------------------------------------------------------------------------------- the data drive
# the data folders go on the USB stick first (the card is small, slow and wears), with a safety
# net for a stick that drops. The data folder itself stays where it is (every part of AstroCave keeps its paths);
# each of its folders becomes a link to the stick's copy while the stick is there and writable. If the stick goes
# (unplugged, a USB reset, or mounted read-only), every link to it is at once swapped for a plain folder on the
# card, so frames keep being saved, and the page is told; when the stick is back and nothing is running, what was
# saved on the card meanwhile is moved onto it and the links are put back.
DRIVE_FOLDERS = ("Autorun", "Preview", "Live", "Events", "Objects", "GuideVideo", "SkySurvey", "SkylineScan", "Stacked",
                 "Plan", ".incoming", "Other recordings", "Sun", "Moon")   # "solar" until 0.13.225
LINK_ASIDE = ".on-drive"          # a link set aside while its drive is gone: <folder>.on-drive


def drive_usable(drive: Path, ismount: Callable[[str], bool] = os.path.ismount, min_free: int = 1_000_000_000) -> str:
    """"" when ``drive`` is mounted, writable and has room, else why not."""
    if not ismount(str(drive)):
        return f"{drive} is not mounted"
    if not os.access(drive, os.W_OK):
        return f"{drive} cannot be written to (mounted read-only?)"
    try:
        probe = drive / ".acave-write-test"
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        return f"{drive} cannot be written to: {exc}"
    try:
        if shutil.disk_usage(drive).free < min_free:
            return f"{drive} is nearly full"
    except OSError as exc:
        return f"{drive}: {exc}"
    return ""


def _same_file(a: str, b: Path) -> bool:
    try:
        if os.path.getsize(a) != b.stat().st_size:
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                x, y = fa.read(1 << 20), fb.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def unmovable(src: Path) -> list[str]:
    """Folders under ``src`` whose files AstroCave could copy but not remove (e.g. a solar folder made by
    another user without group write; otherwise every retry copies the same large video onto the stick again)."""
    return [root for root, _, files in os.walk(src) if files and not os.access(root, os.W_OK | os.X_OK)]


def _merge_into(src: Path, dst: Path) -> int:
    """Every file of ``src`` moved into ``dst`` (the same layout), nothing overwritten; the files moved. A file
    already there with the same bytes (an earlier, interrupted move) is not copied a second time."""
    bad = unmovable(src)
    if bad:
        raise PermissionError(f"AstroCave cannot remove files from {bad[0]} (made by another user?); on the Pi: "
                              f"sudo chown -R acave:acave '{src}'")
    n = 0
    for root, _, files in os.walk(src):
        rel = Path(root).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            here, target = os.path.join(root, f), dst / rel / f
            if target.exists():
                if _same_file(here, target):
                    os.unlink(here)
                    n += 1
                    continue
                stem, suf = os.path.splitext(f)
                target = dst / rel / f"{stem}.from-card{suf}"
                k = 2
                while target.exists():
                    target, k = dst / rel / f"{stem}.from-card-{k}{suf}", k + 1
            shutil.move(here, target)
            n += 1
    shutil.rmtree(src, ignore_errors=True)
    return n


# the Sun and the Moon have their own folders under the gallery: the Sun's and the
# Moon's recordings and pictures from before, sorted into Sun/<date> and Moon/<date> once. Moved, never deleted or
# overwritten (a name already there gets ".moved-2"); empty folders left behind are removed.
SORTED_MARK = ".sun-moon-sorted"
OBJECTS_MARK = ".objects-sorted"   # the gallery's objects sorted into Objects/ (the moves inside)
_BODY_PREFIX = {"sun": "Sun", "moon": "Moon"}
_PREVIEW_BODY = {"the Sun": "Sun", "Sun": "Sun", "the Moon": "Moon", "Moon": "Moon"}


def _free_name(target: Path) -> Path:
    k = 2
    while target.exists():
        target, k = target.with_name(f"{target.stem.split('.moved-')[0]}.moved-{k}{target.suffix}"), k + 1
    return target


def _day_of(f: Path) -> str:
    import re  # noqa: PLC0415
    m = re.search(r"(20\d\d)(\d\d)(\d\d)-\d{6}", f.name) or re.search(r"(20\d\d)-(\d\d)-(\d\d)", f.name)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return time.strftime("%Y-%m-%d", time.localtime(f.stat().st_mtime))


def sort_sun_moon(data_dir: Path) -> int:
    """Move the Sun's and the Moon's older files into their folders (see above); the files moved."""
    data_dir, n = Path(data_dir), 0
    solar = data_dir / "solar"
    if solar.is_dir():
        for day in sorted(p for p in solar.iterdir() if p.is_dir()):
            for f in sorted(day.iterdir()):
                body = _BODY_PREFIX.get(f.name.split("_", 1)[0])
                if body and f.is_file():
                    dst = data_dir / body / day.name
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), str(_free_name(dst / f.name)))
                    n += 1
            if not any(day.iterdir()):
                day.rmdir()
    for name, body in _PREVIEW_BODY.items():
        src = data_dir / "Preview" / name
        if not src.is_dir():
            continue
        for f in sorted(src.iterdir()):
            if f.is_file():
                dst = data_dir / body / _day_of(f)
                dst.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(_free_name(dst / f.name)))
                n += 1
        if not any(src.iterdir()):
            src.rmdir()
    return n


# solar/ held the Sun's, the Moon's and other recordings; since 0.13.224 the
# Sun and the Moon have their own folders, so what is left is "Other recordings". Its files move across (never
# overwritten), then the old link (or the empty folder) goes; the files' folder on the stick is removed only if empty.
RENAMED_MARK = ".solar-renamed"
OTHER_RECORDINGS = "Other recordings"


def rename_solar(data_dir: Path) -> int:
    data_dir, n = Path(data_dir), 0
    old = data_dir / "solar"
    if not (old.exists() or old.is_symlink()):
        return 0
    sort_sun_moon(data_dir)                      # the Sun's and the Moon's to their folders first
    real = Path(os.path.realpath(old))
    new = data_dir / OTHER_RECORDINGS
    if real.is_dir():
        for root, dirs, files in os.walk(real):
            rel = Path(root).relative_to(real)
            for f in files:
                dst = new / rel
                dst.mkdir(parents=True, exist_ok=True)
                shutil.move(os.path.join(root, f), str(_free_name(dst / f)))
                n += 1
        for root, dirs, files in os.walk(real, topdown=False):   # empty folders only
            if Path(root) != real and not os.listdir(root):
                os.rmdir(root)
    if old.is_symlink():
        old.unlink()                             # a link, not data: the data moved above
        if real.is_dir() and not os.listdir(real):
            real.rmdir()
    elif old.is_dir() and not os.listdir(old):
        old.rmdir()
    return n


class DataDrive:
    """Keeps the data folders on the drive when it can, on the card when it cannot (see above)."""

    def __init__(self, data_dir: Path, drive: Path | None, busy: Callable[[], bool],
                 ismount: Callable[[str], bool] = os.path.ismount, folders: tuple[str, ...] = DRIVE_FOLDERS) -> None:
        self.data_dir, self.drive, self.busy, self.ismount, self.folders = Path(data_dir), drive, busy, ismount, folders
        self.state, self.note, self.moved = "card", "", 0
        self.failed_at, self.retry_s = 0.0, 600.0   # after a failed move: wait before trying again

    def home(self) -> Path | None:
        return self.drive / "data" if self.drive else None

    def check(self) -> dict:
        """One look (the health watch runs it every few seconds): fall back at once; move onto the drive only when
        nothing is running."""
        if self.drive is None:
            self.state, self.note = "card", "no data drive set"
            self.sort_once()
            return self.status()
        why = drive_usable(self.drive, self.ismount)
        if why:
            fell = self._fall_back()
            self.state, self.note = "fallback" if fell or self._any_aside() else "card", why
            return self.status()
        if self._needs_move() and not self.busy() and time.time() - self.failed_at >= self.retry_s:
            # the page sees "moving" while it runs (a first move of a few GB takes minutes on USB 2)
            self.state, self.note = "moving", "the data folders are moving onto the drive"
            try:
                self._move_onto_drive()
                self.failed_at = 0.0
            except OSError as exc:
                # not every few seconds again: the page says why, the next try is in 10 minutes
                self.failed_at = time.time()
                self.state, self.note = "stuck", f"moving onto the drive stopped: {exc}"
                return self.status()
        if self.failed_at and self._needs_move():
            return self.status()   # still "stuck", with its reason
        self.state = "drive" if not self._needs_move() else "waiting"
        if self.state == "drive":
            self.sort_once()
        self.note = "" if self.state == "drive" else "the drive is back: the card's folders move onto it when nothing is running"
        return self.status()

    def sort_once(self) -> None:
        """The Sun's and the Moon's older files into Sun/ and Moon/, and solar/ into Other recordings/, once each,
        while nothing runs."""
        if not self.data_dir.is_dir() or self.busy():
            return
        renamed = self.data_dir / RENAMED_MARK
        if not renamed.exists():
            try:
                n = rename_solar(self.data_dir)
                renamed.write_text(f"{n} files moved {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                if n:
                    log.info("data: %d files moved from solar/ into %s/", n, OTHER_RECORDINGS)
            except OSError as exc:
                log.warning("data: renaming solar/ stopped: %s", exc)
        objects = self.data_dir / OBJECTS_MARK
        if not objects.exists():
            try:
                from .gallery import organize_objects  # noqa: PLC0415
                moves = organize_objects(self.data_dir)
                # the log of every move (auditable, and what an undo would read)
                objects.write_text(json.dumps({"utc": time.strftime("%Y-%m-%d %H:%M:%S"), "moves": moves}, indent=1))
                if moves:
                    log.info("data: %d gallery items sorted into Objects/ and Events/Tests/", len(moves))
            except OSError as exc:
                log.warning("data: sorting the gallery into Objects/ stopped: %s", exc)
        mark = self.data_dir / SORTED_MARK
        if mark.exists():
            return
        try:
            n = sort_sun_moon(self.data_dir)
            mark.write_text(f"{n} files moved {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            if n:
                log.info("data: %d Sun and Moon files sorted into Sun/ and Moon/", n)
        except OSError as exc:
            log.warning("data: sorting the Sun and Moon files stopped: %s", exc)

    def status(self) -> dict:
        return {"state": self.state, "drive": str(self.drive) if self.drive else None, "note": self.note,
                "moved_files": self.moved}

    def _any_aside(self) -> bool:
        return any((self.data_dir / (f + LINK_ASIDE)).is_symlink() for f in self.folders)

    def _needs_move(self) -> bool:
        home = self.home()
        for f in self.folders:
            p = self.data_dir / f
            if not (p.is_symlink() and os.path.realpath(p) == str((home / f).resolve())):
                return True
        return False

    def _fall_back(self) -> bool:
        """Every link onto the gone drive set aside and replaced by a plain folder on the card."""
        fell = False
        for f in self.folders:
            p = self.data_dir / f
            # a link onto this drive, which is not usable now (checked by the caller)
            if p.is_symlink() and (os.path.realpath(p) + "/").startswith(os.path.realpath(self.drive) + "/"):
                aside = self.data_dir / (f + LINK_ASIDE)
                if aside.is_symlink() or aside.exists():
                    aside.unlink()
                p.rename(aside)
                p.mkdir()
                fell = True
        return fell

    def _move_onto_drive(self) -> None:
        home = self.home()
        home.mkdir(parents=True, exist_ok=True)
        for f in self.folders:
            p, target = self.data_dir / f, home / f
            target.mkdir(parents=True, exist_ok=True)
            aside = self.data_dir / (f + LINK_ASIDE)
            if p.is_symlink():
                if os.path.realpath(p) == str(target.resolve()):
                    continue
                old = Path(os.path.realpath(p))   # a link elsewhere (the old solar link): its files come along
                if old.is_dir() and old != target:
                    self.moved += _merge_into(old, target)
                p.unlink()
            elif p.is_dir():
                self.moved += _merge_into(p, target)
            if aside.is_symlink():
                aside.unlink()
            p.symlink_to(target)
