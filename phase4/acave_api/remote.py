"""Remote image storage: every saved frame also goes to a NAS, a computer or a drive, checked, in the background.

Frames are always saved on the Pi first, so imaging never waits on the network. A worker copies what is
new in the chosen folders (Autorun, Stacked, Live) to the target and checks each copy:

    folder   a mounted path: a USB drive, or a Samba / NFS share mounted at boot (phase4/tools/remote-mount.sh).
             It must be a mount point: with the drive or share missing, nothing is written (the SD card
             would fill up quietly instead). Checked by reading the copy back (SHA-256).
    ssh      rsync over ssh (NAS, Mac, Linux): AstroCave's own key, which the page shows to add on the target;
             no password is kept. Checked by a second rsync pass comparing checksums.
    rsyncd   a NAS's rsync service (rsync://host/module): its password is kept in a file only the service
             can read and is never shown again. Checked like ssh.
    sftp     an SFTP-only server (e.g. Windows OpenSSH): sftp with the same key; checked by the size.
    ftp      a NAS's FTP service (e.g. Buffalo LinkStations, whose old SMB 1 Linux cannot sign in to): uploaded
             under a temporary name, renamed when complete, checked by the size; FTPS when the NAS offers it.
             Its password is kept like the rsync one.

A copied file is recorded with its size, time and target; it is never copied twice to the same target and
copies again if it changes. Frames on the Pi are deleted only when the user chose that, and only once their
copy was checked: never, at once, or after some days.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings

log = logging.getLogger(__name__)

KINDS = ("folder", "ssh", "rsyncd", "sftp", "ftp")
KEEP = ("always", "after_copy", "after_days")
SETTLE_S = 15.0  # a file this new may still be being written
# the daily audit records and the reports are
# always copied, whatever folders are chosen, and never deleted from the rig after their copy (they are small and the
# rig's own page reads them)
ALWAYS_COPY = ("Activity", "Reports")
BATCH = 10  # files per transfer (rsync/sftp report progress per batch; folder and FTP per block)


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _squeeze_skip(p: Path) -> bool:
    """A .fz working copy (squeeze.py) whose original bytes the NAS already holds (plain or .zst) is not sent."""
    try:
        from .squeeze import remote_skip  # noqa: PLC0415
        return remote_skip(p)
    except Exception:  # noqa: BLE001 - when in doubt, copy
        return False


def renamed_rel(rel: str) -> str:
    """solar/<day>/<file> -> Sun/, Moon/ or "Other recordings"/<day>/<file> (by the file's sun_ / moon_ name)."""
    parts = rel.split("/")
    if parts[0] != "solar":
        return rel
    top = {"sun": "Sun", "moon": "Moon"}.get(parts[-1].split("_", 1)[0], "Other recordings")
    return "/".join([top] + parts[1:])


@dataclass
class RemoteSettings:
    enabled: bool = False
    kind: str = "ssh"
    path: str = ""  # folder: the mounted path; ssh/sftp: the folder on the target; rsyncd: the folder in the module
    host: str = ""
    port: int = 0  # 0: the default (22, or 873 for rsyncd)
    user: str = ""
    module: str = ""  # rsyncd
    folders: list[str] = field(default_factory=lambda: ["Autorun", "Stacked", "Live"])
    keep_local: str = "always"
    keep_days: int = 14
    # a folder's own time on the Pi after its copy is checked, in days, over keep_local (e.g. solar videos for
    # a week, while a night's lights still leave once copied; 0: as soon as the copy is checked)
    keep_days_by_folder: dict[str, int] = field(default_factory=dict)
    bwlimit_kbps: int = 0  # 0: no limit
    tls: bool = False  # ftp: FTPS (explicit TLS), when the NAS offers it

    def check(self) -> None:
        if self.kind not in KINDS:
            raise ConfigError(f"remote storage kind must be one of {', '.join(KINDS)}")
        if self.keep_local not in KEEP:
            raise ConfigError(f"keep_local must be one of {', '.join(KEEP)}")
        if not 1 <= self.keep_days <= 365 or not 0 <= self.bwlimit_kbps <= 1_000_000 or not 0 <= self.port <= 65535:
            raise ConfigError("keep days 1-365, bandwidth 0-1000000 kB/s, port 0-65535")
        if any(not isinstance(d, int) or not 0 <= d <= 365 for d in self.keep_days_by_folder.values()) \
                or any(not f or "/" in f or f.startswith(".") for f in self.keep_days_by_folder):
            raise ConfigError("a folder's keep days: 0-365, for a top-level folder name")
        bad = [f for f in self.folders if not f or "/" in f or f.startswith(".")]
        if not self.folders:
            raise ConfigError("name the folders to copy, separated by commas (e.g. Autorun, Stacked, Live, Sun, Moon)")
        if bad:
            raise ConfigError(f"folders are top-level folder names in the data folder, separated by commas "
                              f"(e.g. Autorun, Stacked), not paths: {', '.join(repr(f) for f in bad)}")
        for name, v in (("host", self.host), ("user", self.user), ("module", self.module)):
            if any(c in v for c in " \t\n'\"`$;|&<>\\"):
                raise ConfigError(f"the {name} has characters that are not allowed")
        if self.enabled:
            if self.kind == "folder" and not self.path.startswith("/"):
                raise ConfigError("give the mounted folder's full path (e.g. /mnt/astro)")
            if self.kind != "folder" and not self.host:
                raise ConfigError("give the target's host name or address")
            if self.kind in ("ssh", "sftp") and not self.user:
                raise ConfigError("give the user name on the target")
            if self.kind == "rsyncd" and not self.module:
                raise ConfigError("give the rsync module (the share name on the NAS)")
            if self.kind == "ftp" and not self.user:
                raise ConfigError("give the FTP user (or anonymous)")
            if self.kind == "ftp" and not self.path.strip("/"):
                raise ConfigError("give the folder on the NAS: its top level only lists the shared folders, so start "
                                  "with one of them (e.g. share/astro)")

    def target_id(self) -> str:
        """Which target a copy went to: a different target copies everything again."""
        return f"{self.kind}:{self.user}@{self.host}:{self.port}/{self.module}/{self.path}"


@dataclass
class RemoteState:
    state: str = "off"  # off | idle | copying | error
    pending: int = 0
    copied: int = 0  # this session
    copied_total: int = 0  # recorded for this target
    bytes_copied: int = 0
    deleted_local: int = 0
    last_copy_utc: str = ""
    last_error: str = ""
    last_error_utc: str = ""
    last_ok_utc: str = ""
    # progress of the pass now copying (kept afterwards as the last pass's figures)
    run_files: int = 0  # files in this pass
    run_done: int = 0  # files copied and checked
    run_bytes: int = 0
    run_bytes_done: int = 0
    run_started_utc: str = ""
    current: str = ""  # the file being sent now
    current_pct: float = 0.0
    rate_mbs: float = 0.0  # MB/s over this pass
    eta_s: int | None = None  # seconds left at that rate


class RemoteStorage:
    def __init__(self, data_dir: Path, state_dir: Path, run: Callable[..., subprocess.CompletedProcess] | None = None,
                 clock: Callable[[], float] = time.time, interval_s: float = 60.0) -> None:
        self.data_dir, self.dir = Path(data_dir), Path(state_dir) / "remote"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file, self.ledger_file = self.dir / "settings.json", self.dir / "copied.json"
        self.key, self.secret = self.dir / "id_ed25519", self.dir / "rsync.secret"
        self.known_hosts = self.dir / "known_hosts"
        self._run = run or (lambda cmd, **kw: subprocess.run(cmd, capture_output=True, text=True, **kw))
        self.clock, self.interval_s = clock, interval_s
        self.is_mount: Callable[[str | Path], bool] = real_mount
        self.settings = RemoteSettings()
        try:
            d = json.loads(self.file.read_text())
            self.settings = RemoteSettings(**{k: v for k, v in d.items() if k in {f.name for f in fields(RemoteSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        try:
            self.ledger: dict[str, dict] = json.loads(self.ledger_file.read_text())
        except (OSError, ValueError):
            self.ledger = {}
        self.state = RemoteState(state="idle" if self.settings.enabled else "off")
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active, self._t0, self._counted, self._cur_size, self._cur_done = False, 0.0, set(), 0, 0
        self._run_thread: threading.Thread | None = None

    # ------------------------------------------------------------- settings
    def update_settings(self, changes: dict) -> dict:
        changes = dict(changes)
        password = changes.pop("password", None)
        unknown = set(changes) - {f.name for f in fields(RemoteSettings)}
        if unknown:
            raise ConfigError(f"unknown remote storage setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(RemoteSettings, self.settings, changes)
        new.check()
        if password is not None:   # rsyncd / ftp; written once, never read back out
            self._write_private(self.secret, str(password))
        self.settings = new
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        self.state.state = "idle" if new.enabled else "off"
        self.state.last_error = ""
        self._wake.set()
        return self.status()

    def _write_private(self, path: Path, text: str) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(text + ("\n" if text and not text.endswith("\n") else ""))
        os.chmod(path, 0o600)

    def public_key(self) -> str:
        """AstroCave's ssh public key (made on first use): add it to the target's authorized_keys."""
        pub = self.key.with_suffix(".pub")
        if not pub.exists():
            r = self._run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"astrocave@{socket.gethostname()}",
                           "-f", str(self.key)])
            if r.returncode != 0:
                raise DeviceError(f"could not make an ssh key: {r.stderr.strip()}")
        return pub.read_text().strip()

    def status(self, brief: bool = False) -> dict:
        """``brief``: for the live status, without touching the target folder (a hung network share must
        not stall it)."""
        s = asdict(self.settings)
        out = {"settings": s, "state": asdict(self.state), "password_set": self.secret.exists(),
               "key_made": self.key.with_suffix(".pub").exists()}
        if self.settings.kind == "folder" and self.settings.path and not brief:
            out["mounted"] = self.is_mount(self.settings.path)
            try:
                out["free_gb"] = round(shutil.disk_usage(self.settings.path).free / 1e9, 1)
            except OSError:
                out["free_gb"] = None
        return out

    # ---------------------------------------------------------------- queue
    def start(self) -> RemoteStorage:
        self._thread = threading.Thread(target=self._loop, name="remote-storage", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._wake.set()

    def after_frame(self, dev: str, cap) -> None:
        """A frame was saved: look for new files soon (they are copied once settled)."""
        self._wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.interval_s)
            self._wake.clear()
            if self._stop.is_set():
                break
            if not self.settings.enabled:
                continue
            try:
                self.sync_once()
            except Exception as exc:  # noqa: BLE001 - reported, retried on the next pass
                log.exception("remote storage pass failed")
                self._error(str(exc))

    def pending(self) -> list[tuple[str, int, float]]:
        """(path relative to the data folder, size, mtime) of the files not yet copied to this target."""
        tid, now, out = self.settings.target_id(), self.clock(), []
        for top in list(dict.fromkeys(list(self.settings.folders) + list(ALWAYS_COPY))):
            base = self.data_dir / top
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file() or p.name.startswith(".") or p.suffix in (".tmp", ".part"):
                    continue
                if p.suffix == ".fz" and _squeeze_skip(p):   # the NAS has its original bytes already
                    continue
                st = p.stat()
                if now - st.st_mtime < SETTLE_S:
                    continue
                rel = str(p.relative_to(self.data_dir))
                e = self.ledger.get(rel)
                if e and e.get("target") == tid and e.get("size") == st.st_size and e.get("mtime") == int(st.st_mtime):
                    continue
                out.append((rel, st.st_size, st.st_mtime))
        return out

    # since 0.13.224/225, solar/ became Sun/, Moon/ and "Other recordings" on the Pi. The copies already on
    # the target move the same way (renamed there, not sent again) and the ledger follows; the folders to copy
    # get the new names in place of "solar" (else nothing new of the Sun or the Moon would ever be copied).
    def renamed_solar(self) -> int:
        """Once: the target's solar/ copies renamed like the Pi's; the copies moved."""
        mark = self.dir / "solar-renamed"
        if mark.exists() or self.clock() - getattr(self, "_renamed_try", -1e9) < 3600:
            return 0   # done, or tried within the hour (a NAS that refuses renames is not asked every minute)
        self._renamed_try = self.clock()
        s = self.settings
        if "solar" in s.folders or "solar" in s.keep_days_by_folder:
            changes: dict = {}
            if "solar" in s.folders:
                folders = [f for f in s.folders if f != "solar"]
                changes["folders"] = folders + [f for f in ("Sun", "Moon", "Other recordings") if f not in folders]
            if "solar" in s.keep_days_by_folder:   # e.g. {"solar": 7}, the videos kept a week
                days = dict(s.keep_days_by_folder)
                keep = days.pop("solar")
                changes["keep_days_by_folder"] = {**{f: keep for f in ("Sun", "Moon", "Other recordings")}, **days}
            self.settings = merged_settings(RemoteSettings, s, changes)
            write_atomic(self.file, json.dumps(asdict(self.settings), indent=2) + "\n")
            log.info("remote storage: folders %s, kept %s (was solar)", self.settings.folders,
                     self.settings.keep_days_by_folder)
        tid = self.settings.target_id()
        todo = [(rel, renamed_rel(rel)) for rel, e in list(self.ledger.items())
                if rel.startswith("solar/") and e.get("target") == tid]
        moved = 0
        if todo:
            moved = self._rename_on_target(todo)
            self._save_ledger()
        if moved == len(todo):
            mark.write_text(f"{moved} copies renamed {_utc()}\n")
        return moved

    def _rename_on_target(self, todo: list[tuple[str, str]]) -> int:
        """Rename copies on the target (folder or FTP); each one renamed has its ledger entry moved too."""
        s, n = self.settings, 0
        if s.kind == "folder":
            for old, new in todo:
                src, dst = Path(s.path) / old, Path(s.path) / new
                if dst.exists() or not src.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.rename(src, dst)
                self.ledger[new] = self.ledger.pop(old); n += 1
            return n
        if s.kind != "ftp":
            log.info("remote storage: renaming on a %s target is not supported: its solar/ copies stay there", s.kind)
            return 0
        import ftplib  # noqa: PLC0415
        root = s.path.rstrip("/")
        ftp = self._ftp()
        made: set[str] = set()
        try:
            for old, new in todo:
                d = root
                for part in Path(new).parent.parts:
                    d = f"{d}/{part}"
                    if d not in made:
                        try:
                            ftp.mkd(d)
                        except ftplib.error_perm:
                            pass   # there already
                        made.add(d)
                try:
                    ftp.rename(f"{root}/{old}", f"{root}/{new}")
                except ftplib.error_perm as exc:
                    log.warning("remote storage: %s not renamed on the NAS: %s", old, exc)
                    continue
                self.ledger[new] = self.ledger.pop(old); n += 1
        finally:
            try:
                ftp.quit()
            except Exception:  # noqa: BLE001
                ftp.close()
        log.info("remote storage: %d of %d solar/ copies renamed on the NAS", n, len(todo))
        return n

    def sync_once(self) -> int:
        """Copy and check what is pending; then delete local copies the settings allow. Returns files copied."""
        try:
            self.renamed_solar()
        except Exception as exc:  # noqa: BLE001 - tried again on the next pass; copying goes on meanwhile
            log.warning("remote storage: renaming solar/ copies: %s", exc)
        with self._lock:
            todo = self.pending()
            self.state.pending = len(todo)
            if todo:
                self._run_begin(todo)
            done, failed = 0, False
            for i in range(0, len(todo), BATCH):
                if self._stop.is_set() or not self.settings.enabled:
                    break
                batch = todo[i:i + BATCH]
                self.state.state = "copying"
                ok = self._copy(batch)
                self._batch_end(batch, ok)
                tid = self.settings.target_id()
                for rel, size, mtime in batch:
                    if rel in ok:
                        self.ledger[rel] = {"target": tid, "size": size, "mtime": int(mtime), "utc": _utc()}
                        self.state.bytes_copied += size
                        done += 1
                self.state.pending = len(todo) - i - len(batch) + (len(batch) - len(ok))
                self._save_ledger()
                if ok:
                    self.state.last_copy_utc = _utc()
                if len(ok) < len(batch):
                    failed = True
                    break   # the error is recorded; the rest waits for the next pass
            self.state.current, self.state.current_pct, self._active = "", 0.0, False
            self.state.eta_s = 0 if todo and not failed else None
            if not failed:
                self.state.state, self.state.last_ok_utc, self.state.last_error = "idle", _utc(), ""
            self.state.copied_total = sum(1 for e in self.ledger.values() if e.get("target") == self.settings.target_id())
            self._clean_local()
            return done

    # ------------------------------------------------------------- progress
    def _run_begin(self, todo: list[tuple[str, int, float]]) -> None:
        st = self.state
        st.run_files, st.run_done = len(todo), 0
        st.run_bytes, st.run_bytes_done = sum(t[1] for t in todo), 0
        st.run_started_utc, st.current, st.current_pct, st.rate_mbs, st.eta_s = _utc(), "", 0.0, 0.0, None
        self._t0, self._active, self._counted = time.monotonic(), True, set()
        self._run_thread = threading.current_thread()   # a Test during a pass does not count in it

    def _file_begin(self, rel: str, size: int) -> None:
        if self._counting():
            self.state.current, self.state.current_pct = rel, 0.0
            self._cur_size, self._cur_done = size, 0

    def _sent(self, n: int) -> None:
        """``n`` more bytes of the current file have gone."""
        if not self._counting():
            return
        self._cur_done += n
        self.state.run_bytes_done += n
        self.state.current_pct = round(100 * min(1.0, self._cur_done / max(self._cur_size, 1)), 1)
        self._rate()

    def _file_end(self, rel: str, ok: bool) -> None:
        if not self._counting():
            return
        if ok:
            self._counted.add(rel)
            self.state.run_done += 1
            self.state.copied += 1
            self.state.pending = max(0, self.state.pending - 1)
            self.state.copied_total += 1   # counted again from the ledger at the end of the pass
        else:   # it goes again: its bytes do not count
            self.state.run_bytes_done -= self._cur_done
        self._cur_done = 0
        self.state.current, self.state.current_pct = "", 0.0
        self._rate()

    def _batch_end(self, batch: list[tuple[str, int, float]], ok: set[str]) -> None:
        """rsync and sftp send a batch at once: count its files now. Folder and FTP counted each file already."""
        if not self._counting():
            return
        for rel, size, _ in batch:
            if rel in ok and rel not in self._counted:
                self._counted.add(rel)
                self.state.run_done += 1
                self.state.run_bytes_done += size
                self.state.copied += 1
                self.state.copied_total += 1
                self.state.pending = max(0, self.state.pending - 1)
        self._rate()

    def _counting(self) -> bool:
        return self._active and threading.current_thread() is self._run_thread

    def _rate(self) -> None:
        st, dt = self.state, time.monotonic() - self._t0
        if dt > 0.5 and st.run_bytes_done > 0:
            rate = st.run_bytes_done / dt
            st.rate_mbs = round(rate / 1e6, 1)
            st.eta_s = int((st.run_bytes - st.run_bytes_done) / rate)

    def _save_ledger(self) -> None:
        write_atomic(self.ledger_file, json.dumps(self.ledger))

    def _error(self, text: str) -> None:
        self.state.state, self.state.last_error, self.state.last_error_utc = "error", text[:400], _utc()
        log.warning("remote storage: %s", text)

    # ------------------------------------------------------------ transports
    def _copy(self, batch: list[tuple[str, int, float]]) -> set[str]:
        s = self.settings
        rels = [b[0] for b in batch]
        if s.kind == "folder":
            return self._copy_folder(rels)
        if s.kind == "sftp":
            return self._copy_sftp(batch)
        if s.kind == "ftp":
            return self._copy_ftp(batch)
        return self._copy_rsync(rels)

    def _ftp(self):
        """A logged-in FTP connection (binary mode)."""
        import ftplib  # noqa: PLC0415
        s = self.settings
        password = self.secret.read_text().rstrip("\n") if self.secret.exists() else ""
        if not password and s.user != "anonymous":
            raise DeviceError("set the FTP password first")
        cls = ftplib.FTP_TLS if s.tls else ftplib.FTP
        ftp = self._ftp_class(cls)(timeout=60)
        ftp.connect(s.host, s.port or 21)
        ftp.login(s.user, password or "astrocave@")
        if s.tls:
            ftp.prot_p()
        ftp.voidcmd("TYPE I")
        return ftp

    def _ftp_class(self, cls):
        return cls

    def copied(self) -> dict[str, dict]:
        """{path: {size, mtime, utc}} of what is on this target (the gallery lists from it, without asking the NAS)."""
        tid = self.settings.target_id()
        return {rel: e for rel, e in list(self.ledger.items()) if e.get("target") == tid}

    def fetch(self, rel: str, dst: Path) -> None:
        """Bring one copied file back from the target into ``dst`` (the gallery opens frames that left the Pi)."""
        s = self.settings
        if rel not in self.copied():
            raise DeviceError(f"{rel} is not on the network drive")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        if s.kind == "folder":
            shutil.copyfile(Path(s.path) / rel, tmp)
        elif s.kind == "ftp":
            ftp = self._ftp()
            try:
                with open(tmp, "wb") as f:
                    ftp.retrbinary(f"RETR {s.path.rstrip('/')}/{rel}", f.write)
            finally:
                try:
                    ftp.quit()
                except Exception:  # noqa: BLE001
                    ftp.close()
        else:
            raise DeviceError(f"opening files from a {s.kind} target is not supported yet: they are on the network "
                              "drive; open them there")
        os.replace(tmp, dst)

    def _copy_ftp(self, batch: list[tuple[str, int, float]]) -> set[str]:
        import ftplib  # noqa: PLC0415
        s, ok = self.settings, set()
        root = s.path.rstrip("/")
        try:
            ftp = self._ftp()
        except (OSError, EOFError, ftplib.Error, DeviceError) as exc:
            hint = (" (the NAS only offers an old TLS version the Pi refuses: untick FTPS)"
                    if "UNSUPPORTED_PROTOCOL" in str(exc) or "WRONG_VERSION" in str(exc) else "")
            self._error(f"FTP to {s.host}: {exc}{hint}")
            return ok
        made: set[str] = set()
        try:
            for rel, size, _ in batch:
                parts = [p for p in (root.split("/") + list(Path(rel).parent.parts)) if p]
                d = "/" if root.startswith("/") else ""
                for part in parts:   # make the folders on the way (they may exist already)
                    d = f"{d}{part}" if d in ("", "/") else f"{d}/{part}"
                    if d not in made:
                        try:
                            ftp.mkd(d)
                        except ftplib.error_perm as exc:
                            try:   # it may exist already; if it does not either, say which folder could not be made
                                ftp.cwd(d)
                                ftp.cwd("/")
                            except ftplib.error_perm:
                                raise ftplib.error_perm(f"cannot make the folder {d} on the NAS ({exc}): check the "
                                                        "shared folder's name and that this user may write to it") from exc
                        made.add(d)
                name = Path(rel).name
                target = f"{d}/{name}" if d else name
                # not a dot-file: some NAS FTP servers refuse hidden names ("550 Operation not permitted")
                part_name = f"{d}/{name}.part" if d else f"{name}.part"
                self._file_begin(rel, size)
                with open(self.data_dir / rel, "rb") as f:
                    ftp.storbinary(f"STOR {part_name}", f, blocksize=1 << 16, callback=lambda b: self._sent(len(b)))
                if ftp.size(part_name) != size:
                    self._file_end(rel, False)
                    self._error(f"{rel}: the upload has the wrong size; it will be sent again")
                    continue
                try:
                    ftp.delete(target)   # a changed frame replaces the old copy
                except ftplib.error_perm:
                    pass
                ftp.rename(part_name, target)
                ok.add(rel)
                self._file_end(rel, True)
        except (OSError, EOFError, ftplib.Error) as exc:
            self._error(f"FTP to {s.host}: {exc}")
        finally:
            try:
                ftp.quit()
            except (OSError, EOFError, ftplib.Error):
                ftp.close()
        return ok

    def _copy_folder(self, rels: list[str]) -> set[str]:
        dest = Path(self.settings.path)
        if not self.is_mount(dest):
            self._error(f"{dest} is not mounted (drive unplugged or share down): nothing copied, the SD card "
                        "is not filled instead")
            return set()
        ok = set()
        for rel in rels:
            src, out = self.data_dir / rel, dest / rel
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(f".{out.name}.part")
                self._file_begin(rel, src.stat().st_size)
                with open(src, "rb") as fi, open(tmp, "wb") as fo:
                    while block := fi.read(1 << 20):
                        fo.write(block)
                        self._sent(len(block))
                    fo.flush()
                    os.fsync(fo.fileno())
                if _sha256(tmp) != _sha256(src):
                    tmp.unlink(missing_ok=True)
                    self._file_end(rel, False)
                    self._error(f"{rel}: the copy did not match; it will be copied again")
                    continue
                os.replace(tmp, out)
                ok.add(rel)
                self._file_end(rel, True)
            except OSError as exc:
                self._file_end(rel, False)
                self._error(f"{rel}: {exc}")
                break
        return ok

    def _ssh_cmd(self) -> list[str]:
        s = self.settings
        self.public_key()
        return ["ssh", "-i", str(self.key), "-p", str(s.port or 22), "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={self.known_hosts}",
                "-o", "ConnectTimeout=15"]

    def _rsync_base(self) -> tuple[list[str], str, dict]:
        """(rsync options, destination, extra environment)."""
        s = self.settings
        opts = ["rsync", "-rt", "--partial", "--chmod=F644,D755", "--timeout=60"]
        if s.bwlimit_kbps:
            opts.append(f"--bwlimit={s.bwlimit_kbps}")
        sub = s.path.strip("/")
        if s.kind == "ssh":
            opts += ["-e", " ".join(self._ssh_cmd())]
            dest = f"{s.user}@{s.host}:{s.path.rstrip('/') or '.'}/"
            return opts, dest, {}
        if not self.secret.exists():
            raise DeviceError("set the rsync password first")
        port = f":{s.port}" if s.port else ""
        user = f"{s.user}@" if s.user else ""
        opts.append(f"--password-file={self.secret}")
        return opts, f"rsync://{user}{s.host}{port}/{s.module}/{sub + '/' if sub else ''}", {}

    def _copy_rsync(self, rels: list[str]) -> set[str]:
        opts, dest, env = self._rsync_base()
        with tempfile.NamedTemporaryFile("w", suffix=".list", delete=False) as f:
            f.write("\n".join(rels) + "\n")
            listing = f.name
        try:
            r = self._run(opts + [f"--files-from={listing}", "./", dest], cwd=str(self.data_dir), timeout=3600)
            if r.returncode != 0:
                self._error(f"rsync failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
                return set()
            # the check: a dry run comparing checksums lists every file that still differs on the target
            v = self._run(opts + ["-n", "-c", "--itemize-changes", f"--files-from={listing}", "./", dest],
                          cwd=str(self.data_dir), timeout=3600)
            if v.returncode != 0:
                self._error(f"checking the copies failed ({v.returncode}): {(v.stderr or v.stdout).strip()[-300:]}")
                return set()
            differ = {ln.split(" ", 1)[1].strip() for ln in v.stdout.splitlines()
                      if ln[:2] in (">f", "<f") and " " in ln}
            if differ:
                self._error(f"{len(differ)} file(s) did not match after copying; they will be copied again")
            return set(rels) - differ
        finally:
            os.unlink(listing)

    def _copy_sftp(self, batch: list[tuple[str, int, float]]) -> set[str]:
        s = self.settings
        root = s.path.rstrip("/") or "."
        lines, dirs = [], set()
        for rel, _, _ in batch:
            parts = Path(rel).parent.parts
            for k in range(1, len(parts) + 1):
                d = "/".join(parts[:k])
                if d not in dirs:
                    dirs.add(d)
                    lines.append(f'-mkdir "{root}/{d}"')
            lines.append(f'put "{self.data_dir / rel}" "{root}/{rel}"')
        for rel, _, _ in batch:
            lines.append(f'ls -l "{root}/{rel}"')
        cmd = ["sftp", "-b", "-"] + self._ssh_cmd()[1:]
        cmd = [c if c != "-p" else "-P" for c in cmd] + [f"{s.user}@{s.host}"]
        r = self._run(cmd, input="\n".join(lines) + "\n", timeout=3600)
        if r.returncode != 0:
            self._error(f"sftp failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
            return set()
        sizes = {}
        for ln in r.stdout.splitlines():   # ls -l: perms links user group SIZE month day time name
            parts = ln.split()
            if len(parts) >= 9 and parts[0].startswith("-") and parts[4].isdigit():
                sizes[ln.split(None, 8)[8].strip()] = int(parts[4])
        ok = {rel for rel, size, _ in batch if sizes.get(f"{root}/{rel}") == size}
        if len(ok) < len(batch):
            self._error(f"{len(batch) - len(ok)} file(s) had the wrong size on the target; they will be copied again")
        return ok

    def test(self) -> dict:
        """Write a small file to the target and check it arrived (nothing else is touched)."""
        s = self.settings
        try:
            RemoteSettings(**{**asdict(s), "enabled": True}).check()   # what saving with it on would ask for
        except ConfigError as exc:
            return {"ok": False, "error": f"the saved settings are not complete ({exc}): fill them in and Save first"}
        probe = self.data_dir / "astrocave-remote-test.txt"   # not hidden: some NAS FTP servers refuse those
        probe.write_text(f"AstroCave remote storage test {_utc()}\n")
        try:
            s = self.settings
            if s.kind == "folder":
                ok = self._copy_folder([probe.name])
            elif s.kind == "sftp":
                ok = self._copy_sftp([(probe.name, probe.stat().st_size, 0.0)])
            elif s.kind == "ftp":
                ok = self._copy_ftp([(probe.name, probe.stat().st_size, 0.0)])
            else:
                ok = self._copy_rsync([probe.name])
            if probe.name not in ok:
                return {"ok": False, "error": self.state.last_error or "the test file did not arrive"}
            self.state.last_error, self.state.last_ok_utc = "", _utc()
            if self.state.state == "error":
                self.state.state = "idle"
            return {"ok": True, "message": f"wrote {probe.name} to the target"}
        finally:
            probe.unlink(missing_ok=True)

    # ------------------------------------------------------------- cleaning
    def _clean_local(self) -> None:
        s = self.settings
        if s.keep_local == "always" and not s.keep_days_by_folder:
            return
        tid, now = s.target_id(), self.clock()
        for rel, e in list(self.ledger.items()):
            if e.get("target") != tid or e.get("deleted"):
                continue
            p = self.data_dir / rel
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size != e.get("size") or int(st.st_mtime) != e.get("mtime"):
                continue   # changed since its copy: it copies again first
            if rel.split("/", 1)[0] in ALWAYS_COPY:
                continue   # the daily audit records and reports stay on the rig too
            own = s.keep_days_by_folder.get(rel.split("/", 1)[0])
            if own is not None:
                if now - st.st_mtime < own * 86400:
                    continue
            elif s.keep_local == "always" or (s.keep_local == "after_days" and now - st.st_mtime < s.keep_days * 86400):
                continue
            try:
                p.unlink()
                e["deleted"] = _utc()
                self.state.deleted_local += 1
            except OSError as exc:
                log.warning("could not delete %s after copying: %s", rel, exc)
        self._save_ledger()


def real_mount(path: str | Path) -> bool:
    """Whether a real filesystem is mounted at ``path``. A systemd automount point is itself a mount (autofs)
    even while the drive or share is away: looking inside mounts it, then /proc/mounts shows what is there."""
    p = os.path.realpath(path)
    try:
        os.listdir(p)   # an automount mounts on first use
    except OSError:
        return False
    try:
        with open("/proc/mounts") as f:
            types = [ln.split()[2] for ln in f if len(ln.split()) > 2 and ln.split()[1] == p]
    except OSError:
        return os.path.ismount(p)
    return any(t != "autofs" for t in types)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
