"""Edit a Gallery picture in this computer's registered editor.

The page asks; this computer takes the job, brings a COPY of the picture here (named as the new picture will be:
``<stem>_touch<N>.tif`` in ``~/AstroCave Edits``), and opens it in the editor this computer has registered for that
kind of file (macOS ``open``, Linux ``xdg-open``, Windows the file's association) or in the app chosen in this
computer's settings (``editor``). When the user saves it there (in place), the saved file goes back to the rig beside
the original (never changed) with a .touch.json saying it was edited by hand in that editor, where and when. One save,
one new picture; to go on, open it again from the Gallery.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

WAIT_S = 12 * 3600      # the copy stays open this long for a save
SETTLE_S = 4            # a save is taken once the file has not changed for this long
EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def edits_dir() -> Path:
    return Path.home() / "AstroCave Edits"


def can_open() -> bool:
    """A desktop to open an editor on (a Mac or Windows; Linux with a display)."""
    return sys.platform in ("darwin", "win32") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def open_in_editor(path: Path, app: str = "") -> str:
    """Open ``path`` in ``app`` or the registered editor; the editor's name for the record."""
    if sys.platform == "darwin":
        subprocess.run(["open", "-a", app, str(path)] if app else ["open", str(path)], check=True, timeout=60)
        if app:
            return app
        try:   # which app macOS opened it with (for the record)
            out = subprocess.run(["osascript", "-e", f'tell application "System Events" to get name of '
                                  f'(default application of (info for (POSIX file "{path}")))'],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            return out.removesuffix(".app") or "the registered editor"
        except Exception:  # noqa: BLE001
            return "the registered editor"
    if sys.platform == "win32":
        if app:
            subprocess.Popen([app, str(path)])
            return app
        os.startfile(str(path))  # noqa: S606 - the user's own registered editor
        return "the registered editor"
    subprocess.Popen([app, str(path)] if app else ["xdg-open", str(path)])
    return app or "the registered editor"


def _saved(stem: str, folder: Path, since: float) -> Path | None:
    """The newest file of this edit saved after ``since`` (in place, or "save as" another picture kind)."""
    best = None
    for p in folder.glob(stem + ".*"):
        if p.suffix.lower() in EXTS and p.stat().st_mtime > since + 0.5:
            if best is None or p.stat().st_mtime > best.stat().st_mtime:
                best = p
    return best


def run(job: dict, rig, report, stopped=lambda: "", app: str = "", clock=time.time, sleep=time.sleep) -> str:
    params = dict(job.get("params") or {})
    stem = str(params.get("out_stem") or "")
    if not stem:
        raise RuntimeError("the job does not name its new picture")
    src_rel = job["files"][0]
    folder = edits_dir()
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / (stem + Path(src_rel).suffix.lower())
    report("bringing a copy of the picture here", 0.05)
    rig.get_file(src_rel, copy)
    opened = clock()
    os.utime(copy, (opened, opened))
    editor = open_in_editor(copy, app)
    host = socket.gethostname()
    report(f"open in {editor} on {host}: save it there (in place) and it comes back to the Gallery", 0.2)
    seen, last = None, None
    while clock() - opened < WAIT_S:
        if stopped():
            raise RuntimeError(f"stopped: {stopped()}")
        p = _saved(stem, folder, opened)
        if p is not None:
            sig = (p, p.stat().st_mtime, p.stat().st_size)
            if sig == seen and clock() - last >= SETTLE_S:
                break
            if sig != seen:
                seen, last = sig, clock()
        sleep(1)
    else:
        raise RuntimeError(f"not saved in {editor} within {WAIT_S // 3600} h (the copy stays in {folder})")
    saved = seen[0]
    out_name = stem + saved.suffix.lower()
    report(f"saved in {editor}: sending {out_name} to the rig", 0.9)
    data = saved.read_bytes()
    rec = dict(params.get("record") or {}, path=str(Path(src_rel).parent / out_name).replace("\\", "/"),
               describe=f"edited by hand in {editor}", edited_in=editor, where=f"processing computer {host}",
               made_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), bytes=len(data),
               seconds=round(clock() - opened, 1))
    rig.put_result(job["id"], out_name, job.get("token", ""), data)
    rig.put_result(job["id"], stem + ".touch.json", job.get("token", ""), json.dumps(rec, indent=1).encode())
    for p in folder.glob(stem + ".*"):   # it is on the rig now (beside the original); nothing left behind here
        p.unlink(missing_ok=True)
    return json.dumps({"files": [out_name, stem + ".touch.json"], "editor": editor})
