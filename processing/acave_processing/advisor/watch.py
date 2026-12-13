"""The running work, checked the way a person would check it by hand.

  stall      a work folder's pixinsight/status.json not updated for stall_min while its step is not done/failed
             (a stack on the backup computer copies its status back every 10 s, so a long quiet status means a real stall)
  nas save   slow or stuck is told by the NAS folder's files growing, never by the process state (an SMB read
             shows as uninterruptible "U" while it is moving, which would give a false "stuck" alarm)
  space      free space on the working disk against the user's floor (default 1.3 TB)
  false fail a job the log calls failed whose picture is saved: NAS folder present with its final TIF + provenance,
             and the local working folder gone (finalize removes it only after every file matched on the NAS)

State between looks (sizes seen, when) is kept in a small JSON file, so "no growth for 20 min" spans the ticks.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path


def _size(p: Path) -> tuple[int, int]:
    n = total = 0
    for f in p.rglob("*"):
        try:
            if f.is_file() and not f.name.startswith("._"):
                n += 1
                total += f.stat().st_size
        except OSError:
            pass
    return n, total


def look(work_root, nas_work=None, state_file=None, floor_gb: float = 1300, stall_min: float = 45,
         save_stuck_min: float = 20, now: float | None = None, failed: list | None = None) -> list[dict]:
    """Findings, worst first: {level: bad|warn|ok, kind, target, text, paths}. failed: names of work folders the
    batch or queue called failed (checked against the NAS for a false failure)."""
    now = time.time() if now is None else now
    work_root = Path(work_root)
    nas = Path(nas_work) if nas_work else None
    state = {}
    if state_file and Path(state_file).exists():
        try:
            state = json.loads(Path(state_file).read_text())
        except ValueError:
            state = {}
    sizes = state.get("sizes", {})
    out: list[dict] = []

    for st in sorted(work_root.glob("*/pixinsight/status.json")) + sorted(work_root.glob("*/*/pixinsight/status.json")):
        folder = st.parents[1]
        try:
            d = json.loads(st.read_text())
        except (OSError, ValueError):
            continue
        age = (now - st.stat().st_mtime) / 60
        step = str(d.get("step") or "")
        if step not in ("done", "failed") and age > stall_min:
            out.append({"level": "bad", "kind": "stall", "target": folder.name,
                        "text": f"{folder.name}: no progress for {age:.0f} min (last step: {step or 'unknown'})",
                        "paths": [str(st)]})
        elif step == "failed":
            out.append({"level": "bad", "kind": "failed", "target": folder.name,
                        "text": f"{folder.name}: PixInsight stopped: {str(d.get('error') or '')[:200]}",
                        "paths": [str(st)]})

    # NAS saves: a local work folder whose NAS folder exists and is still being filled
    if nas and nas.is_dir():
        for local in sorted(p for p in work_root.iterdir() if p.is_dir()):
            dest = nas / local.name
            if not dest.is_dir():
                continue
            n, total = _size(dest)
            prev = sizes.get(local.name)
            if prev is None or total != prev["bytes"]:
                sizes[local.name] = {"bytes": total, "files": n, "since": now}
                if prev is not None:
                    out.append({"level": "ok", "kind": "saving", "target": local.name,
                                "text": f"{local.name}: saving to the NAS ({n} files, {total / 1e9:.1f} GB so far)",
                                "paths": [str(dest)]})
            elif (now - prev["since"]) / 60 > save_stuck_min:
                out.append({"level": "bad", "kind": "save_stuck", "target": local.name,
                            "text": f"{local.name}: NAS save not growing for {(now - prev['since']) / 60:.0f} min "
                                    f"({n} files, {total / 1e9:.1f} GB): retry the save on its own",
                            "paths": [str(local), str(dest)]})
        for gone in [k for k in sizes if not (work_root / k).exists()]:
            sizes.pop(gone)   # saved (the local folder went to the Trash after the check)

    # false failures: called failed, but the picture is safely on the NAS
    for name in failed or []:
        dest = nas / name if nas else None
        if dest and dest.is_dir() and not (work_root / name).exists() \
                and any(dest.glob("pixinsight/process/*.provenance.json")):
            out.append({"level": "warn", "kind": "false_failed", "target": name,
                        "text": f"{name}: reported failed, but its picture is saved and checked on the NAS "
                                f"(the failure was after the save): mark it done",
                        "paths": [str(dest)]})

    free_gb = shutil.disk_usage(work_root if work_root.exists() else Path.home()).free / 1e9
    if free_gb < floor_gb:
        out.append({"level": "warn", "kind": "space", "target": "",
                    "text": f"free space {free_gb:.0f} GB is under the {floor_gb:.0f} GB floor: finished work folders "
                            f"go to the Trash, which only you empty",
                    "paths": []})
    if state_file:
        Path(state_file).write_text(json.dumps({"sizes": sizes}))
    rank = {"bad": 0, "warn": 1, "ok": 2}
    return sorted(out, key=lambda f: rank[f["level"]])
