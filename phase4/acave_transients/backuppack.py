"""Pack the backup copies of the archive, by the app, so a backup copy is never left half packed by hand.

Each backup source of the NAS pause settings (``user@host:path/Autorun``) is a NAS-layout archive whose root is the
folder above ``Autorun``. Once a day, while the processing computer has no job, its root is packed in place with the
app's own checked packing (acave_api.squeeze pack-archive: every file checked against its fingerprint before its
original goes; resumable; other folders never touched), keeping KEEP_FREE_GB free on that disk:
  1. the host's copy of the packing code is brought up to date from this computer (acave_api only, by rsync);
  2. the run holds the host's packing lock (flock on <root>/.squeeze/pack.lock), so it never runs beside another
     packing run there (a hand copy, a second processing computer);
  3. its last lines are kept in the service log, and a failure (or files that failed) is a line the page shows.
This computer's own ssh key reaches the host (no password is ever typed or kept). No host addresses in the code: they come
from the rig's switch settings and rig.json.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from pathlib import Path

EVERY_S = 24 * 3600
KEEP_FREE_GB = 400
STATE = Path.home() / "ACave-dev" / "transients" / "backuppack.json"
CODE_DIR = "acave-squeeze/code"       # on the host, beside its venv (acave-squeeze/venv: numpy, astropy, zstandard)
VENV_PY = "acave-squeeze/venv/bin/python"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30"]


def roots(sources) -> list[tuple[str, str]]:
    """[(user@host, archive root)] from the backup sources (``where`` = user@host:path/Autorun)."""
    out = []
    for s in sources:
        if getattr(s, "kind", "") != "backup" or ":" not in s.where:
            continue
        host, path = s.where.split(":", 1)
        p = path.rstrip("/")
        root = p[: -len("/Autorun")] if p.endswith("/Autorun") else p
        if (host, root) not in out:
            out.append((host, root))
    return out


def due(now: float | None = None) -> bool:
    try:
        last = json.loads(STATE.read_text()).get("t")
    except (OSError, ValueError):
        return True   # never run here: due
    return last is None or (now or time.time()) - float(last) >= EVERY_S


def pack_one(host: str, root: str, run=subprocess.run, code_src: Path | None = None) -> str:
    """Sync the code, then pack ``root`` on ``host`` under its lock. Returns the run's summary line."""
    code_src = code_src or Path(__file__).resolve().parents[1] / "acave_api"
    r = run(["rsync", "-a", "--delete", "--exclude", "__pycache__", "-e", " ".join(SSH), f"{code_src}/",
             f"{host}:{CODE_DIR}/acave_api/"], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        return f"{host}: the packing code could not be brought up to date ({(r.stderr or '').strip()[:160]})"
    # a relative root ("NAS-rescue", as listed) is the home folder's: the command changes into the code
    # folder first, so the lock and the archive would be looked for there ("cannot open lock file")
    q = shlex.quote(root) if root.startswith("/") else '"$HOME"/' + shlex.quote(root.removeprefix("~/"))
    cmd = (f"mkdir -p {q}/.squeeze && cd {CODE_DIR} && flock -n {q}/.squeeze/pack.lock "
           f"nice -n 10 ionice -c3 ~/{VENV_PY} -m acave_api.squeeze pack-archive {q} --keep-free-gb {KEEP_FREE_GB}")
    r = run(SSH + [host, cmd], capture_output=True, text=True)
    if r.returncode == 1 and not r.stdout.strip():
        return f"{host}:{root}: another packing run holds the lock: next time"
    ends = [ln for ln in r.stdout.splitlines() if ln.startswith(("end", "STOP", "stop"))]
    fails = [ln for ln in r.stdout.splitlines() if ln.startswith("fail")]
    line = ends[-1] if ends else (r.stderr.strip().splitlines() or ["no summary"])[-1]
    return f"{host}:{root}: {line[:200]}" + (f" ({len(fails)} failed: see the host's packing log)" if fails else "")


def run_due(sources, say=print, run=subprocess.run, now: float | None = None) -> list[str]:
    if not due(now):
        return []
    lines = [pack_one(h, r, run=run) for h, r in roots(sources)]
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"t": now or time.time(), "lines": lines}))
    for ln in lines:
        say(f"backup packing: {ln}")
    return lines
