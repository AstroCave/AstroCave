"""Processing hand-off: the rig captures, the processing computer finishes the picture in PixInsight.

AstroCave hands a finished session to the processing computer, where PixInsight (licensed there, x86/Apple only,
so never on the Pi) stacks and finishes it with the approved presets, and the finished 16-bit TIF comes back to the
Gallery. This module is the rig's side: a small persistent queue of jobs. A job is made when a plan finishes (if the
user turned that on) or by hand from the page; the processing computer's service claims the next job, reports its progress, and
marks it done (with the Gallery path of the TIF) or failed. A claim that goes quiet for too long goes back to the
queue, so a computer that slept or was switched off never loses a job.

Presets: galaxy (the v6 standard), nebula (the SH2-229 preset: emission nebulae, H II regions, remnants), mosaic,
transients (a survey target's transient frames only).
The preset comes from the catalogue object at the target's position unless the job names one.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from acave_devices.errors import ConfigError

PRESETS = ("galaxy", "nebula", "mosaic", "transients")
# "transients" = one survey target's transient frames in a
# window, stacked with the galaxy finish into the Gallery event "Transient stacks". A computer that takes galaxies
# takes these too (computers paired before this kind existed have no "transients" box ticked).
# the rig's own Sun / H-alpha / Moon stacks, run on a processing computer when wherestack.py says it is better there.
# Only a companion that says it can run them gets them (``can``); the old keyless processing service never does.
STACK_KINDS = ("sun", "halpha", "moon", "touchup", "edit")
# a Gallery touch-up with the AI tools (star reduction / removal, denoise, sharpen, HDR) runs
# PixInsight's AI add-on tools on a processing computer. It goes to any computer whose companion says it can
# ("touchup" in its ``can``), whatever job kinds it is set to take: the user asked for it on the page.
ASKED_KINDS = ("touchup", "edit")   # "edit": open it in that computer's registered editor (editjob.py)
# what a stack job may write back, next to its first input, after the input's stem
RESULT_SUFFIXES = ("_stack.tif", "_sharp.tif", "_sharp.png", "_halpha.tif", "_halpha.png", "_halpha_orange.png")
STATES = ("queued", "claimed", "running", "done", "failed", "cancelled")
STALE_S = 3 * 3600   # a claimed job with no word from the processing computer for this long goes back to the queue
KEEP_DONE = 200      # finished jobs kept in the list
NEBULA_WORDS = ("nebula", "HII", "remnant")


def preset_for(obj_type: str | None) -> str:
    """The finishing preset for a catalogue object type: emission objects get the nebula preset, everything else
    (galaxies, clusters, unknown) the v6 standard."""
    t = obj_type or ""
    return "nebula" if any(w.lower() in t.lower() for w in NEBULA_WORDS) else "galaxy"


@dataclass
class Job:
    id: str
    target: str
    preset: str = "galaxy"
    ra_hours: float | None = None
    dec_deg: float | None = None
    panels: list[str] = field(default_factory=list)   # a mosaic: its panel targets, in order
    panel_dirs: list[str] = field(default_factory=list)   # and where each panel's lights are (from the data folder)
    since_utc: str = ""          # frames from this time on ("" = all of the target's frames)
    until_utc: str = ""
    exclude: list[str] = field(default_factory=list)  # parts of frame names to leave out
    reason: str = "by hand"      # by hand | plan finished
    created: float = 0.0
    state: str = "queued"
    worker: str = ""
    token: str = ""              # the current claim's: only its holder may report or finish
    claimed: float = 0.0
    heard: float = 0.0           # the processing computer's last word
    step: str = ""
    progress: float = 0.0        # 0-1
    log: list[str] = field(default_factory=list)
    result: str = ""             # the finished TIF's Gallery path
    error: str = ""
    finished: float = 0.0
    files: list[str] = field(default_factory=list)   # a stack job: its inputs (from the data folder)
    params: dict = field(default_factory=dict)       # a stack job: its settings (strength, keep, budget, stem ...)
    written: list[str] = field(default_factory=list)  # a stack job: the result files the computer sent back


@dataclass
class Settings:
    auto: bool = False           # a job for every target a finished plan imaged
    min_frames: int = 10         # ... with at least this many new frames


class ProcessingQueue:
    def __init__(self, state_dir: Path, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(state_dir) / "processing.json"
        self.clock = clock
        self._lock = threading.Lock()
        self.settings = Settings()
        self.jobs: list[Job] = []
        try:
            raw = self.path.read_text()
        except OSError:
            raw = ""
        if raw:
            try:
                d = json.loads(raw)
                self.settings = Settings(**{k: v for k, v in (d.get("settings") or {}).items() if k in Settings.__annotations__})
                self.jobs = [Job(**{k: v for k, v in j.items() if k in Job.__annotations__}) for j in d.get("jobs") or []]
            except (ValueError, TypeError, AttributeError):
                # never overwrite a record we could not read: kept aside for a look
                self.settings, self.jobs = Settings(), []
                self.path.replace(self.path.with_name(f"processing.bad-{int(time.time())}.json"))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"settings": asdict(self.settings), "jobs": [asdict(j) for j in self.jobs]}, indent=1))
        tmp.replace(self.path)

    def _get(self, jid: str) -> Job:
        for j in self.jobs:
            if j.id == jid:
                return j
        raise KeyError(jid)

    def _requeue_stale(self) -> None:
        now = self.clock()
        for j in self.jobs:
            if j.state in ("claimed", "running") and now - (j.heard or j.claimed) > STALE_S:
                j.log.append(f"no word from {j.worker or 'the processing computer'} for {STALE_S // 3600} h: back in the queue")
                j.state, j.worker, j.token, j.step, j.progress = "queued", "", "", "", 0.0

    # ------------------------------------------------------------------ the page
    def status(self) -> dict:
        with self._lock:
            self._requeue_stale()
            return {"settings": asdict(self.settings), "jobs": [asdict(j) for j in reversed(self.jobs)],
                    "presets": list(PRESETS)}

    def update_settings(self, d: dict) -> dict:
        with self._lock:
            if "auto" in d:
                self.settings.auto = bool(d["auto"])
            if "min_frames" in d:
                n = int(d["min_frames"])
                if not 1 <= n <= 10000:
                    raise ConfigError("min_frames 1-10000")
                self.settings.min_frames = n
            self._save()
            return asdict(self.settings)

    def create(self, target: str, preset: str | None = None, ra_hours: float | None = None,
               dec_deg: float | None = None, obj_type: str | None = None, panels: list[str] | None = None,
               since_utc: str = "", until_utc: str = "", exclude: list[str] | None = None,
               reason: str = "by hand", panel_dirs: list[str] | None = None, params: dict | None = None) -> dict:
        target = str(target or "").strip()[:80]
        if not target:
            raise ConfigError("a job needs a target")
        p = preset or ("mosaic" if panels else preset_for(obj_type))
        if p not in PRESETS:
            raise ConfigError(f"preset must be one of {', '.join(PRESETS)}")
        if p == "mosaic" and not panels:
            raise ConfigError("a mosaic job needs its panels")
        if panel_dirs and len(panel_dirs) != len(panels or []):
            raise ConfigError("a mosaic job needs one folder per panel")
        if p == "transients" and not since_utc:
            raise ConfigError("a transient stack needs the start of its window (since_utc)")
        with self._lock:
            for j in self.jobs:   # one waiting job per target is enough: a second request only widens it
                if j.target == target and j.state == "queued" and j.preset == p and p == "transients":
                    j.since_utc, j.until_utc, j.params = since_utc, until_utc, dict(params or j.params)
                    j.log.append(f"asked again ({reason}): window now {since_utc[:16]} to {until_utc[:16] or 'now'}")
                    self._save()
                    return asdict(j)
                if j.target == target and j.state == "queued" and j.preset == p:
                    j.since_utc = min(j.since_utc, since_utc) if j.since_utc and since_utc else ""
                    j.log.append(f"asked again ({reason}): still queued")
                    self._save()
                    return asdict(j)
            j = Job(id=secrets.token_hex(6), target=target, preset=p, ra_hours=ra_hours, dec_deg=dec_deg,
                    panels=list(panels or []), panel_dirs=list(panel_dirs or []), since_utc=since_utc,
                    until_utc=until_utc, exclude=list(exclude or []),
                    reason=reason, created=self.clock(), params=dict(params or {}))
            j.log.append(f"queued ({reason}), preset {p}")
            self.jobs.append(j)
            done = [x for x in self.jobs if x.state in ("done", "failed", "cancelled")]
            for x in done[:max(0, len(done) - KEEP_DONE)]:
                self.jobs.remove(x)
            self._save()
            return asdict(j)

    def create_stack(self, kind: str, files: list[str], params: dict | None = None, reason: str = "by hand") -> dict:
        """A Sun / H-alpha / Moon stack for a processing computer (wherestack.py chose it)."""
        if kind not in STACK_KINDS:
            raise ConfigError(f"stack kind must be one of {', '.join(STACK_KINDS)}")
        files = [str(f) for f in files if f]
        if not files or any(".." in Path(f).parts or f.startswith("/") for f in files):
            raise ConfigError("a stack job needs its files, inside the data folder")
        with self._lock:
            j = Job(id=secrets.token_hex(6), target=Path(files[0]).stem[:80], preset=kind, reason=reason,
                    created=self.clock(), files=files[:200], params=dict(params or {}))
            j.log.append(f"queued ({reason}), {kind} stack of {len(files)} file(s)")
            self.jobs.append(j)
            self._save()
            return asdict(j)

    def result_path(self, jid: str, name: str, token: str, data_dir: Path) -> Path:
        """Where a stack job's result file goes: next to its first input, named after the input's stem."""
        with self._lock:
            j = self._get(jid)
            self._holder(j, token)
            if j.preset not in STACK_KINDS:
                raise ConfigError("only a stack job sends files back this way")
            first = Path(j.files[0])
            stem = str(j.params.get("stem") or first.stem)
            name = str(name or "")
            if j.preset == "touchup":   # only the new picture the rig named, and its recipe beside it
                out = str(j.params.get("out_name") or "")
                allowed = (out, out[:-4] + ".touch.json") if out.endswith(".tif") else ()
                if not out or name not in allowed:
                    raise ConfigError(f"not a result name for this job: {name!r}")
            elif j.preset == "edit":   # whatever picture kind the editor saved, under the name the rig chose
                stem = str(j.params.get("out_stem") or "")
                if not stem or "/" in name or "\\" in name or name not in (
                        [stem + e for e in (".tif", ".tiff", ".png", ".jpg", ".jpeg")] + [stem + ".touch.json"]):
                    raise ConfigError(f"not a result name for this job: {name!r}")
            elif "/" in name or "\\" in name or not name.startswith(stem) or not name.endswith(RESULT_SUFFIXES) \
                    or name[len(stem):] not in RESULT_SUFFIXES:
                raise ConfigError(f"not a result name for this job: {name!r}")
            # a data folder may be a link (e.g. Objects -> a USB stick); its target counts, as in
            # gallery.local_path; otherwise every touch-up result there is refused as "outside the data folder".
            if ".." in first.parts or first.is_absolute() or not first.parts:
                raise ConfigError("outside the data folder")
            real_root = Path(os.path.realpath(Path(data_dir) / first.parts[0]))
            real_data = Path(os.path.realpath(data_dir))
            real = Path(os.path.realpath(Path(data_dir) / first.parent))
            if not any(real == r or r in real.parents for r in (real_root, real_data)):
                raise ConfigError("outside the data folder")
            d = Path(data_dir) / first.parent   # inside the data folder as the app sees it (not the link's target)
            j.written.append(name)
            self._save()
            return d / name

    def cancel(self, jid: str) -> dict:
        with self._lock:
            j = self._get(jid)
            if j.state in ("done", "failed", "cancelled"):
                raise ConfigError(f"the job is {j.state} already")
            j.state, j.finished = "cancelled", self.clock()
            j.log.append("cancelled from the page")
            self._save()
            return asdict(j)

    # ------------------------------------------------------------------ the processing computer
    def claim(self, worker: str, presets: list[str] | None = None, can: list[str] | None = None,
              transients_ok: bool = True) -> dict | None:
        """The oldest queued job, now the worker's; None when there is nothing to do. ``presets``: only those kinds
        (a paired processing computer takes what it is set to take). ``can``: the stack kinds its
        companion can run: a stack job only goes to a computer set to take it AND able to."""
        worker = str(worker or "mac")[:40]
        with self._lock:
            self._requeue_stale()
            for j in self.jobs:
                if j.preset in STACK_KINDS and (presets is None or j.preset not in (can or ())):
                    continue
                if j.preset == "transients" and not transients_ok:
                    continue   # a companion older than 0.1.25 would run it as a plain picture and fail
                takes = presets is None or j.preset in presets or j.preset in ASKED_KINDS \
                    or (j.preset == "transients" and "galaxy" in presets)
                if j.state == "queued" and takes:
                    now = self.clock()
                    j.state, j.worker, j.claimed, j.heard, j.step = "claimed", worker, now, now, "claimed"
                    j.token = secrets.token_hex(8)
                    j.log.append(f"claimed by {worker}")
                    self._save()
                    return asdict(j)
            return None

    def _holder(self, j: Job, token: str) -> None:
        if j.state not in ("claimed", "running"):
            raise ConfigError(f"the job is {j.state}: stop working on it")
        if j.token and token != j.token:
            raise ConfigError("the job was given back to the queue and claimed again: stop working on it")

    def progress(self, jid: str, step: str = "", progress: float | None = None, line: str = "", token: str = "") -> dict:
        with self._lock:
            j = self._get(jid)
            self._holder(j, token)
            j.state, j.heard = "running", self.clock()
            if step:
                j.step = str(step)[:120]
            if progress is not None:
                j.progress = max(0.0, min(1.0, float(progress)))
            if line:
                j.log.append(str(line)[:300])
                del j.log[:-200]
            self._save()
            return asdict(j)

    def finish(self, jid: str, result: str = "", error: str = "", token: str = "") -> dict:
        with self._lock:
            j = self._get(jid)
            self._holder(j, token)
            j.finished = self.clock()
            if error:
                j.state, j.error, j.step = "failed", str(error)[:500], "failed"
                j.log.append(f"failed: {j.error}")
            else:
                j.state, j.result, j.step, j.progress = "done", str(result)[:300], "done", 1.0
                j.log.append(f"done: {j.result}")
            self._save()
            return asdict(j)

    # ------------------------------------------------------------------ plans
    def plan_finished(self, imaged: dict[str, dict]) -> list[dict]:
        """A plan has finished: {target name: {"frames": n, "ra_hours", "dec_deg", "type", "since_utc"}}. With
        "auto" on, a job for each target with enough new frames. The job takes ALL the target's frames, not only
        tonight's (since_utc is left out on purpose): every night's job is the deepest picture so far."""
        if not self.settings.auto:
            return []
        out = []
        for name, info in imaged.items():
            if int(info.get("frames") or 0) >= self.settings.min_frames:
                out.append(self.create(name, ra_hours=info.get("ra_hours"), dec_deg=info.get("dec_deg"),
                                       obj_type=info.get("type"), reason="plan finished"))
        return out
