"""Sign for release: a finished TIFF made into a signed artwork release by the observatory's own signing
engine, run as a separate program. Nothing of the signing itself is done here: the star marks, the
visible text, the watermark, the metadata, the catalog serial and the provenance record are all the engine's. This
module only builds the engine's command, runs it, reads its ``--json`` result and says in plain words what it means.

The order is always the same: a dry run first (the engine checks everything and says which serial it *would* give,
and writes nothing), then, only after a person has seen that and confirmed, the real run with the same inputs. A
real run is refused unless a dry run of exactly the same files, title, position and catalog state passed just before.

The engine's settings (where it is, the catalog file, the optional signing key) are this computer's
(``acave-processing sign-settings``). There is no default catalog: the step refuses to run until one is chosen.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:                                   # the signing time is in this computer's own time zone unless one is set
    from zoneinfo import ZoneInfo
    LOCAL_TZ = ZoneInfo(os.environ["ACAVE_TIMEZONE"]) if os.environ.get("ACAVE_TIMEZONE") else None
except Exception:  # noqa: BLE001 - no time zone data: local time
    LOCAL_TZ = None

SETTINGS = ("sign_engine", "sign_python", "sign_catalog", "sign_key", "sign_pubkey", "sign_out_dir")
TIMEOUT_S = 30 * 60                     # a large TIFF: the engine reads, marks, writes and re-reads it several times
PREVIEW_TTL_S = 60 * 60                 # a dry run older than this must be done again before signing
UPDATE_KEY_DIR = "release-signing"      # the folder of the key that signs AstroCave updates: never the artwork key

# the engine's exit codes (its README: "stable, for AstroCave")
OK, ERR, USAGE, NO_METADATA, ALREADY, VERIFY_FAILED, EXIF_FAILED, CATALOG_FAILED = 0, 1, 2, 3, 4, 5, 6, 7
NOT_STARTED = -1000                     # ours: the engine could not be started at all
TIMED_OUT = -1001                       # ours: it ran past TIMEOUT_S and was stopped


class SignSetupError(Exception):
    """The step cannot run yet (a setting is missing or wrong): the message says what to do."""


@dataclass
class SignRequest:
    image: str
    title: str
    xisf: str = ""
    ra: str = ""
    dec: str = ""
    date_obs: str = ""
    # where the title and the artist line go (any corner); the same corner stacks them
    title_pos: str = "lower_left"
    artist_pos: str = "lower_right"

    @classmethod
    def from_dict(cls, d: dict) -> "SignRequest":
        r = cls(**{k: str(d.get(k) or "").strip() for k in ("image", "title", "xisf", "ra", "dec", "date_obs")})
        for k in ("title_pos", "artist_pos"):
            v = str(d.get(k) or "").strip()
            if v:
                setattr(r, k, v)
        return r


@dataclass
class Outcome:
    ok: bool
    code: int
    dry_run: bool
    message: str                         # plain words: what happened and what to do
    serial: str = ""
    full_serial: str = ""
    serial_reused: bool = False
    checks: list = field(default_factory=list)
    outputs: dict = field(default_factory=dict)
    error: str = ""                      # the engine's own words, for the record
    missing: list = field(default_factory=list)   # code 3: which of "RA/Dec", "DATE-OBS"
    log: list = field(default_factory=list)       # the engine's progress lines (stderr), last ones
    preview_id: str = ""                 # a passed dry run: what the real run must quote
    when: str = ""                       # local time, e.g. "28 Nov 2026 10:15 EST"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def eastern_now() -> str:
    t = datetime.now(LOCAL_TZ) if LOCAL_TZ else datetime.now().astimezone()
    return t.strftime("%-d %b %Y %H:%M ") + (t.tzname() or "")


# ---------------------------------------------------------------- settings

def _expand(p: str) -> str:
    return str(Path(p).expanduser()) if p else ""


def engine_python(engine: str) -> str:
    """The Python the engine names in its own first line (``#!/usr/local/bin/python3 -I``), else this one."""
    try:
        with open(engine, "rb") as f:
            first = f.readline(300).decode(errors="replace")
    except OSError:
        first = ""
    if first.startswith("#!"):
        prog = first[2:].strip().split()
        if prog and Path(prog[0]).name.startswith("python") and os.access(prog[0], os.X_OK):
            return prog[0]
    return sys.executable


@dataclass
class SignSettings:
    engine: str = ""
    python: str = ""
    catalog: str = ""
    key: str = ""
    pubkey: str = ""
    out_dir: str = ""

    @classmethod
    def from_config(cls, cfg) -> "SignSettings":
        g = lambda k: _expand(cfg.get(k) or "")   # noqa: E731
        s = cls(engine=g("sign_engine"), python=g("sign_python"), catalog=g("sign_catalog"), key=g("sign_key"),
                pubkey=g("sign_pubkey"), out_dir=g("sign_out_dir"))
        if s.key and not s.pubkey and Path(s.key + ".pub").is_file():
            s.pubkey = s.key + ".pub"
        return s

    def interpreter(self) -> str:
        return self.python or engine_python(self.engine)

    def problems(self) -> list[str]:
        """What stops the step from running, in plain words (empty: ready)."""
        out = []
        if not self.engine:
            out.append("The signing engine is not set. Choose it with: acave-processing sign-settings --engine PATH/SIGNING-ENGINE")
        elif not Path(self.engine).is_file():
            out.append(f"The signing engine is not at {self.engine}.")
        if not self.catalog:
            out.append("No catalog file is chosen, so no serial can be given. There is no default on purpose: "
                       "choose it with: acave-processing sign-settings --catalog PATH")
        elif not Path(self.catalog).is_file():
            out.append(f"The catalog file {self.catalog} does not exist. The engine never starts a new catalog by "
                       "itself: check the path.")
        if self.key:
            if UPDATE_KEY_DIR in Path(self.key).parts:
                out.append(f"The signing key {self.key} is in a {UPDATE_KEY_DIR} folder: that key signs AstroCave "
                           "updates and is never used for artwork. Choose the artwork key.")
            elif not Path(self.key).is_file():
                out.append(f"The signing key {self.key} does not exist.")
        py = self.interpreter()
        if py and not os.access(py, os.X_OK):
            out.append(f"The Python for the engine ({py}) cannot be run.")
        return out


def save_settings(cfg, **kw) -> None:
    """Store the step's settings (only those given; "" clears one)."""
    vals = {f"sign_{k}": _expand(v) if v else "" for k, v in kw.items() if v is not None and f"sign_{k}" in SETTINGS}
    if "sign_key" in vals and vals["sign_key"] and UPDATE_KEY_DIR in Path(vals["sign_key"]).parts:
        raise SignSetupError(f"{vals['sign_key']} is in a {UPDATE_KEY_DIR} folder: that key signs AstroCave updates, "
                             "never artwork. Not saved.")
    cfg.set(**vals)


# ---------------------------------------------------------------- the engine's command

CORNERS = ("lower_left", "lower_right", "upper_left", "upper_right")   # the engine's own names


PLACE_WORDS = Path("~/ACave-dev/site-private/place_words.txt").expanduser()   # private: never printed or shipped


def place_words_in(title: str, words_file: Path | None = None) -> list[str]:
    """Titles never name a place (a place name in a published title reveals the site). The words are the user's
    private list (one a line, '#' comments); the engine refuses them too. Whole words, any case."""
    f = Path(words_file) if words_file else PLACE_WORDS
    try:
        lines = f.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    words = [w for w in (ln.split("#", 1)[0].strip() for ln in lines) if w]
    return [w for w in words if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", title or "", re.IGNORECASE)]


def request_problems(req: SignRequest) -> list[str]:
    """Plain checks before the engine is asked at all (the engine checks all of this again)."""
    out = []
    if not req.image:
        out.append("Choose the finished TIFF to sign.")
    elif not Path(req.image).expanduser().is_file():
        out.append(f"The TIFF {req.image} does not exist.")
    elif Path(req.image).suffix.lower() not in (".tif", ".tiff"):
        out.append("Only the finished TIFF export is signed, never the XISF master: choose the .tif file.")
    if not req.title:
        out.append("Give the picture a title (it is written on the picture and in its metadata).")
    elif place_words_in(req.title):
        out.append("The title names a place: take it out (a title never carries a place name).")
    if req.xisf and not Path(req.xisf).expanduser().is_file():
        out.append(f"The XISF master {req.xisf} does not exist.")
    if bool(req.ra) != bool(req.dec):
        out.append("Give both RA and Dec, or neither.")
    for k, what in (("title_pos", "title"), ("artist_pos", "signature line")):
        if getattr(req, k) not in CORNERS:
            out.append(f"The {what} goes in a corner: one of {', '.join(CORNERS)}.")
    return out


def sign_command(s: SignSettings, req: SignRequest, dry_run: bool) -> list[str]:
    cmd = [s.interpreter(), "-I", s.engine, "sign", _expand(req.image), req.title, "--catalog", s.catalog]
    cmd += ["--title-position", req.title_pos, "--artist-position", req.artist_pos]
    if req.xisf:
        cmd += ["--xisf", _expand(req.xisf)]
    if req.ra:
        cmd += ["--ra", req.ra, "--dec", req.dec]
    if req.date_obs:
        cmd += ["--date-obs", req.date_obs]
    if s.out_dir:
        cmd += ["--out-dir", s.out_dir]
    if s.key:
        cmd += ["--sign-key", s.key]
    if dry_run:
        cmd.append("--dry-run")
    cmd.append("--json")
    return cmd


def check_command(s: SignSettings, signed_tif: str) -> list[str]:
    cmd = [s.interpreter(), "-I", s.engine, "check", _expand(signed_tif)]
    if s.pubkey:
        cmd += ["--pubkey", s.pubkey]
    return cmd


def engine_env(base: dict | None = None) -> dict:
    """The engine needs exiftool and ssh-keygen: a login item's PATH lacks the package manager's folders."""
    env = dict(os.environ if base is None else base)
    parts = env.get("PATH", "/usr/bin:/bin").split(os.pathsep)
    env["PATH"] = os.pathsep.join(parts + [p for p in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin")
                                           if p not in parts])
    for k in [k for k in env if k.startswith("ACAVE_")]:   # nothing of the rig's goes to the engine
        env.pop(k)
    return env


# a progress bar of signing: the engine says each step on stderr as it finishes it;
# each known line moves the bar to where that step ends (measured order of the engine's own checks). A dry run stops
# after stage C; signing for real goes on to the metadata, the final checks and the record.
PROGRESS_STEPS = (
    ("[INFO] input ", 8, "Picture read"),
    ("input is not already watermarked", 22, "Checked: no watermark in it yet"),
    ("input has no ASO identifier", 25, "Checked: no serial in it yet"),
    ("sky position and observation date", 28, "Sky position and date found"),
    ("no output file already exists", 30, "Checked: nothing would be overwritten"),
    ("image not already catalogued", 32, "Checked: not signed before"),
    ("stage A: star marks", 45, "Signature and marks drawn"),
    ("stage C: watermark verifies on written file", 62, "Watermark written and verified"),
    ("16-bit RGB, same size", 64, "16-bit, same size"),
    ("ICC profile carried over", 66, "Colour profile kept"),
    ("[DRY-RUN]", 100, "Dry run finished"),
    ("catalog serial", 70, "Serial given"),
    ("metadata written and read back", 78, "Metadata written and read back"),
    ("ExifTool did not change pixels", 82, "Pixels unchanged by the metadata"),
    ("watermark verifies on final file", 90, "Watermark verified on the final file"),
    ("ICC profile on final file", 92, "Colour profile on the final file"),
    ("SHA-256 taken after final metadata", 95, "Fingerprint recorded"),
    ("Ed25519 signature verifies", 97, "Digital signature verified"),
    ("input file unchanged", 98, "Your original is untouched"),
    ("[DONE]", 100, "Signed"),
    ("[ERROR]", 100, "Stopped: see the message"),
)


def progress_of(line: str) -> tuple[int, str] | None:
    """(percent, step in plain words) for an engine line, or None when it is not a step."""
    for key, pct, words in PROGRESS_STEPS:
        if key in line:
            if "[FAIL]" in line:
                return pct, "Failed: " + words.lower()
            return pct, words
    return None


def _run_streaming(cmd: list[str], timeout: float, on_line) -> tuple[int, str, str]:
    """subprocess.run, but every stderr line goes to ``on_line`` as it comes (the progress bar)."""
    import threading
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=engine_env(), bufsize=1)
    err: list[str] = []

    def read_err() -> None:
        for line in p.stderr:
            err.append(line)
            try:
                on_line(line.rstrip("\n"))
            except Exception:  # noqa: BLE001 - the bar never stops a signing
                pass
    t = threading.Thread(target=read_err, daemon=True)
    t.start()
    killed = []
    timer = threading.Timer(timeout, lambda: (killed.append(1), p.kill()))
    timer.start()
    try:
        out = p.stdout.read()
        p.wait()
    finally:
        timer.cancel()
    t.join(5)
    if killed:
        return TIMED_OUT, "", f"stopped after {timeout / 60:.0f} minutes"
    return p.returncode, out or "", "".join(err)


def run_engine(cmd: list[str], runner=subprocess.run, timeout: float = TIMEOUT_S,
               on_line=None) -> tuple[int, str, str]:
    """(exit code, stdout, stderr). stdin is left to the terminal: a signing key with a passphrase asks for it there."""
    if on_line is not None and runner is subprocess.run:
        try:
            return _run_streaming(cmd, timeout, on_line)
        except OSError as e:
            return NOT_STARTED, "", str(e)
    try:
        r = runner(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout, env=engine_env())
    except subprocess.TimeoutExpired:
        return TIMED_OUT, "", f"stopped after {timeout / 60:.0f} minutes"
    except OSError as e:
        return NOT_STARTED, "", str(e)
    return r.returncode, r.stdout or "", r.stderr or ""


# ---------------------------------------------------------------- what the result means

def missing_fields(error: str) -> list[str]:
    m = re.search(r"missing ([A-Za-z/\-, ]+?) \(", error or "")
    return [x.strip() for x in m.group(1).split(",") if x.strip()] if m else []


def explain(code: int, res: dict, dry_run: bool, stderr: str = "") -> str:
    err = (res.get("error") or "").strip() or _last_error(stderr)
    failed = [c["check"] + (f" ({c['detail']})" if c.get("detail") else "") for c in res.get("checks") or []
              if not c.get("passed")]
    if code == OK:
        if dry_run:
            reuse = " (already reserved for this picture by an earlier run that did not finish)" if res.get("serial_reused") else ""
            return (f"Dry run passed: every check is good. Signing would give it {res.get('full_serial')}{reuse}. "
                    "Nothing has been written yet: signing for real is the next step, after you confirm.")
        return f"Signed: {res.get('full_serial')}. The release files are listed below."
    nothing = "Nothing was released." if not dry_run else "Nothing was written."
    if code == NO_METADATA:
        miss = missing_fields(err)
        what = " and ".join({"RA/Dec": "the sky position (RA and Dec)", "DATE-OBS": "the observation date (DATE-OBS)"}.get(m, m)
                            for m in miss) or "the sky position or the observation date"
        where = ("The XISF master does not say it" if "XISF " in err and "no matching XISF" not in err
                 else "No XISF master was found for this picture")
        return (f"Missing {what}. {where}. Choose the right XISF master, or type {what} by hand below. "
                f"The engine never writes made-up values. {nothing}")
    if code == ALREADY:
        never = "" if "overwritten" in err else " Nothing is ever overwritten."
        return (f"Already signed, or its release files are already there: {err}.{never} "
                "If this is a new picture, export it again from the master; if the files are old, move them away first.")
    if code == VERIFY_FAILED:
        extra = (" The serial stays reserved for these pixels, so signing again reuses it."
                 if res.get("serial") and not dry_run else "")
        return (f"A verification check failed: {'; '.join(failed) or err}. {nothing}{extra} "
                "Any part-made files were moved to the private/failed-… folder, not deleted.")
    if code == EXIF_FAILED:
        return (f"ExifTool could not write or read back the metadata: {err}. {nothing} "
                "Check that exiftool is installed (brew install exiftool) and the output folder can be written.")
    if code == CATALOG_FAILED:
        return (f"The catalog could not be read or updated: {err}. {nothing} No serial was given out. "
                "Check the catalog file in the settings; the engine never resets a damaged catalog.")
    if code == USAGE:
        return f"The engine did not accept the request: {err or 'see its message below'}. {nothing}"
    if code == NOT_STARTED:
        return f"The signing engine could not be started: {err}. Check its path in the settings. {nothing}"
    if code == TIMED_OUT:
        return f"The signing engine took too long and was stopped ({err}). {nothing if dry_run else 'Check the output folder before trying again.'}"
    if code < 0:
        return f"The signing engine was stopped (signal {-code}). {nothing if dry_run else 'Check the output folder before trying again.'}"
    return f"The signing engine failed (code {code}): {err or 'no message'}. {nothing}"


def _last_error(stderr: str) -> str:
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    errs = [ln for ln in lines if ln.startswith("[ERROR]") or "error:" in ln]
    pick = errs[-1] if errs else (lines[-1] if lines else "")
    return pick.removeprefix("[ERROR]").strip()


def parse_result(code: int, stdout: str, stderr: str, dry_run: bool) -> Outcome:
    res: dict = {}
    try:
        res = json.loads(stdout) if stdout.strip() else {}
        if not isinstance(res, dict):
            res = {}
    except ValueError:
        res = {}
    if code == OK and not res.get("ok"):
        code = ERR if not res else int(res.get("code") or ERR)    # exit 0 without a good result: never taken as signed
        if not res:
            res = {"error": "the engine gave no result"}
    if code == OK and not dry_run and not res.get("full_serial"):
        code, res = ERR, {**res, "ok": False, "error": "the engine gave no serial"}
    err = (res.get("error") or "").strip() or ("" if code == OK else _last_error(stderr))
    return Outcome(ok=code == OK, code=code, dry_run=dry_run, message=explain(code, {**res, "error": err}, dry_run, stderr),
                   serial=res.get("serial") or "", full_serial=res.get("full_serial") or "",
                   serial_reused=bool(res.get("serial_reused")), checks=list(res.get("checks") or []),
                   outputs=dict(res.get("outputs") or {}), error=err,
                   missing=missing_fields(err) if code == NO_METADATA else [],
                   log=[ln for ln in stderr.splitlines() if ln.strip()][-40:], when=eastern_now())


# ---------------------------------------------------------------- dry run, then sign

def _file_state(p: str) -> str:
    if not p:
        return ""
    try:
        st = Path(p).expanduser().stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "missing"


def _content(p: str) -> str:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return "missing"


def fingerprint(s: SignSettings, req: SignRequest) -> str:
    """The same inputs: the same command, the same files (size and time) and the same catalog contents."""
    cmd = sign_command(s, req, dry_run=False)
    registry = str(Path(s.catalog).expanduser().resolve().with_suffix("")) + ".registry.json"   # the engine's own name
    parts = cmd + [_file_state(req.image), _file_state(req.xisf), _content(s.catalog), _content(registry)]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


class Signer:
    """The step for one computer: ``preview`` (the dry run) and ``sign`` (only after a passed preview of the same)."""

    def __init__(self, settings: SignSettings, runner=subprocess.run) -> None:
        self.progress = {}
        self.s, self.runner = settings, runner
        self._previews: dict[str, tuple[float, str, str]] = {}      # id -> (time, fingerprint, full serial)

    def _refuse(self, msg: str, dry_run: bool, code: int = USAGE) -> Outcome:
        return Outcome(ok=False, code=code, dry_run=dry_run, message=msg, when=eastern_now())

    def _ready(self, req: SignRequest, dry_run: bool) -> Outcome | None:
        probs = self.s.problems()
        if probs:
            return self._refuse(" ".join(probs), dry_run, NOT_STARTED)
        probs = request_problems(req)
        if probs:
            return self._refuse(" ".join(probs), dry_run)
        return None

    # ---- the progress bar: what the engine has said so far in this run
    progress: dict = {}

    def _start(self, dry_run: bool, title: str) -> None:
        self.progress = {"running": True, "dry_run": dry_run, "title": title, "pct": 2, "step": "Starting the engine",
                         "started": time.time(), "elapsed_s": 0}

    def _line(self, line: str) -> None:
        hit = progress_of(line)
        if hit and (hit[0] >= self.progress.get("pct", 0) or "Failed" in hit[1]):
            self.progress.update(pct=hit[0], step=hit[1])

    def _end(self, out: "Outcome") -> None:
        self.progress.update(running=False, pct=100, ok=bool(out.ok),
                             step=("Finished" if out.ok else "Stopped: see the message"))

    def progress_now(self) -> dict:
        p = dict(self.progress)
        if p.get("started"):
            p["elapsed_s"] = round(time.time() - p["started"])
        return p

    def preview(self, req: SignRequest) -> Outcome:
        bad = self._ready(req, True)
        if bad:
            return bad
        fp = fingerprint(self.s, req)
        self._start(True, req.title)
        try:
            out = parse_result(*run_engine(sign_command(self.s, req, dry_run=True), self.runner, on_line=self._line),
                               dry_run=True)
        except Exception:
            self.progress.update(running=False, step="Stopped")
            raise
        self._end(out)
        if out.ok:
            if not out.full_serial:
                return self._refuse("The dry run did not say which serial it would give, so signing is not offered.", True, ERR)
            out.preview_id = hashlib.sha256(f"{fp}{time.time()}{os.getpid()}".encode()).hexdigest()[:20]
            self._previews = {k: v for k, v in self._previews.items() if time.time() - v[0] < PREVIEW_TTL_S}
            self._previews[out.preview_id] = (time.time(), fp, out.full_serial)
        return out

    def sign(self, req: SignRequest, preview_id: str) -> Outcome:
        bad = self._ready(req, False)
        if bad:
            return bad
        seen = self._previews.get(preview_id or "")
        if not seen or time.time() - seen[0] > PREVIEW_TTL_S:
            return self._refuse("Run the dry run first (or again: the last one is more than an hour old). "
                                "Signing only follows a dry run you have seen.", False)
        if seen[1] != fingerprint(self.s, req):
            return self._refuse("Something changed since the dry run (the files, the title, the position, the settings "
                                "or the catalog). Run the dry run again and check the serial before signing.", False)
        self._previews.pop(preview_id, None)       # one dry run, one signing
        self._start(False, req.title)
        try:
            out = parse_result(*run_engine(sign_command(self.s, req, dry_run=False), self.runner, on_line=self._line),
                               dry_run=False)
        except Exception:
            self.progress.update(running=False, step="Stopped")
            raise
        self._end(out)
        if out.ok and out.full_serial != seen[2]:
            out.message += (f" Note: the dry run said {seen[2]}, the catalog gave {out.full_serial} "
                            "(another picture was signed in between).")
        return out

    def check(self, signed_tif: str) -> Outcome:
        """Re-check a finished release against its provenance record (and its signature, with the public key)."""
        probs = [p for p in self.s.problems() if "catalog" not in p.lower()]
        if probs:
            return self._refuse(" ".join(probs), False, NOT_STARTED)
        if not signed_tif or not Path(signed_tif).expanduser().is_file():
            return self._refuse(f"The signed TIFF {signed_tif or '(none chosen)'} does not exist.", False)
        code, _, err = run_engine(check_command(self.s, signed_tif), self.runner)
        checks = []
        for ln in err.splitlines():
            m = re.match(r"\[(PASS|FAIL)\] (.*?)(?:: (.*))?$", ln.strip())
            if m:
                checks.append({"check": m.group(2), "passed": m.group(1) == "PASS", "detail": m.group(3) or ""})
        failed = [c["check"] for c in checks if not c["passed"]]
        if code == OK:
            msg = "The release checks out: " + ", ".join(c["check"] for c in checks) + "."
        elif code == VERIFY_FAILED:
            msg = "The release FAILED: " + "; ".join(failed) + ". It may have been edited or re-saved since it was signed."
        elif code in (NOT_STARTED, TIMED_OUT):
            msg = explain(code, {"error": err.strip()}, True)
        else:
            e = _last_error(err)
            msg = (f"It could not be checked: {e}." + (" Its provenance record (…_provenance.json) should sit next to it."
                                                        if "provenance" in e.lower() or "No such file" in e else ""))
        return Outcome(ok=code == OK, code=code, dry_run=False, message=msg, checks=checks,
                       log=[ln for ln in err.splitlines() if ln.strip()][-40:], when=eastern_now())


def check_line(c: dict) -> str:
    return f"  [{'PASS' if c.get('passed') else 'FAIL'}] {c.get('check')}" + (f": {c['detail']}" if c.get("detail") else "")
