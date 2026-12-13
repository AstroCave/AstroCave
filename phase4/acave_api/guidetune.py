"""Guide tuning: measure the guiding, suggest PHD2 settings, ask an AI, and tune live per rig.

Three layers, each usable alone:

* ``analyse``: numbers from the guide history (the graph's data). RMS per axis without settling;
  oscillation (lag-1 autocorrelation of the error: strongly negative = overcorrecting, strongly positive
  = lagging); how often each axis is corrected; whether Dec is pushed one way (polar alignment drift);
  pulse-limit hits; star SNR; the strongest RA period (periodic error) by a periodogram. Then plain rules
  turn those into suggested PHD2 changes. Offline, on the Pi.
* ``AiAdvisor``: sends those numbers (no location, names or files) to an AI command-line tool the user
  has signed into with their own account: Claude Code, OpenAI's Codex CLI or Google's Gemini CLI. The
  tool runs in an empty folder with a time limit; its answer is only text (an explanation, or one
  proposed change that AstroCave checks against PHD2's limits before using).
* ``AutoTuner``: while guiding, tries one change at a time (from the AI, or the rules), measures it
  over a window of guide frames, keeps it when the RMS drops clearly, otherwise puts the old value back;
  it stops at "excellent" guiding (total RMS at most half the imaging scale), when nothing helps
  any more, or after ``max_trials``. Every trial is logged and the best settings are kept per rig
  (the mount with its main camera = the telescope train) and put back when that rig is connected again.

Seeing changes from minute to minute, so a single comparison can mislead: a change is kept only when it
improves the RMS by ``min_gain`` (default 8 %), and each measurement skips the frames right after the
change.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from acave_devices.errors import DeviceError

log = logging.getLogger(__name__)
MIN_STEPS = 30  # fewer guide frames than this: too few to judge
DISRUPTIONS = ("camera problem", "star lost")  # graph marks that spoil a measurement window


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------ analysis
def _ac1(x: np.ndarray) -> float:
    if len(x) < 5 or float(np.std(x)) == 0.0:
        return 0.0
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def _period(t: np.ndarray, y: np.ndarray) -> dict | None:
    """Strongest period (s) in the RA error between 40 s and 1/2.5 of the span, with its share of the variance."""
    span = float(t[-1] - t[0])
    if len(t) < 60 or span < 240:
        return None
    dt = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1], dt)
    v = np.interp(grid, t, y) - float(np.mean(y))
    pad = 8 * len(v)  # zero-padded: a finer frequency grid than the span alone gives
    spec = np.abs(np.fft.rfft(v * np.hanning(len(v)), pad)) ** 2
    f = np.fft.rfftfreq(pad, dt)
    ok = (f > 0) & (f >= 2.5 / span) & (f <= 1.0 / 40.0)  # at least 2.5 cycles seen
    if not ok.any():
        return None
    i = int(np.argmax(np.where(ok, spec, 0)))
    period = 1.0 / f[i]
    # least-squares sine at that period: its amplitude and the share of the RA variance it explains
    w = 2 * math.pi / period
    a = np.column_stack([np.sin(w * grid), np.cos(w * grid)])
    coef, *_ = np.linalg.lstsq(a, v, rcond=None)
    share = 1.0 - float(np.var(v - a @ coef)) / max(float(np.var(v)), 1e-12)
    return {"period_s": round(period, 1), "amplitude": float(math.hypot(*coef)), "share": round(share, 2)}


def analyse(steps: list[list], scale: float | None, params: dict | None = None, main_scale: float | None = None,
            exposures_ms: list[int] | None = None, exposure_ms: int | None = None) -> dict:
    """Numbers and suggestions from guide steps ([t, ra px, dec px, ra ms, dec ms, snr, settling, limited])."""
    rows = [s for s in steps if not s[6]]
    if len(rows) < MIN_STEPS:
        return {"enough": False, "steps": len(rows), "need": MIN_STEPS, "suggestions": []}
    a = np.array([s[:8] for s in rows], dtype=float)
    t, ra, dec, rp, dp, snr, lim = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 7]
    k, unit = (scale, "arcsec") if scale else (1.0, "px")
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))  # noqa: E731
    m: dict = {"enough": True, "steps": len(rows), "unit": unit, "guide_scale": scale,
               "minutes": round(float(t[-1] - t[0]) / 60, 1), "cadence_s": round(float(np.median(np.diff(t))), 2),
               "ra_rms": round(rms(ra) * k, 3), "dec_rms": round(rms(dec) * k, 3),
               "ra_peak": round(float(np.max(np.abs(ra))) * k, 2), "dec_peak": round(float(np.max(np.abs(dec))) * k, 2),
               "ra_ac1": round(_ac1(ra), 2), "dec_ac1": round(_ac1(dec), 2),
               "ra_corrected": round(float(np.mean(rp != 0)), 2), "dec_corrected": round(float(np.mean(dp != 0)), 2),
               "limited": round(float(np.mean(lim)), 3), "snr_median": round(float(np.median(snr)), 1),
               "snr_low": round(float(np.percentile(snr, 5)), 1)}
    m["total_rms"] = round(math.hypot(m["ra_rms"], m["dec_rms"]), 3)
    npulse = int(np.sum(dp != 0))
    north = int(np.sum(dp > 0))
    m["dec_pulses"] = npulse
    m["dec_north_share"] = round(north / npulse, 2) if npulse else None
    m["dec_drift"] = round(float(np.mean(dec)) / max(rms(dec), 1e-9), 2)  # mean error / rms: + north, - south
    pe = _period(t, ra)
    if pe:
        pe["amplitude"] = round(pe["amplitude"] * k, 2)
        m["ra_period"] = pe
    if main_scale and scale:
        m["main_scale"] = round(main_scale, 2)
        m["ratio"] = round(m["total_rms"] / main_scale, 2)  # guide RMS in imaging pixels
    m["rating"] = rating(m)
    m["suggestions"] = suggest(m, params or {}, exposures_ms or [], exposure_ms)
    return m


def rating(m: dict) -> str:
    """excellent / good / fair / poor: against the imaging scale when known, else in arcsec."""
    if "ratio" in m:
        v, cuts = m["ratio"], (0.5, 0.8, 1.2)
    elif m["unit"] == "arcsec":
        v, cuts = m["total_rms"], (0.6, 1.0, 1.6)
    else:
        v, cuts = m["total_rms"], (0.25, 0.4, 0.7)
    return "excellent" if v <= cuts[0] else "good" if v <= cuts[1] else "fair" if v <= cuts[2] else "poor"


def _round(v: float) -> float:
    return round(v, 2)


def suggest(m: dict, params: dict, exposures_ms: list[int], exposure_ms: int | None) -> list[dict]:
    """Rules of thumb (PHD2's own guide and Guiding Assistant advice) turned into concrete changes."""
    out: list[dict] = []

    def change(axis: str, name: str, value: float, title: str, why: str) -> None:
        cur = (params.get(axis) or {}).get(name)
        if cur is None or abs(float(cur) - value) < 1e-6:
            return
        out.append({"id": f"{axis}.{name}", "axis": axis, "param": name, "value": _round(value), "current": cur,
                    "title": title, "why": why})

    for axis, ac, corr, rms_ in (("ra", m["ra_ac1"], m["ra_corrected"], m["ra_rms"]),
                                 ("dec", m["dec_ac1"], m["dec_corrected"], m["dec_rms"])):
        p = params.get(axis) or {}
        agg = p.get("aggression")
        mm = p.get("minMove")
        hy = p.get("hysteresis")
        if hy is not None and float(hy) > 0.2 and ac > 0.5:  # blending in old corrections makes it slow
            change(axis, "hysteresis", 0.1, f"Lower {axis.upper()} hysteresis",
                   f"{axis.upper()} errors persist from frame to frame (autocorrelation {ac}) and hysteresis is "
                   f"{float(hy) * 100:.0f} %: each correction leans on the previous one, so it reacts late "
                   "(PHD2's default is 10 %).")
        elif agg is not None and ac < -0.3 and corr > 0.4:
            change(axis, "aggression", max(0.3, float(agg) * 0.8), f"Lower {axis.upper()} aggression",
                   f"{axis.upper()} swings back and forth frame to frame (autocorrelation {ac}): it overcorrects.")
        elif agg is not None and ac > 0.55 and corr > 0.3 and float(agg) < 1.0:
            change(axis, "aggression", min(1.0, float(agg) * 1.15), f"Raise {axis.upper()} aggression",
                   f"{axis.upper()} errors persist from frame to frame (autocorrelation {ac}): corrections lag behind.")
        if mm is not None and abs(ac) < 0.15 and corr > 0.7:
            change(axis, "minMove", min(5.0, float(mm) * 1.3 + 0.02), f"Raise {axis.upper()} minimum move",
                   f"{axis.upper()} is corrected on {int(corr * 100)} % of frames although the error is random "
                   "from frame to frame: it is chasing the seeing.")
        elif mm is not None and corr < 0.1 and ac > 0.6 and float(mm) > 0.05:
            change(axis, "minMove", max(0.0, float(mm) * 0.75), f"Lower {axis.upper()} minimum move",
                   f"{axis.upper()} is hardly ever corrected while its error drifts: the minimum move is too large.")
        del rms_
    ns, mode = m.get("dec_north_share"), params.get("dec_mode")
    if ns is not None and m["dec_pulses"] >= 20 and mode == "Auto" and (ns >= 0.85 or ns <= 0.15):
        way = "North" if ns >= 0.85 else "South"
        out.append({"id": "dec.mode", "axis": "dec", "param": "dec_mode", "value": way, "current": mode,
                    "title": f"Guide Dec {way} only",
                    "why": f"{int(max(ns, 1 - ns) * 100)} % of Dec corrections go {way}: the star drifts one way "
                           "(polar alignment). Guiding only that way avoids Dec backlash."})
    if m["limited"] > 0.02:
        out.append({"id": "info.limit", "title": "Corrections hit the pulse limit",
                    "why": f"{m['limited'] * 100:.0f} % of frames were limited: check balance, cable drag and the "
                           "calibration, or raise PHD2's maximum duration."})
    if m["snr_median"] < 10 and exposure_ms and exposures_ms:
        longer = [e for e in exposures_ms if e > exposure_ms]
        if longer:
            out.append({"id": "exposure", "param": "exposure_ms", "value": longer[0], "current": exposure_ms,
                        "title": "Longer guide exposure",
                        "why": f"The guide star's SNR is low (median {m['snr_median']}): it can be lost and its "
                               "position is noisy."})
    pe = m.get("ra_period")
    if pe and pe["share"] > 0.4 and (params.get("ra") or {}).get("algorithmName") != "Predictive PEC":
        out.append({"id": "info.pec", "title": "Try Predictive PEC for RA",
                    "why": f"{int(pe['share'] * 100)} % of the RA error repeats every {pe['period_s']:.0f} s "
                           f"(±{pe['amplitude']} {m['unit']}): a periodic gear error that PHD2's Predictive PEC "
                           "algorithm can learn (choose it in PHD2's RA algorithm setting)."})
    return out


def against_live(m: dict, live: dict | None) -> dict:
    """Compare the suggestions with PHD2's settings now (the analysis may be of an earlier session) and add
    a plain verdict: apply these changes, keep the settings, or nothing a setting can fix."""
    for sg in m.get("suggestions", []):
        if not sg.get("param") or sg["param"] == "exposure_ms" or not live:
            continue
        now = live.get("dec_mode") if sg["param"] == "dec_mode" else (live.get(sg.get("axis")) or {}).get(sg["param"])
        sg["live"] = now
        try:
            sg["already"] = now is not None and (now == sg["value"] if sg["param"] == "dec_mode"
                                                 else abs(float(now) - float(sg["value"])) < 1e-6)
        except (TypeError, ValueError):
            sg["already"] = False
    todo = [sg for sg in m.get("suggestions", []) if sg.get("param") and not sg.get("already")]
    if not m.get("enough"):
        m["verdict"] = {"action": "wait", "text": "Not enough guide frames to judge yet."}
    elif todo:
        n = len(todo)
        m["verdict"] = {"action": "apply", "text": f"Recommended: apply {'this change' if n == 1 else f'these {n} changes'}",
                        "ids": [sg["id"] for sg in todo]}
    elif m.get("rating") in ("excellent", "good"):
        m["verdict"] = {"action": "keep", "text": f"Keep these settings: guiding is {m['rating']}."}
    else:
        m["verdict"] = {"action": "check", "text": "No PHD2 setting change is likely to help: see the notes "
                        "(seeing, balance, polar alignment, cabling)."}
    return m


# --------------------------------------------------------------------- AI
PROVIDERS = {
    "claude": {"label": "Claude (Claude Code)", "bin": "claude", "args": ["-p", "{prompt}", "--output-format", "text"],
               "signin": "sudo -u acave -H ~acave/.local/bin/claude   (then type /login)"},
    "chatgpt": {"label": "ChatGPT (OpenAI Codex CLI)", "bin": "codex",
                "args": ["exec", "--skip-git-repo-check", "--sandbox", "read-only", "{prompt}"],
                "signin": "sudo -u acave -H codex login --device-auth"},
    "gemini": {"label": "Gemini (Google Gemini CLI)", "bin": "gemini", "args": ["-p", "{prompt}"],
               "signin": "sudo -u acave -H gemini   (choose Login with Google)"},
}
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class AiAdvisor:
    def __init__(self, state_dir: Path, run: Callable | None = None, timeout_s: float = 240.0) -> None:
        self.file = Path(state_dir) / "ai.json"
        self.run = run or subprocess.run
        self.timeout_s = timeout_s
        self.on_ask: Callable[[str], None] | None = None
        self.settings = {"provider": "claude", "fallback": True}
        self.last: dict = {}
        self.busy = False
        self.asking = ""  # provider being asked right now (for the page's "asking ... 0:45")
        try:
            self.settings.update(json.loads(self.file.read_text()))
        except (OSError, ValueError):
            pass

    def set(self, provider: str | None = None, fallback: bool | None = None) -> dict:
        if provider is not None:
            if provider not in (*PROVIDERS, "off"):
                raise DeviceError(f"AI provider must be one of {', '.join(PROVIDERS)} or off")
            self.settings["provider"] = provider
        if fallback is not None:
            self.settings["fallback"] = bool(fallback)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(self.settings) + "\n")
        return self.status()

    @staticmethod
    def find(name: str) -> str | None:
        extra = [str(Path.home() / ".local/bin"), str(Path.home() / ".npm-global/bin"), "/usr/local/bin", "/usr/bin"]
        return shutil.which(PROVIDERS[name]["bin"], path=os.pathsep.join([os.environ.get("PATH", ""), *extra]))

    def status(self) -> dict:
        return {"settings": self.settings, "busy": self.busy, "last": self.last,
                "providers": {k: {"label": v["label"], "installed": bool(self.find(k)), "signin": v["signin"]}
                              for k, v in PROVIDERS.items()}}

    def order(self) -> list[str]:
        p = self.settings.get("provider", "off")
        if p == "off":
            return []
        rest = [k for k in PROVIDERS if k != p] if self.settings.get("fallback", True) else []
        return [k for k in [p, *rest] if self.find(k)]

    def ask(self, prompt: str) -> tuple[str, str]:
        """(provider, answer text); raises DeviceError when no provider answers."""
        tried = []
        for name in self.order():
            exe = self.find(name)
            args = [exe] + [a.replace("{prompt}", prompt) for a in PROVIDERS[name]["args"]]
            self.busy, self.asking = True, name
            if self.on_ask:
                self.on_ask(name)
            try:
                with tempfile.TemporaryDirectory(prefix="acave-ai-") as d:  # empty: nothing for the tool to read
                    r = self.run(args, cwd=d, capture_output=True, text=True, timeout=self.timeout_s,
                                 stdin=subprocess.DEVNULL, env=_account_env())
                text = ANSI.sub("", r.stdout or "").strip()
                if r.returncode == 0 and text:
                    self.last = {"provider": name, "utc": _utc(), "ok": True}
                    return name, text
                err = ANSI.sub("", (r.stderr or r.stdout or "").strip())[-300:] or f"exit {r.returncode}"
                tried.append(f"{name}: {err}")
            except subprocess.TimeoutExpired:
                tried.append(f"{name}: no answer in {self.timeout_s:.0f} s")
            except OSError as exc:
                tried.append(f"{name}: {exc}")
            finally:
                self.busy, self.asking = False, ""
        why = "; ".join(tried) if tried else ("AI is off" if self.settings.get("provider") == "off"
                                              else "no AI tool is installed (see Settings → AI)")
        self.last = {"provider": "", "utc": _utc(), "ok": False, "error": why}
        raise DeviceError(f"no AI answer: {why}")


# API keys (and a parent Claude Code session) would take precedence over the account sign-in: never pass them
NO_PASS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY",
           "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")


def _account_env() -> dict:
    return {k: v for k, v in os.environ.items() if k not in NO_PASS and not k.startswith("CLAUDE_CODE_")}


PROMPT_HEAD = """You are an expert in telescope autoguiding with PHD2. Below are measurements of the current guiding
(guide steps without settling) and PHD2's current settings. Errors are in {unit}. "ac1" is the lag-1
autocorrelation of the error (strongly negative: overcorrecting; strongly positive: lagging). "corrected" is
the share of frames with a correction. "ratio" is total RMS divided by the imaging scale (below 0.5 is
excellent). Rig: {rig}.
MEASUREMENTS: {metrics}
PHD2 SETTINGS: {params}
RULE-BASED SUGGESTIONS: {suggestions}
"""


def explain_prompt(m: dict, params: dict, rig: str) -> str:
    return PROMPT_HEAD.format(unit=m.get("unit"), rig=rig, metrics=json.dumps({k: v for k, v in m.items() if k != "suggestions"}),
                              params=json.dumps(params), suggestions=json.dumps(m.get("suggestions", []))) + (
        "\nIn plain language for an amateur astronomer, in at most 180 words: how good is this guiding, what is "
        "the main limitation, and which of the suggested changes (or another PHD2 setting) to try first and why. "
        "Do not invent measurements. No markdown headings.")


def propose_prompt(m: dict, params: dict, rig: str, trials: list[dict]) -> str:
    return PROMPT_HEAD.format(unit=m.get("unit"), rig=rig, metrics=json.dumps({k: v for k, v in m.items() if k != "suggestions"}),
                              params=json.dumps(params), suggestions=json.dumps(m.get("suggestions", []))) + (
        f"\nTRIALS SO FAR (change, RMS before/after, kept): {json.dumps(trials)}\n"
        "We are tuning live, one change at a time. Propose the single next change most likely to lower the total "
        "RMS, not repeating a change that was already rejected. Allowed: axis ra or dec; param minMove (0-5 px), "
        "aggression (0-2, fraction), hysteresis (0-0.99, ra Hysteresis only), aggressiveness (0-200, Lowpass2), "
        "or param dec_mode with value Auto, North, South or Off. Only change settings PHD2 SETTINGS shows. "
        'Answer with JSON only, one line: {"axis": "ra", "param": "aggression", "value": 0.6, "why": "..."} '
        'or {"done": true, "why": "..."} when no change is likely to help.')


def parse_proposal(text: str) -> dict | None:
    for mt in re.finditer(r"\{[^{}]*\}", text):
        try:
            d = json.loads(mt.group(0))
        except ValueError:
            continue
        if isinstance(d, dict) and (d.get("done") or {"axis", "param", "value"} <= d.keys() or d.get("param") == "dec_mode"):
            return d
    return None


# ----------------------------------------------------------------- auto-tune
class AutoTuner:
    def __init__(self, guide, ai: AiAdvisor, state_dir: Path, rig: Callable[[], dict],
                 main_scale: Callable[[], float | None]) -> None:
        self.guide, self.ai, self.rig, self.main_scale = guide, ai, rig, main_scale
        self.file = Path(state_dir) / "guide-tuning.json"
        self._save_lock = threading.Lock()   # the tuning thread and stop() may both save at once
        self.window_steps, self.skip_steps, self.max_trials, self.min_gain = 60, 6, 10, 0.08
        # "keep tuning": after the trials, keep checking the guiding all night and tune again when it worsens
        self.watch_steps, self.retune_worse, self.retune_trials, self.retune_gap_s = 120, 0.25, 4, 1200.0
        self.run: dict = {"state": "idle"}
        self.ai.on_ask = lambda name: self._activity("ai", provider=name, timeout_s=self.ai.timeout_s)
        self._pending: tuple[dict, object] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            self.saved = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self.saved = {"rigs": {}}

    # ------------------------------------------------------------- the store
    def _save(self) -> None:
        with self._save_lock:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            # a temporary name of its own: another tuner (an old one still stopping after a restart) may save too
            fd, tmp = tempfile.mkstemp(dir=self.file.parent, prefix=".guide-tuning.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(json.dumps(self.saved, indent=1) + "\n")
                os.replace(tmp, self.file)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise

    def _lookup(self, r: dict) -> dict:
        """This rig's entry. Rigs are keyed by mount and main camera; an entry saved before the mount was part
        of the key (main camera only) is taken over once by the mount it is now used with."""
        rigs = self.saved["rigs"]
        if r["key"] not in rigs and r.get("legacy") in rigs:
            rigs[r["key"]] = rigs.pop(r["legacy"])
        return rigs.get(r["key"], {})

    def _rig_entry(self) -> dict:
        r = self.rig()
        self._lookup(r)
        e = self.saved["rigs"].setdefault(r["key"], {"label": r["label"], "log": []})
        e["label"] = r["label"]
        return e

    def rig_status(self) -> dict:
        r = self.rig()
        e = self._lookup(r)
        return {"key": r["key"], "label": r["label"], "mount": r.get("mount"), "best": e.get("best"),
                "log": e.get("log", [])[-40:]}

    def apply_saved(self, why: str = "rig connected") -> dict | None:
        """Put this rig's best settings back into PHD2 (when that rig is connected again)."""
        e = self._lookup(self.rig())
        best = e.get("best")
        if not best or not self.guide or not self.guide.connected:
            return None
        self._apply_all(best["params"])
        log.info("guide tuning: %s: applied %s's tuned settings", why, e.get("label"))
        return best

    # ---------------------------------------------------------- live tuning
    def start(self, confirm: bool, use_ai: bool = True, keep: bool = False, resumed: bool = False) -> dict:
        """Tune now; with ``keep``, go on checking all night and tune again whenever the guiding worsens."""
        if not confirm:
            raise DeviceError("auto-tune changes PHD2's settings while guiding: confirm first")
        if self._thread and self._thread.is_alive():
            raise DeviceError("auto-tune is already running")
        if not resumed and (self.guide is None or self.guide.phase() != "guiding"):
            raise DeviceError("start guiding first: auto-tune measures each change on live guiding")
        self._stop.clear()
        if keep:  # remembered: it carries on after the service restarts
            self.saved["keep"] = {"on": True, "use_ai": use_ai, "utc": _utc()}
            self._save()
        self.run = {"state": "running", "step": "measuring the current settings", "use_ai": use_ai, "keep": keep,
                    "phase": "tuning", "started_utc": _utc(), "started": time.time(), "trials": [], "checks": [],
                    "rounds": 0, "rig": self.rig()["label"], "max_trials": self.max_trials,
                    "activity": {"kind": "measuring", "since": time.time()}}
        self._thread = threading.Thread(target=self._go, args=(use_ai, keep), name="guide-autotune", daemon=True)
        self._thread.start()
        return self.run

    def resume(self) -> dict | None:
        """After a restart: carry on with "keep tuning" if it was on (it waits for guiding)."""
        k = self.saved.get("keep") or {}
        if not k.get("on") or self.guide is None:
            return None
        log.info("auto-tune: keep tuning was on; carrying on")
        return self.start(True, bool(k.get("use_ai", True)), keep=True, resumed=True)

    def stop(self) -> None:
        self._stop.set()
        if (self.saved.get("keep") or {}).get("on"):
            self.saved["keep"] = {"on": False, "utc": _utc()}
            self._save()

    def _activity(self, kind: str, **kw) -> None:
        """What the run is doing now, for the page: measuring (frames, time left), ai (provider), applying."""
        if self.run.get("state") == "running":
            self.run["activity"] = {"kind": kind, "since": time.time(), **kw}

    def status(self) -> dict:
        return {"run": self.run, "rig": self.rig_status(), "last_run": self.saved.get("last_run"),
                "settings": {"window_steps": self.window_steps, "max_trials": self.max_trials, "min_gain": self.min_gain}}

    def _params(self) -> dict:
        return self.guide.guide_params()

    def _measure(self, label: str, window: int | None = None, wait: bool = False) -> dict:
        """Wait for ``window`` new guide frames (after ``skip_steps``) and analyse them.

        With ``wait`` (keep tuning), a stop of guiding (a slew, a flip, the end of a target) is waited out and
        dropouts never give up; ``self._resumed`` tells the caller guiding started again meanwhile."""
        window = window or self.window_steps
        since = self.guide.history_since(0.0)["now"]
        need, deadline = window + self.skip_steps, time.time() + 3600
        restarts = 0
        while True:
            if self._stop.is_set():
                raise _Stopped
            if self.guide.phase() not in ("guiding", "settling"):
                if not wait:
                    raise DeviceError(f"guiding stopped ({self.guide.phase()}) while measuring")
                self.run["step"] = "waiting for guiding to start again"
                self._activity("waiting")
                while self.guide.phase() not in ("guiding", "settling"):
                    if self._stop.wait(5.0):
                        raise _Stopped
                self._resumed = True
                since, restarts, deadline = self.guide.history_since(0.0)["now"], 0, time.time() + 3600
                continue
            h = self.guide.history_since(since)
            if any(m[1] in DISRUPTIONS for m in h.get("marks", [])):  # a dropout spoils the comparison: again
                restarts += 1
                if restarts > 3 and not wait:
                    raise DeviceError("the guide camera or the guide star kept dropping out: fix that first "
                                      "(USB cable or port, clouds), then tune")
                log.info("auto-tune: %s interrupted (%s); measuring again", label,
                         ", ".join(sorted({m[1] for m in h["marks"] if m[1] in DISRUPTIONS})))
                since = h["now"]
                continue
            steps = [s for s in h["steps"] if not s[6]]
            done = max(0, len(steps) - self.skip_steps)
            self.run["step"] = f"{label}: {done}/{window} guide frames"
            a = self.run.get("activity") or {}
            if a.get("kind") != "measuring" or a.get("label") != label:
                self._activity("measuring", label=label)
            cadence = (self.guide.exposure_ms or 2000) / 1000.0 + 0.5
            self.run.setdefault("activity", {}).update(done=done, need=window, restarts=restarts,
                                                       eta_s=round((need - len(steps)) * cadence))
            if len(steps) >= need:
                break
            if time.time() > deadline:
                if wait:
                    since, restarts, deadline = h["now"], 0, time.time() + 3600
                    continue
                raise DeviceError("too few guide frames in an hour")
            self._stop.wait(1.0)
        g = self.guide
        return analyse(steps[self.skip_steps:], g.pixel_scale, self._params(), self.main_scale(),
                       g.durations, g.exposure_ms)

    def _apply(self, ch: dict) -> object:
        """Apply one change; return the old value (to undo it)."""
        if ch["param"] == "dec_mode":
            return self.guide.set_dec_mode(str(ch["value"]))["was"]
        return self.guide.set_guide_param(ch["axis"], ch["param"], float(ch["value"]))["was"]

    def _apply_all(self, params: dict) -> None:
        cur = self._params()
        for axis in ("ra", "dec"):
            for name, v in (params.get(axis) or {}).items():
                if name in ("minMove", "aggression", "hysteresis", "aggressiveness", "fastSwitch") \
                        and name in (cur.get(axis) or {}) and cur[axis][name] != v:
                    self.guide.set_guide_param(axis, name, float(v))
        if params.get("dec_mode") and params["dec_mode"] != cur.get("dec_mode"):
            self.guide.set_dec_mode(params["dec_mode"])

    def _next(self, m: dict, params: dict, use_ai: bool, tried: set) -> tuple[dict | None, str]:
        if use_ai and self.ai.order():
            try:
                who, text = self.ai.ask(propose_prompt(m, params, self.rig()["label"], self.run["trials"]))
                d = parse_proposal(text)
                if d and d.get("done"):
                    return None, f"ai:{who} — {d.get('why', 'no further change likely to help')}"
                if d and self._valid(d, params) and _key(d) not in tried:
                    return d, f"ai:{who}"
                log.warning("auto-tune: unusable AI proposal (%s); using the rules", text[:200])
            except DeviceError as exc:
                log.warning("auto-tune: %s; using the rules", exc)
        for s in m.get("suggestions", []):
            if s.get("param") and s["param"] != "exposure_ms" and _key(s) not in tried:
                return s, "rules"
        return None, "rules — no further suggestion"

    @staticmethod
    def _valid(d: dict, params: dict) -> bool:
        from .guide import DEC_MODES, PARAM_LIMITS
        if d.get("param") == "dec_mode":
            return str(d.get("value", "")).capitalize() in DEC_MODES
        lim = PARAM_LIMITS.get(d.get("param", ""))
        try:
            return (d.get("axis") in ("ra", "dec") and lim is not None and d["param"] in (params.get(d["axis"]) or {})
                    and lim[0] <= float(d["value"]) <= lim[1])
        except (TypeError, ValueError):
            return False

    def _round(self, base: dict, use_ai: bool, max_trials: int, wait: bool) -> tuple[float, dict, dict]:
        """Trials from ``base`` (a measurement): one change at a time, kept when clearly better."""
        run, entry = self.run, self._rig_entry()
        best_score, best_params = base["total_rms"], self._params()
        tried: set = set()
        no_gain = 0
        for n in range(1, max_trials + 1):
            if base["rating"] == "excellent":
                run["finish"] = "excellent guiding: nothing to change"
                note = {"utc": _utc(), "change": "none", "by": "rules", "before": base["total_rms"],
                        "after": base["total_rms"], "unit": base.get("unit"), "kept": True,
                        "why": f"excellent guiding ({base['total_rms']:.2f} {base.get('unit')}"
                               + (f", {base['ratio']:.2f} imaging px" if "ratio" in base else "") + "): nothing to change"}
                entry["log"] = (entry["log"] + [{**note, "rig": run["rig"]}])[-200:]
                log.info("auto-tune %s: %s", run["rig"], note["why"])
                break
            params = self._params()
            ch, source = self._next(base, params, use_ai, tried)
            if ch is None:
                run["finish"] = source
                break
            if self._stop.is_set():  # asked to stop while the AI was thinking: change nothing
                raise _Stopped
            tried.add(_key(ch))
            desc = _describe(ch)
            n_all = len(run["trials"]) + 1
            run["step"] = f"trial {n_all}: {desc}"
            self._activity("applying", change=desc, by=source)
            old = self._apply(ch)
            self._pending = (ch, old)
            after = self._measure(f"trial {n_all} ({desc})", wait=wait)
            kept = after.get("enough") and after["total_rms"] < best_score * (1 - self.min_gain)
            trial = {"utc": _utc(), "change": desc, "by": source, "before": round(best_score, 3),
                     "after": after.get("total_rms"), "unit": after.get("unit"), "kept": bool(kept),
                     "why": ch.get("why", "")}
            run["trials"].append(trial)
            entry["log"].append({**trial, "rig": run["rig"]})
            entry["log"] = entry["log"][-200:]
            self._save()
            self._pending = None
            if kept:
                best_score, best_params, base, no_gain = after["total_rms"], self._params(), after, 0
                run["best"] = _brief(after)
            else:
                self._apply({**ch, "value": old})  # put the old value back
                no_gain += 1
                if no_gain >= 3:
                    run["finish"] = "three changes in a row did not help"
                    break
        else:
            run["finish"] = f"{max_trials} trials done"
        entry["best"] = {"params": best_params, "total_rms": round(best_score, 3), "unit": base.get("unit"),
                         "rating": rating({**base, "total_rms": best_score}), "utc": _utc()}
        self._save()  # saved before "done" is announced: whoever reads it next finds the best settings
        run["rounds"] = run.get("rounds", 0) + 1
        return best_score, best_params, base

    def _go(self, use_ai: bool, keep: bool = False) -> None:
        run = self.run
        self._pending = None
        self._resumed = False
        try:
            base = self._measure("baseline", wait=keep)
            if not base.get("enough"):
                raise DeviceError("too few guide frames to measure")
            run.update({"baseline": _brief(base), "best": _brief(base)})
            best_score, _, base = self._round(base, use_ai, self.max_trials, keep)
            if keep:
                self._watch(best_score, use_ai)
            run["step"] = f"finished: {run.get('finish', '')}; best total RMS {best_score:.2f} {base.get('unit')}"
            run["state"] = "done"
            log.info("auto-tune %s: %s", run["rig"], run["step"])
        except _Stopped:
            run["state"], run["step"] = "stopped", "stopped: the best settings found so far are in use"
            self._undo_pending()
        except Exception as exc:  # noqa: BLE001 - reported through the run
            run["state"], run["error"] = "failed", str(exc)
            run["step"] = f"failed: {exc}"
            log.error("auto-tune failed: %s", exc)
            self._undo_pending()
        finally:
            run["finished_utc"] = _utc()
            run.pop("activity", None)
            # kept across restarts: what the last run found (the run itself lives in memory)
            self.saved["last_run"] = {k: run.get(k) for k in ("rig", "state", "step", "finish", "error", "use_ai",
                                                               "keep", "baseline", "best", "started_utc",
                                                               "finished_utc")}
            self.saved["last_run"]["trials"] = len(run.get("trials") or [])
            self.saved["last_run"]["checks"] = len(run.get("checks") or [])
            try:
                self._save()
            except OSError as exc:
                log.warning("auto-tune: could not keep the last run: %s", exc)

    def _watch(self, ref: float, use_ai: bool) -> None:
        """Keep tuning: check the guiding every ``watch_steps`` frames with the best settings in place.

        The best result so far is the reference ("the peak"). When two checks in a row are clearly worse
        (``retune_worse``, seeing or a new part of the sky), or guiding started again on a new target and is
        no better than good, a short round of trials runs from there (at most one per ``retune_gap_s``)."""
        run = self.run
        run["phase"], run["reference"] = "watching", round(ref, 3)
        strikes, last_round, fresh = 0, time.time(), False
        while True:
            self._resumed = False
            m = self._measure("checking the guiding (holding the best settings)", self.watch_steps, wait=True)
            if self._resumed:  # guiding stopped and started again (new target, flip): a new reference
                fresh = True
            if not m.get("enough"):
                continue
            run["checks"] = (run.get("checks", []) + [{"utc": _utc(), **_brief(m)}])[-48:]
            score = m["total_rms"]
            if fresh:
                ref, fresh, strikes = score, False, 0
                worse = m["rating"] in ("fair", "poor")
            else:
                worse = score > ref * (1 + self.retune_worse) and m["rating"] != "excellent"
                strikes = strikes + 1 if worse else 0
                ref = min(ref, score)
                worse = strikes >= 2
            run["reference"] = round(ref, 3)
            run["step"] = (f"holding: last check {score:.2f} {m.get('unit')} ({m['rating']}), "
                           f"best {ref:.2f}")
            if worse and time.time() - last_round >= self.retune_gap_s:
                log.info("auto-tune: guiding worsened to %.2f (best %.2f): tuning again", score, ref)
                run["phase"] = "tuning"
                run["baseline"], run["best"] = _brief(m), _brief(m)
                ref, _, _ = self._round(m, use_ai, self.retune_trials, True)
                run["phase"], strikes, last_round = "watching", 0, time.time()

    def _undo_pending(self) -> None:
        """After a stop or failure mid-trial: the change being measured goes back (kept ones stay)."""
        if not self._pending:
            return
        ch, old = self._pending
        self._pending = None
        try:
            self._apply({**ch, "value": old})
        except Exception as exc:  # noqa: BLE001
            log.warning("auto-tune: could not put %s back: %s", _describe(ch), exc)


class _Stopped(Exception):
    pass


def _key(ch: dict) -> str:
    return f"{ch.get('axis', '')}.{ch.get('param')}={ch.get('value')}"


def _describe(ch: dict) -> str:
    if ch.get("param") == "dec_mode":
        return f"Dec guide mode {ch['value']}"
    v = float(ch["value"])
    shown = f"{v * 100:.0f} %" if ch["param"] in ("aggression", "hysteresis") else f"{v:g}"
    return f"{ch['axis'].upper()} {ch['param']} {shown}"


def _brief(m: dict) -> dict:
    return {k: m.get(k) for k in ("total_rms", "ra_rms", "dec_rms", "unit", "rating", "ratio", "steps")}
