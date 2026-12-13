"""The processing computer's Transients service: claims jobs from the rig, runs them, sends the report back.

    python -m acave_transients.service            for ever: a job when there is one, a look every minute
    python -m acave_transients.service --once     one job (or none)

On macOS it runs for ever as the LaunchAgent com.astrocave.transients (~/Library/LaunchAgents, log in
~/ACave-dev/transients/service.log; started at login, restarted if it stops).

Frames are looked for under ACAVE_FRAME_ROOTS (colon separated; default the NAS archive), in every folder holding
Light_<target>_* or Preview_<target>_* frames.

Network storage can fail, so the rig keeps a "NAS paused" switch (GET/POST /api/nas/pause), read here
before every look for jobs. While it is on, the NAS is never read and never mounted, and archive checks are not taken;
frames come from a read-only backup copy over ssh and from the rig's own frames, copied into
~/ACave-dev/transients/frame-cache (sources.py). The LaunchAgent can stay loaded through a NAS pause. Every report
and result.json says which source each night came from and which sources could not be reached.

TESS jobs need no frames: acave_tess (beside this package) downloads TESS cutouts from MAST. The service
asks for them only when this Python has what acave_tess needs (python3 -m pip install -r phase4/acave_tess/requirements.txt);
its work and download cache are under ~/ACave-dev/tess. The rig's address: ACAVE_URL (default the one process_service uses);
its page token, if set, from ACAVE_TOKEN or ~/ACave-dev/.acave_token. Results stay in ~/ACave-dev/transients/<job>.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path



def _rig_url() -> str:
    """The rig: ACAVE_URL, else ~/ACave-dev/rig.json (no address written into the code)."""
    if os.environ.get("ACAVE_URL"):
        return os.environ["ACAVE_URL"]
    conf = Path(os.environ.get("ACAVE_RIG_CONF", str(Path.home() / "ACave-dev" / "rig.json")))
    try:
        return json.loads(conf.read_text())["rig_url"]
    except (OSError, ValueError, KeyError):
        return ""   # said when a job is asked for (see claim): the service itself still starts


A = _rig_url()
# the NAS share mounts as /Volumes/<share>, or with "-1" when a second copy is mounted (both
# must be known, or a fresh mount is invisible); a folder that is not there is skipped
# no share of anyone's own in the code: from ACAVE_NAS_URL (smb://host/Share -> /Volumes/Share and
# /Volumes/Share-1), or ACAVE_NAS_SHARES (paths, colon-separated)
def _shares() -> tuple[str, ...]:
    given = os.environ.get("ACAVE_NAS_SHARES", "")
    if given:
        return tuple(p for p in given.split(":") if p)
    name = os.environ.get("ACAVE_NAS_URL", "").rstrip("/").rsplit("/", 1)[-1]
    return (f"/Volumes/{name}", f"/Volumes/{name}-1") if name and "://" not in name else ()


_SHARES = _shares()
_UNDER = tuple(u for u in os.environ.get("ACAVE_FRAME_SUBDIRS", "Autorun").split(":") if u)   # folders under each share
ROOTS = [Path(p) for p in os.environ.get(
    "ACAVE_FRAME_ROOTS", ":".join(f"{s}/{u}" for s in _SHARES for u in _UNDER)
).split(":") if p]
WORK = Path.home() / "ACave-dev" / "transients"
TOKEN_FILE = Path.home() / "ACave-dev" / ".acave_token"
ARCHIVE_WAIT_S = 180   # longest the archive may take to answer before a job fails (a permission question)
WORKER = socket.gethostname().split(".")[0] or "mac"


def api(path: str, body: dict | None = None, timeout: int = 120) -> dict:
    if not A:
        raise OSError("the rig's address is not set: ACAVE_URL, or rig_url in ~/ACave-dev/rig.json")
    h = {"Content-Type": "application/json"}
    tok = os.environ.get("ACAVE_TOKEN") or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else "")
    if tok:
        h["Authorization"] = "Bearer " + tok
    req = urllib.request.Request(A + path, data=json.dumps(body).encode() if body is not None else None, headers=h,
                                 method="POST" if body is not None else "GET")
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b"{}")


class ArchiveUnreadable(OSError):
    """The archive is mounted but this process may not read it (macOS network-volume permission)."""


def name_variants(target: str) -> set[str]:
    """frames.name_variants, kept here so the service starts without numpy/astropy: "M 106" and "M106" are one."""
    t = target.strip()
    m = re.match(r"^(M|NGC|IC|Sh2-|SH2-|C|B|Abell|LDN|LBN|vdB|UGC|PGC)\s*(\d.*)$", t, re.I)
    return {t, f"{m.group(1)}{m.group(2)}", f"{m.group(1)} {m.group(2)}"} if m else {t}


WALK_KEEP_S = 900.0   # a root's folder index is kept this long (otherwise each job walks the whole NAS again)
WALK_LIMIT_S = 1800.0 # the walk itself may take this long (the 3 min ARCHIVE_WAIT_S is for the permission only)
_walks: dict = {}     # root -> (when, [(dirpath, filenames)])


def _walk(root: Path) -> list:
    hit = _walks.get(str(root))
    if hit and time.time() - hit[0] < WALK_KEEP_S:
        return hit[1]
    rows = [(dp, fn) for dp, _, fn in os.walk(root)]
    _walks[str(root)] = (time.time(), rows)
    return rows


def roots_readable(roots=None) -> list[str]:
    """The roots macOS refuses (the quick check that ARCHIVE_WAIT_S guards)."""
    refused = []
    for root in roots or ROOTS:
        if root.exists():
            try:
                os.listdir(root)
            except OSError as e:
                refused.append(f"{root}: {e.strerror or e}")
    return refused


def folders_for(target: str, roots=None) -> list[Path]:
    # under launchd, macOS can refuse the NAS and os.walk hides it: the job would say "no frames of M 31"
    out, refused = set(), []
    for root in roots or ROOTS:
        if not root.exists():
            continue
        try:
            os.listdir(root)
        except OSError as e:
            refused.append(f"{root}: {e.strerror or e}")
            continue
        names = name_variants(target)   # "M 106" and "M106" are one object
        for dp, fn in _walk(root):
            if any(f.endswith(".fit") and any(f.startswith(f"{k}_{n}_") for k in ("Light", "Preview") for n in names)
                   for f in fn):
                out.add(Path(dp))
    if refused and not out:
        raise ArchiveUnreadable("; ".join(refused))
    return sorted(out)


TESS_NEEDS = ("numpy", "scipy", "astropy", "astroquery", "pandas", "matplotlib", "sklearn", "joblib")


def tess_ready() -> str:
    """"" when this Python can run acave_tess, else what is missing."""
    import importlib.util
    if not (Path(__file__).resolve().parents[1] / "acave_tess" / "job.py").exists():
        return "acave_tess is not installed beside acave_transients"
    missing = [m for m in TESS_NEEDS if importlib.util.find_spec(m) is None]
    return ("missing " + ", ".join(missing)) if missing else ""


NAS_URL = os.environ.get("ACAVE_NAS_URL", "")   # e.g. smb://nas.local/Astronomy (mounted with the saved login)


# the "NAS paused" switch kept on the rig (acave_api/naspause.py; when network storage fails, nothing may read
# it). Read before every look for jobs; while it is on, the NAS frame folders are never
# read and the NAS is never mounted: frames come from the backup copy and the rig (sources.py). ACAVE_NAS_PAUSED=1 on
# this computer pauses it too, whatever the rig says.
LAST_PAUSE: dict = {}


def pause_state() -> dict | None:
    """The switch as the rig has it ({"paused", "why", "who", "utc", "backups", "rig_frames", "keep_cache"}); a rig
    from before the switch (404) is "not paused"; None when the rig cannot be asked (then nothing reads the NAS)."""
    global LAST_PAUSE
    forced = os.environ.get("ACAVE_NAS_PAUSED", "").strip().lower() in ("1", "yes", "true", "on")
    try:
        st = api("/api/nas/pause", timeout=20)
    except urllib.error.HTTPError as e:
        st = {"paused": False} if e.code == 404 else None
    except Exception:  # noqa: BLE001 - the rig away: not known
        st = None
    if st is None:
        return {"paused": True, "why": "set on this computer (ACAVE_NAS_PAUSED)", "unknown": True} if forced else None
    if forced and not st.get("paused"):
        st = {**st, "paused": True, "why": "set on this computer (ACAVE_NAS_PAUSED)"}
    LAST_PAUSE = st
    return st


def is_paused(st: dict | None) -> bool:
    """Not known counts as paused: the NAS is read only when the rig says it may be."""
    return st is None or bool(st.get("paused"))


def archive_ready(paused: bool = False) -> bool:
    """The frame archive is mounted; if not, try mounting the NAS share once with the login saved in the keychain
    (Finder's own mount: no password is typed or kept here). Otherwise a computer without the share
    takes every search and fails it ("not mounted"), and the computer that has it never gets one.
    Not ready: nothing is claimed, so the jobs wait for a computer that has the archive.
    While the NAS is paused it is not looked at at all (no mount, not even a look at /Volumes): ready, the
    frames come from the other sources."""
    if paused:
        return True
    if not ROOTS:   # no archive set up on this computer: nothing to wait for (a job then says it found no frames)
        return True
    if any(r.exists() for r in ROOTS):
        return True
    if sys.platform == "darwin" and NAS_URL:
        try:
            subprocess.run(["osascript", "-e", f'mount volume "{NAS_URL}"'], capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            pass
    return any(r.exists() for r in ROOTS)


def kinds(paused: bool = False) -> list[str]:
    """An archive check reads the whole NAS: not taken while it is paused (it waits on the rig)."""
    return ["follow", "search", "whynot", "path", "pathcheck", "trackstack", "blindmove"] + ([] if paused else ["archive"]) + ([] if tess_ready() else ["tess", "verify"])


def follow_runner(j: dict, cache_root: Path):
    """The follow pipeline (acave_transients.run) as a function: result.json as a dict, or {"error": ...}."""
    def follow(target: str, folders: list[str], out: Path) -> dict:
        cache = cache_root / "".join(ch if ch.isalnum() else "_" for ch in target)
        cmd = [sys.executable, "-m", "acave_transients.run", "--frames", target, "--object", j["object"],
               "--expect-mag", str(j.get("expect_mag") or 15.0), "--out", str(out), "--cache", str(cache),
               "--ra", str(j["ra_deg"]), "--dec", str(j["dec_deg"]), "--obscode", os.environ.get("AAVSO_OBSCODE", ""),
               *folders]
        p = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]), capture_output=True, text=True)
        res = out / "result.json"
        if p.returncode == 0 and res.exists():
            return json.loads(res.read_text())
        lines = [ln for ln in p.stdout.strip().splitlines() if ln[:2].isdigit()]
        return {"error": (lines[-1][9:] if lines else "") or f"stopped with code {p.returncode}"}
    return follow


def _instrument(folders: list) -> str:
    """The telescope and camera, from a frame's header (for the TNS draft)."""
    from .packed import fits  # frames kept compressed (.fz/.zst) read too
    for d in folders:
        for f in sorted(Path(d).glob("Light_*.fit*"))[:1]:
            try:
                h = fits.getheader(f)
                return " + ".join(str(h[k]).strip() for k in ("TELESCOP", "INSTRUME") if h.get(k)) or ""
            except Exception:  # noqa: BLE001
                continue
    return ""


def run_verify(j: dict) -> None:
    """A candidate in new frames against the nights before, the look-ups and the report drafts (the
    TESS follow-up, step 4). Needs acave_tess's packages (astroquery) for the look-ups."""
    from . import verify   # noqa: PLC0415
    tok = j["token"]

    def say(step, p=None, line=""):
        try:
            api(f"/api/transients/jobs/{j['id']}/progress", {"step": step, "progress": p, "line": line[:300], "token": tok})
        except Exception:  # noqa: BLE001 - rig briefly away: keep working
            pass

    def fail(why: str) -> None:
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": why})
    # frames from the NAS when it is not paused, else the backup copy and the rig (find_frames)
    dirs, got, why = find_frames(j, lambda line: say("finding frames", 0.01, line))
    if why:
        fail(why + ": re-shoot it first" if why.startswith("no frames") else why)
        return
    try:
        _verify_on(j, dirs, got, say, fail)
    finally:
        drop_cache(got, j["frames_target"])


def _verify_on(j: dict, dirs: list, got, say, fail) -> None:
    from . import verify   # noqa: PLC0415
    tok = j["token"]
    out = WORK / j["id"]
    say("measuring", 0.05, f"every night of {j['frames_target']} ({len(dirs)} folders): stacks, plate solve, chart stars")
    res = follow_runner(j, WORK / "cache")(j["frames_target"], [str(d) for d in dirs], out / "follow")
    if res.get("error"):
        fail(f"measuring failed: {res['error']}")
        return
    rows = res.get("rows") or []
    newest = max((r for r in rows if r.get("mid_jd")), key=lambda r: r["mid_jd"], default=None)
    say("look-ups", 0.85, "TNS, VSX, SIMBAD, Gaia and SkyBoT at the position (the position and time only)")
    tns_on = all(os.environ.get(k) for k in ("TNS_BOT_ID", "TNS_BOT_NAME", "TNS_API_KEY"))
    xm = verify.lookups(float(j["ra_deg"]), float(j["dec_deg"]), newest and newest["mid_jd"], tns=tns_on)
    if not tns_on:
        xm["errors"].append("TNS not asked (no TNS bot set up on the processing computer): check it by hand (link above)")
    av_path = Path(res["aavso_file"]) if res.get("aavso_file") else None
    av = av_path.read_text() if av_path and av_path.exists() else ""
    v = verify.run(j["object"], float(j["ra_deg"]), float(j["dec_deg"]), j.get("since") or "", res, xm,
                   _instrument(dirs), os.environ.get("ACAVE_OBSERVER", ""), av)
    follow_html = (out / "follow" / "report.html").read_text() if (out / "follow" / "report.html").exists() else ""
    page = verify.report(v, follow_html, av)
    if got is not None:   # where each night's frames came from
        v["frame_sources"] = got.summary()
        page = page.replace("</body>", sources_html(v["frame_sources"]) + "</body>", 1) if "</body>" in page \
            else page + sources_html(v["frame_sources"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(v, indent=1, default=float))
    api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "report_html": page,
                                                   "result": json.loads(json.dumps(v, default=float)),
                                                   "aavso_text": av if v.get("aavso") else ""}, timeout=600)


def run_whynot(j: dict) -> None:
    """Why a saved point was not caught (whynot.py), worded by two local models (explain.py)."""
    from . import explain, whynot   # noqa: PLC0415
    tok = j["token"]

    def say(step, p=None, line=""):
        try:
            api(f"/api/transients/jobs/{j['id']}/progress", {"step": step, "progress": p, "line": line[:300], "token": tok})
        except Exception:  # noqa: BLE001
            pass
    try:
        say("measuring at the point", 0.1)
        f = whynot.facts(j["frames_target"], float(j["ra_deg"]), float(j["dec_deg"]), j["since"], WORK, WORK / "cache")
    except Exception as e:  # noqa: BLE001 - said on the job
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": str(e)[:400]})
        return
    say("putting it in words (two local models)", 0.5, f["verdict"])
    e = explain.negotiate(f, say=lambda t: say(t, 0.6))
    res = {k: v for k, v in f.items() if not k.startswith("_")}
    res["explanation"] = e
    out = WORK / j["id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "report_html": whynot.report(f, e),
                                                   "result": json.loads(json.dumps(res, default=str))}, timeout=600)


def _job_say(j: dict):
    tok = j["token"]

    def say(step, p=None, line=""):
        try:
            api(f"/api/transients/jobs/{j['id']}/progress", {"step": step, "progress": p, "line": str(line)[:300], "token": tok})
        except Exception:  # noqa: BLE001
            pass
    return say


def _since_ts(since: str) -> float:
    import calendar   # noqa: PLC0415
    return float(calendar.timegm(time.strptime(since, "%Y-%m-%d"))) if since else time.time()


def run_path(j: dict) -> None:
    """A moving object's predicted path for the coming nights (pathfollow.predict); the rig puts it in
    the plan."""
    from . import pathfollow   # noqa: PLC0415
    say, tok = _job_say(j), j["token"]
    try:
        say("working out the path", 0.2)
        r = pathfollow.predict(j["object"], j.get("ra_deg"), j.get("dec_deg"), j.get("motion") or None)
    except Exception as e:  # noqa: BLE001 - said on the job
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": str(e)[:400]})
        return
    first, last = r["ephem"][0], r["ephem"][-1]
    page = (f"<!doctype html><meta charset='utf-8'><title>Path {html.escape(r['name'])}</title><body style='font:15px "
            f"sans-serif;margin:16px'><h1>Predicted path: {html.escape(r['name'])}</h1><p>From "
            f"{html.escape(r.get('source') or r['how'])}; "
            f"{len(r['ephem'])} points, {time.strftime('%Y-%m-%d %H:%M', time.gmtime(first[0]))} to "
            f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime(last[0]))} UTC; V {r.get('vmag') or '?'}.</p>"
            + (f"<p>Uncertainty: {r['radius_arcsec'][0]:.0f}\" at the start, {r['radius_arcsec'][-1]:.0f}\" at the end; "
               f"good to {r['trust_arcsec']:.0f}\" for {r['trust']['after_days']:.1f} days after the last position "
               "(a path from two positions is for about a day; three nights make it good for weeks).</p>"
               if r.get("radius_arcsec") else "") + "</body>")
    api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "report_html": page, "result": r}, timeout=300)


def run_pathcheck(j: dict) -> None:
    """A follow-up target's new frames looked at along the predicted path (pathfollow.check): seen or
    not, how far from the prediction (along / across the path); for a known minor planet its orbit page with every
    sighting."""
    from . import frames as framesmod, orbitview, pathfollow   # noqa: PLC0415
    say, tok = _job_say(j), j["token"]

    def fail(why: str) -> None:
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": str(why)[:400]})
    try:
        dirs, got, why = find_frames(j, say=lambda line: say("finding the frames", 0.1, line))
        if not dirs:
            return fail(why or "no frames of the follow-up target yet")
        nights = framesmod.group_nights(framesmod.target_frames(j["frames_target"], [Path(d) for d in dirs]))
        newer = sorted(n for n in nights if not j.get("since") or n >= j["since"])
        if not newer:
            return fail(f"no night of {j['frames_target']} from {j.get('since')} on")
        night = newer[-1]
        path = pathfollow.predict(j["object"], j.get("ra_deg"), j.get("dec_deg"), j.get("motion") or None,
                                  start_ts=_since_ts(night) - 12 * 3600, days=2.5)
        out = WORK / j["id"]
        out.mkdir(parents=True, exist_ok=True)
        r = pathfollow.check(j["object"], list(nights[night]), path["ephem"], out,
                             say=lambda line: say(line, 0.5), radius=path.get("radius_arcsec"))
    except Exception as e:  # noqa: BLE001 - said on the job
        return fail(str(e))
    r["night"], r["how"], r["path_from"] = night, path["how"], path.get("source", path["how"])
    if "could not be reached" in r["path_from"]:   # never a silent fallback
        say(f"path from the local orbit copy, not JPL: {r['path_from']}", 0.9)
        r["verdict"] = r.get("verdict", "") + f" (path: {r['path_from']})"
    orbit_html, link = "", ""
    if path["how"] == "orbit":   # every sighting kept per object, the orbit page drawn again with all of them
        book = WORK / "paths" / ("".join(ch if ch.isalnum() else "_" for ch in path["name"]) + ".json")
        book.parent.mkdir(parents=True, exist_ok=True)
        seen = json.loads(book.read_text()) if book.exists() else []
        label = (f"{night}: on its path, {r['o_minus_c_arcsec']}\" off ({r['across_arcsec']:+.0f}\" across)"
                 if r.get("seen") else f"{night}: not seen (S/N {r.get('sn')})")
        seen = [s for s in seen if s.get("night") != night] + [{"jd": r["jd_mid"], "label": label, "night": night}]
        book.write_text(json.dumps(seen, indent=1))
        try:
            ident = path["name"].split(")")[0].strip("(") if path["name"].startswith("(") else path["name"]
            d = orbitview.data(ident, sorted(seen, key=lambda s: s["jd"]), r["jd_mid"])
            orbit_html, link = orbitview.page(d, ident), "blink.html"
        except Exception as e:  # noqa: BLE001 - the check stands without its picture
            r["orbit_page_error"] = str(e)[:200]
    res = {k: v for k, v in r.items() if not k.startswith("_")}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "report_html": pathfollow.report(r, link),
                                                   "result": res, "blink_html": orbit_html}, timeout=600)


def _strip(o):
    """A result without its pictures (keys starting with _), for result.json and the rig."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def run_night_tool(j: dict) -> None:
    """A night's track stacks of the known asteroids (trackstack.py) or its blind search for movers
    (blindmove.py), on frames found the usual way (find_frames). ``since`` is the night (YYYY-MM-DD)."""
    from . import blindmove, trackstack   # noqa: PLC0415
    say, tok = _job_say(j), j["token"]
    kind = j["kind"]
    try:
        dirs, got, why = find_frames(j, say=lambda line: say("finding the frames", 0.1, line))
        if not dirs:
            raise ValueError(why or f"no frames of {j['frames_target']}")
        tool = trackstack if kind == "trackstack" else blindmove
        say("aligning the night's frames" if kind == "trackstack" else "searching every motion", 0.3)
        r = tool.run(j["frames_target"], j["since"], WORK, [Path(d) for d in dirs],
                     say=lambda line: say(str(line)[:120], 0.5, str(line)))
        page = tool.report(r)
    except Exception as e:  # noqa: BLE001 - said on the job
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": str(e)[:400]})
        return
    res = json.loads(json.dumps(_strip(r), default=float))
    out = WORK / j["id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "report_html": page, "result": res}, timeout=600)


def run_archive(j: dict) -> None:
    """Look for a position in every picture already taken (the TESS follow-up, step 1)."""
    from . import archive   # noqa: PLC0415
    tok = j["token"]

    def say(step, p=None, line=""):
        try:
            api(f"/api/transients/jobs/{j['id']}/progress", {"step": step, "progress": p, "line": line[:300], "token": tok})
        except Exception:  # noqa: BLE001 - rig briefly away: keep working
            pass
    if not any(r.exists() for r in ROOTS):
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": "the frame archive is not mounted on the "
                                                       "processing computer: " + ", ".join(map(str, ROOTS))})
        return
    out = WORK / j["id"]
    res = archive.run(j["object"], float(j["ra_deg"]), float(j["dec_deg"]), ROOTS, out,
                      follow_runner(j, WORK / "cache"), say)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "report_html": archive.report(res),
                                                   "result": json.loads(json.dumps(res, default=float))}, timeout=600)


def run_tess(j: dict) -> None:
    """A TESS field: acave_tess.job downloads the newest sectors, searches, ranks and writes the report."""
    import re
    tok = j["token"]
    out = WORK.parent / "tess" / "jobs" / j["id"]
    cmd = [sys.executable, "-m", "acave_tess.job", "--name", j["frames_target"], "--out", str(out),
           "--sectors", str(int(j.get("sectors") if j.get("sectors") is not None else 2))]
    if j.get("ra_deg") is not None and j.get("dec_deg") is not None:
        cmd += ["--ra", str(j["ra_deg"]), "--dec", str(j["dec_deg"])]
    api(f"/api/transients/jobs/{j['id']}/progress", {"step": "TESS: starting", "progress": 0.02, "token": tok,
                                                     "line": "downloading TESS cutouts from MAST (0.5-1 GB a sector)"})
    p = subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parents[1]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    last, phase = "", "search"
    for line in p.stdout:
        line = line.strip()
        if not line or not line[:2].isdigit() or line[2:3] != ":":   # warnings and their source lines
            continue
        last, body = line, line[9:]
        if body.startswith("review"):
            phase = "review"
        m = re.match(r"\[(\d+)/(\d+)\]", body)
        if m:
            i, n = int(m.group(1)), max(1, int(m.group(2)))
            prog = (0.08 + 0.62 * i / n) if phase == "search" else (0.72 + 0.24 * i / n)
            step = f"TESS: {'searching' if phase == 'search' else 'plotting'} {i}/{n}"
        else:
            prog = {"position": 0.03, "sectors": 0.05, "review": 0.72, "shortlist": 0.7, "done": 0.98}.get(
                body.split(":")[0].split(" ")[0])
            step = "TESS: " + body.split(":")[0][:40]
        try:
            api(f"/api/transients/jobs/{j['id']}/progress", {"step": step, "progress": prog, "line": line[:300], "token": tok})
        except Exception:  # noqa: BLE001 - rig briefly away: keep working
            pass
    code = p.wait()
    res = out / "result.json"
    if code != 0 or not res.exists():
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": (last[9:] if last else "") or f"stopped with code {code}"})
        return
    api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "report_html": (out / "report.html").read_text(),
                                                   "result": json.loads(res.read_text())}, timeout=600)


def nas_look(target: str) -> tuple[list, str]:
    """(folders, "") from the NAS, or ([], why) when it cannot be read: the archive check with its time limits.
    Started by launchd, the first look at the NAS can wait for macOS's "access files on a network volume"
    permission and the job sit at "claimed" for half an hour; the look gets ARCHIVE_WAIT_S, then the job says why.
    A slow NAS (3 s a folder) can spend the 3 min walking it, and jobs then fail
    as "not readable". So the 3 min is for the permission check alone; the walk gets WALK_LIMIT_S and
    keeps its folder index for the next jobs"""
    if not any(r.exists() for r in ROOTS):
        return [], "the frame archive is not mounted on the processing computer: " + ", ".join(map(str, ROOTS))
    box: list = []
    readable = threading.Event()
    def look():
        try:
            refused = roots_readable()
            readable.set()
            box.append(ArchiveUnreadable("; ".join(refused)) if refused and len(refused) == sum(r.exists() for r in ROOTS)
                       else folders_for(target))
        except ArchiveUnreadable as e:
            readable.set()
            box.append(e)
    th = threading.Thread(target=look, daemon=True)
    th.start()
    if readable.wait(ARCHIVE_WAIT_S):
        th.join(WALK_LIMIT_S)
    if th.is_alive() and not readable.is_set():
        return [], (f"the processing computer could not read the frame archive in {ARCHIVE_WAIT_S // 60} min. On macOS, "
                    "allow Python to access network volumes (a macOS question, or System Settings > Privacy & Security > "
                    "Files and Folders), then queue the job again")
    if th.is_alive():   # readable, but the walk itself ran past its limit: a slow NAS, not a permission
        return [], (f"the frame archive answered but listing its folders took over {WALK_LIMIT_S / 60:.0f} min (a slow "
                    "NAS?); queue the job again later")
    dirs = box[0] if box else []
    if isinstance(dirs, ArchiveUnreadable):
        return [], (f"the processing computer may not read the frame archive ({dirs}). On macOS, allow Python to access "
                    "network volumes (System Settings > Privacy & Security > Files and Folders > Python > Network Volumes), "
                    "then queue the job again")
    return dirs, ""


def _rig_get(path: str) -> dict:
    return api(path, timeout=120)


def _rig_fetch(rel: str):
    """A frame from the rig (GET /api/transients/frames/file), streamed."""
    h = {}
    tok = os.environ.get("ACAVE_TOKEN") or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else "")
    if tok:
        h["Authorization"] = "Bearer " + tok
    import urllib.parse   # noqa: PLC0415
    return urllib.request.urlopen(urllib.request.Request(A + "/api/transients/frames/file?path=" + urllib.parse.quote(rel),
                                                         headers=h), timeout=300)


def find_frames(j: dict, say=lambda line: None):
    """(folders, the sources' story, "") or ([], story, why) for a job's target: the NAS when it is not
    paused, then the backup copy (when the NAS is paused or had nothing) and the rig's own frames, copied into the
    frame cache (sources.py)."""
    from . import sources   # noqa: PLC0415
    target = j["frames_target"]
    st = pause_state()
    st = st if st is not None else (LAST_PAUSE or None)
    paused = is_paused(st)
    nas_dirs, nas_why = ([], "") if paused else nas_look(target)
    if not paused and nas_why and not nas_why.startswith("the frame archive is not mounted"):
        return [], None, nas_why   # a permission or a slow NAS: said as before, the job queued again later

    def nas():
        if nas_why:
            raise OSError(nas_why)
        return nas_dirs
    others = sources.from_settings(st, rig_url=A)
    got = sources.gather(target, paused, None if paused else nas, others, get=_rig_get, fetch=_rig_fetch, say=say)
    if not got.folders:
        where = ("the NAS is paused; " if paused else "") + got.text()
        return [], got, f"no frames of {target} found ({where})"
    say(got.text())
    return got.folders, got, ""


def run_job(j: dict) -> None:
    if j.get("kind") == "tess":
        run_tess(j)
        return
    if j.get("kind") == "whynot":
        run_whynot(j)
        return
    if j.get("kind") == "path":
        run_path(j)
        return
    if j.get("kind") == "pathcheck":
        run_pathcheck(j)
        return
    if j.get("kind") in ("trackstack", "blindmove"):
        run_night_tool(j)
        return
    if j.get("kind") == "archive":
        run_archive(j)
        return
    if j.get("kind") == "verify":
        run_verify(j)
        return
    tok = j["token"]
    say = lambda step, p=None, line="": api(f"/api/transients/jobs/{j['id']}/progress",
                                            {"step": step, "progress": p, "line": line, "token": tok})
    out = WORK / j["id"]
    dirs, got, why = find_frames(j, lambda line: say("finding frames", 0.01, line))
    if why:
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": why})
        return
    say("finding frames", 0.02, f"{len(dirs)} folders with {j['frames_target']} frames")
    also, extra = [], []
    if j.get("kind") == "search":   # the field's nights saved under a follow-up's name join the search
        for name in related_targets(j["frames_target"]):
            d2, g2, why2 = find_frames({**j, "frames_target": name}, lambda line: say("finding frames", 0.015, line))
            if d2:
                dirs = dirs + [d for d in d2 if d not in dirs]
                also.append(name)
                extra.append((g2, name))
                say("finding frames", 0.02, f"also {name}: {len(d2)} folders")
    try:
        _run_on({**j, "also": also} if also else j, dirs, got, out, say)
    finally:
        drop_cache(got, j["frames_target"])
        for g2, name in extra:
            drop_cache(g2, name)


def related_targets(target: str) -> list[str]:
    """Other names this field's frames were saved under: the rig's path follow-ups whose field is this
    target, and RELATED (WORK/related_targets.json, {"M 81": ["M 81 follow-up point"]}) kept by hand."""
    out: list[str] = []
    try:
        for e in (_rig_get("/api/transients/paths") or {}).get("entries", []):
            if str(e.get("field") or "").strip() == target and e.get("target") and e["target"] != target:
                out.append(str(e["target"]))
    except Exception:  # noqa: BLE001 - the rig not answering only loses the extra nights
        pass
    try:
        out += [str(n) for n in json.loads((WORK / "related_targets.json").read_text()).get(target, [])]
    except (OSError, ValueError, AttributeError):
        pass
    return list(dict.fromkeys(n for n in out if n.strip() and n != target))


def drop_cache(got, target: str) -> None:
    """The target's fetched frames out of the frame cache after its job, unless the switch says keep (sources.drop)."""
    if got is None or not got.cached:
        return
    from . import sources   # noqa: PLC0415
    try:
        n = sources.drop(got, target, keep=bool((LAST_PAUSE or {}).get("keep_cache")))
        print(time.strftime("%Y-%m-%d %H:%M:%S"), f"frame cache: {n} file(s) of {target} dropped", flush=True)
    except OSError as e:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), f"frame cache: could not drop {target}'s frames: {e}", flush=True)


def sources_html(fs: dict) -> str:
    """The frame sources as a short section (a follow report; a search's own report shows them per night)."""
    import html   # noqa: PLC0415
    e = html.escape
    rows = "".join(f"<li>{e(n)}: {e(', '.join(v))}</li>" for n, v in (fs.get("by_night") or {}).items())
    miss = "".join(f"<li>{e(u['name'])}: {e(u['why'])}</li>" for u in fs.get("unreachable") or [])
    return ('<section id="frame-sources"><h2>Where the frames came from</h2>'
            + ("<p>The NAS was paused: no frame was read from it.</p>" if fs.get("nas_paused") else "")
            + f"<ul>{rows or '<li>none</li>'}</ul>"
            + (f"<p>Not reached:</p><ul>{miss}</ul>" if miss else "") + "</section>")


def _run_on(j: dict, dirs: list, got, out: Path, say) -> None:
    tok = j["token"]
    fs = got.summary() if got is not None else None
    cache = WORK / "cache" / "".join(ch if ch.isalnum() else "_" for ch in j["frames_target"])   # stacks kept per target
    if j.get("kind") == "search":
        cmd = [sys.executable, "-m", "acave_transients.search", "--frames", j["frames_target"], "--out", str(out),
               "--cache", str(cache)]
        stages = {"frames": 0.05, "cloud": 0.3, "reference": 0.4, "plate solve": 0.45, "search": 0.85, "lookup": 0.9, "done": 0.98}
        if j.get("reference"):   # the reference night the user chose on the blink page
            cmd += ["--reference", str(j["reference"])]
        if j.get("hidden"):   # nights the user hid on the blink page (the rig sends them with the job)
            cmd += ["--hide", ",".join(str(h) for h in j["hidden"])]
        if j.get("dismissed"):   # and the points they dismissed
            out.mkdir(parents=True, exist_ok=True)
            (out / "dismissed.json").write_text(json.dumps(j["dismissed"]))
            cmd += ["--dismissed", str(out / "dismissed.json")]
        for name in j.get("also") or []:   # the field's nights under a follow-up's name
            cmd += ["--also", str(name)]
        if fs is not None:   # which source each night came from, and the sources not reached
            out.mkdir(parents=True, exist_ok=True)
            (out / "frame_sources.json").write_text(json.dumps(fs, indent=1))
            cmd += ["--frame-sources", str(out / "frame_sources.json")]
    else:
        cmd = [sys.executable, "-m", "acave_transients.run", "--frames", j["frames_target"], "--object", j["object"],
               "--expect-mag", str(j.get("expect_mag") or 15.0), "--out", str(out), "--cache", str(cache),
               "--obscode", os.environ.get("AAVSO_OBSCODE", "")]
        if j.get("ra_deg") is not None:
            cmd += ["--ra", str(j["ra_deg"]), "--dec", str(j["dec_deg"])]
        stages = {"frames": 0.05, "stacks": 0.45, "reference": 0.5, "plate solve": 0.6, "filters": 0.7, "chart": 0.75, "done": 0.98}
    cmd += [str(d) for d in dirs]
    p = subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parents[1]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    last, crash = "", ""
    for line in p.stdout:
        line = line.strip()
        # a crash must not be reported as its last progress line ("8 files left out: the same exposure saved
        # twice"), which can hide a FileNotFoundError: keep the exception's own line
        if re.match(r"^[A-Za-z_.]*(Error|Exception)\b.*:", line):
            crash = line
        if not line or "Warning" in line or not line[:2].isdigit():   # numpy's warnings and their source lines too
            continue
        last = line
        stage = next((k for k in stages if line[9:].startswith(k)), None)
        try:
            say(stage or "measuring", stages.get(stage), line[:300])
        except Exception:  # noqa: BLE001 - rig briefly away: keep working
            pass
    code = p.wait()
    res = out / "result.json"
    if code != 0 or not res.exists():
        why = f"crashed: {crash[:250]} (after: {last[9:120]})" if crash else (last or f"stopped with code {code}")
        if got is not None and (got.unreachable or got.paused):
            why += f" (frames: {got.text()})"
        api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "error": why})
        return
    result = json.loads(res.read_text())
    report_html = (out / "report.html").read_text()
    if fs is not None and "frame_sources" not in result:   # a follow: the sources added here
        result["frame_sources"] = fs
        res.write_text(json.dumps(result, indent=1, default=float))
        report_html = report_html.replace("</body>", sources_html(fs) + "</body>", 1) if "</body>" in report_html \
            else report_html + sources_html(fs)
        (out / "report.html").write_text(report_html)
    av = Path(result["aavso_file"]).read_text() if result.get("aavso_file") else ""   # a search has none
    bl = out / "blink.html"   # the search's nights to blink by eye
    api(f"/api/transients/jobs/{j['id']}/finish", {"token": tok, "report_html": report_html,
                                                   "result": result, "aavso_text": av,
                                                   "blink_html": bl.read_text() if bl.exists() else ""}, timeout=600)
    if j.get("kind") == "search":
        retrain_sorter()


RETRAIN_S = 6 * 3600   # the real-or-false sorter learns from new searches at most this often


def retrain_sorter() -> None:
    """Each search leaves examples (fake stars found, known finds, noise peaks); the sorter is trained
    again on all of them now and then, in a child process (scikit-learn, on this computer only)."""
    from . import realbogus
    rep = realbogus.MODEL_DIR / "report.json"
    if rep.exists() and time.time() - rep.stat().st_mtime < RETRAIN_S:
        return
    try:
        r = subprocess.run([sys.executable, "-m", "acave_transients.realbogus", "train"], cwd=str(Path(__file__).resolve().parents[1]),
                           capture_output=True, text=True, timeout=1800)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "sorter trained:", (r.stdout or r.stderr).strip().replace("\n", " ")[:300], flush=True)
    except Exception as e:  # noqa: BLE001 - never stops the worker
        print(time.strftime("%Y-%m-%d %H:%M:%S"), f"sorter training left out: {e}", flush=True)


def main(argv=None) -> int:
    from acave_api import netguard   # the allowed sites, the processing computer's list; each site's use in a day file
    netguard.install("mac", netguard.day_file_recorder(Path.home() / "ACave-dev" / "transients" / "netlog"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    why = tess_ready()
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "TESS jobs:", "yes" if not why else f"no ({why})", flush=True)
    away = None   # logged when the rig goes away and when it is back, not every minute (runs for ever under launchd)
    unmounted = False
    was_paused = None
    while True:
        # the "NAS paused" switch on the rig, read each loop (not known: the NAS is left alone)
        st = pause_state()
        paused = is_paused(st)
        if paused != was_paused:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), ("NAS paused: frames from the backup copy and the rig only"
                  + (f" ({st.get('why')}, {st.get('who')} {st.get('utc')})" if st else " (the rig's switch not known)"))
                  if paused else "NAS in use", flush=True)
            was_paused = paused
        if not archive_ready(paused):
            if not unmounted:
                print(time.strftime("%Y-%m-%d %H:%M:%S"), "frame archive not mounted: taking no jobs until it is",
                      flush=True)
            unmounted = True
            if a.once:
                return 0
            time.sleep(60)
            continue
        if unmounted:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "frame archive mounted again", flush=True)
        unmounted = False
        try:
            j = api("/api/transients/claim", {"worker": WORKER, "kinds": kinds(paused)}).get("job")
            if away:
                print(time.strftime("%Y-%m-%d %H:%M:%S"), "rig reachable again", flush=True)
            away = None
        except Exception as e:  # noqa: BLE001
            if away != str(e):
                print(time.strftime("%Y-%m-%d %H:%M:%S"), "rig not reachable:", e, flush=True)
            away, j = str(e), None
        if j:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "job", j["id"], j["object"], flush=True)
            try:
                run_job(j)
            except Exception as e:  # noqa: BLE001
                try:
                    api(f"/api/transients/jobs/{j['id']}/finish", {"token": j["token"], "error": f"service error: {e}"})
                except Exception:  # noqa: BLE001
                    pass
        if a.once:
            return 0
        if not j:
            refresh_catalogues()
            time.sleep(60)


def refresh_catalogues() -> None:
    """The local catalogue copies (asteroid orbits, GCVS) renewed when due, only while no job runs."""
    if os.environ.get("ACAVE_NO_IDLE_JOBS"):   # the tests: never reach the real rigs, the backup computer or the internet
        return
    from . import refresh
    try:
        if refresh.due():
            for line in refresh.run():
                print(time.strftime("%Y-%m-%d %H:%M:%S"), "catalogues:", line, flush=True)
    except Exception as e:  # noqa: BLE001 - never stops the worker
        print(time.strftime("%Y-%m-%d %H:%M:%S"), f"catalogue renewal left out: {e}", flush=True)
    # the backup copies of the archive packed by the app, once a day while idle (backuppack.py)
    try:
        from . import backuppack, sources as _src
        st = pause_state() if backuppack.due() else None   # the rig is asked only when the day's run is due
        if st:
            backuppack.run_due(_src.from_settings(st), say=lambda t: print(time.strftime("%Y-%m-%d %H:%M:%S"), t, flush=True))
    except Exception as e:  # noqa: BLE001
        print(time.strftime("%Y-%m-%d %H:%M:%S"), f"backup packing left out: {e}", flush=True)
    # Environment Canada's seeing and transparency for each rig, from each new 00/12 UTC run (cmcastro.py)
    try:
        from . import cmcastro
        line = cmcastro.run_once(say=lambda t: print(time.strftime("%Y-%m-%d %H:%M:%S"), t, flush=True))
        if line:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), line, flush=True)
    except Exception as e:  # noqa: BLE001
        print(time.strftime("%Y-%m-%d %H:%M:%S"), f"astronomy forecast left out: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
