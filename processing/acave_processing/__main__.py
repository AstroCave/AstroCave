"""acave-processing: set up, check and run the AstroCave Processing companion.

Run it with the Python that has numpy, astropy and scipy (on a Mac with a package manager's Python or a recent Linux, a Python of
its own: python3 -m venv ~/AstroCave/processing-venv; then ~/AstroCave/processing-venv/bin/python -m acave_processing ...).
"python3" below means that Python. Setup remembers it: the login item / service and every job use it.

    python3 -m acave_processing setup     find PixInsight, test it, find the rig, pair with the code from its page,
                                          and start the companion with the computer (a login item / user service)
    python3 -m acave_processing check     what is found and working, without changing anything
    python3 -m acave_processing run       take jobs (what the login item runs)
    python3 -m acave_processing unpair    forget the rig (remove the computer on the rig's page too: Processing)

  Sign for release (the observatory's own signing engine, a separate program, does the signing):
    python3 -m acave_processing sign-settings --engine PATH/SIGNING-ENGINE --catalog CATALOG.json [--key KEY]
    python3 -m acave_processing sign-page     the Sign for release page in the browser (this computer only)
    python3 -m acave_processing sign IMAGE.tif "Title" [--xisf M.xisf] [--ra .. --dec .. --date-obs ..]
                                          the same in this window: a dry run, then a question before signing
    python3 -m acave_processing sign-check FILE_signed.tif    re-check a finished release
    python3 -m acave_processing sign-push [ID ...]              send signed copies to the rig (all signed: no ID)
"""
from __future__ import annotations

import argparse
import os
import re
import plistlib
import socket
import subprocess
import sys
from pathlib import Path

from . import VERSION, config, discover, pixinsight
from .rig import Rig, RigError

LABEL = "org.astrocave.processing"
GAIA_GUESSES = ("~/PixInsight-Gaia/DR3SP", "~/PixInsight-Gaia", "~/Downloads/Gaia", "~/Gaia", "~/Documents/Gaia",
                "~/Documents/PixInsight-Gaia/DR3SP", "/opt/Gaia", "/opt/PixInsight-Gaia/DR3SP")


def find_gaia() -> str:
    """The usual places (a catalogue in e.g. ~/PixInsight-Gaia/DR3SP was once not found), then a
    search of the home folder (three levels) for gdr3sp-*.xpsd."""
    for g in GAIA_GUESSES:
        d = Path(g).expanduser()
        if list(d.glob("gdr3sp-*.xpsd")):
            return str(d)
    home = Path.home()
    for depth in ("*", "*/*", "*/*/*"):
        for f in home.glob(f"{depth}/gdr3sp-*.xpsd"):
            if "Library" not in f.parts and ".Trash" not in f.parts:
                return str(f.parent)
    return ""


def ask(prompt: str, default: str = "") -> str:
    try:
        v = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
    except EOFError:
        v = ""
    return v or default


def rig_url(given: str) -> str:
    """An address the user typed, as a URL: "astrocave.local", "192.168.1.50", "host:9090" or a full http(s) URL.
    A "1" (meant as a menu choice) is not taken for a rig's address."""
    g = given.strip()
    if "://" in g:
        return g.rstrip("/")
    host = g.split(":", 1)[0]
    if not re.fullmatch(r"(\d{1,3}(\.\d{1,3}){3})|([A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})|([A-Za-z][A-Za-z0-9-]*)", host) \
            or host.isdigit():
        raise ValueError(f"{given!r} is not a rig's address (e.g. astrocave.local or 192.168.1.50)")
    return f"http://{g}" + ("" if ":" in g else ":8080")


def choose_rig(given: str) -> str:
    if given:
        try:
            return rig_url(given)
        except ValueError as e:
            print(e)
            return choose_rig(ask("The rig's address"))
    print("Looking for AstroCave rigs on this network ...")
    found = discover.rigs()
    for i, r in enumerate(found, 1):
        print(f"  {i}. {r['name']}  ({r['url']})")
    if found:
        pick = ask("Which rig (number, or type its address)", "1")
        if pick.isdigit() and 1 <= int(pick) <= len(found):
            return found[int(pick) - 1]["url"]
        return choose_rig(pick)
    addr = ask("No rig answered on this network (a rig on another network does not show here). Its address "
               "(e.g. astrocave.local, or its IP address)")
    if not addr:
        sys.exit("no rig: nothing changed")
    return choose_rig(addr)


def service_names() -> tuple[str, str, dict]:
    """(the login item's label, the Linux unit's name, extra environment): one per paired rig:
    a companion serves one rig; a second rig runs a second copy with its own settings folder (setup --another-rig),
    and its own login item (the fixed label made the second setup replace the first)."""
    home = os.environ.get("ACAVE_PROCESSING_HOME", "")
    if not home:
        return LABEL, "astrocave-processing", {}
    tag = re.sub(r"[^a-z0-9]+", "-", Path(home).name.lower()).strip("-") or "rig"
    return f"{LABEL}.{tag}", f"astrocave-processing-{tag}", {"ACAVE_PROCESSING_HOME": home}


def install_service(python: str) -> str:
    """Start with the computer: a login item on macOS (PixInsight needs the user's session), a user service on Linux."""
    here = str(Path(__file__).resolve().parents[1])
    logs = config.config_dir() / "companion.log"
    label, unit_name, env = service_names()
    if sys.platform == "darwin":
        p = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(plistlib.dumps({"Label": label, "ProgramArguments": [python, "-u", "-m", "acave_processing", "run"],
                                      "WorkingDirectory": here, "RunAtLoad": True, "KeepAlive": True,
                                      "ThrottleInterval": 60, "StandardOutPath": str(logs), "StandardErrorPath": str(logs),
                                      "EnvironmentVariables": {**env, "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"}}))
        uid = os.getuid()
        subprocess.run(["launchctl", "bootout", f"gui/{uid}/{label}"], capture_output=True)
        subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(p)], check=True)
        return f"login item {p} (log: {logs})"
    unit = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd" / "user" / f"{unit_name}.service"
    unit.parent.mkdir(parents=True, exist_ok=True)
    envline = "".join(f"Environment={k}={v}\n" for k, v in env.items())
    unit.write_text(f"[Unit]\nDescription=AstroCave Processing (PixInsight for an AstroCave rig)\nAfter=network-online.target\n\n"
                    f"[Service]\nWorkingDirectory={here}\n{envline}ExecStart={python} -u -m acave_processing run\nRestart=always\n"
                    f"RestartSec=60\n\n[Install]\nWantedBy=default.target\n")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", f"{unit_name}.service"], check=True)
    return f"user service {unit} (log: journalctl --user -u {unit_name}; to run without a login: loginctl enable-linger)"


def cmd_check(cfg: config.Config, probe: bool = True) -> int:
    print(f"AstroCave Processing {VERSION} on {config.platform_name()}, {os.cpu_count()} threads, {config.memory_gb()} GB")
    pi = pixinsight.find(cfg.get("pixinsight") or "")
    print(f"PixInsight: {pi or 'not found (give its path with setup --pixinsight)'}")
    ok = bool(pi)
    if pi:
        print(f"  version {pixinsight.version(pi) or '?'}, its folder {pixinsight.root(pi)}")
        if probe:
            print("  running a test script unattended (up to 4 minutes) ...")
            good, why = pixinsight.probe(pi)
            print(f"  {'OK: ' if good else 'NOT OK: '}{why}")
            ok = ok and good
    g = cfg.get("gaia_dir")
    print(f"Gaia catalogue (colour calibration): {g or 'not set (colour calibration is skipped)'}"
          + ("" if g else (f"; found at {find_gaia()}: run setup again, or setup --gaia that folder" if find_gaia() else "")))
    # jobs find the NAS from the rig's own NAS settings and this computer's mounts; check now does the same lookup
    # and says what a job would use (else it said "NAS folder: not set" while the share was mounted)
    nas_line = cfg.get("nas_dir") or ""
    if not nas_line and cfg.paired:
        try:
            from . import nas as _nas  # noqa: PLC0415
            remote = Rig(cfg.get("rig_url"), cfg.get("key")).api("/api/remote", timeout=20).get("settings") or {}
            root = _nas.share_root(remote, "")
            nas_line = (f"{root} (found from the rig's NAS settings; working files to {_nas.work_dest(root, '')} when "
                        "set to NAS)") if root else ("the rig's NAS is not mounted here: frames come from the rig only"
                                                     if remote.get("enabled") else "the rig has no NAS set")
        except Exception as exc:  # noqa: BLE001
            nas_line = f"not known ({exc})"
    print(f"NAS folder: {nas_line or 'not set (the Gallery only)'}; working folder: {cfg.work}")
    if cfg.paired:
        try:
            r = Rig(cfg.get("rig_url"), cfg.get("key")).api("/api/processing/heartbeat", {"companion": VERSION}, timeout=15)
            print(f"Rig: {cfg.get('rig_url')}: paired as {r.get('name')!r}; takes {', '.join(r['settings']['presets']) or 'nothing'}, "
                  f"the picture to {r['settings']['destination']}")
        except RigError as e:
            print(f"Rig: {cfg.get('rig_url')}: {e}"); ok = False
        except Exception as e:  # noqa: BLE001
            print(f"Rig: {cfg.get('rig_url')}: does not answer ({e})"); ok = False
    else:
        print("Rig: not paired yet (setup)")
        ok = False
    return 0 if ok else 1


def cmd_setup(cfg: config.Config, a) -> int:
    pi = pixinsight.find(a.pixinsight or cfg.get("pixinsight") or "")
    if not pi:
        pi = ask("PixInsight was not found. The path to its program (e.g. /opt/PixInsight/bin/PixInsight)")
        if not pi or not os.access(pi, os.X_OK):
            sys.exit("PixInsight is needed: install it (your own licence), then run setup again")
    print(f"PixInsight {pixinsight.version(pi) or ''} at {pi}")
    if not a.skip_probe:
        print("Testing that it runs a script unattended (up to 4 minutes) ...")
        good, why = pixinsight.probe(pi)
        print(("OK: " if good else "NOT YET: ") + why)
        if not good and ask("Carry on anyway (the companion keeps checking and tells the rig's page)", "y").lower() != "y":
            return 1
    url = choose_rig(a.rig or "")
    code = a.code or ask("The six-digit code from the rig's page (Processing (in the left column) → Add a processing computer)")
    name = a.name or ask("A name for this computer", socket.gethostname().split(".")[0])
    try:
        r = Rig(url).api("/api/processing/pair", {"code": code.replace(" ", ""), "name": name, "platform": config.platform_name(),
                                                 "pixinsight": pixinsight.version(pi), "threads": os.cpu_count(),
                                                 "memory_gb": config.memory_gb(), "companion": VERSION}, timeout=30)
    except RigError as e:
        sys.exit(f"the rig said: {e.detail}")
    gaia = a.gaia if a.gaia is not None else find_gaia()
    cfg.set(rig_url=url, key=r["key"], computer_id=r["id"], name=r["name"], pixinsight=pi, gaia_dir=gaia,
            nas_dir=a.nas or cfg.get("nas_dir") or "", work_dir=a.work or cfg.get("work_dir") or str(config.default_work_dir()))
    print(f"Paired with {url} as {r['name']!r}. Gaia catalogue: {gaia or 'not found (colour calibration skipped)'}")
    if not a.no_service:
        here = Path(__file__).resolve().parents[1]
        if any(p in here.parts for p in ("Downloads", "Desktop", "tmp", "private", "Trash")):
            print(f"NOTE: the companion runs from {here}: the login item needs this folder to stay. Better: move it to "
                  "a folder of its own (e.g. ~/AstroCave/processing) and run setup again from there.")
        print("Starts with this computer: " + install_service(sys.executable))
    print("Its settings (which jobs, where the picture goes) are on the rig's page: Processing, in the left column.")
    return 0


def cmd_sign(cfg: config.Config, a) -> int:
    from . import signing
    if a.cmd == "sign-settings":
        given = {k: getattr(a, k) for k in ("engine", "python", "catalog", "key", "pubkey", "out_dir")}
        if any(v is not None for v in given.values()):
            try:
                signing.save_settings(cfg, **given)
            except signing.SignSetupError as e:
                print(e); return 2
        s = signing.SignSettings.from_config(cfg)
        print(f"Signing engine: {s.engine or 'not set'}  (Python: {s.interpreter()})")
        print(f"Catalog:        {s.catalog or 'not chosen (there is no default)'}")
        print(f"Signing key:    {s.key or 'none (releases get no Ed25519 signature)'}"
              + (f"; public key {s.pubkey}" if s.pubkey else ""))
        print(f"Output folder:  {s.out_dir or 'RELEASE_ASO next to each picture'}")
        for p in s.problems():
            print("  NOT READY: " + p)
        return 0 if not s.problems() else 1
    if a.cmd == "sign-push":   # the signed copies of releases made before the rig took them
        from . import signstage  # noqa: PLC0415
        bad = 0
        for e in signstage.signed_entries(a.ids):
            tif = Path(e["image"]).parent / "RELEASE_ASO" / (Path(e["image"]).stem + "_signed.tif")
            try:
                r = signstage.send_signed(e["id"], tif)
                again = sum(1 for x in r.get("publish") or [] if x.get("refresh"))
                print(f"{e['serial'][:13]}  {e['path']}: on the rig as {r['signed']}"
                      + (f" ({again} published copy queued to be swapped)" if again else ""))
            except Exception as exc:  # noqa: BLE001
                bad += 1
                print(f"{e.get('serial', '')[:13]}  {e['path']}: NOT sent: {exc}")
        return 1 if bad else 0
    signer = signing.Signer(signing.SignSettings.from_config(cfg))
    if a.cmd == "sign-page":
        from .sign_page import SignApp, serve
        serve(SignApp(signer, signer.s), a.port, not a.no_browser)
        return 0
    if a.cmd == "sign-check":
        out = signer.check(a.signed)
        print(out.message)
        for c in out.checks:
            print(signing.check_line(c))
        return 0 if out.ok else 1
    req = signing.SignRequest(a.image, a.title, a.xisf, a.ra, a.dec, a.date_obs)
    print(f"Dry run (writes nothing), {signing.eastern_now()} ...", flush=True)
    pre = signer.preview(req)
    for c in pre.checks:
        print(signing.check_line(c))
    print(pre.message)
    if not pre.ok:
        return 1
    if ask(f"Sign \"{req.title}\" for release as {pre.full_serial}? Type yes to sign").lower() != "yes":
        print("Not signed. Nothing was written.")
        return 1
    print(f"Signing for real, {signing.eastern_now()} ...", flush=True)
    out = signer.sign(req, pre.preview_id)
    for c in out.checks:
        print(signing.check_line(c))
    print(out.message)
    for k, v in out.outputs.items():
        print(f"  {k}: {v}" + ("   (private: do not share)" if k in ("star_log", "star_overlay", "bits_overlay") else ""))
    return 0 if out.ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(prog="acave-processing", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--rig", help="the rig's address (default: look for it on this network)")
    s.add_argument("--code"); s.add_argument("--name"); s.add_argument("--pixinsight")
    s.add_argument("--gaia", help="the Gaia DR3/SP folder (gdr3sp-*.xpsd)"); s.add_argument("--nas", help="a mounted NAS folder")
    s.add_argument("--work", help="the working folder"); s.add_argument("--skip-probe", action="store_true")
    s.add_argument("--no-service", action="store_true", help="do not start it with the computer")
    s.add_argument("--another-rig", metavar="NAME", help="pair with a second rig too (e.g. pier2): its own settings and "
                   "login item, beside the first")
    c = sub.add_parser("check"); c.add_argument("--no-probe", action="store_true")
    sub.add_parser("run"); sub.add_parser("unpair")
    ss = sub.add_parser("sign-settings", help="where the signing engine, the catalog and the artwork key are")
    for k in ("engine", "python", "catalog", "key", "pubkey", "out-dir"):
        ss.add_argument(f"--{k}", help='"" clears it')
    sp = sub.add_parser("sign-page", help="the Sign for release page (this computer only)")
    sp.add_argument("--port", type=int, default=0); sp.add_argument("--no-browser", action="store_true")
    sg = sub.add_parser("sign", help="sign a finished TIFF for release: a dry run, then a question")
    sg.add_argument("image"); sg.add_argument("title"); sg.add_argument("--xisf", default="")
    sg.add_argument("--ra", default=""); sg.add_argument("--dec", default=""); sg.add_argument("--date-obs", default="")
    sc = sub.add_parser("sign-check", help="re-check a finished release"); sc.add_argument("signed")
    su = sub.add_parser("sign-push", help="send signed copies back to the rig (they become the published copies)")
    su.add_argument("ids", nargs="*", help="Sign for release ids (default: every signed one)")
    a = ap.parse_args()
    if getattr(a, "another_rig", None):   # a second rig: its own settings folder and login item
        os.environ["ACAVE_PROCESSING_HOME"] = str(config.config_dir().with_name(
            config.config_dir().name + " " + re.sub(r"[^A-Za-z0-9 _-]+", "", a.another_rig).strip()))
        config.config_dir().mkdir(parents=True, exist_ok=True)
    cfg = config.Config()
    if a.cmd.startswith("sign"):
        return cmd_sign(cfg, a)
    if a.cmd == "setup":
        return cmd_setup(cfg, a)
    if a.cmd == "check":
        return cmd_check(cfg, not a.no_probe)
    if a.cmd == "unpair":
        cfg.set(rig_url="", key="", computer_id="")
        print("Forgotten. Remove the computer on the rig's page too (Processing, in the left column).")
        return 0
    if not cfg.paired:
        sys.exit("not paired with a rig yet: acave-processing setup")
    from .service import Service
    Service(cfg).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
