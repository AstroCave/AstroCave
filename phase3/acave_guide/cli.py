"""acave-guide / acave-solve: PHD2 guiding and ASTAP plate solving for AstroCave."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__, phd2conf, profile
from .config import DEFAULT_PATH, GuidingConfig, load
from .errors import AcaveGuideError, ConfigError
from .phd2 import GuideStats, Phd2Client
from .solve import arcsec_per_px, solve

log = logging.getLogger("acave_guide")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--config", type=Path, default=DEFAULT_PATH)
    p.add_argument("-v", "--verbose", action="count", default=0)


def guide_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="acave-guide", description="Control PHD2 through its event server.")
    _common(p)
    p.add_argument("--port", type=int, help="PHD2 event server port (default from config: 4400)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("profile", help="print the PHD2 settings file generated from the config")
    pr.add_argument("--current", choices=sorted(profile.PROFILES), default="gear")
    sub.add_parser("status", help="PHD2 version, state, profile, connection, calibration")
    sp = sub.add_parser("use", help="select a PHD2 equipment profile (disconnects first)")
    sp.add_argument("name", help='"gear", "simulator", or a PHD2 profile name/id')
    sub.add_parser("connect", help="connect PHD2 to its camera and mount")
    sub.add_parser("disconnect")
    g = sub.add_parser("guide", help="loop, pick a star, calibrate if needed, guide, wait until settled")
    g.add_argument("--recalibrate", action="store_true")
    w = sub.add_parser("watch", help="print guide statistics for N seconds")
    w.add_argument("seconds", type=float, nargs="?", default=30)
    d = sub.add_parser("dither", help="dither and wait until settled")
    d.add_argument("pixels", type=float, nargs="?", default=3.0)
    d.add_argument("--ra-only", action="store_true")
    sub.add_parser("stop", help="stop looping/guiding")
    po = sub.add_parser("phd2-option", help="change a saved PHD2 setting (PHD2 must be stopped), e.g. multistar on")
    po.add_argument("option", choices=sorted(phd2conf.OPTIONS))
    po.add_argument("state", help="on/off, or a number (calibration_step_ms, focal_length_mm; 'auto' takes it from guiding.toml)")
    po.add_argument("--file", type=Path, default=phd2conf.DEFAULT_FILE)
    po.add_argument("--profile-id", type=int, default=profile.GEAR_ID)
    sub.add_parser("apply-gear", help="apply the web page's request for PHD2's guide camera/mount/scope (root; "
                                     "run by acave-phd2-apply.path)")
    st = sub.add_parser("selftest", help="end-to-end run on PHD2's built-in simulator: connect, calibrate, "
                                         "guide, report RMS")
    st.add_argument("--seconds", type=float, default=60, help="how long to guide (builtin) or loop (indi)")
    st.add_argument("--mode", choices=["builtin", "indi"], default="builtin",
                    help="builtin: PHD2's own simulator, full calibrate+guide; indi: PHD2 <-> INDI simulators, "
                         "connect and receive frames")
    return p


def solve_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="acave-solve", description="Plate-solve an image with ASTAP.")
    _common(p)
    p.add_argument("image", type=Path, nargs="?")
    p.add_argument("--ra", type=float, help="hint: right ascension in degrees")
    p.add_argument("--dec", type=float, help="hint: declination in degrees")
    p.add_argument("--radius", type=float, help="search radius around the hint in degrees")
    p.add_argument("--fov", type=float, metavar="DEG",
                   help="field height in degrees; 0 = let ASTAP read the image header or search for it")
    p.add_argument("--setup", metavar="NAME", help="use [solver.setups.NAME] instead of the image header/default")
    p.add_argument("--focal-length", type=float, metavar="MM",
                   help="focal length with the chosen (or default) setup's sensor, e.g. with a reducer")
    p.add_argument("--list-setups", action="store_true", help="show the configured setups and exit")
    return p


def _setup_logging(v: int) -> None:
    logging.basicConfig(level=logging.DEBUG if v else logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stderr)


def _out(obj: object) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _client(cfg: GuidingConfig, port: int | None) -> Phd2Client:
    c = Phd2Client(cfg.phd2.host, port or cfg.phd2.port, cfg.phd2.timeout).connect()
    c._read(0.5)   # Version/AppState events arrive on connect
    return c


def cmd_status(c: Phd2Client) -> dict:
    cur = c.call("get_profile")
    return {"phd2_version": c.version, "state": c.state(), "profile": cur,
            "connected": c.call("get_connected"), "calibrated": c.call("get_calibrated")}


def selftest_indi(c: Phd2Client, seconds: float) -> dict:
    """PHD2 reaches INDI: connect to INDI's guide-camera + telescope simulators and receive frames."""
    c.select_profile(profile.INDI_SIM_ID)
    c.set_connected(True)
    mark = len(c.events)
    c.call("loop")
    c.collect(seconds, lambda ev: None)
    frames = [ev for ev in c.events[mark:] if ev.get("Event") == "LoopingExposures"]
    connected = c.call("get_connected")
    result = {"ok": bool(frames) and bool(connected), "mode": "indi", "frames": len(frames)}
    return _teardown(c, result)


def selftest(c: Phd2Client, cfg: GuidingConfig, seconds: float) -> dict:
    g = cfg.guide
    c.select_profile(profile.SIM_ID)
    c.set_connected(True)
    scale = arcsec_per_px(g.pixel_size_um, g.focal_length_mm)
    settling = GuideStats()
    # The point is that PHD2 calibrates and guides; whether the simulator's noise settles within the
    # configured tolerance in time is reported, not required.
    ev = c.guide(g.settle_pixels, g.settle_time_s, max(g.settle_timeout_s, 120), recalibrate=True,
                 stats=settling, check=False)
    settle = {"ok": int(ev.get("Status", 1)) == 0, "error": ev.get("Error"), "tolerance_px": g.settle_pixels,
              "while_settling": settling.summary(scale)}
    stats = GuideStats()
    c.collect(seconds, lambda ev: stats.add(ev) if ev.get("Event") == "GuideStep" else None)
    state = c.state()
    result = {"ok": state == "Guiding" and stats.steps > 0, "mode": "builtin", "state_while_guiding": state,
              "settle": settle, "stats": stats.summary(scale)}
    return _teardown(c, result)


def _teardown(c: Phd2Client, result: dict) -> dict:
    """Stop and disconnect; a teardown problem is reported but does not hide the test's result."""
    try:
        c.stop()
        c.set_connected(False)
    except AcaveGuideError as exc:
        log.warning("selftest teardown: %s", exc)
        result["teardown_error"] = str(exc)
    return result


def guide_main(argv: list[str] | None = None) -> int:
    args = guide_parser().parse_args(argv)
    _setup_logging(args.verbose)
    try:
        if args.cmd == "apply-gear":   # before load(): it may be what repairs guiding.toml
            from . import gearapply
            res = gearapply.apply_proposed(guiding=args.config)
            _out(res)
            return 0 if res.get("ok") else 1
        cfg = load(args.config)
        g = cfg.guide
        if args.cmd == "profile":
            sys.stdout.write(profile.render(g, args.current))
            return 0
        if args.cmd == "phd2-option":
            if phd2conf.OPTIONS[args.option][2] is int:
                auto = (round(g.focal_length_mm) if args.option == "focal_length_mm" else
                        profile.calibration_step_ms(g.focal_length_mm, g.pixel_size_um, g.guide_rate))
                val: bool | int = auto if args.state == "auto" else int(args.state)
            elif args.state in ("on", "off"):
                val = args.state == "on"
            else:
                raise ConfigError(f"{args.option} takes on or off")
            _out(phd2conf.set_option(args.option, val, args.file, args.profile_id, args.port or cfg.phd2.port))
            return 0
        with _client(cfg, args.port) as c:
            if args.cmd == "status":
                _out(cmd_status(c))
            elif args.cmd == "use":
                target = profile.PROFILES.get(args.name, args.name)
                _out({"selected": c.select_profile(target)})
            elif args.cmd == "connect":
                c.set_connected(True)
                _out({"connected": c.call("get_connected")})
            elif args.cmd == "disconnect":
                c.stop()
                c.set_connected(False)
                _out({"connected": c.call("get_connected")})
            elif args.cmd == "guide":
                _out({"settled": c.guide(g.settle_pixels, g.settle_time_s, g.settle_timeout_s, args.recalibrate)})
            elif args.cmd == "watch":
                stats = GuideStats()
                c.collect(args.seconds, lambda ev: stats.add(ev) if ev.get("Event") == "GuideStep" else None)
                _out({"state": c.state(), **stats.summary(arcsec_per_px(g.pixel_size_um, g.focal_length_mm))})
            elif args.cmd == "dither":
                _out({"settled": c.dither(args.pixels, g.settle_pixels, g.settle_time_s, g.settle_timeout_s,
                                          args.ra_only)})
            elif args.cmd == "stop":
                c.stop()
                _out({"state": c.state()})
            elif args.cmd == "selftest":
                res = selftest_indi(c, args.seconds) if args.mode == "indi" else selftest(c, cfg, args.seconds)
                _out(res)
                return 0 if res["ok"] else 5
        return 0
    except AcaveGuideError as exc:
        log.error("%s", exc)
        return exc.exit_code


def solve_main(argv: list[str] | None = None) -> int:
    args = solve_parser().parse_args(argv)
    _setup_logging(args.verbose)
    try:
        cfg = load(args.config)
        if args.list_setups:
            _out({"default": cfg.solver.setup,
                  "setups": {n: {**{k: v for k, v in vars(o).items() if v}, "fov_deg": round(o.fov() or 0, 3)}
                             for n, o in cfg.solver.setups.items()}})
            return 0
        if args.image is None:
            log.error("give an image to solve")
            return 2
        if (args.ra is None) != (args.dec is None):
            log.error("give both --ra and --dec, or neither (blind solve)")
            return 2
        sol = solve(cfg.solver, args.image, args.ra, args.dec, args.radius, fov=args.fov, setup=args.setup,
                    focal_length_mm=args.focal_length)
        _out(sol.as_dict())
        return 0
    except AcaveGuideError as exc:
        log.error("%s", exc)
        _out({"solved": False, "error": str(exc)})
        return exc.exit_code


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["solve"]:
        return solve_main(argv[1:])
    return guide_main(argv)
