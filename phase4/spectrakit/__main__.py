"""spectrakit from a command line: JSON out, one decision per call, for hosts in other languages (a sequencer
plugin can run these and act on the answer). Exit status 0 with JSON on stdout; 2 with {"error"} on failure.

    python -m spectrakit measure FRAME [--expect X Y --radius PX]
    python -m spectrakit exposure FRAME --seconds S [--expect X Y --radius PX]
    python -m spectrakit aim --star RA_H DEC --want X Y --centre X Y --scale ARCSEC_PX --rotation DEG --axes S P F
    python -m spectrakit learn --star RA_H DEC --solved RA_H DEC SCALE ROT --centre X Y --seen X Y
    python -m spectrakit goal --shape H W --direction D --slope S --margin PX [--reach PX]
    python -m spectrakit reference --lat LAT --lon LON [--target-alt DEG] [--min-alt DEG]
    python -m spectrakit stack FRAME... [--seed X Y]
"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__, capture, engine, reference


def _frame(path):
    a, h, ceiling = engine.read(path)
    return a, h, ceiling


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="spectrakit", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure"); m.add_argument("frame"); m.add_argument("--expect", nargs=2, type=float)
    m.add_argument("--radius", type=float)
    e = sub.add_parser("exposure"); e.add_argument("frame"); e.add_argument("--seconds", type=float, required=True)
    e.add_argument("--expect", nargs=2, type=float); e.add_argument("--radius", type=float)
    a = sub.add_parser("aim")
    for k, n in (("--star", 2), ("--want", 2), ("--centre", 2), ("--axes", 3)):
        a.add_argument(k, nargs=n, type=float, required=True)
    a.add_argument("--scale", type=float, required=True); a.add_argument("--rotation", type=float, required=True)
    le = sub.add_parser("learn")
    for k, n in (("--star", 2), ("--solved", 4), ("--centre", 2), ("--seen", 2)):
        le.add_argument(k, nargs=n, type=float, required=True)
    g = sub.add_parser("goal"); g.add_argument("--shape", nargs=2, type=float, required=True)
    g.add_argument("--direction", type=int, required=True); g.add_argument("--slope", type=float, required=True)
    g.add_argument("--margin", type=float, default=capture.EDGE_PX); g.add_argument("--reach", type=float)
    r = sub.add_parser("reference"); r.add_argument("--lat", type=float, required=True)
    r.add_argument("--lon", type=float, required=True); r.add_argument("--target-alt", type=float)
    r.add_argument("--min-alt", type=float, default=30.0)
    s = sub.add_parser("stack"); s.add_argument("frames", nargs="+"); s.add_argument("--seed", nargs=2, type=float)
    args = p.parse_args(argv)
    try:
        if args.cmd == "measure":
            out = capture.measure(*_frame(args.frame), args.expect, args.radius)
        elif args.cmd == "exposure":
            try:
                meas = capture.measure(*_frame(args.frame), args.expect, args.radius)
            except capture.NoSpectrum:
                meas = None
            sec, why = capture.next_exposure(meas, args.seconds)
            out = {"seconds": sec, "right": sec == args.seconds, "why": why, "measure": meas}
        elif args.cmd == "aim":
            ra, dec = capture.aim_for(args.star, args.want, args.centre, args.scale, args.rotation,
                                      tuple(int(x) for x in args.axes))
            out = {"ra_hours": ra, "dec_deg": dec}
        elif args.cmd == "learn":
            sv = dict(zip(("ra_hours", "dec_deg", "scale_arcsec_px", "rotation_deg"), args.solved))
            cand, miss = capture.learn_mapping(args.star, sv, args.centre, args.seen)
            out = {"axes": list(cand), "miss_px": round(miss, 1)}
        elif args.cmd == "goal":
            out = {"star_px": capture.goal(args.shape, args.direction, args.slope, args.margin, args.reach)}
        elif args.cmd == "reference":
            out = reference.choose(args.lat, args.lon, args.target_alt, min_alt=args.min_alt)
        else:
            a0, h0, _ = _frame(args.frames[0])
            opts = engine.auto_settings(a0, h0)
            out, _chart = engine.stack(args.frames, args.seed or opts["seed"], opts)
    except Exception as exc:  # noqa: BLE001 - reported as JSON for the calling program
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps(out, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
