"""acave-api: run the service (python3 -m acave_api)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from acave_devices.errors import AcaveError

from . import config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="acave-api", description=__doc__)
    ap.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    ap.add_argument("--devices-config", type=Path)
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--check", action="store_true", help="validate the configuration and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        cfg = config.load(args.config, args.devices_config)
    except AcaveError as exc:
        print(f"acave-api: {exc}", file=sys.stderr)
        return exc.exit_code
    if args.check:
        print(f"ok: {args.config} (devices: {cfg.devices_config}), state in {cfg.state_dir}")
        return 0
    import uvicorn  # noqa: PLC0415 - only needed to serve

    from .app import create_app  # noqa: PLC0415
    from .camera import CameraService  # noqa: PLC0415
    from .guide import GuideService  # noqa: PLC0415
    from .dew import DewService  # noqa: PLC0415
    from .health import HealthService, PiPower  # noqa: PLC0415
    from .hub import DeviceHub  # noqa: PLC0415
    from .mount import MountService  # noqa: PLC0415

    ind = cfg.devices.indi
    hub = DeviceHub(ind.host, ind.port, ind.timeout)
    mount = MountService(hub, cfg)
    dew = DewService(hub, cfg)
    health = HealthService(hub, cfg)
    camera = CameraService(hub, cfg)  # registers its watcher before the hub starts
    guide = GuideService(cfg, port=cfg.guide.port)
    from .guidelog import GuideLogs  # noqa: PLC0415

    guide.logs = GuideLogs(Path.home() / "PHD2", cfg.state_dir)  # PHD2 runs with the same home folder
    health.checks.append(("phd2", guide.health_problem))
    from .gps import GpsService  # noqa: PLC0415

    gps = GpsService().start()  # reads gpsd if a GPS receiver is attached; harmless without one
    health.checks.append(("pi_power", PiPower()))
    from . import storage  # noqa: PLC0415

    health.checks.append(("drive", lambda: storage.problem(Path(cfg.data_dir))))   # a USB stick that dropped off
    hub.start()
    dew.start()
    health.start()
    guide.start()
    try:
        app = create_app(cfg, hub, mount, dew, health, camera, guide, gps)
        host = args.host or cfg.server.host
        servers = [uvicorn.Server(uvicorn.Config(app, host=host, port=args.port or cfg.server.port, log_level="info",
                                                 access_log=False))]
        tls = Path(cfg.server.tls_dir)
        if cfg.server.https_port and (tls / "server.crt").is_file() and (tls / "server.key").is_file():
            # the same app over https (the Pi's own certificate, acave-tls); http stays for devices without it
            servers.append(uvicorn.Server(uvicorn.Config(app, host=host, port=cfg.server.https_port, log_level="info",
                                                         access_log=False, ssl_certfile=str(tls / "server.crt"),
                                                         ssl_keyfile=str(tls / "server.key"),
                                                         lifespan="off")))  # the app starts/stops once (http)
        elif cfg.server.https_port:
            logging.getLogger("acave_api").warning("https off: no certificate in %s (sudo acave-tls ensure)", tls)
        if len(servers) == 1:
            servers[0].run()
        else:
            import asyncio  # noqa: PLC0415
            import contextlib  # noqa: PLC0415
            import signal  # noqa: PLC0415

            for srv in servers:   # one stop signal stops both (each would otherwise take the handler for itself)
                srv.install_signal_handlers = lambda: None                     # uvicorn < 0.29
                srv.capture_signals = contextlib.nullcontext                   # uvicorn >= 0.29

            async def serve_all() -> None:
                loop = asyncio.get_running_loop()
                for sig in (signal.SIGINT, signal.SIGTERM):
                    loop.add_signal_handler(sig, lambda: [setattr(srv, "should_exit", True) for srv in servers])
                await asyncio.gather(*(srv.serve() for srv in servers))
            asyncio.run(serve_all())
    finally:
        guide.stop()
        health.stop()
        dew.stop()
        hub.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
