"""GPS from gpsd: fixes, staleness, and the stream reader."""

from __future__ import annotations

import socket
import threading
import unittest

import _path  # noqa: F401
from acave_api.gps import GpsService
from helpers import wait


class GpsTests(unittest.TestCase):
    def test_fix_from_tpv(self):
        g = GpsService()
        self.assertIsNone(g.position())
        g.handle(b'{"class":"TPV","mode":1}')                          # no fix yet
        self.assertIsNone(g.position())
        g.handle(b'{"class":"TPV","mode":3,"lat":46.0,"lon":-68.0,"altMSL":120.5,"time":"2026-10-21T22:00:00Z"}')
        self.assertEqual(g.position(), (46.0, -68.0))
        st = g.status()
        self.assertTrue(st["has_fix"])
        self.assertEqual(st["fix"]["alt_m"], 120.5)
        self.assertIsNone(g.height_m())                                 # no altHAE in that fix
        g.handle(b'{"class":"TPV","mode":3,"lat":46.0,"lon":-68.0,"altHAE":98.0}')
        self.assertEqual(g.height_m(), 98.0)
        g.handle(b'{"class":"TPV","mode":2,"lat":46.0,"lon":-68.0,"altHAE":98.0}')
        self.assertIsNone(g.height_m())                                 # 2D fix: no trustworthy height
        g.fix["at"] -= 3600                                             # an hour old: not trusted
        self.assertIsNone(g.position())
        g.handle("not json")
        g.handle('{"class":"DEVICES","devices":[{"path":"/dev/ttyACM0"}]}')
        self.assertEqual(g.status()["devices"], ["/dev/ttyACM0"])

    def test_satellite_counts_from_sky(self):
        g = GpsService()
        self.assertIsNone(g.status()["satellites"])
        g.handle(b'{"class":"SKY","satellites":[{"PRN":9,"used":true},{"PRN":12,"used":false},{"PRN":17,"used":true}]}')
        self.assertEqual(g.status()["satellites"], {"seen": 3, "used": 2})
        g.handle(b'{"class":"SKY","nSat":11,"uSat":7}')                  # counts only (newer gpsd)
        self.assertEqual(g.status()["satellites"], {"seen": 11, "used": 7})
        g.handle(b'{"class":"SKY","hdop":1.2}')                         # no satellite data: keeps the last
        self.assertEqual(g.status()["satellites"], {"seen": 11, "used": 7})
        g.sats["at"] -= 120                                              # stale
        self.assertIsNone(g.status()["satellites"])

    def test_every_satellite_precision_and_receiver(self):
        g = GpsService()
        g.handle(b'{"class":"DEVICE","path":"/dev/ttyACM0","driver":"u-blox","subtype":"SW 1.00 (59842),HW 00070000",'
                 b'"bps":9600,"cycle":1.0}')
        g.handle(b'{"class":"SKY","hdop":1.4,"vdop":2.1,"pdop":2.5,"satellites":['
                 b'{"PRN":9,"gnssid":0,"el":61,"az":120,"ss":38,"used":true},'
                 b'{"PRN":70,"gnssid":6,"el":12,"az":300,"ss":19,"used":false}]}')
        g.handle(b'{"class":"TPV","mode":3,"lat":45.5,"lon":-73.6,"altMSL":40.0,"eph":4.2,"epv":7.9,"ept":0.005,'
                 b'"time":"2026-10-26T02:00:00Z"}')
        g._chrony = (1e18, {"reference": "x", "sources": []})                 # noqa: SLF001 - not run here
        st = g.status(detail=True)
        self.assertEqual(st["dops"], {"hdop": 1.4, "vdop": 2.1, "pdop": 2.5})
        self.assertEqual([(s["system"], s["prn"], s["used"]) for s in st["sky"]], [("GPS", 9, True), ("GLONASS", 70, False)])
        self.assertEqual((st["fix"]["eph"], st["fix"]["epv"]), (4.2, 7.9))
        self.assertEqual(st["receiver"]["driver"], "u-blox")
        self.assertEqual(st["first_fix_utc"], "2026-10-26T02:00:00Z")
        self.assertNotIn("sky", g.status())                                  # the live status stays small

    def test_chrony_time_sync(self):
        import subprocess
        from unittest import mock
        out = {"tracking": "C6B28AC3,198.51.100.7,3,1792980920.3,0.000836625,-0.0007,0.000523806,13.6,-0.02,0.38,"
                           "0.1004,0.0021,1036.8,Normal",
               "sources": "#,-,GPS,0,3,377,11,-0.050586004,-0.050586004,0.250000000\n"
                          "^,*,198.51.100.7,2,10,377,612,-0.003155509,-0.003951341,0.050291173"}
        run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, out[cmd[-1]], "")  # noqa: E731
        with mock.patch("shutil.which", return_value="/usr/bin/chronyc"), mock.patch("subprocess.run", run):
            t = GpsService().chrony()
        self.assertEqual((t["stratum"], t["offset_ms"], t["leap"]), (3, 0.837, "Normal"))
        self.assertEqual([(s["name"], s["state"], s["offset_ms"]) for s in t["sources"]],
                         [("GPS", "-", -50.586), ("198.51.100.7", "*", -3.156)])

    def test_reads_the_gpsd_stream(self):
        a, b = socket.socketpair()
        got = []

        def gpsd():
            got.append(b.recv(100))                                     # the ?WATCH request
            b.sendall(b'{"class":"VERSION"}\n{"class":"TPV","mode":2,"lat":1.5,')
            b.sendall(b'"lon":2.5}\n')

        threading.Thread(target=gpsd, daemon=True).start()
        g = GpsService(connect=lambda: a).start()
        try:
            wait(lambda: g.position() == (1.5, 2.5), what="a fix from the stream")
            self.assertIn(b"WATCH", got[0])
        finally:
            g.stop()
            b.close()


if __name__ == "__main__":
    unittest.main()
