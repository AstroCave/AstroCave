"""The phase 2 simulated indiserver plus a ZWO mount that moves.

Models what AstroCave's mount safety depends on, as INDI 2.2.5's lx200am5 behaves:
* GOTO (new EQUATORIAL_EOD_COORD): coordinates Busy while slewing, then Ok at the target; the
  mount tracks after a goto.
* TELESCOPE_PARK PARK=On is "go home" (Dec 90): Busy while moving, can be aborted. With
  ``patched=True`` (AstroCave's driver patch) it goes to the park position stored in the mount instead,
  and the driver defines ACAVE_PARK. ``patched="upstream"``: INDI master's driver (>= 790c53f) with
  AstroCave's patch that shows CUSTOM_PARK_POSITION; Park is direct with it on (``custom=False``: Park goes
  home). ``route="VIA_HOME"``/``"DIRECT"`` models the previous pin's MOUNT_PARK_ROUTE patch.
* TELESCOPE_PARK UNPARK only clears the flag. Motion is refused while the flag is set.
* TELESCOPE_MOTION_NS/WE move Dec/RA at the selected TELESCOPE_SLEW_RATE while On.
* TELESCOPE_ABORT_MOTION stops everything.
"""

from __future__ import annotations

import threading
import time

from acave_api import astro
from fake_indiserver import MOUNT, FakeIndiServer, P, _vec

SIDEREAL_DEG_S = 15.041 / 3600.0
RATES = ["0.25x", "0.5x", "1x", "2x", "4x", "8x", "20x", "60x", "720x", "1440x"]


START_HA_H = 3.0   # where the scope points at the start: 3 h west of the meridian (Dec 40 at lat 45: ~57 deg up)


class FakeMountServer(FakeIndiServer):
    def __init__(self, ra: float | None = None, dec: float = 40.0, lat: float = 45.0, lon: float = 290.0,
                 slew_s: float = 0.6, goto_lands_off_deg: float = 0.0, patched: bool | str = False, route: str = "",
                 custom: bool = True,
                 mount_park: tuple[float, float] | None = None,
                 pointing_error: tuple[float, float] = (0.0, 0.0), pier_follows_ha: bool = False,
                 status_raw: bool = False, swap_ns: bool = False) -> None:
        super().__init__("/dev/svbony-powerbox", "/dev/zwo-mount")
        if ra is None:
            # a fixed RA 3 h at Dec 40 was below the horizon from about 08:00 to 12:30 local time, and
            # park took its below-horizon (single-axis) way: park tests failed by the clock. The scope now
            # starts at the same hour angle (3 h west, well up) whenever the tests run.
            from datetime import datetime, timezone
            from acave_api.astro import lst_hours
            ra = (lst_hours(datetime.now(timezone.utc), lon) - START_HA_H) % 24
        self.swap_ns = swap_ns   # the Dec buttons the other way round (as on the other pier side): north lowers Dec
        # pier_follows_ha: after a slew the scope is on the west side of the pier (looking east) for targets
        # east of the meridian, else on the east side, as a German equatorial mount does
        self.pier_follows_ha, self.lon = pier_follows_ha, lon
        self.slew_s, self.goto_lands_off_deg = slew_s, goto_lands_off_deg
        self.patched = bool(patched) and route != "VIA_HOME" and (patched is True or custom)
        self.mount_park = mount_park or (ra, dec)
        # where the scope really points = reported + pointing_error (RA hours, Dec deg); a sync fixes it
        self.pointing_error = list(pointing_error)
        self.syncs: list[tuple[float, float]] = []
        m = self.world.devices[MOUNT]
        m["CONNECTION"].values = {"CONNECT": True, "DISCONNECT": False}
        m.update({
            "EQUATORIAL_EOD_COORD": P("Number", {"RA": ra, "DEC": dec}),
            "TELESCOPE_PARK": P("Switch", {"PARK": False, "UNPARK": True}, rule="OneOfMany"),
            "TELESCOPE_HOME": P("Switch", {"GO": False}, rule="AtMostOne"),
            "TELESCOPE_ABORT_MOTION": P("Switch", {"ABORT": False}, rule="AtMostOne"),
            "TELESCOPE_TRACK_STATE": P("Switch", {"TRACK_ON": False, "TRACK_OFF": True}, rule="OneOfMany"),
            "TELESCOPE_SLEW_RATE": P("Switch", {f"{i + 1}x": i == 9 for i in range(10)}, rule="OneOfMany"),
            "TELESCOPE_MOTION_NS": P("Switch", {"MOTION_NORTH": False, "MOTION_SOUTH": False}, rule="AtMostOne"),
            "TELESCOPE_MOTION_WE": P("Switch", {"MOTION_WEST": False, "MOTION_EAST": False}, rule="AtMostOne"),
            "TIME_UTC": P("Text", {"UTC": "2026-10-20T15:00:55", "OFFSET": "-5.00"}),
            "GEOGRAPHIC_COORD": P("Number", {"LAT": lat, "LONG": lon, "ELEV": 0.0}),
            "TELESCOPE_PIER_SIDE": P("Switch", {"PIER_WEST": False, "PIER_EAST": True}, perm="ro", rule="AtMostOne"),
            "ON_COORD_SET": P("Switch", {"TRACK": True, "SLEW": False, "SYNC": False}, rule="OneOfMany"),
            "GUIDE_RATE": P("Number", {"RATE": 0.5}),  # the ZWO driver reads the AM5's own guide rate
            # the ZWO driver's meridian settings, as on the AM3 here: no automatic flip, stop at the meridian
            "MERIDIAN_FLIP": P("Switch", {"INDI_ENABLED": False, "INDI_DISABLED": True}, rule="OneOfMany"),
            "POST_MERIDIAN_TRACK": P("Switch", {"TRACK": False, "STOP": True}, rule="OneOfMany"),
            "MERIDIAN_LIMIT": P("Number", {"LIMIT": 0.0}),
        })
        if patched == "upstream":
            m["CUSTOM_PARK_POSITION"] = P("Switch", {"SET": custom}, rule="AnyOfMany")
            if route:
                m["MOUNT_PARK_ROUTE"] = P("Switch", {"VIA_HOME": route == "VIA_HOME", "DIRECT": route == "DIRECT"},
                                          rule="OneOfMany")
        elif patched:
            m["ACAVE_PARK"] = P("Text", {"METHOD": "mount park position (:hP#)", "PARK_STATUS": "0#",
                                         "HOME_STATUS": "1#"}, perm="ro")
        if patched:   # Set Current Park (:Sp01#): "1" stored, "5" the mount wants homing first
            m["TELESCOPE_PARK_OPTION"] = P("Switch", {"PARK_CURRENT": False, "PARK_DEFAULT": False,
                                                      "PARK_WRITE_DATA": False, "PARK_PURGE_DATA": False}, rule="AtMostOne")
        self.sp01_reply = "1"
        # the ZWO driver's network way in (USB serial is the base fake's)
        m["DEVICE_ADDRESS"] = P("Text", {"ADDRESS": "192.168.4.1", "PORT": "4030"})
        if status_raw:  # AstroCave's 0002 patch: the mount's raw :GU# / :Gh# replies
            m["MOUNT_STATUS_RAW"] = P("Text", {"GU": "nNGCM000000990", "GH": "1"}, perm="ro")
        self.homed = 0
        self._last_report = 0.0
        self.frozen = False  # True: parked inside the mount, ignores motion commands (reports OK)
        self._motion: dict[str, float] = {}
        self._slew_gen = 0
        threading.Thread(target=self._tick, daemon=True).start()

    def _defs(self, dev: str) -> str:
        xml = super()._defs(dev)
        if dev == MOUNT:  # the slew rate elements carry labels, as in the real driver
            for i, lbl in enumerate(RATES):
                xml = xml.replace(f'<defSwitch name="{i + 1}x">', f'<defSwitch name="{i + 1}x" label="{lbl}">')
        return xml

    def mount(self, name: str) -> P:
        return self.world.devices[MOUNT][name]

    def _set(self, name: str) -> None:
        self._broadcast(_vec("set", MOUNT, name, self.mount(name)))

    def _handle(self, conn, tag, a, kids) -> None:
        if a.get("device") != MOUNT or a.get("name") not in self._MOTION_PROPS:
            super()._handle(conn, tag, a, kids)
            return
        name = a["name"]
        values = {k: (v == "On") if tag == "newSwitchVector" else (float(v) if tag == "newNumberVector" else v)
                  for k, v in kids}
        self.world.log.append((MOUNT, name, values))
        parked = self.mount("TELESCOPE_PARK").values["PARK"]
        ocs = self.world.devices[MOUNT].get("ON_COORD_SET")
        if name == "EQUATORIAL_EOD_COORD" and ocs is not None and ocs.values["SYNC"]:
            eod = self.mount(name)
            true_ra = eod.values["RA"] + self.pointing_error[0]
            true_dec = eod.values["DEC"] + self.pointing_error[1]
            eod.values = {"RA": values["RA"], "DEC": values["DEC"]}
            self.pointing_error = [true_ra - values["RA"], true_dec - values["DEC"]]
            self.syncs.append((values["RA"], values["DEC"]))
            eod.state = "Ok"
            return self._set(name)
        if name == "EQUATORIAL_EOD_COORD":
            if parked:
                return self._alert(name)
            self._slew_to(values["RA"], values["DEC"] + self.goto_lands_off_deg, track=True, kind="goto")
        elif name == "TELESCOPE_PARK":
            if values.get("PARK"):
                self.mount(name).values, self.mount(name).state = {"PARK": True, "UNPARK": False}, "Busy"
                self._set(name)
                if self.patched and self.mount("TELESCOPE_TRACK_STATE").values["TRACK_ON"]:
                    pass  # like the AM3: :hP# is ignored while tracking (the driver still says "parking")
                elif self.patched:
                    self._slew_to(*self.mount_park, track=False, kind="park")
                else:
                    self.homed += 1
                    self._slew_to(self.mount("EQUATORIAL_EOD_COORD").values["RA"], 90.0, track=False, kind="park")
            else:
                self.mount(name).values, self.mount(name).state = {"PARK": False, "UNPARK": True}, "Ok"
                self._set(name)
        elif name == "TELESCOPE_PARK_OPTION":
            opt = self.mount(name)
            if values.get("PARK_CURRENT"):
                if self.sp01_reply == "1":
                    eod = self.mount("EQUATORIAL_EOD_COORD").values
                    self.mount_park = (eod["RA"], eod["DEC"])
                    opt.state = "Ok"
                else:
                    opt.state = "Alert"
            opt.values = {k: False for k in opt.values}   # INDI resets the option switches
            self._set(name)
        elif name == "TELESCOPE_ABORT_MOTION":
            self._slew_gen += 1
            self._motion.clear()
            eod = self.mount("EQUATORIAL_EOD_COORD")
            eod.state = "Ok"
            self._set("EQUATORIAL_EOD_COORD")
            park = self.mount("TELESCOPE_PARK")
            if park.state == "Busy":
                park.values, park.state = {"PARK": False, "UNPARK": True}, "Alert"
                self._set("TELESCOPE_PARK")
            self.mount(name).state = "Ok"
            self._set(name)
        elif name in ("TELESCOPE_MOTION_NS", "TELESCOPE_MOTION_WE"):
            if parked:
                return self._alert(name)
            p = self.mount(name)
            p.values = {k: bool(values.get(k, False)) for k in p.values}
            p.state = "Busy" if any(p.values.values()) else "Idle"
            for k, on in p.values.items():
                if on:
                    self._motion[k] = time.monotonic()
                else:
                    self._motion.pop(k, None)
            self._set(name)
        elif name == "TELESCOPE_HOME":
            if parked:   # the ZWO driver says "Cannot home while parked"
                return self._alert(name)
            if getattr(self, "app_parked", False):   # parked from the mount maker's app: Home accepted, never done
                self.mount(name).values, self.mount(name).state = {"GO": True}, "Busy"
                return self._set(name)
            self.homed += 1
            # stale_home_ok: the driver's HOME stays "Ok" from an earlier Home while the mount moves
            self.mount(name).values, self.mount(name).state = {"GO": True}, ("Ok" if getattr(self, "stale_home_ok", False) else "Busy")
            self._set(name)
            self._slew_to(self.mount("EQUATORIAL_EOD_COORD").values["RA"], 90.0, track=False, kind="home")
        else:  # TRACK_STATE, SLEW_RATE
            p = self.mount(name)
            on = next(k for k, v in values.items() if v)
            p.values, p.state = {k: k == on for k in p.values}, "Ok"
            self._set(name)

    _MOTION_PROPS = {"EQUATORIAL_EOD_COORD", "TELESCOPE_PARK", "TELESCOPE_ABORT_MOTION", "TELESCOPE_MOTION_NS",
                     "TELESCOPE_MOTION_WE", "TELESCOPE_HOME", "TELESCOPE_TRACK_STATE", "TELESCOPE_SLEW_RATE",
                     "TELESCOPE_PARK_OPTION"}

    def _alert(self, name: str) -> None:
        self.mount(name).state = "Alert"
        self._set(name)

    def _slew_to(self, ra: float, dec: float, track: bool, kind: str) -> None:
        self._slew_gen += 1
        gen = self._slew_gen
        eod = self.mount("EQUATORIAL_EOD_COORD")
        eod.state = "Busy"
        self._set("EQUATORIAL_EOD_COORD")

        def finish() -> None:
            time.sleep(self.slew_s)
            with self.lock:
                if gen != self._slew_gen:
                    return  # aborted or superseded
                eod.values, eod.state = {"RA": ra % 24, "DEC": dec}, "Ok"
                self._over_pole = False   # a slew leaves the telescope on the side the mount chose
                self._set("EQUATORIAL_EOD_COORD")
                if self.pier_follows_ha and kind == "goto":
                    east = astro.hour_angle(astro.now(), self.lon, ra % 24) < 0
                    ps = self.mount("TELESCOPE_PIER_SIDE")
                    ps.values = {"PIER_WEST": east, "PIER_EAST": not east}
                    self._set("TELESCOPE_PIER_SIDE")
                ts = self.mount("TELESCOPE_TRACK_STATE")
                ts.values = {"TRACK_ON": track, "TRACK_OFF": not track}
                self._set("TELESCOPE_TRACK_STATE")
                if kind == "park":
                    park = self.mount("TELESCOPE_PARK")
                    park.state = "Ok"
                    self._set("TELESCOPE_PARK")
                if kind == "home":
                    home = self.mount("TELESCOPE_HOME")
                    home.values, home.state = {"GO": False}, "Ok"
                    self._set("TELESCOPE_HOME")

        threading.Thread(target=finish, daemon=True).start()

    def _tick(self) -> None:
        last = time.monotonic()
        while True:
            time.sleep(0.05)
            now = time.monotonic()
            dt, last = now - last, now
            with self.lock:
                eod = self.mount("EQUATORIAL_EOD_COORD")
                if not self.mount("TELESCOPE_TRACK_STATE").values["TRACK_ON"] and eod.state != "Busy":
                    # not tracking: the axes hold still, so RA advances with sidereal time
                    eod.values["RA"] = (eod.values["RA"] + dt * 1.00273791 / 3600.0) % 24
                    if now - self._last_report > 0.5:  # a real driver reports about once a second
                        self._last_report = now
                        self._set("EQUATORIAL_EOD_COORD")
                if not self._motion or self.frozen:
                    continue
                rate = next(i for i, (k, v) in enumerate(self.mount("TELESCOPE_SLEW_RATE").values.items()) if v)
                mult = float(RATES[rate].rstrip("x"))
                eod = self.mount("EQUATORIAL_EOD_COORD")
                step = SIDEREAL_DEG_S * mult * dt
                # the Dec axis as a mechanism: one angle that the two buttons turn opposite ways; past the pole the
                # telescope comes down the other side (Dec falls again, the hour angle turned half round), and the
                # other button brings it back the way it came
                up, down = ("MOTION_SOUTH", "MOTION_NORTH") if self.swap_ns else ("MOTION_NORTH", "MOTION_SOUTH")
                turn = (step if up in self._motion else 0.0) - (step if down in self._motion else 0.0)
                if turn:
                    over = getattr(self, "_over_pole", False)
                    m = (180.0 - eod.values["DEC"] if over else eod.values["DEC"]) + turn   # the axis angle
                    now_over = m > 90.0
                    if now_over != over:
                        eod.values["RA"] = (eod.values["RA"] + 12.0) % 24
                    self._over_pole = now_over
                    eod.values["DEC"] = 180.0 - m if now_over else m
                if "MOTION_WEST" in self._motion:
                    eod.values["RA"] = (eod.values["RA"] - step / 15) % 24
                if "MOTION_EAST" in self._motion:
                    eod.values["RA"] = (eod.values["RA"] + step / 15) % 24
                self._set("EQUATORIAL_EOD_COORD")

    def motion_active(self) -> bool:
        with self.lock:
            return bool(self._motion)
