"""Mount control with AstroCave's own park.

Why not INDI's park: in INDI 2.2.5 the ZWO AM3/AM5/AM7 driver (lx200am5) implements Park as
"go home" (`:hC#`, counterweight down, pointing at the pole), cannot store a park position, and
its parked flag is only a remembered setting. Under a roll-off roof home can hit the roof frame.

Newer INDI (master from commit 790c53f) parks straight to the custom park position stored in
the mount when its custom park switch is on, and goes *home* when it is off. Upstream keeps that switch
hidden; AstroCave's patch (phase2/patches/indi) only defines it, so AstroCave can see where Park will go. The
driver's park is used only when it cannot go home: CUSTOM_PARK_POSITION on, and no MOUNT_PARK_ROUTE
left at "via home" (AstroCave's patch for the previous pin had that choice; its 2.2.5 patch announced itself
with ACAVE_PARK). ``park_method``:
* "mount" (auto with such a driver): ask the mount to park, wait until it stops, then check
  its position against AstroCave's saved reference position (if one is saved);
* "acave" (auto otherwise): AstroCave's own park, below.

In both cases AstroCave:
* stores a park position itself (hour angle, declination and pier side, saved from where the
  mount physically is), in ``<state_dir>/mount-park.json``, one per mount (driver device name plus
  the model the mount reports, e.g. "ZWO AM5/AM3"), so two rigs sharing a Pi each keep their own;
* parks by slewing to that position, stopping tracking, and only reports *parked* after the
  mount's reported position matches it (within ``park_tolerance_deg``, same pier side);
* never sends HOME unless ``home_is_safe = true``, and stops the mount (ABORT) if any other
  INDI client starts home, or the park of an *unpatched* driver (which is home);
* sets the mount's clock and UTC offset from the Pi on connect (hour angles depend on it);
* keeps manual moves small: a capped duration at a capped rate, with a watchdog that stops
  motion even if the caller disappears.
"""

from __future__ import annotations

import json
from pathlib import Path
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import field, asdict, dataclass
from datetime import datetime, timedelta, timezone

from acave_devices.errors import ConfigError, DeviceError
from acave_devices.indi import IndiClient

from . import astro
from .config import ApiConfig
from .hub import DeviceHub

log = logging.getLogger(__name__)
GEO_BELT_NEAR_DEG = 2.0   # a field this close to the geostationary belt catches its trails


def driver_park_is_safe(get) -> bool:
    """Whether the ZWO driver's Park goes straight to the mount park position (never through home).

    ``get(name)`` returns an INDI property (with ``.values``) or None.
    """
    if get("ACAVE_PARK") is not None:  # AstroCave's patch for INDI 2.2.5
        return True
    custom, route = get("CUSTOM_PARK_POSITION"), get("MOUNT_PARK_ROUTE")
    if not (custom and custom.values.get("SET")):
        return False  # custom park off (or not visible): the driver's Park goes home
    return route is None or bool(route.values.get("DIRECT"))  # INDI >= 790c53f has no route: always direct
UNCLAIMED_MATCH_DEG = 5.0  # an old park reference is this mount's only if it is parked within this of it
FAST_NUDGE_X = 60.0  # manual moves faster than this (720x, 1440x) are checked against the Sun limit first
DIRECTIONS = {"north": ("TELESCOPE_MOTION_NS", "MOTION_NORTH"), "south": ("TELESCOPE_MOTION_NS", "MOTION_SOUTH"),
              "west": ("TELESCOPE_MOTION_WE", "MOTION_WEST"), "east": ("TELESCOPE_MOTION_WE", "MOTION_EAST")}
PARK_FAR_S = 20.0   # a reading far from the park must last this long before "parked" is cleared
PARK_NEAR_DEG = 3.0  # within this of the park position (or at home): Park goes straight there; anywhere else: by Home
HOME_DEC_DEG = 85.0  # after Home the mount must say it points this close to the pole (else it is lost: stop)
PARK_AXIS_RATE, PARK_FINE_RATE = "720x", "60x"   # the single-axis way to a park below the horizon
# the long part at the mount's fastest rate when it has one (small slow steps made the park too slow), then 720x to within a degree, then 60x; the same end accuracy and checks
PARK_FAST_RATE = "1440x"
POS_LOST_DEG = 3.0  # a mount that comes back this far from where it last was has lost its position
POS_SAVE_DEG = 0.25  # where the mount points is written down when it has moved this far (a tracking mount: ~1 min)
POS_SETTLE_S = 3.0   # after (re)connecting, the driver has read the mount by now
# the driver's link to the mount can break while INDI still says "connected" (e.g. a network cable unplugged);
# each minute it said these, and its last RA stood still, so the hour angle ran on with the clock
STALE_WORDS = ("Error reading RA/DEC", "Broken pipe", "Write Error", "Read Error", "Connection reset")
STALE_S = 150.0   # a complaint this recent (and after the latest connect): the position is not being read
PARK_MIN_ALT_DEG = -5.0  # a park position picked on the sky map: as low as this (the Go To limit does not apply)


@dataclass
class ParkPosition:
    ha_hours: float
    dec_deg: float
    pier_side: str  # PIER_EAST | PIER_WEST | ""
    alt_deg: float
    az_deg: float
    saved_utc: str
    # which way the RA axis turned from Home ("east"/"west") on the way to a verified park. From
    # Home the two north-low poses (scope east or west of the pier, the same sky point) differ only by this way
    ra_turn: str = ""


class _OneHolderLock:
    """The one-motion-at-a-time lock. A Home's thread can stop hearing from the driver and hold the
    lock for a long time (every other request is then refused "the mount is busy (home)"). The watchdog in status() may now release
    it; a late release from the stuck thread is then ignored instead of raising."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        try:
            self._lock.release()
        except RuntimeError:
            pass

    def locked(self) -> bool:
        return self._lock.locked()


STUCK_EXTRA_S = 120.0   # an operation past its own time limit by this much is stuck (its thread stopped answering)


@dataclass
class Operation:
    name: str = ""
    state: str = "idle"  # idle | running | done | failed | cancelled
    step: str = ""
    error: str = ""
    started_utc: str = ""
    finished_utc: str = ""
    # a park timed from the press, by the scope's own moves: each phase's seconds and bursts
    timing: list = field(default_factory=list)



def _offset_differs(value) -> bool:
    """Whether a mount's UTC offset (hours, as the driver shows it) is not the Pi's own."""
    try:
        off = float(value)
    except (TypeError, ValueError):
        return False
    local = (datetime.now().astimezone().utcoffset() or timedelta(0)).total_seconds() / 3600.0
    return abs(off - local) > 0.01

HOME_START_S = 20.0   # a mount that has not started for Home after this, and says it is parked, is not going to


def decode_status(gu: str) -> dict:
    """A ZWO mount's own status reply (:GU#, published raw by AstroCave's lx200am5 patch).

    Letters, then digits, e.g. ``nNHGCM040400880``: n = not tracking, N = not slewing (absent while moving, and on
    some firmware while parked), H = at home, G = equatorial (Z = alt-az), s/S = a motor stalled. The last digit is
    the mount's state (1 tracking, 0 idle, 5 parked: seen at park; 2 also seen, unconfirmed). C and
    M are always present on firmware 1.8.8; their meaning is unknown (asked of ZWO)."""
    raw = str(gu or "")
    n = 0
    while n < len(raw) and raw[n].isalpha():  # the flags: the leading letters ("0b8000992" later is a field)
        n += 1
    letters, last = raw[:n], raw[-1:] if raw[-1:].isdigit() and len(raw) > n else ""
    return {"raw": raw, "tracking": ("n" not in letters) if raw else None, "at_home": "H" in letters,
            "stalled": "s" in letters or "S" in letters,
            "mode": "equatorial" if "G" in letters else "alt-az" if "Z" in letters else "",
            "state": {"0": "idle", "1": "tracking", "5": "parked"}.get(last, f"state {last}" if last else "")}


class MountService:
    def __init__(self, hub: DeviceHub, cfg: ApiConfig, clock: Callable[[], datetime] = astro.now,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.hub, self.cfg, self.mcfg = hub, cfg, cfg.mount
        self.clock, self.sleep = clock, sleep
        self.state_file = cfg.state_dir / "mount-park.json"
        self.park_pos: ParkPosition | None = None
        self.parked = False
        self.roof_block: Callable[[], str] | None = None  # why the roof forbids a Go To now ("" = it does not)
        # safety-critical: why the roof forbids ANY motion
        # now (moving, stopped part-way, fault): unpark, park, home, nudge, Go To, tracking on
        self.motion_block: Callable[[], str] | None = None
        # other jobs that forbid ANY mount motion while they run, e.g. flats with a light panel sitting on the scope
        # (flats.py); each returns why
        self.motion_locks: list[Callable[[], str]] = []
        # the mount's own network link (mountlink.py), set by the app: its park state and the
        # ZWO app's own Unpark (":Spu#") when the driver's Unpark leaves the mount parked
        self._switch_lock = threading.Lock()   # one USB / network switch at a time
        self.switching = False
        self.switched_at = 0.0
        self.link_parked: Callable[[], bool | None] | None = None
        self.link_release: Callable[[], bool] | None = None
        self.before_slew: list[Callable[[str], None]] = []  # told before every Go To moves the mount (guiding stops)
        self.mount_key = ""  # whose park reference park_pos/parked are ("" until a mount has been identified)
        self._refs: dict[str, dict] = {}  # mount key -> {"position": ..., "parked": ...}
        self._unclaimed: dict | None = None  # a reference saved before AstroCave told mounts apart
        self._connected_since = 0.0
        self.options_file = cfg.state_dir / "mount-options.json"
        self.options = {"custom_park": True}  # the user's choices (Mount panel)
        self._custom_done = ""  # connection episode in which the driver's custom park was checked
        self._load()
        self._load_options()
        self.op = Operation()
        self.alarms: list[dict] = []
        self.stall: dict | None = None  # the mount reported a stalled motor: motion refused until a person clears it
        self._stall_seen = False
        self._cancel = threading.Event()
        self._busy = _OneHolderLock()  # one motion operation at a time (see _OneHolderLock)
        self._time_synced_for: str = ""  # mount connection episode the clock was set for
        self._time_sync_error = ""
        self._time_reset_try = 0.0
        self._guard_tripped: set[str] = set()
        self._guard_seen: dict[str, str] = {}  # guarded property -> the connection it was first looked at in
        self._acave_homing = False  # AstroCave's own Home (confirmed by the user) is not stopped by the guard
        self._motion_deadline = 0.0
        # a mount that loses power with the scope away from home comes back believing it is at home (as ZWO mounts
        # do); a Go To sent from there can drive the scope into the mount. The mount maker's own software asks for
        # Home first after that. So the last position of each mount is kept, and a mount that comes
        # back somewhere else is refused every Go To and park until it is homed or a person has checked it.
        self.pos_file = cfg.state_dir / "mount-last-position.json"
        self.position_lost: dict | None = None
        # after ANY reconnection of the mount (USB dropped, a
        # driver restart) it is homed before it goes anywhere: Go To refused, Park goes by Home, until then
        self.reconnected: dict | None = None
        self.connected_at = 0.0   # wall clock of the latest (re)connection: directions learned before it are stale
        self._episodes = 0
        self._last_pos: dict[str, dict] = self._load_last_pos()
        self._pos_checked_for = ""
        self._lost_from: tuple[float, float] | None = None
        self._lost_moved = False
        self.horizon_alt: Callable[[float], float] | None = None  # local horizon (trees, buildings) by azimuth
        self.sun_ok: Callable[[], bool] = lambda: False  # solar mode is on (solar.py): the Sun limit is lifted
        self.last_goto: dict | None = None  # {"ra_hours", "dec_deg", "label"} (equinox of date) of the last goto
        self.pointing_miss: dict | None = None   # the last Go To that ended > 1 deg off
        self.home_utc = ""   # when AstroCave last homed the mount (a Home drops the sync)
        # when the mount last lost its sync: any Home (also Park's way by Home) and any Park.
        # Kept on disk: home_utc is set only by the Home button and lives in memory (an install or restart clears
        # it; Park never sets it), so the Sun offset could be skipped after a park
        self.sync_file = cfg.state_dir / "mount-sync-lost.json"
        self.sync_lost_utc = self._load_sync_lost()
        self.stopped_elsewhere_after_s, self.stopped_elsewhere_still_s = 30.0, 10.0
        hub.watch(self._watch)

    # ---------------------------------------------------------------- state
    def _load(self) -> None:
        try:
            data = json.loads(self.state_file.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.error("ignoring unreadable %s: %s", self.state_file, exc)
            return
        if "mounts" in data:
            self._refs = {k: v for k, v in data["mounts"].items() if isinstance(v, dict)}
            self._unclaimed = data.get("unclaimed")
            self._use(data.get("current", ""))
        elif data.get("position"):  # the old single-mount file: claimed by the first mount that matches it
            self._unclaimed = {"position": data["position"], "parked": bool(data.get("parked"))}

    def _load_sync_lost(self) -> str:
        try:
            return str(json.loads(self.sync_file.read_text()).get("utc") or "")
        except (OSError, ValueError, AttributeError):
            pass
        # never recorded (the first start with this): a parked mount has lost any sync it had
        return self._utc() if self.parked else ""

    def _sync_lost(self, why: str) -> None:
        """The mount's sync is gone (a Home or a Park on the AM3/AM5): the Sun's kept offset applies again."""
        self.sync_lost_utc = self._utc()
        try:
            self.sync_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.sync_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"utc": self.sync_lost_utc, "why": why}) + "\n")
            os.replace(tmp, self.sync_file)
        except OSError as exc:
            log.error("could not write %s: %s", self.sync_file, exc)

    def _load_last_pos(self) -> dict[str, dict]:
        try:
            data = json.loads(self.pos_file.read_text())
            return {k: v for k, v in data.items() if isinstance(v, dict)}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            log.error("ignoring unreadable %s: %s", self.pos_file, exc)
            return {}

    def _save_last_pos(self) -> None:
        try:
            self.pos_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.pos_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._last_pos, indent=1) + "\n")
            os.replace(tmp, self.pos_file)
        except OSError as exc:
            log.error("could not write %s: %s", self.pos_file, exc)

    def _check_position(self, c: IndiClient, dev: str, episode: str) -> None:
        """Hub thread: on each new connection, compare where the mount says it points with where it last pointed
        (hour angle and Dec: a mount standing still keeps them); then keep the last position written down."""
        if time.monotonic() - self._connected_since < POS_SETTLE_S:
            return
        eod, geo = c.get(dev, "EQUATORIAL_EOD_COORD"), c.get(dev, "GEOGRAPHIC_COORD")
        try:
            ra, dec, lon = float(eod.values["RA"]), float(eod.values["DEC"]), float(geo.values["LONG"])
        except (AttributeError, KeyError, TypeError, ValueError):
            return
        if math.isnan(ra) or math.isnan(dec) or (ra == 0.0 and dec == 0.0):
            return
        ha = astro.hour_angle(self.clock(), lon, ra)
        key = self.mount_key or dev
        moving = eod.state == "Busy"
        if self._pos_checked_for != episode:
            self._pos_checked_for = episode
            self.connected_at = time.time()
            self._episodes += 1
            if self._episodes > 1 and not self.position_lost and not self.reconnected:
                self.reconnected = {"utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ")}
                self._lost_from, self._lost_moved = (ha, dec), False
                self._alarm("the mount reconnected: it is homed before it goes anywhere (Go To refused, Park goes by "
                            "Home) until Home (Mount panel) or the mount's own software has homed it")
                log.warning("mount reconnected: Go To refused and Park by Home until it is homed")
            last = self._last_pos.get(key)
            if last and not self.position_lost:
                sep = astro.separation_deg(ha, dec, float(last["ha_hours"]), float(last["dec_deg"]))
                if sep > POS_LOST_DEG:
                    self.position_lost = {"utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ"), "separation_deg": round(sep, 1),
                                          "last": last, "now": {"ha_hours": round(ha, 4), "dec_deg": round(dec, 3)}}
                    self._lost_from, self._lost_moved = (ha, dec), False
                    if moving:
                        self._abort(c, dev)
                    self._alarm(f"STOPPED: the mount came back {sep:.0f} deg from where it last pointed (a power loss? "
                                "a ZWO mount then believes it is at home). Go To and Park are refused until it is homed: "
                                "Home (Mount panel), or from the mount's own software.")
                    log.error("mount position lost: back at HA %.3f h Dec %.2f, last HA %.3f h Dec %.2f (%.1f deg): "
                              "Go To and Park refused until homed", ha, dec, last["ha_hours"], last["dec_deg"], sep)
            return
        if self.position_lost or self.reconnected:
            # homed by the mount's own software (e.g. the mount maker's app): it moved, and now stands still at home
            if self._lost_from and astro.separation_deg(ha, dec, *self._lost_from) > 1.0:
                self._lost_moved = True
            raw = c.get(dev, "MOUNT_STATUS_RAW")
            at_home = bool(raw and decode_status(str(raw.values.get("GU", "")))["at_home"])
            if self._lost_moved and at_home and not moving:
                self._position_found(key, ha, dec, "the mount was homed by its own software")
            return
        if self.link_stale(dev):   # a frozen reading is not where the mount is
            return
        last = self._last_pos.get(key)
        if last is None or astro.separation_deg(ha, dec, float(last["ha_hours"]), float(last["dec_deg"])) >= POS_SAVE_DEG:
            self._last_pos[key] = {"ha_hours": round(ha, 5), "dec_deg": round(dec, 4),
                                   "utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ")}
            self._save_last_pos()

    def _position_found(self, key: str, ha: float, dec: float, why: str) -> None:
        log.warning("mount position trusted again: %s", why)
        # once the position is trusted again, the alarms it ends go too (else "STOPPED: the mount came back ..."
        # stays on the page for hours)
        self.alarms[:] = [a for a in self.alarms if not a["text"].startswith(("STOPPED: the mount came back",
                                                                              "the mount reconnected:"))]
        self.position_lost, self.reconnected, self._lost_from, self._lost_moved = None, None, None, False
        self._last_pos[key] = {"ha_hours": round(ha, 5), "dec_deg": round(dec, 4),
                               "utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ")}
        self._save_last_pos()

    def _require_position_known(self, park: bool = False) -> None:
        """``park``: Park may go on after a mere reconnection, because it then goes by Home first."""
        if self.reconnected and not self.position_lost and not park:
            raise DeviceError("the mount reconnected since it was last homed: home it first (Home, with you watching)")
        if self.position_lost:
            raise DeviceError(f"the mount came back {self.position_lost['separation_deg']:.0f} deg from where it last "
                              "pointed (a power loss?), so it may not be where it says: home it first (Home, with you "
                              "watching)")

    def _use(self, key: str) -> None:
        """Make ``key``'s park reference the active one."""
        ref = self._refs.get(key) or {}
        try:
            self.park_pos = ParkPosition(**ref["position"]) if ref.get("position") else None
        except TypeError:
            self.park_pos = None
        self.parked = bool(ref.get("parked")) and self.park_pos is not None
        self.mount_key = key

    def _save(self) -> None:
        if self.mount_key and self.park_pos:
            self._refs[self.mount_key] = {"position": asdict(self.park_pos), "parked": self.parked}
        elif self.mount_key:
            self._refs.pop(self.mount_key, None)  # nothing saved for this mount: no empty entries
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"current": self.mount_key, "mounts": self._refs, "unclaimed": self._unclaimed},
                                  indent=2) + "\n")
        os.replace(tmp, self.state_file)

    def _identify(self, c: IndiClient, dev: str) -> None:
        """Switch to the connected mount's own park reference (hub thread, on every pump)."""
        fw = c.get(dev, "MOUNT_FIRMWARE")
        model = str(fw.values.get("MODEL", "")).strip() if fw else ""
        drv = c.get(dev, "DRIVER_INFO")
        zwo = bool(drv and drv.values.get("DRIVER_EXEC") == "indi_lx200am5")
        if not model and zwo and time.monotonic() - self._connected_since < 10.0:
            return  # the ZWO driver reports the model (AM3/AM5/AM7) just after connecting
        key = f"{dev}/{model}" if model else dev
        if self._busy.locked():
            return
        if key == self.mount_key:
            # a claim put off because the mount had no position yet is decided on a later pass
            if self.park_pos is None and self._unclaimed and key not in self._refs:
                self._claim_unclaimed(c, dev)
                if self.park_pos is not None:
                    log.info("mount %s: park reference %s", key, self.park_pos)
                    self._save()
            return
        if self.mount_key:
            self._save()  # keep the previous mount's reference
        self._use(key)
        if key not in self._refs and self._unclaimed:
            self._claim_unclaimed(c, dev)
        log.info("mount %s: %s", key, f"park reference {self.park_pos}" if self.park_pos else "no park reference saved")
        self._save()

    def _claim_unclaimed(self, c: IndiClient, dev: str) -> None:
        """The old single reference becomes this mount's, unless this mount is parked somewhere else."""
        assert self._unclaimed is not None
        try:
            ref = ParkPosition(**self._unclaimed["position"])
        except (TypeError, KeyError):
            self._unclaimed = None
            return
        park = c.get(dev, "TELESCOPE_PARK")
        if park and park.values.get("PARK"):
            try:
                pos = self._position(dev)
            except DeviceError:
                return  # no position yet: decide on a later pass
            err = astro.separation_deg(pos["ha_hours"], pos["dec_deg"], ref.ha_hours, ref.dec_deg)
            if err > UNCLAIMED_MATCH_DEG:
                log.info("the saved park reference (alt %.1f, az %.1f) is %.1f deg from where %s is parked: "
                         "kept for another mount", ref.alt_deg, ref.az_deg, err, self.mount_key)
                return
        self.park_pos, self.parked = ref, bool(self._unclaimed.get("parked"))
        self._unclaimed = None

    # -------------------------------------------------------------- lookups
    def device(self) -> str:
        try:
            prefixes = tuple(self.cfg.devices.device("mount").prefixes)
        except ConfigError as exc:
            raise DeviceError(str(exc)) from exc
        names = sorted(d for d in self.hub.devices() if d.startswith(prefixes))
        if not names:
            raise DeviceError(f"no mount in INDI (looking for {' / '.join(prefixes)}*)")
        return names[0]

    def _num(self, dev: str, prop: str, elem: str) -> float | None:
        v = self.hub.values(dev, prop).get(elem)
        return float(v) if isinstance(v, (int, float)) and not math.isnan(v) else None

    def _connected(self, dev: str) -> bool:
        return bool(self.hub.values(dev, "CONNECTION").get("CONNECT"))

    def _site(self, dev: str) -> tuple[float, float]:
        lat, lon = self._num(dev, "GEOGRAPHIC_COORD", "LAT"), self._num(dev, "GEOGRAPHIC_COORD", "LONG")
        if lat is None or lon is None:
            raise DeviceError("the mount has not reported its site (GEOGRAPHIC_COORD)")
        return lat, lon

    def _pier(self, dev: str) -> str:
        on = [k for k, v in self.hub.values(dev, "TELESCOPE_PIER_SIDE").items() if v is True]
        return on[0] if on else ""

    def _position(self, dev: str) -> dict:
        ra, dec = self._num(dev, "EQUATORIAL_EOD_COORD", "RA"), self._num(dev, "EQUATORIAL_EOD_COORD", "DEC")
        if ra is None or dec is None:
            raise DeviceError("the mount has not reported its position")
        lat, lon = self._site(dev)
        t = self.clock()
        ha = astro.hour_angle(t, lon, ra)
        alt, az = astro.altaz(ha, dec, lat)
        r2000, d2000 = astro.precess_to_j2000(ra, dec, t)  # the catalogues' frame: the sky map draws in it
        return {"ra_hours": ra, "dec_deg": dec, "ha_hours": ha, "alt_deg": alt, "az_deg": az, "pier_side": self._pier(dev),
                "ra_j2000_hours": round(r2000, 6), "dec_j2000_deg": round(d2000, 5)}

    PIER_FLIP_ZONE_H = 0.25   # within this of HA +-12 h the reported pier side can read either way

    def _pier_ok(self, pos: dict) -> bool:
        """The pier side agrees with the saved park, or reads otherwise only where it is ambiguous. Example:
        parked by single-axis moves at a north park (alt -1.9, az 359.7, 0.9 deg off), the RA move ended at
        HA +11.97 h, not -11.95 h, and the mount reported PIER_EAST against the saved PIER_WEST: "not verified".
        Near HA +-12 h the side flips with a hair of hour angle; there the sky position decides: the mount's
        alt/az within the park tolerance of the saved alt/az. Elsewhere another side is another place: refused."""
        want, got = self.park_pos.pier_side if self.park_pos else "", pos.get("pier_side") or ""
        if not want or not got or want == got:
            return True
        ha = pos.get("ha_hours")
        if ha is None or abs(abs(((float(ha) + 12.0) % 24.0) - 12.0) - 12.0) > self.PIER_FLIP_ZONE_H:
            return False
        # the pier reading DOES tell the two north-low poses apart. PIER_WEST = scope east of the pier, facing
        # north (a correct park); PIER_EAST at the same HA/Dec = scope west of the pier (wrong). The side may differ
        # only where the hour angle really crossed the +-12 h line (e.g. +11.97 h against the saved -11.95 h).
        if self.park_pos.ha_hours is not None:
            def wrap(h: float) -> float:   # -12 .. +12 h
                return ((float(h) + 12.0) % 24.0) - 12.0
            if (wrap(ha) >= 0.0) == (wrap(self.park_pos.ha_hours) >= 0.0):
                return False
        alt, az = pos.get("alt_deg"), pos.get("az_deg")
        if alt is None or az is None or self.park_pos.alt_deg is None or self.park_pos.az_deg is None:
            return False
        sky = astro.separation_deg(float(az) / 15.0, float(alt), self.park_pos.az_deg / 15.0, self.park_pos.alt_deg)
        return sky <= self.mcfg.park_tolerance_deg

    def _park_error_deg(self, pos: dict) -> float | None:
        if not self.park_pos:
            return None
        # separation in the mount's (HA, Dec) frame; HA plays the role of RA
        return astro.separation_deg(pos["ha_hours"], pos["dec_deg"], self.park_pos.ha_hours, self.park_pos.dec_deg)

    def sync_clock(self) -> None:
        """Set the mount's clock from the Pi again (at the next status pass; nothing moves)."""
        self._time_synced_for = ""
        self._time_reset_try = 0.0

    def time_synced(self) -> bool:
        return bool(self._time_synced_for) or not self.mcfg.sync_time

    def _require_clock(self, dev: str) -> None:
        if not self._connected(dev):
            # after a USB fault the driver can lose the mount; say so, not only "clock not set"
            raise DeviceError(f"the mount ({dev}) is not connected: AstroCave is reconnecting it; retry in a minute")
        if not self.time_synced():
            raise DeviceError("the mount clock has not been set from the Pi yet; wait a few seconds and retry")

    # --------------------------------------------------------------- status
    def _check_stuck(self) -> None:
        """A Home or Park still "running" long past its own time limit has a stuck thread (e.g. 30 min
        "moving to home", nothing moving). Stop it, say so, and free the mount for the next request."""
        op = self.op
        if op.state != "running" or op.name not in ("home", "park") or not op.started_utc:
            return
        try:
            started = datetime.strptime(op.started_utc, "%Y-%m-%dT%H:%M:%SZ")
            now = self.clock().replace(tzinfo=None)
        except (ValueError, AttributeError):
            return
        limit = self.mcfg.park_timeout_s * (2 if op.name == "park" else 1) + STUCK_EXTRA_S
        waited = (now - started).total_seconds()
        if waited <= limit:
            return
        self._cancel.set()
        op.state = "failed"
        op.error = (f"{op.name} made no progress for {waited / 60:.0f} min (step: {op.step or '?'}): the mount or its "
                    "driver stopped answering. Stopped, and the mount is free again: check it, then try again")
        op.finished_utc = self._utc()
        log.error("%s stuck: %s", op.name, op.error)
        self._busy.release()
        try:
            self._alarm(f"{op.name} stuck: {op.error}")
        except Exception:  # noqa: BLE001
            log.exception("stuck-operation alarm")

    def status(self) -> dict:
        self._check_stuck()
        out: dict = {"device": None, "connected": False, "park": self._park_status(None), "operation": asdict(self.op),
                     "last_goto": self.last_goto, "pointing_miss": self.pointing_miss, "home_utc": self.home_utc,
                     "sync_lost_utc": self.sync_lost_utc,
                     "alarms": self.alarms[-10:],
                     "limits": {"nudge_rates": self.mcfg.nudge_rates, "default_nudge_rate": self.mcfg.default_nudge_rate,
                                "max_nudge_s": self.mcfg.max_nudge_s, "home_is_safe": self.mcfg.home_is_safe},
                     "motion_locked": self.locked_by()}   # e.g. flats with a panel on the scope
        try:
            dev = self.device()
        except DeviceError as exc:
            out["problem"] = str(exc)
            return out
        out["device"], out["connected"] = dev, self._connected(dev)
        eod = self.hub.prop(dev, "EQUATORIAL_EOD_COORD")
        out["slewing"] = bool(eod and eod.state == "Busy")
        out["tracking"] = bool(self.hub.values(dev, "TELESCOPE_TRACK_STATE").get("TRACK_ON"))
        out["driver_parked_flag"] = bool(self.hub.values(dev, "TELESCOPE_PARK").get("PARK"))
        out["time_synced"] = self.time_synced()
        out["mount_status"] = self.mount_status(dev)
        out["firmware_parked"] = bool(out["mount_status"] and out["mount_status"].get("state") == "parked")
        if out["firmware_parked"] and not self.parked:
            out["firmware_park_note"] = self.FW_PARK_MSG
        out["stall"] = self.stall
        out["position_lost"] = self.position_lost
        out["reconnected"] = self.reconnected
        out["driver_messages"] = self.hub.device_messages(dev)
        if self._time_sync_error:
            out["time_sync_error"] = self._time_sync_error
        try:
            pos = self._position(dev)
        except DeviceError as exc:
            out["problem"] = str(exc)
            return out
        out["position"] = pos
        sra, sdec = astro.sun_radec(self.clock())
        lat, lon = self._site(dev)
        out["sun"] = {"alt_deg": astro.altaz(astro.hour_angle(self.clock(), lon, sra), sdec, lat)[0],
                      "separation_deg": astro.separation_deg(pos["ra_hours"], pos["dec_deg"], sra, sdec)}
        out["park"] = self._park_status(pos)
        # another app (e.g. the mount maker's app) can move the mount (Home and back) while AstroCave still says
        # "parked". A parked mount far from its park position was moved by something else: not parked.
        err = out["park"].get("error_deg")
        stale = self.link_stale(dev)
        if stale:
            out["stale"] = f"the driver is not reading the mount ({stale}): the position shown is its last reading"
        # a frozen reading can drift several degrees while the mount itself says parked: neither a stale
        # reading nor a mount that says it is parked (its own word, :GU# / :Gps#) counts as "moved"
        # the mount's own firmware can say parked with it 0.01 deg from the park while AstroCave's flag says not
        # parked (the page too). The mount's own word at the park position is a park: the flag follows it.
        if not self.parked and out.get("firmware_parked") and out["park"].get("at_park") and not stale \
                and not self._busy.locked() and not out.get("tracking"):
            self.parked = True
            self._save()
            log.info("the mount says it is parked and sits at the park position: counted as parked")
            out["park"] = self._park_status(pos)
        # the driver's first reading after reconnecting can say "126 deg from the park" for a moment while the mount
        # sits 0.01 deg from it; clearing the flag on that makes installs wait for a Park that needs Home = motion. A far reading must last PARK_FAR_S before it counts.
        far = self.parked and err is not None and not self._busy.locked() and not stale and (
            (err > max(PARK_NEAR_DEG, 3 * self.mcfg.park_tolerance_deg) and not out.get("firmware_parked"))
            or (out["park"].get("at_park") is False and not self._pier_ok(pos)))
        now_m = time.monotonic()
        if not far:
            self._far_since = None
        elif getattr(self, "_far_since", None) is None:
            self._far_since = now_m
        lasting = far and now_m - self._far_since >= PARK_FAR_S
        if lasting and err > max(PARK_NEAR_DEG, 3 * self.mcfg.park_tolerance_deg) and not out.get("firmware_parked"):
            self.parked = False
            self._save()
            self._alarm(f"the mount moved {err:.0f} deg from its park position while parked here (the ZWO app or the "
                        "hand controller?): it no longer counts as parked")
            out["park"] = self._park_status(pos)
        # parked means at the park. The mirror pose (the park's sky point, the
        # other pier side: scope west of the pier) clears the flag too (not on a stale reading)
        elif lasting and out["park"].get("at_park") is False and not self._pier_ok(pos):
            self.parked = False
            self._save()
            self._alarm(f"the mount is on {pos.get('pier_side') or 'the other side'}, its park is on "
                        f"{self.park_pos.pier_side}: the mirror pose (the same sky point, the scope on the other side "
                        "of the pier), not the park: it no longer counts as parked")
            out["park"] = self._park_status(pos)
        return out

    def telemetry(self) -> dict | None:
        """What the mount reports now, from INDI's copy (the driver polls the mount each second: reading it adds
        no traffic to the mount), or None when no mount is connected."""
        try:
            dev = self.device()
            if not self._connected(dev):
                return None
            pos = self._position(dev)
        except DeviceError:
            return None
        eod = self.hub.prop(dev, "EQUATORIAL_EOD_COORD")
        rates = self.hub.values(dev, "GUIDE_RATE")
        rate = next((float(rates[k]) for k in ("RATE", "GUIDE_RATE_WE", "GUIDE_RATE")
                     if isinstance(rates.get(k), (int, float))), None)
        return {**pos, "device": dev, "slewing": bool(eod and eod.state == "Busy"),
                "tracking": bool(self.hub.values(dev, "TELESCOPE_TRACK_STATE").get("TRACK_ON")), "guide_rate": rate}

    def mount_parks(self, dev: str) -> bool:
        """True when parking is done by the mount itself (a driver whose park cannot go home)."""
        safe = driver_park_is_safe(lambda name: self.hub.prop(dev, name))
        if self.mcfg.park_method == "mount" and not safe:
            raise DeviceError('park_method = "mount" needs the ZWO driver to park at the mount park position '
                              "directly (Custom Park on: set it with Set Current Park at the park position; run phase2/install-indi.sh)")
        return safe and self.mcfg.park_method != "acave"

    def _park_status(self, pos: dict | None) -> dict:
        st: dict = {"position": asdict(self.park_pos) if self.park_pos else None, "parked": self.parked,
                    "mount": self.mount_key, "other_mounts": sorted(k for k in self._refs if k != self.mount_key),
                    "unclaimed": (self._unclaimed or {}).get("position")}
        try:
            dev = self.device()
            st["method"] = "mount" if self.mount_parks(dev) else "acave"
            cp = self.hub.prop(dev, "CUSTOM_PARK_POSITION")
            st["custom_park"] = {"option": bool(self.options.get("custom_park")),
                                 "driver": None if cp is None else bool(cp.values.get("SET"))}
            if self.hub.prop(dev, "ACAVE_PARK"):
                st["mount_replies"] = self.hub.values(dev, "ACAVE_PARK")
        except DeviceError as exc:
            st["method_problem"] = str(exc)
        if pos is not None and self.park_pos:
            err = self._park_error_deg(pos)
            st["error_deg"] = err
            st["at_park"] = err is not None and err <= self.mcfg.park_tolerance_deg and self._pier_ok(pos)
        return st

    # ------------------------------------------------------------- watchers
    def _watch(self, c: IndiClient) -> None:
        """Runs in the hub thread on every pump: clock sync, park/home guard, motion watchdog."""
        try:
            prefixes = tuple(self.cfg.devices.device("mount").prefixes)
        except ConfigError:
            return
        dev = next((d for d in sorted(c.devices()) if d.startswith(prefixes)), None)
        if dev is None:
            self._pos_checked_for = ""   # gone from INDI (a driver restart): its next appearance is a reconnection
            return
        conn = c.get(dev, "CONNECTION")
        connected = bool(conn and conn.values.get("CONNECT"))
        episode = f"{id(c)}:{dev}"
        if not connected:
            if self._time_synced_for == episode:
                self._time_synced_for = ""
            self._connected_since = 0.0
            self._pos_checked_for = ""   # the USB link dropped: when it is back, that is a reconnection
            return
        if not self._connected_since:
            self._connected_since = time.monotonic()
        self._identify(c, dev)
        self._check_position(c, dev, episode)
        self._custom_park(c, dev, episode)
        tp = c.get(dev, "TIME_UTC") if self.mcfg.sync_time else None
        if tp and self._time_synced_for != episode:
            self._sync_time(c, dev, episode)
        elif tp and str(tp.values.get("UTC", "")).startswith(("19", "200", "2010")) \
                and time.monotonic() - self._time_reset_try > 60:
            # the mount lost power (its clock restarts in 2000) without the driver reconnecting: set it again
            self._time_reset_try = time.monotonic()
            log.warning("the mount's clock reads %s (it lost power?): setting it again", tp.values.get("UTC"))
            self._sync_time(c, dev, episode)
        elif tp and _offset_differs(tp.values.get("OFFSET")) and time.monotonic() - self._time_reset_try > 60:
            # another app (the ZWO app sets its phone's time and zone) changed the mount's clock: set it again
            self._time_reset_try = time.monotonic()
            log.warning("the mount's time zone reads %s, not the Pi's: setting the clock again", tp.values.get("OFFSET"))
            self._sync_time(c, dev, episode)
        if not self.mcfg.home_is_safe and self.mcfg.guard_driver_park:
            guarded = [] if self._acave_homing else [("TELESCOPE_HOME", "GO")]
            if not driver_park_is_safe(lambda name: c.get(dev, name)):  # its park is (or passes through) home
                guarded.append(("TELESCOPE_PARK", "PARK"))
            for prop, elem in guarded:
                p = c.get(dev, prop)
                busy = bool(p and p.state == "Busy" and p.values.get(elem))
                first = self._guard_seen.get(prop) != episode
                self._guard_seen[prop] = episode
                if busy and prop not in self._guard_tripped and first:
                    eod = c.get(dev, "EQUATORIAL_EOD_COORD")
                    if not (eod and eod.state == "Busy"):
                        # already Busy when first looked at, nothing moving: left over from an earlier Home (the
                        # driver keeps it Busy). An API restart once stopped a parked mount over it
                        self._guard_tripped.add(prop)
                        log.info("%s %s was already Busy with the mount still: left over, not a new command", prop, elem)
                        continue
                if busy and prop not in self._guard_tripped:
                    self._guard_tripped.add(prop)
                    self._abort(c, dev)
                    self._alarm(f"stopped the mount: something started the driver's {prop} ({elem}), which on this "
                                "mount drives to HOME. AstroCave parks to your saved park position instead.")
                elif not busy:
                    self._guard_tripped.discard(prop)
        raw = c.get(dev, "MOUNT_STATUS_RAW")
        if raw is not None:
            st = decode_status(str(raw.values.get("GU", "")))
            if st["stalled"] and not self._stall_seen:
                # the mount says a motor stalled: something is in the way (the roof frame, a cable, the pier)
                self._stall_seen = True
                self._abort(c, dev)
                self._cancel.set()
                self.stall = {"utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ"), "status": st["raw"]}
                self._alarm("STOPPED: the mount reports a stalled motor. Check for a snag or an obstruction (roof, "
                            "cables, pier) before moving it again, then press Clear stall (Mount panel).")
                log.error("mount stall reported (%s): stopped, motion refused until cleared", st["raw"])
            elif not st["stalled"]:
                self._stall_seen = False
        if self._motion_deadline and time.monotonic() > self._motion_deadline:
            self._motion_deadline = 0.0
            self._abort(c, dev)
            self._alarm("stopped a manual move that ran past its time limit")

    def _sync_time(self, c: IndiClient, dev: str, episode: str) -> None:
        local = datetime.now().astimezone()
        offset = (local.utcoffset() or timedelta(0)).total_seconds() / 3600.0
        utc = self.clock().strftime("%Y-%m-%dT%H:%M:%S")
        try:
            c.send(dev, "TIME_UTC", {"UTC": utc, "OFFSET": f"{offset:.2f}"})
            self._time_synced_for, self._time_sync_error = episode, ""
            log.info("set the mount clock to %s UTC (offset %+.2f h)", utc, offset)
            # the site too: a ZWO mount whose site and time were not set refuses gotos ("not synced"), and after
            # a power cycle it may not have them; the driver's site is the one AstroCave keeps (GPS / setup)
            site = c.get(dev, "GEOGRAPHIC_COORD")
            if site and site.values.get("LAT") is not None and site.values.get("LONG") is not None \
                    and (abs(float(site.values["LAT"])) > 1e-6 or abs(float(site.values["LONG"])) > 1e-6):
                c.send(dev, "GEOGRAPHIC_COORD", {k: site.values[k] for k in ("LAT", "LONG", "ELEV") if k in site.values})
                log.info("sent the site to the mount again (latitude rounded %.1f)", float(site.values["LAT"]))
        except DeviceError as exc:
            self._time_sync_error = str(exc)
            self._time_synced_for = episode  # don't retry every pump; reported in status

    def _abort(self, c: IndiClient, dev: str) -> None:
        for prop, vals in (("TELESCOPE_ABORT_MOTION", {"ABORT": True}),
                           ("TELESCOPE_MOTION_NS", {"MOTION_NORTH": False, "MOTION_SOUTH": False}),
                           ("TELESCOPE_MOTION_WE", {"MOTION_WEST": False, "MOTION_EAST": False})):
            if c.get(dev, prop):
                try:
                    c.send(dev, prop, vals)
                except DeviceError as exc:
                    log.error("abort: %s.%s: %s", dev, prop, exc)

    def _alarm(self, text: str) -> None:
        log.critical(text)
        self.alarms.append({"utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ"), "text": text})
        del self.alarms[:-50]
        # a mount alarm shown on the page only can go unseen for hours: it goes where the health alarms go (the phone)
        hook = getattr(self, "on_alarm", None)
        if hook is not None:
            try:
                hook(text)
            except Exception as exc:  # noqa: BLE001 - an alert that cannot go out never stops the mount
                log.warning("mount: alarm hook: %s", exc)

    # -------------------------------------------------------------- actions
    def stop(self) -> None:
        """Stop all motion now (also cancels a running park)."""
        self._cancel.set()
        self._motion_deadline = 0.0
        dev = self.device()
        self.hub.call(lambda c: self._abort(c, dev))

    def locked_by(self) -> str:
        """Why a job (flats) forbids mount motion now ("" = none does). Stopping is never refused."""
        for lock in list(self.motion_locks):
            try:
                why = lock()
            except Exception as exc:  # noqa: BLE001 - a lock that cannot answer holds the mount
                why = f"could not check ({exc})"
            if why:
                return why
        return ""

    def _roof_still(self, what: str) -> None:
        why = self.motion_block() if self.motion_block else ""
        if not why:
            why = self.locked_by()
        if why:
            raise DeviceError(f"refusing to {what}: {why}")

    def set_tracking(self, on: bool) -> None:
        dev = self.device()
        if on:
            self._roof_still("start tracking")
            self._require_unparked()
        try:
            self.hub.call(lambda c: c.set(dev, "TELESCOPE_TRACK_STATE", {"TRACK_ON": on, "TRACK_OFF": not on},
                                          timeout=self.cfg.devices.indi.timeout))
        except DeviceError as exc:
            if on and "Alert" in str(exc):
                where = ""
                try:
                    where = f" (hour angle {self._position(dev)['ha_hours']:+.2f} h)"
                except DeviceError:
                    pass
                raise DeviceError("the mount refused to start tracking" + where + ": it stops itself at its "
                                  "meridian limit. Go to a target on the other side of the meridian, or Park") \
                    from exc
            raise

    def _tracking_off(self, dev: str) -> None:
        """Make sure the mount is not tracking before park/home, but never let this step block them.

        The AM3 refuses tracking commands (the driver reports Alert) once it has stopped itself at its
        meridian limit; tracking is then already off, and park/home must still go ahead.
        """
        st = self.hub.prop(dev, "TELESCOPE_TRACK_STATE")
        if st and st.values.get("TRACK_OFF") and not st.values.get("TRACK_ON"):
            return  # already off
        try:
            self.hub.call(lambda c: c.set(dev, "TELESCOPE_TRACK_STATE", {"TRACK_OFF": True},
                                          timeout=self.cfg.devices.indi.timeout))
        except DeviceError as exc:
            log.warning("could not turn tracking off (%s); carrying on", exc)

    def _require_unparked(self) -> None:
        self._require_no_stall()
        if self.parked:
            raise DeviceError("the mount is parked; unpark it first")

    FW_PARK_MSG = ("the mount parked itself (its own park, e.g. from the ZWO app): it ignores every move until it "
                   "is released. Press Unpark here; if that does not release it, Unpark it in the ZWO app")

    def firmware_parked(self, dev: str | None = None) -> bool:
        """The mount's own state (:GU# last digit 5) says parked. A mount the ZWO app parked behind AstroCave's back
        ignores every move ("did not move the mount") while AstroCave thinks it is free."""
        try:
            ms = self.mount_status(dev or self.device())
        except DeviceError:
            ms = None
        if ms and ms.get("state") == "parked":
            return True
        try:   # the network link's word (":Gps#"), when there is one and it is fresh
            return bool(self.link_parked and self.link_parked())
        except Exception:  # noqa: BLE001
            return False

    def link_stale(self, dev: str | None = None) -> str:
        """The driver's latest complaint that it cannot read the mount (since the latest connect, within STALE_S), or
        "". While it complains, its position is the last one it read: not where the mount points now."""
        try:
            dev = dev or self.device()
        except DeviceError:
            return ""
        now = time.time()
        for m in reversed(self.hub.device_messages(dev, 20)):
            text = str(m.get("text") or "")
            if not any(w in text for w in STALE_WORDS):
                continue
            try:
                t = datetime.strptime(str(m.get("timestamp"))[:19], "%Y-%m-%dT%H:%M:%S").replace(
                    tzinfo=timezone.utc).timestamp()
            except ValueError:
                continue
            if t + 1.0 > self.connected_at and now - t < STALE_S:   # driver times are whole seconds
                return text.replace("[ERROR] ", "")
        return ""

    def _require_no_stall(self) -> None:
        # no hard block on the mount's own park state: it has said parked and still moved when asked
        # (test_mount_lost); a move that does not happen says why instead (nudge), and the page shows the note
        if self.stall:
            raise DeviceError(f"the mount reported a stalled motor at {self.stall['utc']}: check for a snag or an "
                              "obstruction, then press Clear stall (Mount panel) before moving it")

    def clear_stall(self, confirm: bool = False) -> None:
        """A person checked the mount after a stall: motion allowed again."""
        if not confirm:
            raise DeviceError("clearing a stall needs confirming: check the mount first")
        if self.stall:
            log.warning("mount stall from %s cleared by the user", self.stall["utc"])
        self.stall = None

    def mount_status(self, dev: str) -> dict | None:
        """The mount's own status (:GU#) and its home flag (:Gh#; 1 = homed since power-up is unconfirmed), when the
        driver publishes them (AstroCave's lx200am5 patch); None with other drivers."""
        raw = self.hub.values(dev, "MOUNT_STATUS_RAW")
        if not raw:
            return None
        gh = str(raw.get("GH", "") or "")
        return {**decode_status(str(raw.get("GU", ""))), "homed": None if gh == "" else gh.startswith("1"),
                "home_raw": gh}

    def _clear_driver_park_flag(self, dev: str) -> None:
        """The driver refuses motion while its parked flag is set; UNPARK only clears the flag."""
        if self.hub.values(dev, "TELESCOPE_PARK").get("PARK"):
            self.hub.call(lambda c: c.set(dev, "TELESCOPE_PARK", {"UNPARK": True},
                                          timeout=self.cfg.devices.indi.timeout))

    def _phase(self, name: str) -> None:
        """Start timing a phase of the current operation (the park's report: how long each part took)."""
        now = time.monotonic()
        tm = self.op.timing
        if tm and "end" not in tm[-1]:
            tm[-1]["end"] = now
        tm.append({"phase": name, "start": now, "bursts": 0})

    def _timing_text(self) -> str:
        tm = self.op.timing
        if not tm:
            return ""
        now = time.monotonic()
        if "end" not in tm[-1]:
            tm[-1]["end"] = now
        total = tm[-1]["end"] - tm[0]["start"]
        parts = [f"{p['phase']} {p['end'] - p['start']:.0f} s" + (f" ({p['bursts']} burst{'s' if p['bursts'] != 1 else ''})"
                                                                     if p["bursts"] else "") for p in tm]
        return f"{total:.0f} s: " + ", ".join(parts)

    def _axis_burst(self, dev: str, direction: str, seconds: float, rate: str) -> None:
        """One axis turned for ``seconds`` at ``rate`` (inside an operation that holds the mount: the park)."""
        if self.op.timing:
            self.op.timing[-1]["bursts"] += 1
        if self._cancel.is_set():
            raise _Cancelled()
        rates = self.hub.prop(dev, "TELESCOPE_SLEW_RATE")
        elem = next((k for k, lbl in (rates.labels.items() if rates else []) if lbl == rate), None)
        if elem is None:
            raise DeviceError(f"the mount has no slew rate labelled {rate!r}")
        to = self.cfg.devices.indi.timeout
        self.hub.call(lambda c: c.set(dev, "TELESCOPE_SLEW_RATE", {elem: True}, timeout=to))
        prop, el = DIRECTIONS[direction]
        self._motion_deadline = time.monotonic() + seconds + 1.5
        try:
            self.hub.call(lambda c: c.send(dev, prop, {el: True}))
            self.sleep(seconds)
        finally:
            self.hub.call(lambda c: c.set(dev, prop, {el: False}, timeout=to))
            self._motion_deadline = 0.0
        self.sleep(1.5)   # the driver reports the new position about once a second

    def _has_rate(self, dev: str, rate: str) -> bool:
        rates = self.hub.prop(dev, "TELESCOPE_SLEW_RATE")
        return bool(rates) and any(lbl == rate for lbl in rates.labels.values())

    def _park_axes_on_side(self, dev: str) -> None:
        """The single-axis park, arriving on the saved pier side. Two parks by Home and
        single axes can reach the same HA/Dec in two poses: PIER_EAST (scope west of the pier: wrong) and
        PIER_WEST (scope east, facing north: correct). From Home the pose is set by which way the RA
        axis turns, and at the pole the hour angle reads with a 12 h ambiguity, so that way was a coin toss. Now the
        way that reached the right side is kept with the park and used from Home; a park that comes down on the
        other side goes back to Home (roof-safe) and comes down the other way; both ways wrong: stopped at Home."""
        tgt = self.park_pos
        assert tgt is not None
        tried: list[str] = []
        for _ in range(3):
            from_home = abs(self._position(dev)["dec_deg"]) >= HOME_DEC_DEG
            force: str | None = None
            if from_home:
                if tgt.ra_turn and tgt.ra_turn not in tried:
                    force = tgt.ra_turn
                elif tried:
                    left = [w for w in ("east", "west") if w not in tried]
                    if not left:
                        break
                    force = left[0]
            used = self._park_by_axes(dev, force)
            pos = self._position(dev)
            if self._pier_ok(pos):
                if from_home and used and tgt.ra_turn != used:
                    tgt.ra_turn = used
                    self._save()
                    log.info("park: the RA axis turned %s from Home reaches the park's pier side: kept", used)
                return
            log.warning("park: came down on %s, the park is on %s (the mirror pose): back to Home, then the other way",
                        pos.get("pier_side"), tgt.pier_side)
            if from_home and used:
                tried.append(used)
            if len(tried) >= 2:
                break
            self.op.step = "the other side of the pier: back to Home, then down the other way"
            home = self._go_home(dev)
            self._acave_homing = False
            if abs(home["dec_deg"]) < HOME_DEC_DEG:
                raise DeviceError(f"after Home the mount says Dec {home['dec_deg']:.1f}, not the pole: stopped")
        raise DeviceError(f"park: both ways from Home came down on the other side of the pier (the park is on "
                          f"{tgt.pier_side}): stopped. Check the scope camera and set the park again")

    def _park_by_axes(self, dev: str, force: str | None = None) -> str:
        """From home to a park below the horizon one axis at a time (reached by single-axis
        moves, never a Go To): the RA axis turned to the park's hour angle, then the Dec axis
        brought down on the park's side. Which Dec button goes down that side is found by a short test move: from
        the pole one of them goes over it the other way (on one mount "south" did)."""
        tgt = self.park_pos
        assert tgt is not None
        def dha(pos: dict) -> float:   # hours the park's hour angle is ahead, in -12..12
            return (tgt.ha_hours - pos["ha_hours"] + 12.0) % 24.0 - 12.0
        def secs(deg: float, rate: str) -> float:
            return deg / (float(rate.rstrip("x")) * 15.041 / 3600.0)
        fast = PARK_FAST_RATE if self._has_rate(dev, PARK_FAST_RATE) else PARK_AXIS_RATE

        def pick(deg: float) -> tuple[str, float]:
            """The rate for ``deg`` still to go, and how far one burst moves. Measured: a burst at
            1440x rolls on about 5 deg after the stop; at "90 % of the way" it went 0.5 deg PAST the park, and the
            park must be precise. So each stage stops well short and the last one goes slowly: 1440x stops 8 deg short, 720x 1.5 deg short, then 60x."""
            if deg > 12.0:
                return fast, (deg - 8.0) / deg
            if deg > 2.5:
                return PARK_AXIS_RATE, (deg - 1.5) / deg
            return PARK_FINE_RATE, 1.0

        def turn_ra(way: str | None = None) -> str:
            """Turn to the park's hour angle; ``way`` (from Home) forces the direction of the turn: at the
            pole the hour angle reads with a 12 h ambiguity, so the hours that way are counted modulo 12, until
            within an hour, then the short way. Returns the way of the first burst."""
            first = ""
            for _ in range(30):
                pos = self._position(dev)
                d = dha(pos)
                if way:
                    r = (tgt.ha_hours - pos["ha_hours"]) % 12.0   # hours westward, modulo the pole's 12 h
                    fd = r if way == "west" else r - 12.0
                    if abs(fd) > 1.0:
                        d = fd
                    else:
                        way = None
                        d = r if r <= 6.0 else r - 12.0
                if abs(d) < 0.01:
                    return first
                rate, share = pick(abs(d) * 15.0)
                s = min(20.0, max(0.2, secs(abs(d) * 15.0 * share, rate)))
                go = "west" if d > 0 else "east"   # east lowers the hour angle
                first = first or go
                self._axis_burst(dev, go, s, rate)
            raise DeviceError("park: the RA axis did not reach the park's hour angle")
        self.op.step = "park: turning the RA axis to the park's hour angle" + (f" (turning {force})" if force else "")
        self._phase("RA axis")
        used = turn_ra(force)
        self.op.step = "park: finding which way the Dec axis goes down the park's side"
        self._phase("Dec direction test")
        pos0 = self._position(dev)
        # from near the park already (a second Park), a 2 s test at 720x can take the scope 6 deg
        # past it, to alt -8 under the roof. Away from the pole a short slow test shows the way just as well; only
        # from the pole is the long one needed (it must be able to tell "over the pole" apart)
        near_pole = pos0["dec_deg"] > 80.0 or pos0["dec_deg"] < -80.0
        self._axis_burst(dev, "south", 2.0, PARK_AXIS_RATE if near_pole else PARK_FINE_RATE)
        pos1 = self._position(dev)
        down = "south"
        if abs(dha(pos1)) > 1.0 or pos1["dec_deg"] > pos0["dec_deg"]:
            # over the pole (the hour angle turned half round) or up: the other button is down this side
            down = "north"
            self._axis_burst(dev, "north", 2.0, PARK_AXIS_RATE)   # back over the pole first
            for _ in range(8):   # timing is never exact: back in short steps until it is on the park's side
                if abs(dha(self._position(dev))) <= 1.0:
                    break
                self._axis_burst(dev, "north", 1.0, PARK_AXIS_RATE)
            else:
                raise DeviceError("park: the Dec axis did not come back over the pole: stopped")
        self.op.step = f"park: bringing the Dec axis down to {tgt.dec_deg:.1f} deg"
        self._phase("Dec axis")
        for _ in range(30):
            pos = self._position(dev)
            if abs(dha(pos)) > 1.0:
                raise DeviceError("park: the Dec axis went the wrong way round the pole: stopped")
            dd = pos["dec_deg"] - tgt.dec_deg   # how far down it still has to go
            if abs(dd) < 0.05:
                break
            rate, share = pick(abs(dd))
            s = min(20.0, max(0.2, secs(abs(dd) * share, rate)))
            self._axis_burst(dev, down if dd > 0 else ("north" if down == "south" else "south"), s, rate)
        else:
            raise DeviceError("park: the Dec axis did not reach the park's declination")
        # the RA axis was set at the pole, where the hour angle reads coarsely; down at the park
        # it can read 0.094 h (1.4 deg) off, failing the check at 1.01 deg (limit 1.0). Set it again here
        self.op.step = "park: setting the RA axis again at the park's declination"
        self._phase("RA again")
        turn_ra()
        return used

    def nudge(self, direction: str, seconds: float, rate: str | None = None) -> dict:
        """Move in one direction for a short, capped time at a capped rate, then stop."""
        self._roof_still("nudge the mount")
        if direction not in DIRECTIONS:
            raise ConfigError(f"direction must be one of {', '.join(DIRECTIONS)}")
        if not 0 < seconds <= self.mcfg.max_nudge_s:
            raise ConfigError(f"seconds must be > 0 and <= {self.mcfg.max_nudge_s} (max_nudge_s)")
        rate = rate or self.mcfg.default_nudge_rate
        if rate not in self.mcfg.nudge_rates:
            raise ConfigError(f"rate must be one of {', '.join(self.mcfg.nudge_rates)}")
        dev = self.device()
        self._require_unparked()
        if float(rate.rstrip("x")) > FAST_NUDGE_X and not self.sun_ok():
            self._check_nudge_sun(dev, direction, float(rate.rstrip("x")) * 15.041 / 3600.0 * seconds)
        if not self._busy.acquire(blocking=False):
            raise DeviceError(f"the mount is busy ({self.op.name})")
        try:
            self._clear_driver_park_flag(dev)
            rates = self.hub.prop(dev, "TELESCOPE_SLEW_RATE")
            elem = next((k for k, lbl in (rates.labels.items() if rates else []) if lbl == rate), None)
            if elem is None:
                raise DeviceError(f"the mount has no slew rate labelled {rate!r}")
            to = self.cfg.devices.indi.timeout
            self.hub.call(lambda c: c.set(dev, "TELESCOPE_SLEW_RATE", {elem: True}, timeout=to))
            prop, el = DIRECTIONS[direction]
            before = self._position(dev)
            self._motion_deadline = time.monotonic() + seconds + 1.5  # watchdog in the hub thread
            try:
                self.hub.call(lambda c: c.send(dev, prop, {el: True}))
                self.sleep(seconds)
            finally:  # wait for the driver to acknowledge the stop (errors fall through to the abort below)
                self.hub.call(lambda c: c.set(dev, prop, {el: False}, timeout=to))
                self._motion_deadline = 0.0
            result: dict = {"direction": direction, "seconds": seconds, "rate": rate}
            expected = float(rate.rstrip("x")) * 15.041 / 3600.0 * seconds
            moved = 0.0
            for _ in range(6):  # the driver reports the position about once a second
                self.sleep(0.5)
                after = self._position(dev)
                # how far the axes turned (not the distance on the sky: near the pole an RA move hardly
                # changes where the telescope points, which looked like "did not move")
                dha = abs(after["ha_hours"] - before["ha_hours"]) % 24
                moved = max(min(dha, 24 - dha) * 15.0, abs(after["dec_deg"] - before["dec_deg"]))
                if moved >= 0.25 * expected:
                    break
            result["moved_deg"], result["expected_deg"] = round(moved, 4), round(expected, 4)
            if expected >= 0.02 and moved < 0.1 * expected:
                result["warning"] = ("the mount did not move. It may still be parked in the mount itself: press "
                                     "Unpark and try again")
                fw = self.firmware_parked(dev)
                if fw:
                    result["warning"] = "the mount did not move: " + self.FW_PARK_MSG
                self._alarm(f"a {direction} move at {rate} for {seconds:g} s did not move the mount "
                            f"({moved:.3f} of {expected:.3f} deg)" + (": it says it is parked in itself (the ZWO "
                                                                      "app?): Unpark" if fw else ""))
            return result
        except Exception:
            try:
                self.hub.call(lambda c: self._abort(c, dev))
            finally:
                raise
        finally:
            self._busy.release()

    # -------------------------------------------------------------- the mount's own park (ZWO custom park)
    def _load_options(self) -> None:
        try:
            data = json.loads(self.options_file.read_text())
            if isinstance(data, dict):
                self.options.update({k: bool(v) for k, v in data.items() if k in self.options})
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            log.error("ignoring unreadable %s: %s", self.options_file, exc)

    # ---------------------------------------------------------------- the connection
    def connection_file(self) -> Path:
        return self.options_file.with_name("mount-connection.json")

    def connection_pref(self) -> dict:
        """The user's choice: {"via": "usb" | "network"}."""
        try:
            d = json.loads(self.connection_file().read_text())
            if d.get("via") in ("usb", "network"):
                return d
        except (OSError, ValueError):
            pass
        return {"via": "usb"}

    def connection_now(self) -> dict:
        """How the driver talks to the mount now: usb (serial) or network (TCP), and where."""
        try:
            dev = self.device()
        except DeviceError as exc:
            return {"via": None, "problem": str(exc)}
        mode = self.hub.values(dev, "CONNECTION_MODE")
        if not mode:
            return {"via": "usb", "connected": self._connected(dev), "note": "this driver has one way only"}
        via = "network" if mode.get("CONNECTION_TCP") else "usb"
        out = {"via": via, "connected": self._connected(dev)}
        if via == "network":
            a = self.hub.values(dev, "DEVICE_ADDRESS")
            out["address"] = f"{a.get('ADDRESS', '')}:{a.get('PORT', '')}"
        else:
            out["port"] = self.hub.values(dev, "DEVICE_PORT").get("PORT", "")
        return out

    def switch_connection(self, via: str, address: str = "", port: int = 4030, usb_port: str = "",
                          remember: bool = True, force: bool = False) -> dict:
        """USB cable or the mount's network (TCP 4030): disconnect, change the way, connect. Not while it moves or
        tracks. A reconnection still means Home before it goes anywhere."""
        if via not in ("usb", "network"):
            raise ConfigError("via is usb or network")
        # the page's switch and the start-up keeper can run at once, the disconnect then times out and the
        # mount is left offline: one switch at a time
        if not self._switch_lock.acquire(blocking=False):
            raise DeviceError("a connection switch is under way: wait a few seconds")
        self.switching = True
        try:
            return self._switch_connection(via, address, port, usb_port, remember, force)
        finally:
            self.switching = False
            self.switched_at = time.time()
            self._switch_lock.release()

    def _switch_connection(self, via: str, address: str, port: int, usb_port: str, remember: bool,
                           force: bool = False) -> dict:
        dev = self.device()
        if not self.hub.prop(dev, "CONNECTION_MODE"):
            raise DeviceError("this mount's driver has only one way to connect")
        if self._busy.locked():
            raise DeviceError(f"the mount is busy ({self.op.name}): switch when it is idle")
        eod = self.hub.prop(dev, "EQUATORIAL_EOD_COORD")
        if (eod and eod.state == "Busy") or self.hub.values(dev, "TELESCOPE_TRACK_STATE").get("TRACK_ON"):
            raise DeviceError("the mount is moving or tracking: park it (or stop tracking) before switching")
        if via == "network" and not address:
            raise DeviceError("the mount's network address is not known yet (Mount network link)")
        to = self.cfg.devices.indi.timeout
        if remember:
            self.connection_file().write_text(json.dumps({"via": via, "utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        now = self.connection_now()
        if not force and now.get("via") == via and now.get("connected") and \
                (via == "usb" or now.get("address") == f"{address}:{port}"):
            return self.connection_now()   # (force: reconnect the same way: a link can be dead behind "connected")
        log.warning("mount connection: switching to %s%s", via, f" ({address}:{port})" if via == "network" else "")
        # the ZWO driver drops and redefines its properties when it disconnects, so "wait
        # until it confirms" timed out though it had disconnected: send, then watch the connection itself (as the
        # health watcher does)
        if self._connected(dev):
            self.hub.call(lambda c: c.send(dev, "CONNECTION", {"DISCONNECT": True}), timeout=10)
            end = time.monotonic() + 15
            while time.monotonic() < end and self._connected(dev):
                self.sleep(0.5)
            if self._connected(dev):
                raise DeviceError("the mount's driver did not disconnect: nothing changed")
        self.sleep(2.0)
        def put(name: str, values: dict, check) -> None:
            """Send and look for it applied (the driver redefines properties as the way changes: no "Ok" waited for).
            A newer driver: after a disconnect the property is gone for a moment: wait for it."""
            end0 = time.monotonic() + 10
            while time.monotonic() < end0 and not self.hub.prop(dev, name):
                self.sleep(0.3)
            if not self.hub.prop(dev, name):
                raise DeviceError(f"the mount's driver did not show {name} again after disconnecting")
            self.hub.call(lambda c: c.send(dev, name, values), timeout=10)
            end = time.monotonic() + 8
            while time.monotonic() < end and not check():
                self.sleep(0.3)
            if not check():
                raise DeviceError(f"the mount's driver did not take {name}: switch back, or check it")
        if via == "network":
            put("CONNECTION_MODE", {"CONNECTION_TCP": True, "CONNECTION_SERIAL": False},
                lambda: bool(self.hub.values(dev, "CONNECTION_MODE").get("CONNECTION_TCP")))
            end = time.monotonic() + 8   # the address property appears with the network way
            while time.monotonic() < end and not self.hub.prop(dev, "DEVICE_ADDRESS"):
                self.sleep(0.3)
            put("DEVICE_ADDRESS", {"ADDRESS": address, "PORT": str(port)},
                lambda: self.hub.values(dev, "DEVICE_ADDRESS").get("ADDRESS") == address)
        else:
            put("CONNECTION_MODE", {"CONNECTION_SERIAL": True, "CONNECTION_TCP": False},
                lambda: bool(self.hub.values(dev, "CONNECTION_MODE").get("CONNECTION_SERIAL")))
            if usb_port:
                put("DEVICE_PORT", {"PORT": usb_port}, lambda: self.hub.values(dev, "DEVICE_PORT").get("PORT") == usb_port)
        self.hub.call(lambda c: c.send(dev, "CONNECTION", {"CONNECT": True}), timeout=10)
        end = time.monotonic() + 30
        while time.monotonic() < end and not self._connected(dev):
            self.sleep(0.5)
        if not self._connected(dev):
            raise DeviceError(f"the mount did not connect by {via}: check it, or switch back")
        self._alarm(f"the mount is now connected by {'its network' if via == 'network' else 'the USB cable'}"
                    f"{f' ({address})' if via == 'network' else ''}: it is homed before it goes anywhere")
        return self.connection_now()

    def set_options(self, body: dict) -> dict:
        """{"custom_park": bool}: switch the ZWO driver's custom park on whenever a park position is saved, so
        Park goes straight there and never by Home (a fresh install can have it off, and then Park = Home).
        Off: AstroCave leaves the driver's setting as it is."""
        for k in self.options:
            if k in body:
                self.options[k] = bool(body[k])
        self.options_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.options_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.options, indent=2) + "\n")
        os.replace(tmp, self.options_file)
        self._custom_done = ""   # look again on the next pass
        return dict(self.options)

    def _custom_park(self, c: IndiClient, dev: str, episode: str) -> None:
        """Hub thread: with the option on and a park position saved, the driver's custom park is switched on (and
        its setting saved), once per connection."""
        if not self.options.get("custom_park") or self._custom_done == episode or self._busy.locked():
            return
        cp = c.get(dev, "CUSTOM_PARK_POSITION")
        if cp is None:
            return   # not a driver with a custom park (or not yet defined)
        if cp.values.get("SET"):
            self._custom_done = episode
            return
        if self.park_pos is None:
            return   # nothing saved yet: "Set park here" switches it on and stores the position in the mount
        try:
            self._custom_park_on(c, dev)
        except (DeviceError, OSError) as exc:
            log.warning("could not switch on the mount's own park: %s", exc)
            return
        self._custom_done = episode
        log.info("the mount's own park position is switched on: Park goes straight there, never by Home")

    def _custom_park_on(self, c: IndiClient, dev: str) -> None:
        c.send(dev, "CUSTOM_PARK_POSITION", {"SET": True})
        if c.get(dev, "CONFIG_PROCESS") is not None:
            c.send(dev, "CONFIG_PROCESS", {"CONFIG_SAVE": True})
        log.info("%s: custom park switched on (driver setting saved)", dev)

    def save_park(self) -> ParkPosition:
        """Remember where the mount is now as the park position."""
        dev = self.device()
        self._require_clock(dev)
        if not self.mount_key:
            raise DeviceError("the mount has not identified itself yet; wait a few seconds and retry")
        if self.mount_parks(dev) and self.firmware_parked(dev):
            # a mount locked in its own park ignores every command, so storing
            # the position in it fails ("TELESCOPE_PARK_OPTION reported Alert") and the page is stuck: locked and
            # "not parked". Release the lock first (Unpark: nothing moves, tracking stays off), then store.
            log.info("set park here: the mount is locked in its own park: releasing it first (nothing moves)")
            self.unpark()
            if self.firmware_parked(dev):
                raise DeviceError("the mount stays locked in its own park (Unpark did not release it): Unpark it in "
                                  "the ZWO app, then press Set park here again")
        pos = self._position(dev)
        eod = self.hub.prop(dev, "EQUATORIAL_EOD_COORD")
        if eod and eod.state == "Busy":
            raise DeviceError("the mount is moving; save the park position once it has stopped")
        if self.options.get("custom_park") and self.hub.prop(dev, "CUSTOM_PARK_POSITION") is not None \
                and not self.hub.values(dev, "CUSTOM_PARK_POSITION").get("SET"):
            self.hub.call(lambda c: self._custom_park_on(c, dev), timeout=self.cfg.devices.indi.timeout)
            self.hub.call(lambda c: c.wait_for(lambda: bool(c.get(dev, "CUSTOM_PARK_POSITION").values.get("SET")),
                                               self.cfg.devices.indi.timeout, "custom park on"),
                          timeout=self.cfg.devices.indi.timeout + 5)
        if self.mount_parks(dev):
            # the mount parks itself at the position stored in it: store this one there too, or Park goes back to
            # the old one and fails its check against this reference
            try:
                self.hub.call(lambda c: c.set(dev, "TELESCOPE_PARK_OPTION", {"PARK_CURRENT": True},
                                              timeout=self.cfg.devices.indi.timeout, expect=lambda p: True),
                              timeout=self.cfg.devices.indi.timeout + 5)
            except DeviceError as exc:
                said = [m.get("message", "") for m in self.hub.device_messages(dev)[-3:]]
                why = next((m for m in reversed(said) if "park" in m.lower()), str(exc))
                raise DeviceError(f"the mount did not take the new park position: {why}") from exc
        self.park_pos = ParkPosition(round(pos["ha_hours"], 5), round(pos["dec_deg"], 4), pos["pier_side"],
                                     round(pos["alt_deg"], 2), round(pos["az_deg"], 2),
                                     self.clock().strftime("%Y-%m-%dT%H:%M:%SZ"))
        self.hub.call(lambda c: c.set(dev, "TELESCOPE_TRACK_STATE", {"TRACK_OFF": True},
                                      timeout=self.cfg.devices.indi.timeout))
        self.parked = True  # it is, by definition, at the park position now (and no longer tracking)
        self._save()
        log.info("park position saved: %s", self.park_pos)
        return self.park_pos

    def park_here(self, alt_deg: float, az_deg: float, confirm: bool = False) -> Operation:
        """Go To a point picked on the sky map and, once there and stopped, make it the park position (in
        AstroCave and, when the mount parks itself, in the mount)."""
        if not confirm:
            raise DeviceError("a new park position moves the mount and changes where Park goes: it needs confirming")
        self._require_position_known()
        dev = self.device()
        if alt_deg < PARK_MIN_ALT_DEG:
            raise DeviceError(f"a park position can be no lower than {PARK_MIN_ALT_DEG:.0f} deg from the sky map; "
                              "go lower with the arrows, then press Set park here")
        lat, lon = self._site(dev)
        ra, dec = astro.radec_from_altaz(alt_deg, az_deg, lat, lon, self.clock())
        # a park is often at or below the horizon (e.g. alt -1.9), under the Go To limit: allowed only here,
        # confirmed by the user for this one move
        op = self.goto(ra, dec, confirm=True, label=f"new park position (alt {alt_deg:.0f}, az {az_deg:.0f})",
                       check_horizon=False, min_alt_deg=min(PARK_MIN_ALT_DEG, self.mcfg.min_goto_alt_deg))

        def finish() -> None:
            while op.state == "running":
                self.sleep(0.5)
            if op.state != "done":
                self._alarm(f"new park position not saved: the Go To {op.state} ({op.error or op.step})")
                return
            try:
                self.set_tracking(False)
                self.sleep(2.0)   # let it settle before reading where it is
                pos = self.save_park()
                log.info("new park position saved from the sky map: alt %.1f, az %.1f", pos.alt_deg, pos.az_deg)
            except Exception as exc:  # noqa: BLE001 - reported to the page
                self._alarm(f"new park position not saved: {exc}")
        threading.Thread(target=finish, name="park-here", daemon=True).start()
        return op

    def unpark(self) -> None:
        """Release the park (no motion; tracking stays off until asked)."""
        self._roof_still("unpark")
        dev = self.device()
        if self.mount_parks(dev):  # also releases the mount's own park state (:Spu#)
            self._unstick_driver_park(dev)
            self.hub.call(lambda c: c.set(dev, "TELESCOPE_PARK", {"UNPARK": True},
                                          timeout=self.cfg.devices.indi.timeout))
        else:
            self._clear_driver_park_flag(dev)
        self.parked = False
        self._save()
        self._driver_parked(dev, wait_s=5.0)   # back once the driver itself says so (a Go To may follow at once)
        if self.firmware_parked(dev):
            # parked by the mount maker's app: AstroCave's park method only clears its own flag. Ask the
            # driver to release the mount's park (AstroCave's lx200am5 patch sends :Spu# on every UNPARK), then check
            log.warning("unpark: the mount still says parked (its own park): asking the driver to release it")
            try:
                self.hub.call(lambda c: c.set(dev, "TELESCOPE_PARK", {"UNPARK": True},
                                              timeout=self.cfg.devices.indi.timeout))
            except Exception as exc:  # noqa: BLE001 - checked below either way
                log.warning("unpark: driver release: %s", exc)
            end = time.monotonic() + 6.0
            while self.firmware_parked(dev) and time.monotonic() < end:
                self.sleep(0.5)
            if self.firmware_parked(dev) and self.link_release is not None:
                # the mount maker's app's own Unpark, over the mount's network link
                log.warning("unpark: still parked: sending the ZWO app's Unpark over the network link")
                try:
                    if self.link_release():
                        log.info("unpark: released over the network link")
                except Exception as exc:  # noqa: BLE001
                    log.warning("unpark: network release: %s", exc)
            if self.firmware_parked(dev):
                # an alarm, not an error: the state has been seen to say parked on a mount that moved
                self._alarm("Unpark did not release the mount's own park (from the ZWO app?): if moves do nothing, "
                            "Unpark it in the ZWO app")
            else:
                log.info("unpark: the mount's own park released")

    def _driver_parked(self, dev: str, wait_s: float = 0.0) -> bool:
        """Does the driver still say parked? Waits up to ``wait_s`` for it to catch up. A Go To sent a
        second after Unpark can be refused ("the driver says the mount is parked") though the mount has unparked."""
        end = time.monotonic() + wait_s
        while True:
            park = self.hub.prop(dev, "TELESCOPE_PARK")
            parked = bool(park and park.values.get("PARK") and park.state != "Busy")
            if not parked or time.monotonic() >= end:
                return parked
            self.sleep(0.2)

    def park(self, wait: bool = False, roof_open: bool = False, direct: bool = False) -> Operation:
        """Slew to the saved park position, stop tracking, verify. Runs in the background.

        From anywhere but near the park position (or home), Park goes by Home first: the mount's own
        park from the Sun near the meridian can take the long way round, where something can snag or strain (a
        snag once reset the mount, the power box and both cameras). From home the way to park is short and known.
        Home points the scope at the pole, so it needs ``roof_open`` (the page asks); ``direct``: the user chose
        the mount's own route anyway."""
        self._roof_still("park")
        dev = self.device()
        self._require_position_known(park=True)
        by_mount = self.mount_parks(dev)
        if self.park_pos is None and not by_mount:
            raise DeviceError("no park position saved: move the mount to a safe park position and save it first")
        self._require_no_stall()
        ms = self.mount_status(dev) if by_mount else None
        if ms and ms["homed"] is False:
            # only noted: :Gh# has read 0 with the mount parked after a Home earlier, so "homed since
            # power-up" is not confirmed, and a refused Park is worse than one checked on arrival (_park_run
            # compares where it stops with the saved park position)
            log.warning("parking with the mount's home flag (:Gh#) at 0")
        self._require_clock(dev)
        if self.park_pos is not None:
            self._check_sun(dev, self._park_target(dev))
        via_home = bool(self.reconnected) or (not direct and self._park_needs_home(dev))
        if not by_mount and self._park_axes_way(dev) and not via_home:
            pos = self._position(dev)
            err = self._park_error_deg(pos)
            via_home = err is None or err > PARK_NEAR_DEG   # the single-axis way starts from home
        if via_home and not roof_open and self._at_home_now(dev):
            # the mount is AT home already, so Home first raises nothing, and from home to the park the tube only
            # lowers: no "Confirm the roof is open" question. Not when the position may be lost (power loss,
            # reconnect): then where it says it points is not trusted, and the roof question stays.
            log.info("park: already at home (Dec %.1f): no roof question", self._position(dev)["dec_deg"])
            roof_open = True
        if via_home and not roof_open and not by_mount and self._park_axes_way(dev):
            # this park has no "mount's own route" to offer
            raise DeviceError("Park goes by Home first (this mount parks below the horizon by single axes from Home, "
                              "there is no other route): the scope rises to point at the pole. Confirm the roof is "
                              "open; at Home already, Park needs no confirming")
        if via_home and not roof_open:
            raise DeviceError("Park goes by Home first (the short, known way to park from anywhere): the scope rises "
                              "to point at the pole. Confirm the roof is open, or park by the mount's own route")
        if not self._busy.acquire(blocking=False):
            raise DeviceError(f"the mount is busy ({self.op.name})")
        self._cancel.clear()
        self.op = Operation("park", "running", "starting", started_utc=self._utc())
        log.info("park started (%s%s)", "mount park position" if by_mount else "AstroCave park position",
                 ", by Home first" if via_home else "")
        run = self._park_run_mount if by_mount else self._park_run
        th = threading.Thread(target=self._park_via_home if via_home else run, args=(dev, run) if via_home else (dev,),
                              name="mount-park", daemon=True)
        th.start()
        if wait:
            th.join()
        return self.op

    def _at_home_now(self, dev: str) -> bool:
        """At home already (pointing at the pole), with a position AstroCave trusts."""
        if self.reconnected or self.position_lost or self.hub.prop(dev, "TELESCOPE_HOME") is None:
            return False
        try:
            return abs(self._position(dev)["dec_deg"]) >= HOME_DEC_DEG
        except Exception:  # noqa: BLE001 - not known: not at home
            return False

    def _park_axes_way(self, dev: str) -> bool:
        """AstroCave's own park below the horizon, on a mount with a home: by single axes from home,
        never a Go To (the mount's route below the horizon is its own)."""
        return (self.park_pos is not None and self.hub.prop(dev, "TELESCOPE_HOME") is not None
                and self.park_pos.alt_deg < 0.0)

    def _park_needs_home(self, dev: str) -> bool:
        """Not near the park position and not at home: Home first. A mount without a home command parks as before."""
        if self.hub.prop(dev, "TELESCOPE_HOME") is None:
            return False
        try:
            pos = self._position(dev)
        except Exception:  # noqa: BLE001 - position unknown: the safe way
            return True
        err = self._park_error_deg(pos)
        if err is not None and err <= PARK_NEAR_DEG:
            return False
        return abs(pos["dec_deg"]) < HOME_DEC_DEG

    def _park_via_home(self, dev: str, run: Callable[[str], None]) -> None:
        """Home, check the mount says it is there, then park (``run`` releases the mount when it ends)."""
        try:
            # a mount the driver has parked itself (its own park after a failed one) refuses Home
            # ("Cannot home while parked"): release the driver's park flag first, as Unpark does (no motion)
            if self._driver_parked(dev):
                self.op.step = "clearing driver park flag"
                self._unstick_driver_park(dev)
                self._clear_driver_park_flag(dev)
                if self._driver_parked(dev, wait_s=5.0):
                    raise DeviceError("the driver still says parked after Unpark: Home refused")
            self.op.step = "going home first (the short way to park from anywhere)"
            self._phase("Home")
            pos = self._go_home(dev)
            if abs(pos["dec_deg"]) < HOME_DEC_DEG:
                raise DeviceError(f"after Home the mount says Dec {pos['dec_deg']:.1f}, not the pole: stopped "
                                  "(it may be lost: home it with ZWO's app, then park)")
            log.info("park: at home (Dec %.2f); now to the park position", pos["dec_deg"])
            if self.reconnected or self.position_lost:
                self._position_found(self.mount_key or dev, pos["ha_hours"], pos["dec_deg"], "Home on the way to park")
        except _Cancelled:
            log.info("park cancelled at home: stopped by request")
            self.op.state, self.op.step = "cancelled", "stopped by request"
            self._park_home_end(dev)
            return
        except Exception as exc:  # noqa: BLE001 - reported through the operation
            log.error("park (by Home) failed: %s", exc)
            try:
                self.hub.call(lambda c: self._abort(c, dev))
            except Exception:  # noqa: BLE001
                log.exception("abort after a failed home also failed")
            self.op.state, self.op.error = "failed", str(exc)
            self._alarm(f"park failed going home: {exc}")
            self._park_home_end(dev)
            return
        self._acave_homing = False
        run(dev)

    def _park_home_end(self, dev: str) -> None:
        p = self.hub.prop(dev, "TELESCOPE_HOME")
        if p and p.state == "Busy":
            self._guard_tripped.add("TELESCOPE_HOME")
        self._acave_homing = False
        self.op.finished_utc = self._utc()
        self._busy.release()

    def _go_home(self, dev: str) -> dict:
        """The mount to its home position and back to "at home"; its position then. Raises on error or STOP."""
        self._unstick_driver_park(dev)
        self.op.step = "stopping tracking"
        self._tracking_off(dev)
        self._acave_homing = True
        self.op.step = "moving to home"
        try:
            at0 = self._position(dev)
        except DeviceError:
            at0 = None
        self.hub.call(lambda c: c.send(dev, "TELESCOPE_HOME", {"GO": True}))
        start = time.monotonic()
        started = at0 is None
        while True:
            if self._cancel.is_set():
                raise _Cancelled
            self.sleep(0.5)
            if not started:
                # a mount parked from the mount maker's app ignores Home (parked inside the mount), and the page would
                # say "moving to home" for minutes before a timeout. A mount that has not started and says it is
                # parked is said at once
                eod = self.hub.prop(dev, "EQUATORIAL_EOD_COORD")
                try:
                    now = self._position(dev)
                    moved = astro.separation_deg(now["ha_hours"], now["dec_deg"], at0["ha_hours"], at0["dec_deg"]) > 0.3
                except DeviceError:
                    moved = False
                if moved or (eod is not None and eod.state == "Busy"):
                    started = True
                elif time.monotonic() - start > HOME_START_S and (self.mount_status(dev) or {}).get("state") == "parked":
                    raise DeviceError("the mount did not start for Home: its own software (ZWO's app) has it parked, and a "
                                      "mount parked there ignores Home. It stands where that app parked it. To park it at "
                                      "AstroCave's position: unpark it in ZWO's app, then Park here")
            p = self.hub.prop(dev, "TELESCOPE_HOME")
            if p and p.state == "Alert":
                raise DeviceError("the mount reported an error going home")
            if p and p.state == "Ok" and time.monotonic() - start > 1.0 and self._at_pole_and_still(dev):
                break  # the driver saw the mount's "at home" status, and the mount is there and stopped
            if time.monotonic() - start > self.mcfg.park_timeout_s:
                raise DeviceError(f"the mount did not reach home within {self.mcfg.park_timeout_s:.0f} s")
        self._sync_lost("Home")   # every Home (the button, Park's way by Home, a park's second try)
        return self._position(dev)

    def _at_pole_and_still(self, dev: str) -> bool:
        """The driver's HOME can still be "Ok" from an earlier Home, so a park's Home would count as
        done after one second while the mount is still moving; AstroCave would then take its own Home for
        another program's and stop it. Done means the mount says the pole and is not moving."""
        eod = self.hub.prop(dev, "EQUATORIAL_EOD_COORD")
        if eod is None or eod.state == "Busy":
            return False
        try:
            return abs(self._position(dev)["dec_deg"]) >= 89.0   # home is the pole itself (Dec 90)
        except DeviceError:
            return False

    def home(self, confirm: bool = False, wait: bool = False) -> Operation:
        """Send the mount to its home position (counterweight down, pointing at the pole).

        Home is the mount's highest position, which can hit a closed roll-off roof, so the caller
        must confirm (the web page asks) and the mount must not be parked. Runs in the background;
        STOP cancels it.
        """
        self._roof_still("send the mount Home")
        if not confirm:
            raise DeviceError("home needs confirming: it raises the scope to its highest position "
                              "(make sure the roof is open and nothing can snag)")
        dev = self.device()
        if self.hub.prop(dev, "TELESCOPE_HOME") is None:
            raise DeviceError(f"{dev} has no home command")
        if self.parked and self.park_pos:
            # after a power loss a mount can be flagged parked yet put itself far from its park position (the scope
            # has not moved: its idea of where it points is lost). Home would be refused ("unpark it first"). A park flag that its position does not
            # bear out is not a park to keep: released (no motion), then Home, which finds the true position
            try:
                err = self._park_error_deg(self._position(dev))
            except DeviceError:
                err = None
            if err is not None and err > max(5.0, 3 * self.mcfg.park_tolerance_deg):
                log.warning("home: flagged parked but %.1f deg from the park position: unparking (no motion) to Home",
                            err)
                self.unpark()
        self._require_unparked()
        if self._driver_parked(dev, wait_s=5.0):
            raise DeviceError("the driver says the mount is parked; press Unpark first")
        if not self._busy.acquire(blocking=False):
            raise DeviceError(f"the mount is busy ({self.op.name})")
        self._cancel.clear()
        self.op = Operation("home", "running", "starting", started_utc=self._utc())
        log.info("home started (confirmed by the user)")
        th = threading.Thread(target=self._home_run, args=(dev,), name="mount-home", daemon=True)
        th.start()
        if wait:
            th.join()
        return self.op

    def _home_run(self, dev: str) -> None:
        try:
            pos = self._go_home(dev)
            self.op.state = "done"
            self.home_utc = self._utc()   # a Home drops the mount's sync (the Sun's offset is applied again)
            self.op.step = f"at home (alt {pos['alt_deg']:.1f}, az {pos['az_deg']:.1f}, Dec {pos['dec_deg']:.2f})"
            log.info("home done: %s", self.op.step)
            if self.position_lost or self.reconnected:
                self._position_found(self.mount_key or dev, pos["ha_hours"], pos["dec_deg"], "AstroCave's Home")
        except _Cancelled:
            log.info("home cancelled: stopped by request")
            self.op.state, self.op.step = "cancelled", "stopped by request"
        except Exception as exc:  # noqa: BLE001 - reported through the operation
            log.error("home failed: %s", exc)
            try:
                self.hub.call(lambda c: self._abort(c, dev))
            except Exception:  # noqa: BLE001
                log.exception("abort after a failed home also failed")
            self.op.state, self.op.error = "failed", str(exc)
            self._alarm(f"home failed: {exc}")
        finally:
            # A stopped home can leave the driver's HOME Busy for a moment. That is AstroCave's own (stopped)
            # move, not some other program's: don't let the guard report it as one.
            p = self.hub.prop(dev, "TELESCOPE_HOME")
            if p and p.state == "Busy":
                self._guard_tripped.add("TELESCOPE_HOME")
            self._acave_homing = False
            self.op.finished_utc = self._utc()
            self._busy.release()

    def calibration_target(self, target_ra: float | None = None, target_dec: float | None = None) -> dict:
        """A good place to calibrate guiding for a target (JNow): near Dec 0, on the target's side of the meridian.

        Calibrate at the closest meridian / equator point of the object's quadrant. On the
        target's side, calibration and guiding share a pier side (no flip of the calibration in between: a reversed
        north can hide there). Half an hour from the meridian: a calibration takes a few minutes, so an
        eastern spot still has plenty of time before the meridian limit. The spot must be above the horizon line;
        if Dec 0 is not, it steps toward the target's declination, then an hour from the meridian. With no target,
        or nothing reachable on its side: Dec 0, half an hour west (it tracks away from the meridian).
        """
        dev = self.device()
        _, lon = self._site(dev)
        tries: list[tuple[float, float, str]] = []
        if target_ra is not None and target_dec is not None:
            side = -1.0 if astro.hour_angle(self.clock(), lon, target_ra) < 0 else 1.0
            name = "east" if side < 0 else "west"
            decs = [0.0]
            step = 10.0 if target_dec >= 0 else -10.0
            d = step
            while abs(d) <= min(abs(target_dec), 50.0):   # toward the target, within PHD2's reliable range
                decs.append(d)
                d += step
            for ha in (0.5, 1.0):
                for dec in decs:
                    tries.append((side * ha, dec, f"guide-calibration point (Dec {dec:+.0f}, {ha:g} h {name} of the meridian, "
                                                  f"the target's side)"))
        tries.append((0.5, 0.0, "guide-calibration point (Dec 0, just west of the meridian)"))
        first = None
        for ha, dec, label in tries:
            ra = astro.ra_from_ha(self.clock(), lon, ha)
            d = self.describe_target(ra, dec, label)
            d.setdefault("ra_hours", ra)
            d["dec_deg"] = dec
            d["ha_hours"] = ha
            first = first or d
            if not d.get("problem"):
                return d
        return first

    def describe_target(self, ra_hours: float, dec_deg: float, label: str = "", check_horizon: bool = True,
                        sun_ok: bool = False, min_alt_deg: float | None = None) -> dict:
        """Where a JNow target is now: alt/az, and whether a goto there is allowed. ``sun_ok``: solar mode is on
        (every telescope on the mount is solar-filtered, confirmed by the user), so the Sun limit does not apply."""
        dev = self.device()
        lat, lon = self._site(dev)
        ha = astro.hour_angle(self.clock(), lon, ra_hours)
        alt, az = astro.altaz(ha, dec_deg, lat)
        sra, sdec = astro.sun_radec(self.clock())
        sun = astro.separation_deg(ra_hours, dec_deg, sra, sdec)
        problem = ""
        floor = self.mcfg.min_goto_alt_deg if min_alt_deg is None else min_alt_deg
        if alt < floor:
            problem = f"the target is at altitude {alt:.0f} deg (limit {floor:.0f})"
        elif sun < self.mcfg.sun_avoid_deg and not sun_ok:
            problem = f"the target is {sun:.0f} deg from the Sun (limit {self.mcfg.sun_avoid_deg:.0f})"
        hz = self.horizon_alt(az) if self.horizon_alt else 0.0
        behind = alt < hz
        if not problem and check_horizon and behind:
            problem = (f"the target is behind the local horizon (altitude {alt:.0f} deg; trees or buildings up to "
                       f"{hz:.0f} deg at azimuth {az:.0f})")
        belt = astro.geo_belt_dec(ha, lat)
        in_belt = belt is not None and abs(dec_deg - belt) <= GEO_BELT_NEAR_DEG
        return {"label": label, "ra_hours": ra_hours, "dec_deg": dec_deg, "ha_hours": ha, "alt_deg": round(alt, 1),
                "az_deg": round(az, 1), "sun_deg": round(sun, 0), "problem": problem,
                "geo_belt": in_belt, "geo_belt_dec": None if belt is None else round(belt, 1),
                "note": (f"in the geostationary belt (Dec {belt:.1f}° here): expect faint east-west satellite trails in "
                         "long frames; they cannot be dodged, so stack with rejection (sigma clipping) to remove them")
                if in_belt else "",
                # only the local horizon is in the way: the page offers "Go To anyway"
                "horizon_only": bool(problem) and behind and alt >= self.mcfg.min_goto_alt_deg
                and (sun >= self.mcfg.sun_avoid_deg or sun_ok), "horizon_alt_deg": round(hz, 1)}

    def _sidereal_rate(self, dev: str) -> None:
        """The sidereal tracking rate, if the driver has rates and another one (lunar, solar) is set."""
        try:
            modes = self.hub.values(dev, "TELESCOPE_TRACK_MODE")
            if modes and not modes.get("TRACK_SIDEREAL") and "TRACK_SIDEREAL" in modes:
                self.hub.call(lambda c: c.set(dev, "TELESCOPE_TRACK_MODE", {"TRACK_SIDEREAL": True},
                                              timeout=self.cfg.devices.indi.timeout))
                log.info("%s: back to sidereal tracking for the Go To (was %s)", dev,
                         next((k for k, v in modes.items() if v), "?"))
        except Exception as exc:  # noqa: BLE001 - the Go To goes on; the rate is said in the log
            log.warning("%s: could not set sidereal tracking: %s", dev, exc)

    def goto(self, ra_hours: float, dec_deg: float, confirm: bool = False, label: str = "", j2000: bool = False,
             wait: bool = False, check_horizon: bool = True, sun_ok: bool = False,
             min_alt_deg: float | None = None, sidereal: bool = True) -> Operation:
        """Slew to RA/Dec and track there. Runs in the background; STOP cancels it. ``sun_ok`` only from solar
        mode (solar.py), never from a request. ``sidereal``: track at the sidereal rate (after a
        Moon picture the lunar rate can stay set and a plan's next Go To would keep it); False keeps the rate set
        (the Sun and the Moon set theirs first, and a meridian flip keeps the one it has)."""
        if not confirm:
            raise DeviceError("a goto needs confirming: it can move the mount a long way")
        self._roof_still("Go To")
        why = self.roof_block() if self.roof_block else ""
        if why:
            raise DeviceError(f"refusing the goto: {why}")
        if not (0 <= ra_hours < 24 and -90 <= dec_deg <= 90):
            raise ConfigError("RA must be 0-24 h and Dec -90..90 deg")
        if j2000:
            ra_hours, dec_deg = astro.precess_from_j2000(ra_hours, dec_deg, self.clock())
        dev = self.device()
        self._require_position_known()
        self._require_unparked()
        if self._driver_parked(dev, wait_s=5.0):
            raise DeviceError("the driver says the mount is parked; press Unpark first")
        self._require_clock(dev)
        where = self.describe_target(ra_hours, dec_deg, label, check_horizon, sun_ok, min_alt_deg)
        if where["problem"]:
            raise DeviceError(f"refusing the goto: {where['problem']}")
        if not check_horizon and self.horizon_alt and where["alt_deg"] < self.horizon_alt(where["az_deg"]):
            log.warning("goto %s behind the local horizon at the user's request (alt %.0f, horizon %.0f)",
                        label or "target", where["alt_deg"], self.horizon_alt(where["az_deg"]))
        if not self._busy.acquire(blocking=False):
            raise DeviceError(f"the mount is busy ({self.op.name})")
        if sidereal:
            self._sidereal_rate(dev)
        self._cancel.clear()
        self.last_goto = {"ra_hours": ra_hours, "dec_deg": dec_deg, "label": label,
                          "utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ")}
        self.op = Operation("goto", "running", "starting", started_utc=self._utc())
        miss = self.pointing_miss
        if miss is not None and not miss.get("synced_utc"):
            # said before the next Go To, not after it misses again
            self.op.step = (f"starting (the last Go To, {miss.get('label') or 'a target'} at {miss['utc']}, ended "
                            f"{miss['deg']:.1f} deg off and the mount has not been synced since)")
        log.info("goto %s: RA %.4f h, Dec %.3f deg (alt %.0f, az %.0f)", label or "target", ra_hours, dec_deg,
                 where["alt_deg"], where["az_deg"])
        th = threading.Thread(target=self._goto_run, args=(dev, ra_hours, dec_deg, label), name="mount-goto",
                              daemon=True)
        th.start()
        if wait:
            th.join()
        return self.op

    def _goto_run(self, dev: str, ra: float, dec: float, label: str) -> None:
        to = self.cfg.devices.indi.timeout
        for f in self.before_slew:
            try:
                f(label)
            except Exception as exc:  # noqa: BLE001 - the slew still goes ahead
                log.warning("before the slew to %s: %s", label or "target", exc)
        try:
            if self.hub.prop(dev, "ON_COORD_SET"):
                self.hub.call(lambda c: c.set(dev, "ON_COORD_SET", {"TRACK": True}, timeout=to))
            self.op.step = f"slewing to {label or 'target'} (RA {ra:.3f} h, Dec {dec:.2f} deg)"
            self.hub.call(lambda c: c.send(dev, "EQUATORIAL_EOD_COORD", {"RA": ra, "DEC": dec}))
            self._wait_slew(dev, self.mcfg.goto_timeout_s)
            self.sleep(1.0)
            pos = self._position(dev)
            err = astro.separation_deg(pos["ra_hours"], pos["dec_deg"], ra, dec)
            if err > 1.0:
                # the slew ended where the mount wanted; it is the pointing that is off. Kept
                # (shown before the next Go To) and the mount left tracking there: the Sun search takes it from here
                self.pointing_miss = {"deg": round(err, 2), "label": label, "utc": self._utc(),
                                      "target": {"ra_hours": ra, "dec_deg": dec},
                                      "mount_said": {"ra_hours": pos["ra_hours"], "dec_deg": pos["dec_deg"]}}
                raise _Missed(f"the mount stopped {err:.1f} deg from the target")
            self.op.state = "done"
            if self.last_goto is not None:   # the page knows a picture taken before this is of somewhere else
                self.last_goto["done_utc"] = self._utc()
            self.op.step = (f"at {label or 'target'}: alt {pos['alt_deg']:.1f}, az {pos['az_deg']:.1f}, "
                            f"{err * 60:.1f} arcmin from the target, tracking")
            log.info("goto done: %s", self.op.step)
        except _Cancelled:
            log.info("goto cancelled: stopped by request")
            self.op.state, self.op.step = "cancelled", "stopped by request"
        except _Missed as exc:
            log.error("goto missed: %s", exc)
            self.op.state, self.op.error = "failed", str(exc)
            self.op.step = "slew complete but off target: tracking here (a search can take it from here)"
            self._alarm(f"goto missed: {exc} (a pointing offset: the mount is tracking there; sync on the target, "
                        "e.g. Centre on the Sun or a plate solve)")
        except Exception as exc:  # noqa: BLE001 - reported through the operation
            log.error("goto failed: %s", exc)
            try:
                self.hub.call(lambda c: self._abort(c, dev))
            except Exception:  # noqa: BLE001
                log.exception("abort after a failed goto also failed")
            self.op.state, self.op.error = "failed", str(exc)
            self._alarm(f"goto failed: {exc}")
        finally:
            self.op.finished_utc = self._utc()
            self._busy.release()

    def sync(self, ra_hours: float, dec_deg: float) -> None:
        """Tell the mount it is pointing at RA/Dec (equinox of date), e.g. from a plate solve."""
        dev = self.device()
        to = self.cfg.devices.indi.timeout
        if self.hub.prop(dev, "ON_COORD_SET") is None:
            raise DeviceError(f"{dev} cannot sync (no ON_COORD_SET)")

        def do(c) -> None:
            c.set(dev, "ON_COORD_SET", {"SYNC": True}, timeout=to)
            try:
                c.set(dev, "EQUATORIAL_EOD_COORD", {"RA": ra_hours, "DEC": dec_deg}, timeout=to,
                      expect=lambda p: p.state != "Alert")
            finally:
                c.set(dev, "ON_COORD_SET", {"TRACK": True}, timeout=to)

        self.hub.call(do, timeout=3 * to + 5)
        log.info("synced the mount to RA %.4f h, Dec %.3f deg", ra_hours, dec_deg)
        if self.pointing_miss is not None and not self.pointing_miss.get("synced_utc"):
            self.pointing_miss["synced_utc"] = self._utc()   # the offset is taken up: the next Go Tos land

    def _park_target(self, dev: str) -> tuple[float, float]:
        assert self.park_pos
        _, lon = self._site(dev)
        return astro.ra_from_ha(self.clock(), lon, self.park_pos.ha_hours), self.park_pos.dec_deg

    def _check_nudge_sun(self, dev: str, direction: str, deg: float) -> None:
        """A fast manual move sweeps up to ``deg`` along one axis: refuse it if either way along that axis (which
        way the axis turns depends on the pier side) passes within the Sun limit."""
        pos = self._position(dev)
        sra, sdec = astro.sun_radec(self.clock())
        steps = max(2, int(deg / 0.5) + 1)
        closest = 180.0
        for sign in (1, -1):
            for i in range(steps + 1):
                d = sign * deg * i / steps
                if direction in ("north", "south"):
                    ra, dec = pos["ra_hours"], pos["dec_deg"] + d
                    if abs(dec) > 90:  # over the pole: the other side of it
                        ra, dec = (ra + 12) % 24, (180 if dec > 0 else -180) - dec
                else:
                    ra, dec = (pos["ra_hours"] + d / 15.0) % 24, pos["dec_deg"]
                closest = min(closest, astro.separation_deg(ra, dec, sra, sdec))
        if closest < self.mcfg.sun_avoid_deg:
            raise DeviceError(f"refusing: a fast move this way could pass {closest:.0f} deg from the Sun (limit "
                              f"{self.mcfg.sun_avoid_deg:.0f}). Use {FAST_NUDGE_X:g}x or slower here, or solar mode "
                              "for a solar-filtered rig")

    def _check_sun(self, dev: str, target: tuple[float, float]) -> None:
        sra, sdec = astro.sun_radec(self.clock())
        sep = astro.separation_deg(target[0], target[1], sra, sdec)
        if sep < self.mcfg.sun_avoid_deg:
            raise DeviceError(f"refusing: the target is {sep:.0f} deg from the Sun (limit {self.mcfg.sun_avoid_deg:.0f})")

    def _utc(self) -> str:
        return self.clock().strftime("%Y-%m-%dT%H:%M:%SZ")

    def _park_run(self, dev: str) -> None:
        if not self.op.timing:   # a park by Home has timed its Home already
            self._phase("start")
        try:
            self.parked = False
            self._save()
            self.op.step = "clearing driver park flag"
            self._clear_driver_park_flag(dev)
            if self._park_axes_way(dev):
                self._park_axes_on_side(dev)
            else:
                ra, dec = self._park_target(dev)
                self.op.step = f"slewing to park (RA {ra:.4f} h, Dec {dec:.3f} deg)"
                self.hub.call(lambda c: c.send(dev, "EQUATORIAL_EOD_COORD", {"RA": ra, "DEC": dec}))
                self._wait_slew(dev)
            self._phase("stop and verify")
            self.op.step = "stopping tracking"
            self._tracking_off(dev)
            self.op.step = "verifying position"
            self.sleep(2.0)
            pos = self._position(dev)
            err = self._park_error_deg(pos)
            assert self.park_pos and err is not None
            if err > self.mcfg.park_tolerance_deg:
                raise DeviceError(f"park not verified: the mount is {err:.2f} deg from the park position "
                                  f"(limit {self.mcfg.park_tolerance_deg})")
            if not self._pier_ok(pos):
                raise DeviceError(f"park not verified: mount is on {pos['pier_side']}, park was saved on "
                                  f"{self.park_pos.pier_side}")
            self.parked = True
            self._save()
            self._sync_lost("Park")
            took = self._timing_text()
            self.op.state, self.op.step = "done", f"parked ({err:.2f} deg from the saved position)" + \
                (f"; took {took}" if took else "")
            log.info("park done: %s", self.op.step)
        except _Cancelled:
            log.info("park cancelled: stopped by request")
            self.op.state, self.op.step = "cancelled", "stopped by request"
        except Exception as exc:  # noqa: BLE001 - reported through the operation
            log.error("park failed: %s", exc)
            try:
                self.hub.call(lambda c: self._abort(c, dev))
            except Exception:  # noqa: BLE001
                log.exception("abort after a failed park also failed")
            self.op.state, self.op.error = "failed", str(exc)
            self._alarm(f"park failed: {exc}")
        finally:
            self.op.finished_utc = self._utc()
            self._busy.release()

    def _park_run_mount(self, dev: str) -> None:
        """Park with the mount's own park command (patched driver), then check the result."""
        try:
            self.parked = False
            self._save()
            self._unstick_driver_park(dev)
            self.op.step = "stopping tracking"  # the mount ignores its park command while tracking
            self._tracking_off(dev)
            self.op.step = "asking the mount to park (its stored park position)"
            self.hub.call(lambda c: c.send(dev, "TELESCOPE_PARK", {"PARK": True}))
            self.op.step = "parking: waiting for the mount to arrive and stop"
            pos = self._wait_mount_parked(dev)
            self.op.step = "stopping tracking"
            self._tracking_off(dev)
            if self.park_pos is None:
                self.parked = True
                self._save()
                self._sync_lost("Park")
                self.op.state, self.op.step = "done", ("parked by the mount (no AstroCave reference position saved to "
                                                       "check against: use Set park here once while parked)")
                log.info("park done: %s", self.op.step)
                return
            err = self._park_error_deg(pos)
            assert err is not None
            if err > self.mcfg.park_tolerance_deg:
                freed = self._release_after_failed_park(dev)
                raise DeviceError(
                    f"the mount stopped at its own park position (alt {pos['alt_deg']:.1f}, az {pos['az_deg']:.1f}), "
                    f"{err:.2f} deg from AstroCave's reference (alt {self.park_pos.alt_deg:.1f}, "
                    f"az {self.park_pos.az_deg:.1f}). {freed}If where it is now is the safe park position, press "
                    "Set park here; otherwise set the mount's park position in ZWO's app")
            if not self._pier_ok(pos):
                freed = self._release_after_failed_park(dev)
                raise DeviceError(f"the mount parked on {pos['pier_side']}, the reference is "
                                  f"{self.park_pos.pier_side}, away from HA +-12 h: not the park. {freed}")
            self.parked = True
            self._save()
            self._sync_lost("Park")
            self.op.state, self.op.step = "done", f"parked by the mount ({err:.2f} deg from the reference)"
            log.info("park done: %s", self.op.step)
        except _Cancelled:
            log.info("park cancelled: stopped by request")
            self.op.state, self.op.step = "cancelled", "stopped by request"
        except Exception as exc:  # noqa: BLE001 - reported through the operation
            log.error("park failed: %s", exc)
            self.op.state, self.op.error = "failed", str(exc)
            self._alarm(f"park failed: {exc}")
        finally:
            self.op.finished_utc = self._utc()
            self._busy.release()

    def _release_after_failed_park(self, dev: str) -> str:
        """A park that ends at the mount's own park, off AstroCave's reference, leaves the mount
        locked (it ignores every command) while AstroCave says "not parked": the page can do nothing. Release the
        lock (Unpark: nothing moves, tracking stays off) and say so; never leave it locked and not parked."""
        try:
            if self.firmware_parked(dev):
                self.unpark()
            if self.firmware_parked(dev):
                return "The mount is still locked in its own park: Unpark it in the ZWO app. "
            return "Its own park lock is released (nothing moved, tracking off), so the page controls it again. "
        except Exception as exc:  # noqa: BLE001 - reported in the park error
            log.warning("release after a failed park: %s", exc)
            return f"Its own park lock could not be released ({exc}): press Unpark. "

    def _unstick_driver_park(self, dev: str) -> None:
        """A driver still in its 'parking' state turns the next park/unpark request into an abort."""
        p = self.hub.prop(dev, "TELESCOPE_PARK")
        if p and p.state == "Busy":
            log.warning("the driver was still in a parking state; clearing it first")
            self.hub.call(lambda c: c.send(dev, "TELESCOPE_ABORT_MOTION", {"ABORT": True}))
            self.sleep(1.5)

    def _wait_mount_parked(self, dev: str, still_s: float = 3.0) -> dict:
        """Wait until the mount has stopped (and, with a reference, arrived there); return the position.

        Arrival is judged by AstroCave from the reported position, not by the driver's parked flag: the
        mount can pause between axis moves, and its "not slewing" status can show mid-park.
        """
        start = time.monotonic()
        last = self._position(dev)
        still_since: float | None = None
        while True:
            if self._cancel.is_set():
                raise _Cancelled
            self.sleep(0.5)
            pos = self._position(dev)
            moved = astro.separation_deg(pos["ha_hours"], pos["dec_deg"], last["ha_hours"], last["dec_deg"])
            last = pos
            now = time.monotonic()
            # the mount reports RA in whole seconds (0.004 deg steps), so allow a little more than that
            still_since = (still_since or now) if moved < 0.02 else None
            err = self._park_error_deg(pos)
            arrived = err is not None and err <= self.mcfg.park_tolerance_deg
            park = self.hub.prop(dev, "TELESCOPE_PARK")
            driver_parked = bool(park and park.values.get("PARK") and park.state != "Busy")
            if still_since is not None and now - still_since >= still_s:
                if arrived or driver_parked:
                    return pos  # with a reference, the caller checks the position
                if (now - start > self.stopped_elsewhere_after_s
                        and now - still_since >= self.stopped_elsewhere_still_s):
                    return pos  # stopped somewhere else for 10 s: report where (the caller checks)
            if now - start > self.mcfg.park_timeout_s:
                raise DeviceError(f"the mount did not settle at its park position within "
                                  f"{self.mcfg.park_timeout_s:.0f} s")

    def _wait_slew(self, dev: str, timeout_s: float | None = None) -> None:
        limit = timeout_s or self.mcfg.park_timeout_s
        start = time.monotonic()
        seen_busy = False
        while True:
            if self._cancel.is_set():
                raise _Cancelled
            p = self.hub.prop(dev, "EQUATORIAL_EOD_COORD")
            st = p.state if p else "Idle"
            if st == "Alert":
                raise DeviceError("the mount reported an error during the slew")
            if st == "Busy":
                seen_busy = True
            elif seen_busy or time.monotonic() - start > 5.0:
                return  # finished (or already there: no Busy within 5 s)
            if time.monotonic() - start > limit:
                raise DeviceError(f"the slew did not finish in {limit:.0f} s")
            self.sleep(0.5)


class _Cancelled(Exception):
    pass


class _Missed(DeviceError):
    """A Go To whose slew finished off target (a pointing offset): reported, the mount left tracking there."""
