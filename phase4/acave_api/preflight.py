"""Pre-flight check: is the rig ready for tonight? One pass over everything the night depends on.

Each item is ok, warn (works, but look at it) or fail (the night will go wrong), with what to do about it.
It only reads: nothing moves. The page shows it at the start of the night and before Autorun starts;
the clock is the one fix AstroCave applies itself (POST /api/preflight/fix/mount_clock), since setting the
mount's clock moves nothing.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .center import BROADBAND, solve_slot

NARROWBAND = re.compile(r"(h-?a|halpha|o-?iii|oiii|s-?ii|sii|duo|tri|quad|nbz|l-?enhance|l-?extreme|l-?ultimate|"
                        r"alp-?t|antt|\d+(\.\d+)?\s*nm)", re.I)


@dataclass
class Item:
    key: str
    title: str
    state: str  # ok | warn | fail
    detail: str
    fix: str = ""  # what to do (empty when ok)
    action: str = ""  # a fix AstroCave can apply itself (POST /api/preflight/fix/<action>)


def _dev(st: dict, role: str) -> dict:
    return (st.get("devices") or {}).get(role) or {}


SUN_MIN_ALT = 12.0          # a Sun watch starts above this
SUN_FOCUS_TOLERANCE = 100   # focuser steps from the last Sun focus before "focus the Sun first"
IDLE_SUNWATCH = (None, "", "off", "done", "stopped", "ended", "failed", "idle")


NO_FILTER_SLOTS = ("raw", "dark", "clear", "none", "")


def plan_filter_item(plan: dict | None, wheel: dict) -> Item | None:
    """A survey block can end up shooting through Raw by mistake, so at night every light target must
    name its filter; one that names none keeps whatever the wheel holds (Raw: no IR cut, not the reference nights'
    filter, no AAVSO TG). None: no wheel or no plan."""
    if not (wheel.get("names") and plan and plan.get("targets")):
        return None
    blank = [t.get("name", "?") for t in plan["targets"] if t.get("enabled", True)
             and any(r.get("kind", "light") == "light" and r.get("filter") is None and r.get("enabled", True)
                     for r in t.get("rows") or [])]
    cur = wheel.get("filter") or ""
    if not blank:
        return Item("plan_filters", "Plan filters", "ok", "every target names its filter")
    names = ", ".join(blank[:5]) + (" ..." if len(blank) > 5 else "")
    if cur.lower() in NO_FILTER_SLOTS:
        return Item("plan_filters", "Plan filters", "fail", f"{len(blank)} target(s) name no filter: {names}",
                    f"they would shoot through {cur or 'the wheel as it is'}: set their filter in the plan (e.g. UV-IR)")
    return Item("plan_filters", "Plan filters", "warn", f"{len(blank)} target(s) name no filter: {names}",
                f"they shoot through whatever the wheel holds ({cur})")


def mode_items(st: dict, mode: str, *, solar: dict | None = None, sunwatch: dict | None = None,
               plan: dict | None = None) -> list[Item]:
    """The start checks (also run as tools/start_checks.py RIG sun|night --fix) as the page's own: the Sun or the
    night ahead."""
    items: list[Item] = []
    add = items.append
    seq = (st.get("sequence") or {}).get("state")
    sw = sunwatch if sunwatch is not None else (st.get("sunwatch") or {})
    if mode == "sun" and seq in ("running", "waiting"):
        add(Item("plan", "Plan", "fail", f"a plan is {seq}", "stop it before the Sun (Autorun)"))
    if mode == "night" and sw.get("state") not in IDLE_SUNWATCH:
        add(Item("sunwatch", "Sun watch", "fail", f"the Sun watch is {sw.get('state')}", "stop it (Sun tab)"))
    rf = st.get("roof")
    if not rf:
        add(Item("roof", "Roof", "warn", "not watched on this rig", "check the roof yourself before starting"))
    else:
        src = {"declared": "your word via the roof script", "switches": "the end switches"}.get(rf.get("source") or "",
                                                                                              "the roof controller")
        add(Item("roof", "Roof", "ok" if rf.get("state") == "open" else "warn", f"{rf.get('state')} ({src})"
                 + (f": {rf['error']}" if rf.get("error") else ""), "" if rf.get("state") == "open" else
                 "the scope can still be readied under a closed roof; open it when the sky is ready"))
    dd = st.get("data_drive") or {}
    if dd:
        add(Item("data_drive", "Data drive", "ok" if dd.get("state") == "drive" else "warn",
                 f"{dd.get('state')} {dd.get('drive', '')}".strip(),
                 "" if dd.get("state") == "drive" else "frames go to the card until the drive is back"))
    w = st.get("wheel") or {}
    names = w.get("names") or []
    if names and w.get("connected", True):
        cur = w.get("filter") or ""
        if mode == "sun":
            want = names.index("Raw") + 1 if "Raw" in names else None
            ok = want is None or w.get("slot") == want
            add(Item("wheel_mode", "Filter for the Sun", "ok" if ok else "fail", f"on {cur or '?'}",
                     "" if ok else "the Sun goes through Raw (the solar filter is on the scope)", "" if ok else "wheel_sun"))
        else:
            ok = cur.lower() != "dark"
            add(Item("wheel_mode", "Filter for the night", "ok" if ok else "fail", f"on {cur or '?'}",
                     "" if ok else "the wheel is still on Dark (from calibration)", "" if ok else "wheel_night"))
            pf = plan_filter_item(plan, w)
            if pf is not None:
                add(pf)
    if mode == "sun":
        sol = solar or {}
        alt = ((sol.get("bodies") or {}).get("sun") or {}).get("alt_deg")
        if alt is not None:
            add(Item("sun_alt", "Sun altitude", "ok" if alt >= SUN_MIN_ALT else "warn", f"{alt:.1f} deg",
                     "" if alt >= SUN_MIN_ALT else f"a Sun watch starts above {SUN_MIN_ALT:g} deg"))
        if sol.get("problems"):
            add(Item("solar_setup", "Solar setup", "fail", "; ".join(map(str, sol["problems"]))[:300],
                     "Sun tab -> settings"))
        elif sol:
            add(Item("solar_setup", "Solar setup", "ok", str(sol.get("telescope") or "set")))
        cap = (sw.get("settings") or {}).get("max_recordings")
        if cap not in (None, 0):
            add(Item("sun_cap", "Sun watch recordings", "warn", f"capped at {cap}", "0 = no cap (Sun watch settings)"))
        last = sw.get("last_focus") or {}
        f = st.get("focuser") or {}
        if last.get("position") is not None and f.get("position") is not None:
            d = float(f["position"]) - float(last["position"])
            add(Item("sun_focus", "Sun focus", "ok" if abs(d) <= SUN_FOCUS_TOLERANCE else "warn",
                     f"focuser {f['position']:.0f}, {d:+.0f} from the last Sun focus ({last.get('utc', '?')[:10]})",
                     "" if abs(d) <= SUN_FOCUS_TOLERANCE else "Focus the Sun first"))
    else:
        c = st.get("camera") or {}
        if c.get("cooler_on") is not None:   # None: a camera with no cooler (e.g. an ASI432MM)
            add(Item("cooler_mode", "Cooler for the night", "ok" if c.get("cooler_on") else "fail",
                     "on" if c.get("cooler_on") else "off", "" if c.get("cooler_on") else "turn the cooler on",
                     "" if c.get("cooler_on") else "cooler"))
    return items


def check(st: dict, *, mount_time: dict | None, pi_offset_h: float, free_mb: float | None, min_free_mb: float,
          polar_latest: dict | None, solve_filter: str, sun_alt_deg: float | None, mode: str = "",
          solar: dict | None = None, sunwatch: dict | None = None, plan: dict | None = None) -> dict:
    """``st``: the full status (/api/status). The rest: what the status does not carry. ``mode`` "sun" or "night"
    adds the checks for that start (mode_items)."""
    items: list[Item] = []
    add = items.append
    if mode in ("sun", "night"):
        items.extend(mode_items(st, mode, solar=solar, sunwatch=sunwatch, plan=plan))

    # ---- mount
    m = st.get("mount") or {}
    if not m.get("connected"):
        add(Item("mount", "Mount", "fail", "not connected", "check its USB cable and power, then Settings -> Devices"))
    else:
        park = m.get("park") or {}
        if park.get("parked"):
            add(Item("mount", "Mount", "warn", "parked", "unpark it (Mount -> Unpark) when the sky is ready"))
        else:
            add(Item("mount", "Mount", "ok", "connected, unparked" + (", tracking" if m.get("tracking") else "")))
        if mount_time:
            try:
                off = float(mount_time.get("OFFSET"))
            except (TypeError, ValueError):
                off = None
            if off is not None and abs(off - pi_offset_h) > 0.01:
                add(Item("mount_clock", "Mount clock", "fail",
                         f"the mount reports time zone {off:+.2f} h, the Pi {pi_offset_h:+.2f} h: another app (e.g. the "
                         "ZWO app) set its clock; if its sky is off, gotos fail (\"below the horizon\")",
                         "let AstroCave set the clock; keep the ZWO app closed while AstroCave drives the mount",
                         "mount_clock"))
            elif not m.get("time_synced"):
                add(Item("mount_clock", "Mount clock", "warn", "not set by AstroCave since the mount connected",
                         "let AstroCave set the clock", "mount_clock"))
            else:
                add(Item("mount_clock", "Mount clock", "ok", f"set from the Pi (time zone {pi_offset_h:+.2f} h)"))
        recent = [a for a in (m.get("alarms") or []) if "goto failed" in str(a.get("text", ""))]
        if recent:
            add(Item("mount_alarms", "Mount alarms", "warn", f"{len(recent)} failed goto(s) recently: "
                     f"{recent[-1].get('text')}", "if gotos keep failing: close the ZWO app, check the mount clock "
                     "and park state; one test goto before the night"))

    # ---- main camera
    c = st.get("camera") or {}
    if not c.get("connected"):
        add(Item("camera", "Main camera", "fail", "not connected", "check its USB cable and 12 V power"))
    elif c.get("cooler_on") is None and c.get("temperature_c") is None:
        add(Item("camera", "Main camera", "ok", "connected (no cooler)"))
    else:
        t, target = c.get("temperature_c"), c.get("cooler_target_c")
        if not c.get("cooler_on"):
            to = f" to {target:.0f} C" if target is not None else " (to -10 C: no earlier target known)"
            add(Item("cooler", "Camera cooling", "warn", f"cooler off, sensor {t:.1f} C" if t is not None else "cooler off",
                     f"turn the cooler on{to} 10-15 minutes before imaging: darks match a set temperature",
                     "cooler"))
        elif t is not None and target is not None and t > target + 1.5:
            add(Item("cooler", "Camera cooling", "warn", f"cooling: {t:.1f} C, target {target:.0f} C "
                     f"({c.get('cooler_power_pct') or 0:.0f} % power)", "wait for it to reach the target before the "
                     "first light frame"))
        else:
            add(Item("cooler", "Camera cooling", "ok", f"{t:.1f} C (target {target:.0f} C)" if t is not None and
                     target is not None else "on"))

    # ---- filter wheel and plate solving
    w = st.get("wheel") or {}
    if w.get("device"):
        names = w.get("names") or []
        cur = w.get("filter") or ""
        slot = solve_slot(names, solve_filter)
        if not w.get("connected"):
            add(Item("wheel", "Filter wheel", "fail", "not connected", "check its USB cable"))
        elif slot:
            add(Item("solve_filter", "Solve filter", "ok", f"plate solves switch to {names[slot - 1]}, then back to "
                     f"your filter (now {cur or '?'})"))
        elif NARROWBAND.search(cur) and not BROADBAND.match(cur):
            add(Item("solve_filter", "Solve filter", "warn", f"{cur} looks narrowband and no broadband slot is "
                     "named Raw, L or Clear: short solve frames may show too few stars",
                     "name the empty or broadband slot 'Raw' (EFW -> names), or set a solve filter in the "
                     "centring settings"))
        else:
            add(Item("solve_filter", "Solve filter", "ok", f"solves use the filter in the wheel ({cur or '?'})"))
    center = st.get("center") or {}
    if center and not center.get("available", True):
        add(Item("solver", "Plate solver", "fail", "ASTAP is not installed", "run the phase 4 setup again"))
    optics = st.get("optics") or {}
    if optics and not (optics.get("main_focal_mm") or (optics.get("main") or {}).get("focal_mm")):
        add(Item("optics", "Focal length", "warn", "the main scope's focal length is not set",
                 "Settings -> Telescope (one plate solve also measures it)"))

    # ---- focuser
    f = st.get("focuser") or {}
    if f.get("device") and not f.get("connected"):
        add(Item("focuser", "Focuser", "fail", "not connected", "check its USB cable"))
    elif f.get("device"):
        add(Item("focuser", "Focuser", "ok", f"at {f.get('position')}" + (
            f", {f['temperature_c']:.1f} C" if isinstance(f.get("temperature_c"), (int, float)) else "")))

    # ---- guiding
    g = st.get("guide") or {}
    if g.get("enabled"):
        if not g.get("connected"):
            add(Item("guide", "Guiding", "fail", "PHD2 is not running", "AstroCave reconnects by itself when it is "
                     "back; if it stays down: sudo systemctl restart acave-phd2"))
        elif not g.get("equipment_connected"):
            add(Item("guide", "Guiding", "fail", "PHD2's camera or mount is not connected (it drops when the mount "
                     "driver reconnects)", "Fix it reconnects them (starting guiding does too); PHD2 may need to "
                     "calibrate again", "guide_equipment"))
        else:
            stars = ((g.get("frame") or {}).get("stats") or {}).get("stars")
            if isinstance(stars, int) and stars < 3 and (sun_alt_deg is None or sun_alt_deg < -12):
                add(Item("guide", "Guiding", "warn", f"the guide camera sees {stars} star(s)",
                         "clouds, dew on the guide scope, or its focus; try a longer guide exposure"))
            else:
                add(Item("guide", "Guiding", "ok", "PHD2 ready" + (f", {stars} stars in view" if isinstance(stars, int)
                                                                    else "")))

    # ---- power and dew
    pb = st.get("powerbox") or {}
    v = (pb.get("POWER_SENSORS") or {}).get("SENSOR_VOLTAGE")
    if isinstance(v, (int, float)):
        if v < 11.5:
            add(Item("power", "Power", "fail", f"{v:.1f} V in", "the supply or battery is low: the mount and cooler "
                     "need 12 V"))
        elif v > 14.8:
            add(Item("power", "Power", "warn", f"{v:.1f} V in", "check the supply: above 14.8 V"))
        else:
            add(Item("power", "Power", "ok", f"{v:.1f} V in"))
    d = st.get("dew") or {}
    if d.get("heater"):
        if d.get("error"):
            add(Item("dew", "Dew heater", "warn", d["error"], "check the dew heater settings"))
        elif d.get("mode") == "off" or not d.get("output_on", True):
            add(Item("dew", "Dew heater", "warn", "off", "turn it on (Power -> dew) or set it to auto"))
        else:
            add(Item("dew", "Dew heater", "ok", f"{d.get('mode')}, {d.get('percent', 0):.0f} %"
                     + (f": {d['reason']}" if d.get("reason") else "")))

    # ---- health, disk, sky
    for p in (st.get("health") or {}).get("problems") or []:
        add(Item("health", "Device health", "warn", str(p.get("text") if isinstance(p, dict) else p),
                 "see Settings -> Health"))
    if free_mb is not None:
        if free_mb < min_free_mb:
            add(Item("disk", "Disk space", "fail", f"{free_mb / 1024:.1f} GB free", "delete or copy off old images: "
                     "exposures stop below the limit"))
        elif free_mb < max(5 * min_free_mb, 10240):
            add(Item("disk", "Disk space", "warn", f"{free_mb / 1024:.1f} GB free", "about one night's frames left"))
        else:
            add(Item("disk", "Disk space", "ok", f"{free_mb / 1024:.0f} GB free"))
    wx = (st.get("weather") or {}).get("tonight") or {}
    if wx:
        clear, dark = wx.get("clear_hours"), wx.get("dark_hours")
        if isinstance(clear, (int, float)) and isinstance(dark, (int, float)) and dark:
            state = "ok" if clear >= dark * 0.6 else "warn" if clear > 0 else "fail"
            add(Item("weather", "Sky tonight", state, f"{clear:g} of {dark:g} dark hours clear by the forecast"
                     + (f", seeing {wx['best_seeing']}" if wx.get("best_seeing") else ""),
                     "" if state == "ok" else "check the Sky tab before starting"))
    rs = st.get("remote") or {}
    if (rs.get("settings") or {}).get("enabled"):
        r, where = rs.get("state") or {}, (rs.get("settings") or {}).get("kind")
        if rs.get("mounted") is False:
            add(Item("remote", "Remote storage", "fail", f"{rs['settings'].get('path')} is not mounted",
                     "plug in the drive or check the share; frames stay on the Pi until it is back"))
        elif r.get("state") == "error":
            add(Item("remote", "Remote storage", "warn", f"{where}: {r.get('last_error')}",
                     "Settings -> Remote storage -> Test; frames stay on the Pi meanwhile"))
        elif rs.get("free_gb") is not None and rs["free_gb"] < 20:
            add(Item("remote", "Remote storage", "warn", f"{rs['free_gb']:g} GB free on the target", "make room"))
        else:
            add(Item("remote", "Remote storage", "ok", f"{where}: {r.get('copied_total', 0)} files copied, "
                     f"{r.get('pending', 0)} waiting"))
    if polar_latest and polar_latest.get("enough"):
        tot = polar_latest.get("total_arcmin") or 0
        add(Item("polar", "Polar alignment", "ok" if tot < 5 else "warn",
                 f"{tot:.1f}' off by the guiding on {polar_latest.get('night')}",
                 "" if tot < 5 else "Guide -> Polar alignment"))

    order = {"fail": 0, "warn": 1, "ok": 2}
    worst = min((order[i.state] for i in items), default=2)
    return {"state": ["fail", "warn", "ok"][worst], "items": [asdict(i) for i in items],
            "counts": {k: sum(i.state == k for i in items) for k in order}}
