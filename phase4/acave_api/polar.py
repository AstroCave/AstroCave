"""Polar alignment from guiding: how far the mount's polar axis is off, measured while it guides anyway.

When the polar axis is off the celestial pole, a guide star drifts in declination. Taking the mount's
axis A as a small offset from the pole P, along x (from the pole towards the zenith, on the meridian) and
y (towards the east point), the star's Dec relative to the mount changes at

    dDec/dt = -w (x sin H + y cos H)         (w: Earth's rotation, H: the star's hour angle)

whatever the star's Dec (an axis too high makes a star in the east drift north), and RA periodic
error does not enter (it is all in RA). A star near the
meridian measures y (azimuth), one in the east or west measures x (altitude); guiding across a few hours
of hour angle, or on targets on both sides of the meridian, measures both. This is the classic drift
alignment, done from what PHD2 already logs instead of watching a star by hand.

What the star does in Dec is what PHD2 corrects: the sum of its Dec guide pulses (sky north +, at the
mount's guide rate) minus the star's offset from the lock position (PHD2 pulses north when the offset is
negative). Each stretch of steady guiding (no dither, lost star, slew or settling inside it) gives one
drift rate at its mean hour angle; refraction, which lifts a star more the lower it is, is taken out of
each before the fit. What is left over that is not polar error (guide scope flexure, Dec backlash,
seeing) shows as scatter, and the result's uncertainty says how far to trust it.

Errors are reported for the physical pole end of the axis (north or south) as altitude (+ too high) and
azimuth (+ the axis points east of the pole), in arcminutes on the sky; the knob turn in azimuth is
larger by 1/cos(latitude).
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from .files import write_atomic

W = 7.2921159e-5  # rad/s, Earth's rotation (sidereal)
SIDEREAL_H_PER_S = 1.00273791 / 3600.0  # hour angle advances this many hours per second
ARCSEC_PER_RAD = 206264.806
CHUNK_S = (300.0, 900.0)  # a stretch of steady guiding gives one drift rate: at least 5, at most 15 minutes
GAP_S = 30.0  # frames further apart than this break a stretch
MIN_ALT = 15.0  # below this refraction is too uncertain to take out
BAD_ARCSEC = 6.0  # a stretch whose Dec wanders more than this (RMS) about its trend is left out
CORR_S = 60.0  # seeing and wind make neighbouring frames alike over about a minute (for the uncertainty)


def refraction_arcsec(alt_deg: float) -> float:
    """Atmospheric refraction (Saemundsson, 10 C, 1010 hPa) at the true altitude."""
    a = max(alt_deg, 1.0)
    return 1.02 / math.tan(math.radians(a + 10.3 / (a + 5.11))) * 60.0


def _apparent_dec(ha_h: float, dec_deg: float, lat_deg: float) -> tuple[float, float]:
    """(Dec seen through the air, altitude) of a star at hour angle ``ha_h``."""
    h, d, p = math.radians(ha_h * 15.0), math.radians(dec_deg), math.radians(lat_deg)
    # local east, north, up of the star
    e = -math.cos(d) * math.sin(h)
    n = math.cos(p) * math.sin(d) - math.sin(p) * math.cos(d) * math.cos(h)
    u = math.sin(p) * math.sin(d) + math.cos(p) * math.cos(d) * math.cos(h)
    alt = math.degrees(math.asin(max(-1.0, min(1.0, u))))
    lift = math.radians(refraction_arcsec(alt) / 3600.0)
    horiz = math.hypot(e, n)
    if horiz < 1e-9:
        return dec_deg, alt
    a2 = math.radians(alt) + lift
    n2, u2 = n / horiz * math.cos(a2), math.sin(a2)   # (east does not enter Dec)
    sin_dec = math.cos(p) * n2 + math.sin(p) * u2
    return math.degrees(math.asin(max(-1.0, min(1.0, sin_dec)))), alt


def refraction_drift(ha_h: float, dec_deg: float, lat_deg: float, dt_s: float = 60.0) -> float:
    """How fast refraction alone moves the star in Dec (arcsec/s) at hour angle ``ha_h``."""
    a, _ = _apparent_dec(ha_h - dt_s / 2 * SIDEREAL_H_PER_S, dec_deg, lat_deg)
    b, _ = _apparent_dec(ha_h + dt_s / 2 * SIDEREAL_H_PER_S, dec_deg, lat_deg)
    return (b - a) * 3600.0 / dt_s


def stretches(steps: list[list], marks: list[list]) -> list[list[list]]:
    """Runs of steady guiding: no settling, dither, lost star or long gap inside, CHUNK_S long at most."""
    cuts = sorted(m[0] for m in marks if m[1] in ("dither", "star lost", "not settled", "calibrated", "start"))
    out: list[list[list]] = []
    cur: list[list] = []
    ci = 0
    for x in steps:
        t = x[0]
        broke = False
        while ci < len(cuts) and cuts[ci] <= t:
            ci += 1
            broke = True
        if x[6] or broke or (cur and t - cur[-1][0] > GAP_S) or (cur and t - cur[0][0] > CHUNK_S[1]):
            if cur:
                out.append(cur)
            cur = []
            if x[6]:
                continue
        cur.append(x)
    if cur:
        out.append(cur)
    return [c for c in out if c[-1][0] - c[0][0] >= CHUNK_S[0] and len(c) >= 30]


def drift_rates(session: dict, lat_deg: float, dec_rate: float) -> list[dict]:
    """One Dec drift rate per stretch of steady guiding in a session (refraction taken out).

    ``session``: a parsed guide log session with its steps, marks, pixel_scale, dec and ha (hours at the
    start); ``dec_rate``: arcsec per second of Dec guide pulse (the mount's guide rate)."""
    scale, dec, ha0, t0 = session.get("pixel_scale"), session.get("dec"), session.get("ha"), session["start"]
    if not scale or dec is None or ha0 is None or abs(dec) > 85:
        return []
    out = []
    for c in stretches(session["steps"], session["marks"]):
        a = np.array(c, float)
        t = a[:, 0]
        # where the star is in Dec (arcsec, sky north +, up to a constant): the pulses sent before this
        # frame (each frame's own pulse follows its measurement) minus the offset measured on it
        y = (np.cumsum(a[:, 4]) - a[:, 4]) / 1000.0 * dec_rate - a[:, 2] * scale
        tm = t - t.mean()
        span = t[-1] - t[0]
        slope, icpt = np.polyfit(tm, y, 1)
        resid = y - (slope * tm + icpt)
        if resid.std() > BAD_ARCSEC:   # clouds, wind or a bad star: it would only add noise
            continue
        n_eff = max(3.0, span / CORR_S)
        se = float(resid.std(ddof=2) * math.sqrt(12.0 / n_eff) / span)
        ha = ha0 + (t.mean() - t0) * SIDEREAL_H_PER_S
        ha = (ha + 12.0) % 24.0 - 12.0
        _, alt = _apparent_dec(ha, dec, lat_deg)
        if alt < MIN_ALT:
            continue
        refr = refraction_drift(ha, dec, lat_deg)
        out.append({"t": float(t.mean()), "minutes": round(span / 60.0, 1), "ha_h": round(ha, 3), "dec": dec,
                    "alt": round(alt, 1), "drift": float(slope), "refraction": refr, "rate": float(slope) - refr,
                    "se": max(se, 0.002), "session": session.get("id", "")})
    return out


def fit(rates: list[dict], lat_deg: float) -> dict:
    """Altitude and azimuth error (arcmin on the sky) from drift rates at their hour angles."""
    out: dict = {"stretches": len(rates), "minutes": round(sum(r["minutes"] for r in rates), 1)}
    if not rates:
        return {**out, "enough": False, "why": "no stretch of steady guiding of 5 minutes or more"}
    h = np.radians(np.array([r["ha_h"] for r in rates]) * 15.0)
    y = np.array([r["rate"] for r in rates]) / ARCSEC_PER_RAD  # rad/s
    s = np.array([r["se"] for r in rates]) / ARCSEC_PER_RAD
    a = np.stack([-W * np.sin(h), -W * np.cos(h)], axis=1) / s[:, None]
    b = y / s
    # a weak prior (1 degree) keeps the fit finite when the hour angles cover only one side
    prior = 1.0 / math.radians(1.0)
    ata = a.T @ a + np.eye(2) * prior ** 2
    cov = np.linalg.inv(ata)
    x = cov @ a.T @ b
    chi2 = float(((a @ x - b) ** 2).sum())
    dof = max(1, len(rates) - 2)
    infl = max(1.0, math.sqrt(chi2 / dof))  # more scatter than the stretches' own noise: widen the errors
    sig = np.sqrt(np.diag(cov)) * infl
    hemi = 1.0 if lat_deg >= 0 else -1.0  # the axis's physical pole end: north or south
    to_arcmin = 60.0 * 180.0 / math.pi
    alt, az = float(hemi * x[0] * to_arcmin), float(hemi * x[1] * to_arcmin)   # plain floats: sent as JSON
    alt_s, az_s = float(sig[0] * to_arcmin), float(sig[1] * to_arcmin)
    out.update(alt_arcmin=round(alt, 2), az_arcmin=round(az, 2), alt_sigma=round(alt_s, 2), az_sigma=round(az_s, 2),
               total_arcmin=round(math.hypot(alt, az), 2), az_turn_arcmin=round(az / max(0.05, math.cos(math.radians(lat_deg))), 2),
               ha_span_h=round(float(np.degrees(h.max() - h.min()) / 15.0), 2), scatter=round(infl, 2))
    good = 1.5  # arcmin: a component known better than this is worth acting on
    out["alt_known"], out["az_known"] = bool(alt_s <= good), bool(az_s <= good)
    out["enough"] = out["alt_known"] or out["az_known"]
    if not out["enough"]:
        out["why"] = "not enough guiding yet (or too much scatter) to say"
    return out


def advice(r: dict, lat_deg: float) -> list[str]:
    """What to turn, in words, for a fit."""
    if not r.get("enough"):
        return []
    north = lat_deg >= 0
    tips = []
    if r["alt_known"]:
        v = r["alt_arcmin"]
        tips.append(f"Altitude: the axis is {abs(v):.1f}' too {'high' if v > 0 else 'low'}: "
                    f"{'lower' if v > 0 else 'raise'} it (± {r['alt_sigma']:.1f}').")
    else:
        tips.append("Altitude: not measured yet: guide on a target in the east or west (hour angle 3-6 h) "
                    "to measure it.")
    if r["az_known"]:
        v = r["az_arcmin"]
        side = "east" if v > 0 else "west"
        to = "west" if v > 0 else "east"
        hand = ("left" if to == "west" else "right") if north else ("right" if to == "west" else "left")
        tips.append(f"Azimuth: the axis points {abs(v):.1f}' {side} of the pole: turn it {abs(r['az_turn_arcmin']):.1f}' "
                    f"of azimuth to the {to} (to your {hand} standing behind the mount, facing the pole) "
                    f"(± {r['az_sigma']:.1f}').")
    else:
        tips.append("Azimuth: not measured yet: guide on a target near the meridian to measure it.")
    return tips


class PolarFromGuiding:
    """The polar alignment of the mount in use, from its guiding sessions in PHD2's logs, night by night.

    A night's sessions are combined (several targets cover more hour angle); a new alignment ("I moved the
    mount") starts afresh: earlier guiding is left out of tonight's result."""

    def __init__(self, logs, state_dir, mount_name, site, dec_rate, tracked=None, clock=None) -> None:
        self.logs, self.mount_name, self.site, self.dec_rate = logs, mount_name, site, dec_rate
        self.tracked = tracked or (lambda name, steps: steps)   # leaves out frames taken while slewing
        self.clock = clock or time.time
        self.file = state_dir / "polar.json"

    def _since(self) -> float:
        try:
            return float(json.loads(self.file.read_text()).get(self.mount_name() or "", 0.0))
        except (OSError, ValueError, TypeError, AttributeError):
            return 0.0

    def realigned(self) -> dict:
        """The user moved the mount or redid its polar alignment: measure afresh from now."""
        name = self.mount_name() or ""
        try:
            data = json.loads(self.file.read_text())
        except (OSError, ValueError):
            data = {}
        data[name] = self.clock()
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(data) + "\n")
        return {"since": data[name]}

    @staticmethod
    def night_of(t: float) -> str:
        """The evening's date of a time (the night of the 22nd runs into the morning of the 23rd)."""
        return time.strftime("%Y-%m-%d", time.localtime(t - 12 * 3600))

    def status(self, days: float = 14) -> dict:
        name = self.mount_name()
        if not name:
            return {"enough": False, "why": "no mount connected", "nights": []}
        lat, _ = self.site()
        since = self._since()
        rate_default = self.dec_rate()
        nights: dict[str, list[dict]] = {}
        for summ in self.logs.sessions(name, days=days, min_frames=150):
            s = self.logs.session(summ["id"], name)
            if not s or s.get("ha") is None:
                continue
            rate = rate_default or (s.get("norm_rates") or {}).get("dec") or 0.0
            if not rate:
                continue
            s = {**s, "steps": self.tracked(name, s["steps"])}
            if s["start"] < since:
                s = {**s, "steps": [x for x in s["steps"] if x[0] >= since]}
            nights.setdefault(self.night_of(s["start"]), []).extend(drift_rates(s, lat, rate))
        out_nights = []
        for night in sorted(nights, reverse=True):
            rates = nights[night]
            r = fit(rates, lat)
            out_nights.append({"night": night, **r, "advice": advice(r, lat),
                               "after_realign": bool(since) and min((x["t"] for x in rates), default=0) >= since})
        latest = next((n for n in out_nights if n["stretches"]), None)
        return {"mount": name, "latitude": round(lat, 2), "since": since or None, "dec_rate": rate_default,
                "latest": latest, "nights": out_nights}
