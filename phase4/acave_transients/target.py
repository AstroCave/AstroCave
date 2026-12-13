"""One target followed over many nights: the light curve AstroCave reports, with every night's checks.

    lc = follow(target, nights, skymap, comps, check, field)

``nights``: NightData (the aligned 2x2 stack, its transform from the reference stack, the frames' timing and the
filter fingerprint). Steps:
  1. nights whose filter is not a CV band (fingerprint) are kept in the table but never reported
  2. each catalogued neighbour within NEIGHBOUR_FWHM star widths: its constant brightness is the median of its
     lone fits on the nights where the target is not seen (iterated from the catalogue value); with no such night,
     the catalogue value is used and the result says so
  3. every night measured with the neighbours held and subtracted (photometry.NightPhotometry.measure)
  4. the error of each detection includes the check star's night-to-night scatter over the reported nights
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

NO_IR_CUT = ("raw", "clear")   # filter names with no IR blocking; a missing name is unknown, not this

from . import align
from .checks import Fingerprint
from .frames import Night
from .photometry import NEIGHBOUR_FWHM, UNRESOLVED_FWHM, NightPhotometry, NightResult, Star


@dataclass
class NightData:
    night: Night
    img: np.ndarray
    M: np.ndarray                 # reference-stack pixels -> this night's pixels
    fingerprint: Fingerprint | None = None


@dataclass
class LightCurve:
    target: Star
    rows: list[dict] = field(default_factory=list)
    neighbours: list[dict] = field(default_factory=list)
    check_scatter: float = 0.0
    notes: list[str] = field(default_factory=list)
    cutouts: dict = field(default_factory=dict)   # night -> (as stacked, neighbours subtracted), 8-bit arrays


def follow(target: Star, nights: list[NightData], skymap: align.SkyMap, comps: list[Star], check: Star,
           field_stars: list[Star], iterations: int = 2) -> LightCurve:
    lc = LightCurve(target)
    scale = skymap.scale_arcsec()
    t_ref = np.array(skymap.to_pixel(target.ra, target.dec))
    phot: dict[str, NightPhotometry] = {}
    pos: dict[str, np.ndarray] = {}
    rows: dict[str, dict] = {}
    for nd in nights:
        n = nd.night.name
        row = {"night": n, "mid_jd": round(nd.night.mid_jd, 5), "mid_utc": nd.night.mid_utc,
               "frames": nd.night.frames_text, "filters": sorted(nd.night.filters), "reportable": False, "flags": []}
        rows[n] = row
        # would a find in tonight's frames qualify for AAVSO? TG (the green channel) assumes an
        # IR-blocking filter; through Raw / Clear the green pixels see near-IR (red stars too bright): such a night is
        # for discovery and timing only, never in the AAVSO file (unfiltered CV stays allowed)
        from . import align as _align
        if _align.band() == "G" and any(str(f).strip().lower() in NO_IR_CUT for f in nd.night.filters):
            row["flags"].append("filter: no IR cut (" + ", ".join(sorted(nd.night.filters)) + "): discovery and "
                                "timing only, not AAVSO TG (follow up through UV-IR)")
        if nd.fingerprint is not None:
            row["filter_check"] = nd.fingerprint.why
            if not nd.fingerprint.cv_ok:
                row["flags"].append("filter: " + nd.fingerprint.why)
        to_px = (lambda M: (lambda ra, dec: tuple(align.apply(M, skymap.to_pixel(ra, dec)))))(nd.M)
        xy = align.apply(nd.M, t_ref)
        try:
            phot[n] = NightPhotometry(n, nd.img, to_px, scale * float(np.hypot(nd.M[0, 0], nd.M[1, 0])) ** -1,
                                      comps, check, tuple(xy))
            pos[n] = xy
        except ValueError as e:
            row["flags"].append(str(e))
    if not phot:
        lc.notes.append("no night could be measured")
        lc.rows = list(rows.values())
        return lc
    # neighbours, from the catalogue, in reference-stack pixels
    fwhm_ref = float(np.median([p.psf.fwhm for p in phot.values()]))
    near = []
    for s in field_stars:
        d_arc = float(np.hypot((s.ra - target.ra) * np.cos(np.radians(target.dec)), s.dec - target.dec) * 3600)
        if d_arc * 1 < 0.05:
            continue   # the target itself (e.g. a catalogued progenitor)
        if d_arc <= NEIGHBOUR_FWHM * fwhm_ref * scale:
            off = np.array(skymap.to_pixel(s.ra, s.dec)) - t_ref
            near.append({"name": s.name, "catalogue_mag": s.mag, "sep_arcsec": round(d_arc, 1), "off_ref": off,
                         "unresolved": d_arc < UNRESOLVED_FWHM * fwhm_ref * scale})
    # each night's offsets of the neighbours in its own pixels (turn and scale of the transform)
    offs_ref = [nb["off_ref"] for nb in near]

    def offsets(n):
        M = next(nd.M for nd in nights if nd.night.name == n)
        return [M[:, :2] @ o for o in offs_ref]
    nb_mag = [nb["catalogue_mag"] for nb in near]
    results: dict[str, NightResult] = {}
    for it in range(iterations + 1):
        results = {n: p.measure(pos[n], [(o[0], o[1], m) for o, m in zip(offsets(n), nb_mag)]) for n, p in phot.items()}
        if not near or it == iterations:
            break
        quiet = [n for n, r in results.items() if not r.detected and r.snr_psf < 3]
        for i, nb in enumerate(near):
            alone = [phot[n].neighbour_alone(pos[n], offsets(n)[i]) for n in quiet]
            alone = [a for a in alone if a is not None]
            if len(alone) >= 2:
                nb_mag[i] = float(np.median(alone))
                nb["measured_from_nights"] = len(alone)
                nb["spread"] = round(float(np.std(alone)), 3)
            else:
                nb["measured_from_nights"] = 0
    for i, nb in enumerate(near):
        nb["held_mag"] = round(float(nb_mag[i]), 3)
        nb.pop("off_ref", None)
        if not nb.get("measured_from_nights"):
            lc.notes.append(f"neighbour {nb['name']} held at its catalogue value {nb['catalogue_mag']} (no night without "
                            "the target to measure it on)")
    lc.neighbours = near
    unresolved = any(nb["unresolved"] for nb in near)
    # rows
    good_checks = []
    for n, r in results.items():
        row = rows[n]
        row.update({k: v for k, v in asdict(r).items() if k not in ("night", "flags", "neighbours")})
        row["flags"] += r.flags
        if unresolved:
            row["flags"].append("a catalogued star sits closer than half a star width: cannot be separated")
        row["reportable"] = bool(r.ok and not unresolved and not any(f.startswith("filter:") for f in row["flags"]))
        if row["reportable"] and r.check_mag is not None:
            good_checks.append(r.check_mag - check.mag)
    lc.check_scatter = round(float(np.sqrt(np.mean(np.square(good_checks)))), 3) if good_checks else 0.0
    for row in rows.values():
        if row.get("detected") and row.get("err_stat") is not None:
            row["err"] = round(float(np.hypot(row["err_stat"], lc.check_scatter)), 3)
    lc.rows = sorted(rows.values(), key=lambda r: r["mid_jd"])
    for n, p in phot.items():
        try:
            lc.cutouts[n] = p.cutouts(pos[n], [(o[0], o[1], m) for o, m in zip(offsets(n), nb_mag)])
        except Exception as e:  # noqa: BLE001 - a picture is not worth failing the measurement for
            lc.notes.append(f"{n}: no picture ({type(e).__name__}: {e})")
    return lc
