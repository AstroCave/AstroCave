"""Periodic-variable characterisation, shared with the AAVSO/VSX work.

characterize(time, flux, coord=..., tic=...) ->
    {vsx: [...], period_ls, power_ls, period_bls, depth_bls, class_guess, eclipse_times: [...]}

Used here to reject known/periodic variables among transient candidates, and
usable on its own for VSX submissions and Times of Minimum (ToM) work.
"""
from __future__ import annotations

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.timeseries import LombScargle, BoxLeastSquares

from .crossmatch import query_vsx


def coord_for_tic(tic: int) -> SkyCoord:
    from astroquery.mast import Catalogs
    t = Catalogs.query_object(f"TIC {int(tic)}", radius=0.001, catalog="TIC")
    t = t[t["ID"] == str(int(tic))] if "ID" in t.colnames else t
    return SkyCoord(float(t["ra"][0]) * u.deg, float(t["dec"][0]) * u.deg)


def _clean(t, f, e=None):
    m = np.isfinite(t) & np.isfinite(f)
    if e is not None:
        m &= np.isfinite(e)
    t, f = np.asarray(t)[m], np.asarray(f)[m]
    e = None if e is None else np.asarray(e)[m]
    return t, f, e


def period_search(time, flux, err=None, pmin=0.05, pmax=None):
    t, f, e = _clean(time, flux, err)
    base = t.max() - t.min()
    pmax = pmax or base / 2
    ls = LombScargle(t, f, e)
    freq, power = ls.autopower(minimum_frequency=1 / pmax, maximum_frequency=1 / pmin,
                               samples_per_peak=10)
    i = int(np.argmax(power))
    p_ls, pow_ls = 1 / freq[i], float(power[i])
    fap = float(ls.false_alarm_probability(pow_ls)) if len(t) < 50000 else np.nan

    bls = BoxLeastSquares(t, f, e)
    periods = np.exp(np.linspace(np.log(max(pmin, 0.2)), np.log(pmax), 4000))
    durations = [0.04, 0.08, 0.12, 0.2]
    durations = [d for d in durations if d < periods.min()]
    r = bls.power(periods, durations, objective="likelihood")
    j = int(np.argmax(r.power))
    # transit/eclipse S/N = depth / (robust scatter / sqrt(points in eclipse))
    scatter = 1.4826 * np.nanmedian(np.abs(f - np.nanmedian(f)))
    n_in = max(len(t) * r.duration[j] / r.period[j], 1.0)
    snr = float(r.depth[j] / (scatter / np.sqrt(n_in))) if scatter > 0 else 0.0
    return dict(period_ls=float(p_ls), power_ls=pow_ls, fap_ls=fap,
                period_bls=float(r.period[j]), t0_bls=float(r.transit_time[j]),
                duration_bls=float(r.duration[j]), depth_bls=float(r.depth[j]),
                snr_bls=snr)


def classify_variable(ps: dict, flux):
    f = np.asarray(flux)
    amp = np.nanpercentile(f, 99) - np.nanpercentile(f, 1)
    if ps["snr_bls"] > 15 and ps["depth_bls"] > 0.25 * amp:
        # eclipsing systems: BLS often locks on P/2 for equal minima; caller may double
        return "eclipsing/transiting (EA/EB?)"
    if ps["power_ls"] > 0.1 and (np.isnan(ps["fap_ls"]) or ps["fap_ls"] < 1e-3):
        return "periodic (rotation/pulsation/EW?)"
    return "aperiodic or not significant"


def eclipse_times(time, flux, period, t0, duration, min_pts=8):
    """Times of minimum: fit a parabola to each eclipse inside +/- duration.

    Returns list of dicts {epoch, t_min, err} in the same time system as `time`
    (BTJD for TESS; add 2457000 for BJD_TDB).
    """
    t, f, _ = _clean(time, flux)
    out = []
    n0 = int(np.floor((t.min() - t0) / period))
    n1 = int(np.ceil((t.max() - t0) / period))
    for n in range(n0, n1 + 1):
        tc = t0 + n * period
        m = np.abs(t - tc) < duration
        if m.sum() < min_pts:
            continue
        x = t[m] - tc
        try:
            c, cov = np.polyfit(x, f[m], 2, cov=True)
        except Exception:
            continue
        a, b = c[0], c[1]
        if a <= 0:
            continue  # not a minimum
        tm = -b / (2 * a)
        if abs(tm) > duration:
            continue
        # error propagation for -b/2a
        da, db = -tm / a, -1 / (2 * a)
        var = da**2 * cov[0, 0] + db**2 * cov[1, 1] + 2 * da * db * cov[0, 1]
        out.append(dict(epoch=n, t_min=float(tc + tm), err=float(np.sqrt(max(var, 0)))))
    return out


def characterize(time, flux, err=None, coord: SkyCoord | None = None, tic: int | None = None,
                 vsx_radius=42 * u.arcsec):
    if coord is None and tic is not None:
        coord = coord_for_tic(tic)
    res = {}
    if coord is not None:
        res["vsx"], res["vsx_error"] = query_vsx(coord, vsx_radius)
    ps = period_search(time, flux, err)
    res.update(ps)
    res["class_guess"] = classify_variable(ps, flux)
    if res["class_guess"].startswith("eclipsing"):
        res["eclipse_times"] = eclipse_times(time, flux, ps["period_bls"], ps["t0_bls"],
                                             ps["duration_bls"])
    return res
