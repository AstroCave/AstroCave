"""Pick a VizieR mirror that answers (the main CDS server is sometimes unreachable)."""
from __future__ import annotations

import os

VIZIER_MIRRORS = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.iucaa.in",
                  "vizier.nao.ac.jp", "vizier.china-vo.org"]
_chosen = None


def use_working_vizier(timeout=8, verbose=True):
    """Set astroquery's VizieR server to the first mirror that responds. Returns its name or None.
    Override with env ASTROCAVE_VIZIER=<host>."""
    global _chosen
    if _chosen is not None:
        return _chosen or None
    import requests
    from astroquery.vizier import conf
    hosts = [os.environ["ASTROCAVE_VIZIER"]] if os.environ.get("ASTROCAVE_VIZIER") else VIZIER_MIRRORS
    for h in hosts:
        try:
            # the query endpoint itself, and a real answer: CDS can answer 404 for hours, and "< 500"
            # took that for a working server, so the mirrors were never tried
            r = requests.get(f"https://{h}/viz-bin/votable?-source=B/vsx/vsx&-c=10.68+41.27&-c.rs=1&-out.max=1",
                             timeout=timeout)
            if r.status_code == 200:
                conf.server = h
                _chosen = h
                if verbose and h != VIZIER_MIRRORS[0]:
                    print(f"  (using VizieR mirror {h})")
                return h
        except Exception:
            continue
    _chosen = ""
    if verbose:
        print("  ! no VizieR mirror reachable; VSX/Gaia matches and make-fields will be skipped")
    return None


def vizier(**kw):
    """A Vizier query object pointed at a working mirror (astroquery binds the
    default server at import time, so it must be passed explicitly)."""
    from astroquery.vizier import Vizier
    host = use_working_vizier()
    if host:
        kw.setdefault("vizier_server", host)
    return Vizier(**kw)


SIMBAD_MIRRORS = ["simbad.cds.unistra.fr", "simbad.harvard.edu"]
_simbad = None


def simbad():
    """A Simbad query object on a mirror that answers (None if none does)."""
    global _simbad
    import requests
    from astroquery.simbad import Simbad
    if _simbad is None:
        _simbad = ""
        for h in SIMBAD_MIRRORS:
            try:
                r = requests.get(f"https://{h}/simbad/sim-tap/capabilities", timeout=8)
                if r.status_code == 200:   # a 404 is not a working SIMBAD
                    _simbad = h
                    if h != SIMBAD_MIRRORS[0]:
                        print(f"  (using SIMBAD mirror {h})")
                    break
            except Exception:
                continue
    if not _simbad:
        return None
    s = Simbad()
    s.server = _simbad
    return s
