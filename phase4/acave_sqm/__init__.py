"""acave_sqm: sky brightness (SQM, mag/arcsec²) and Bortle class from one frame of the night sky.

Host-free (numpy only, no scipy, as on the Pi). The host takes the frame, subtracts the camera's own signal (a
dark or bias master, or a cap-on frame) and plate-solves it; this module does the photometry:

* catalogue stars in the field (Gaia DR3 BP magnitudes from ASTAP's own star database, offline) are matched to the
  stars found in the frame;
* their fluxes give the night's zero point: ``ZP = median(m + 2.5 log10(flux / t))``, which carries the aperture,
  the sensor, the filter and the sky's transparency;
* the sky between the stars, per square arcsecond, then reads ``SQM = ZP - 2.5 log10(sky / t / scale²)``.

AstroCave is the first host (acave_api/sqm_host.py). See README.md.
"""
from .catalog import AstapCatalog
from .measure import measure_frame, sqm_to_bortle

__all__ = ["AstapCatalog", "measure_frame", "sqm_to_bortle"]
