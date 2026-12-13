"""AstroCave Transients engine: what changed in the sky from night to night, measured so it can be trusted.

Runs on the processing computer (numpy, OpenCV, SciPy, astropy; PixInsight not needed), never on the Pi. Built
from the M 31 work where the blink search found Nova M31 2025-10a blind and every mistake made on the
way became a check that now runs on every result:

  frames      which frames, which night, and WHEN: exposure-weighted mid-time from the raw headers (two submitted
              times were 2.3 h early when taken from a night summary)
  align       2x2 superpixel luminance, star-triangle alignment, clipped-mean stacks
  checks      the plate solve confirmed on bright catalogue stars (an upside-down solution put every position in
              the wrong place); the filter each night really had, from the stars' light and colour (a triband and
              a broadband light-pollution filter night had blank or misleading headers)
  photometry  PSF photometry on AAVSO comparison stars with a held-out check star (a night whose check star
              fails is left out); catalogued neighbours closer than a few star widths SUBTRACTED at their constant
              brightness (a steady star 13.5" away was measured as the nova, then leaked light into it);
              the measured position checked against the catalogue; "fainter than" limits from the most cautious
              of several noise estimates
  aavso       the AAVSO Extended Format file, every line validated; nothing is ever submitted automatically

Golden test: the M 31 nights of Oct-Dec 2025 (tests/phase4/test_transient_engine.py).
"""

ENGINE_VERSION = "1.2 (7 Nov 2026)"
