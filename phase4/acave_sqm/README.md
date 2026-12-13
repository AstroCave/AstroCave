# acave_sqm

Sky brightness (SQM, mag/arcsec²) and the Bortle class from one frame of the night sky, as a module any
observatory program can use. GPL-3.0, like AstroCave. Needs Python 3.10+ and NumPy only.

## How it works

1. The host takes a frame near the zenith on a dark night (Sun 18° down, ideally no Moon).
2. The camera's own signal comes off: a dark or bias master, or a cap-on frame of the same settings (a "baseline").
3. The host plate-solves it (RA/Dec of the centre, scale, and the CD matrix if it has one).
4. `measure_frame` finds the catalogue stars in the field (Gaia DR3 BP magnitudes, read offline from ASTAP's own
   star database, `AstapCatalog`), matches them to the stars in the frame and measures their light:
   `ZP = median(m + 2.5 log10(flux / t))`. The zero point carries the aperture, sensor, filter and transparency.
5. The sky between the stars, in the middle of the frame: `SQM = ZP − 2.5 log10(sky / t / scale²)`.
6. Bortle from SQM with the common conversion (`sqm_to_bortle`).

Colour (Bayer) frames are summed in 2×2 cells to grey first. The error includes the zero point's spread and
0.1 mag for the band (Gaia BP is not the SQM meter's band).

## Use

```python
from acave_sqm import AstapCatalog, measure_frame
res = measure_frame(img, exposure_s, {"ra_deg": .., "dec_deg": .., "scale_arcsec_px": .., "cd": [..]},
                    AstapCatalog("/opt/astap"), bayer="RGGB", pedestal=0.0, detect=my_star_finder)
# {"sqm": 21.12, "bortle": 4, "error": 0.12, "zp": .., "stars": 214, ...}
```

AstroCave's host is `acave_api/sqm_host.py` (Settings > Sky darkness > Measure here).
