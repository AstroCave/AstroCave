# Sky data

Built by `phase4/tools/build_sky.py` from:

- **OpenNGC** by Mattia Verga, https://github.com/mattiaverga/OpenNGC — licensed **CC BY-SA 4.0**.
  `catalog.json` (deep-sky part) is derived from `NGC.csv` and `addendum.csv` and is shared under the
  same licence.
- **d3-celestial** by Olaf Frohn, https://github.com/ofrohn/d3-celestial — BSD 3-Clause licence
  (Copyright (c) 2015, Olaf Frohn). `static/sky/stars.json`, `lines.json`, `labels.json`, `mw.json` and the named
  stars in `catalog.json` are derived from its `stars.6.json`, `starnames.json`,
  `constellations.lines.json`, `constellations.json` and `mw.json`; `constellations.bounds.json` (the IAU
  constellation boundaries, J2000) is its file of that name, unchanged.
- **Deep Star Maps 2020** — NASA/Goddard Space Flight Center Scientific Visualization Studio,
  https://svs.gsfc.nasa.gov/4851 (Gaia DR2: ESA/Gaia/DPAC; also Hipparcos-2 and Tycho-2). `static/sky/sky_8k.jpg`
  and `sky_4k.jpg` are the celestial-coordinate `starmap_2020_8k.exr`, tone-mapped (asinh stretch) to JPEG by
  `tools/build_sky_texture.py`. NASA imagery is not copyrighted; credit as above.
- **Debussy, Arabesque No. 1** (1891, public domain), performed live on piano by **Patrizia Prati**, Museo del
  Romanticismo, Madrid, 2016-05-17, https://commons.wikimedia.org/wiki/File:Claude_Debussy_-_Premi%C3%A8re_Arabesque_-_Patrizia_Prati.ogg
  — licensed **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/). `static/klu/arabesque.m4a` is the
  opening 48 s, faded in and out and loudness-normalised (AAC), shared under the same licence.
- **Natural Earth**, https://www.naturalearthdata.com — public domain. `static/forecast/na_relief.png` (1:50m
  shaded relief) and `static/forecast/na_outlines.json` (1:50m coastline, country and state/province lines,
  lakes, and populated places of 150 000 or more) are cropped to the forecast map's North America box by
  `tools/build_forecast_base.py`.
