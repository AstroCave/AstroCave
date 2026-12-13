# AstroCave: licence and third-party notices

AstroCave is free software: you can redistribute it and/or modify it under the terms of the **GNU General
Public License version 3** as published by the Free Software Foundation (see `LICENSE`). It is distributed in
the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

Copyright (C) 2026 the AstroCave authors.

AstroCave controls telescope mounts, cameras and other equipment that can be damaged, or can damage
property, if they move unexpectedly. Use it at your own risk and watch your equipment.

## Bundled data

| Files | Source | Licence |
|---|---|---|
| `phase4/acave_api/data/catalog.json` (deep-sky part) | OpenNGC by Mattia Verga | CC BY-SA 4.0 (shared under the same licence) |
| `phase4/acave_api/static/sky/stars.json`, `lines.json`, `labels.json`, `mw.json`, named stars in `catalog.json` | d3-celestial by Olaf Frohn | BSD 3-Clause (`phase4/acave_api/data/LICENSE-d3-celestial.txt`) |
| `phase4/wheels/sgp4-2.27-*.whl` (unchanged official wheels from PyPI) | sgp4 by Brandon Rhodes | MIT (`LICENSE` inside each wheel) |
| `phase4/acave_api/static/sky/sky_8k.jpg`, `sky_4k.jpg` | NASA/GSFC SVS Deep Star Maps 2020 (Gaia DR2: ESA/Gaia/DPAC; Hipparcos-2, Tycho-2) | NASA imagery, not copyrighted; credited |
| `phase4/acave_api/static/forecast/na_relief.png`, `na_outlines.json` | Natural Earth (naturalearthdata.com), cropped by `phase4/tools/build_forecast_base.py` | public domain |
| `phase4/acave_api/static/klu/arabesque.m4a` | Debussy, Arabesque No. 1, performed by Patrizia Prati (Wikimedia Commons) | CC BY-SA 4.0 (shared under the same licence) |
| `processing/acave_processing/pipeline/filter_curves.json` | AstroCave's own models, made from published passband numbers only | GPL-3.0 (this project) |

Details: `phase4/acave_api/data/ATTRIBUTION.md`.

## Software AstroCave installs or talks to (not part of this source)

The setup scripts install these from their own sources or from Raspberry Pi OS; each keeps its own licence.

| Component | Used for | Licence (check each project's own terms) |
|---|---|---|
| INDI library (indilib) | device layer | LGPL-2.1-or-later |
| indi-3rdparty drivers | ZWO, SVBony and other drivers | per driver (GPL/LGPL); the ZWO camera/EAF/EFW/CAA SDK libraries they include are ZWO's own, under ZWO's terms |
| PHD2 | guiding | BSD 3-Clause |
| ASTAP and its star databases | plate solving | per the ASTAP project's terms |
| Python packages (FastAPI, Starlette, Uvicorn, websockets, NumPy, Pillow, sgp4) and ffmpeg | the web service, image and video handling | their own permissive / LGPL licences (Debian packages) |

AstroCave talks to INDI and PHD2 over their network interfaces and runs ASTAP as a separate program; it does
not link them into its own code.

**Before distributing a ready-made Raspberry Pi image** (rather than this source), check that each component
in it may be redistributed, in particular the ZWO SDK libraries and the ASTAP star databases.

## Online services (optional, used only when enabled)

Satellite orbits (CelesTrak), aircraft positions (ADS-B exchanges such as adsb.lol or OpenSky), weather
forecasts, launch schedules and the optional AI guiding advice each have their own terms of use. Only rounded
locations are sent where a location is needed.

## Not included

AstroCave was written independently. It reads ASIAIR-format plans and folders that users already have; no
ZWO/ASIAIR software, code or material is included in this source.

## Name and logo

The AstroCave name and logo are trademarks of the AstroCave project. The GPL covers the code, not the name or
logo: please don't use them for your own products or forks without permission.
