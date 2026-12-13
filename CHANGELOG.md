# AstroCave releases

## 0.13.452

First public release, under the GNU General Public License version 3.

- **Rig control from a web browser** on a Raspberry Pi 4/5 or an x86-64 mini PC: mount, main and guide cameras,
  focuser, filter wheel, rotator, power box with auto-dew, light panel, GPS and a roll-off roof controller.
- **Mount safety:** a stored park position, a home guard, horizon limits and a roof interlock in which every check
  must agree before anything moves.
- **Capture:** preview, live video, Autorun sequences with darks, flats and bias, calibration masters, live
  stacking, measured camera settings, per-frame guiding quality and a losslessly compressed science copy.
- **Pointing and focus:** plate solve and centre (ASTAP), polar alignment, autofocus with per-filter offsets and
  temperature refocus, meridian flips.
- **Guiding:** headless PHD2 with calibration, logs, analysis, tuning advice and a guide-camera recorder.
- **Sky and planning:** sky atlas and map, Skyline Scan of the local horizon, filter identification, night
  planning, mosaics, weather and forecasts, satellites, aircraft, comets and launches.
- **Sun and Moon:** solar safety, Sun watch, disk centring, lucky-imaging stacks and session logs.
- **Science:** a nightly transient search, TESS tools, sky-brightness (SQM) measurement and Star Analyser spectra.
- **Alerts and assistant:** phone alerts, a night watcher with reports, and an optional AI assistant that works
  inside built-in rules.
- **Processing companion:** runs PixInsight for a rig: stacking, mosaics, finishing and signed picture releases.
- **Install:** one command (`sudo ./install.sh`) for all four phases; see `INSTALL.md`.
