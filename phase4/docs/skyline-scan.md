# Skyline Scan: measuring the local horizon

The local horizon is altitude by azimuth: where trees, buildings and the observatory itself block the sky.
AstroCave uses it to refuse a Go To behind an obstruction, to move a plan on when its target sinks behind
one, and to show the line on the sky map. Skyline Scan measures it automatically, with the mount and a
camera, from the stars themselves.

Code: `acave_api/skyedge.py` (the frame analysis), `acave_api/horizon.py` (`HorizonScan`: the scan,
`Horizon`: the stored profiles, `HorizonLearner`: corrections from real imaging), `acave_api/stars.py`
(`detect`: star positions). Tests: `tests/phase4/test_skyedge.py`, `tests/phase4/test_horizon.py`.

## Why star counts are not enough

The first version judged each frame by **how many** stars it showed: at least `min_stars` meant open sky.
That cannot tell an obstruction from anything else that removes stars:

* haze, thin cloud and moonlight thin the stars out;
* a sparse part of the sky (far from the Milky Way) has fewer stars than a rich one;
* low in the sky, extinction and skyglow hide the fainter stars.

A scan on a hazy night once put the horizon at 41-57 deg in directions where the scope later
imaged well at 17-20 deg. The line was wrong by up to 40 deg, and the frames could not show why.

## Judging a frame by where its stars are (skyedge.py)

The difference between haze and a tree is **where** the stars are missing:

* haze, moonlight and a sparse field thin the stars **evenly** across the frame;
* a tree, a roof or a wall leaves a region with **no stars at all**, cut off by an **edge**, with stars beyond it.

So each frame is its own reference; no star catalogue and no camera rotation are needed.

1. **Stars** are found with `stars.detect` (local maxima above the background noise, centroided, hot pixels
   and saturated stars skipped). Colour (Bayer) frames are analysed on the superpixel image.
2. **Grid:** star counts in cells, 16 across the longer side (16 x 12 for a 4:3 frame). The frame's own
   density is `lambda = stars / cells`.
3. **Every straight split** of the frame is tested: 36 directions (every 10 deg) and every position along
   each, between 8% and 92% of the cells on either side. For a split with `nb` stars in `ab` cells on the
   low side and `na` stars in `aa` cells on the high side, the evidence for "an empty side and a starry
   side" against "the same density everywhere" is the Poisson log-likelihood ratio

       LLR = nb * ln(nb / (ab * lambda)) + na * ln(na / (aa * lambda))      (0 * ln 0 = 0)

   A split counts only when the low side is **empty**: its density is at most `EMPTY_RATIO` (0.2) of the
   starry side's, and at least `MIN_MISSING` (6) stars were expected there at the frame's density (a small
   region is empty by chance).
4. **Verdict:**
   * `dark`: fewer than `min_stars` stars (behind trees, or too little sky to judge);
   * `edge`: the best split reaches `MIN_LLR` (12, chance odds about 1 in 100,000);
   * `clear`: anything else with enough stars. Even thinning (haze) stays `clear`.
5. **Where the edge is:** the best split is on cell boundaries, so up to a cell off. It is refined from the
   stars themselves: the first star beyond the edge lies on average one star spacing (along the edge's
   normal) from it, so `edge = first star - spacing`. A single stray star (a hot pixel, a gap in the
   branches) is skipped when the next one is more than three spacings further on.
6. The side with the stars is the sky, so the edge's **offset from the frame centre towards the sky**
   (`offset_px`, negative below the centre) times the pixel scale places it in altitude:
   `edge_alt = pointed_alt + offset_px * deg_per_px`, limited to the frame.

The pixel scale is `206.265 * pixel_um / focal_mm / 3600 * binning` degrees per analysed pixel (doubled
for the superpixel image of a colour camera), from the camera's pixel size and the focal length in Optics.
Without a focal length an edge cannot be placed and the frame counts as clear.

**Accuracy**, on a real ASI2600MC frame (1091 stars, bin 2) with simulated treelines: edges found within
0-6 px (below 0.02 deg on the 348 mm main scope), a 25 deg tilted edge included; the same frame faded to 8%
of its starlight (haze, 113 stars left) stays `clear`.

## The silhouette: a second signal (0.13.90)

Against a sky lit by twilight, the Moon or skyglow, trees and roofs are **darker** than the sky. That shows
even when a frame holds too few stars to judge, and it is independent of the stars. `skyedge.find_silhouette`:

1. **Background:** the frame's block medians, 32 blocks across the longer side (medians ignore stars).
2. **Smooth sky:** least squares with a plane plus a radial term (`1, x, y, x^2 + y^2`): twilight gradients and
   vignetting are smooth, so they are fitted away.
3. **Every straight split** (36 directions, every position, 8-92% on each side) adds a step to that fit. How
   much the step improves it, in units of the block-to-block noise (MAD of neighbouring differences), is the
   score; it is computed for all splits at once from cumulative sums (the step's indicator residualised against
   the smooth basis). The low side must be the darker one.
4. **An edge** needs: score >= `SIL_MIN_SCORE` (150, about 12 sigma), the dark side at least
   `SIL_MIN_CONTRAST` (2%) darker than the sky, and a **clean sky side**: its own spread at most
   `SIL_MAX_TEXTURE` (0.25) of the step. Out-of-focus canopy with patches of sky (a close tree) has a
   blotchy "bright" side and is rejected.

`skyedge.judge` combines the two signals:

* the stars **arbitrate**: if the silhouette's dark side still shows stars at more than half the sky side's
  density, it is a gradient or thin cloud, not an obstruction, and the silhouette is dropped;
* a **star edge** stays the result; when the silhouette agrees (sky direction within 30 deg), `source` is
  `both`;
* **no star edge but a silhouette** (too few stars, twilight, a bright Moon): an edge from the silhouette,
  `source` `silhouette`;
* otherwise the star verdict, `source` `stars`.

Tests (`test_skyedge.Silhouette`): a twilight frame with trees and **no stars** gives the edge within 16 px; a
moonlit frame with a 20 deg tilted edge within 9 px; a strong twilight gradient with no trees, and trees barely
darker than a dark sky, give no silhouette; stars across the "dark" side veto it. On the example scan's frames
the star edges are unchanged and all canopy frames of the close tree are rejected.

**Limit:** a frame that is entirely clear twilight sky, with no stars and no edge, is still `dark` (nothing
in it proves it is sky), so the scan remains a night-time tool; the silhouette adds edges inside frames under
the Moon or in twilight, during the climb and while pinning, and confirms star edges.

## The scan (HorizonScan)

For each azimuth (every `az_step_deg`, default 15 deg):

1. **Climb** from the lowest altitude the mount may Go To (`alt_from_deg`, default the mount's Go To limit)
   in `alt_step_deg` steps (default 5 deg) up to `alt_to_deg` (default 60 deg). Each step is a Go To
   (`check_horizon=False`) and a frame (`exposure_s`, default 2 s).
2. **A dark frame is looked at again, 3x longer:** under haze or moonlight a short frame can hold too few
   stars to judge. The richer look is used; both are kept.
3. **An edge in the frame** ends the azimuth: its altitude is the horizon there.
4. **A clear frame** ends it too: the edge is below this frame. If the previous step showed no sky, the edge
   lies between that frame's top and this frame's bottom, and is **pinned**: up to `REFINE` (3) more frames
   in the gap, halving it each time (a frame showing the edge ends it at once). The result is the middle of
   what is left.
5. **Clear at the lowest altitude:** open sky down to the mount's limit; stored as 0.
6. **No sky up to `alt_to_deg`:** stored as `alt_to_deg`.
7. **Under the celestial pole** (hour angle beyond `max_ha_hours`, default 8 h) the mount would need an
   awkward pose, so those altitudes are not visited. If the lowest altitudes of an azimuth are skipped and
   its first frame is clear, nothing below it was seen: the azimuth counts as **not measured** and is filled
   in from its neighbours (fixed in 0.13.89; before, such directions were stored as open to 0).

Progress is written (and fsynced) after every azimuth to `<state_dir>/horizon-scan.json`, so a scan cut short
can **resume** where it stopped. At the end tracking is turned off (the mount is left pointing low).

The **guide camera** is preferred (`camera: "guide"`): its wide field shows more stars in a short frame.
PHD2 must not be guiding; its looping is stopped for the scan.

### Safety and interlocks

* The scan moves the mount on its own: it needs `confirm`, and **STOP mount** (`/api/mount/stop`) or
  `/api/sky/horizon/scan/stop` ends it.
* It refuses to start while an autofocus, a plan or a main-camera exposure is running, and a manual
  autofocus refuses to start while the scan runs or the mount slews (0.13.89; a focus run during a scan is
  useless).
* With a roof controller set up, Go To is refused unless the roof is fully open, which includes the scan.

## What a scan leaves

### The run (`GET /api/sky/horizon`, `.scan.run`; also in `/api/status` as `horizon_scan`)

| Field | |
|---|---|
| `found` | `[[az, horizon_alt], ...]`, one per measured azimuth (0 = open to the mount's limit) |
| `skipped` | azimuths not measured (under the pole) |
| `samples` | every frame: `[az, alt, stars, kind, edge_alt, source]`, `kind` `clear` / `edge` / `dark`, `source` `stars` / `silhouette` / `both` |
| `state`, `step`, `error` | `running` / `done` / `failed` / `cancelled`, what it is doing, why it stopped |

### Kept frames (`keep_frames`, on by default)

`<data_dir>/SkylineScan/<site name>/<YYYY-MM-DD_HHMM>/NNN_azAAA.A_altLL.L_<kind>.fits`, every frame
including the longer second looks, with these FITS cards added to the camera's own:

| Card | |
|---|---|
| `OBJECT` | `Skyline Scan az <az> alt <alt>` |
| `SCANID`, `SITENAME` | the run, the site's name |
| `SCAN_AZ`, `SCAN_ALT` | where the scope pointed (deg) |
| `SKYKIND`, `NSTARS` | the verdict and the stars found |
| `SKYSRC` | what showed it: `stars`, `silhouette` or `both` |
| `DEGPX` | degrees per analysed pixel |
| `EDGEALT`, `EDGEOFF`, `EDGEUP`, `EDGELLR`, `EMPTYFR` | for an edge: its altitude, offset from the centre towards the sky (px), the image direction of the sky (deg), the star evidence (absent for a silhouette-only edge), the share of the frame behind it |
| `SUNALT`, `MOONALT`, `MOONILL`, `PIERSIDE` | conditions: Sun and Moon altitude, Moon illuminated fraction, pier side |
| `GPSMODE`, `GPSSATS`, `GPSEPH` | the GPS fix (2D/3D), satellites used/seen, horizontal error estimate (m) |

`scan.json` in the same folder holds the run, the settings, the site name and the GPS state. Add
`SkylineScan` to Remote storage's folders to copy the frames to a NAS.

## Using the result

`POST /api/sky/horizon/scan/apply` (the page's **Use this horizon**) stores `found` as the site's profile,
each blocked point raised by a **margin** so the whole imaging frame clears the obstruction: `margin_deg`, or
by default half the main camera's field height (the scan finds the edge itself; a frame centred half a field
above it just clears it). Open points (0) stay 0.

The profile can then be adjusted:

* **Buffer** (`POST /api/sky/horizon/buffer`, -15..+15%): scales the line where it is above 0, without
  changing the measured points.
* **Learner** (`HorizonLearner`): good frames taken below the line suggest lowering it there, frames lost
  to obstructions above it suggest raising it; suggestions are applied only when accepted.
* Drawing, typing, importing and exporting (`hrz`, Stellarium, CSV) as before.

## Settings (`POST /api/sky/horizon/scan` `{"confirm": true, "settings": {...}}`)

| Setting | Default | |
|---|---|---|
| `az_step_deg` | 15 | azimuth step (5-90) |
| `alt_from_deg` | the mount's Go To limit | lowest altitude |
| `alt_to_deg` | 60 | highest altitude looked at (10-85) |
| `alt_step_deg` | 5 | climb step (1-20); edges between steps are pinned anyway |
| `exposure_s` | 2 | frame exposure (the second look is 3x) |
| `binning`, `guide_binning`, `gain` | 2, 1, camera default | |
| `min_stars` | 12 | fewer stars than this: `dark` (too little to judge) |
| `camera` | `guide` | `guide` (wide field, preferred) or `main` |
| `max_ha_hours` | 8 | directions further from the meridian are under the pole: not visited |
| `margin_deg` | half the main field | added to blocked points when applied |
| `keep_frames` | true | keep every frame with its verdict in the header |

## Limits and advice

* **A dark, clear night is best.** Under a full Moon the guide camera saw 2-30 stars per 2 s frame; the
  verdicts held, but a frame near `min_stars` can tip either way. Raise `exposure_s` on bright nights.
* **Clouds** look like obstructions: a cloud bank in part of a frame is a starless region with an edge.
  Scan on a clear night, and compare with the learner's suggestions before applying.
* **Close trees** are out of focus: the frames show large dark blobs with sky between them, and stars only
  in the gaps. The edge is where the gaps end, which is what matters.
* **Seasons:** leaves block more in summer; scan again, or let the learner follow.

## An example scan (illustrative)

A typical run: 24 azimuths, about 110 frames, under half an hour with the guide camera (a small mono camera on a
200 mm guide scope), compared with a line drawn earlier by hand. The numbers below are made up to show the shape
of a result, not measured at any real site:

| Azimuth | Measured | Before | | Azimuth | Measured | Before |
|---|---|---|---|---|---|---|
| 45 | 18.0 | 25.0 | | 210 | 20.0 | 45.0 |
| 60 | 21.0 | 25.0 | | 225 | 22.0 | 20.0 |
| 75 | open | 20.0 | | 240 | 19.0 | 40.0 |
| 90 | 24.0 (edge in frame) | 25.0 | | 255 | open | 25.0 |
| 105 | 24.5 (edge in frame) | 25.0 | | 270 | 20.0 | 20.0 |
| 120 | 18.0 | 25.0 | | 285 | 19.0 | 25.0 |
| 135-180 | open | 25.0-40.0 | | 300 | 31.0 (edge in frame) | 45.0 |
| 195 | 16.0 | 40.0 | | 315 | 44.0 (close tree) | 30.0 |

Directions under the pole are first visited higher up and filled in from their neighbours, never higher than
where sky was seen. A scan like this usually shows more sky than a hand-drawn line allows, and finds the odd tall
tree the line missed.
