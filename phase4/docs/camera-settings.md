# Best camera settings (Camera panel → Best settings)

AstroCave judges a camera's gain, offset and exposure from the sensor's published modes and from measurements of
the camera itself, so that nobody has to guess. Code: `phase4/acave_api/camadvice.py`; API under
`/api/camera/advice`.

## Gain: the sensor's modes

Most modern CMOS sensors switch to a low-read-noise conversion mode (HCG) at one gain. Just below the switch a
camera has the high read noise of the low mode with part of its dynamic range already gone, so the useful choices
are the switch gain (faint targets, narrowband) or a low gain (most dynamic range). The table holds only the
switch points the makers publish:

| Camera | Low-noise mode from gain | Source |
|---|---:|---|
| ASI2600MC/MM Pro | 100 | ZWO manual |
| ASI533MC/MM Pro | 100 | ZWO manual |
| ASI6200MC/MM Pro | 100 | ZWO manual |
| ASI2400MC Pro | 140 | ZWO manual |
| ASI294MC Pro | 120 | ZWO manual |
| ASI585MC/MM Pro | 200 (an older ZWO page said 252) | ZWO product page |
| ASI183 | no separate mode; unity gain about 111 | ZWO support |
| ASI1600 | no separate mode; unity gain 139 | ZWO |

A camera not in the table gets no gain advice, never a guessed number. The measurements
below still work for it.

## Read noise and offset: measured

**Measure noise & offset** takes two of the shortest frames (1 ms) at the camera's present gain, offset and
binning, any time the camera is free (at night, or with the scope covered):

* **Read noise** in the camera's own ADU is the noise of the difference of the two frames divided by √2. The
  difference cancels fixed pattern noise and hot pixels.
* **Black clipping:** if the offset is too low, pixels sit at 0. If more than 0.001 % of pixels are at 0, two more
  offsets (+15, +30) are tried to measure how far one offset step lifts the black level. AstroCave then suggests
  the offset that puts the black level 8 read-noise widths clear of 0.
* A black level above 5 % of the range is flagged as wasted headroom.

The camera's settings are put back afterwards. Changing the offset is a person's choice (**Set** button) because
darks and bias frames must then be taken again.

Results are kept per camera, gain, offset and binning in `camera-noise.json`.

*Example:* an APS-C camera at offset 1 had 0.014 % of a saved frame's pixels at 0.

## Exposure: sky-limited or read-noise-limited

A light frame's background noise holds sky (and dark current) shot noise plus read noise. When the sky's
variance is 10 times the read noise's, read noise adds under 5 % to the total noise. Past that point, longer
subs gain nothing for noise and only risk losing more time to wind, planes and guiding.

Both quantities are in ADU², so no electrons-per-ADU figure is needed. From one frame of `t` seconds:

    sky-limited exposure ≈ t × 10 σr² / (σ² − σr²)

Here σ is the background noise and σr is the measured read noise at the same gain, offset and binning.
**Check last light frame** applies this to the latest saved light frame. The first saved light of every Autorun
is checked automatically, in the background. The check also reports saturated pixels and black clipping.

Statistics use one green plane of a colour sensor, and the median over 64-pixel tiles, so stars, gradients and
hot pixels barely affect them.

## Camera window heater

Cooled ZWO cameras have a heater on the sensor window: INDI `CCD_CONTROLS.AntiDewHeater`. AstroCave shows it in the Camera panel only
for cameras whose driver offers it.

In **Auto** mode the heater is on in these cases:

* while the cooler is on;
* after the cooler goes off, until the sensor is warmer than the dew point plus `[dew] off_above_c`, because
  warm-up is when a cold window meets damp air;
* while the air is within `off_above_c` of its dew point.

It is off otherwise. **On** and **Off** hold it. Lights also record the cooler setpoint (`SET-TEMP`) for matching
darks.

## Gain & offset defaults (Camera panel)

Each camera's Gain and Offset can be set in the Camera panel; **Apply** sets them now and keeps them as the
camera's default (`camera-settings.json`), put back whenever the main camera reconnects. **Recommended** fills in
the sensor table's gain and the measured offset plus a few steps of margin (a measured minimum of 4 gives 10).
Before a change AstroCave warns about a gain just below the sensor's switch, an offset under the measured minimum,
and darks or bias taken at other settings, and asks to confirm. Autorun rows can still set their own gain. The
guide camera's gain is set by PHD2 from its profile when it connects, so set it there as well.

## Darks and bias

Darks and bias can be taken with the mount parked (under the roof, by day). The cooler stays on: the "cooler off
when parked" rule waits until the mount has been parked *and* the camera idle for its set minutes. When the filter
wheel has a slot named Dark, Blank, Cap, Opaque or Shutter (or one that Filter ID found dark), darks and bias go
through it and the wheel turns back to the previous filter afterwards; without one nothing moves (cap the scope).
