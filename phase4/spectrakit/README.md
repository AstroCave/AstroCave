# spectrakit

Star Analyser (transmission grating) spectroscopy as a module any observatory program can use. GPL-3.0, like
AstroCave and the earlier spectrum workbench whose engine it carries.

spectrakit never talks to a camera, mount or filter wheel. Frames and numbers go in; decisions and spectra come
out. The program running the telescope (the **host**) does the moving. AstroCave is the first host. A plugin for
another capture program can be the next one.

Needs Python 3.10+ and NumPy, and nothing else (it has its own small FITS reader).

## What it decides

| Piece | Does |
|---|---|
| `engine` | Finds the star (zero order) and its spectrum, extracts it, stacks frames with odd/even repeatability, and fits and applies a wavelength calibration. |
| `capture.measure` | From one test frame through the grating: where the star is, which side its spectrum lies, its slope and reach, and how bright the spectrum's brightest pixel is (never the star's). |
| `capture.next_exposure` | The exposure that brings that pixel to about 60 % of full scale, never above 80 %. |
| `capture.goal` | Where the star should sit: at the edge opposite its spectrum, so the spectrum has the frame. |
| `capture.aim_for`, `learn_mapping` | Turn "star at that pixel" into "centre the frame on this RA/Dec". Which way the camera's axes run on the sky (mirror, half turn, angle sign) is learnt from one measured move and remembered. |
| `reference.choose` | A bright A-type star up now, near the target's altitude, for checking the wavelength calibration on the night. |
| `host.prepare` | The whole procedure for one target, against the host interface below. |

## The procedure (`host.prepare`)

1. Centre the target as usual, through a filter that shows stars (plate solving through the grating is unreliable).
2. Switch to the grating. Take test frames until the spectrum is about 60 % of full scale. These frames also show
   which side the spectrum lies on.
3. The first time only: one short diagonal move shows how the camera lies on the sky. The answer is remembered.
4. Centre again on a point chosen so the star lands at the edge opposite its spectrum. Check the placement on a
   test frame and correct it once if it is off.
5. Return the exposure and where the star is. The host takes its frames as usual, with no dithering (the star must
   stay put), and stacks them with `engine.stack`.

Every move is an ordinary plate-solve centring on a J2000 position, so the host's own guards (horizon, Sun,
meridian) still apply.

## The host interface

```python
class Host(Protocol):
    tolerance_arcsec: float          # how close centre() gets
    memory: dict                     # kept between nights; spectrakit stores {"axes": [...]} in it
    def centre(self, ra_hours, dec_deg, label) -> dict:   # Go To + plate-solve centring, J2000 in;
        ...                          # out: {"ra_hours", "dec_deg", "scale_arcsec_px", "rotation_deg"} of the frame centre
    def grating(self) -> None: ...   # the filter wheel to the grating (with its focus offset)
    def test_frame(self, seconds) -> tuple: ...   # (image array, header dict, clipping ceiling or None)
    def note(self, text, level="info") -> None: ...
    def stopped(self) -> bool: ...
    def remember(self, memory: dict) -> None: ...
```

AstroCave's host is `acave_api/spectrum_host.py`, about 80 lines.

## From another language

A plugin written in another language (.NET, for example) uses a command line with JSON out. It can run these from
its own sequence instructions: take the frame, ask spectrakit, then do the move or exposure itself.

```
python -m spectrakit measure FRAME [--expect X Y --radius PX]
python -m spectrakit exposure FRAME --seconds S
python -m spectrakit goal --shape H W --direction D --slope S --margin PX
python -m spectrakit aim --star RA_H DEC --want X Y --centre X Y --scale ARCSEC_PX --rotation DEG --axes S P F
python -m spectrakit learn --star RA_H DEC --solved RA_H DEC SCALE ROT --centre X Y --seen X Y
python -m spectrakit reference --lat LAT --lon LON [--target-alt DEG]
python -m spectrakit stack FRAME...
```

The command prints JSON and exits 0 when it works. When it fails it prints `{"error": "..."}` and exits 2.

A sequencer plugin would map onto this as:

- **Center** (the sequencer's plate solve and centre) is `centre`.
- **Switch Filter** is `grating`.
- **Take Exposure** saves a test frame, and `spectrakit exposure` then gives the next exposure.
- `spectrakit aim` gives the RA/Dec for a second **Center**.
- The light frames follow as an ordinary **Smart Exposure** with dithering off.

## What it does not do

As in the earlier workbench, it never identifies a line automatically or names an element as found. It applies no
dark, flat or instrument-response correction unless the user supplies one. It fits no temperatures, velocities or
abundances. Results carry their limitations with them.
