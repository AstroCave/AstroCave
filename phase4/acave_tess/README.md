# AstroCave TESS search (acave_tess)

## In AstroCave

**Science → Transients → TESS search (experimental)**: name a field (a survey target's own position is used; any
other name is looked up, or give RA and Dec) and how many of the newest sectors, then **Search TESS**, or
**Every survey target**. The job runs on the processing computer, in the same transients service as the blink
search (`acave_transients.service`), which asks the rig for TESS jobs only when its Python has this folder's
packages:

```bash
python3 -m pip install -r phase4/acave_tess/requirements.txt   # the Python the transients service runs with
```

The report (every plot inside it) opens from the job's line; the best candidates with no catalogue match (vetting
score 0.8 and up, at most five per search) join the survey's candidate list, marked TESS, where **Re-shoot** adds the
field to the end of tonight's plan. Work, cutouts and the model live in `~/ACave-dev/tess` on that computer:

- `~/ACave-dev/tess/models/vetter.joblib`: the vetting model (else the old `~/ACave/tess_transients/models/` one).
  Train it with the same Python as the service; a model from another scikit-learn is not used (the report says so).
- `~/ACave-dev/tess/tns.json`: `{"TNS_BOT_ID": "...", "TNS_BOT_NAME": "...", "TNS_API_KEY": "..."}` (launchd gives the
  service no shell environment). Without it TNS is skipped and a reported supernova can show as UNKNOWN.
- `~/ACave-dev/tess/jobs/<job>`: each job's run (re-queued jobs resume), `~/ACave-dev/tess/cache`: cutouts while searched.

By hand, from `phase4`: `python3 -m acave_tess.job --name "M 101" --out /tmp/m101` runs one job exactly as the
service does; `python3 -m acave_tess.selftest` is the offline check.

## The command line (formerly `~/ACave/tess_transients/tess_hunt.py`)

Run from `phase4` as `python3 -m acave_tess <command>`; working files (`tess_cache/`, `results/`, `runs/`, `models/`)
go in the current folder.

Finds brightening events in TESS full-frame images and flags the ones that no
catalog knows about. Known transients are used only to check that it works
(validation mode).

## How it works

1. **Data**: TESScut cutouts of the full-frame images (every pixel TESS saw, not
   just catalogued targets), pulled from MAST per sector, cached locally.
2. **Difference imaging**: per-frame background plane removed (scattered light),
   frames binned in time, then compared with a reference image built from the
   fainter of the first and last ~2 days of the sector. This catches events that
   rise and stay up (supernovae, TDEs) and ones that come and go (flares, CV
   outbursts, novae).
3. **Detection**: a pixel must stay above 5 sigma for 3 consecutive 1-hour bins
   (or burst above 12 sigma). Hit pixels are grouped into candidates, with a
   light curve, rise time, duration and a rough class
   (flare / fast outburst / slow rise SN-like / outburst).
4. **Artifact tests**: dipole residuals around bright stars (pointing drift) and
   moving sources (asteroids) are flagged.
5. **Cross-match** (`acave_tess/crossmatch.py`): TNS, VSX, SIMBAD, Gaia DR3
   (with its variability flag) and SkyBoT asteroids as seen from TESS. Each
   candidate gets a status; anything starting with **UNKNOWN** is what you are
   hunting for:
   - `UNKNOWN near galaxy`: possible new supernova/TDE, with the host named
   - `UNKNOWN on star`: possible new flare star, CV or YSO outburst
   - `UNKNOWN (no counterpart)`: check by eye first, could be faint or an artifact

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate   # required on Homebrew Python; re-run 'source' in each new terminal
python3 -m pip install -r acave_tess/requirements.txt
python3 -m acave_tess.selftest      # offline self-test, should end with ALL SYNTHETIC TESTS PASSED
```

## Use

```bash
# Which sectors cover a position
python3 -m acave_tess sectors --ra 105.0475 --dec -66.0403

# Search one field (60x60 px = 21 arcmin), chosen sectors or all of them
python3 -m acave_tess search --ra 105.0475 --dec -66.0403 --size 60 --sectors 4 5

# Search a list of fields (galaxy clusters, nearby galaxies, CVZ fields ...)
python3 -m acave_tess search --regions acave_tess/examples/regions.csv

# Validation: does it recover known transients?
python3 -m acave_tess validate --known acave_tess/examples/known_transients.csv --no-keep

# Tune: --mode extragalactic (6 h bins, slow events) or galactic (30 min bins, short flares)
python3 -m acave_tess search --ra ... --dec ... --mode galactic --nsigma 6
```

Outputs go to `results/`:
- `candidates.csv`: every candidate with position, times (BTJD and MJD),
  rise/duration, peak brightness, class guess, status and best catalog match
- `candidates_unknown.csv`: just the UNKNOWN ones
- `xmatch.json`: full catalog results per candidate
- `plots/<id>.png`: reference image, difference image at peak, light curve

### Automatic vetting (local machine learning)

`train` injects fake supernovae, TDEs, flares and outbursts into your real
cutouts, runs the search, and trains a small classifier (scikit-learn gradient
boosting, a few seconds on a laptop CPU) to tell injected events from the
field's junk. After that, every `search` and `batch` run adds a `real_score`
(0 to 1) and sorts by it; candidates under 0.3 skip the catalog cross-match.

```bash
python3 -m acave_tess train --cutouts tess_cache/*.fits      # writes models/vetter.joblib + models/injections.csv
```

First result (6 cutouts from sectors 1 to 3 and 6 to 8, 48 injection runs):
at a 0.5 cut the model keeps about 65% of real events and drops about 93% of junk.
The real ASASSN-18tb, which was left out of training, scored highest of all
41 and 50 candidates in sectors 1 and 2 (0.99 and 0.73), and was the only one above 0.5.
Recovered fraction of injected events by peak brightness:

| peak Tmag | outburst | SN | TDE | flare |
|---|---|---|---|---|
| 14 to 15 | 1.00 | 1.00 | 0.43 | 0.40 |
| 15 to 16 | 0.74 | 0.44 | 0.56 | 0.33 |
| 16 to 17 | 0.71 | 0.40 | 0.35 | 0.00 |
| 17 to 18 | 0.57 | 0.31 | 0.29 | 0.12 |

Short flares are mostly lost at the default 1-hour binning; use `--mode galactic`
for those. Retrain whenever you have more cutouts: more fields = better model.

### Batch search over many fields

```bash
python3 -m acave_tess make-fields --out fields.csv --limit 200    # nearby bright galaxies (2MASS Redshift Survey)
# if VizieR is unreachable, use the bundled list of 24 bright nearby galaxies:
#   --fields acave_tess/examples/fields_nearby_galaxies.csv
python3 -m acave_tess batch --fields fields.csv --out runs         # Ctrl+C any time; re-run resumes
```

Defaults: newest 2 sectors per field, 40x40 px, 3 parallel downloads, cutouts
deleted after searching (`--keep` to keep). Results:
`runs/all_candidates.csv` (everything) and `runs/shortlist.csv` (UNKNOWN status,
best `real_score` first). To look at one shortlisted candidate, run
`search --ra ... --dec ... --sectors N` on it to get its plots.

### TNS (recommended)

TNS is the authority on reported transients. Make a free TNS account, create a
"bot", and set:

```bash
export TNS_BOT_ID=12345 TNS_BOT_NAME=astrocave_bot TNS_API_KEY=...
```

Or download a TNS CSV export and pass `--tns-csv file.csv`. Without either,
the run still works but TNS is skipped (noted in `xmatch_errors`).

### Variable stars (shared with the AAVSO work)

`acave_tess/variability.py` takes a light curve plus coordinates or a TIC
id and returns the VSX match, Lomb-Scargle and BLS periods, a class guess and
times of minimum for eclipsing binaries:

```bash
python3 -m acave_tess characterize --cutout tess_cache/<file>.fits --ra 64.5 --dec -63.6
```

```python
from acave_tess.variability import characterize
res = characterize(time_btjd, flux, coord=SkyCoord(...))   # or tic=123456789
```

## Before you report something

A TESS pixel is 21 arcsec, so blends are common. For each UNKNOWN candidate:
look at the plot, check the position in Pan-STARRS/Legacy Survey/DSS images,
check ATLAS/ZTF/ASAS-SN forced photometry for the same dates, and search TNS
by hand. A real new transient can be reported to TNS (needs a TNS account and
group).

## Limits (measured on real data)

Validation on the processing computer: YZ Ret (nova) recovered in sector 29. ASASSN-18tb
(SN Ia, about Tmag 16.5) recovered in sectors 1 and 2 after the fixes below,
ranked 7th and 1st of about 15 to 20 "real-looking" candidates per sector.
ASASSN-19bt (TDE, peak about V 16.8) is **not** detectable with this pipeline:
in sectors 7 and 8 the per-orbit brightness ramps of the surrounding stars are
10 to 30 times larger than its signal.

- Early sectors (1 to 13) have strong systematics: every star drifts by 2 to 5%
  over an orbit. The detector removes the shared part (brightness scale, shifts,
  PSF width), and flags anything whose light curve has the same shape as the rest
  of the field as `artifact (field-wide systematic)` (column `common_mode`
  near 1). Expect 15 to 20 candidates per 50x50 cutout that still need cross-match
  and a look by eye.
- Practical limit: roughly Tmag 16.5 for slow events on a faint host. Fainter or
  sitting on a bright star = likely lost.
- A transient already bright through the whole sector has no clean reference;
  run the neighbouring sector too.
- Downloads: 30-min cadence sectors (1 to 26) are about 60 MB for 50x50 px;
  200-s cadence sectors (56+) are about 0.5 to 1 GB. Use `--size 30` (validation
  default) and `--no-keep` to delete each cutout after it is searched.
