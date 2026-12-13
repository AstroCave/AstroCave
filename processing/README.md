# AstroCave Processing

The companion for a computer that runs **PixInsight** (macOS or Linux, your own PixInsight licence). It takes an
AstroCave rig's processing jobs: fetches the frames, stacks and finishes them with AstroCave's presets (galaxy v6,
nebula, mosaics), and puts the finished 16-bit TIF in the rig's Gallery and/or the working files on your NAS.

## Install

1. PixInsight installed and **opened once at this computer's screen** (activate it, answer any first-start question,
   quit). The companion needs it to run scripts unattended; until then it says so on the rig's page.
2. Python 3.10 or newer with numpy, astropy and scipy, in a Python of its own (recent macOS package-manager and
   Linux Pythons refuse `pip install --user` with "externally-managed-environment"):
   `python3 -m venv ~/AstroCave/processing-venv` then
   `~/AstroCave/processing-venv/bin/python -m pip install numpy astropy scipy pillow opencv-python-headless`
   (pillow and OpenCV: for the rig's own Sun, H-alpha and Moon stacks, which a rig hands to this computer when the
   detail is better here or it is clearly quicker; without them this computer takes deep-sky jobs only).
   Run every command below with that Python (`~/AstroCave/processing-venv/bin/python -m acave_processing ...`): setup
   records it, so the login item and every job use it.
3. Get the companion: on the rig's page, **Processing** → **How to set up a computer** → **Download AstroCave
   Processing** (or the `processing` folder of an AstroCave release). Copy it to this computer and unpack it **in a
   folder that stays**, because the login item runs from there (not Downloads or the Desktop):
   `mkdir -p ~/AstroCave/processing && tar xf "$(ls -t ~/Downloads/astrocave-processing-*.tar* | head -1)" -C ~/AstroCave/processing`
   (the download is in Downloads; the browser may have unpacked it to a `.tar`: this takes either).
   Then, in the unpacked folder (`cd ~/AstroCave/processing/astrocave-processing-*`), run
   `~/AstroCave/processing-venv/bin/python -m acave_processing setup`:
   - it finds PixInsight and tests it,
   - lists the AstroCave rigs on the network (or asks for the rig's name, e.g. `astrocave.local`),
   - asks for the six-digit code: on the rig's page, **Processing** (in the left column) → **Add a processing computer**,
   - starts itself with the computer (a login item on macOS, a user service on Linux).
4. On the rig's page, choose for this computer which jobs it takes and where the finished picture goes.
5. **More than one rig** (e.g. pier1 and pier2): a companion serves one rig; for the next one, in the same folder,
   `~/AstroCave/processing-venv/bin/python -m acave_processing setup --another-rig pier2` with that rig's code. It gets its
   own settings folder and its own login item, beside the first.

`~/AstroCave/processing-venv/bin/python -m acave_processing check` shows what is found and working.

**An outgoing-connection firewall** (an app that asks before programs connect out) must let this computer's Python reach the rig
(its address, port 8080): until it does, the first connection waits at a window on the screen and pairing times out.
**A rig on another network** (another subnet) does not show in the list: give its address, e.g. `--rig 192.168.1.50`.

**Older nights' frames come from the NAS:** the rig clears its frames some days after copying them to the NAS, so the
companion reads them from the NAS share when this computer has it mounted (SMB or NFS; found from the rig's own NAS
settings, or `setup --nas /Volumes/Share`). Linux without a screen: install `xvfb-run`
(PixInsight then runs in a virtual screen); for the service to run without anyone logged in, `loginctl enable-linger`.

The companion's key opens only processing on the rig (jobs, frames, the Gallery upload); removing the computer on the
rig's page ends it at once. Colour calibration (SPCC) uses the Gaia DR3/SP catalogue if it finds it
(`setup --gaia DIR`); without it, that step is skipped.

## Sign for release

For an observatory that signs its finished pictures with its own signing engine (a separate program), the companion has a
**Sign for release** step. The engine does all of the signing (star marks, visible text, watermark, metadata, catalog
serial, provenance record, optional Ed25519 signature); the companion only runs it as a separate program, reads its
`--json` result and says in plain words what it means. The XISF master and the TIFF you choose are only read.

1. Once, tell it where things are (there is **no default catalog**: it will not run until you choose one):
   `python3 -m acave_processing sign-settings --engine PATH/SIGNING-ENGINE --catalog PATH/catalog.json [--key ARTWORK_KEY]`
   (`--python` if the engine needs another Python than the one in its first line; `--out-dir` for one output
   folder instead of `RELEASE_ASO` next to each picture; `--key ""` clears the key). A key in a `release-signing`
   folder, which signs AstroCave updates, is refused.
2. `python3 -m acave_processing sign-page` opens the page in the browser (this computer only, with a new code in its
   address each time). Choose the finished TIFF and its XISF master, give the title, and type RA/Dec and DATE-OBS by
   hand only when the master does not have them.
3. **Dry run** always comes first: it shows every check and the serial it *would* give, and writes nothing.
4. **Sign for release** is offered only after a dry run passed, and only for exactly the same files, title, position,
   settings and catalog state; anything changed in between means a new dry run. The result shows each check, the
   full serial and the release files (the `private/` ones are not for sharing).
5. **Check a finished release** re-checks a `…_signed.tif` against its provenance record (and its signature, when the
   key's `.pub` is beside the key or given with `--pubkey`).

The same in a terminal: `python3 -m acave_processing sign IMAGE.tif "Title" [--xisf M.xisf] [--ra .. --dec ..
--date-obs ..]` (a dry run, then it asks before signing) and `python3 -m acave_processing sign-check FILE_signed.tif`.
A signing key with a passphrase asks for it in the terminal window that started the page or the command.

What the engine's answers mean: 3, the sky position (RA/Dec) or the observation date is missing (the page names which
and opens the fields to type them); 4, already signed or its release files already exist (nothing is ever
overwritten); 5, a verification check failed (the failed checks are named; part-made files are moved to
`private/failed-…`, and a serial already taken stays reserved for those pixels); 6, ExifTool failed; 7, the catalog
could not be read or updated (it is never reset).
