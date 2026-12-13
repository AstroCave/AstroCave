# AstroCave

**Open observatory control for Raspberry Pi and mini PCs.** Run your telescope, camera, focuser, filter wheel,
guiding and power from a web browser, on a Pi 4, Pi 5 or an x86-64 mini PC that lives on the pier.

[Website](https://astrocave.org) · [Install](INSTALL.md) · [User guide](docs/USER-GUIDE.md) · [Releases](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## What it does

- **Capture:** preview and sequenced imaging (Autorun) with darks, flats and bias, per-target plans, live
  stacking, solar and lunar modes.
- **Point and focus:** GoTo with plate-solve-and-sync (ASTAP), autofocus with per-filter offsets, temperature
  refocus, meridian flips, polar alignment.
- **Guide:** headless PHD2 with guiding analysis and per-frame quality.
- **Power and safety:** SVBony SV241 Pro power and per-heater auto-dew, USB health and recovery, a stored park
  position and home guard, and a roof safety interlock for roll-off observatories.
- **Sky:** a live sky atlas of your own horizon (**Skyline Scan** maps the local horizon from the camera),
  automatic filter identification, catalogue details from OpenNGC.
- **Science:** a nightly transient search on galaxies and signed, verifiable picture releases.
- **Bring your ASIAIR setup:** imports ASIAIR plan (`plan.json`) and database (`userData.db3`) files and writes
  an ASIAIR-compatible folder layout, for interoperability.

**Hardware it is used with:** ZWO ASI cameras, EAF focusers, EFW filter wheels and AM3/AM5 mounts; SVBony SV241
Pro power boxes; anything with an INDI driver should work. See [`INSTALL.md`](INSTALL.md) for requirements.

> AstroCave moves real equipment. Read the safety section of the user guide, set a park position before you
> leave a mount unattended, and watch the first sessions.

## Install

On a fresh 64-bit Raspberry Pi OS (Bookworm or later) or Ubuntu 24.04+ / Debian 12+ mini PC, unpack the release
and run `sudo ./install.sh`: one command, a few questions, all four phases. Full steps in [`INSTALL.md`](INSTALL.md).
The sections further down are for developers and for re-running one phase by hand.

## Repository layout

| Path | What |
|---|---|
| `INSTALL.md`, `install.sh` | installing on a new computer (start here) |
| `docs/USER-GUIDE.md` | the user manual: setup, a tour of the page, every routine step by step, safety, troubleshooting |
| `docs/API.md` | accounts, API tokens and the `/api/v1` reads for your own scripts |
| `CHANGELOG.md` | releases and what each one does |
| `LICENSE`, `NOTICE.md` | GPL-3.0, bundled data and third-party notices |
| `phase4/docs/` | how the more involved features work (e.g. `skyline-scan.md`, `camera-settings.md`) |
| `phase1/` | Phase 1: base system (packages, service user, data volume, network and hotspot fallback, SSH, firewall) |
| `phase2/` | Phase 2: device layer (INDI build, `acave-devices`, udev, systemd) |
| `phase3/` | Phase 3: guiding and solving (PHD2 headless service, ASTAP, `acave-guide`, `acave-solve`) |
| `phase4/` | Phase 4: `acave-api`, the web page and API (https on 443 with its own certificate, http on 8080) |
| `processing/` | optional processing helpers |
| `tests/` | off-device test suites (bats + Python unittest) with simulated devices |

## Licence and trademarks

AstroCave is free software under the **GNU General Public License version 3** ([`LICENSE`](LICENSE)). Bundled
data keeps its own licence ([`NOTICE.md`](NOTICE.md)). It comes with no warranty.

ASIAIR is a trademark of ZWO. ZWO, SVBony and other product names are trademarks of their owners. AstroCave is
not affiliated with or endorsed by ZWO or SVBony.

The AstroCave name and logo are trademarks of the AstroCave project. The GPL covers the code, not the name or
logo: please don't use them for your own products or forks without permission.

## Phase 1 quick start (on the Pi)

**Prerequisites:**
- **64-bit Raspberry Pi OS, Bookworm or later**, on a Pi 4 / 400 / CM4 or a
  Pi 5 / 500 / CM5, **or an x86-64 mini PC** with Ubuntu 24.04 or later (or Debian 12 or later); tested on a
  Celeron J4125 mini PC (8 GB, eMMC) since 0.13.227
- network access for `apt`

**Steps:**

1. Copy the files to the Pi and install the config:
   ```bash
   scp -r AstroCave pi@raspberrypi.local:~
   ssh pi@raspberrypi.local
   cd ~/ACave/phase1
   sudo install -D -m 600 config/acave.conf.example /etc/acave/acave.conf
   sudo nano /etc/acave/acave.conf    # WIFI_COUNTRY, DATA_DEVICE, SSH key, ...
   ```
2. Preview everything without changing the system:
   ```bash
   sudo ./provision.sh --dry-run
   ```
3. Run it for real. Add `--format-data /dev/XXX` **only** for a new or empty
   data disk; it ERASES that disk.
   ```bash
   sudo ./provision.sh --format-data /dev/sda      # Pi 4: USB 3 SSD
   sudo ./provision.sh --format-data /dev/nvme0n1  # Pi 5: NVMe HAT
   ```
4. Reboot and verify:
   ```bash
   sudo reboot
   sudo ./verify.sh
   ```
5. Set the Samba share password once:
   ```bash
   sudo smbpasswd -a "$USER"
   ```

**Useful options:**
- `--only network,ssh` / `--skip samba`
- `--log-json`
- `--enable-overlay`: read-only root, after phases 2–3 are installed; needs a
  separate data disk
- `--disable-overlay`

**Exit codes:**
- 0: OK
- 1: a step failed
- 2: config or arguments
- 3: unsupported board or OS

### Pi 4 vs Pi 5: handled automatically

| Area | Pi 4 / 400 / CM4 | Pi 5 / 500 / CM5 |
|---|---|---|
| Detection | `/proc/device-tree/model` → `pi4` | → `pi5` |
| Boot config | one managed block in `config.txt` with `[pi4]` / `[pi5]` sections; the firmware applies only the matching one | same file |
| Data disk | USB 3 SSD (`/dev/sdX`). NVMe refused: no PCIe slot (CM4 excepted) | NVMe HAT (`dtparam=pciex1`, optional gen 3) or USB SSD |
| Pi power | 5.1 V / 3 A | 5 V / 5 A PD; `usb_max_current_enable=1` for 1.6 A USB |
| Clock | no RTC: `fake-hwclock` + NTP, or `PI4_RTC_HAT=ds3231` | on-board RTC (fit the battery) |
| Live-view video (phase 4) | hardware H.264 available (`h264_v4l2m2m`) | no H.264 encoder: MJPEG / software |
| NVMe tooling | not installed | `nvme-cli` |
| EEPROM boot order hint | unchanged | `BOOT_ORDER=0xf416` to boot from NVMe |

### What phase 1 sets up

- **Service account `acave`** (no login shell), in `dialout plugdev video i2c
  gpio`. Later phases run INDI, PHD2 and acave-api as this user. The admin user
  joins the `acave` group.
- **Data volume** mounted by UUID at `/srv/acave/data` (`nofail`, so boot never
  hangs on a missing disk). It gets the ASIAIR-compatible tree: `Autorun/`,
  `Plan/`, `Stacked/DSO/Master {Dark,Flat,Bias}/`, `GuidingDarkLibrary/`,
  `log/`, `Live/`, `Preview/`. The group-writable setgid directories are shared
  by `acave` and the admin.
- **Kernel cmdline** `usbcore.usbfs_memory_mb=256`: large USB buffers for ZWO
  cameras.
- **Network:**
  - hostname from `ACAVE_HOSTNAME` (default `acave`, reachable as `<name>.local`)
  - Wi-Fi country
  - NetworkManager hotspot `ACave-XXXX` on 10.0.0.1/24, as a fallback when no
    known Wi-Fi is in range. A timer checks every
    2 min and rejoins known networks.
  - The hotspot passphrase is random unless set. It's stored root-only in
    `/etc/acave/hotspot.psk` and in the NetworkManager keyfile, never passed on
    a command line or written to logs.
- **SSH:** your public key is installed. Password login is disabled **only
  once a key is present**, so you can't lock yourself out.
- **Samba:** the `acave-data` share is **authenticated, no guest access**,
  SMB2+.
- **Firewall (nftables):**
  - default-deny inbound
  - open everywhere: SSH, mDNS
  - LAN only: web (80/443/8080), Samba
  - hotspot interface only: DHCP/DNS
  - **INDI 7624 and PHD2 4400 stay local**
- **Time:** NTP on. RTC as above.

## Phase 2 quick start (on the Pi, after phase 1)

```bash
cd ~/ACave/phase2
sudo ./setup.sh --dry-run                # preview
sudo ./setup.sh                          # builds INDI from source (Pi 5 ~25 min, Pi 4 4 GB ~60 min, Pi 4 2 GB ~2 h), installs everything
sudo nano /etc/acave/devices.toml        # adjust device prefixes if needed
acave-devices identify --diff 20         # then plug in the SV241 Pro -> copy its ID_PATH
sudo nano /etc/acave/devices.toml        # set powerbox.udev_id_path
sudo ./setup.sh --skip-build --start     # regenerate udev rules, start indiserver + bring-up
acave-devices status                     # devices, connection state, SV241 outputs and sensors
```

**Why a source build:**
- The SV241 Pro driver (`indi_svbony_powerbox`) was merged into INDI on
  2025-12-20 (indilib/indi#2311).
- Distro packages predate it.
- `install-indi.sh` picks the newest `vX.Y.Z` tag, **refuses a release that
  lacks the driver**, sizes `make -j` to the Pi's RAM (Pi 4 4 GB → 2 jobs), and
  skips the build when the same release is already installed. Below 3 GB RAM it adds a
  temporary 2 GB swap file for the build and removes it afterwards.

**Drivers** (from INDI's `drivers.xml`):

| Gear | Driver |
|---|---|
| SV241 Pro | `indi_svbony_powerbox` (fixed 115200 baud) |
| ASI cameras | `indi_asi_ccd` |
| EAF | `indi_asi_focuser` |
| EFW | `indi_asi_wheel` |
| **ZWO AM3 (USB)** | `indi_lx200am5` (the "ZWO AM5" driver covers AM3, AM5 and AM7) |

**`acave-devices` commands:**
- `bringup`:
  1. Connect the power box first: auto-search off, pinned port, settings saved.
  2. Turn on the DC outputs and the USB groups that devices depend on.
  3. Wait `enumerate_wait` seconds.
  4. Connect the cameras, EAF, EFW and mount (serial mode, `/dev/zwo-mount`, 9600 baud).

  A missing optional device doesn't block the others. A power-box failure
  stops the run.
- `shutdown`: the reverse; the power box goes last.
- `recover <role>`: power-cycle that device's SV241 USB group and reconnect
  everything on it.
- `power dc|usb|dew|volts`: manual control.
- `plan …`: dry view of any of the above.
- `udev-rules`, `identify`

**udev** (`/etc/udev/rules.d/99-zz-acave.rules`):
- ZWO USB devices get `0660` + `plugdev`, not the vendor's world-writable
  `0666`.
- `/dev/zwo-mount` for ZWO's USB serial: the AM3 is `03c3:4001`, as seen in
  your backup.
- `/dev/svbony-powerbox`, pinned by USB path or serial. The INDI driver has no
  auto-detect of its own.

**systemd:**
- `acave-indi.service` runs `indiserver` as `acave`, with the driver list from
  `/etc/acave/indi.env`.
- `acave-devices.service` runs the bring-up on boot and the orderly shutdown
  on stop.

## Phase 3 quick start (on the Pi, after phase 2)

```bash
cd ~/ACave/phase3
sudo ./setup.sh --dry-run                # preview
sudo ./setup.sh                          # builds PHD2 (Pi 4 2 GB ~1-1.5 h), downloads ASTAP + D50 database (~870 MB)
sudo nano /etc/acave/guiding.toml        # guide scope focal length, exact guide camera name
sudo ./setup.sh --skip-build --skip-astap --reset-profile --start
sudo ./selftest.sh                       # no cameras needed: PHD2 simulator + INDI simulators (+ --fits FILE for ASTAP)
acave-guide status
```

**What it installs:**
- **PHD2** (latest `vX.Y.Z`, built against phase 2's INDI; Debian's package would replace our libindi).
  Runs as `acave` on a private virtual display (`xvfb-run`, no TCP); event server on 4400, firewalled.
- **PHD2 profiles**, written as a PHD2 settings file and loaded with `phd2 -l`:
  1 `AstroCave` (INDI camera + INDI mount, your gear), 2 `AstroCave Simulator` (PHD2's built-in simulator),
  3 `AstroCave INDI Simulator` (INDI guide/telescope simulators on port 7625, used by the self-test).
  Update checks are off and the first-run wizard is suppressed. `--reset-profile` rewrites them, which also
  clears PHD2's calibration; otherwise an existing PHD2 config is kept.
- **ASTAP** command-line solver + **D50** database in `/opt/astap` (D50 suits 0.2°-6° fields; yours is
  0.58° × 0.33° at 1093 mm, the focal length of your guide scope). The database `.deb` is unpacked
  with `dpkg-deb -x`, so no package scripts run; SHA-256 of both downloads is recorded in
  `/var/lib/acave/astap.state` (SourceForge serves unversioned "latest" files).

**Commands:**
- `acave-guide status | use gear|simulator | connect | guide [--recalibrate] | watch [s] | dither [px] | stop | selftest`
- `acave-solve IMAGE [--ra DEG --dec DEG] [--radius DEG] [--fov DEG | --setup NAME] [--focal-length MM]` → JSON with
  RA/Dec, scale, rotation, measured field height, and which field size was used (`fov_source`)
  - Works with any scope and camera. The field height comes from `--fov` (0 = ASTAP reads the header or searches),
    else `--setup NAME`, else the image's FITS header (`FOCALLEN` + `XPIXSZ`, or a recorded scale), else the default
    `[solver.setups.*]` in `/etc/acave/guiding.toml`. A solve that fails with an *assumed* field is retried once with
    ASTAP's own field search. `acave-solve --list-setups` shows the configured setups.
  - D50 covers fields of about 0.2–6°; wider (camera-lens) fields need a different ASTAP database.

**Not yet verified on hardware:** the PHD2 build on Trixie's GCC 14, guiding with the ASI120/AM3,
the guide-scope focal length (set it in the profile), ASTAP on a real ASI585 frame.

## Phase 4 quick start (on the Pi, after phases 2-3)

```bash
cd ~/ACave/phase2 && sudo ./setup.sh --skip-build    # phase 4 uses phase 2's INDI client
cd ~/ACave/phase4 && sudo ./setup.sh --start
# open https://NAME.local/ (trust its certificate: Settings → Secure connection) or http://NAME.local:8080/   (API docs: /api/docs)
```

**Mount park (read this if you have a roof):** INDI 2.2.5's ZWO AM3/AM5/AM7 driver implements *Park* as
*go home* (counterweight down, pointing at the pole), which can hit a low roof. Phase 2 builds INDI master
(pinned in `phase2/install-indi.sh`), whose driver parks **straight to the park position stored in the mount**
(`:hP#`) when its *custom park* switch is on, and goes home when it is off. The switch turns on when the
driver's *Set Current Park* stores the current position in the mount (`:Sp01#`), and is kept in the driver's
config. Upstream keeps it hidden; AstroCave's one patch (`phase2/patches/indi/0001-lx200am5-show-custom-park.patch`)
only shows it, so AstroCave lets the mount park itself only when it can see the switch is on, and then checks the
result against its own saved reference. Otherwise it parks on its own:
- **Set park here** saves where the mount is now (hour angle, Dec, pier side) in `/var/lib/acave/mount-park.json`.
- **Park** slews there, stops tracking, and reports *parked* only once the mount's position matches the
  saved one (`park_tolerance_deg`, same pier side). A stalled or wrong slew is a failure, never "parked".
- With `home_is_safe = false` (the default) AstroCave never sends HOME, and **stops the mount** if any other
  program (e.g. another INDI client) starts the driver's park or home.
- The mount's clock and UTC offset are set from the Pi when it connects; hour angles depend on it.
- Manual moves are capped (`max_nudge_s`, rates up to 60x) and a watchdog stops a move that overruns.
- Gotos (including park) closer than `sun_avoid_deg` to the Sun are refused.

**Dew heater:** set `[dew] heater` in `/etc/acave/api.toml` to the output the heater is on: `"dc:N"` for a
plain 12 V barrel port (AstroCave switches it on for a share of every `cycle_s`, never for less than
`min_switch_s`), or `"pwm:1"`/`"pwm:2"` for the SV241's RCA dew outputs. The web page then offers
**Auto / Fixed % / Off** (remembered in `/var/lib/acave/dew.json`), and that output can no longer be switched
by hand. Auto heats from the probes: full power when the optics (lens probe, else ambient) are within
`full_below_c` of the dew point, none beyond `off_above_c`, linear in between; with no ambient probe plugged
in the humidity is unknown and it runs `no_probe_percent`.

**Health monitoring:** AstroCave watches for failures that are otherwise silent and shows them in a red
banner at the top of the page (history under Devices; also in `journalctl -u acave-api`):
- **Power-box link lost.** After a USB drop the box comes back on a new tty while INDI's driver keeps
  writing to the old one (a storm of "Serial write error"). AstroCave disconnects and reconnects the box,
  switches its bring-up outputs back on, and retries with growing gaps if that fails.
- **Input voltage** outside `min_input_volts`..`max_input_volts`. A reading of a few volts means the
  12 V supply is missing (the box's controller runs on in USB power) or its sensor has failed.
- **Devices that drop off** (cameras, focuser, wheel, mount) are reconnected; a device missing from INDI
  altogether (unplugged, USB power off) raises an alarm. Settings: `[health]` in `api.toml`.

**Camera, focuser, filter wheel:** the page's Camera panel takes exposures on the main camera (gain,
offset, binning, light/dark/flat/bias, cooler). The INDI driver writes each frame straight to
`/srv/acave/data/.incoming` (no 17 MB frame through the INDI socket); AstroCave then names and files it in the
ASIAIR-compatible layout and shows a stretched colour preview:
- **Preview**: shown on the page, file not kept. **Preview + save**: `Preview/<target>/`.
- **Capture**: `Autorun/Light/<target>/Light_<target>_<exp>s_Bin<b>_<filter>_<camera>_gain<g>_<YYYYMMDD-HHMMSS>_<temp>C_<seq>.fit`
  (darks, flats and bias in `Autorun/Dark|Flat|Bias/`), the ASIAIR-compatible naming pattern.
- On every connection AstroCave points the camera driver's `ACTIVE_DEVICES` at the real mount, EAF and EFW (INDI
  defaults to its simulators), so FITS headers carry the real RA/Dec, filter and focuser position; AstroCave adds
  `OBJECT` and, if set in `[camera]`, `FOCALLEN`/`APTDIA`.
- Focuser: step buttons, go to position, stop (limited to the EAF's own range). Filter wheel: pick a slot.

**The page** has modes across the top (**Preview**, **Autorun**, **Guide**), an
always-visible **STOP mount**, status chips (camera temperature and cooler, mount, guiding RMS, EAF, filter,
power), the image in the middle, shooting controls on the right (exposure list from 1 ms to 30 min plus custom,
gain, offset, bin, filter, target; Autorun adds frame type and frame count) and tool panels on the left
(camera/cooler, mount, focuser, filters with editable names, power and dew, devices and events, settings with
°C/°F). Picking a filter moves the wheel at once. **Guide** shows the guide camera live through PHD2 (AstroCave
starts PHD2 looping while you watch and stops it again when you leave, but never stops guiding), with exposure,
Loop/Guide/Stop, a RA/Dec error graph and RMS.

**Guide camera live view** works with or without PHD2: while PHD2 is looping or guiding the Guide view shows
PHD2's frames; otherwise AstroCave runs the guide camera itself (exposure 1 ms-10 s, gain, bin), switching the
driver to disk only for its own frames so PHD2 always gets the camera back. **Loop (live)** does the same for the
main camera (e.g. manual focusing); every frame reports its star count and HFR.

**Which camera is which:** the Camera panel picks the main and the guide camera from the connected cameras
(default: devices.toml roles; kept in `/var/lib/acave/cameras.json`).

**Autofocus** (Focuser panel): steps the focuser through a V-curve around the current position (step size, points
per side, exposure, binning, gain, backlash approached from below, minimum stars), measures HFR on each frame
(numpy star finder), fits HFR² with a parabola in a window around the best point (extends the scan once if the
best focus is beyond it), moves to the minimum and takes a check frame; failure or Stop returns to the start.
Shows the V-curve live, the result and a history. Automatic runs: before each Autorun of lights, every N hours,
every N frames, or after a focuser temperature change; per-filter AF exposures and focus offsets (applied when the
filter changes). Settings in `/var/lib/acave/autofocus.json`.

**Skyline Scan** (Sky mode → Local horizon): measures the trees and buildings around the scope by judging each frame by *where* its stars are (haze thins them evenly, a tree leaves an empty region with an edge) and placing each edge within the frame; every frame is kept with its verdict. How it works: [`phase4/docs/skyline-scan.md`](phase4/docs/skyline-scan.md).

**Sky atlas** (the **Sky** mode): a live map of your sky (horizon, altitude limit, meridian, constellations,
stars to magnitude 6, every Messier object plus bright NGC/IC objects, the scope's position; drag to pan, wheel or
+/− to zoom, click an object). Search 12,825 deep-sky objects and 493 named stars by catalogue number or common
name ("M31", "NGC 7000", "horsehead", "Vega"); "Tonight's best" ranks Messier objects by dark hours above the
altitude limit. Each object shows where it is now, when it is highest, an altitude graph for tonight, **Go to**
(J2000, precessed; refused below the altitude limit or near the Sun) and **Use as target** for Autorun.
Go to also takes typed coordinates (Mount panel). The map is photographic: NASA/Goddard SVS Deep Star Maps 2020
(Gaia DR2, public domain) projected onto your sky by WebGL, with your site's sky darkness (Settings → SQM/Bortle),
twilight, moonlight, horizon haze and ground; the Moon (with phase) and planets are computed in AstroCave. Browsers
without WebGL2 get the drawn map. Data: OpenNGC (CC BY-SA 4.0), d3-celestial (BSD) and NASA SVS, rebuilt with
`phase4/tools/build_sky.py` and `build_sky_texture.py`; see `phase4/acave_api/data/ATTRIBUTION.md`.

**Plate solve and centre:** Go to (Sky or Mount panel) can centre the target: after the slew AstroCave takes a frame
(3 s, bin 2), solves it with ASTAP (phase 3, `/etc/acave/guiding.toml` [solver]), and if it is more than the
tolerance (1′) off it syncs the mount to the solved position and goes again (up to 3 tries; if the mount refuses
to sync it aims off by the measured error instead). **Plate solve now** solves where the scope points without moving
it. STOP mount also stops centring. Settings in `/var/lib/acave/center.json`.

**Coming in phase 4:** automatic setup (guide/main focal lengths measured by plate solving, PHD2 profile built for you),
sequencer with `plan.json` import, roof interlock.

## Development

```bash
brew install bats-core shellcheck     # macOS; apt install bats shellcheck on Linux
shellcheck -x phase1/provision.sh phase1/verify.sh phase1/lib/*.sh phase1/steps/*.sh
bats tests/phase1 tests/phase2 tests/phase3 tests/phase4   # 55 shell tests
python3 -m unittest discover -s tests/phase2   # 48 tests, incl. a simulated indiserver over TCP
(cd tests/phase3 && python3 -m unittest discover -s .)   # 45 tests, simulated PHD2 server + fake astap_cli
(cd tests/phase4 && python3 -m unittest discover -s .)   # 123 tests, simulated mount, cameras, focuser, wheel, power box and PHD2 (API tests need fastapi + httpx)
```

The tests build fake Pi 4 and Pi 5 filesystem trees and run the real
`provision.sh --root <tree>` against them. In that mode commands are printed
instead of executed, and files are written into the tree.

Coverage:
- board, OS and architecture detection; Pi 4 NVMe refusal
- the "OS disk is never the data disk" guard and the explicit-format
  requirement
- idempotent re-runs
- SSH lock-out protection
- the hotspot passphrase never reaching the output
- firewall and Samba rendering
- JSON logs

Phase 2's end-to-end tests run the real INDI client and bring-up logic over
TCP against `tests/phase2/fake_indiserver.py`. That simulation models:
- the SV241 Pro's standard power properties
- ZWO devices appearing only once their USB group is powered
- the AM3 needing serial mode, the pinned port and 9600 baud

**Not yet verified on hardware:**
- phases 1–2 on a real Pi 4 / Pi 5
- the exact INDI device names of your EAF and EFW (the config lists
  alternatives; check with `acave-devices status`)
- the SV241 Pro's USB-serial adapter ID
