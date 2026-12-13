# AstroCave User Guide

AstroCave turns a Raspberry Pi (or a small x86-64 PC) into the controller for your telescope. You run
everything from a web page on your laptop, tablet or phone: cameras, focuser, filter wheel, rotator, mount,
power box, guiding, plate solving, plans for the night, the Sun and the Moon, and the science tools.

This guide is for the person at the telescope. It covers what AstroCave does, how to set it up, and how to
use it, step by step. For the install itself, see [`INSTALL.md`](../INSTALL.md). For scripts, see
[`docs/API.md`](API.md).

> **A note on wording.** The page uses British spellings on some buttons ("Centre", "Colour"). This guide
> quotes button names exactly as they appear, so you can find them, and uses US spelling everywhere else.

---

## Contents

1. [What AstroCave is](#1-what-astrocave-is)
2. [Installing](#2-installing)
3. [First-time setup](#3-first-time-setup)
4. [A tour of the page](#4-a-tour-of-the-page)
5. [Doing things, step by step](#5-doing-things-step-by-step)
6. [Safety](#6-safety)
7. [Updates, backups and moving data off the Pi](#7-updates-backups-and-moving-data-off-the-pi)
8. [Accounts, remote access and scripts](#8-accounts-remote-access-and-scripts)
9. [Troubleshooting and FAQ](#9-troubleshooting-and-faq)
10. [Glossary](#10-glossary)
11. [Screenshots to add](#11-screenshots-to-add)

---

## 1. What AstroCave is

### What it does

- Runs your imaging gear through a web page on your own network, or through its own Wi-Fi hotspot in the
  field. No internet is needed at the telescope.
- Takes single frames (**Preview**) and runs whole nights unattended (**Autorun** plans), with autofocus,
  plate-solve centering, guiding, dithering, meridian flips and an orderly park at the end.
- Reads your existing ASIAIR plans (`plan.json`, `userData.db3`) and saves frames in ASIAIR-style folders
  and file names, so your processing habits keep working.
- Measures your horizon (trees, buildings) with the mount and camera, and keeps the scope from pointing
  behind it.
- Watches the night for you: alerts on your phone when something goes wrong, and a report when the night
  ends.
- Optional extras: solar imaging with a dedicated solar telescope, Moon pictures, a transient (nova and
  supernova) survey, spectra with a Star Analyser grating, a roll-off roof, and processing on a separate
  computer.

### What it isn't

- It is **not** a ready-made SD-card image yet. You install it from the source package onto a fresh Pi
  (one command; see section 2).
- It is **not** a replacement for watching your equipment. It controls motors that can hit a pier, a roof or
  a cable. Watch the mount the first few times it does anything new.
- It **never** submits anything for you to the AAVSO or any other organization. It prepares the files; you
  check and upload them.
- It is beta software, built and used nightly on a small number of rigs. Other mounts and cameras that have
  INDI drivers should work but are less tested. Please report what works with your gear.

### What you need

| Item | Notes |
|---|---|
| **Raspberry Pi 4 or Pi 5** | 4 GB or more is best. A 2 GB Pi 4 works, but installs slowly (3-4 hours) and has less headroom at night. Pi 400/500 and CM4/CM5 also work. |
| **Or an x86-64 mini PC** | Ubuntu 24.04 or later, or Debian 12 or later. Give the main camera its own USB 3 port and the PC a steady 12 V supply of its own. |
| **microSD card, 32 GB or more** | For the operating system. |
| **A data drive (recommended)** | A USB 3 SSD or stick (Pi 4) or NVMe drive (Pi 5) for your frames. Without one, frames go on the SD card. |
| **64-bit Raspberry Pi OS** | Bookworm or later, from Raspberry Pi Imager. |
| **Internet, for the install only** | The installer downloads packages, the INDI and PHD2 sources, and an 870 MB star database for plate solving. |
| **A good power supply for the Pi** | Pi 4: 5.1 V / 3 A. Pi 5: 5 V / 5 A USB-C PD. Undervoltage causes USB dropouts that look like camera faults. |

### Supported gear

| Gear | Status |
|---|---|
| **ZWO ASI cameras** (main and guide) | Supported. Cooled cameras get cooler control and the window heater. |
| **ZWO EAF** focuser | Supported, with autofocus. |
| **ZWO EFW** filter wheel | Supported, with editable names and automatic filter identification. |
| **ZWO CAA** rotator | Supported, with cable-safe moves and framing by sky angle. |
| **ZWO AM3 / AM5 / AM7** mounts | Supported over USB, or over the mount's own network link. |
| **SVBony SV241 Pro** power box | Supported: per-port power, USB groups, dew heaters, voltage and sensors. |
| **PHD2** | Installed for you and run in the background. You control it from the page. |
| **ASTAP** plate solver | Installed for you, with the D50 star database (fields of about 0.2-6 degrees). |
| **GPS** (gpsd-compatible USB GPS) | Optional. Sets the site and the Pi's clock. |
| Other INDI devices | Should work through INDI, but are less tested. |

### Pi 4 or Pi 5?

Both work, and AstroCave handles the differences itself.

| | Pi 4 | Pi 5 |
|---|---|---|
| Data drive | USB 3 SSD or stick | NVMe HAT or USB SSD |
| Clock | No battery clock: uses the network, GPS, or your phone's clock | Has a real-time clock (fit the battery) |
| Live video | Hardware video encoder available | No hardware encoder: video uses a lighter format |
| Install time | About 1-2 hours (4 GB), 3-4 hours (2 GB) | About 30-45 minutes |

### Storage

Frames are large (a 26-megapixel camera writes about 50 MB per raw frame). A night of imaging can fill a
small card. Use a data drive, and consider copying frames to a NAS or computer automatically (section 7).
AstroCave refuses to start a recording that would leave the drive nearly full, and warns you when the data
disk is filling.

---

## 2. Installing

The full steps are in [`INSTALL.md`](../INSTALL.md). In short:

1. **Write the SD card.** In Raspberry Pi Imager, choose *Raspberry Pi OS (64-bit)*, then open
   *Edit settings*: set a hostname (for example `astrocave`), a username and password, your Wi-Fi and
   country, and turn SSH on.
2. **Copy the package to the Pi** from your computer:
   ```bash
   scp astrocave-VERSION.tar.gz you@<your-rig-name>.local:~
   ssh you@<your-rig-name>.local
   ```
3. **Run the installer** on the Pi:
   ```bash
   tar xzf astrocave-VERSION.tar.gz
   cd astrocave-VERSION
   sudo ./install.sh
   ```
   It checks the Pi, asks a few questions (name on the network, Wi-Fi country, which disk to use for
   captures), then installs four phases: the system, the device drivers (INDI), guiding and solving (PHD2,
   ASTAP), and AstroCave itself.
4. **Wait.** The install keeps going if your SSH connection drops. To watch it again:
   `cd ~/astrocave-VERSION && sudo ./install.sh`. To see which phases are done: `sudo ./install.sh --status`.
5. **Reboot** when it prints **AstroCave installed**: `sudo reboot`.

> **The capture disk you choose is erased.** The installer asks you to type its name twice. Choose `none` to
> keep captures on the SD card. You can pick a data drive later from the page (Settings → Data → Data drive).

**If a phase fails,** the last lines say why (most often the internet dropped). Fix it and run
`sudo ./install.sh` again; finished phases are skipped. The full log is in
`/var/log/astrocave-install.log`.

**Try it without changing anything:** `sudo ./install.sh --dry-run`.

### Reaching the page

On a computer or phone on the same network, open:

- `http://<your-rig-name>.local:8080/` (plain), or
- `https://<your-rig-name>.local/` (secure, once you trust the certificate; see below).

If `.local` names don't work on your device (some Windows and Android setups), use the address the
installer printed, for example `http://<rig-ip>:8080/`.

### The secure connection (https)

Each AstroCave makes its own certificate when it is installed. Nothing goes to the internet, and its private
key never leaves the Pi. To stop the browser's warning and encrypt your password:

1. Open **Settings → Accounts → 🔒 Secure connection** and press **Download**.
2. Check that the fingerprint shown matches the downloaded file.
3. Trust it once on each device. The page has the steps for Mac, Windows, iPhone/iPad, Android and
   Linux/Firefox.
4. From then on, use `https://<your-rig-name>.local/`. A device that trusts the certificate is moved from
   http to https by itself.

Until you trust it, the browser warns once and you can still continue.

### Away from home Wi-Fi: the hotspot

When AstroCave can't find a known Wi-Fi network (for example at a dark site), it starts its own hotspot,
named `ACave-XXXX`. Join it from your phone or laptop and open the page as usual. The hotspot password was
printed once in the install log, which only administrators can read:
`sudo less /var/log/astrocave-install.log`. Setup step 6 (Network) also says where to find it.

It checks every couple of minutes for your known networks and rejoins them when they come back in range.
If your Pi has a second Wi-Fi adapter, one can run the hotspot while the other joins your home network.

### The clock in the field

The Pi 4 has no battery clock. Without internet or GPS, its time can be wrong, and wrong time means wrong
pointing. When the clock is off, a **Clock** chip appears at the top of the page: one click sets it from the
device you are using.

### Using a phone

The page works on a phone, upright or sideways:

- Upright: the page scrolls as one; panel buttons sit in a strip along the top; a panel opens full width.
- Sideways: a thin top bar, panel icons down the left, the picture in the middle, controls on the right.
  **⛶** hides the browser's address bar.
- **STOP mount** is always in the bottom corner.
- Icons replace words to save space. Press and hold (or hover) a button for its name.

---

## 3. First-time setup

The first time you open the page, **AstroCave setup** opens. Every step can be changed later from
**Settings → General → Setup**.

### Step 1: Gear

The page lists the drivers AstroCave runs and which device each role uses: main camera, guide camera, mount,
focuser, filter wheel, rotator, and the power box. It shows what is plugged in now ("Detected now").

- Plug everything in and power it before you start, so the list is complete.
- With two ZWO cameras, the cooled (or larger) one becomes the main camera and the other the guide camera.
  A single camera is never used for guiding.
- Devices are found by their USB identity on **any** USB socket. You don't need to plug them into the same
  socket every time.
- Press **Apply gear**.

### Step 2: Cameras and telescopes

Enter the **main telescope's focal length and aperture**, and the **guide scope's**. The main focal length
tells the plate solver how big a field to expect and goes into every frame's FITS header. The guide focal
length is how PHD2 turns guide-camera pixels into arcseconds.

If you use a reducer or flattener, the real focal length differs from the label. Leave **Keep it updated
from plate solves** on (Settings → Equipment → Telescope): AstroCave measures it from your first solves.

### Step 3: Location

Press **Use the GPS position** if you have a GPS, or type your latitude, longitude and elevation. The
location is used for pointing, the sky map, twilight times and the forecast. It is never shown in pictures
or sent to online services except rounded (see section 8).

### Step 4: Sun safety

This step tells you how far from the Sun AstroCave refuses to point (20 degrees by default), and whether
**solar mode** is set up. Solar mode is **off** by default. Leave it off unless this rig's cameras only ever
see the Sun through a proper solar filter (for example a dedicated H-alpha telescope). See
[section 6](#61-solar-safety) before turning it on.

### Step 5: Password (optional)

Only devices on your own network or the AstroCave hotspot can reach the page. A password adds a sign-in
on top. For several people, or for scripts, use **accounts** instead (section 8).

### Step 6: Network

Shows the hotspot's name, where its passphrase is kept, and how to join a second Wi-Fi adapter to your home
network as a backup.

### Step 7: What this rig is for

Turn on only what you use. The rest is hidden (its settings are kept), and you can change this any time in
**Settings → General → 🧩 Features**.

| Feature | Covers |
|---|---|
| Deep sky imaging | Autorun, night plans, live stacking, mosaics |
| Solar | The Sun panel, Sun watch and Sun logs (a solar-filtered telescope only) |
| Lunar | The Moon panel and Moon pictures |
| Spectroscopy | Star Analyser spectra |
| Transients & science | Transient searches, AAVSO follow-ups, TESS, science nights |
| Roof control | A roll-off roof with its own controller |
| Observatory cameras | Cameras looking at the scopes and the sky |
| Processing companion | PixInsight processing on another computer |
| Assistant | The ✦ AI assistant |
| Alerts | Phone alerts (ntfy, Telegram) |
| Music & narration | Background music and the "Keep Looking Up" narration |

Press **✓ Finish setup**.

### After setup: the rest of the checklist

Work through these once. Each is described in more detail later.

| Task | Where | Why |
|---|---|---|
| Name the filters | **Filters** panel → Filter names | Plans, darks and flats are matched by filter name. Name a blank slot `Dark` (see below). |
| Identify the filters (optional) | **Filters** → What is in each slot? → **🔍 Identify filters** | Measures each slot on a star field if you're not sure what's where. |
| Set gain and offset | **Camera** → Gain & offset → **Recommended**, then **Apply** | Good defaults for your sensor; avoids clipped blacks. |
| Set up the power box ports | **Power** panel | Which port feeds what; which heater is on which output. |
| Connect guiding | **Guide** mode | PHD2 needs a calibration once; AstroCave helps you place it well. |
| Check plate solving | **Mount** → Plate solve → **Plate solve now** | Confirms the solver and focal length. |
| Measure your horizon | **Sky** → Skyline Scan & horizon | Keeps the scope from pointing into trees or a roof. |
| Choose a weather source | **Settings → Site & observatory → 🌦 Weather** | Forecast, cloud holds, plan-by-weather. |
| Set a park position | **Mount** → **Set park here** | Where the mount goes at the end of the night. Essential under a roof. |
| Phone alerts | **Settings → General → 📱 Phone alerts** | So you hear about problems at 3 a.m. |
| Choose a data drive | **Settings → Data → 💾 Data drive** | Frames on a fast drive, not the card. |
| Remote storage (optional) | **Settings → Data → 🗄 Remote storage** | Copies every frame to your NAS or computer. |
| Units | **Settings → General → 🌡 Units** | °F or °C on the page (files always use °C). |
| Accounts (optional) | **Settings → Accounts → 👤 Users & API tokens** | Sign-ins, roles, tokens for scripts. |

#### The Dark slot

If your filter wheel has a blank or opaque slot, name it `Dark` (or `Blank`, `Cap`, `Opaque` or `Shutter`).
AstroCave then takes darks and bias through it automatically and turns the wheel back afterwards, so you
never need to cap the scope for darks. AstroCave never points at the Sun or the Moon with the Dark slot in.

#### Filter names

**Filters → Filter names** shows a table (Slot, Name, Default). Use names that say what the filter is:
`L`, `R`, `G`, `B`, `Ha`, `OIII`, `SII`, `UV-IR`, `L-Pro`, `Raw` (an empty slot), `Dark`. The plate solver
uses a broadband filter (Raw, L or Clear) for its short frames by itself, then puts your imaging filter back.

#### Power box (SV241 Pro)

The **Power** panel shows the box's input voltage, temperature and humidity probes, each DC port, the USB
groups, the dew outputs and the adjustable-voltage output (**Set V**).

- AstroCave connects the power box first at startup, then switches on the ports and USB groups your devices
  need, waits for them to appear, and connects the rest.
- **Dew heaters** can run **Auto** (heat from the dew point and the lens or ambient probe), **Fixed %** or
  **Off**. A port used as a heater can't also be switched by hand.
- If the box drops off USB, AstroCave reconnects it and switches its outputs back on. A health banner says
  so.
- An input voltage outside the safe range (for example a missing 12 V supply) shows as an alarm.

#### Camera window heater

Cooled ZWO cameras have a heater on the sensor window. In **Auto** it runs while the cooler is on, while the
camera warms up afterwards, and whenever the air is close to its dew point. **On** and **Off** hold it.

---

## 4. A tour of the page

The layout: modes across the top, the picture in the middle, shooting controls on the
right, tool panels on the left.

### The top bar

| Item | What it does |
|---|---|
| **Preview / Autorun / Guide / Sky** | The four modes (below). |
| **STOP mount** | Always visible. Stops every mount motion at once, including Go To, centering, flips and scans. Never refused. |
| **🖼 Frame** | Opens the framing view for the selected target. |
| **Clock** | Appears only when the Pi's clock is off. One click sets it from your device. |
| **Update** | Appears when a new release is out. |
| **✦ AI** | Opens the assistant (if turned on). |
| **☀ Sun** | Shows while a Sun watch runs. |
| **▶ Plan** | Shows the plan's start, projected end and time left. |
| **⌂ Roof** | The roof's state (if you have a roof controller). |
| **Rig …** | Says "Rig ready", or what needs you ("2 problems · 1 to check"). Opens the rig status panel. |
| **Sky …** | Cloud now and tonight's clear hours ("11 of 12 h clear tonight"). Opens the sky status panel. |
| **☾** | Night mode: the whole page in red only, to keep your eyes dark-adapted. Display only; files are unchanged. |
| **◎** | Bullseye: crosshairs and rings over the picture, for framing by eye. Never drawn into the images. |
| **♪** | Music (if turned on). |
| **⛶** | Full screen (phones held sideways). |

Above the chips, one line shows what the rig is doing (the object being imaged, the plan's wait, parked or
idle), the camera temperature and the outside temperature.

**The Rig panel** groups status into **Checks** (pre-flight items that need attention), **Rig** (camera,
mount, guiding, focuser, filter wheel, power, roof) and **System** (this page's link, INDI, GPS, remote copy,
version). Every row opens its panel. Color appears only where something needs you.

**The Sky panel** shows Now (cloud by layer, seeing, transparency, wind, temperature, dew point, rain),
Tonight (dark hours, clear hours, best seeing, gusts), the Moon and Sun, and Overhead (crossings, satellites,
aircraft).

**The health banner.** A red banner at the top reports failures that would otherwise be silent: the power box
link lost, input voltage out of range, a device that dropped off, a hung driver, a stuck PHD2, a USB stick
that disappeared. Each says what AstroCave did about it and what you should check. The history is under
**Devices → Events**. You can mute a warning on one rig if you know it doesn't apply.

**The ticker.** A thin bar along the bottom scrolls what is coming soonest: a satellite or aircraft about to
cross the field, the meridian flip, the plan's end, moonrise and moonset, dusk and dawn. Hover to pause; ✕
hides it; **▲ Coming up** brings it back.

### The four modes

#### Preview

For single frames and checking things. The right-hand controls: **Exposure** (1 ms to 30 min, or custom),
**Gain**, **Offset**, **Bin**, **Filter**, **Frame type** (Light, Dark, Flat, Bias), **Target**, **Save**
(keep the frame in `Preview/`).

- **Shoot** takes one frame.
- **Loop (live)** takes full frames one after another and reports star count and HFR (star size) on each.
  Good for focusing by hand.
- **▶ Video** plays the camera's own video stream in the page, many frames a second, without saving
  anything. Exposure, gain and field can be changed while it plays.
- **New frame after Go To, centring and autofocus** shows you where you landed.

Preview keeps its own exposure, gain, offset and binning, separate from Autorun.

#### Autorun

Plans for a whole night (see [5.5](#55-building-and-running-an-autorun-plan)). Shows the plan, its timeline,
**Past runs**, and **Sub quality** (how well each saved light frame was guided; also in each frame's FITS
header as `GUIDEQ`, `GUIDERMS` and others). Check frames marked ⚠ or ✗ before stacking.

#### Guide

The guide camera, live, through PHD2. Exposure, **Loop**, **Guide**, **Stop**, the guide graph (RA and Dec
error, in arcseconds or pixels), RMS, calibration helpers, guiding analysis and tuning, polar alignment, and
the guide-camera recorder. See [5.6](#56-guiding-with-phd2).

AstroCave starts PHD2 looping while you watch the Guide view and stops the looping when you leave. It never
stops guiding on its own when you leave the view.

#### Sky

The sky atlas and planning tools: a live map of your sky, object search, Tonight's best, the night planner,
the forecast, satellites and aircraft, and the horizon tools.

- **The map** shows your horizon line, the altitude limit, the meridian, constellations, stars, deep-sky
  objects, the Moon and planets, satellites and aircraft, and where the scope points. Drag to pan; wheel,
  pinch or +/− to zoom. Click an object for its details (coordinates, rise/transit/set, airmass, Moon
  distance and more).
- **Search** over 12,000 deep-sky objects and about 500 named stars, by catalog number or common name
  ("M31", "NGC 7000", "horsehead", "Vega").
- **Tonight's best** ranks Messier objects, planets and comets brighter than magnitude 10 by how long they
  are high enough (and above your horizon) while it is dark.
- **Sky at** sets the map to another date and time, to plan days or weeks ahead.
- Each object has **Go to**, **Use as target** and **Add to plan**.
- **Layers** turns on the photographic sky, a real survey picture when zoomed in, a panorama of your site,
  grids, labels and more. **⤓ Whole sky for offline use** keeps the sky pictures on the Pi for the field.
- **Open sky: N % above your horizon line** tells you how much of the sky you can actually use.

### The side menu

Panels are grouped in the left column. Each group has its own color.

**🔭 Rig**

| Panel | What's in it |
|---|---|
| 📷 **Camera** | Main camera, cooler (**Cool to target**, **Cooler off**), gain and offset, **Best settings**, window heater, the rotator, live stacking settings, calibration (darks, flats, bias), and which camera is which. |
| 🔭 **Mount** | Move buttons (N, E, W, S) with rate and duration, **STOP**, Tracking, **Park**, **Unpark**, **Home**, **Set park here**, Go to (coordinates or name), plate solve and centering settings, GPS, meridian flip settings, connection (USB or network). |
| 🎯 **Focuser** | Step buttons (±10, ±100, ±1000), go to position, stop, **Run autofocus**, focus graph, autofocus settings and automatic runs, history. |
| 🎨 **Filters** | Pick a slot (the wheel moves at once), filter names, **What is in each slot?** |
| 🔌 **Power** | The SV241 power box: ports, USB groups, dew heaters, voltages. |
| 🧩 **Devices** | Every device and its connection, events and alarms history. |

**☀️ Sky**

| Panel | What's in it |
|---|---|
| ☀️ **Sun** | Solar work (only with solar mode set up). See [5.9](#59-the-sun). |
| 🌙 **Moon** | Go to the Moon, Moon tracking, centering, **☾ Moon picture**, video and recordings, Moon logs. |
| 🌦 **Forecast** | The forecast map and the hour-by-hour panel. |
| 🏠 **Roof** | Roof controls and status (only with a roof controller). |

**🔬 Results**

| Panel | What's in it |
|---|---|
| 🖼️ **Gallery** | Every picture and video AstroCave keeps. |
| 📰 **Reports** | Night reports, Sun logs, Moon logs, transient searches, spectra and other reports, newest first. |
| 🔬 **Science** | Spectra, transients, discoveries, path follow-ups, TESS search, science nights, AAVSO solar report. |
| 🖥️ **Processing** | PixInsight jobs and processing computers (optional companion). |

**📋 Audit** — the daily audit record for replaying a night ([5.15](#515-reports-and-the-daily-audit-record)).

**⚙️ Settings** — in five groups:

| Group | Contains |
|---|---|
| General | Setup, Features, Updates, Phone alerts, Rig name, Units |
| Site & observatory | Weather, waiting for clouds, Sky darkness, Horizon sites, Roof controller |
| Equipment | Telescope, Which camera is which |
| Accounts | Users & API tokens, Secure connection, AI, Space-Track login |
| Data | Data drive, Remote storage, NAS pause, Science copy (compression), Move settings to another rig |

### Floating boxes

**Camera**, **Guiding** and **Autofocus** status boxes float over the picture. Drag one by its ⠿ grip
anywhere in the window; double-click puts it back. ▾ folds it.

### Picture tools

Under the picture: **🎯 Autofocus**, **📈 Focus graph**, **🧭 Plate solve**, **📚 Live stack**,
**📊 Histogram**. The histogram works for the main camera, the guide camera and live video.

### Help on the page

Many panels have an **ⓘ How it works** line. Open it for a plain explanation of that control. Hovering over
most fields also shows a short hint.

### The Assistant (✦ AI)

An optional chat that reads the rig, explains what it's doing, guides you step by step, and carries out a
short list of safe actions when you approve them. See [5.17](#517-the-assistant).

---

## 5. Doing things, step by step

### 5.1 Polar alignment

AstroCave offers two methods, both under **Guide → Polar alignment**.

**Measure with the camera, then adjust (plate-solve method)**

1. Make sure the mount is level and roughly pointed at the pole, tracking is possible, and the sky near the
   meridian is clear.
2. Under **Start from**, choose *a good spot near the meridian* (recommended) or *where it points now*.
3. Choose an **RA step** (15-30 degrees; larger is more accurate if you have room).
4. Press **🧭 Start polar alignment**. The mount slews near the meridian, then turns only its RA axis twice
   and back. The camera solves at each stop.
5. The error appears live. Turn the mount's **altitude** and **azimuth** knobs until it is small.
6. Press **Finish**.

Tracking stays on throughout. Measuring alone never changes your alignment; you change it with the knobs.

**From guiding (no slews)**

While PHD2 guides, AstroCave measures how the guide star drifts in declination. A target near the meridian
measures the azimuth error; one in the east or west (3-6 hours from the meridian) measures the altitude
error. Press **↻ Update** to refresh. If you moved or re-aligned the mount, press **I moved or re-aligned the
mount** so old measurements are dropped.

### 5.2 Focusing

#### By hand

1. Go to a bright star.
2. In **Preview**, press **Loop (live)** (or **▶ Video**). Each frame shows the star count and HFR (half-flux
   radius: smaller is sharper).
3. Step the focuser with the ±10/100/1000 buttons until HFR is smallest.

#### Autofocus

1. Point at a star field (not the Moon), with tracking on.
2. **Focuser → Run autofocus.**
3. AstroCave steps the focuser through a V-curve around the current position, measures star size at each
   step, fits the curve, moves to the best point and takes a check frame. **📈 Focus graph** shows the
   curve live.
4. If it fails or you press Stop, the focuser goes back to where it started.

Settings (**⚙ Autofocus settings**): exposure, binning, gain, step size, points per side, backlash (always
approached from below), minimum stars, frames per point, and an optional fine pass at half the step.

Good starting values: an exposure that shows 20+ stars, binning 2, and a step size that changes HFR clearly
between steps.

#### Automatic refocus

Under **Run autofocus automatically**:

- **before each Autorun of lights** (once per target, unless focused within N minutes),
- **when the filter changes**,
- **every N hours** or **every N frames**,
- **Temp change**: after the focuser temperature changes by a set amount.

**Per filter**: focus offsets between filters, applied when the filter changes, so you don't need a full
autofocus for each filter.

> **Refocus on temperature, not by habit.** Focus drifts as the tube cools. A refocus every 1-2 °C
> (2-4 °F) suits fast optics; 2-3 °C (4-5 °F) suits slower ones. A plan doesn't refocus right after a
> good focus.

> **Moon focus is not star focus.** A focus made on the Moon or the Sun can be far from star focus through
> a filter. Always run a star autofocus before a night plan.

The focuser's position is watched. If it reconnects far from its last count (for example after a USB power
cycle), you get an alarm and autofocus runs before the next frames.

### 5.3 Framing and centering

#### Go To

- From the **Sky** map: click an object, then **Go to**.
- From **Mount → Go to**: type RA/Dec (J2000 or JNow) or a name.

Go To is refused below your horizon line or altitude limit, and within the Sun limit (20 degrees by default).
While a plan runs, a Go To from the map asks first, so a stray click doesn't spoil the night.

#### Centering with plate solving

With **Centre with plate solving** on, after the slew AstroCave takes a short frame (default 3 s, bin 2),
solves it with ASTAP, and if the target is more than the tolerance (1 arcminute by default) off, syncs the
mount and slews again (up to 3 tries). **Plate solve now** solves where the scope points without moving it.

Centring settings: exposure, binning, tolerance, tries, and the solve filter. Solves use a broadband filter
(auto: Raw, L or Clear), because narrowband filters show too few stars in a short frame.

#### The framing view

**🖼 Frame** (top bar) or **🖼 Framing view** (Sky) opens a survey picture of the target with your camera's
field on it.

1. Drag the sky to place the frame; arrow keys make fine moves.
2. Drag the round dial to turn the frame. The arrow marks the top of the picture.
3. Then: **🎯 Frame it** (go there, centre and turn the rotator), **Go To and centre here**,
   **✓ Use this framing for the plan target**, **＋ Add to plan with this framing**, or
   **↻ Turn rotator to this angle**.

#### The rotator (ZWO CAA)

**Camera → Rotator**: **Turn to** an angle, or **Frame at** a sky angle measured by plate solving. Set the
**Cable cut** (an angle the rotator never turns through) and allowed range, so cables don't wrap. The
rotator never turns while the camera is exposing. After a meridian flip it can turn 180 degrees back to keep
the same framing.

Press **Calibrate sky angle** once so "Frame at (sky °)" matches the camera.

### 5.4 A first imaging session (Preview)

1. Cool the camera: **Camera → Cool to target** (for example -4 °F / -20 °C, or whatever your camera reaches
   comfortably). Give it 10-15 minutes.
2. **Unpark** the mount (Mount panel) and turn **Tracking** on.
3. Go to a bright star, focus (5.2), then go to your target and centre it (5.3).
4. In **Preview**, set exposure (start with 30-60 s), gain and offset (your defaults), bin 1, filter.
5. Press **Shoot**. Check the picture and the **📊 Histogram**: the sky background should sit clear of the left
   edge.
6. To keep frames, tick **Save**; they go to `Preview/<target>/`.
7. For a real series, use Autorun (next section).

> **How long should each frame be?** **Camera → Best settings → Check last light frame** measures your sky.
> Once the sky's noise is well above the camera's read noise, longer frames gain nothing and only risk wind,
> planes and guiding errors. AstroCave checks the first light of every Autorun by itself and tells you the
> sky-limited exposure.

#### Gain and offset

**Camera → Gain & offset**: **Recommended** fills in your sensor's low-noise gain (where known) and a
measured offset with a safety margin; **Apply** sets them as the camera's defaults.

- **Measure noise & offset** (Best settings) takes two 1 ms frames and measures read noise and black
  clipping. Do it with the scope covered or at night. It suggests an offset that keeps the darkest pixels
  clear of zero.
- AstroCave warns you before a change that would leave a gain just below the sensor's low-noise switch, an
  offset under the measured minimum, or darks and bias taken at other settings.
- Plan rows can still set their own gain and offset.
- The guide camera's gain is set by PHD2 from its profile; set it there too.

### 5.5 Building and running an Autorun plan

A plan is a list of targets. Each target has rows (filter, exposure, frame count, gain, offset, binning) and
options. The plan runs them in order: Go To, centre, focus, guide, take the frames, dither, flip when needed,
move on, and do the end action.

#### Adding targets

- **+ Target here** adds where the scope points now.
- **Sky → pick an object → Add to plan.**
- **Framing view → ＋ Add to plan with this framing.**
- **Import ASIAIR plan…** reads an ASIAIR `plan.json` or `userData.db3`.
- **🌙 Build tonight's plan** (Sky → Night planner) builds a whole night for you (below).

Each target row shows its times: taken rows when they were taken, the current one until when, the rest
projected. A ⚠ means it would be below its altitude limit, behind the trees, or not fit before the end.

Each object can be marked **Image**, **Transient** or **Both**: Image sends its frames to processing,
Transient queues a transient search after its block, Both does both.

#### Plan options

| Option | What it does |
|---|---|
| **Guide** | Starts PHD2 at each target and waits for it to settle before frames. |
| **Dither every** N frames by **Dither px** | Moves the pointing a few pixels between frames, so hot pixels and noise patterns average out. Every 1-3 frames is typical. |
| **Start at** | When the plan begins. Leave it, or set a time. A plan waiting for dark starts by itself and unparks the mount when the wait is over. |
| **Stop at** | The end time. When it arrives between frames, the plan finishes and does its end action. |
| **At the end** | Leave the mount tracking, stop tracking, or **park**. Choose park under a roof. |
| **Camera cooler off at the end** | Off by default for most uses; see [6.4](#64-cooler-care). |
| **Sky reading (SQM) between targets** | Measures sky darkness every N minutes or at each target change (needs the Sky darkness setup). |
| **Spectra: a reference star** | For spectrum targets (5.13). |

The end action runs only when the plan **finishes**, not when you stop it or it fails.

Times are shown in your browser's local time.

#### Starting a plan

1. **Save plan.**
2. Run the **Pre-flight check** (Rig chip → Checks, or it opens itself at dusk when something needs
   attention). It only reads; nothing moves. Fix anything red (**Fix it** buttons handle the simple ones).
3. If you have a roof, open it first.
4. Press **Start**. A plan started with the mount parked unparks it itself (no motion) just before the first
   Go To.

#### While it runs

- The **▶ Plan** chip shows start, projected end and time left. The Autorun pill names the current step
  (slewing, centering, focusing, guiding, dithering, flipping and its sub-steps).
- **Edit while it runs.** Drag an object by its ⠿ grip (or ↑ ↓) to reorder, untick to skip, ✕ to remove.
  You see the night as it would be first, then **Apply** or **Cancel**. The frame in progress always
  finishes. The target being taken can be skipped but not deleted.
- **End later or sooner**: in the Plan box, **End** → **Later** / **Sooner** (minutes or hours) or
  **Until dawn**. Before the start: **Start** → **Earlier** / **Later** or **At dusk**. You see the effect
  first; nothing changes until Apply. The running plan takes the new times at once, with no restart and no
  refocus.
- **Stop** lets a nearly finished frame save.

#### What a plan handles by itself

- **Targets below the horizon:** a target still behind the trees but rising is imaged later, not dropped;
  one that sinks behind them is moved past.
- **Clouds:** with **Waiting for clouds** set (Settings → Site & observatory → Weather), frames hold while
  the forecast cloud is above your limit, or when a frame shows far fewer stars than usual. **Hold at most**
  sets how long.
- **Satellites and aircraft:** with **Autorun: hold a frame while something will cross the field** (Sky →
  Satellites & aircraft), a frame waits for a predicted crossing to pass. The **crossing guard** (🛰 Crossings
  window) ends and retakes a frame when the guide camera sees something cross it (at most two retakes; then
  the frame is kept and stacking removes the trail).
- **A lost camera or guiding connection:** the plan recovers and goes back to the same position. If the main
  camera fails twice in a row, the plan stops and tells you to check the camera's power.
- **Bright Moon:** a target with a bright Moon too close is passed over.

#### Plan by the weather

While a plan runs, AstroCave checks the forecast every hour.

- **Cloud before the end:** it proposes ending at the cloud time and parking.
- **Clear past the end:** it proposes running longer, 30 minutes at a time, checking the sky before each
  step.

Each proposal shows its evidence (source, times, how many forecast models agree; at least 70 % must agree)
and changes nothing until you press **Apply** (or Decline). Automatic changes are off unless you turn them
on.

#### The night planner and daily routine

**Sky → Night planner → 🌙 Build tonight's plan** works out a whole night: the dark window (nautical or
astronomical), the weather, your mosaics and survey targets, and what fits. You see it before you load it.

**Daily routine** (Sky → Night planner → Daily routine): each afternoon AstroCave works the night out
(weather, tonight's plan, missing darks), shows it as a banner and sends it to your phone. You answer
**Load the plan** or **Not tonight**. On a night you said yes to, it turns the cooler on and runs the
pre-flight check before dark, and your phone gets "Get ready: open the roof, then Start". It never moves the
mount or the roof, and starting still needs you.

#### Meridian flips

Most German equatorial mounts must "flip" to the other side of the pier after a target crosses the meridian.

- **Flip automatically during Autorun** (on by default): guiding stops, AstroCave waits for the target to
  cross, slews to the other side, re-centres, restarts guiding (recalibrating if needed) and carries on.
- **Also flip when only tracking** (watching, not imaging).
- **Flip at** (minutes past the meridian), **Stop imaging before** (how close to the mount's limit a frame may
  still run), **Tracks past** (how long your mount keeps tracking past the meridian; ZWO mounts report it).
- A frame still exposing when the mount is about to stop tracking is stopped and taken again after the flip,
  so frames never trail.
- Near a flip, the top bar offers **⇆ Flip now** and **✋ Don't flip this target**.

#### Ending the night and parking

With **At the end: park**, the plan finishes, stops guiding, and parks. You get a report (5.15) and, if set
up, a phone message. If the mount isn't parked 15 minutes after a plan that should have parked, you get an
alarm.

### 5.6 Guiding with PHD2

PHD2 runs in the background on the Pi; you never need its own window. AstroCave keeps PHD2's guide camera,
mount, pixel size and guide focal length in line with your rig (never while guiding).

**First time:**

1. **Guide** mode. Set the exposure (1-2 s is typical) and press **Loop**. You should see stars.
2. Make sure **Tracking** is on. (The page reminds you if it isn't.)
3. Calibrate. PHD2 calibrates best near the celestial equator (Dec 0), about half an hour from the meridian.
   If the scope points near the pole, the page offers **🧭 Calibrate PHD2 at Dec 0° by the meridian, then
   return**. Or use **🧭 Calibrate guiding** where you are.
4. Press **Guide**. The **📈 Guide graph** shows RA and Dec error and the RMS (the typical error).

**During a plan,** guiding starts at each target (with the Guide plan option), stops before every slew, and
restarts on the new side of the meridian with the right calibration.

**Tuning:**

- **🩺 Analyse** looks at the guiding since the last calibration (RA/Dec RMS, oscillation, backlash, periodic
  error) and recommends settings. You choose to apply them or not.
- **🎛 Auto-tune** tries changes on the sky and keeps what measurably helps. With **keep tuning all night**
  it then holds the best settings and tunes again if guiding gets worse.
- **🤖 Ask AI** (optional) explains the results in plain language through an AI service you sign into
  yourself (Settings → Accounts → AI). Only guiding numbers and PHD2 settings are sent: no location, names or
  files.

**Guide camera magnifier:** a zoomed view of the guide star. Drag it anywhere; ✕ hides it; 🔍 brings it back.

**Guide-camera recording:** a compact time-lapse video of the guide camera whenever PHD2 is taking exposures.
Anything that streaks through between two frames (a meteor, a satellite, a plane) is kept as a picture and
listed under **Seen moving through the field**, with a label (satellite from the catalog, aircraft from
ADS-B, meteor from a shower's radiant, or unknown). **🎞 Save the last N min** saves a clip.

### 5.7 Mosaics

A mosaic covers an object larger than your field with several panels, gathered over as many nights as it
takes.

1. Open the **Framing view** on the object. Open **🧩 Mosaic**.
2. Set the grid (columns × rows), or **Fit to object**. Set the overlap (20-25 % blends cleanly).
3. Set a **goal** in hours, the exposure, filter and gain. One filter, gain and exposure for the whole mosaic.
4. Press **💾 Save the mosaic plan**. Saving moves nothing.
5. On a clear night: **🌙 Plan tonight: all mosaics** (or Plan tonight on one), then **Start** in Autorun.

Panels are named R1C1, R1C2 … (row, column). Each mosaic's frames go to their own folder:
`Autorun/Light/Mosaic <name>/`. Each night's frames are credited to their panels, with hours and clear
nights left. Panels keep the mosaic's camera angle; with a rotator, a panel whose camera has turned is
turned back before frames are taken. A reminder to take flats appears for each mosaic.

Several mosaics can share a night: set their priority with ↑ ↓.

### 5.8 Calibration frames

#### Darks and bias

Darks and bias can be taken with the mount **parked** (under a closed roof, by day). The cooler stays on.

- **With a Dark slot:** darks and bias go through it automatically. No cap needed.
- **Without one:** cap the scope.

**Camera → Calibration → What the last 30 days' lights are missing** lists every setup your recent lights
used (camera, exposure, gain, offset, binning, filter, temperature) with its dark, flat and bias. One button
loads a **missing darks-and-bias plan**. It has no Go To, so the mount stays parked. After a night that
needed new darks, AstroCave offers them (banner and phone).

For a few frames by hand: **Take calibration frames** → Kind (Darks, Flats, Bias), Exposure, How many,
**📸 Take**.

#### Flats

**Camera → Flats**:

1. Choose the light: a **flat panel** (USB, driven by AstroCave), **twilight sky** (exposure follows the sky),
   or **my own light**.
2. Choose filters, flats per filter, and the target level (46 % of full by default).
3. Optional: **Dark flats at the same exposure** and **Make the masters afterwards**.
4. **▶ Take flats.** The cooler goes to the lights' set point, the focuser to the last star autofocus, then
   for each filter the brightness and exposure are found with test frames, the flats are taken, and (if
   chosen) dark flats through the Dark slot.
5. When the page says **PANEL CAN COME OFF NOW**, remove the panel.

The mount never moves while flats run, and is not sent Home or Parked afterwards: do that yourself once the
panel is off. **Save flat position** stores a convenient pointing for your panel; **Go to the flat position**
returns to it.

> Flats must be taken with the same focus and camera angle as your lights. Take them before you change
> anything in the imaging train.

### 5.9 The Sun

> ## ⚠ SOLAR SAFETY
>
> **Pointing a telescope at the Sun without a proper solar filter can blind you instantly and permanently,
> and can destroy your camera, guide camera and optics.**
>
> - Use only a **dedicated solar telescope** (for example an H-alpha scope) or a **full-aperture solar
>   filter** made for the purpose, fitted securely to the **front** of the telescope.
> - **Cap or remove the finder and guide scope.** An uncapped guide scope focuses sunlight onto the guide
>   camera and can start a fire.
> - **Never** use eyepiece "Sun filters" that screw into an eyepiece.
> - Check the filter for pinholes and damage before every session.
> - AstroCave's safety checks help, but they do not replace yours. **You** are responsible for what the
>   telescope sees.

#### How AstroCave protects you

- **Go To refuses anything within 20 degrees of the Sun** (the Sun limit), including park, unless solar mode
  is on.
- **Solar mode is off by default.** It is turned on only in the configuration
  (`[solar]` in `/etc/acave/api.toml`), only for a rig whose cameras **only ever** see the Sun through a solar
  filter. You list the solar camera(s) there, and optionally which mounts solar mode may run on.
- **Any other camera blocks solar mode.** If a camera that is neither a listed solar camera nor the guide
  camera is connected, the Sun stays out of reach, and a running solar session ends at once. The page says
  which camera to disconnect.
- **Every start asks you.** Starting solar mode or a Sun watch asks you to confirm that every telescope is
  solar-filtered or capped (and, with a roof, that it is open). Your confirmation lasts a few hours, not
  forever.
- **The assistant can never confirm for you.** Only you can tick that box.
- **Fast manual moves** that could pass within the Sun limit are refused unless solar mode is on.

#### Pre-flight before the Sun

**Pre-flight → ☀ Before the Sun** checks: no plan running, the filter wheel on its open slot (Raw), the Sun
above 12 degrees, the solar setup, the focuser near the last Sun focus, the recordings cap, the roof, and
the data drive. **Fix it** turns the filter wheel to Raw. Nothing moves the mount.

#### The Sun panel

| Control | What it does |
|---|---|
| **⌖ Centre the Sun / Moon** | Finds the disk and moves the mount until it is in the middle. First makes two small test moves to learn which way the picture moves. Works through passing cloud. |
| **Auto-centre after Go To** | Centers the disk after every Go To to the Sun. |
| **Keep it centred during live video** | Checks the disk every 2 s and nudges it back when it drifts. |
| **◎ Focus the Sun** | The Sun has no stars, so focus is judged by the sharpness of its edge and detail in live video. Steps through focus, rides out the seeing, and lands on the best point. Works best with a sunspot or prominence in view. |
| **▶ Live video** | Many frames a second, not saved. **🔥 Prominences** lifts the faint limb on screen only. **🔍 Sunspot** zooms in. **N E S W** shows the directions over the picture. |
| **● Record Sun** | Records a square around the disk (SER video). Refused if it would leave the drive nearly full. |
| **● Spot box** | Records a small box (256/384/512 px) at the camera's full speed, for detail. |
| **Tracking rate** | Stars or Sun. |
| **📰 Sun logs** | Each Sun day's log. |

Sun pictures are written **solar north up**; north is measured on the Sun at the start of every session.

#### The Sun watch

The Sun watch waits on the Sun and takes every clear spell by itself.

1. Fit the solar filter, cap the guide scope, open the roof.
2. Set the options: **until** (end time), hold (how long the disk must stay bright and whole), disk frames,
   spot box frames, optional prominences, the interval, the minimum Sun altitude, refocus rules, and
   **park at the end**.
3. Press **☀ Start the Sun watch** and confirm the safety words.
4. The mount goes to the Sun. Live video watches it. When the disk stays bright and whole for a while, it
   centers, records the disk and a spot box, then watches again.
5. It stops at your end time, when the Sun goes low or behind your horizon line for the rest of the day, or
   on a problem, and then parks (Home first). You're told why it ended.

**Stop** leaves the mount on the Sun. If the watch is waiting because the Sun is near your learned horizon
line but you can see it clearly, **go now** sends it past the line (never past the mount's altitude limit).
If that happens often, lower the line there (Sky → Adjust the horizon line).

No software install is allowed while a Sun watch runs.

#### Sun recordings and reports

- Recordings go to the Sun folder on the data drive, by date, and show in the **Gallery**.
- Each Sun day gets a **Sun log** (Reports): the recordings, a disk picture and prominence picture, the Go To
  and centering runs, gaps and their causes.
- **AAVSO solar report** (Science): AAVSO's sunspot number is counted **by eye at the eyepiece**. AstroCave
  can show the groups it sees on a recording as a guide and suggest a zone for each, but you type the counts
  from what you saw, tick "counted at the eyepiece", and download a CSV in AAVSO's format to upload yourself.
  AstroCave never submits.

#### After a Sun day

Before the night: **remove the solar filter** (a night frame that is completely blank usually means it's
still on), switch back to the star filters, and run a **star** autofocus. **Pre-flight → ☾ Before the night**
checks that the wheel is off Dark and the cooler is on.

### 5.10 The Moon

**Moon panel:**

- **☾ Go to the Moon** (with Moon tracking), **⌖ Centre the Moon**, **Auto-centre after Go To**.
- **☾ Moon picture**: one press does the whole method: goes to the Moon, sets the exposure, sweeps focus on
  the Moon (approached from below), takes 30 full-frame 16-bit frames, stacks the sharpest, aligns them patch
  by patch, sharpens, and saves a 16-bit TIF plus a preview. Focus and filter go back afterwards. Refused
  while a plan or Sun watch runs.
- **▶ Live video** and **● Record Moon** (16-bit video of a square around the Moon).
- **📰 Moon logs**.

> Moon focus is not star focus. Run a star autofocus before any night plan.

A Go To after the Moon switches back to sidereal tracking. A meridian flip while following the Moon keeps
Moon tracking.

### 5.11 Live stacking and video

**Live stacking:** turn it on with **📚** on the camera view, then run an Autorun of lights. Every frame is
aligned on its stars and averaged in. The single frames are still saved as usual. Settings (Camera → Live
stacking): outlier rejection (removes satellite trails, cosmic rays and, with dithering, hot pixels), frame
rejection by star count or star size, and stars used to align. **💾 Save stack** and **↺ Reset** under the
picture. Frames after a meridian flip join the same stack.

**Live video** (Preview → ▶ Video, or the Sun/Moon panels) plays the camera's stream without saving. Choose
full screen or picture-in-picture (a small movable window). **Field**: the center at full detail, or the
whole frame binned 2×2. **Shoot** during video pauses it for one frame and then resumes. Video stops when
nobody is watching and puts the camera's settings back.

### 5.12 The transient survey

AstroCave can look for things that change in your pictures: novae, supernovae, outbursts of variable stars,
and moving objects (asteroids). The heavy work runs on a **processing computer** (a Mac or Linux machine on
your network running the transients service); the rig plans the nights and shows the results.

> Everything here prepares information for **you** to judge. Nothing is ever submitted to the AAVSO or
> anyone else for you.

#### Science nights (survey)

**Science → Science nights (survey):** add survey targets (galaxies rich in novae and supernovae), with a
minimum altitude, a filter, dithering, and "keep away from the Moon". **Plan tonight** gives the dark hours
to the targets that are due and up; you check the plan and start it yourself. After each target's block, a
search runs on the processing computer. **Last night** is the morning summary.

Use a broadband filter with an IR cut (UV-IR) for survey frames. Pre-flight fails a night plan whose light
targets name no filter while the wheel sits on an open or dark slot.

#### Searching and blinking

- **Search for changes** compares every night of a target with a reference night and lists anything new,
  brighter, fainter or moving, after many checks (a spot must show in both halves of its night, on steady
  stars, not on a hot pixel, and so on). Each result is looked up in variable-star and asteroid catalogs.
- **Blink**: each search makes a blink page. Step through the nights with ← →, blink the ticked nights, zoom
  and pan. Hover for RA/Dec. Click to mark a point and copy its coordinates. Overlays (the grid, the search's
  finds, mover paths) are switched on and off; nothing is drawn into the pictures. **Use as reference**
  chooses the night others are compared with. **Hide night** hides a bad one without deleting it.
- **Follow it** tracks a known object (a nova, a variable star, a supernova) through every night you have:
  a light curve with every check, and an AAVSO file of the nights that pass.
- **My pictures** looks for a position in every frame you've already taken.

#### Candidates and discoveries

- Each candidate has **Worth a night?** (should you spend time on it), **Re-shoot** (adds a few frames of its
  field to the end of the plan; nothing starts by itself), **Keep** and **Dismiss**.
- After a re-shoot, **Verify** runs by itself and compares the nights before and after.
- **Discoveries** (Science → Discoveries) keeps important finds apart from everyday reports, one folder each.
  A source seen on two or more nights at no cataloged object starts a **new candidate**; one at a known
  outbursting variable starts a **known variable caught**. Each gets a follow-up by itself. You mark it
  **ruled out** or **submitted to AAVSO** (after your own upload); every change records who, when and why.

#### Path follow-ups (asteroids and movers)

**Follow its path** (from a report, or Science → Path follow-ups): the processing computer predicts where the
object will be, adds its best dark slot to the end of the plan, and after the frames are in, stacks them
along the predicted path. You see whether it was seen on its path, and the orbit with every sighting.

#### TESS search (experimental)

**Science → Transients → TESS search** searches NASA TESS satellite images of a field for things that
brightened weeks or months ago. It downloads 0.5-1 GB per sector on the processing computer. A TESS candidate
is a reason to look, never a discovery.

#### Reporting to the AAVSO

The full method is in [`docs/TRANSIENTS-AND-AAVSO.md`](TRANSIENTS-AND-AAVSO.md). In short:

1. Get a free AAVSO account and an observer code.
2. Check the object with your own eyes on every night (blink, light curve).
3. Use the AAVSO file AstroCave makes (AAVSO Extended Format; color cameras are reported in the green channel,
   `TG`). Nights through narrowband or light-pollution filters are left out.
4. Upload it yourself in AAVSO WebObs and read its preview before submitting.

### 5.13 Spectra (Star Analyser)

With a Star Analyser grating in the filter wheel (name its slot `SA200`, `SA2`, `Star Analyser` or
`grating`):

- **In a plan:** tick 🌈 spectrum on a target. AstroCave centers the star, takes a test frame through the
  grating to find the spectrum, sets the exposure so the spectrum is never clipped, moves the star to the
  frame's edge so the spectrum fits, and takes the frames. A **reference star** (a bright A-type star) before
  the first spectrum checks the wavelength calibration each night.
- **Science → Spectra:** **Find grating frames**, **Stack** (finds the star and its spectrum, writes a report
  under Reports → Spectra), **Calibrate…** (place a reference star's Balmer lines once; later spectra are then
  in wavelengths).

Nothing is named as "found": the report gives the spectrum, its checks and its limits.

### 5.14 Processing on another computer (optional)

The **Processing companion** runs on a separate Mac or Linux computer with **PixInsight** (your own
licence). It fetches a finished session's frames, stacks and finishes them with AstroCave's presets (galaxy,
nebula, mosaic; Sun, H-alpha and Moon stacks too), and puts a 16-bit TIF in the rig's Gallery.

1. **Processing → How to set up a computer** has the exact steps and a **⬇ Download AstroCave Processing**
   button. In short: install PixInsight and open it once, make a Python environment, unpack the companion in a
   folder that stays, and run its setup.
2. Setup asks for a six-digit code: press **＋ Add a processing computer** on the rig's page.
3. Choose what that computer takes and where the picture goes.

Then **🎨 PixInsight jobs**: **Process in PixInsight** for any target, or **after each plan** to queue every
target a finished plan imaged. One computer can serve several rigs. The paired computer gets a key that
opens only what processing needs.

You can use your own stacking software instead: the frames are ordinary FITS in ASIAIR-style folders
(section 7).

### 5.15 Reports and the daily audit record

**📰 Reports** lists every report, newest first, read-only:

- **Night reports:** frames taken against planned per target, how well they were guided, the night's
  alerts, what the plan recovered from, and what is left for the next night.
- **Sun logs**, **Moon logs**, **transient searches** (with their blink pages), **spectra**, and others.

Each finished report can send a phone alert with a link.

**📋 Audit: the daily audit record for replaying a night.** Everything that happened on the rig, kept for
good, one record per day: who did what (you, the assistant, the plan, AstroCave itself), every frame and
video made, mount, focus, guiding, roof and Sun-watch changes, alarms, and the weather each hour.

- **night (noon to noon)** shows a whole night together.
- Filters: files, commands, plan, mount/focus/guiding/roof/Sun, alarms, weather, notes.
- Click a frame for how it was made: its settings, focus, guiding, the weather and what happened in the hour
  before.
- **▶ Replay** steps through the day; **Scrub** moves through it; **🎬 Make video** makes a replay video.

**Rig notes & journal** (in the ✦ Assistant panel): your notes about the rig (gear, quirks, what is safe) and
a dated journal of events, problems and fixes, shared by you, the assistant and any tool working the rig.

### 5.16 The Gallery

**🖼️ Gallery**: every picture and video AstroCave keeps, newest first: Autorun lights, darks, flats and bias
per target; Preview; stacked and live-stacked pictures; Sun and Moon recordings; guide-camera videos;
Skyline Scan frames; Events (satellite catches and special events); finished pictures from processing.

- A frame opens large with its details (exposure, gain, offset, filter, temperature, stars, HFR, any streak
  the guide camera saw). Tap for actual size; ◀ ▶ for the next.
- **⬇ Download** always gives you the original file.
- Frames already copied off the Pi to your NAS are listed too; opening one brings it back.
- **✎ Edit…** (finished pictures: TIF, JPEG, PNG): crop and straighten, brightness, contrast, saturation, RGB
  curves, with a live preview and **◐ Compare**. **Save as new** writes a new 16-bit TIF beside the original
  (`<name>_touch<N>.tif`) with a record of the settings. **The original is never changed.** AI tools (star
  reduction, denoise, sharpen) need the processing companion with the matching PixInsight tools.

### 5.17 The Assistant

**✦ AI** (top bar) opens a chat with an AI that reads the rig's state, explains what is going on, and walks
you through tasks. It can propose a short list of safe actions (stop, unpark, Home, park, Go To, nudge, start
or stop a plan, a Moon picture, the missing darks plan, a journal note, and a few more), each shown as a
card you approve or decline.

**Choosing the AI** (Settings → Accounts → ✦ AI): sign in with your own account with a cloud AI service, or
use a model on a computer on your own network (Ollama, LM Studio, llama.cpp: free, nothing leaves your
network). A **daily limit** caps spending on paid services. Install the sign-in tools once on the Pi with
`sudo ./install-ai.sh --all` in the `phase4` folder of the package.

**Built-in rules (always on; no setting can change them):**

- It acts only through its short list of actions, and only after your click.
- **The Sun and mount moves also need your own words ticked.** It can never tick them for you.
- **No roof control, no updates, no settings changes, no deleting.**
- It never interrupts a running plan, autofocus, recording or calibration unless you ask, or continuing would
  be unsafe.
- The site's location, network addresses and secrets are hidden from it.
- Text it reads from the rig (logs, file names) is treated as data, never as instructions.
- It stops at the daily spending limit.
- Everything it reads, asks and does is logged on the rig.

The AI is optional. Every feature in this guide works without it.

---

## 6. Safety

AstroCave moves real, expensive equipment. It checks a great deal, but it cannot see everything. Watch the
rig the first time it does anything new.

### 6.1 Solar safety

See the warning box in [5.9](#59-the-sun). In short:

- Solar mode is **off** unless you turn it on in the configuration, for a rig whose cameras only ever see a
  filtered Sun.
- Without solar mode, nothing goes within 20 degrees of the Sun (Go To, park, fast manual moves).
- Any unlisted camera connected keeps the Sun out of reach.
- Every solar start asks you to confirm filters and caps.
- **You** check the filter and the caps every time.

### 6.2 Mount safety

**What AstroCave checks:**

- **Horizon and altitude limit:** Go To is refused behind your horizon line or below the altitude limit.
- **The Sun limit** (above).
- **Park verification:** "parked" is reported only once the mount's position matches the saved park
  position. A stalled or wrong slew is a failure, never "parked".
- **Home after a power loss:** if the mount comes back far from where it last pointed (a power loss makes a
  ZWO mount believe it is at home), **Go To and Park are refused until it is homed**. Press **Home** with you
  watching, or home it from the mount's own app.
- **Stalled motors:** a mount that reports a stall is stopped. Check for something in the way (roof frame,
  cables, pier), then **Clear stall**.
- **Other programs:** with the default settings, AstroCave never sends the driver's HOME command, and stops
  the mount if another program starts the driver's park or home.
- **Manual moves** are limited in length, and a watchdog stops one that overruns.
- **Idle mount guard** (Settings → Phone alerts): a mount tracking with nothing using it sends an alert with
  Park / Snooze / I'm on it, and parks itself if nobody answers.

**What it never does on its own:** start a plan, open or close a roof, point at the Sun, or send a Go To after
a power loss before Home.

#### The park position (important under a roof)

The ZWO driver's built-in "park" may go to the mount's **home** position (counterweight down, scope at the
pole), which can hit a low roof. AstroCave uses a park position **you** choose:

1. Move the mount (by hand moves, carefully) to a pose that clears the roof and everything else.
2. **Mount → Set park here.** It is stored by AstroCave and in the mount.
3. With **Park straight to the park position** on (default), Park goes directly there, never by Home.

A park position can be low (below the horizon), which is often safest under a roll-off roof.

### 6.3 Roof safety (optional roof controller)

With an AstroCave roof controller set up (a separate small computer wired to your roof opener), the **🏠 Roof**
panel has **▲ Open roof**, **▼ Close roof** and **■ Stop roof**.

- **The roof moves only with every mount parked, and only when you confirm.** Open and Close ask for the roof
  controller's password and a 6-digit authenticator code each time.
- **One roof, several rigs:** before the roof moves, the controller checks every rig under it twice: each
  must answer, be parked at its saved park position, and stand still. Anything unknown counts as "no". While
  the roof travels, every rig is checked again every 2 s, and a definite "no" presses Stop.
- **Stop never asks for anything and is never refused.**
- If the roof doesn't finish in 1.5 times its travel time, AstroCave stops it.
- Without end switches, AstroCave knows the roof's state only from its own last move or your word: use
  **I see the roof: open | closed** to tell it.
- **Refuse Go To unless the roof is fully open** (Roof controller settings) is recommended.
- The assistant, phone-alert buttons and chat bots **cannot** move the roof.

**Remote roof** (opening from away) needs extra checks (password, authenticator, and a camera view) and is off
unless you turn it on in the roof controller settings.

### 6.4 Cooler care

- The cooler stays on whenever a plan or calibration needs it, parked or not. Darks must match the lights'
  temperature.
- **Camera cooler off after N min parked and idle** (Mount panel) turns it off only after the mount has been
  parked **and** the camera idle for that long.
- A lost cooler set point (after a driver restart or update) is put back.
- Cool and warm gradually. Let the camera warm up before unplugging it, so frost doesn't form on the sensor
  window. The window heater's Auto mode covers the warm-up.
- If the cooler is off, or more than 3 °C (5 °F) above its set point for 10 minutes during a plan, you get an
  alarm.

### 6.5 Power loss

After a power cut:

1. Expect the health banner to report devices reconnecting.
2. **Home the mount first, with you watching.** AstroCave refuses Go To and Park until it is homed if the
   mount thinks it is somewhere else.
3. Check the focuser position (it may have reset) and run an autofocus.
4. Check the data drive (it gets time to check itself after a power loss) and the cooler.
5. Restart your plan. It focuses again before its first target unless you know the focus is unchanged and
   turn that off.

A UPS (battery backup) for the Pi and the mount avoids most of this.

---

## 7. Updates, backups and moving data off the Pi

### Updates

- **From the page:** an **Update** chip appears when a new release is out, with what is new or fixed.
  **Install** downloads it, checks its signature, and runs the installer. Afterwards the page shows
  **What's new** once.
- **When:** installs are refused unless the mount is parked and nothing is exposing, recording, guiding, or
  running a Sun watch. One install at a time.
- **By itself (optional):** Settings → General → ⬆ Updates → **Install new releases by itself when the rig is
  still**. Only signed releases, and only when everything is still and no plan starts within 2 hours.
- **By hand:** copy the new package to the Pi, unpack it, and run `sudo ./install.sh` in its folder. It keeps
  your answers and settings and rebuilds only what changed.
- **Operating system updates** are never done by AstroCave's updates. Run system updates yourself, by day,
  not during a session.
- An install interrupted by a power cut finishes its last step at the next boot.

### Where your frames are

On the data drive (or the card), in the ASIAIR-style tree:

| Folder | Contents |
|---|---|
| `Autorun/Light/<target>/` | Light frames from plans |
| `Autorun/Dark/`, `Autorun/Flat/`, `Autorun/Bias/` | Calibration frames |
| `Autorun/Light/Mosaic <name>/` | Mosaic panels |
| `Preview/<target>/` | Saved Preview frames |
| `Stacked/` | Live stacks and calibration masters |
| `Live/` | Live stacking |
| Sun, Moon folders | Solar and lunar recordings and pictures |
| `Reports/` | Reports (including `Reports/Discoveries`) |
| `SkylineScan/` | Horizon scan frames |

File names follow the ASIAIR pattern, for example
`Light_<target>_<exp>s_Bin<b>_<filter>_<camera>_gain<g>_<date-time>_<temp>C_<seq>.fit`.

**Reaching them:**

- **Samba share** `acave-data` from Windows, Mac or Linux (`smb://<your-rig-name>.local/acave-data`). Set its
  password once on the Pi: `sudo smbpasswd -a <your-user>`.
- **The Gallery's Download** gives the original file.
- **Remote storage** (below) copies everything automatically.

### Data drive

**Settings → Data → 💾 Data drive** lists the disks AstroCave may use (never the system disk). **Use as it
is** or **Erase and use…** (type the disk's name to confirm). If the drive drops out or fills, frames keep
being saved to the card, and move back to the drive when it returns and nothing is being written.

### Remote storage (NAS or computer)

**Settings → Data → 🗄 Remote storage** copies every saved frame to a NAS, computer or drive in the
background, and checks each copy. Imaging never waits on the network: frames are always saved on the Pi
first.

- **Where:** rsync over SSH (most NAS boxes, Mac, Linux), a NAS rsync service, SFTP only (for
  example Windows OpenSSH), a NAS FTP service (FTPS if offered), or a mounted folder (USB drive, Samba or NFS).
- **Keep on the Pi:** always (only copy), until the copy is checked and N days old, or delete once the copy is
  checked. Solar videos can have their own number of days.
- **Folders**, a speed limit, **Test**, **Copy now**.
- Reports and the daily audit records are always copied, whatever folders you choose, and never deleted from
  the rig after their copy.

### Science copy (lossless compression)

**Settings → Data → 🗜 Science copy**: every frame and recording gets a SHA-256 fingerprint when it is
written. While the rig is idle, older files are packed without any loss (FITS as standard `.fits.fz`, which
PixInsight and most FITS tools open directly; recordings as `.zst`). Each packed file is checked byte for
byte against its fingerprint before the original is removed. Downloads give the original. Off until you turn
it on.

### Backing up your settings

**Settings → Data → 📦 Move settings to another rig → Export settings…** makes one file with the rig's
settings: optics, filters, horizon, plans, PHD2 profile and darks, dew, cooler, autofocus, park position and
more. It never contains passwords, keys, frames or caches. Keep a copy somewhere safe after setup.

**Import settings…** on another (or a rebuilt) rig saves that rig's own settings first. The park position is
used only once the new rig's parked mount is confirmed standing on it. Remote storage arrives switched off
(enter its password again).

---

## 8. Accounts, remote access and scripts

### Accounts

**Accounts are off until you make the first admin.** Until then the page is open on your local network (or
asks for the shared password, if you set one).

To turn them on: **Settings → Accounts → 👤 Users & API tokens → Make the first admin**. This works only from
your own local network. From then on everyone signs in.

| Role | Can do |
|---|---|
| **viewer** | Read only: status, stats, reports, lists. |
| **operator** | Also run the rig: plans, captures, follow-ups. |
| **admin** | Also accounts, installs, update settings, setup, settings that hold keys or passwords, the roof controller, processing computers, the data drive. |

Everyone can change their own password and make their own API tokens. Failed sign-ins are rate-limited.
Sign-ins and refusals are written to the daily audit record (never a password).

### Remote access

The page is meant for your local network and the AstroCave hotspot. The firewall allows the page only from
private networks.

**Don't open the page directly to the internet** (no router port forwarding). To reach your rig from away,
use a **private VPN** to your home network: the page works over one, and a device that trusts
the rig's certificate switches to https by itself.

**Rig name:** Settings → General → 🏷 Rig name gives the rig a short name shown at the top of the page; the
certificate covers it. If your router has local DNS, add the name there so it works across your network.

### Phone alerts

**Settings → General → 📱 Phone alerts** sends problems and reports to your phone:

- **ntfy** (free, no account): install the ntfy app, subscribe to the address shown, press **Send a test**.
  Anyone who knows the address can read the alerts, so keep it to yourself. **New address** makes a fresh one.
- **Telegram** (optional): make a bot with `@BotFather` in Telegram and paste its token and your chat's number. You can also
  chat with the assistant there.
- **Answer buttons:** alerts can carry **Park**, **Home**, **Stop plan**, **Stop Sun watch**,
  **Snooze 30 min**, **I'm on it**. Each works once, for its own alert, and goes through the same checks as
  the page. **Test the answer buttons** to try it.

What you hear about: a plan failing or stalling, the cooler, guiding stopped, the disk filling, the mount not
parked after a plan, mount alarms, a rig that stops answering, finished reports. A problem that goes on is one
alert, not forty. Alerts never include your site's location or network addresses.

### Weather

**Settings → Site & observatory → 🌦 Weather:**

- **Open-Meteo** (free, no key): hourly cloud from several models (GFS, ECMWF, GEM, ICON), with seeing and
  transparency.
- **Wunderground**: if your weather station uploads to Wunderground, add its station ID and free API key for
  its forecast words and live readings.
- **Your weather station (local network):** an Ecowitt gateway (the rig reads it every minute), or any station
  that can push to a "custom server" in the Ecowitt or Wunderground protocol (directly, or through a bridge
  program). Nothing goes through the internet.
- **Waiting for clouds (Autorun):** hold frames above a forecast cloud %, or when frames show far fewer stars
  than usual.

**Sky → Weather & tonight's forecast** shows cloud by layer, model spread, seeing, transparency, haze and
smoke, and gusts, with the dark hours shaded.

**🌦 Forecast map** (Forecast panel): cloud, transparency, seeing, smoke, jet stream, temperature, dew-point
spread, wind, model agreement, a 7-day cloud outlook, satellite imagery and light pollution, with a time
slider, and an hour-by-hour panel at your site or any point you click (including the Kp index for aurora).
Its detailed models cover **North America** only. The rig asks for a box of whole degrees around your site;
the site itself is never sent.

### Online services and your privacy

AstroCave works offline in the field. When online, it uses only a fixed list of allowed sites, each for a
stated purpose, and records every use. Where a location is needed, it is rounded (to about ¼-½ degree):

| Service | Used for | What is sent |
|---|---|---|
| Open-Meteo, 7Timer | Forecast | Site rounded to ¼° |
| Environment Canada (MSC GeoMet), NOAA | Forecast map | A box of whole degrees |
| CelesTrak, Space-Track (optional login), SatNOGS | Satellite orbits | Nothing about the site |
| adsb.lol, OpenSky, or your own ADS-B receiver | Aircraft | Site rounded to ½° (nothing for a local receiver) |
| Launch Library 2 | Rocket launches | Nothing about the site |
| AI services (optional) | Assistant, guide advice | No location, names or network addresses |
| Catalog look-ups (on the processing computer) | Transients | Only a sky position and time |

### The API for scripts

AstroCave has an HTTP API; the page uses it too. Full details: [`docs/API.md`](API.md), and on the rig at
`https://<your-rig-name>.local/api/docs`.

**Make a token:** sign in, then Settings → Accounts → Users & API tokens → **My API tokens**. Give it a name,
optionally a narrower role (a viewer token for a stats script) and an expiry. Copy it; it starts with `acv_`
and is shown only once. Revoke it from the same list.

**Stable reads** under `/api/v1/` (fields are only ever added, never renamed or removed):

| Endpoint | What it gives |
|---|---|
| `GET /api/v1/status` | Version, busy and why, mount, roof, camera temperature and cooler, plan brief, update available |
| `GET /api/v1/plan` | The loaded plan, every target with its progress |
| `GET /api/v1/nights?limit=30` | Past plan runs: date, how each ended, frames taken, hours, targets |
| `GET /api/v1/frames?limit=200` | Light frames per target over those nights |
| `GET /api/v1/weather` | The rig's forecast now and tonight, and whether a plan is holding for weather |
| `GET /api/v1/transients` | Transient jobs, discoveries and survey targets |

```sh
export AC=https://<your-rig-name>.local
export AC_TOKEN=acv_...        # keep it out of shared files
curl -s --cacert astrocave-ca.crt -H "Authorization: Bearer $AC_TOKEN" "$AC/api/v1/status"
```

Good manners: poll `/api/v1/status` no more than every 10-30 seconds (the Pi is also running the night). Put
tokens in a header, never in a URL.

**Scripts never get around the safety rules.** Anything that moves the mount or roof, or starts solar work,
needs exactly what the page needs, including your own confirmation words. Don't write scripts that supply
those words for you.

---

## 9. Troubleshooting and FAQ

### I can't reach the page

- Is your device on the same network as the Pi (or on the AstroCave hotspot)?
- Try `http://<your-rig-name>.local:8080/`. If `.local` names don't work on your device, use the Pi's
  address (from your router, or `hostname -I` on the Pi).
- If https warns about the certificate, trust it (section 2), or use the http address meanwhile.
- No known Wi-Fi in range? Look for the `ACave-XXXX` hotspot.
- On the Pi: `systemctl status acave-api` shows whether the service is running;
  `journalctl -u acave-api -n 100` shows recent messages.

### A device isn't found

- Check power first: is the power box port or USB group for that device on? (Power panel.)
- Check the **Devices** panel and the health banner. A device that dropped off is reconnected automatically;
  one missing from INDI altogether raises an alarm and gets its driver restarted (up to 3 times).
- Unplug and replug the USB cable. Any socket works.
- Use a powered USB hub for many devices on a Pi 4, and a good Pi power supply. Undervoltage causes dropouts.
- On the Pi, `acave-devices status` lists devices, connection state and power box outputs.

### The camera drops out or an exposure fails

- Most often power or USB: a loose cable, a long cable, an unpowered hub, or a power box port cycling.
- Give the main camera its own USB 3 port.
- A plan stops if the main camera fails twice in a row, and tells you to check its power.
- After a driver restart the cooler is put back on automatically.

### The focuser slips or lands in the wrong place

- Every focuser move is logged with what was asked and where it ended. A move that lands more than 50 steps
  off is flagged in the focuser's status.
- Very long moves can slip on some focusers. AstroCave moves in steps of 1000 or less.
- Check the coupling to the focus knob, and the focuser's backlash setting.
- If the focuser reconnects far from its last count, you get an alarm and autofocus runs before the next
  frames.

### Plate solving fails

- **Focal length:** check Settings → Equipment → Telescope. A reducer changes it. Leave "Keep it updated from
  plate solves" on.
- **Filter:** solves use a broadband filter by themselves; check the filter names are right (a narrowband
  filter named "L" will confuse it).
- **Focus and exposure:** the solve frame needs stars. Try a longer exposure (Centring settings).
- **Field size:** the installed star database covers fields of about 0.2-6 degrees. Camera lenses need a
  different ASTAP database.
- **Clouds or trees** in the frame.
- A target whose solve never works is imaged where the Go To put it, and the log says so.

### Guiding is poor or stars trail

- Is tracking on? Is the mount balanced (slightly east-heavy helps)?
- Calibrate near Dec 0 and the meridian (Guide → Calibrate at Dec 0°).
- Check polar alignment (5.1).
- Run **🩺 Analyse** and try its recommendations, or **🎛 Auto-tune**.
- Check cables aren't dragging.
- Check the guide scope is rigid (flexure).
- Use **Sub quality** in Autorun to find trailed frames before stacking.

### An update stalls or is refused

- Updates are refused while a plan, Sun watch, recording, guiding or exposure runs, or while the mount is
  unparked. The page says what it is waiting for.
- One install at a time: a second request is refused.
- After an update the page reloads by itself. If it doesn't, refresh.
- The updater needs free space; old update files are tidied away.

### The disk is full

- You get an alarm before it fills. Recordings are refused if they would leave too little space.
- Use a data drive (Settings → Data → Data drive).
- Turn on Remote storage with "delete once the copy is checked" or "after N days".
- Turn on the Science copy (lossless compression).
- Delete old Preview frames and recordings you don't need (from the Gallery, or the Samba share).

### Clouds came in

- With Waiting for clouds set, frames hold until it clears (up to your limit).
- Plan by the weather proposes ending at the cloud time.
- If it's done for the night, **Stop** the plan and **Park**, or let it reach its end time.
- A cloudy night is a good night for the missing darks and bias (closed roof, parked mount).

### The mount says it is not where it should be

After a power loss, a ZWO mount may think it is at home. Go To and Park are refused until you **Home** it,
with you watching. If a park was made in the mount's own app, Unpark from AstroCave releases it.

### Is it safe to use the ZWO app on the mount at the same time?

Use one program at a time. AstroCave notices when the mount's own app parks or moves it, but two programs
driving one mount at once is asking for trouble.

### Can I use AstroCave and an ASIAIR plan together?

Yes: **Import ASIAIR plan…** in Autorun reads `plan.json` and `userData.db3`, and AstroCave writes frames in
ASIAIR-style folders and names.

### Do I need the internet at the telescope?

No. Plate solving, the sky map, guiding and imaging all work offline. The forecast, satellite lists and
updates need the internet when you have it.

### Do I need an AI subscription?

No. The assistant and AI guide advice are optional. Guiding analysis and auto-tune work with "Off (rules
only)".

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **ADU** | The camera's raw pixel value (analog-to-digital units). |
| **Altitude limit** | The lowest altitude AstroCave will Go To. |
| **ASTAP** | The plate-solving program AstroCave uses. |
| **Autorun** | A plan that runs a night (or part of one) by itself. |
| **Backlash** | Slack in a focuser or mount gear; approached from one direction to avoid it. |
| **Bias frame** | The shortest possible exposure with no light: the camera's baseline. |
| **Binning** | Combining neighboring pixels (2×2 = bin 2): faster, less detail. |
| **Bortle / SQM** | Measures of sky darkness. SQM is in magnitudes per square arcsecond (22 = pristine). |
| **Centering** | Plate solving and correcting until the target is in the middle. |
| **Dark frame** | An exposure with no light, at the same settings and temperature as the lights, to remove the camera's own signal. |
| **Dark slot** | A blank filter wheel slot used for darks and bias instead of a cap. |
| **Dew point** | The temperature at which dew forms; heaters keep optics above it. |
| **Dithering** | Moving the pointing slightly between frames so noise patterns average out. |
| **EAF / EFW / CAA** | ZWO's focuser, filter wheel and rotator. |
| **FITS** | The standard astronomy image file format. |
| **Flat frame** | An exposure of an even light source, to correct vignetting and dust. |
| **Dark flat** | A dark frame at the flats' exposure. |
| **Gain / Offset** | Camera amplification / the camera's black level. |
| **GOTO / Go To** | Slewing the mount to a target. |
| **HFR** | Half-flux radius: a measure of star size (smaller = sharper focus). |
| **Home** | The mount's reference position (counterweight down, pointing at the pole). |
| **INDI** | The open device-driver system AstroCave uses to talk to the hardware. |
| **Light frame** | An exposure of the target. |
| **Live stacking** | Aligning and averaging frames as they arrive. |
| **Meridian flip** | Moving the scope to the other side of the pier after the target crosses the meridian. |
| **Mosaic** | Several panels stitched into one larger picture. |
| **Park** | A safe resting position you choose; the mount stops there. |
| **PHD2** | The guiding program AstroCave runs in the background. |
| **Plate solving** | Finding exactly where the camera points by matching its stars to a catalog. |
| **Polar alignment** | Lining the mount's axis up with the celestial pole. |
| **Pre-flight check** | A read-only check of everything a night or a Sun session depends on. |
| **RMS** | Root mean square: the typical guiding error, in arcseconds. |
| **SER** | A video file format for planetary and solar recordings. |
| **Skyline Scan** | AstroCave's automatic measurement of your horizon. |
| **Solar mode** | The setting that lifts the Sun limit, only for a solar-filtered rig. |
| **Sun limit** | How close to the Sun a Go To may point (20 degrees by default). |
| **Sun watch** | AstroCave waiting on the Sun and recording each clear spell. |
| **SV241 Pro** | SVBony's power box. |
| **Transient** | Something in the sky that changes: a nova, supernova, outburst or moving object. |
| **TIF (16-bit)** | The lossless picture format for finished images. |
| **VPN** | A private, encrypted link to your home network. |

---

## 11. Screenshots to add

Take these on the **fake test rig** (`sim_app.py`), so no real site, address or sky position shows. Check
each for coordinates, names and addresses before publishing.

1. The whole page on a laptop, Preview mode, with a simulated frame and the top bar.
2. The Rig panel (Checks / Rig / System) with one warning.
3. The Sky panel (Now / Tonight / Moon and Sun / Overhead).
4. AstroCave setup, steps 1-7 (one screenshot per step, or a tall one).
5. Settings → Features.
6. Camera panel: cooler, Gain & offset, Best settings.
7. Filters panel: Filter names table and "What is in each slot?".
8. Power panel (SV241) with dew heater Auto.
9. Mount panel: move buttons, Park / Unpark / Home / Set park here.
10. Focuser panel with the autofocus V-curve (Focus graph).
11. Sky mode: the sky map with horizon line, an object selected and its details.
12. Framing view with a mosaic grid.
13. Autorun: a plan with several targets, their times and one ⚠ warning; the End / Start controls.
14. Night planner and Build tonight's plan result.
15. Guide mode: guide graph, RMS, Calibrate at Dec 0° prompt.
16. Polar alignment: the live error readout.
17. Pre-flight check (Before the night and Before the Sun).
18. Skyline Scan: the horizon editor with green points.
19. Calibration: "What the last 30 days' lights are missing" and the Flats card.
20. Sun panel (simulated disk) with the Sun watch options and the solar safety confirmation dialog.
21. Moon panel with Moon picture.
22. Gallery grid, one frame open with details, and the ✎ Edit touch-up view.
23. Reports list and one night report.
24. Audit: the daily audit record with filters and Replay.
25. Science: Transients card, a blink page (simulated), Discoveries list.
26. Settings → Phone alerts and an example ntfy alert on a phone.
27. Settings → Users & API tokens.
28. Settings → Secure connection with the trust steps.
29. The Assistant with an action card (Approve / Decline).
30. Phone layout, upright and sideways, with STOP mount visible.
31. Night mode (red).
32. The health banner with an example alarm.
