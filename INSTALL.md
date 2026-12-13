# Installing AstroCave

AstroCave turns a Raspberry Pi into the controller for your telescope: cameras, focuser, filter wheel,
rotator, mount, power box, guiding and plate solving, all from a web page. This guide installs it on a fresh Pi.

## What you need

| Item | Notes |
|---|---|
| **Raspberry Pi 4 or 5** | 4 GB or more is quickest. A 2 GB Pi 4 works but installs slowly (about 3-4 hours). |
| **microSD card, 32 GB or more** | A separate USB SSD (Pi 4) or NVMe drive (Pi 5) for captures is optional. |
| **64-bit Raspberry Pi OS** | Bookworm or later. Raspberry Pi Imager → *Raspberry Pi OS (64-bit)*. |
| **Or: an x86-64 mini PC** | Instead of a Pi: Ubuntu 24.04 or later (or Debian 12 or later), with an SSH server and a user with sudo. The same `install.sh` works; skip the SD-card steps below. Give the main camera its own USB 3 port and the PC a steady 12 V supply of its own. |
| **Internet** for the install | It downloads packages, the INDI and PHD2 sources, and an 870 MB star database. |

## 1. Prepare the SD card

In **Raspberry Pi Imager**, open *Edit settings* before writing:

1. Set a **hostname**, for example `astrocave`.
2. Set a **username and password**.
3. Set your **Wi-Fi** and **country**, unless the Pi will use a network cable.
4. Under *Services*, turn **SSH** on.

Put the card in the Pi and power it on. Give it a couple of minutes on first boot.

## 2. Copy the package to the Pi

From your computer, in the folder where you downloaded `astrocave-VERSION.tar.gz`. Replace `you`, `astrocave`
and `VERSION` with your username, hostname and the version you downloaded:

```bash
scp astrocave-VERSION.tar.gz you@astrocave.local:~
ssh you@astrocave.local
```

## 3. Install

On the Pi:

```bash
tar xzf astrocave-VERSION.tar.gz
cd astrocave-VERSION
sudo ./install.sh
```

The installer checks the Pi first (model, 64-bit OS, free space, internet), then asks a few questions. Enter keeps
the suggestion.

| Question | What it means |
|---|---|
| **Name on the network** | How you reach it: `http://NAME.local:8080/`. |
| **Wi-Fi country** | Required by law for Wi-Fi and for AstroCave's own hotspot. |
| **Disk for captures** | Only asked when one is plugged in. It is **erased**, and you type its name twice to confirm. Choose `none` to keep captures on the SD card. |
| **SSH password logins** | Only asked when you already log in with an SSH key. Keep them if unsure. |

Then it installs everything:

| Phase | What it does |
|---|---|
| 1. System | Packages, the `acave` service account, boot settings, network with a hotspot fallback, SSH, Samba share, firewall, time |
| 2. Devices | Builds INDI (camera, focuser, filter wheel, rotator, mount and power box drivers) |
| 3. Guiding and solving | Builds PHD2, downloads ASTAP and its star database |
| 4. AstroCave | The web page and its services |

The install keeps running if your SSH connection drops or you close the window. To watch it again, or to see how
far it got, run:

```bash
cd ~/astrocave-VERSION && sudo ./install.sh          # follow it
sudo ./install.sh --status                           # which phases are done
```

**If a phase fails:** the last lines of the log say why. Fix that (most often the internet dropped), then run
`sudo ./install.sh` again. Finished phases are skipped. The full log is in `/var/log/astrocave-install.log`.

## 4. First visit

1. When the installer prints **AstroCave installed**, reboot once: `sudo reboot`.
2. Open **`http://NAME.local:8080/`** in a browser on the same network. If `.local` names don't work on your
   computer, use the address the installer printed.
3. **Secure connection (recommended):** in *Settings → Secure connection*, download AstroCave's certificate and
   trust it on this computer or phone (the steps for each system are there). Then use **`https://NAME.local/`**:
   the page and your password are encrypted, with no internet needed. Each AstroCave makes its own certificate at
   install; its private key never leaves the Pi.
4. A short setup opens:
   - your gear (it lists what is plugged in);
   - your telescopes;
   - your location (from GPS, or typed in);
   - a password for the page.

**Away from home Wi-Fi:** AstroCave starts its own hotspot when it can't find a known network. Phase 1 printed its
name and password once, in the install log, which only administrators can read
(`less /var/log/astrocave-install.log`).

## Updating

Copy the new `astrocave-NEWVERSION.tar.gz` over, unpack it, and run `sudo ./install.sh` in its folder. It reuses
your answers, keeps your settings, and rebuilds only what changed.

## Trying it without changing anything

`sudo ./install.sh --dry-run` shows what every phase would do, and changes nothing.
