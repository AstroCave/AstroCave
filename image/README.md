# Making an AstroCave image for other people

An image is copied from a "golden" Pi: a **spare** Pi set up with phases 1-4 only for this purpose (never
a Pi in use: sealing wipes its identity and data).

## 1. Stage the source (on the build computer)

    image/stage.sh /tmp/astrocave-src

Copies only what `image/allowlist.txt` names (phases 1-4, the first-boot service, README) and runs
`image/check-staged.sh`, which refuses the result if it holds anything that must never ship: private
research material, archives, keys, saved Wi-Fi networks, a filled-in passphrase, repositories or tests.

## 2. Set up the golden Pi

Fresh Raspberry Pi OS Lite (64-bit) on a Pi 4 or 5, then from the staged copy: phase 1 provision, phase 2
(builds INDI), phase 3 (PHD2, ASTAP and its star database), phase 4. Check the web page loads.

## 3. Seal it

    sudo image/seal.sh --source /tmp/astrocave-src --yes-wipe-this-pi --remove-user <setup login>
    sudo poweroff

Removes saved Wi-Fi networks, SSH host keys, the machine id, the hotspot passphrase, AstroCave settings and
state (park positions, PHD2 calibration, rig profiles, logs, AI sign-ins), Samba passwords, pictures, shell
histories, development copies and old logs. Installs the staged source as `/opt/acave/src` and enables
`acave-firstboot.service`. Try it first with `--dry-run`.

## 4. Copy the card

Read the card into an `.img` file (e.g. `dd`, then PiShrink to make it small). Users write it with
Raspberry Pi Imager, whose settings provide their login, SSH key and home Wi-Fi.

## First boot on each new Pi

`acave-firstboot.service` gives the Pi its own identity before anything else runs:

* hostname `astrocave-XXXX` (from the board serial), so several AstroCaves can share one network
* new SSH host keys
* the hotspot `ACave-XXXX` with a new random passphrase, written to `astrocave.txt` on the card's boot
  partition (readable on any computer) and `/etc/acave/hotspot.psk`
* phases 2-4 set up from the example configuration (no downloads)

Access stays limited to private networks (home LAN and the hotspot) by the firewall; a password for the
web page is optional.

## Still to do before a public image

* First-run setup page: choose the main and guide camera, telescope, location, optional password (the
  example `devices.toml` still names one rig's cameras).
* Automated image build (pi-gen) instead of a hand-made golden Pi.
* Licence file and third-party notices (INDI, PHD2, ASTAP, ZWO SDK).
