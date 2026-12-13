#!/usr/bin/env bash
# Prepare a set-up "golden" Pi to be copied into an image for other people: remove everything that belongs
# to this Pi or its owner, install the allow-listed source, and arrange a first boot that creates a new
# identity on every Pi made from the image (image/firstboot).
#
# DESTRUCTIVE: this Pi loses its saved Wi-Fi networks, SSH host keys, hotspot passphrase, AstroCave
# settings and state (park positions, PHD2 calibration, rig profiles, logs, AI sign-ins), Samba passwords and
# its pictures in the data folder. Never run it on a Pi in use; run it on a spare Pi set up only for the image.
#
# Usage: sudo image/seal.sh --source DIR --yes-wipe-this-pi [--remove-user NAME] [--dry-run] [--root DIR]
#   --source DIR       the staged source (image/stage.sh DIR on the build computer, copied to the Pi)
#   --remove-user NAME delete this login (the image's users come from Raspberry Pi Imager's settings)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../phase1/lib/common.sh
source "$here/../phase1/lib/common.sh"

SOURCE="" CONFIRMED=0 REMOVE_USER=""
while (( $# )); do
  case "$1" in
    --source) SOURCE="$2"; shift ;;
    --yes-wipe-this-pi) CONFIRMED=1 ;;
    --remove-user) REMOVE_USER="$2"; shift ;;
    --dry-run) DRY_RUN=1 ;;
    --root) export ACAVE_ROOT; ACAVE_ROOT="$(cd "$2" && pwd)"; DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) ACAVE_EXIT=2 die seal.bad_arg arg="$1" ;;
  esac
  shift
done
[[ "$CONFIRMED" == 1 ]] || ACAVE_EXIT=2 die seal.not_confirmed \
  hint="this wipes this Pi's identity and data; add --yes-wipe-this-pi only on a spare Pi made for the image"
[[ -n "$SOURCE" && -d "$SOURCE" ]] || ACAVE_EXIT=2 die seal.no_source hint="--source DIR (made by image/stage.sh)"
"$here/check-staged.sh" "$SOURCE" >/dev/null || ACAVE_EXIT=2 die seal.source_not_clean
require_root

# wipe DIR's contents (keeps DIR, its owner and mode)
wipe() { [[ -d "$(p "$1")" ]] && act find "$(p "$1")" -mindepth 1 -delete; return 0; }

info seal.stop
act systemctl stop acave-api.service acave-phd2.service acave-devices.service acave-indi.service \
  acave-netfallback.timer gpsd.service

info seal.network   # saved Wi-Fi networks hold their passwords; the hotspot gets a new passphrase at first boot
for f in "$(p /etc/NetworkManager/system-connections)"/*; do
  [[ -e "$f" ]] || continue
  if [[ "$(basename "$f")" == acave-hotspot.nmconnection ]]; then
    sed -e 's/^psk=.*/psk=@@FIRSTBOOT@@/' -e 's/^ssid=.*/ssid=ACave-SETUP/' "$f" \
      | write_file /etc/NetworkManager/system-connections/acave-hotspot.nmconnection 600
  else
    act rm -f "$f"
  fi
done
act rm -f "$(p /etc/acave/hotspot.psk)"

info seal.identity
act rm -f "$(p /etc/ssh)"/ssh_host_*
act truncate -s 0 "$(p /etc/machine-id)"     # systemd makes a new one at first boot
act rm -f "$(p /var/lib/dbus/machine-id)"

info seal.astrocave   # settings and state of this rig; first boot sets up again from the examples
wipe /var/lib/acave                           # state, PHD2 profile + calibration, AI sign-ins, logs
act rm -f "$(p /etc/acave/api.toml)" "$(p /etc/acave/devices.toml)" "$(p /etc/acave/guiding.toml)" \
  "$(p /etc/acave/acave.conf)"                # phase 1's settings (admin login, maybe a hotspot passphrase)
wipe /srv/acave/data                          # pictures
act rm -rf "$(p /var/cache/acave/build)"      # INDI build tree (INDI itself stays installed)

info seal.users
act rm -rf "$(p /var/lib/samba/private)"/*.tdb
for h in "$(p /root)" "$(p /home)"/*; do
  [[ -d "$h" ]] || continue
  act rm -f "$h/.bash_history" "$h/.python_history" "$h/.lesshst" "$h/.ssh/known_hosts"
  act rm -rf "$h/ACave"                       # development copies (they hold the research material)
done
if [[ -n "$REMOVE_USER" ]]; then
  act userdel -r "$REMOVE_USER"
fi

info seal.source
act rm -rf "$(p /opt/acave/src)"
act mkdir -p "$(p /opt/acave/src)"
act cp -a "$SOURCE/." "$(p /opt/acave/src)/"
"$here/check-staged.sh" "$(p /opt/acave/src)" >/dev/null 2>&1 || [[ "$DRY_RUN" == 1 ]] \
  || ACAVE_EXIT=3 die seal.installed_source_not_clean

info seal.firstboot
write_file /etc/systemd/system/acave-firstboot.service 644 <"$SOURCE/image/firstboot/acave-firstboot.service"
printf 'sealed %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | write_file /etc/acave/firstboot-pending 644
act systemctl daemon-reload
act systemctl enable acave-firstboot.service

info seal.logs
act journalctl --rotate
act journalctl --vacuum-time=1s
act find "$(p /var/log)" -type f \( -name '*.gz' -o -name '*.[0-9]' -o -name '*.old' \) -delete
act apt-get clean

info seal.done hint="power off now (sudo poweroff) and copy the card; booting this Pi again runs first boot"
