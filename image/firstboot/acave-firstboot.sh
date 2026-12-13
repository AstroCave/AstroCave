#!/usr/bin/env bash
# AstroCave first boot of a Pi made from an image: give this Pi its own identity, then set it up from the
# example configuration. Runs once, while /etc/acave/firstboot-pending exists (image/seal.sh creates it).
#
# * hostname astrocave-XXXX (from the board serial; reachable as astrocave-XXXX.local)
# * new SSH host keys
# * the hotspot ACave-XXXX with a new random passphrase, written to the boot partition
#   (astrocave.txt: readable on any computer from the SD card) and to /etc/acave/hotspot.psk
# * phases 2-4 set up again from /opt/acave/src (no downloads: INDI, PHD2 and ASTAP are already installed)
set -euo pipefail
SRC="${ACAVE_SRC:-/opt/acave/src}"
# shellcheck source=../../phase1/lib/common.sh
source "$SRC/phase1/lib/common.sh"
# shellcheck source=../../phase1/lib/platform.sh
source "$SRC/phase1/lib/platform.sh"
MARKER=/etc/acave/firstboot-pending
KEYFILE=/etc/NetworkManager/system-connections/acave-hotspot.nmconnection

suffix() { board_serial | tail -c 4 | tr 'a-f' 'A-F'; }

new_psk() {
  local s; s="$(LC_ALL=C tr -dc 'A-HJ-NP-Za-km-z2-9' < <(head -c 600 /dev/urandom))"
  printf '%s' "${s:0:16}"
}

new_uuid() { if [[ -r /proc/sys/kernel/random/uuid ]]; then cat /proc/sys/kernel/random/uuid; else uuidgen | tr 'A-F' 'a-f'; fi; }

fb_hostname() {   # SUFFIX
  local name; name="astrocave-$(tr 'A-F' 'a-f' <<<"$1")"
  act hostnamectl set-hostname "$name"
  if [[ -f "$(p /etc/hosts)" ]] && grep -q '^127\.0\.1\.1' "$(p /etc/hosts)"; then
    sed "s/^127\.0\.1\.1.*/127.0.1.1 $name/" "$(p /etc/hosts)" | write_file /etc/hosts 644
  else
    { cat "$(p /etc/hosts)" 2>/dev/null || true; echo "127.0.1.1 $name"; } | write_file /etc/hosts 644
  fi
  HOSTNAME_NEW="$name"
}

fb_ssh_keys() {
  if ! ls "$(p /etc/ssh)"/ssh_host_*_key >/dev/null 2>&1; then
    act ssh-keygen -A
    act systemctl try-restart ssh.service
  fi
}

fb_hotspot() {   # SUFFIX
  local ssid="ACave-$1" psk uuid kf; psk="$(new_psk)"; uuid="$(new_uuid)"; kf="$(p "$KEYFILE")"
  [[ -f "$kf" ]] || { warn firstboot.no_hotspot file="$KEYFILE"; return 0; }
  # the passphrase alphabet has no characters sed or the keyfile treat specially
  sed -e "s/^ssid=.*/ssid=$ssid/" -e "s/^psk=.*/psk=$psk/" -e "s/^uuid=.*/uuid=$uuid/" "$kf" | write_file "$KEYFILE" 600
  printf '%s\n' "$psk" | write_file /etc/acave/hotspot.psk 600
  act nmcli connection reload
  local boot; boot="$(boot_dir)"
  write_file "$boot/astrocave.txt" 644 <<EOF
AstroCave ($HOSTNAME_NEW)

Its own Wi-Fi hotspot (when no known Wi-Fi network is in range, or always with a second Wi-Fi adapter):
  network:    $ssid
  passphrase: $psk
  then open:  http://10.0.0.1:8080/

On your home network (Ethernet, or Wi-Fi set up in Raspberry Pi Imager):
  http://$HOSTNAME_NEW.local:8080/

Keep this card private: anyone who can read it can join the hotspot.
EOF
  HOTSPOT_SSID_NEW="$ssid"
}

fb_setup() {
  local log=/var/log/acave-firstboot.log
  act bash -c "cd '$SRC/phase2' && ./setup.sh --skip-build --start >>'$log' 2>&1"
  act bash -c "cd '$SRC/phase3' && ./setup.sh --skip-build --skip-astap --start >>'$log' 2>&1"
  act bash -c "cd '$SRC/phase4' && ./setup.sh --skip-packages --start >>'$log' 2>&1"
}

main() {
  if [[ ! -f "$(p "$MARKER")" ]]; then info firstboot.not_pending; return 0; fi
  local sfx; sfx="$(suffix)"
  [[ "$sfx" != 0000 ]] || sfx="$(new_psk | tr -dc 'A-F0-9' | head -c 4)"   # no serial: any 4 characters
  [[ -n "$sfx" ]] || sfx=0000
  fb_hostname "$sfx"
  fb_ssh_keys
  fb_hotspot "$sfx"
  [[ "${ACAVE_FIRSTBOOT_SETUP:-1}" == 1 ]] && fb_setup
  # the web page opens its setup by itself until the user finishes it
  printf '{"pending": true}\n' | write_file /var/lib/acave/setup.json 644
  act chown acave:acave "$(p /var/lib/acave/setup.json)"
  act rm -f "$(p "$MARKER")"
  act systemctl disable acave-firstboot.service
  info firstboot.done hostname="${HOSTNAME_NEW:-}" hotspot="${HOTSPOT_SSID_NEW:-}"
}

[[ "${BASH_SOURCE[0]}" == "$0" ]] && main "$@"
