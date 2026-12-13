#!/usr/bin/env bash
# Hostname, Wi-Fi country, NetworkManager hotspot fallback (same on Pi 4 and Pi 5: both brcmfmac; a PC: see below).
default_ssid() { printf 'ACave-%s' "$(board_serial | tail -c 4 | tr 'a-f' 'A-F')"; }

new_uuid() { if [[ -r /proc/sys/kernel/random/uuid ]]; then cat /proc/sys/kernel/random/uuid; else uuidgen | tr 'A-F' 'a-f'; fi; }

render_hotspot() {   # UUID SSID PSK
  local psk_esc; psk_esc="$(printf '%s' "$3" | sed 's/[&|\\]/\\&/g')"
  sed -e "s|@@UUID@@|$1|" -e "s|@@SSID@@|$2|" -e "s|@@BAND@@|$HOTSPOT_BAND|" -e "s|@@CHANNEL@@|$HOTSPOT_CHANNEL|" \
      -e "s|@@ADDRESS@@|$HOTSPOT_ADDRESS|" -e "s|@@PSK@@|$psk_esc|" "$PHASE1_DIR/templates/acave-hotspot.nmconnection"
}

# No `tr </dev/urandom | head` pipeline: head closing early SIGPIPEs tr, which pipefail treats as failure.
gen_psk() {
  local s; s="$(LC_ALL=C tr -dc 'A-HJ-NP-Za-km-z2-9' < <(head -c 600 /dev/urandom))"
  printf '%s' "${s:0:16}"
}

# A PC: no raspi-config. The kernel's Wi-Fi module takes the country as an option (kept across reboots) and iw
# sets it at once.
set_wifi_country_pc() {
  printf 'options cfg80211 ieee80211_regdom=%s\n' "$WIFI_COUNTRY" | write_file /etc/modprobe.d/acave-wifi-country.conf 644
  act iw reg set "$WIFI_COUNTRY"
}

step_network() {
  local ssid="${HOTSPOT_SSID:-$(default_ssid)}" psk="$HOTSPOT_PSK" pskfile=/etc/acave/hotspot.psk
  act hostnamectl set-hostname "$ACAVE_HOSTNAME"
  set_block /etc/hosts <<<"127.0.1.1 $ACAVE_HOSTNAME"
  # raspi-config sets the country, then pokes a running desktop panel over the user's session bus; without a
  # session (a background install on a Pi with a desktop) that last call fails although the country is set
  # Judge it by its effect: the regulatory domain on the kernel command line.
  if [[ "$FAMILY" == pc ]]; then
    set_wifi_country_pc
  elif [[ "$DRY_RUN" == 1 ]]; then
    printf '+ %s\n' "raspi-config nonint do_wifi_country $WIFI_COUNTRY"
  elif ! raspi-config nonint do_wifi_country "$WIFI_COUNTRY" 2>/dev/null; then
    grep -q "cfg80211.ieee80211_regdom=$WIFI_COUNTRY\b" "$BOOT_DIR/cmdline.txt" \
      || die network.wifi_country_failed country="$WIFI_COUNTRY" hint="sudo raspi-config nonint do_wifi_country $WIFI_COUNTRY"
    info network.wifi_country country="$WIFI_COUNTRY" note="set (raspi-config could not refresh a desktop panel)"
  fi
  if [[ -z "$psk" ]]; then
    if [[ -f "$(p "$pskfile")" ]]; then psk="$(cat "$(p "$pskfile")")"
    else psk="$(gen_psk)"; GENERATED_PSK=1; fi
  fi
  (( ${#psk} >= 8 && ${#psk} <= 63 )) || ACAVE_EXIT=2 die network.bad_psk hint="hotspot passphrase must be 8-63 characters"
  printf '%s\n' "$psk" | write_file "$pskfile" 600
  local keyfile=/etc/NetworkManager/system-connections/acave-hotspot.nmconnection uuid
  uuid="$(awk -F= '/^uuid=/{print $2}' "$(p "$keyfile")" 2>/dev/null || true)"   # absent on first install
  [[ -n "$uuid" ]] || uuid="$(new_uuid)"
  # Keyfile (root-only) instead of nmcli arguments, so the passphrase never appears in argv or logs.
  render_hotspot "$uuid" "$ssid" "$psk" | write_file "$keyfile" 600
  act nmcli connection reload
  write_file /usr/local/sbin/acave-netfallback 755 <"$PHASE1_DIR/templates/acave-netfallback.sh"
  write_file /etc/systemd/system/acave-netfallback.service 644 <"$PHASE1_DIR/templates/acave-netfallback.service"
  sed "s|@@DELAY@@|$HOTSPOT_FALLBACK_DELAY|" "$PHASE1_DIR/templates/acave-netfallback.timer" \
    | write_file /etc/systemd/system/acave-netfallback.timer 644
  act systemctl daemon-reload
  act systemctl enable --now avahi-daemon.service acave-netfallback.timer
  info network.ready hostname="$ACAVE_HOSTNAME" hotspot_ssid="$ssid" hotspot_addr="$HOTSPOT_ADDRESS" psk_file="$pskfile"
  [[ "${GENERATED_PSK:-0}" == 1 && "$DRY_RUN" != 1 ]] && printf '\n  Hotspot "%s" passphrase (shown once, stored in %s): %s\n\n' "$ssid" "$pskfile" "$psk" >&2
  return 0
}
