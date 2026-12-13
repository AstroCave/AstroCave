#!/usr/bin/env bash
# Keep the AstroCave hotspot and a known Wi-Fi network up, whatever Wi-Fi adapters are plugged in.
#
# One adapter: the hotspot runs when no known Wi-Fi network is connected (and is left for a known network
# when one comes into range).
# Two or more (e.g. a USB adapter with an external antenna): the built-in Wi-Fi always runs the hotspot, so
# the rig stays reachable in the field, and an extra adapter joins a known network. That link is a backup
# for the wired network: NetworkManager prefers wired routes (metric 100) over Wi-Fi ones (600), so traffic
# moves to Wi-Fi only when the cable is down.
set -euo pipefail
conn=acave-hotspot
sys_net="${ACAVE_SYS_NET:-/sys/class/net}"   # tests point this at a fake tree

wifi_devs() { nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="wifi"{print $1}'; }
driver() { basename "$(readlink -f "$sys_net/$1/device/driver" 2>/dev/null)" 2>/dev/null || true; }
active_on() { nmcli -t -f NAME,DEVICE connection show --active | awk -F: -v d="$1" '$2==d{print $1}'; }
known() { nmcli -t -f NAME,TYPE connection show | awk -F: -v c="$conn" '$2=="802-11-wireless" && $1!=c{print $1}'; }

# Bring up a known network that is in range on device $1 (true if one came up).
join_known() {
  local dev="$1" visible k ssid
  visible="$(nmcli -t -f SSID device wifi list ifname "$dev" --rescan yes 2>/dev/null || true)"
  # Note: some Wi-Fi chips can't scan while in AP mode; then the list is empty and nothing changes.
  while IFS= read -r k; do
    [[ -n "$k" ]] || continue
    ssid="$(nmcli -g 802-11-wireless.ssid connection show "$k" 2>/dev/null || true)"
    if [[ -n "$ssid" ]] && grep -Fxq "$ssid" <<<"$visible"; then
      logger -t acave-netfallback "known network $ssid visible; joining it on $dev"
      nmcli connection up "$k" ifname "$dev" >/dev/null && return 0
    fi
  done < <(known)
  return 1
}

mapfile -t devs < <(wifi_devs)
(( ${#devs[@]} )) || exit 0

if (( ${#devs[@]} == 1 )); then
  dev="${devs[0]}"
  active="$(active_on "$dev")"
  if [[ -z "$active" ]]; then
    logger -t acave-netfallback "no Wi-Fi connection on $dev; starting $conn"
    nmcli connection up "$conn" ifname "$dev" || logger -t acave-netfallback "failed to start $conn"
  elif [[ "$active" == "$conn" ]]; then
    join_known "$dev" || true   # every run, leave the hotspot for a known network in range
  fi
  exit 0
fi

# Several adapters: the hotspot on the built-in one (the firewall serves DHCP to hotspot clients on it).
hot=""
for d in "${devs[@]}"; do [[ "$(driver "$d")" == brcmfmac ]] && { hot="$d"; break; }; done
[[ -n "$hot" ]] || hot="${devs[0]}"
extras=()
for d in "${devs[@]}"; do [[ "$d" == "$hot" ]] || extras+=("$d"); done

on_hot="$(active_on "$hot")"
if [[ -n "$on_hot" && "$on_hot" != "$conn" ]]; then
  # a known network took the built-in adapter: move it to an extra one so the hotspot can come back
  logger -t acave-netfallback "$on_hot is on $hot; moving it to ${extras[0]}"
  nmcli connection up "$on_hot" ifname "${extras[0]}" >/dev/null || nmcli connection down "$on_hot" >/dev/null || true
  on_hot="$(active_on "$hot")"
fi
if [[ -z "$on_hot" ]]; then
  logger -t acave-netfallback "starting $conn on $hot"
  nmcli connection up "$conn" ifname "$hot" >/dev/null || logger -t acave-netfallback "failed to start $conn"
fi

for d in "${extras[@]}"; do
  a="$(active_on "$d")"
  [[ -n "$a" && "$a" != "$conn" ]] && exit 0   # the backup link is up
done
for d in "${extras[@]}"; do join_known "$d" && exit 0; done
exit 0
