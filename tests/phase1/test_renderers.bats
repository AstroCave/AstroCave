#!/usr/bin/env bats
load helpers

setup() {
  PHASE1_DIR="$PHASE1"
  source "$PHASE1/lib/common.sh"; source "$PHASE1/lib/platform.sh"; source "$PHASE1/lib/sysquery.sh"
  for f in "$PHASE1"/steps/*.sh; do source "$f"; done
  load_config "$PHASE1/config/acave.conf.example"
}

@test "boot block carries both [pi4] and [pi5] sections (one file for both boards)" {
  out="$(render_boot_block)"
  [[ "$out" == *"[pi4]"* && "$out" == *"[pi5]"* && "$out" == *"dtparam=pciex1"* ]]
  [[ "$out" != *"i2c-rtc"* && "$out" != *"pciex1_gen=3"* ]]
  [[ "$(printf '%s' "$out" | tail -n1)" == "[all]" ]]   # leaves the filter reset for anything after us
}

@test "boot block options: Pi 4 DS3231 RTC and Pi 5 PCIe gen 3" {
  PI4_RTC_HAT=ds3231 PI5_NVME_GEN3=yes
  out="$(render_boot_block)"
  [[ "$out" == *"dtoverlay=i2c-rtc,ds3231"* && "$out" == *"dtparam=pciex1_gen=3"* ]]
}

@test "fstab line mounts by UUID with nofail; exfat gets ownership options" {
  [ "$(fstab_line 1111-2222 ext4 /srv/acave/data)" = "UUID=1111-2222 /srv/acave/data ext4 defaults,noatime,nofail,x-systemd.device-timeout=60s,x-systemd.mount-timeout=20min 0 2" ]
  [[ "$(fstab_line AB-CD exfat /srv/acave/data)" == *"uid=acave,gid=acave,umask=002"* ]]
}

@test "firewall: LAN sets split by family, INDI and PHD2 never opened" {
  out="$(render_nftables)"
  [[ "$out" == *"elements = { 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16 }"* ]]
  [[ "$out" == *"elements = { fd00::/8, fe80::/10 }"* ]]
  ! grep -Eq 'dport[^#]*(7624|4400)' <<<"$out"
  [[ "$out" == *"policy drop"* ]]
  # the page over Tailscale, and only the page's ports
  grep -q 'iifname "tailscale0" tcp dport { 80, 443, 8080 } accept' <<<"$out"
  ! grep -E 'tailscale0[^#]*(7624|4400|139|445)' <<<"$out"
}

@test "samba share is authenticated, never guest" {
  out="$(sed -e "s|@@DATA_MOUNT@@|/srv/acave/data|" -e "s|@@SERVICE_GROUP@@|acave|g" "$PHASE1/templates/smb.conf.block")"
  [[ "$out" == *"guest ok = no"* && "$out" == *"valid users = @acave"* && "$out" == *"map to guest = never"* ]]
}

@test "hotspot keyfile escapes passphrase metacharacters exactly" {
  HOTSPOT_BAND=bg HOTSPOT_CHANNEL=6 HOTSPOT_ADDRESS=10.0.0.1/24
  out="$(render_hotspot 1234 ACave-TEST 'p&ss|w\rd!')"
  grep -qxF 'psk=p&ss|w\rd!' <<<"$out"
  grep -qx 'ssid=ACave-TEST' <<<"$out"
  grep -qx 'method=shared' <<<"$out"
}

@test "generated passphrases are 16 unambiguous characters" {
  psk="$(gen_psk)"
  [ "${#psk}" -eq 16 ]
  [[ "$psk" =~ ^[A-HJ-NP-Za-km-z2-9]+$ ]]
}

@test "firewall: local openings in /etc/acave/firewall.d are included (kept across installs)" {
  out="$(render_nftables)"
  [[ "$out" == *'include "/etc/acave/firewall.d/*.nft"'* ]]
}
