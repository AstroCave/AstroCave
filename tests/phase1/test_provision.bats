#!/usr/bin/env bats
# End-to-end dry runs of provision.sh against fake Pi 4 / Pi 5 trees.
load helpers

setup() { R="$BATS_TEST_TMPDIR/root"; C="$BATS_TEST_TMPDIR/acave.conf"; }

@test "Pi 4 with no data device: full run succeeds and writes Pi 4/5 boot config" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C"
  provision --root "$R" --config "$C"
  [ "$status" -eq 0 ]
  [[ "$output" == *"family=pi4"* ]]
  grep -q '^\[pi4\]' "$R/boot/firmware/config.txt"
  grep -q '^\[pi5\]' "$R/boot/firmware/config.txt"
  grep -q 'dtparam=audio=on' "$R/boot/firmware/config.txt"      # stock content preserved
  grep -q 'usbcore.usbfs_memory_mb=256' "$R/boot/firmware/cmdline.txt"
  [[ "$output" == *"fake-hwclock"* ]]                               # Pi 4 without RTC
  [[ "$output" != *"nvme-cli"* ]]
}

@test "Pi 5 with formatted NVMe: fstab entry by UUID, NVMe tooling, EEPROM hint" {
  make_root "$R" "Raspberry Pi 5 Model B Rev 1.0"
  printf 'ACAVE-DATA 9f3c-uuid\n' >"$R/.fixture/fs_nvme0n1p1"
  write_conf "$C" DATA_DEVICE=/dev/nvme0n1
  provision --root "$R" --config "$C"
  [ "$status" -eq 0 ]
  grep -q '^UUID=9f3c-uuid /srv/acave/data ext4 ' "$R/etc/fstab"
  [[ "$output" == *"nvme-cli"* && "$output" == *"BOOT_ORDER=0xf416"* ]]
  [[ "$output" == *"Pi 5 on-board RTC"* ]]
}

@test "Pi 4 refuses an NVMe data device (no PCIe slot)" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C" DATA_DEVICE=/dev/nvme0n1
  provision --root "$R" --config "$C"
  [ "$status" -eq 2 ]
  [[ "$output" == *preflight.bad_data_device* ]]
}

@test "unformatted data device requires --format-data, then formats it" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C" DATA_DEVICE=/dev/sda
  provision --root "$R" --config "$C"
  [ "$status" -eq 2 ]; [[ "$output" == *data.not_formatted* ]]
  provision --root "$R" --config "$C" --format-data /dev/sda
  [ "$status" -eq 0 ]
  [[ "$output" == *"mkfs.ext4 -F -L ACAVE-DATA -m 1 /dev/sda1"* ]]
}

@test "--format-data must match DATA_DEVICE" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C" DATA_DEVICE=/dev/sda
  provision --root "$R" --config "$C" --format-data /dev/mmcblk0
  [ "$status" -eq 2 ]; [[ "$output" == *args.format_mismatch* ]]
}

@test "the OS disk can never be used as the data device" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C" DATA_DEVICE=/dev/mmcblk0
  provision --root "$R" --config "$C" --format-data /dev/mmcblk0
  [ "$status" -eq 2 ]; [[ "$output" == *data.is_system_disk* ]]
}

@test "unsupported board is rejected unless forced" {
  make_root "$R" "Raspberry Pi 3 Model B Plus Rev 1.3"
  write_conf "$C"
  provision --root "$R" --config "$C" --only preflight
  [ "$status" -eq 3 ]; [[ "$output" == *preflight.unsupported_board* ]]
  provision --root "$R" --config "$C" --only preflight --force-unsupported
  [ "$status" -eq 0 ]
}

@test "32-bit OS and pre-Bookworm releases are rejected" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5" armv7l
  write_conf "$C"
  provision --root "$R" --config "$C" --only preflight
  [ "$status" -eq 3 ]; [[ "$output" == *preflight.unsupported_os* ]]
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5" aarch64 bullseye
  provision --root "$R" --config "$C" --only preflight
  [ "$status" -eq 3 ]
}

@test "re-running is idempotent (one managed block per file)" {
  make_root "$R" "Raspberry Pi 5 Model B Rev 1.0"
  printf 'ACAVE-DATA u-1\n' >"$R/.fixture/fs_nvme0n1p1"
  write_conf "$C" DATA_DEVICE=/dev/nvme0n1
  provision --root "$R" --config "$C"; [ "$status" -eq 0 ]
  provision --root "$R" --config "$C"; [ "$status" -eq 0 ]
  [ "$(grep -c 'acave managed block >>>' "$R/boot/firmware/config.txt")" -eq 1 ]
  [ "$(grep -c '^UUID=u-1 ' "$R/etc/fstab")" -eq 1 ]
  [ "$(grep -o usbfs_memory_mb "$R/boot/firmware/cmdline.txt" | wc -l | tr -d ' ')" -eq 1 ]
}

@test "SSH stays password-enabled without keys; key-only once a key is installed" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C"
  provision --root "$R" --config "$C" --only ssh
  [ "$status" -eq 0 ]; [[ "$output" == *ssh.password_still_enabled* ]]
  [ ! -f "$R/etc/ssh/sshd_config.d/10-acave.conf" ]
  printf 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyOnly test@laptop\n' >"$BATS_TEST_TMPDIR/key.pub"
  write_conf "$C" SSH_AUTHORIZED_KEYS_FILE="$BATS_TEST_TMPDIR/key.pub"
  provision --root "$R" --config "$C" --only ssh
  [ "$status" -eq 0 ]
  grep -qx 'PasswordAuthentication no' "$R/etc/ssh/sshd_config.d/10-acave.conf"
  grep -q 'TestKeyOnly' "$R/home/pi/.ssh/authorized_keys"
}

@test "a non-key file is refused as SSH_AUTHORIZED_KEYS_FILE" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  printf -- '-----BEGIN OPENSSH PRIVATE KEY-----\n' >"$BATS_TEST_TMPDIR/oops"
  write_conf "$C" SSH_AUTHORIZED_KEYS_FILE="$BATS_TEST_TMPDIR/oops"
  provision --root "$R" --config "$C" --only ssh
  [ "$status" -eq 2 ]; [[ "$output" == *ssh.not_a_public_key* ]]
}

@test "hotspot passphrase never appears in output; keyfile and psk file are root-only" {
  make_root "$R" "Raspberry Pi 5 Model B Rev 1.0"
  write_conf "$C" HOTSPOT_PSK=Sup3rSecretPass
  provision --root "$R" --config "$C" --only network
  [ "$status" -eq 0 ]
  [[ "$output" != *Sup3rSecretPass* ]]
  kf="$R/etc/NetworkManager/system-connections/acave-hotspot.nmconnection"
  grep -qx 'psk=Sup3rSecretPass' "$kf"
  grep -qx 'ssid=ACave-EE42' "$kf"
  [ "$(stat -f %Lp "$kf" 2>/dev/null || stat -c %a "$kf")" = 600 ]
  [ "$(stat -f %Lp "$R/etc/acave/hotspot.psk" 2>/dev/null || stat -c %a "$R/etc/acave/hotspot.psk")" = 600 ]
}

@test "hotspot keeps its UUID and generated passphrase across re-runs" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C"
  provision --root "$R" --config "$C" --only network; [ "$status" -eq 0 ]
  kf="$R/etc/NetworkManager/system-connections/acave-hotspot.nmconnection"
  first="$(grep -E '^(uuid|psk)=' "$kf")"
  provision --root "$R" --config "$C" --only network; [ "$status" -eq 0 ]
  [ "$(grep -E '^(uuid|psk)=' "$kf")" = "$first" ]
}

@test "overlay can't be enabled while captures would live on the root filesystem" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C"
  provision --root "$R" --config "$C" --only overlay --enable-overlay
  [ "$status" -eq 2 ]; [[ "$output" == *overlay.needs_data_volume* ]]
}

@test "unknown step and unknown option are rejected" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  write_conf "$C"
  provision --root "$R" --config "$C" --only wifi
  [ "$status" -eq 2 ]
  provision --root "$R" --config "$C" --frobnicate
  [ "$status" -eq 2 ]
}

@test "JSON logging emits one object per line" {
  make_root "$R" "Raspberry Pi 5 Model B Rev 1.0"
  write_conf "$C"
  run bash -c "SUDO_USER=pi '$PHASE1/provision.sh' --root '$R' --config '$C' --only preflight --log-json 2>&1 >/dev/null"
  [ "$status" -eq 0 ]
  while IFS= read -r line; do python3 -c 'import json,sys; json.loads(sys.argv[1])' "$line"; done <<<"$output"
}

@test "Trixie fake-hwclock: enables the load service + save timer, not the masked old unit" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.1"
  mkdir -p "$R/usr/lib/systemd/system" && touch "$R/usr/lib/systemd/system/fake-hwclock-load.service"
  write_conf "$C"
  provision --root "$R" --config "$C"
  [ "$status" -eq 0 ]
  [[ "$output" == *"systemctl enable fake-hwclock-load.service fake-hwclock-save.timer"* ]]
  [[ "$output" != *"systemctl enable fake-hwclock.service"* ]]
}

@test "Samba include is read in global context after the stock globals, idempotently" {
  make_root "$R" "Raspberry Pi 4 Model B Rev 1.5"
  mkdir -p "$R/etc/samba"
  printf '[global]\n   workgroup = WORKGROUP\n\n[print$]\n   path = /var/lib/samba/printers\n' >"$R/etc/samba/smb.conf"
  write_conf "$C"
  provision --root "$R" --config "$C"
  [ "$status" -eq 0 ]
  provision --root "$R" --config "$C"
  [ "$status" -eq 0 ]
  [ "$(grep -c '^include = ' "$R/etc/samba/smb.conf")" -eq 1 ]
  # the last section header before the include must be [global], and the include is the last setting
  [ "$(grep -E '^\[|^include = ' "$R/etc/samba/smb.conf" | tail -2 | head -1)" = "[global]" ]
  [ "$(grep -v '^#' "$R/etc/samba/smb.conf" | grep -v '^$' | tail -1)" = "include = /etc/samba/smb.conf.d/acave.conf" ]
  grep -q '^\[print\$\]' "$R/etc/samba/smb.conf"
}

@test "a PC (Ubuntu 24.04): full run, GRUB drop-in for USB buffers, Wi-Fi country by iw, no config.txt" {
  make_pc_root "$R"
  write_conf "$C" WIFI_COUNTRY=US
  provision --root "$R" --config "$C"
  [ "$status" -eq 0 ]
  [[ "$output" == *"family=pc"* ]]
  grep -q 'usbcore.usbfs_memory_mb=256' "$R/etc/default/grub.d/60-acave.cfg"
  grep -q 'GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT ' "$R/etc/default/grub.d/60-acave.cfg"
  [[ "$output" == *"update-grub"* ]]
  grep -qx 'options cfg80211 ieee80211_regdom=US' "$R/etc/modprobe.d/acave-wifi-country.conf"
  [[ "$output" == *"iw reg set US"* ]]
  [[ "$output" == *"apt-get purge -y -q brltty"* ]]   # it steals the SV241's CH340 serial chip
  grep -qx 'SuccessExitStatus=17' "$R/etc/systemd/system/smartmontools.service.d/acave.conf"   # eMMC: no failed smartd
  [[ "$output" != *raspi-config* ]]
  [[ "$output" != *fake-hwclock* ]]
  [ ! -e "$R/boot/firmware/config.txt" ]
  grep -qx 'ssid=ACave-CD99' "$R/etc/NetworkManager/system-connections/acave-hotspot.nmconnection"
}

@test "a PC: the read-only root (a Raspberry Pi OS feature) is refused" {
  make_pc_root "$R"
  write_conf "$C" DATA_DEVICE=/dev/sda
  provision --root "$R" --config "$C" --only overlay --enable-overlay
  [ "$status" -eq 2 ]; [[ "$output" == *overlay.not_on_pc* ]]
}

@test "Ubuntu 22.04 on a PC is refused with a hint" {
  make_pc_root "$R" "Fanless Mini PC" "Model X2" jammy
  write_conf "$C"
  provision --root "$R" --config "$C" --only preflight
  [ "$status" -eq 3 ]; [[ "$output" == *preflight.unsupported_os* && "$output" == *"Ubuntu 24.04+"* ]]
}
