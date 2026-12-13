#!/usr/bin/env bash
# Post-provision checks. Read-only; prints PASS/WARN/FAIL and exits non-zero on any FAIL.
set -uo pipefail
PHASE1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PHASE1_DIR/lib/common.sh"; source "$PHASE1_DIR/lib/platform.sh"; source "$PHASE1_DIR/lib/sysquery.sh"
CONFIG="${1:-/etc/acave/acave.conf}"; [[ -f "$CONFIG" ]] || CONFIG="$PHASE1_DIR/config/acave.conf.example"
load_config "$CONFIG"
fails=0
check() {  # LEVEL-ON-FAIL NAME CMD...
  local lvl="$1" name="$2"; shift 2
  if "$@" >/dev/null 2>&1; then printf 'PASS  %s\n' "$name"
  else printf '%-5s %s\n' "$lvl" "$name"; [[ "$lvl" == FAIL ]] && fails=$((fails + 1)); fi
}
MODEL="$(board_model)"; FAMILY="$(board_family "$MODEL")"; BOOT_DIR="$(boot_dir)"
printf 'board: %s (%s), boot dir %s\n\n' "$MODEL" "$FAMILY" "$BOOT_DIR"
check FAIL "supported board (Pi 4, Pi 5 or PC)"     test "$FAMILY" != unsupported
if [[ "$FAMILY" == pc ]]; then
  check FAIL "64-bit OS"                             test "$(uname -m)" = x86_64
  check FAIL "GRUB drop-in for the USB buffers"      test -f /etc/default/grub.d/60-acave.cfg
else
  check FAIL "64-bit OS"                             test "$(uname -m)" = aarch64
  check FAIL "config.txt managed block"              grep -q "acave managed block" "$BOOT_DIR/config.txt"
fi
check WARN "kernel usbfs buffer >= $USBFS_MEMORY_MB MB (reboot needed after provisioning)" \
      test "$(cat /sys/module/usbcore/parameters/usbfs_memory_mb 2>/dev/null || echo 0)" -ge "$USBFS_MEMORY_MB"
check FAIL "service user $SERVICE_USER"             id "$SERVICE_USER"
check FAIL "data directory $DATA_MOUNT"             test -d "$DATA_MOUNT/Autorun"
[[ -n "$DATA_DEVICE" ]] && check FAIL "data volume mounted" mountpoint -q "$DATA_MOUNT"
check FAIL "NetworkManager running"                 systemctl is-active --quiet NetworkManager
check FAIL "hotspot profile present"                bash -c "nmcli -t -f NAME connection show | grep -Fxq acave-hotspot"
check FAIL "hotspot fallback timer"                 systemctl is-enabled --quiet acave-netfallback.timer
check FAIL "mDNS (avahi)"                           systemctl is-active --quiet avahi-daemon
check WARN "SSH key-only login"                     test -f /etc/ssh/sshd_config.d/10-acave.conf
[[ "$SAMBA_ENABLE" == yes ]] && check FAIL "Samba share (no guest)" bash -c \
      "s=\$(testparm -s 2>/dev/null | sed -n '/^\[acave-data\]/,/^\[/p'); g=\$(testparm -s 2>/dev/null | sed -n '/^\[global\]/,/^\[/p'); grep -q valid <<<\"\$s\" && ! grep -qi 'guest ok = yes' <<<\"\$s\" && ! grep -Eqi 'map to guest = bad|usershare allow guests = yes' <<<\"\$g\""
[[ "$FIREWALL_ENABLE" == yes ]] && check FAIL "nftables active" systemctl is-active --quiet nftables
check WARN "time synchronised"                      bash -c "timedatectl show -p NTPSynchronized --value | grep -q yes"
if [[ "$FAMILY" == pc ]]; then
  check WARN "real-time clock present"              test -e /dev/rtc0
elif [[ "$FAMILY" == pi5 ]]; then
  check WARN "Pi 5 RTC present"                     test -e /dev/rtc0
  [[ "$DATA_DEVICE" == /dev/nvme* ]] && check FAIL "NVMe detected" test -b "$DATA_DEVICE"
  have rpi-eeprom-config && printf 'info  EEPROM %s\n' "$(rpi-eeprom-config | grep -E '^BOOT_ORDER' || echo 'BOOT_ORDER default')"
else
  [[ "$PI4_RTC_HAT" == ds3231 ]] && check WARN "DS3231 RTC present" test -e /dev/rtc0
  # shellcheck disable=SC2046  # one or two unit names, split on purpose
  [[ "$PI4_RTC_HAT" == none ]] && check WARN "fake-hwclock enabled" systemctl is-enabled --quiet $(fake_hwclock_units)
  check WARN "USB 3 SSD on a blue port (sd* device present)" bash -c "ls /dev/sd? >/dev/null 2>&1"
fi
[[ "$FAMILY" == pc ]] || check WARN "no undervoltage since boot" bash -c "vcgencmd get_throttled | grep -q 'throttled=0x0'"
printf '\n%s\n' "$([[ $fails -eq 0 ]] && echo 'phase 1 OK' || echo "phase 1: $fails failure(s)")"
exit $(( fails > 0 ))
