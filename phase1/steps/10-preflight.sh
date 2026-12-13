#!/usr/bin/env bash
# Verify board, OS and architecture; report Pi 4 / Pi 5 / PC specifics. Sets FAMILY, MODEL, BOOT_DIR.
step_preflight() {
  MODEL="$(board_model)"; FAMILY="$(board_family "$MODEL")"; BOOT_DIR="$(boot_dir)"
  local codename arch mem
  codename="$(os_codename)"; arch="$(machine_arch)"; mem="$(mem_total_mb)"
  info preflight.board model="\"$MODEL\"" family="$FAMILY" os="$codename" arch="$arch" ram_mb="$mem" boot_dir="$BOOT_DIR"
  if [[ "$FAMILY" == unsupported ]]; then
    [[ "$FORCE_UNSUPPORTED" == 1 ]] || ACAVE_EXIT=3 die preflight.unsupported_board model="\"$MODEL\"" hint="Pi 4/400/CM4, Pi 5/500/CM5 or an x86 PC required (--force-unsupported to override)"
    warn preflight.forced model="\"$MODEL\""; FAMILY=pi4
  fi
  os_supported "$codename" "$arch" || ACAVE_EXIT=3 die preflight.unsupported_os os="$codename" arch="$arch" hint="install 64-bit Raspberry Pi OS (Bookworm or later), or on a PC Ubuntu 24.04+ or Debian 12+"
  (( mem >= 3500 )) || warn preflight.low_memory ram_mb="$mem" hint="4 GB+ recommended; plate solving and stacking are memory-hungry"
  data_device_ok "$FAMILY" "$DATA_DEVICE" || ACAVE_EXIT=2 die preflight.bad_data_device device="$DATA_DEVICE" family="$FAMILY" hint="Pi 4 has no PCIe slot: use a USB 3 SSD (/dev/sdX)"
  info preflight.power note="\"$(family_psu_note "$FAMILY")\""
  [[ "$FAMILY" == pi4 && "$PI4_RTC_HAT" == none ]] && warn preflight.no_rtc hint="Pi 4 has no RTC: time comes from network or fake-hwclock; set PI4_RTC_HAT=ds3231 if you fit one"
  return 0
}
